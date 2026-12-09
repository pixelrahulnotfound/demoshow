"""Pipeline Stage 1: Source Validation (authorized upload & SSRF-safe supported URLs)."""

from dataclasses import dataclass, field
from pathlib import Path

import httpx

from vri.config import Settings
from vri.schemas.v1 import AccessMethod, PermissionStatus, SourcePlatform
from vri.security import (
    SSRFError,
    UnsupportedSourceError,
    screen_content_safety,
    validate_and_parse_video_url,
    validate_video_upload,
)
from vri.security.ssrf import assert_public_host


@dataclass
class ValidatedSource:
    """Normalized output of Stage 1 source validation."""

    source_platform: SourcePlatform
    access_method: AccessMethod
    permission_status: PermissionStatus
    title: str
    creator_publisher: str | None = None
    source_url: str | None = None
    local_media_path: Path | None = None
    external_id: str | None = None
    official_captions: list[dict] = field(default_factory=list)
    metadata_duration_seconds: float | None = None
    metadata_width: int = 0
    metadata_height: int = 0
    keyframe_retention_permitted: bool = False
    rights_confirmed: bool = False
    attribution: str = ""


def _safe_oembed_fetch(oembed_url: str, settings: Settings) -> dict:
    """Fetch official oEmbed metadata with SSRF redirect checks and zero auth bypass."""
    current_url = oembed_url
    with httpx.Client(timeout=settings.http_timeout_seconds, follow_redirects=False) as client:
        for _ in range(settings.max_redirects + 1):
            parsed = httpx.URL(current_url)
            assert_public_host(parsed.host or "", resolve_dns=True)
            resp = client.get(current_url, headers={"User-Agent": "VRI-ReferenceBot/1.0"})
            if resp.is_redirect:
                loc = resp.headers.get("location")
                if not loc:
                    break
                next_url = str(parsed.join(loc))
                assert_public_host(httpx.URL(next_url).host or "", resolve_dns=True)
                current_url = next_url
                continue
            if resp.status_code == 200:
                return resp.json()
            break
    return {}


def validate_upload_source(
    *,
    file_path: Path,
    original_filename: str,
    content_type: str | None,
    title: str | None,
    rights_confirmed: bool,
    attribution: str,
    settings: Settings,
) -> ValidatedSource:
    """Stage 1 for direct authorized video uploads."""
    if not rights_confirmed:
        raise PermissionError(
            "Direct upload requires explicit confirmation that you are authorized to analyze this video."
        )
    if not file_path.exists():
        raise FileNotFoundError(f"Uploaded file missing from staging path: {file_path}")

    size = file_path.stat().st_size
    with file_path.open("rb") as fh:
        header = fh.read(64)

    safe_name = validate_video_upload(
        filename=original_filename,
        content_type=content_type,
        header_bytes=header,
        total_size=size,
        max_bytes=settings.max_upload_bytes,
    )
    resolved_title = (title or Path(safe_name).stem).strip() or "Uploaded Product Video"
    safety = screen_content_safety(resolved_title, attribution)
    if not safety.passed:
        raise ValueError(safety.reason or "Source rejected by safety policy.")

    return ValidatedSource(
        source_platform=SourcePlatform.DIRECT_UPLOAD,
        access_method=AccessMethod.AUTHORIZED_UPLOAD,
        permission_status=PermissionStatus.USER_AUTHORIZED,
        title=resolved_title,
        creator_publisher=attribution or None,
        source_url=None,
        local_media_path=file_path,
        keyframe_retention_permitted=False,  # Zero default frame/media retention
        rights_confirmed=rights_confirmed,
        attribution=attribution,
    )


def validate_url_source(
    *,
    raw_url: str,
    title: str | None,
    rights_confirmed: bool,
    attribution: str,
    settings: Settings,
    resolve_dns: bool = True,
    fetch_remote_oembed: bool = True,
) -> ValidatedSource:
    """Stage 1 for supported video URLs via official oEmbed/API/captions only."""
    parsed = validate_and_parse_video_url(raw_url, resolve_dns=resolve_dns)
    safety = screen_content_safety(raw_url, title, attribution)
    if not safety.passed:
        raise ValueError(safety.reason or "URL rejected by safety policy.")

    oembed_data: dict = {}
    if parsed.oembed_url and fetch_remote_oembed:
        try:
            oembed_data = _safe_oembed_fetch(parsed.oembed_url, settings)
        except Exception:
            # Never fail validation solely because upstream oEmbed is unreachable offline;
            # keep provenance explicit and conservative.
            oembed_data = {}

    resolved_title = (
        title
        or oembed_data.get("title")
        or (f"{parsed.platform.value.title()} Reference ({parsed.external_id})" if parsed.external_id else "External Reference Video")
    )
    creator = oembed_data.get("author_name") or attribution or None
    duration = float(oembed_data["duration"]) if isinstance(oembed_data.get("duration"), (int, float)) else None
    width = int(oembed_data["width"]) if isinstance(oembed_data.get("width"), int) else 0
    height = int(oembed_data["height"]) if isinstance(oembed_data.get("height"), int) else 0

    access_method = (
        AccessMethod.OFFICIAL_OEMBED_CAPTIONS
        if parsed.requires_official_api_only
        else AccessMethod.DIRECT_HTTPS_MEDIA
    )
    permission_status = (
        PermissionStatus.USER_AUTHORIZED
        if rights_confirmed
        else PermissionStatus.PUBLIC_METADATA_ONLY
    )

    return ValidatedSource(
        source_platform=parsed.platform,
        access_method=access_method,
        permission_status=permission_status,
        title=str(resolved_title).strip(),
        creator_publisher=creator,
        source_url=parsed.url,
        local_media_path=None,
        external_id=parsed.external_id,
        metadata_duration_seconds=duration,
        metadata_width=width,
        metadata_height=height,
        keyframe_retention_permitted=False,
        rights_confirmed=rights_confirmed,
        attribution=attribution or (creator or ""),
    )
