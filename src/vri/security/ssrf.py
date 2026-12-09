"""SSRF defense and supported video URL parser."""

import ipaddress
import socket
from dataclasses import dataclass
from urllib.parse import parse_qs, urlparse

from vri.schemas.v1 import SourcePlatform


class SSRFError(ValueError):
    """Raised when a URL targets a blocked or unsafe network destination."""


class UnsupportedSourceError(ValueError):
    """Raised when a URL scheme or platform is invalid or unsupported."""


_BLOCKED_HOSTNAMES = frozenset(
    {
        "localhost",
        "localhost.localdomain",
        "metadata.google.internal",
        "metadata",
        "169.254.169.254",
        "100.100.100.200",
    }
)


@dataclass(frozen=True)
class ParsedVideoURL:
    """Normalized representation of a validated external video URL."""

    url: str
    hostname: str
    platform: SourcePlatform
    external_id: str | None
    oembed_url: str | None
    requires_official_api_only: bool


def _is_blocked_ip(ip_str: str) -> bool:
    try:
        addr = ipaddress.ip_address(ip_str)
    except ValueError:
        return True
    return (
        addr.is_private
        or addr.is_loopback
        or addr.is_link_local
        or addr.is_multicast
        or addr.is_reserved
        or addr.is_unspecified
    )


def assert_public_host(hostname: str, resolve_dns: bool = True) -> None:
    """Verify hostname is not localhost, internal, or resolving to private/reserved IP."""
    host = hostname.strip().lower().rstrip(".")
    if not host:
        raise SSRFError("URL hostname is empty.")
    if host in _BLOCKED_HOSTNAMES or host.endswith(".local") or host.endswith(".internal"):
        raise SSRFError(f"Blocked internal hostname: {host}")

    # Direct IP literal check
    is_ip_literal = False
    try:
        ipaddress.ip_address(host)
        is_ip_literal = True
    except ValueError:
        is_ip_literal = False

    if is_ip_literal:
        if _is_blocked_ip(host):
            raise SSRFError(f"Blocked non-public IP address: {host}")
        return

    if not resolve_dns:
        return

    try:
        infos = socket.getaddrinfo(host, None, proto=socket.IPPROTO_TCP)
    except socket.gaierror as exc:
        raise SSRFError(f"DNS resolution failed for host: {host}") from exc

    if not infos:
        raise SSRFError(f"No DNS records resolved for host: {host}")

    for info in infos:
        sockaddr = info[4]
        ip_str = sockaddr[0].split("%")[0]
        if _is_blocked_ip(ip_str):
            raise SSRFError(f"Host {host} resolved to blocked IP {ip_str}")


def _extract_youtube_id(parsed) -> str | None:
    host = (parsed.hostname or "").lower()
    if host == "youtu.be":
        vid = parsed.path.strip("/").split("/")[0]
        return vid or None
    if parsed.path.startswith("/shorts/") or parsed.path.startswith("/embed/"):
        parts = [p for p in parsed.path.split("/") if p]
        return parts[1] if len(parts) >= 2 else None
    qs = parse_qs(parsed.query)
    return qs.get("v", [None])[0]


def validate_and_parse_video_url(
    raw_url: str,
    *,
    resolve_dns: bool = True,
    allow_direct_media_https: bool = True,
) -> ParsedVideoURL:
    """Validate URL scheme/host against SSRF and classify supported source platform."""
    url = raw_url.strip()
    if not url:
        raise UnsupportedSourceError("URL cannot be empty.")

    parsed = urlparse(url)
    if parsed.scheme.lower() not in {"https", "http"}:
        raise UnsupportedSourceError(
            f"Unsupported URL scheme '{parsed.scheme}'. Only HTTP/HTTPS URLs are permitted."
        )
    if parsed.username or parsed.password:
        raise SSRFError("URLs containing embedded credentials are not allowed.")
    if not parsed.hostname:
        raise UnsupportedSourceError("URL must include a valid hostname.")

    # Enforce standard web ports only
    if parsed.port is not None and parsed.port not in (80, 443):
        raise SSRFError(f"Blocked non-standard port: {parsed.port}")

    assert_public_host(parsed.hostname, resolve_dns=resolve_dns)

    host = parsed.hostname.lower()
    if host in {"youtube.com", "www.youtube.com", "m.youtube.com", "youtu.be"}:
        ext_id = _extract_youtube_id(parsed)
        if not ext_id:
            raise UnsupportedSourceError("Could not extract a valid YouTube video ID.")
        canonical = f"https://www.youtube.com/watch?v={ext_id}"
        return ParsedVideoURL(
            url=canonical,
            hostname=host,
            platform=SourcePlatform.YOUTUBE,
            external_id=ext_id,
            oembed_url=f"https://www.youtube.com/oembed?url={canonical}&format=json",
            requires_official_api_only=True,
        )

    if host in {"vimeo.com", "www.vimeo.com", "player.vimeo.com"}:
        parts = [p for p in parsed.path.split("/") if p]
        ext_id = parts[-1] if parts and parts[-1].isdigit() else None
        if not ext_id:
            raise UnsupportedSourceError("Could not extract a valid Vimeo video ID.")
        canonical = f"https://vimeo.com/{ext_id}"
        return ParsedVideoURL(
            url=canonical,
            hostname=host,
            platform=SourcePlatform.VIMEO,
            external_id=ext_id,
            oembed_url=f"https://vimeo.com/api/oembed.json?url={canonical}",
            requires_official_api_only=True,
        )

    if host in {"loom.com", "www.loom.com"}:
        parts = [p for p in parsed.path.split("/") if p]
        if len(parts) < 2 or parts[0] not in {"share", "embed"}:
            raise UnsupportedSourceError("Loom URL must be a /share/<id> or /embed/<id> URL.")
        ext_id = parts[1]
        canonical = f"https://www.loom.com/share/{ext_id}"
        return ParsedVideoURL(
            url=canonical,
            hostname=host,
            platform=SourcePlatform.LOOM,
            external_id=ext_id,
            oembed_url=f"https://www.loom.com/v1/oembed?url={canonical}",
            requires_official_api_only=True,
        )

    if allow_direct_media_https and parsed.scheme.lower() == "https":
        lower_path = parsed.path.lower()
        if lower_path.endswith((".mp4", ".mov", ".webm", ".m4v")):
            return ParsedVideoURL(
                url=url,
                hostname=host,
                platform=SourcePlatform.DIRECT_URL,
                external_id=None,
                oembed_url=None,
                requires_official_api_only=False,
            )

    raise UnsupportedSourceError(
        "Unsupported video URL. Submit a YouTube, Vimeo, or Loom URL, an HTTPS direct video URL (.mp4/.mov/.webm), or upload an authorized file."
    )
