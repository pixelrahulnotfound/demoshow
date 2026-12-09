"""Pipeline Stage 2: Media Preparation (ffprobe metadata & strict TTL workspace cleanup)."""

import json
import math
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

from vri.config import Settings
from vri.pipeline.stage1_validation import ValidatedSource


@dataclass(frozen=True)
class PreparedMedia:
    """Technical media metadata extracted via ffprobe or official source metadata."""

    workspace_dir: Path
    media_path: Path | None
    duration_seconds: float
    width: int
    height: int
    aspect_ratio: str
    fps: float
    has_audio: bool
    language: str = "en"


def _compute_aspect_ratio(width: int, height: int) -> str:
    if width <= 0 or height <= 0:
        return "16:9"
    divisor = math.gcd(width, height)
    rw, rh = width // divisor, height // divisor
    if rw > 32:
        ratio = width / height
        if abs(ratio - 16 / 9) < 0.08:
            return "16:9"
        if abs(ratio - 9 / 16) < 0.08:
            return "9:16"
        if abs(ratio - 1.0) < 0.08:
            return "1:1"
        return f"{ratio:.2f}:1"
    return f"{rw}:{rh}"


def _parse_fps(rate_str: str | None) -> float:
    if not rate_str or rate_str == "0/0":
        return 30.0
    if "/" in rate_str:
        num, den = rate_str.split("/", 1)
        try:
            d = float(den)
            return round(float(num) / d, 2) if d > 0 else 30.0
        except ValueError:
            return 30.0
    try:
        return round(float(rate_str), 2)
    except ValueError:
        return 30.0


def probe_media_with_ffprobe(media_path: Path) -> dict:
    """Invoke ffprobe safely (no shell=True) and return parsed JSON streams & format."""
    cmd = [
        "ffprobe",
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(media_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=20, check=False)
    if proc.returncode != 0 or not proc.stdout.strip():
        raise ValueError(f"ffprobe failed to inspect media file: {proc.stderr.strip()}")
    return json.loads(proc.stdout)


class WorkspaceManager:
    """Ephemeral per-job workspace manager with strict TTL cleanup."""

    def __init__(self, base_dir: Path, ttl_seconds: int = 300) -> None:
        self.base_dir = base_dir
        self.ttl_seconds = ttl_seconds
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def create_workspace(self, job_id: str) -> Path:
        self.cleanup_expired()
        ws = self.base_dir / job_id
        ws.mkdir(parents=True, exist_ok=True)
        return ws

    def cleanup_workspace(self, workspace_dir: Path | None) -> None:
        if workspace_dir and workspace_dir.exists():
            shutil.rmtree(workspace_dir, ignore_errors=True)

    def cleanup_expired(self) -> int:
        if not self.base_dir.exists():
            return 0
        now = time.time()
        removed = 0
        for entry in self.base_dir.iterdir():
            if not entry.is_dir():
                continue
            try:
                age = now - entry.stat().st_mtime
                if age >= self.ttl_seconds:
                    shutil.rmtree(entry, ignore_errors=True)
                    removed += 1
            except OSError:
                continue
        return removed


def prepare_media(
    source: ValidatedSource,
    workspace_dir: Path,
    settings: Settings,
) -> PreparedMedia:
    """Stage 2: Extract video/audio metadata via ffprobe or official API metadata."""
    if source.local_media_path and source.local_media_path.exists():
        info = probe_media_with_ffprobe(source.local_media_path)
        streams = info.get("streams", [])
        fmt = info.get("format", {})
        video_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
        audio_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)

        if video_stream is None:
            raise ValueError("Uploaded file contains no valid video stream.")

        duration = float(fmt.get("duration") or video_stream.get("duration") or 0.0)
        if duration <= 0.0:
            raise ValueError("Media file has invalid or zero duration.")
        if duration > settings.max_video_duration_seconds:
            raise ValueError(
                f"Video duration {duration:.1f}s exceeds maximum limit of {settings.max_video_duration_seconds:.0f}s."
            )

        width = int(video_stream.get("width") or 0)
        height = int(video_stream.get("height") or 0)
        fps = _parse_fps(video_stream.get("avg_frame_rate") or video_stream.get("r_frame_rate"))
        lang = (audio_stream or {}).get("tags", {}).get("language", "en") or "en"

        return PreparedMedia(
            workspace_dir=workspace_dir,
            media_path=source.local_media_path,
            duration_seconds=round(duration, 3),
            width=width,
            height=height,
            aspect_ratio=_compute_aspect_ratio(width, height),
            fps=fps,
            has_audio=audio_stream is not None,
            language=lang[:8],
        )

    # URL / official-metadata-only mode (no unauthorized download)
    duration = float(source.metadata_duration_seconds or 30.0)
    width = source.metadata_width or 1920
    height = source.metadata_height or 1080
    return PreparedMedia(
        workspace_dir=workspace_dir,
        media_path=None,
        duration_seconds=round(duration, 3),
        width=width,
        height=height,
        aspect_ratio=_compute_aspect_ratio(width, height),
        fps=30.0,
        has_audio=True,
        language="en",
    )
