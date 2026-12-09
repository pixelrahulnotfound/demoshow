"""Upload validation: filename sanitization, MIME, and magic-byte inspection."""

import re
from pathlib import Path


class UploadValidationError(ValueError):
    """Raised when an uploaded video fails size, extension, MIME, or magic-byte checks."""


ALLOWED_EXTENSIONS = frozenset({".mp4", ".mov", ".webm", ".mkv", ".m4v"})
ALLOWED_MIME_TYPES = frozenset(
    {
        "video/mp4",
        "video/quicktime",
        "video/webm",
        "video/x-matroska",
        "application/octet-stream",  # verified strictly via magic bytes below
    }
)


def sanitize_filename(filename: str | None) -> str:
    """Strip directory traversal and unsafe characters from an uploaded filename."""
    if not filename:
        return "upload.mp4"
    base = Path(filename.replace("\\", "/")).name
    base = re.sub(r"[^A-Za-z0-9._-]", "_", base)
    base = base.lstrip(".") or "upload.mp4"
    return base[:128]


def has_valid_video_magic_bytes(header: bytes) -> bool:
    """Verify container signatures (ISO BMFF ftyp for MP4/MOV/M4V, EBML for WebM/MKV)."""
    if len(header) < 12:
        return False
    # MP4 / MOV / M4V (ISO Base Media File Format): bytes 4..8 == b"ftyp" or b"moov" or b"mdat" or b"wide"
    if header[4:8] in {b"ftyp", b"moov", b"mdat", b"wide", b"free"}:
        return True
    # WebM / Matroska (EBML header)
    if header.startswith(b"\x1a\x45\xdf\xa3"):
        return True
    # AVI (RIFF....AVI )
    if header.startswith(b"RIFF") and header[8:12] == b"AVI ":
        return True
    return False


def validate_video_upload(
    *,
    filename: str | None,
    content_type: str | None,
    header_bytes: bytes,
    total_size: int,
    max_bytes: int,
) -> str:
    """Validate upload metadata, size, and magic bytes. Returns sanitized filename."""
    safe_name = sanitize_filename(filename)
    ext = Path(safe_name).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise UploadValidationError(
            f"Unsupported video extension '{ext}'. Allowed: {sorted(ALLOWED_EXTENSIONS)}"
        )

    if total_size <= 0:
        raise UploadValidationError("Uploaded file is empty.")
    if total_size > max_bytes:
        raise UploadValidationError(
            f"File exceeds maximum allowed size of {max_bytes // (1024 * 1024)} MB."
        )

    if content_type:
        mime = content_type.split(";")[0].strip().lower()
        if mime not in ALLOWED_MIME_TYPES:
            raise UploadValidationError(f"Unsupported MIME type '{mime}'.")

    if not has_valid_video_magic_bytes(header_bytes):
        raise UploadValidationError(
            "File magic bytes do not match a valid video container (MP4/MOV/WebM/MKV)."
        )

    return safe_name
