"""Zero-leakage secret and BYOK redaction utilities."""

import logging
import re
from typing import Any

_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    # OpenAI / Anthropic / Stripe / VRI / generic Bearer keys
    re.compile(r"\bsk-[A-Za-z0-9_\-]{12,}\b"),
    re.compile(r"\brk_live_[A-Za-z0-9_\-]{12,}\b"),
    re.compile(r"\bpk_(?:live|test)_[A-Za-z0-9_\-]{12,}\b"),
    re.compile(r"\bwhsec_[A-Za-z0-9_\-]{12,}\b"),
    re.compile(r"\bvri_live_[A-Za-z0-9_\-]{10,}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_\-]{20,}\b"),  # Google / Gemini API keys
    re.compile(r"(?i)\bBearer\s+[A-Za-z0-9\-._~+/]+=*"),
    re.compile(r"(?i)(api[_-]?key|secret|token|password|authorization)\s*[:=]\s*['\"]?[A-Za-z0-9\-._~+/]{8,}['\"]?"),
)

_SENSITIVE_KEY_NAMES = frozenset(
    {
        "api_key",
        "byok_key",
        "byok_whisper_key",
        "byok_vlm_key",
        "whisper_api_key",
        "vlm_api_key",
        "openai_api_key",
        "gemini_api_key",
        "authorization",
        "x-api-key",
        "x-byok-key",
        "secret",
        "password",
        "password_hash",
        "token",
        "access_token",
        "stripe_secret_key",
        "stripe_webhook_secret",
        "jwt_secret",
    }
)


def redact_text(text: str, extra_secrets: tuple[str, ...] = ()) -> str:
    """Scrub known API key patterns and explicit secret strings from text."""
    if not text:
        return text
    result = text
    for secret in extra_secrets:
        if secret and len(secret) >= 6:
            result = result.replace(secret, "[REDACTED]")
    for pattern in _SECRET_PATTERNS:
        result = pattern.sub("[REDACTED]", result)
    return result


def redact_dict(data: Any, extra_secrets: tuple[str, ...] = ()) -> Any:
    """Recursively redact sensitive keys and secret patterns from dicts/lists."""
    if isinstance(data, dict):
        sanitized: dict[Any, Any] = {}
        for k, v in data.items():
            key_lower = str(k).lower().strip()
            if key_lower in _SENSITIVE_KEY_NAMES or any(
                s in key_lower for s in ("secret", "password", "byok", "api_key", "private_key")
            ):
                sanitized[k] = "[REDACTED]" if v else v
            else:
                sanitized[k] = redact_dict(v, extra_secrets=extra_secrets)
        return sanitized
    if isinstance(data, list):
        return [redact_dict(item, extra_secrets=extra_secrets) for item in data]
    if isinstance(data, tuple):
        return tuple(redact_dict(item, extra_secrets=extra_secrets) for item in data)
    if isinstance(data, str):
        return redact_text(data, extra_secrets=extra_secrets)
    return data


def redact_exception(exc: BaseException, extra_secrets: tuple[str, ...] = ()) -> str:
    """Format an exception message with all secrets stripped."""
    return redact_text(f"{type(exc).__name__}: {exc}", extra_secrets=extra_secrets)


class RedactingFilter(logging.Filter):
    """Logging filter that strips secrets from log records."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = redact_text(record.msg)
        if record.args:
            if isinstance(record.args, dict):
                record.args = redact_dict(record.args)
            elif isinstance(record.args, tuple):
                record.args = tuple(
                    redact_text(a) if isinstance(a, str) else a for a in record.args
                )
        return True
