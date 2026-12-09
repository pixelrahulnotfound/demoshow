"""Content safety screening and sliding-window per-IP / per-account rate limiting."""

import re
import threading
import time
from collections import deque
from dataclasses import dataclass


@dataclass(frozen=True)
class SafetyCheckResult:
    """Result of automated content safety and rights-policy screening."""

    passed: bool
    flags: list[str]
    reason: str | None = None


_UNSAFE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("nsfw_explicit", re.compile(r"(?i)\b(pornography|explicit\s+sex|xxx|hentai|nsfw\s+nude)\b")),
    ("extreme_violence", re.compile(r"(?i)\b(gore\s+execution|beheading|mass\s+shooting\s+footage)\b")),
    ("malware_exploit", re.compile(r"(?i)\b(stealer\s+malware|ransomware\s+builder|credential\s+harvester)\b")),
    ("rights_circumvention", re.compile(r"(?i)\b(drm\s+rip|widevine\s+crack|bypass\s+paywall\s+rip)\b")),
)


def screen_content_safety(*texts: str | None) -> SafetyCheckResult:
    """Run deterministic policy screening on titles, descriptions, URLs, and transcripts."""
    combined = "\n".join(t for t in texts if t)
    flags: list[str] = []
    for label, pattern in _UNSAFE_PATTERNS:
        if pattern.search(combined):
            flags.append(label)
    if flags:
        return SafetyCheckResult(
            passed=False,
            flags=flags,
            reason=f"Blocked by content safety policy: {', '.join(flags)}",
        )
    return SafetyCheckResult(passed=True, flags=[])


class InMemoryRateLimiter:
    """Thread-safe sliding-window rate limiter keyed by IP or account ID."""

    def __init__(self, window_seconds: int = 60) -> None:
        self.window_seconds = window_seconds
        self._buckets: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def check_and_record(self, key: str, limit: int) -> tuple[bool, int]:
        """Return (allowed, remaining) for the current window."""
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            dq = self._buckets.setdefault(key, deque())
            while dq and dq[0] <= cutoff:
                dq.popleft()
            if len(dq) >= limit:
                return False, 0
            dq.append(now)
            return True, max(0, limit - len(dq))

    def reset(self) -> None:
        with self._lock:
            self._buckets.clear()
