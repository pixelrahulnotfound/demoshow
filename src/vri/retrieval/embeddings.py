"""Embedding adapter: OpenAI/BYOK embeddings with deterministic hashed semantic projection fallback."""

import hashlib
import re

import httpx
import numpy as np

from vri.config import Settings
from vri.schemas.v1 import SceneSequenceV1, VideoV1
from vri.security import redact_exception

_TOKEN_RE = re.compile(r"[a-z0-9_]+")


def deterministic_text_embedding(text: str, dim: int = 128) -> list[float]:
    """Deterministic L2-normalized dense semantic embedding via signed unigram+bigram hashing."""
    vec = np.zeros(dim, dtype=np.float32)
    tokens = _TOKEN_RE.findall(text.lower())
    if not tokens:
        vec[0] = 1.0
        return vec.tolist()

    grams: list[tuple[str, float]] = [(tok, 1.0) for tok in tokens]
    for i in range(len(tokens) - 1):
        grams.append((f"{tokens[i]}_{tokens[i + 1]}", 1.3))

    for gram, weight in grams:
        digest = hashlib.blake2b(gram.encode("utf-8"), digest_size=8).digest()
        val = int.from_bytes(digest, "little")
        idx = val % dim
        sign = 1.0 if ((val >> 17) & 1) == 0 else -1.0
        vec[idx] += sign * weight

    norm = float(np.linalg.norm(vec))
    if norm > 1e-12:
        vec /= norm
    return vec.tolist()


def embed_text(
    text: str,
    settings: Settings,
    *,
    byok_key: str | None = None,
) -> list[float]:
    """Embed text using OpenAI embeddings if configured, else deterministic local projection."""
    effective_key = byok_key or (
        settings.managed_openai_api_key.get_secret_value()
        if settings.managed_openai_api_key
        else None
    )
    if effective_key:
        try:
            resp = httpx.post(
                "https://api.openai.com/v1/embeddings",
                headers={"Authorization": f"Bearer {effective_key}"},
                json={
                    "model": settings.embedding_model,
                    "input": text[:8000],
                    "dimensions": settings.embedding_dim,
                },
                timeout=20.0,
            )
            resp.raise_for_status()
            data = resp.json()["data"][0]["embedding"]
            arr = np.asarray(data, dtype=np.float32)
            norm = float(np.linalg.norm(arr))
            if norm > 1e-12:
                arr /= norm
            return arr.tolist()
        except Exception as exc:
            if not settings.allow_local_inference_fallback:
                raise RuntimeError(redact_exception(exc, extra_secrets=(effective_key,))) from exc

    return deterministic_text_embedding(text, dim=settings.embedding_dim)


def sequence_to_embedding_text(video: VideoV1, seq: SceneSequenceV1) -> str:
    """Build rich semantic text representation of a timestamped sequence."""
    facts = seq.observable_facts
    interp = seq.creative_interpretation
    transcript = " ".join(t.text for t in facts.transcript_segments)
    return " | ".join(
        part
        for part in (
            f"title:{video.title}",
            f"category:{video.product_category}",
            f"type:{video.video_type}",
            f"role:{interp.narrative_role.value}",
            f"audio:{interp.audio_storytelling_mode.value}",
            f"shot:{facts.shot_description}",
            f"ui:{facts.ui_presentation}",
            f"camera:{facts.camera_movement}",
            f"zoom:{facts.zoom_effects}",
            f"transitions:{facts.transitions}",
            f"cursor:{facts.cursor_treatment}",
            f"techniques:{' '.join(interp.techniques)}",
            f"goal:{interp.communication_goal}",
            f"why:{interp.why_it_works}",
            f"transcript:{transcript}",
        )
        if part
    )


def video_to_embedding_text(video: VideoV1, sequences: list[SceneSequenceV1]) -> str:
    seq_summary = " ".join(
        f"{s.creative_interpretation.narrative_role.value} {' '.join(s.creative_interpretation.techniques)}"
        for s in sequences
    )
    return " | ".join(
        (
            video.title,
            video.product_category,
            video.video_type,
            video.full_transcript[:2000],
            seq_summary,
        )
    )
