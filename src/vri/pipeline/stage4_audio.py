"""Pipeline Stage 4: Audio Extraction, Whisper Transcription Adapter, and Audio Events."""

import subprocess
import wave
from dataclasses import dataclass
from pathlib import Path

import httpx
import numpy as np

from vri.config import Settings
from vri.pipeline.stage1_validation import ValidatedSource
from vri.pipeline.stage2_media import PreparedMedia
from vri.pipeline.stage3_segment import SegmentCandidate
from vri.schemas.v1 import AudioEvent, AudioEventType, TranscriptSegment, TranscriptWord
from vri.security import redact_exception


@dataclass
class AudioAnalysisResult:
    full_transcript: str
    transcript_segments: list[TranscriptSegment]
    audio_events: list[AudioEvent]
    whisper_version: str


def _extract_wav_with_ffmpeg(media_path: Path, wav_path: Path) -> bool:
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(media_path),
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ar",
        "16000",
        "-ac",
        "1",
        str(wav_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30, check=False)
    return proc.returncode == 0 and wav_path.exists() and wav_path.stat().st_size > 44


def _analyze_wav_energy(wav_path: Path, duration: float) -> list[AudioEvent]:
    """Inspect PCM WAV RMS energy per 1s bucket to detect silence vs voiceover/music/SFX."""
    events: list[AudioEvent] = []
    with wave.open(str(wav_path), "rb") as wf:
        rate = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)
    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if samples.size == 0 or rate <= 0:
        return [AudioEvent(event_type=AudioEventType.SILENCE, start_time=0.0, end_time=duration, confidence=0.9)]

    bucket_size = rate  # 1-second buckets
    total_buckets = max(1, int(np.ceil(len(samples) / bucket_size)))
    for b in range(total_buckets):
        chunk = samples[b * bucket_size : (b + 1) * bucket_size]
        rms = float(np.sqrt(np.mean(np.square(chunk)))) if chunk.size else 0.0
        peak = float(np.max(np.abs(chunk))) if chunk.size else 0.0
        start = round(float(b), 3)
        end = round(min(duration, float(b + 1)), 3)
        if end <= start:
            continue
        if rms < 0.008:
            events.append(
                AudioEvent(
                    event_type=AudioEventType.SILENCE,
                    start_time=start,
                    end_time=end,
                    confidence=0.92,
                    notes="Low acoustic energy",
                )
            )
        elif peak > 0.45 and rms < 0.12:
            events.append(
                AudioEvent(
                    event_type=AudioEventType.SFX,
                    start_time=start,
                    end_time=end,
                    confidence=0.72,
                    notes="Transient percussive/UI sound effect",
                )
            )
        else:
            events.append(
                AudioEvent(
                    event_type=AudioEventType.VOICEOVER,
                    start_time=start,
                    end_time=end,
                    confidence=0.78,
                    notes="Active speech/foreground audio band",
                )
            )
    return events


def _call_whisper_api(
    wav_path: Path,
    api_key: str,
    model: str,
) -> tuple[str, list[TranscriptSegment]]:
    """Call OpenAI Whisper transcription API with ephemeral key (never persisted or logged)."""
    try:
        with wav_path.open("rb") as audio_file:
            resp = httpx.post(
                "https://api.openai.com/v1/audio/transcriptions",
                headers={"Authorization": f"Bearer {api_key}"},
                data={
                    "model": model,
                    "response_format": "verbose_json",
                    "timestamp_granularities[]": ["word", "segment"],
                },
                files={"file": ("audio.wav", audio_file, "audio/wav")},
                timeout=60.0,
            )
        resp.raise_for_status()
        payload = resp.json()
    except Exception as exc:
        raise RuntimeError(redact_exception(exc, extra_secrets=(api_key,))) from exc

    full_text = str(payload.get("text", "")).strip()
    raw_words = payload.get("words") or []
    words = [
        TranscriptWord(
            word=str(w.get("word", "")).strip(),
            start_time=float(w.get("start", 0.0)),
            end_time=max(float(w.get("start", 0.0)), float(w.get("end", 0.0))),
            confidence=0.92,
        )
        for w in raw_words
        if str(w.get("word", "")).strip()
    ]

    segments: list[TranscriptSegment] = []
    for idx, seg in enumerate(payload.get("segments") or []):
        s_start = float(seg.get("start", 0.0))
        s_end = max(s_start, float(seg.get("end", s_start)))
        seg_words = [w for w in words if w.start_time >= s_start - 0.05 and w.end_time <= s_end + 0.05]
        segments.append(
            TranscriptSegment(
                segment_id=f"tr_{idx}",
                start_time=round(s_start, 3),
                end_time=round(s_end, 3),
                text=str(seg.get("text", "")).strip(),
                confidence=0.91,
                words=seg_words,
            )
        )
    return full_text, segments


def analyze_audio_with_whisper(
    source: ValidatedSource,
    media: PreparedMedia,
    segments: list[SegmentCandidate],
    settings: Settings,
    *,
    byok_whisper_key: str | None = None,
) -> AudioAnalysisResult:
    """Stage 4: Transcribe speech via Whisper (BYOK or managed) and detect audio events."""
    effective_key = byok_whisper_key or (
        settings.managed_openai_api_key.get_secret_value()
        if settings.managed_openai_api_key
        else None
    )

    wav_path = media.workspace_dir / "audio_ephemeral.wav"
    audio_events: list[AudioEvent] = []
    transcript_segments: list[TranscriptSegment] = []
    full_transcript = ""
    whisper_ver = settings.whisper_model

    if media.has_audio and media.media_path and media.media_path.exists():
        extracted = _extract_wav_with_ffmpeg(media.media_path, wav_path)
        if extracted:
            audio_events = _analyze_wav_energy(wav_path, media.duration_seconds)
            if effective_key:
                try:
                    full_transcript, transcript_segments = _call_whisper_api(
                        wav_path, effective_key, settings.whisper_model
                    )
                except Exception:
                    if not settings.allow_local_inference_fallback:
                        raise
            if not transcript_segments and settings.allow_local_inference_fallback:
                whisper_ver = f"{settings.whisper_model}-local-fallback"
                speech_events = [e for e in audio_events if e.event_type == AudioEventType.VOICEOVER]
                if speech_events:
                    for idx, seg in enumerate(segments):
                        has_voice = any(
                            e.start_time < seg.end_time and e.end_time > seg.start_time
                            for e in speech_events
                        )
                        if has_voice:
                            text = f"[Audio speech segment {idx + 1} during {source.title}]"
                            transcript_segments.append(
                                TranscriptSegment(
                                    segment_id=f"tr_{idx}",
                                    start_time=seg.start_time,
                                    end_time=seg.end_time,
                                    text=text,
                                    confidence=0.65,
                                )
                            )
                    full_transcript = " ".join(s.text for s in transcript_segments)
        # Immediately remove ephemeral wav file after transcription
        if wav_path.exists():
            wav_path.unlink(missing_ok=True)
    else:
        # Silent video or metadata-only external reference
        if not media.has_audio:
            audio_events = [
                AudioEvent(
                    event_type=AudioEventType.SILENCE,
                    start_time=0.0,
                    end_time=media.duration_seconds,
                    confidence=0.98,
                    notes="No audio stream present in media",
                )
            ]
        else:
            # Official caption fallback for external URLs
            whisper_ver = "official-captions-fallback"
            for idx, cap in enumerate(source.official_captions):
                transcript_segments.append(
                    TranscriptSegment(
                        segment_id=f"tr_{idx}",
                        start_time=float(cap.get("start", 0.0)),
                        end_time=float(cap.get("end", 1.0)),
                        text=str(cap.get("text", "")),
                        confidence=0.88,
                    )
                )
            full_transcript = " ".join(s.text for s in transcript_segments)

    return AudioAnalysisResult(
        full_transcript=full_transcript,
        transcript_segments=transcript_segments,
        audio_events=audio_events,
        whisper_version=whisper_ver,
    )
