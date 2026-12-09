"""Pipeline Stage 5: Visual Analysis Adapter (Observable Facts strictly separated from Interpretations)."""

import base64
import json

import cv2
import httpx

from vri.config import Settings
from vri.pipeline.stage1_validation import ValidatedSource
from vri.pipeline.stage2_media import PreparedMedia
from vri.pipeline.stage3_segment import SegmentCandidate
from vri.pipeline.stage4_audio import AudioAnalysisResult
from vri.schemas.v1 import ObservableFacts
from vri.security import redact_exception


def _encode_midpoint_frame_jpeg(media_path, timestamp: float) -> str | None:
    if not media_path or not media_path.exists():
        return None
    cap = cv2.VideoCapture(str(media_path))
    if not cap.isOpened():
        return None
    try:
        cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, timestamp * 1000.0))
        ok, frame = cap.read()
        if not ok:
            return None
        resized = cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA)
        ok_enc, buf = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
        if not ok_enc:
            return None
        return base64.b64encode(buf.tobytes()).decode("ascii")
    finally:
        cap.release()


def _call_vlm_for_facts(
    *,
    api_key: str,
    model: str,
    title: str,
    segment: SegmentCandidate,
    transcript_text: str,
    frame_b64: str | None,
) -> dict | None:
    """Call Vision-Language Model with ephemeral key (never persisted/logged) for observable facts."""
    prompt = (
        f"Analyze segment {segment.start_time:.2f}s-{segment.end_time:.2f}s of product video '{title}'. "
        f"Transcript in window: '{transcript_text}'. "
        "Return strict JSON with ONLY observable visual facts (no creative opinion): "
        "keys: shot_description, ui_presentation, camera_movement, zoom_effects, transitions, "
        "motion_graphics, typography, visual_hierarchy, cursor_treatment, callouts (list of strings)."
    )
    content: list[dict] = [{"type": "text", "text": prompt}]
    if frame_b64:
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{frame_b64}", "detail": "low"},
            }
        )
    try:
        resp = httpx.post(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {api_key}"},
            json={
                "model": model,
                "messages": [{"role": "user", "content": content}],
                "response_format": {"type": "json_object"},
                "max_tokens": 350,
            },
            timeout=30.0,
        )
        resp.raise_for_status()
        raw = resp.json()["choices"][0]["message"]["content"]
        return json.loads(raw)
    except Exception as exc:
        raise RuntimeError(redact_exception(exc, extra_secrets=(api_key,))) from exc


def analyze_visual_segments(
    source: ValidatedSource,
    media: PreparedMedia,
    segments: list[SegmentCandidate],
    audio: AudioAnalysisResult,
    settings: Settings,
    *,
    byok_vlm_key: str | None = None,
) -> tuple[list[ObservableFacts], str]:
    """Stage 5: Extract observable visual facts per segment (VLM managed/BYOK or OpenCV heuristics)."""
    effective_key = byok_vlm_key or (
        settings.managed_vlm_api_key.get_secret_value()
        if settings.managed_vlm_api_key
        else None
    )
    vlm_version = settings.vlm_model if effective_key else f"{settings.vlm_model}-cv-heuristic"

    facts_list: list[ObservableFacts] = []
    for seg in segments:
        seg_audio = [
            e
            for e in audio.audio_events
            if e.start_time < seg.end_time and e.end_time > seg.start_time
        ]
        seg_transcript = [
            t
            for t in audio.transcript_segments
            if t.start_time < seg.end_time and t.end_time > seg.start_time
        ]
        transcript_text = " ".join(t.text for t in seg_transcript).strip()

        vlm_data: dict | None = None
        if effective_key:
            mid = (seg.start_time + seg.end_time) / 2.0
            frame_b64 = _encode_midpoint_frame_jpeg(media.media_path, mid)
            try:
                vlm_data = _call_vlm_for_facts(
                    api_key=effective_key,
                    model=settings.vlm_model,
                    title=source.title,
                    segment=seg,
                    transcript_text=transcript_text,
                    frame_b64=frame_b64,
                )
            except Exception:
                if not settings.allow_local_inference_fallback:
                    raise
                vlm_version = f"{settings.vlm_model}-cv-fallback"

        if vlm_data:
            facts = ObservableFacts(
                shot_description=str(vlm_data.get("shot_description") or f"Visual sequence {seg.sequence_index + 1}"),
                ui_presentation=str(vlm_data.get("ui_presentation") or ""),
                keyframe_refs=seg.keyframe_refs if source.keyframe_retention_permitted else [],
                camera_movement=str(vlm_data.get("camera_movement") or "static"),
                zoom_effects=str(vlm_data.get("zoom_effects") or "none"),
                transitions=str(vlm_data.get("transitions") or seg.transition_type),
                motion_graphics=str(vlm_data.get("motion_graphics") or "none"),
                typography=str(vlm_data.get("typography") or ""),
                color_palette=seg.dominant_colors,
                visual_hierarchy=str(vlm_data.get("visual_hierarchy") or ""),
                cursor_treatment=str(vlm_data.get("cursor_treatment") or "none"),
                callouts=[str(c) for c in (vlm_data.get("callouts") or [])],
                audio_events=seg_audio,
                transcript_segments=seg_transcript,
            )
            facts_list.append(facts)
            continue

        # Observable CV telemetry synthesis (facts strictly grounded in measured frame stats)
        if seg.zoom_delta > 0.03:
            zoom_desc = "progressive_push_in"
            camera_desc = "simulated_push_zoom"
        elif seg.zoom_delta < -0.03:
            zoom_desc = "pull_back_reveal"
            camera_desc = "simulated_pull_out"
        elif seg.motion_score > 0.14:
            zoom_desc = "none"
            camera_desc = "active_pan_or_scroll"
        else:
            zoom_desc = "subtle_focus_crop" if seg.edge_density > 0.18 else "none"
            camera_desc = "locked_frame"

        ui_present = (
            "Structured interface / high-edge UI layout detected"
            if seg.edge_density >= 0.12
            else "Minimalist title card or ambient product canvas"
        )
        hierarchy = (
            "High-contrast dark canvas with bright focal foreground"
            if seg.mean_brightness < 0.35
            else "Light-mode interface canvas with mid-tone focal controls"
        )
        motion_gfx = (
            "Dynamic animated overlay or rapid state transition"
            if seg.motion_score > 0.15
            else "Clean UI state transition"
        )
        cursor = "animated_pointer_focus" if seg.edge_density > 0.16 and seg.motion_score > 0.04 else "none"
        typo = "Crisp sans-serif UI/headline overlay" if seg.edge_density > 0.1 else "Minimal text"

        facts = ObservableFacts(
            shot_description=(
                f"Segment {seg.sequence_index + 1} ({seg.start_time:.1f}s-{seg.end_time:.1f}s): "
                f"{ui_present}; luminance={seg.mean_brightness:.2f}, motion={seg.motion_score:.2f}."
            ),
            ui_presentation=ui_present,
            keyframe_refs=seg.keyframe_refs if source.keyframe_retention_permitted else [],
            camera_movement=camera_desc,
            zoom_effects=zoom_desc,
            transitions=seg.transition_type,
            motion_graphics=motion_gfx,
            typography=typo,
            color_palette=seg.dominant_colors,
            visual_hierarchy=hierarchy,
            cursor_treatment=cursor,
            callouts=["focal_ui_region"] if seg.edge_density > 0.15 else [],
            audio_events=seg_audio,
            transcript_segments=seg_transcript,
        )
        facts_list.append(facts)

    return facts_list, vlm_version
