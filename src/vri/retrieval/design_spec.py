"""Generate structured JSON and Markdown video design specifications from reference IDs."""

from typing import Any

from vri.retrieval.search import DEFAULT_USAGE_RESTRICTIONS, _can_view
from vri.schemas.v1 import SceneSequenceV1, VideoV1
from vri.storage.base import Repository


def export_video_design_spec(
    *,
    repo: Repository,
    reference_ids: list[str],
    target_product: str,
    constraints: dict[str, Any],
    fmt: str,
    viewer_user_id: str | None,
    viewer_team_id: str | None,
) -> dict[str, Any]:
    """Synthesize an adaptable JSON or Markdown video design spec from video or sequence IDs."""
    resolved_sequences: list[tuple[SceneSequenceV1, VideoV1]] = []

    for ref_id in reference_ids:
        seq = repo.get_sequence(ref_id)
        if seq is not None:
            vid = repo.get_video(seq.video_id)
            if vid is None or not _can_view(vid, viewer_user_id, viewer_team_id):
                raise PermissionError(f"Access denied to reference '{ref_id}'.")
            resolved_sequences.append((seq, vid))
            continue

        vid = repo.get_video(ref_id)
        if vid is not None:
            if not _can_view(vid, viewer_user_id, viewer_team_id):
                raise PermissionError(f"Access denied to video '{ref_id}'.")
            seqs = repo.get_sequences_for_video(vid.video_id)
            for s in seqs:
                resolved_sequences.append((s, vid))
            continue

        raise KeyError(f"Reference ID not found: {ref_id}")

    if not resolved_sequences:
        raise ValueError("No sequences available for the requested reference IDs.")

    target_duration = float(constraints.get("target_duration_seconds", 30.0))
    aspect_ratio = str(constraints.get("aspect_ratio", "16:9"))
    audio_preference = str(constraints.get("audio_mode", "hybrid"))

    # Adapt beats proportionally to target duration while preserving creative principles
    raw_total = sum(s.duration_seconds for s, _ in resolved_sequences) or 1.0
    scale = target_duration / raw_total

    beats: list[dict[str, Any]] = []
    cursor_t = 0.0
    attributions: list[dict[str, str]] = []
    seen_videos: set[str] = set()

    for idx, (seq, vid) in enumerate(resolved_sequences):
        beat_dur = round(max(1.5, seq.duration_seconds * scale), 2)
        start_t = round(cursor_t, 2)
        end_t = round(cursor_t + beat_dur, 2)
        cursor_t = end_t

        if vid.video_id not in seen_videos:
            seen_videos.add(vid.video_id)
            attributions.append(
                {
                    "video_id": vid.video_id,
                    "title": vid.title,
                    "source_url": vid.source_url or "",
                    "attribution": vid.provenance.attribution or vid.creator_publisher or "Authorized Contributor",
                }
            )

        facts = seq.observable_facts
        interp = seq.creative_interpretation
        beats.append(
            {
                "beat_index": idx + 1,
                "source_reference_id": seq.sequence_id,
                "source_timestamps": f"{seq.start_time:.2f}s-{seq.end_time:.2f}s",
                "target_window": {"start_time": start_t, "end_time": end_t, "duration_seconds": beat_dur},
                "narrative_role": interp.narrative_role.value,
                "communication_goal": interp.communication_goal,
                "adapted_visual_direction": {
                    "framing": facts.ui_presentation or "Focused product UI stage",
                    "camera_and_zoom": f"{facts.camera_movement} / {facts.zoom_effects}",
                    "transition_in": facts.transitions,
                    "cursor_and_callouts": facts.cursor_treatment,
                    "typography_guidance": facts.typography or "Bold concise headline + subtle sublabel",
                    "hierarchy_pattern": facts.visual_hierarchy,
                },
                "creative_principles_to_adapt": interp.techniques,
                "why_it_works": interp.why_it_works,
                "reusability_guidance": interp.reusability_guidance,
                "pitfalls_to_avoid": interp.limitations_and_failure_cases,
                "confidence": interp.confidence,
            }
        )

    spec_obj = {
        "schema_version": "1.0.0",
        "target_product": target_product,
        "constraints": {
            "target_duration_seconds": round(cursor_t, 2),
            "aspect_ratio": aspect_ratio,
            "audio_mode": audio_preference,
            **constraints,
        },
        "design_principles": [
            "Adapt pacing, attention direction, and reveal mechanics to your own product's UI.",
            "Keep each beat focused on one visual action or state transition.",
            "Never copy copyrighted footage, brand assets, or proprietary copy shot-for-shot.",
        ],
        "beats": beats,
        "source_attributions": attributions,
        "usage_restrictions": DEFAULT_USAGE_RESTRICTIONS,
    }

    if fmt == "markdown":
        lines = [
            f"# Video Design Spec: {target_product}",
            "",
            f"- **Target Duration**: {spec_obj['constraints']['target_duration_seconds']}s | **Aspect Ratio**: `{aspect_ratio}` | **Audio Mode**: `{audio_preference}`",
            f"- **Usage Guardrail**: {DEFAULT_USAGE_RESTRICTIONS}",
            "",
            "## Adapted Sequence Beats",
        ]
        for b in beats:
            w = b["target_window"]
            vd = b["adapted_visual_direction"]
            lines.extend(
                [
                    f"### Beat {b['beat_index']} — `{b['narrative_role'].upper()}` ({w['start_time']}s–{w['end_time']}s)",
                    f"- **Goal**: {b['communication_goal']}",
                    f"- **Visual Direction**: {vd['framing']} | Camera/Zoom: `{vd['camera_and_zoom']}` | Transition: `{vd['transition_in']}`",
                    f"- **Techniques**: {', '.join(b['creative_principles_to_adapt'])}",
                    f"- **Why It Works**: {b['why_it_works']}",
                    f"- **Adaptation Guidance**: {b['reusability_guidance']}",
                    f"- **Avoid**: {b['pitfalls_to_avoid']}",
                    f"- **Reference**: `{b['source_reference_id']}` ({b['source_timestamps']}, confidence {b['confidence']})",
                    "",
                ]
            )
        lines.append("## Source Attributions")
        for attr in attributions:
            lines.append(
                f"- **{attr['title']}** (`{attr['video_id']}`) — {attr['attribution']} {attr['source_url']}"
            )
        return {"format": "markdown", "spec": spec_obj, "markdown": "\n".join(lines)}

    return {"format": "json", "spec": spec_obj}
