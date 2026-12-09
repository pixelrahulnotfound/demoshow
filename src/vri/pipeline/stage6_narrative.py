"""Pipeline Stage 6: Narrative Structure Inference (non-rigid role & audio mode detection)."""

from vri.pipeline.stage3_segment import SegmentCandidate
from vri.schemas.v1 import (
    AudioEventType,
    AudioStorytellingMode,
    NarrativeRole,
    ObservableFacts,
)

_ROLE_KEYWORDS: dict[NarrativeRole, tuple[str, ...]] = {
    NarrativeRole.HOOK: ("imagine", "meet", "introducing", "tired of", "what if", "stop wasting", "fast"),
    NarrativeRole.PROBLEM: ("problem", "manual", "slow", "broken", "hours", "fragmented", "pain", "struggle"),
    NarrativeRole.REVEAL: ("now", "with ", "launch", "workspace", "instant", "automate", "one click", "reveal"),
    NarrativeRole.DEMONSTRATION: ("click", "select", "drag", "deploy", "run", "workflow", "step", "filter", "dashboard"),
    NarrativeRole.BENEFIT_PROOF: ("faster", "save", "%", "trusted", "customers", "latency", "accuracy", "hours saved"),
    NarrativeRole.CLOSE: ("try", "start free", "sign up", "get started", "book a demo", "visit", ".com", ".io"),
}


def infer_audio_storytelling_mode(facts: ObservableFacts) -> AudioStorytellingMode:
    has_voiceover = any(e.event_type == AudioEventType.VOICEOVER for e in facts.audio_events)
    has_music = any(e.event_type == AudioEventType.MUSIC for e in facts.audio_events)
    has_transcript = any(t.text.strip() for t in facts.transcript_segments)
    has_text_ui = "title" in facts.ui_presentation.lower() or bool(facts.typography and "minimal" not in facts.typography.lower())

    if (has_voiceover or has_transcript) and has_text_ui:
        return AudioStorytellingMode.HYBRID
    if has_voiceover or has_transcript:
        return AudioStorytellingMode.VOICEOVER_LED
    if has_music:
        return AudioStorytellingMode.MUSIC_LED
    if has_text_ui:
        return AudioStorytellingMode.TEXT_LED
    return AudioStorytellingMode.SILENT


def infer_narrative_roles(
    segments: list[SegmentCandidate],
    facts_list: list[ObservableFacts],
    total_duration: float,
) -> list[tuple[NarrativeRole, AudioStorytellingMode]]:
    """Stage 6: Infer narrative role & audio mode per segment without forcing rigid templates."""
    total = max(1, len(segments))
    results: list[tuple[NarrativeRole, AudioStorytellingMode]] = []

    for idx, (seg, facts) in enumerate(zip(segments, facts_list)):
        audio_mode = infer_audio_storytelling_mode(facts)
        text = " ".join(t.text.lower() for t in facts.transcript_segments)

        # Keyword evidence first
        matched_role: NarrativeRole | None = None
        for role, keywords in _ROLE_KEYWORDS.items():
            if any(kw in text for kw in keywords):
                matched_role = role
                break

        if matched_role is None:
            # Structural temporal priors (flexible for 1-segment or multi-segment videos)
            rel_mid = ((seg.start_time + seg.end_time) / 2.0) / max(0.5, total_duration)
            if total == 1:
                matched_role = NarrativeRole.DEMONSTRATION
            elif idx == 0 and rel_mid < 0.25:
                matched_role = NarrativeRole.HOOK
            elif idx == total - 1 and rel_mid > 0.78:
                matched_role = NarrativeRole.CLOSE
            elif seg.zoom_delta > 0.03 or "reveal" in facts.zoom_effects:
                matched_role = NarrativeRole.REVEAL
            elif rel_mid < 0.35:
                matched_role = NarrativeRole.PROBLEM
            elif rel_mid > 0.72:
                matched_role = NarrativeRole.BENEFIT_PROOF
            else:
                matched_role = NarrativeRole.DEMONSTRATION

        results.append((matched_role, audio_mode))

    return results
