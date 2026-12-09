"""Pipeline Stage 7: Creative Abstraction (transferable principles & failure cases)."""

from vri.pipeline.stage1_validation import ValidatedSource
from vri.pipeline.stage3_segment import SegmentCandidate
from vri.schemas.v1 import (
    AudioStorytellingMode,
    CreativeInterpretation,
    NarrativeRole,
    ObservableFacts,
    SceneSequenceV1,
)


def build_creative_sequences(
    *,
    video_id: str,
    source: ValidatedSource,
    segments: list[SegmentCandidate],
    facts_list: list[ObservableFacts],
    narrative_pairs: list[tuple[NarrativeRole, AudioStorytellingMode]],
    product_category: str,
) -> list[SceneSequenceV1]:
    """Stage 7: Synthesize reusable creative abstractions from observable facts & narrative roles."""
    sequences: list[SceneSequenceV1] = []

    for idx, (seg, facts, (role, audio_mode)) in enumerate(
        zip(segments, facts_list, narrative_pairs)
    ):
        techniques: list[str] = []
        if facts.zoom_effects != "none":
            techniques.append(facts.zoom_effects)
        if facts.camera_movement != "locked_frame":
            techniques.append(facts.camera_movement)
        if facts.cursor_treatment != "none":
            techniques.append(facts.cursor_treatment)
        if facts.transitions != "hard_cut":
            techniques.append(facts.transitions)
        if facts.motion_graphics != "none":
            techniques.append("motion_graphics_overlay")
        if not techniques:
            techniques.append("clean_static_framing")

        tags = sorted(
            {
                product_category.lower(),
                role.value,
                audio_mode.value,
                *techniques,
            }
        )

        goal_map = {
            NarrativeRole.HOOK: "Capture immediate attention and establish product stakes within seconds.",
            NarrativeRole.PROBLEM: "Make the manual or fragmented status quo feel concrete before introducing the UI.",
            NarrativeRole.REVEAL: "Deliver an unmistakable visual payoff introducing the product workspace.",
            NarrativeRole.DEMONSTRATION: "Show one focused workflow step clearly so viewers follow cause and effect.",
            NarrativeRole.BENEFIT_PROOF: "Anchor functional claims in measurable outcomes or visible completion states.",
            NarrativeRole.CLOSE: "Resolve momentum into a clear brand lockup and single next-step CTA.",
            NarrativeRole.TRANSITION: "Bridge context cleanly without disorienting the viewer.",
            NarrativeRole.OTHER: "Support pacing and visual continuity.",
        }

        why_parts = [f"Paces the {role.value} beat over {seg.duration_seconds:.1f}s"]
        if facts.zoom_effects != "none":
            why_parts.append(f"uses {facts.zoom_effects.replace('_', ' ')} to direct viewer attention")
        if facts.visual_hierarchy:
            why_parts.append(f"and relies on {facts.visual_hierarchy.lower()}")
        why_it_works = "; ".join(why_parts) + "."

        reusability = (
            f"Transfer the {seg.duration_seconds:.1f}s beat length and {', '.join(techniques[:2])} "
            f"to a {product_category} {role.value} scene by isolating one primary UI state per beat."
        )
        limitations = (
            "Fails if the target UI has dense micro-copy without zooming/cropping, "
            "or if voiceover speed outpaces on-screen state changes."
        )

        confidence = 0.84 if facts.transcript_segments else 0.74
        if source.local_media_path is None:
            confidence = min(confidence, 0.68)

        interpretation = CreativeInterpretation(
            narrative_role=role,
            communication_goal=goal_map[role],
            audio_storytelling_mode=audio_mode,
            techniques=techniques,
            tags=tags,
            why_it_works=why_it_works,
            attention_direction=(
                f"Directed via {facts.cursor_treatment} and {facts.zoom_effects}"
                if facts.cursor_treatment != "none" or facts.zoom_effects != "none"
                else "Centered composition with clean negative space"
            ),
            reusability_guidance=reusability,
            limitations_and_failure_cases=limitations,
            confidence=round(confidence, 2),
        )

        sequences.append(
            SceneSequenceV1(
                sequence_id=f"{video_id}_seq_{idx:02d}",
                video_id=video_id,
                sequence_index=idx,
                start_time=seg.start_time,
                end_time=seg.end_time,
                duration_seconds=seg.duration_seconds,
                observable_facts=facts,
                creative_interpretation=interpretation,
            )
        )

    return sequences
