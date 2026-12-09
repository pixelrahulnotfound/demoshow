"""Pipeline Stage 8: Multi-dimensional Evaluation, Duplicate Detection, and Review Triage."""

import uuid

from vri.config import Settings
from vri.schemas.v1 import (
    AccessMethod,
    EvaluationV1,
    HumanReviewDecision,
    PermissionStatus,
    SceneSequenceV1,
    TriageDecision,
    VideoV1,
)
from vri.security import screen_content_safety


def evaluate_video_and_route(
    *,
    video: VideoV1,
    sequences: list[SceneSequenceV1],
    max_corpus_similarity: float,
    duplicate_of_video_id: str | None,
    settings: Settings,
) -> EvaluationV1:
    """Stage 8: Compute distinct evaluation dimensions, check duplicates, and triage."""
    hard_flags: list[str] = []

    # 1. Rights eligibility
    if video.provenance.permission_status in {
        PermissionStatus.RESTRICTED,
        PermissionStatus.TAKEDOWN_REMOVED,
    }:
        rights_score = 0.0
        hard_flags.append("rights_ineligible")
    elif video.provenance.permission_status == PermissionStatus.USER_AUTHORIZED:
        rights_score = 0.95
    elif video.provenance.permission_status == PermissionStatus.TEAM_LICENSED:
        rights_score = 0.85
    else:
        rights_score = 0.65

    # 2. Safety check across title and transcript
    safety = screen_content_safety(video.title, video.full_transcript)
    if not safety.passed:
        hard_flags.extend(safety.flags)

    # 3. Completeness & confidence
    if not sequences or video.duration_seconds <= 0.0:
        completeness = 0.1
        confidence = 0.1
        hard_flags.append("corrupted_or_empty_media")
    else:
        has_transcript = bool(video.full_transcript.strip())
        avg_conf = sum(s.creative_interpretation.confidence for s in sequences) / len(sequences)
        has_local_media = video.provenance.access_method == AccessMethod.AUTHORIZED_UPLOAD
        completeness = min(
            1.0,
            0.45
            + (0.2 if len(sequences) >= 2 else 0.08)
            + (0.2 if has_transcript else 0.05)
            + (0.15 if has_local_media else 0.0),
        )
        confidence = round(avg_conf, 3)
        if completeness < 0.4:
            hard_flags.append("low_completeness")

    # 4. Duplicate check
    if max_corpus_similarity >= settings.duplicate_similarity_threshold and duplicate_of_video_id:
        hard_flags.append("duplicate_reference")
    novelty = round(max(0.0, 1.0 - max_corpus_similarity), 3)

    # 5. Distinct creative dimensions
    has_hd = video.width >= 1280 or video.height >= 720
    production_quality = round(0.82 if has_hd else 0.64, 3)

    distinct_roles = {s.creative_interpretation.narrative_role for s in sequences}
    storytelling = round(min(1.0, 0.52 + 0.12 * len(distinct_roles)), 3)

    ui_focused = sum(
        1 for s in sequences if "interface" in s.observable_facts.ui_presentation.lower()
    )
    product_clarity = round(min(1.0, 0.55 + (0.3 * ui_focused / max(1, len(sequences)))), 3)

    motion_rich = sum(
        1
        for s in sequences
        if s.observable_facts.zoom_effects != "none"
        or s.observable_facts.cursor_treatment != "none"
    )
    motion_exec = round(min(1.0, 0.52 + (0.35 * motion_rich / max(1, len(sequences)))), 3)

    demo_usefulness = round((product_clarity + storytelling) / 2.0, 3)
    reusability = round(
        min(
            1.0,
            0.55
            + 0.1 * len({t for s in sequences for t in s.creative_interpretation.techniques}),
        ),
        3,
    )

    overall_quality = round(
        (
            0.18 * production_quality
            + 0.18 * storytelling
            + 0.22 * product_clarity
            + 0.14 * motion_exec
            + 0.16 * demo_usefulness
            + 0.12 * reusability
        ),
        3,
    )
    contribution_value = round(
        0.45 * overall_quality + 0.25 * novelty + 0.15 * completeness + 0.15 * rights_score,
        3,
    )

    # Hybrid triage routing
    if hard_flags or overall_quality < settings.eval_auto_reject_threshold:
        triage = TriageDecision.AUTO_REJECT
        human_decision = HumanReviewDecision.NOT_REQUIRED
    elif (
        overall_quality >= settings.eval_auto_approve_threshold
        and contribution_value >= 0.72
        and rights_score >= 0.85
        and confidence >= 0.72
        and novelty >= 0.25
    ):
        triage = TriageDecision.AUTO_APPROVE
        human_decision = HumanReviewDecision.NOT_REQUIRED
    else:
        triage = TriageDecision.ADMIN_REVIEW
        human_decision = HumanReviewDecision.PENDING

    explanations = {
        "production_quality": f"Resolution {video.width}x{video.height} at {video.fps}fps.",
        "storytelling": f"{len(distinct_roles)} distinct narrative roles across {len(sequences)} sequences.",
        "product_clarity": f"{ui_focused}/{len(sequences)} sequences exhibit clear UI/product framing.",
        "motion_design_execution": f"{motion_rich}/{len(sequences)} sequences use intentional zoom/cursor motion cues.",
        "novelty": f"Max similarity to existing shared corpus is {max_corpus_similarity:.2f}.",
        "rights_eligibility": f"Permission status: {video.provenance.permission_status.value}.",
    }

    return EvaluationV1(
        evaluation_id=f"eval_{uuid.uuid4().hex[:14]}",
        video_id=video.video_id,
        production_quality=production_quality,
        storytelling=storytelling,
        product_clarity=product_clarity,
        motion_design_execution=motion_exec,
        demonstration_usefulness=demo_usefulness,
        reusability=reusability,
        novelty=novelty,
        annotation_completeness=round(completeness, 3),
        annotation_confidence=round(confidence, 3),
        rights_eligibility=rights_score,
        overall_quality_score=overall_quality,
        contribution_value_score=contribution_value,
        max_corpus_similarity=round(max_corpus_similarity, 4),
        duplicate_of_video_id=duplicate_of_video_id,
        dimension_explanations=explanations,
        hard_rejection_flags=sorted(set(hard_flags)),
        triage_decision=triage,
        human_review_decision=human_decision,
    )
