"""Tests for duplicate detection, triage gate, and paired hypothesis experiment."""

from vri.config import Settings
from vri.experiments import run_paired_hypothesis_experiment
from vri.pipeline.stage8_eval import evaluate_video_and_route
from vri.schemas.v1 import (
    AccessMethod,
    CreativeInterpretation,
    HumanReviewDecision,
    NarrativeRole,
    ObservableFacts,
    PermissionStatus,
    SceneSequenceV1,
    SourcePlatform,
    SourceProvenance,
    TriageDecision,
    VideoV1,
)


def _sample_video(vid: str, perm: PermissionStatus) -> tuple[VideoV1, list[SceneSequenceV1]]:
    video = VideoV1(
        video_id=vid,
        owner_id="usr_1",
        source_platform=SourcePlatform.DIRECT_UPLOAD,
        title="Sample SaaS Walkthrough",
        duration_seconds=12.0,
        width=1920,
        height=1080,
        provenance=SourceProvenance(
            access_method=AccessMethod.AUTHORIZED_UPLOAD,
            permission_status=perm,
        ),
        full_transcript="Watch how fast you can triage alerts.",
    )
    seq1 = SceneSequenceV1(
        sequence_id=f"{vid}_s1",
        video_id=vid,
        sequence_index=0,
        start_time=0.0,
        end_time=4.0,
        duration_seconds=4.0,
        observable_facts=ObservableFacts(
            shot_description="Dark UI reveal",
            ui_presentation="Structured interface layout",
            zoom_effects="progressive_push_in",
            cursor_treatment="animated_pointer_focus",
        ),
        creative_interpretation=CreativeInterpretation(
            narrative_role=NarrativeRole.HOOK,
            communication_goal="Grab attention",
            techniques=["progressive_push_in", "animated_pointer_focus"],
            why_it_works="High focal contrast",
            reusability_guidance="Reuse 4s hook",
            limitations_and_failure_cases="Avoid dense tables",
            confidence=0.88,
        ),
    )
    seq2 = SceneSequenceV1(
        sequence_id=f"{vid}_s2",
        video_id=vid,
        sequence_index=1,
        start_time=4.0,
        end_time=12.0,
        duration_seconds=8.0,
        observable_facts=ObservableFacts(
            shot_description="Workflow demo",
            ui_presentation="Structured interface layout",
            zoom_effects="subtle_focus_crop",
            cursor_treatment="animated_pointer_focus",
        ),
        creative_interpretation=CreativeInterpretation(
            narrative_role=NarrativeRole.DEMONSTRATION,
            communication_goal="Show step",
            techniques=["subtle_focus_crop"],
            why_it_works="Clear cause and effect",
            reusability_guidance="Isolate single UI flow",
            limitations_and_failure_cases="Avoid tiny text",
            confidence=0.86,
        ),
    )
    return video, [seq1, seq2]


def test_evaluation_triage_auto_approve_admin_review_and_duplicate_reject() -> None:
    settings = Settings(env="test", database_url="sqlite:///:memory:")
    video, seqs = _sample_video("vid_high", PermissionStatus.USER_AUTHORIZED)

    # High quality + novel + authorized -> auto_approve
    ev_approve = evaluate_video_and_route(
        video=video,
        sequences=seqs,
        max_corpus_similarity=0.15,
        duplicate_of_video_id=None,
        settings=settings,
    )
    assert ev_approve.triage_decision == TriageDecision.AUTO_APPROVE
    assert ev_approve.human_review_decision == HumanReviewDecision.NOT_REQUIRED

    # Near duplicate -> auto_reject with duplicate_reference flag
    ev_dup = evaluate_video_and_route(
        video=video,
        sequences=seqs,
        max_corpus_similarity=0.96,
        duplicate_of_video_id="vid_existing",
        settings=settings,
    )
    assert ev_dup.triage_decision == TriageDecision.AUTO_REJECT
    assert "duplicate_reference" in ev_dup.hard_rejection_flags

    # Public metadata only (borderline rights) -> routed to /admin/review
    vid_border, seq_border = _sample_video("vid_border", PermissionStatus.PUBLIC_METADATA_ONLY)
    ev_review = evaluate_video_and_route(
        video=vid_border,
        sequences=seq_border,
        max_corpus_similarity=0.2,
        duplicate_of_video_id=None,
        settings=settings,
    )
    assert ev_review.triage_decision == TriageDecision.ADMIN_REVIEW
    assert ev_review.human_review_decision == HumanReviewDecision.PENDING


def test_paired_hypothesis_experiment_proves_reference_advantage() -> None:
    report = run_paired_hypothesis_experiment()
    assert report.total_pairs == 3
    assert report.reference_enabled_wins == 3
    assert report.baseline_wins == 0
    assert report.mean_reference_enabled_score > report.mean_baseline_score
    assert report.mean_delta > 0.25
    for pair in report.pairs:
        assert len(pair.references_used) >= 1
