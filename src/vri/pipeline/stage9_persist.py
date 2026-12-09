"""Pipeline Stage 9: Persistence, Credit Settlement, and Consent-Gated Shared Promotion."""

import uuid

from vri.billing import BillingService
from vri.config import Settings
from vri.schemas.v1 import (
    AnalysisJob,
    ContributionConsent,
    EvaluationV1,
    HumanReviewDecision,
    PermissionStatus,
    SceneSequenceV1,
    TriageDecision,
    VideoV1,
    Visibility,
)
from vri.storage.base import Repository


def is_evaluation_approved(evaluation: EvaluationV1) -> bool:
    if evaluation.triage_decision == TriageDecision.AUTO_APPROVE:
        return True
    if evaluation.human_review_decision in {
        HumanReviewDecision.APPROVED,
        HumanReviewDecision.EDITED_AND_APPROVED,
    }:
        return True
    return False


def can_promote_to_shared(
    video: VideoV1,
    evaluation: EvaluationV1,
    consent: ContributionConsent | None,
) -> bool:
    if consent is None or not consent.opted_in or not consent.rights_confirmed:
        return False
    if video.provenance.permission_status in {
        PermissionStatus.RESTRICTED,
        PermissionStatus.TAKEDOWN_REMOVED,
    }:
        return False
    return is_evaluation_approved(evaluation)


def apply_consent_and_promotion(
    *,
    repo: Repository,
    billing: BillingService,
    settings: Settings,
    video_id: str,
    user_id: str,
    opted_in: bool,
    rights_confirmed: bool,
) -> tuple[VideoV1, ContributionConsent, bool]:
    """Record explicit consent and promote to shared corpus ONLY if approved & eligible."""
    video = repo.get_video(video_id)
    if video is None:
        raise KeyError(f"Video not found: {video_id}")
    if video.owner_id != user_id:
        raise PermissionError("Only the submitting owner may grant contribution consent.")

    evaluation = repo.get_evaluation_for_video(video_id)
    existing = repo.get_consent_for_video(video_id)

    consent = ContributionConsent(
        consent_id=existing.consent_id if existing else f"cns_{uuid.uuid4().hex[:14]}",
        video_id=video_id,
        user_id=user_id,
        opted_in=opted_in,
        rights_confirmed=rights_confirmed,
        reward_credits_granted=existing.reward_credits_granted if existing else 0,
    )

    promoted = False
    if evaluation is not None and can_promote_to_shared(video, evaluation, consent):
        video.visibility = Visibility.SHARED
        repo.save_video(video)
        if consent.reward_credits_granted == 0:
            reward = settings.contribute_reward_credits
            billing.grant_contribution_reward(user_id=user_id, video_id=video_id, credits=reward)
            consent.reward_credits_granted = reward
        promoted = True
    elif not opted_in and video.visibility == Visibility.SHARED:
        video.visibility = Visibility.PRIVATE
        repo.save_video(video)

    repo.save_consent(consent)
    return video, consent, promoted


def persist_pipeline_outputs(
    *,
    repo: Repository,
    billing: BillingService,
    settings: Settings,
    job: AnalysisJob,
    video: VideoV1,
    sequences: list[SceneSequenceV1],
    video_vector: list[float],
    sequence_vectors: list[list[float]],
    evaluation: EvaluationV1,
    opt_in_contribute: bool,
    rights_confirmed: bool,
) -> tuple[VideoV1, EvaluationV1, ContributionConsent | None]:
    """Stage 9: Save private report first, settle credits, and promote only if consented & approved."""
    # Always deliver private (or team) report regardless of shared dataset outcome
    repo.save_video(video)
    repo.save_video_embedding(video.video_id, video_vector)
    repo.save_sequences(video.video_id, sequences)
    for seq, vec in zip(sequences, sequence_vectors):
        repo.save_sequence_embedding(seq.sequence_id, video.video_id, vec)
    repo.save_evaluation(evaluation)

    actual_cost = billing.settle_analysis_credits(
        user_id=job.owner_id,
        job_id=job.job_id,
        processing_mode=job.processing_mode,
        duration_seconds=video.duration_seconds,
        reserved_amount=job.credits_reserved,
    )
    job.credits_settled = actual_cost
    repo.save_job(job)

    consent: ContributionConsent | None = None
    if opt_in_contribute:
        video, consent, _ = apply_consent_and_promotion(
            repo=repo,
            billing=billing,
            settings=settings,
            video_id=video.video_id,
            user_id=job.owner_id,
            opted_in=True,
            rights_confirmed=rights_confirmed,
        )

    return video, evaluation, consent
