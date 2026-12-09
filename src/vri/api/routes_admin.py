"""Admin Review Queue API (/v1/admin/review) and Takedown Resolution."""

from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, status

from vri.api.deps import AppServices, get_services, require_admin
from vri.auth import AuthenticatedPrincipal
from vri.pipeline import apply_consent_and_promotion
from vri.schemas.api import AdminReviewActionRequest, TakedownResolveRequest
from vri.schemas.v1 import (
    HumanReviewDecision,
    PermissionStatus,
    TakedownStatus,
    Visibility,
)

router = APIRouter(prefix="/v1/admin", tags=["admin"])


@router.get("/review")
def list_review_queue(
    include_resolved: bool = False,
    _admin: AuthenticatedPrincipal = Depends(require_admin),
    services: AppServices = Depends(get_services),
) -> list[dict]:
    items = services.repo.list_admin_review_queue(include_resolved=include_resolved)
    return [
        {
            "video": video.model_dump(mode="json"),
            "evaluation": evaluation.model_dump(mode="json"),
            "sequences_count": len(services.repo.get_sequences_for_video(video.video_id)),
            "consent": (
                c.model_dump(mode="json")
                if (c := services.repo.get_consent_for_video(video.video_id))
                else None
            ),
        }
        for video, evaluation in items
    ]


@router.post("/review/{video_id}")
def resolve_review_item(
    video_id: str,
    payload: AdminReviewActionRequest,
    admin: AuthenticatedPrincipal = Depends(require_admin),
    services: AppServices = Depends(get_services),
) -> dict:
    video = services.repo.get_video(video_id)
    evaluation = services.repo.get_evaluation_for_video(video_id)
    if video is None or evaluation is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Review item not found.")

    # Optional annotation edits before approval
    if payload.decision == "edited_and_approved":
        sequences = services.repo.get_sequences_for_video(video_id)
        for seq in sequences:
            if payload.edited_tags is not None:
                seq.creative_interpretation.tags = payload.edited_tags
            if payload.edited_techniques is not None:
                seq.creative_interpretation.techniques = payload.edited_techniques
            if payload.edited_why_it_works is not None:
                seq.creative_interpretation.why_it_works = payload.edited_why_it_works
        services.repo.save_sequences(video_id, sequences)

    evaluation.human_review_decision = HumanReviewDecision(payload.decision)
    evaluation.human_reviewer_id = admin.user.user_id
    evaluation.human_review_notes = payload.notes
    evaluation.reviewed_at = datetime.now(timezone.utc)
    services.repo.save_evaluation(evaluation)

    promoted = False
    reward = 0
    consent = services.repo.get_consent_for_video(video_id)
    if consent and consent.opted_in and consent.rights_confirmed:
        video, consent, promoted = apply_consent_and_promotion(
            repo=services.repo,
            billing=services.billing,
            settings=services.settings,
            video_id=video_id,
            user_id=video.owner_id,
            opted_in=True,
            rights_confirmed=True,
        )
        reward = consent.reward_credits_granted

    return {
        "video_id": video_id,
        "human_review_decision": evaluation.human_review_decision.value,
        "visibility": video.visibility.value,
        "promoted_to_shared": promoted,
        "reward_credits_granted": reward,
    }


@router.get("/takedowns")
def list_takedowns_admin(
    status_filter: str | None = None,
    _admin: AuthenticatedPrincipal = Depends(require_admin),
    services: AppServices = Depends(get_services),
) -> list[dict]:
    return [t.model_dump(mode="json") for t in services.repo.list_takedowns(status=status_filter)]


@router.post("/takedowns/{takedown_id}/resolve")
def resolve_takedown(
    takedown_id: str,
    payload: TakedownResolveRequest,
    admin: AuthenticatedPrincipal = Depends(require_admin),
    services: AppServices = Depends(get_services),
) -> dict:
    report = services.repo.get_takedown(takedown_id)
    if report is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Takedown report not found.")

    removed_video_ids: list[str] = []
    if payload.status == TakedownStatus.REMOVED:
        targets = []
        if report.target_video_id:
            v = services.repo.get_video(report.target_video_id)
            if v:
                targets.append(v)
        if report.target_source_url:
            targets.extend(services.repo.find_videos_by_source_url(report.target_source_url))
        seen = set()
        for v in targets:
            if v.video_id in seen:
                continue
            seen.add(v.video_id)
            services.repo.update_video_visibility(
                v.video_id,
                Visibility.PRIVATE,
                permission_status=PermissionStatus.TAKEDOWN_REMOVED.value,
            )
            removed_video_ids.append(v.video_id)

    report.status = payload.status
    report.resolution_notes = payload.resolution_notes
    report.resolved_by = admin.user.user_id
    report.resolved_at = datetime.now(timezone.utc)
    services.repo.save_takedown(report)
    return {
        "takedown_id": report.takedown_id,
        "status": report.status.value,
        "removed_video_ids": removed_video_ids,
    }
