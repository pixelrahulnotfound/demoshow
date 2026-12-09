"""Video ingestion (authorized upload & supported URL), job status, private reports, and consent."""

import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status

from vri.api.deps import AppServices, get_current_principal, get_services, require_scope
from vri.auth import AuthenticatedPrincipal
from vri.billing import QuotaExceededError
from vri.pipeline import PipelineSubmission, apply_consent_and_promotion
from vri.schemas.api import ContributionConsentRequest, SubmitURLRequest
from vri.schemas.v1 import ProcessingMode, VideoAnalysisReportV1, Visibility
from vri.security import (
    SSRFError,
    UnsupportedSourceError,
    UploadValidationError,
    redact_exception,
    validate_and_parse_video_url,
    validate_video_upload,
)

router = APIRouter(prefix="/v1", tags=["ingestion"])


@router.post("/videos/url", status_code=status.HTTP_202_ACCEPTED)
def submit_video_url(
    payload: SubmitURLRequest,
    principal: AuthenticatedPrincipal = Depends(require_scope("analyze:write")),
    services: AppServices = Depends(get_services),
) -> dict:
    resolve_dns = services.settings.env != "test"
    try:
        validate_and_parse_video_url(payload.url, resolve_dns=resolve_dns)
    except (SSRFError, UnsupportedSourceError) as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))

    job_id = f"job_{uuid.uuid4().hex[:14]}"
    video_id = f"vid_{uuid.uuid4().hex[:14]}"
    submission = PipelineSubmission(
        job_id=job_id,
        video_id=video_id,
        owner_id=principal.user.user_id,
        team_id=principal.user.team_id,
        visibility=payload.visibility,
        product_category=payload.product_category,
        video_type=payload.video_type,
        processing_mode=payload.processing_mode,
        rights_confirmed=payload.rights_confirmed,
        opt_in_contribute=payload.opt_in_contribute,
        attribution=payload.attribution,
        title=payload.title,
        raw_url=payload.url,
        byok_whisper_key=payload.byok_whisper_key,
        byok_vlm_key=payload.byok_vlm_key,
        resolve_dns=resolve_dns,
        fetch_remote_oembed=services.settings.env != "test",
    )
    try:
        job = services.pipeline.enqueue(submission)
    except QuotaExceededError as exc:
        raise HTTPException(status_code=status.HTTP_402_PAYMENT_REQUIRED, detail=str(exc))
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=redact_exception(
                exc,
                extra_secrets=tuple(
                    k for k in (payload.byok_whisper_key, payload.byok_vlm_key) if k
                ),
            ),
        )
    return {"job_id": job.job_id, "video_id": job.video_id, "status": job.status.value}


@router.post("/videos/upload", status_code=status.HTTP_202_ACCEPTED)
async def submit_video_upload(
    file: UploadFile = File(...),
    title: str | None = Form(default=None),
    product_category: str = Form(default="saas"),
    video_type: str = Form(default="product_demo"),
    visibility: Visibility = Form(default=Visibility.PRIVATE),
    processing_mode: ProcessingMode = Form(default=ProcessingMode.MANAGED),
    byok_whisper_key: str | None = Form(default=None),
    byok_vlm_key: str | None = Form(default=None),
    rights_confirmed: bool = Form(default=False),
    attribution: str = Form(default=""),
    opt_in_contribute: bool = Form(default=False),
    principal: AuthenticatedPrincipal = Depends(require_scope("analyze:write")),
    services: AppServices = Depends(get_services),
) -> dict:
    if not rights_confirmed:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="You must confirm that you are authorized to analyze this uploaded video.",
        )

    raw_bytes = await file.read()
    try:
        safe_name = validate_video_upload(
            filename=file.filename,
            content_type=file.content_type,
            header_bytes=raw_bytes[:64],
            total_size=len(raw_bytes),
            max_bytes=services.settings.max_upload_bytes,
        )
    except UploadValidationError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))

    job_id = f"job_{uuid.uuid4().hex[:14]}"
    video_id = f"vid_{uuid.uuid4().hex[:14]}"
    staging_dir = services.settings.temp_dir / "_staging"
    staging_dir.mkdir(parents=True, exist_ok=True)
    staged_path: Path = staging_dir / f"{job_id}_{safe_name}"
    staged_path.write_bytes(raw_bytes)

    submission = PipelineSubmission(
        job_id=job_id,
        video_id=video_id,
        owner_id=principal.user.user_id,
        team_id=principal.user.team_id,
        visibility=visibility,
        product_category=product_category,
        video_type=video_type,
        processing_mode=processing_mode,
        rights_confirmed=rights_confirmed,
        opt_in_contribute=opt_in_contribute,
        attribution=attribution,
        title=title,
        upload_path=staged_path,
        original_filename=safe_name,
        content_type=file.content_type,
        byok_whisper_key=byok_whisper_key,
        byok_vlm_key=byok_vlm_key,
    )
    try:
        job = services.pipeline.enqueue(submission)
    except QuotaExceededError as exc:
        staged_path.unlink(missing_ok=True)
        raise HTTPException(status_code=status.HTTP_402_PAYMENT_REQUIRED, detail=str(exc))
    except Exception as exc:
        staged_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=redact_exception(
                exc, extra_secrets=tuple(k for k in (byok_whisper_key, byok_vlm_key) if k)
            ),
        )
    return {"job_id": job.job_id, "video_id": job.video_id, "status": job.status.value}


@router.get("/jobs/{job_id}")
def get_job_status(
    job_id: str,
    principal: AuthenticatedPrincipal = Depends(get_current_principal),
    services: AppServices = Depends(get_services),
) -> dict:
    job = services.repo.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found.")
    if job.owner_id != principal.user.user_id and principal.user.role != "admin":
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access denied.")
    return job.model_dump(mode="json")


@router.get("/videos")
def list_my_videos(
    principal: AuthenticatedPrincipal = Depends(get_current_principal),
    services: AppServices = Depends(get_services),
) -> list[dict]:
    videos = services.repo.list_videos_for_user(
        principal.user.user_id, team_id=principal.user.team_id
    )
    return [v.model_dump(mode="json") for v in videos]


@router.get("/videos/{video_id}", response_model=VideoAnalysisReportV1)
def get_video_report(
    video_id: str,
    principal: AuthenticatedPrincipal = Depends(get_current_principal),
    services: AppServices = Depends(get_services),
) -> VideoAnalysisReportV1:
    video = services.repo.get_video(video_id)
    if video is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Video not found.")

    is_owner = video.owner_id == principal.user.user_id
    is_team = (
        video.visibility == Visibility.TEAM
        and principal.user.team_id is not None
        and video.team_id == principal.user.team_id
    )
    is_shared = video.visibility == Visibility.SHARED
    if not (is_owner or is_team or is_shared or principal.user.role == "admin"):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access denied.")

    sequences = services.repo.get_sequences_for_video(video_id)
    evaluation = services.repo.get_evaluation_for_video(video_id)
    consent = services.repo.get_consent_for_video(video_id)
    return VideoAnalysisReportV1(
        video=video,
        sequences=sequences,
        evaluation=evaluation,
        consent=consent,
    )


@router.post("/videos/{video_id}/consent")
def set_contribution_consent(
    video_id: str,
    payload: ContributionConsentRequest,
    principal: AuthenticatedPrincipal = Depends(get_current_principal),
    services: AppServices = Depends(get_services),
) -> dict:
    try:
        video, consent, promoted = apply_consent_and_promotion(
            repo=services.repo,
            billing=services.billing,
            settings=services.settings,
            video_id=video_id,
            user_id=principal.user.user_id,
            opted_in=payload.opted_in,
            rights_confirmed=payload.rights_confirmed,
        )
    except KeyError:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Video not found.")
    except PermissionError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc))

    evaluation = services.repo.get_evaluation_for_video(video_id)
    return {
        "video_id": video.video_id,
        "visibility": video.visibility.value,
        "promoted_to_shared": promoted,
        "reward_credits_granted": consent.reward_credits_granted,
        "evaluation_triage": evaluation.triage_decision.value if evaluation else None,
        "human_review_decision": evaluation.human_review_decision.value if evaluation else None,
    }
