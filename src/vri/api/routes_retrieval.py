"""Authenticated, metered REST retrieval endpoints for creators and external agents."""

import uuid

from fastapi import APIRouter, Depends, HTTPException, Query, status

from vri.api.deps import AppServices, get_services, require_scope
from vri.auth import AuthenticatedPrincipal
from vri.billing import QuotaExceededError
from vri.retrieval import DEFAULT_USAGE_RESTRICTIONS, export_video_design_spec
from vri.retrieval.search import _can_view
from vri.schemas.api import (
    ExportDesignSpecRequest,
    SearchFilters,
    SearchReferenceHit,
    SearchReferencesRequest,
    SearchReferencesResponse,
)
from vri.schemas.v1 import AudioStorytellingMode, NarrativeRole, VideoAnalysisReportV1
from vri.storage.sqlite_repo import InsufficientCreditsError

router = APIRouter(prefix="/v1", tags=["retrieval"])


def _meter_query(principal: AuthenticatedPrincipal, services: AppServices) -> None:
    try:
        services.billing.meter_retrieval_query(principal.user, request_id=uuid.uuid4().hex)
    except (QuotaExceededError, InsufficientCreditsError) as exc:
        raise HTTPException(status_code=status.HTTP_402_PAYMENT_REQUIRED, detail=str(exc))


@router.post("/references/search", response_model=SearchReferencesResponse)
def search_references_post(
    payload: SearchReferencesRequest,
    principal: AuthenticatedPrincipal = Depends(require_scope("search:read")),
    services: AppServices = Depends(get_services),
) -> SearchReferencesResponse:
    _meter_query(principal, services)
    return services.retrieval.search_video_references(
        payload,
        viewer_user_id=principal.user.user_id,
        viewer_team_id=principal.user.team_id,
    )


@router.get("/references/search", response_model=SearchReferencesResponse)
def search_references_get(
    query: str = Query(default=""),
    product_category: str | None = Query(default=None),
    video_type: str | None = Query(default=None),
    narrative_role: NarrativeRole | None = Query(default=None),
    visual_technique: str | None = Query(default=None),
    motion_transition: str | None = Query(default=None),
    style_descriptor: str | None = Query(default=None),
    audio_mode: AudioStorytellingMode | None = Query(default=None),
    min_duration: float | None = Query(default=None, ge=0.0),
    max_duration: float | None = Query(default=None, ge=0.0),
    limit: int = Query(default=10, ge=1, le=50),
    cursor: str | None = Query(default=None),
    principal: AuthenticatedPrincipal = Depends(require_scope("search:read")),
    services: AppServices = Depends(get_services),
) -> SearchReferencesResponse:
    _meter_query(principal, services)
    req = SearchReferencesRequest(
        query=query,
        filters=SearchFilters(
            product_category=product_category,
            video_type=video_type,
            narrative_role=narrative_role,
            visual_technique=visual_technique,
            motion_transition=motion_transition,
            style_descriptor=style_descriptor,
            audio_mode=audio_mode,
            min_duration=min_duration,
            max_duration=max_duration,
        ),
        limit=limit,
        cursor=cursor,
    )
    return services.retrieval.search_video_references(
        req,
        viewer_user_id=principal.user.user_id,
        viewer_team_id=principal.user.team_id,
    )


@router.get("/videos/{video_id}/analysis", response_model=VideoAnalysisReportV1)
def get_video_analysis(
    video_id: str,
    principal: AuthenticatedPrincipal = Depends(require_scope("search:read")),
    services: AppServices = Depends(get_services),
) -> VideoAnalysisReportV1:
    _meter_query(principal, services)
    video = services.repo.get_video(video_id)
    if video is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Video not found.")
    if not _can_view(video, principal.user.user_id, principal.user.team_id):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access denied.")
    return VideoAnalysisReportV1(
        video=video,
        sequences=services.repo.get_sequences_for_video(video_id),
        evaluation=services.repo.get_evaluation_for_video(video_id),
        consent=services.repo.get_consent_for_video(video_id),
    )


@router.get("/sequences/{sequence_id}")
def get_sequence(
    sequence_id: str,
    principal: AuthenticatedPrincipal = Depends(require_scope("search:read")),
    services: AppServices = Depends(get_services),
) -> dict:
    _meter_query(principal, services)
    seq = services.repo.get_sequence(sequence_id)
    if seq is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Sequence not found.")
    video = services.repo.get_video(seq.video_id)
    if video is None or not _can_view(video, principal.user.user_id, principal.user.team_id):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access denied.")
    return {
        "sequence": seq.model_dump(mode="json"),
        "source_attribution": {
            "video_id": video.video_id,
            "title": video.title,
            "source_url": video.source_url,
            "source_platform": video.source_platform.value,
            "attribution": video.provenance.attribution or video.creator_publisher or "",
        },
        "usage_restrictions": DEFAULT_USAGE_RESTRICTIONS,
    }


@router.get("/sequences/{sequence_id}/similar", response_model=list[SearchReferenceHit])
def get_similar_sequences(
    sequence_id: str,
    product_category: str | None = Query(default=None),
    narrative_role: NarrativeRole | None = Query(default=None),
    limit: int = Query(default=5, ge=1, le=25),
    principal: AuthenticatedPrincipal = Depends(require_scope("search:read")),
    services: AppServices = Depends(get_services),
) -> list[SearchReferenceHit]:
    _meter_query(principal, services)
    try:
        return services.retrieval.get_similar_sequences(
            sequence_id=sequence_id,
            filters=SearchFilters(product_category=product_category, narrative_role=narrative_role),
            limit=limit,
            viewer_user_id=principal.user.user_id,
            viewer_team_id=principal.user.team_id,
        )
    except KeyError:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Sequence not found.")
    except PermissionError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc))


@router.post("/design-spec/export")
def export_design_spec(
    payload: ExportDesignSpecRequest,
    principal: AuthenticatedPrincipal = Depends(require_scope("spec:export")),
    services: AppServices = Depends(get_services),
) -> dict:
    try:
        services.billing.meter_design_spec_export(principal.user, request_id=uuid.uuid4().hex)
    except (QuotaExceededError, InsufficientCreditsError) as exc:
        raise HTTPException(status_code=status.HTTP_402_PAYMENT_REQUIRED, detail=str(exc))

    try:
        return export_video_design_spec(
            repo=services.repo,
            reference_ids=payload.reference_ids,
            target_product=payload.target_product,
            constraints=payload.constraints,
            fmt=payload.format,
            viewer_user_id=principal.user.user_id,
            viewer_team_id=principal.user.team_id,
        )
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc))
    except PermissionError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
