"""Public rights-holder reporting & DMCA takedown workflow."""

import uuid

from fastapi import APIRouter, Depends, HTTPException, status

from vri.api.deps import AppServices, enforce_ip_rate_limit, get_services
from vri.schemas.api import TakedownCreateRequest
from vri.schemas.v1 import TakedownReport

router = APIRouter(prefix="/v1/takedowns", tags=["takedowns"])


@router.post("", status_code=status.HTTP_201_CREATED)
def submit_takedown_request(
    payload: TakedownCreateRequest,
    _ip_rl: None = Depends(enforce_ip_rate_limit),
    services: AppServices = Depends(get_services),
) -> dict:
    if not payload.target_video_id and not payload.target_source_url:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Provide either target_video_id or target_source_url.",
        )

    report = TakedownReport(
        takedown_id=f"td_{uuid.uuid4().hex[:14]}",
        target_video_id=payload.target_video_id,
        target_source_url=payload.target_source_url,
        reporter_name=payload.reporter_name.strip(),
        reporter_email=payload.reporter_email.strip(),
        rights_holder_org=payload.rights_holder_org.strip(),
        reason=payload.reason.strip(),
        evidence_url=payload.evidence_url,
    )
    services.repo.save_takedown(report)
    return {
        "takedown_id": report.takedown_id,
        "status": report.status.value,
        "message": "Your rights-holder takedown request has been logged for priority review.",
    }


@router.get("/{takedown_id}")
def get_takedown_status(
    takedown_id: str,
    services: AppServices = Depends(get_services),
) -> dict:
    report = services.repo.get_takedown(takedown_id)
    if report is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Takedown report not found.")
    return {
        "takedown_id": report.takedown_id,
        "status": report.status.value,
        "created_at": report.created_at.isoformat(),
        "resolved_at": report.resolved_at.isoformat() if report.resolved_at else None,
        "resolution_notes": report.resolution_notes,
    }
