"""Lightweight HTML web frontend routes."""

from pathlib import Path

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

from vri.billing import CREDIT_PACKS, PLANS

_TEMPLATES_DIR = Path(__file__).resolve().parent.parent / "web" / "templates"
templates = Jinja2Templates(directory=str(_TEMPLATES_DIR))

router = APIRouter(tags=["web"])


@router.get("/", response_class=HTMLResponse)
def landing_page(request: Request) -> HTMLResponse:
    return templates.TemplateResponse(
        request,
        "index.html",
        {"plans": list(PLANS.values()), "packs": list(CREDIT_PACKS.values())},
    )


@router.get("/submit", response_class=HTMLResponse)
def submit_page(request: Request) -> HTMLResponse:
    return templates.TemplateResponse(request, "submit.html", {})


@router.get("/reports/{video_id}", response_class=HTMLResponse)
def report_page(request: Request, video_id: str) -> HTMLResponse:
    return templates.TemplateResponse(request, "report.html", {"video_id": video_id})


@router.get("/explore", response_class=HTMLResponse)
def explore_page(request: Request) -> HTMLResponse:
    return templates.TemplateResponse(request, "explore.html", {})


@router.get("/dashboard", response_class=HTMLResponse)
@router.get("/billing", response_class=HTMLResponse)
def dashboard_page(request: Request) -> HTMLResponse:
    return templates.TemplateResponse(request, "dashboard.html", {})


@router.get("/admin/review", response_class=HTMLResponse)
def admin_review_page(request: Request) -> HTMLResponse:
    return templates.TemplateResponse(request, "admin_review.html", {})


@router.get("/takedowns", response_class=HTMLResponse)
def takedowns_page(request: Request) -> HTMLResponse:
    return templates.TemplateResponse(request, "takedowns.html", {})
