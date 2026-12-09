"""FastAPI application factory with redacting logging, security headers, REST, MCP, and Web UI."""

import logging

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from vri.api.deps import build_services
from vri.api.routes_admin import router as admin_router
from vri.api.routes_auth import router as auth_router
from vri.api.routes_billing import router as billing_router
from vri.api.routes_ingest import router as ingest_router
from vri.api.routes_retrieval import router as retrieval_router
from vri.api.routes_takedown import router as takedown_router
from vri.api.routes_web import router as web_router
from vri.config import Settings, get_settings
from vri.security import RedactingFilter, redact_exception


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or get_settings()

    # Attach global secret-redacting filter to root logger
    root_logger = logging.getLogger()
    if not any(isinstance(f, RedactingFilter) for f in root_logger.filters):
        root_logger.addFilter(RedactingFilter())

    app = FastAPI(
        title="Video Reference Intelligence Platform",
        version="1.0.0",
        description="Reference intelligence, evaluation, and retrieval layer for video-generation agents and product teams.",
    )
    app.state.services = build_services(cfg)

    @app.middleware("http")
    async def security_headers_middleware(request: Request, call_next):
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        return response

    @app.exception_handler(Exception)
    async def redacted_exception_handler(_request: Request, exc: Exception):
        safe_msg = redact_exception(exc)
        return JSONResponse(status_code=500, content={"detail": safe_msg})

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok", "schema_version": "1.0.0"}

    app.include_router(auth_router)
    app.include_router(billing_router)
    app.include_router(ingest_router)
    app.include_router(retrieval_router)
    app.include_router(admin_router)
    app.include_router(takedown_router)
    app.include_router(web_router)

    return app


def main() -> None:
    app = create_app()
    uvicorn.run(app, host="0.0.0.0", port=8000)


if __name__ == "__main__":
    main()
