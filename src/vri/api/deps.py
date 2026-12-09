"""FastAPI dependency container, auth extraction, rate limiting, and billing metering."""

from dataclasses import dataclass

from fastapi import Depends, Header, HTTPException, Request, status

from vri.auth import AuthError, AuthenticatedPrincipal, AuthService
from vri.billing import BillingService
from vri.config import Settings, get_settings
from vri.pipeline import PipelineRunner
from vri.retrieval import RetrievalService
from vri.security import InMemoryRateLimiter
from vri.storage import Repository, create_repository


@dataclass
class AppServices:
    settings: Settings
    repo: Repository
    auth: AuthService
    billing: BillingService
    pipeline: PipelineRunner
    retrieval: RetrievalService
    rate_limiter: InMemoryRateLimiter


def build_services(settings: Settings | None = None) -> AppServices:
    cfg = settings or get_settings()
    repo = create_repository(cfg.database_url)
    auth = AuthService(repo, cfg)
    billing = BillingService(repo, cfg)
    pipeline = PipelineRunner(repo, billing, cfg)
    retrieval = RetrievalService(repo, cfg)
    rate_limiter = InMemoryRateLimiter(window_seconds=60)
    return AppServices(
        settings=cfg,
        repo=repo,
        auth=auth,
        billing=billing,
        pipeline=pipeline,
        retrieval=retrieval,
        rate_limiter=rate_limiter,
    )


def get_services(request: Request) -> AppServices:
    return request.app.state.services


def enforce_ip_rate_limit(request: Request, services: AppServices = Depends(get_services)) -> None:
    client_ip = request.client.host if request.client else "unknown"
    allowed, _ = services.rate_limiter.check_and_record(
        f"ip:{client_ip}", services.settings.rate_limit_ip_rpm
    )
    if not allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="IP rate limit exceeded. Please slow down.",
        )


def _extract_principal(
    request: Request,
    services: AppServices,
    authorization: str | None,
    x_api_key: str | None,
    required_scope: str | None = None,
) -> AuthenticatedPrincipal:
    token: str | None = None
    if x_api_key:
        try:
            principal = services.auth.authenticate_api_key(
                x_api_key.strip(), required_scope=required_scope
            )
            _enforce_account_rate_limit(principal, services)
            return principal
        except AuthError as exc:
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail=str(exc))

    if authorization and authorization.lower().startswith("bearer "):
        token = authorization.split(" ", 1)[1].strip()
    elif request.cookies.get("vri_session"):
        token = request.cookies.get("vri_session")

    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required (Bearer token, session cookie, or X-API-Key).",
        )

    try:
        if token.startswith("vri_live_"):
            principal = services.auth.authenticate_api_key(token, required_scope=required_scope)
        else:
            principal = services.auth.authenticate_jwt(token)
        _enforce_account_rate_limit(principal, services)
        return principal
    except AuthError as exc:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail=str(exc))


def _enforce_account_rate_limit(principal: AuthenticatedPrincipal, services: AppServices) -> None:
    allowed, _ = services.rate_limiter.check_and_record(
        f"acct:{principal.user.user_id}", services.settings.rate_limit_account_rpm
    )
    if not allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Account rate limit exceeded.",
        )


def get_current_principal(
    request: Request,
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None),
    services: AppServices = Depends(get_services),
    _ip_rl: None = Depends(enforce_ip_rate_limit),
) -> AuthenticatedPrincipal:
    return _extract_principal(request, services, authorization, x_api_key)


def get_optional_principal(
    request: Request,
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None),
    services: AppServices = Depends(get_services),
) -> AuthenticatedPrincipal | None:
    if not authorization and not x_api_key and not request.cookies.get("vri_session"):
        return None
    try:
        return _extract_principal(request, services, authorization, x_api_key)
    except HTTPException:
        return None


def require_scope(scope: str):
    def _dep(
        request: Request,
        authorization: str | None = Header(default=None),
        x_api_key: str | None = Header(default=None),
        services: AppServices = Depends(get_services),
        _ip_rl: None = Depends(enforce_ip_rate_limit),
    ) -> AuthenticatedPrincipal:
        return _extract_principal(
            request, services, authorization, x_api_key, required_scope=scope
        )

    return _dep


def require_admin(
    principal: AuthenticatedPrincipal = Depends(get_current_principal),
) -> AuthenticatedPrincipal:
    if principal.user.role != "admin":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Admin privileges required.",
        )
    return principal
