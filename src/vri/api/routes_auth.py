"""Authentication, team workspace, and scoped API key endpoints."""

from fastapi import APIRouter, Depends, HTTPException, Response, status

from vri.api.deps import AppServices, get_current_principal, get_services
from vri.auth import AuthError, AuthenticatedPrincipal
from vri.schemas.api import (
    AuthTokenResponse,
    CreateAPIKeyRequest,
    CreateAPIKeyResponse,
    LoginRequest,
    SignupRequest,
)

router = APIRouter(prefix="/v1", tags=["auth"])


def _to_token_response(user, token: str) -> AuthTokenResponse:
    return AuthTokenResponse(
        access_token=token,
        user_id=user.user_id,
        email=user.email,
        role=user.role,
        team_id=user.team_id,
        credits_balance=user.credits_balance,
        tier=user.tier,
    )


@router.post("/auth/signup", response_model=AuthTokenResponse, status_code=status.HTTP_201_CREATED)
def signup(
    payload: SignupRequest,
    response: Response,
    services: AppServices = Depends(get_services),
) -> AuthTokenResponse:
    try:
        user, token = services.auth.signup(
            email=payload.email,
            password=payload.password,
            full_name=payload.full_name,
            team_name=payload.team_name,
        )
    except AuthError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc))

    response.set_cookie(
        key="vri_session",
        value=token,
        httponly=True,
        samesite="lax",
        max_age=60 * 60 * 24 * 7,
    )
    return _to_token_response(user, token)


@router.post("/auth/login", response_model=AuthTokenResponse)
def login(
    payload: LoginRequest,
    response: Response,
    services: AppServices = Depends(get_services),
) -> AuthTokenResponse:
    try:
        user, token = services.auth.login(email=payload.email, password=payload.password)
    except AuthError as exc:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail=str(exc))

    response.set_cookie(
        key="vri_session",
        value=token,
        httponly=True,
        samesite="lax",
        max_age=60 * 60 * 24 * 7,
    )
    return _to_token_response(user, token)


@router.post("/auth/logout")
def logout(response: Response) -> dict[str, str]:
    response.delete_cookie("vri_session")
    return {"status": "logged_out"}


@router.get("/auth/me")
def get_me(principal: AuthenticatedPrincipal = Depends(get_current_principal)) -> dict:
    u = principal.user
    return {
        "user_id": u.user_id,
        "email": u.email,
        "full_name": u.full_name,
        "role": u.role,
        "tier": u.tier,
        "team_id": u.team_id,
        "credits_balance": u.credits_balance,
        "monthly_analyses_used": u.monthly_analyses_used,
        "monthly_api_queries_used": u.monthly_api_queries_used,
    }


@router.post("/teams", status_code=status.HTTP_201_CREATED)
def create_team(
    name: str,
    principal: AuthenticatedPrincipal = Depends(get_current_principal),
    services: AppServices = Depends(get_services),
) -> dict:
    team = services.auth.create_team(principal.user, name=name)
    return {"team_id": team.team_id, "name": team.name, "owner_id": team.owner_id}


@router.post("/keys", response_model=CreateAPIKeyResponse, status_code=status.HTTP_201_CREATED)
def create_api_key(
    payload: CreateAPIKeyRequest,
    principal: AuthenticatedPrincipal = Depends(get_current_principal),
    services: AppServices = Depends(get_services),
) -> CreateAPIKeyResponse:
    record, raw_key = services.auth.issue_api_key(
        principal.user, name=payload.name, scopes=payload.scopes
    )
    return CreateAPIKeyResponse(
        key_id=record.key_id,
        name=record.name,
        key_prefix=record.key_prefix,
        api_key=raw_key,
        scopes=record.scopes,
    )


@router.get("/keys")
def list_api_keys(
    principal: AuthenticatedPrincipal = Depends(get_current_principal),
    services: AppServices = Depends(get_services),
) -> list[dict]:
    keys = services.repo.list_api_keys(principal.user.user_id)
    return [
        {
            "key_id": k.key_id,
            "name": k.name,
            "key_prefix": k.key_prefix,
            "scopes": k.scopes,
            "revoked": k.revoked,
            "last_used_at": k.last_used_at,
            "created_at": k.created_at,
        }
        for k in keys
    ]


@router.delete("/keys/{key_id}")
def revoke_api_key(
    key_id: str,
    principal: AuthenticatedPrincipal = Depends(get_current_principal),
    services: AppServices = Depends(get_services),
) -> dict[str, str]:
    if not services.repo.revoke_api_key(key_id, principal.user.user_id):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="API key not found.")
    return {"status": "revoked", "key_id": key_id}
