"""Billing, pricing plans, credit ledger, Stripe checkout, and webhooks."""

from dataclasses import asdict

from fastapi import APIRouter, Depends, Header, HTTPException, Request, status

from vri.api.deps import AppServices, get_current_principal, get_services
from vri.auth import AuthenticatedPrincipal
from vri.billing import CREDIT_PACKS, PLANS, StripeSignatureError
from vri.schemas.api import CheckoutRequest

router = APIRouter(prefix="/v1/billing", tags=["billing"])


@router.get("/plans")
def get_plans() -> dict:
    return {
        "plans": [asdict(p) for p in PLANS.values()],
        "credit_packs": [asdict(c) for c in CREDIT_PACKS.values()],
        "metering": {
            "managed_analysis_base_credits": 10,
            "byok_analysis_base_credits": 2,
            "retrieval_query_credits": 1,
            "export_video_design_spec_credits": 2,
            "contribute_to_earn_reward_credits": 15,
        },
    }


@router.get("/ledger")
def get_ledger(
    principal: AuthenticatedPrincipal = Depends(get_current_principal),
    services: AppServices = Depends(get_services),
) -> dict:
    entries = services.repo.list_credit_ledger(principal.user.user_id)
    return {
        "credits_balance": principal.user.credits_balance,
        "tier": principal.user.tier,
        "entries": [asdict(e) for e in entries],
    }


@router.post("/checkout")
def create_checkout(
    payload: CheckoutRequest,
    principal: AuthenticatedPrincipal = Depends(get_current_principal),
    services: AppServices = Depends(get_services),
) -> dict[str, str]:
    try:
        return services.billing.create_checkout_session(
            principal.user,
            item_type=payload.item_type,
            plan_or_pack_id=payload.plan_or_pack_id,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))


@router.post("/webhooks/stripe")
async def stripe_webhook(
    request: Request,
    stripe_signature: str = Header(default="", alias="Stripe-Signature"),
    services: AppServices = Depends(get_services),
) -> dict[str, str]:
    raw_body = await request.body()
    try:
        return services.billing.handle_stripe_webhook(raw_body, stripe_signature)
    except StripeSignatureError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
