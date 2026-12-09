"""Idempotent credit ledger, quota enforcement, and Stripe checkout/webhook processing."""

import hashlib
import hmac
import json
import time
import uuid

import httpx

from vri.billing.plans import (
    CREDIT_PACKS,
    EXPORT_DESIGN_SPEC_CREDIT_COST,
    PLANS,
    QUERY_CREDIT_COST,
    compute_analysis_credit_cost,
)
from vri.config import Settings
from vri.schemas.v1 import ProcessingMode
from vri.storage.base import CreditLedgerEntry, Repository, UserRecord


class QuotaExceededError(PermissionError):
    """Raised when a user's plan quota or BYOK entitlement is exceeded."""


class StripeSignatureError(ValueError):
    """Raised when a Stripe webhook signature fails verification."""


class BillingService:
    """Credit metering, quota enforcement, and Stripe checkout/webhooks."""

    def __init__(self, repo: Repository, settings: Settings) -> None:
        self.repo = repo
        self.settings = settings

    def check_analysis_eligibility(
        self, user: UserRecord, *, processing_mode: ProcessingMode
    ) -> int:
        """Verify plan quota and return initial credit reservation amount."""
        plan = PLANS.get(user.tier, PLANS["free"])
        if processing_mode == ProcessingMode.BYOK and not plan.allow_byok and user.role != "admin":
            raise QuotaExceededError(
                "BYOK mode requires a paid tier (Pro, API, or Team). Please upgrade or use Managed Credits."
            )
        if (
            plan.monthly_analysis_limit is not None
            and user.monthly_analyses_used >= plan.monthly_analysis_limit
            and user.credits_balance < compute_analysis_credit_cost(processing_mode=processing_mode)
        ):
            raise QuotaExceededError(
                f"Free tier limit of {plan.monthly_analysis_limit} monthly analyses reached. Upgrade or buy credits."
            )
        estimated = compute_analysis_credit_cost(processing_mode=processing_mode, duration_seconds=60.0)
        if user.credits_balance < estimated:
            raise QuotaExceededError(
                f"Insufficient credits ({user.credits_balance} available, {estimated} required)."
            )
        return estimated

    def reserve_analysis_credits(
        self, user: UserRecord, *, job_id: str, processing_mode: ProcessingMode
    ) -> CreditLedgerEntry:
        amount = self.check_analysis_eligibility(user, processing_mode=processing_mode)
        return self.repo.apply_credit_delta(
            entry_id=f"led_{uuid.uuid4().hex[:16]}",
            user_id=user.user_id,
            delta=-amount,
            reason=f"analysis_reserve:{processing_mode.value}",
            idempotency_key=f"reserve:{job_id}",
            reference_id=job_id,
        )

    def settle_analysis_credits(
        self,
        *,
        user_id: str,
        job_id: str,
        processing_mode: ProcessingMode,
        duration_seconds: float,
        reserved_amount: int,
    ) -> int:
        actual = compute_analysis_credit_cost(
            processing_mode=processing_mode, duration_seconds=duration_seconds
        )
        diff = reserved_amount - actual
        if diff != 0:
            self.repo.apply_credit_delta(
                entry_id=f"led_{uuid.uuid4().hex[:16]}",
                user_id=user_id,
                delta=diff,
                reason="analysis_duration_adjustment",
                idempotency_key=f"settle:{job_id}",
                reference_id=job_id,
            )
        self.repo.increment_user_usage(user_id, analyses_delta=1)
        return actual

    def refund_analysis_credits(self, *, user_id: str, job_id: str, reserved_amount: int) -> None:
        if reserved_amount <= 0:
            return
        self.repo.apply_credit_delta(
            entry_id=f"led_{uuid.uuid4().hex[:16]}",
            user_id=user_id,
            delta=reserved_amount,
            reason="analysis_failed_refund",
            idempotency_key=f"refund:{job_id}",
            reference_id=job_id,
        )

    def meter_retrieval_query(self, user: UserRecord, *, request_id: str) -> None:
        plan = PLANS.get(user.tier, PLANS["free"])
        if (
            plan.monthly_api_query_limit is not None
            and user.monthly_api_queries_used >= plan.monthly_api_query_limit
        ):
            raise QuotaExceededError(
                f"Monthly API query limit ({plan.monthly_api_query_limit}) exceeded for tier '{user.tier}'."
            )
        self.repo.apply_credit_delta(
            entry_id=f"led_{uuid.uuid4().hex[:16]}",
            user_id=user.user_id,
            delta=-QUERY_CREDIT_COST,
            reason="api_retrieval_query",
            idempotency_key=f"query:{request_id}",
            reference_id=request_id,
        )
        self.repo.increment_user_usage(user.user_id, api_queries_delta=1)

    def meter_design_spec_export(self, user: UserRecord, *, request_id: str) -> None:
        self.repo.apply_credit_delta(
            entry_id=f"led_{uuid.uuid4().hex[:16]}",
            user_id=user.user_id,
            delta=-EXPORT_DESIGN_SPEC_CREDIT_COST,
            reason="export_video_design_spec",
            idempotency_key=f"export:{request_id}",
            reference_id=request_id,
        )

    def grant_contribution_reward(self, *, user_id: str, video_id: str, credits: int) -> CreditLedgerEntry:
        return self.repo.apply_credit_delta(
            entry_id=f"led_{uuid.uuid4().hex[:16]}",
            user_id=user_id,
            delta=credits,
            reason="contribute_to_earn_approved",
            idempotency_key=f"contrib_reward:{video_id}",
            reference_id=video_id,
        )

    def create_checkout_session(
        self,
        user: UserRecord,
        *,
        item_type: str,
        plan_or_pack_id: str,
    ) -> dict[str, str]:
        if item_type == "subscription":
            plan = PLANS.get(plan_or_pack_id)
            if not plan or plan.monthly_price_usd == 0:
                raise ValueError(f"Invalid paid subscription plan: {plan_or_pack_id}")
            amount_cents = plan.monthly_price_usd * 100
            description = f"VRI {plan.name} Monthly Subscription"
            mode = "subscription"
        elif item_type == "credit_pack":
            pack = CREDIT_PACKS.get(plan_or_pack_id)
            if not pack:
                raise ValueError(f"Invalid credit pack: {plan_or_pack_id}")
            amount_cents = pack.price_usd * 100
            description = pack.name
            mode = "payment"
        else:
            raise ValueError(f"Unsupported checkout item_type: {item_type}")

        stripe_key = (
            self.settings.stripe_secret_key.get_secret_value()
            if self.settings.stripe_secret_key
            else None
        )
        if stripe_key:
            # Live Stripe Checkout Session creation
            form_data = {
                "mode": mode,
                "success_url": f"{self.settings.base_url}/billing?checkout=success",
                "cancel_url": f"{self.settings.base_url}/billing?checkout=cancelled",
                "client_reference_id": user.user_id,
                "customer_email": user.email,
                "metadata[user_id]": user.user_id,
                "metadata[item_type]": item_type,
                "metadata[plan_or_pack_id]": plan_or_pack_id,
                "line_items[0][price_data][currency]": "usd",
                "line_items[0][price_data][unit_amount]": str(amount_cents),
                "line_items[0][price_data][product_data][name]": description,
                "line_items[0][quantity]": "1",
            }
            if mode == "subscription":
                form_data["line_items[0][price_data][recurring][interval]"] = "month"
            resp = httpx.post(
                "https://api.stripe.com/v1/checkout/sessions",
                data=form_data,
                auth=(stripe_key, ""),
                timeout=10.0,
            )
            resp.raise_for_status()
            payload = resp.json()
            return {"session_id": payload["id"], "checkout_url": payload["url"], "mode": "stripe_live"}

        session_id = f"cs_test_{uuid.uuid4().hex[:16]}"
        return {
            "session_id": session_id,
            "checkout_url": f"{self.settings.base_url}/billing?mock_session={session_id}&item={plan_or_pack_id}",
            "mode": "stripe_sandbox_preview",
        }

    def verify_stripe_signature(self, payload: bytes, sig_header: str) -> None:
        secret = (
            self.settings.stripe_webhook_secret.get_secret_value()
            if self.settings.stripe_webhook_secret
            else None
        )
        if not secret:
            if self.settings.env == "production":
                raise StripeSignatureError("Stripe webhook secret is not configured.")
            return

        parts: dict[str, str] = {}
        for item in sig_header.split(","):
            if "=" in item:
                k, v = item.strip().split("=", 1)
                parts[k] = v
        timestamp = parts.get("t")
        signature = parts.get("v1")
        if not timestamp or not signature:
            raise StripeSignatureError("Missing Stripe signature timestamp or v1 digest.")

        if abs(time.time() - int(timestamp)) > 300:
            raise StripeSignatureError("Stripe webhook timestamp tolerance exceeded.")

        signed_payload = f"{timestamp}.".encode("utf-8") + payload
        expected = hmac.new(secret.encode("utf-8"), signed_payload, hashlib.sha256).hexdigest()
        if not hmac.compare_digest(expected, signature):
            raise StripeSignatureError("Invalid Stripe webhook signature.")

    def handle_stripe_webhook(self, payload: bytes, sig_header: str = "") -> dict[str, str]:
        self.verify_stripe_signature(payload, sig_header)
        event = json.loads(payload.decode("utf-8"))
        event_id = event.get("id", "")
        event_type = event.get("type", "")
        if not event_id or not event_type:
            raise ValueError("Invalid Stripe webhook payload.")

        if not self.repo.record_stripe_event_if_new(event_id, event_type):
            return {"status": "duplicate_ignored", "event_id": event_id}

        obj = event.get("data", {}).get("object", {})
        meta = obj.get("metadata", {})
        user_id = meta.get("user_id") or obj.get("client_reference_id")
        if not user_id or self.repo.get_user_by_id(user_id) is None:
            return {"status": "ignored_unknown_user", "event_id": event_id}

        if event_type == "checkout.session.completed":
            item_type = meta.get("item_type")
            plan_or_pack_id = meta.get("plan_or_pack_id")
            customer_id = obj.get("customer")

            if item_type == "subscription" and plan_or_pack_id in PLANS:
                plan = PLANS[plan_or_pack_id]
                self.repo.update_user_tier_and_customer(
                    user_id, tier=plan.tier_id, stripe_customer_id=customer_id
                )
                self.repo.apply_credit_delta(
                    entry_id=f"led_{uuid.uuid4().hex[:16]}",
                    user_id=user_id,
                    delta=plan.included_monthly_credits,
                    reason=f"subscription_activated:{plan.tier_id}",
                    idempotency_key=f"stripe:{event_id}",
                    reference_id=event_id,
                )
            elif item_type == "credit_pack" and plan_or_pack_id in CREDIT_PACKS:
                pack = CREDIT_PACKS[plan_or_pack_id]
                self.repo.apply_credit_delta(
                    entry_id=f"led_{uuid.uuid4().hex[:16]}",
                    user_id=user_id,
                    delta=pack.credits,
                    reason=f"credit_pack_purchased:{pack.pack_id}",
                    idempotency_key=f"stripe:{event_id}",
                    reference_id=event_id,
                )
            return {"status": "processed", "event_id": event_id}

        return {"status": "ignored_event_type", "event_id": event_id}
