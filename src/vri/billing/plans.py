"""Subscription plans, credit packs, and transparent operation pricing."""

import math
from dataclasses import dataclass

from vri.schemas.v1 import ProcessingMode


@dataclass(frozen=True)
class PlanTier:
    tier_id: str
    name: str
    monthly_price_usd: int
    included_monthly_credits: int
    monthly_analysis_limit: int | None  # None = unlimited (credit-metered)
    monthly_api_query_limit: int | None
    allow_byok: bool
    allow_team_workspace: bool
    description: str


@dataclass(frozen=True)
class CreditPack:
    pack_id: str
    name: str
    price_usd: int
    credits: int
    description: str


PLANS: dict[str, PlanTier] = {
    "free": PlanTier(
        tier_id="free",
        name="Free / Starter",
        monthly_price_usd=0,
        included_monthly_credits=25,
        monthly_analysis_limit=2,
        monthly_api_query_limit=50,
        allow_byok=False,
        allow_team_workspace=False,
        description="2 private video analyses/month + limited web search to evaluate reference quality.",
    ),
    "pro": PlanTier(
        tier_id="pro",
        name="Pro / Creator",
        monthly_price_usd=39,
        included_monthly_credits=250,
        monthly_analysis_limit=None,
        monthly_api_query_limit=2000,
        allow_byok=True,
        allow_team_workspace=False,
        description="Managed Whisper + VLM credits, unlimited private reports, BYOK option, and design-spec exports.",
    ),
    "api": PlanTier(
        tier_id="api",
        name="Developer & Agent API / MCP",
        monthly_price_usd=79,
        included_monthly_credits=600,
        monthly_analysis_limit=None,
        monthly_api_query_limit=25000,
        allow_byok=True,
        allow_team_workspace=False,
        description="High-throughput REST & MCP retrieval metering, scoped API keys, and structured JSON/Markdown specs.",
    ),
    "team": PlanTier(
        tier_id="team",
        name="Agency / Team",
        monthly_price_usd=199,
        included_monthly_credits=1800,
        monthly_analysis_limit=None,
        monthly_api_query_limit=100000,
        allow_byok=True,
        allow_team_workspace=True,
        description="Isolated private team corpus across seats, priority queue, BYOK support, and bulk exports.",
    ),
}

CREDIT_PACKS: dict[str, CreditPack] = {
    "pack_100": CreditPack(
        pack_id="pack_100",
        name="Starter Top-Up (100 credits)",
        price_usd=15,
        credits=100,
        description="100 burst credits for managed analysis or API/MCP retrieval.",
    ),
    "pack_500": CreditPack(
        pack_id="pack_500",
        name="Growth Pack (500 credits)",
        price_usd=60,
        credits=500,
        description="500 credits (~50 managed video analyses or 500 retrieval batches).",
    ),
    "pack_2000": CreditPack(
        pack_id="pack_2000",
        name="Scale Pack (2,000 credits)",
        price_usd=200,
        credits=2000,
        description="2,000 credits for production agent pipelines and agency libraries.",
    ),
}

# Operation metering constants
QUERY_CREDIT_COST = 1
EXPORT_DESIGN_SPEC_CREDIT_COST = 2


def compute_analysis_credit_cost(
    *, processing_mode: ProcessingMode, duration_seconds: float = 60.0
) -> int:
    """Calculate credit cost for a video analysis job (BYOK receives reduced rate)."""
    minutes = max(1, math.ceil(duration_seconds / 60.0))
    if processing_mode == ProcessingMode.BYOK:
        # Reduced infrastructure-only cost when user supplies Whisper + VLM keys
        return 2 + max(0, minutes - 1)
    # Managed Whisper + VLM inference
    return 10 + max(0, minutes - 1) * 3
