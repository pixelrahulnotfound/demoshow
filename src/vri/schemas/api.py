"""Request and response DTOs for REST API and MCP interface."""

from typing import Literal

from pydantic import BaseModel, Field

from vri.schemas.v1 import (
    AudioStorytellingMode,
    NarrativeRole,
    ProcessingMode,
    TakedownStatus,
    Visibility,
)


class SignupRequest(BaseModel):
    email: str = Field(min_length=5, max_length=254)
    password: str = Field(min_length=8, max_length=128)
    full_name: str = Field(default="", max_length=120)
    team_name: str | None = Field(default=None, max_length=120)


class LoginRequest(BaseModel):
    email: str
    password: str


class AuthTokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user_id: str
    email: str
    role: str
    team_id: str | None = None
    credits_balance: int
    tier: str


class CreateAPIKeyRequest(BaseModel):
    name: str = Field(min_length=2, max_length=80)
    scopes: list[str] = Field(default_factory=lambda: ["search:read", "spec:export", "analyze:write"])


class CreateAPIKeyResponse(BaseModel):
    key_id: str
    name: str
    key_prefix: str
    api_key: str  # Shown once upon creation
    scopes: list[str]


class SubmitURLRequest(BaseModel):
    url: str = Field(min_length=8, max_length=2048)
    title: str | None = Field(default=None, max_length=200)
    product_category: str = Field(default="saas", max_length=80)
    video_type: str = Field(default="product_demo", max_length=80)
    visibility: Visibility = Visibility.PRIVATE
    processing_mode: ProcessingMode = ProcessingMode.MANAGED
    byok_whisper_key: str | None = Field(default=None, repr=False)
    byok_vlm_key: str | None = Field(default=None, repr=False)
    rights_confirmed: bool = False
    attribution: str = Field(default="", max_length=200)
    opt_in_contribute: bool = False


class ContributionConsentRequest(BaseModel):
    opted_in: bool
    rights_confirmed: bool


class SearchFilters(BaseModel):
    product_category: str | None = None
    video_type: str | None = None
    narrative_role: NarrativeRole | None = None
    visual_technique: str | None = None
    motion_transition: str | None = None
    style_descriptor: str | None = None
    audio_mode: AudioStorytellingMode | None = None
    min_duration: float | None = Field(default=None, ge=0.0)
    max_duration: float | None = Field(default=None, ge=0.0)
    include_private: bool = True
    include_team: bool = True
    include_shared: bool = True


class SearchReferencesRequest(BaseModel):
    query: str = Field(default="", max_length=500)
    filters: SearchFilters = Field(default_factory=SearchFilters)
    limit: int = Field(default=10, ge=1, le=50)
    cursor: str | None = None


class SearchReferenceHit(BaseModel):
    sequence_id: str
    video_id: str
    video_title: str
    source_url: str | None = None
    source_platform: str
    attribution: str
    visibility: Visibility
    start_time: float
    end_time: float
    duration_seconds: float
    narrative_role: NarrativeRole
    shot_description: str
    techniques: list[str]
    why_it_works: str
    reusability_guidance: str
    confidence: float
    score: float
    match_rationale: str
    usage_restrictions: str


class SearchReferencesResponse(BaseModel):
    items: list[SearchReferenceHit]
    next_cursor: str | None = None
    total_matched: int


class ExportDesignSpecRequest(BaseModel):
    reference_ids: list[str] = Field(min_length=1, max_length=10)
    target_product: str = Field(min_length=2, max_length=400)
    constraints: dict[str, str | int | float | bool] = Field(default_factory=dict)
    format: Literal["json", "markdown"] = "json"


class AdminReviewActionRequest(BaseModel):
    decision: Literal["approved", "rejected", "edited_and_approved"]
    notes: str = Field(default="", max_length=1000)
    edited_tags: list[str] | None = None
    edited_techniques: list[str] | None = None
    edited_why_it_works: str | None = None


class CheckoutRequest(BaseModel):
    item_type: Literal["subscription", "credit_pack"]
    plan_or_pack_id: str


class TakedownCreateRequest(BaseModel):
    target_video_id: str | None = None
    target_source_url: str | None = None
    reporter_name: str = Field(min_length=2, max_length=120)
    reporter_email: str = Field(min_length=5, max_length=254)
    rights_holder_org: str = Field(default="", max_length=160)
    reason: str = Field(min_length=10, max_length=2000)
    evidence_url: str | None = Field(default=None, max_length=1000)


class TakedownResolveRequest(BaseModel):
    status: Literal[TakedownStatus.REMOVED, TakedownStatus.DISMISSED]
    resolution_notes: str = Field(default="", max_length=1000)
