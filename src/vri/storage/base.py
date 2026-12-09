"""Abstract repository interface and internal account/ledger records."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone

from vri.schemas.v1 import (
    AnalysisJob,
    ContributionConsent,
    EvaluationV1,
    SceneSequenceV1,
    TakedownReport,
    VideoV1,
    Visibility,
)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class UserRecord:
    user_id: str
    email: str
    password_hash: str
    full_name: str
    role: str = "user"  # user | admin
    tier: str = "free"  # free | pro | api | team
    team_id: str | None = None
    credits_balance: int = 20
    monthly_analyses_used: int = 0
    monthly_api_queries_used: int = 0
    stripe_customer_id: str | None = None
    created_at: str = field(default_factory=utc_now_iso)


@dataclass
class TeamRecord:
    team_id: str
    name: str
    owner_id: str
    created_at: str = field(default_factory=utc_now_iso)


@dataclass
class APIKeyRecord:
    key_id: str
    user_id: str
    team_id: str | None
    name: str
    key_prefix: str
    key_hash: str
    scopes: list[str]
    revoked: bool = False
    last_used_at: str | None = None
    created_at: str = field(default_factory=utc_now_iso)


@dataclass
class CreditLedgerEntry:
    entry_id: str
    user_id: str
    delta: int
    balance_after: int
    reason: str
    idempotency_key: str
    reference_id: str | None = None
    created_at: str = field(default_factory=utc_now_iso)


class Repository(ABC):
    """Abstract storage contract supporting SQLite+NumPy and PostgreSQL+pgvector."""

    @abstractmethod
    def init_schema(self) -> None: ...

    # Users & Teams
    @abstractmethod
    def create_user(self, user: UserRecord) -> UserRecord: ...

    @abstractmethod
    def get_user_by_email(self, email: str) -> UserRecord | None: ...

    @abstractmethod
    def get_user_by_id(self, user_id: str) -> UserRecord | None: ...

    @abstractmethod
    def update_user_tier_and_customer(
        self, user_id: str, *, tier: str | None = None, stripe_customer_id: str | None = None
    ) -> UserRecord | None: ...

    @abstractmethod
    def increment_user_usage(
        self, user_id: str, *, analyses_delta: int = 0, api_queries_delta: int = 0
    ) -> None: ...

    @abstractmethod
    def create_team(self, team: TeamRecord) -> TeamRecord: ...

    @abstractmethod
    def get_team(self, team_id: str) -> TeamRecord | None: ...

    @abstractmethod
    def set_user_team(self, user_id: str, team_id: str) -> None: ...

    # API Keys
    @abstractmethod
    def create_api_key(self, record: APIKeyRecord) -> APIKeyRecord: ...

    @abstractmethod
    def get_api_key_by_hash(self, key_hash: str) -> APIKeyRecord | None: ...

    @abstractmethod
    def list_api_keys(self, user_id: str) -> list[APIKeyRecord]: ...

    @abstractmethod
    def revoke_api_key(self, key_id: str, user_id: str) -> bool: ...

    @abstractmethod
    def touch_api_key(self, key_id: str) -> None: ...

    # Credits Ledger (idempotent)
    @abstractmethod
    def apply_credit_delta(
        self,
        *,
        entry_id: str,
        user_id: str,
        delta: int,
        reason: str,
        idempotency_key: str,
        reference_id: str | None = None,
    ) -> CreditLedgerEntry: ...

    @abstractmethod
    def list_credit_ledger(self, user_id: str, limit: int = 50) -> list[CreditLedgerEntry]: ...

    # Stripe Webhook Idempotency
    @abstractmethod
    def record_stripe_event_if_new(self, event_id: str, event_type: str) -> bool: ...

    # Jobs
    @abstractmethod
    def save_job(self, job: AnalysisJob) -> AnalysisJob: ...

    @abstractmethod
    def get_job(self, job_id: str) -> AnalysisJob | None: ...

    @abstractmethod
    def list_jobs_for_user(self, user_id: str, limit: int = 50) -> list[AnalysisJob]: ...

    # Videos, Sequences & Embeddings
    @abstractmethod
    def save_video(self, video: VideoV1) -> VideoV1: ...

    @abstractmethod
    def get_video(self, video_id: str) -> VideoV1 | None: ...

    @abstractmethod
    def list_videos_for_user(self, user_id: str, team_id: str | None = None) -> list[VideoV1]: ...

    @abstractmethod
    def update_video_visibility(
        self, video_id: str, visibility: Visibility, permission_status: str | None = None
    ) -> VideoV1 | None: ...

    @abstractmethod
    def save_sequences(self, video_id: str, sequences: list[SceneSequenceV1]) -> None: ...

    @abstractmethod
    def get_sequences_for_video(self, video_id: str) -> list[SceneSequenceV1]: ...

    @abstractmethod
    def get_sequence(self, sequence_id: str) -> SceneSequenceV1 | None: ...

    @abstractmethod
    def save_sequence_embedding(self, sequence_id: str, video_id: str, vector: list[float]) -> None: ...

    @abstractmethod
    def save_video_embedding(self, video_id: str, vector: list[float]) -> None: ...

    @abstractmethod
    def search_sequence_vectors(
        self,
        *,
        query_vector: list[float] | None,
        viewer_user_id: str | None,
        viewer_team_id: str | None,
        include_private: bool = True,
        include_team: bool = True,
        include_shared: bool = True,
        product_category: str | None = None,
        video_type: str | None = None,
        narrative_role: str | None = None,
        audio_mode: str | None = None,
        min_duration: float | None = None,
        max_duration: float | None = None,
        limit: int = 50,
    ) -> list[tuple[SceneSequenceV1, VideoV1, float]]: ...

    @abstractmethod
    def find_most_similar_shared_video(
        self, video_vector: list[float], exclude_video_id: str | None = None
    ) -> tuple[str | None, float]: ...

    # Evaluations & Admin Review Queue
    @abstractmethod
    def save_evaluation(self, evaluation: EvaluationV1) -> EvaluationV1: ...

    @abstractmethod
    def get_evaluation_for_video(self, video_id: str) -> EvaluationV1 | None: ...

    @abstractmethod
    def list_admin_review_queue(self, include_resolved: bool = False) -> list[tuple[VideoV1, EvaluationV1]]: ...

    # Consent Logs
    @abstractmethod
    def save_consent(self, consent: ContributionConsent) -> ContributionConsent: ...

    @abstractmethod
    def get_consent_for_video(self, video_id: str) -> ContributionConsent | None: ...

    # Takedowns
    @abstractmethod
    def save_takedown(self, report: TakedownReport) -> TakedownReport: ...

    @abstractmethod
    def get_takedown(self, takedown_id: str) -> TakedownReport | None: ...

    @abstractmethod
    def list_takedowns(self, status: str | None = None) -> list[TakedownReport]: ...

    @abstractmethod
    def find_videos_by_source_url(self, source_url: str) -> list[VideoV1]: ...
