"""Application configuration via Pydantic v2 Settings."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed runtime configuration for VRI."""

    model_config = SettingsConfigDict(
        env_prefix="VRI_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    env: Literal["development", "test", "production"] = "development"
    base_url: str = "http://localhost:8000"
    database_url: str = "sqlite:///./vri_dev.db"
    redis_url: str | None = None

    # Auth & Security
    jwt_secret: SecretStr = Field(
        default=SecretStr("dev-only-insecure-secret-change-in-production-32bytes")
    )
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = 60 * 24 * 7
    admin_emails: str = "admin@videoref.local"

    # Managed Provider Keys (optional in dev/test; required for live cloud inference)
    managed_openai_api_key: SecretStr | None = None
    managed_vlm_api_key: SecretStr | None = None
    whisper_model: str = "whisper-1"
    vlm_model: str = "gpt-4o-mini"
    embedding_model: str = "text-embedding-3-small"
    embedding_dim: int = 128

    # Stripe Billing
    stripe_secret_key: SecretStr | None = None
    stripe_webhook_secret: SecretStr | None = None

    # Media, Storage & Limits
    temp_dir: Path = Path("./tmp_workspaces")
    media_ttl_seconds: int = 300
    max_upload_bytes: int = 100 * 1024 * 1024  # 100 MB
    max_video_duration_seconds: float = 600.0  # 10 min
    http_timeout_seconds: float = 10.0
    max_redirects: int = 3

    # Rate limits (requests per minute)
    rate_limit_ip_rpm: int = 120
    rate_limit_account_rpm: int = 90

    # Pipeline & Evaluation Thresholds
    allow_local_inference_fallback: bool = True
    eval_auto_approve_threshold: float = 0.78
    eval_auto_reject_threshold: float = 0.45
    duplicate_similarity_threshold: float = 0.92
    contribute_reward_credits: int = 15

    def admin_email_set(self) -> set[str]:
        return {e.strip().lower() for e in self.admin_emails.split(",") if e.strip()}


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()
