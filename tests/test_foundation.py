"""Tests for Phase 1 Foundation: security, schemas, repository, auth, and billing."""

import hashlib
import hmac
import json
import time

import pytest

from vri.auth import AuthError, AuthService
from vri.billing import BillingService, QuotaExceededError, StripeSignatureError
from vri.config import Settings
from vri.schemas.v1 import (
    AccessMethod,
    CreativeInterpretation,
    NarrativeRole,
    ObservableFacts,
    PermissionStatus,
    ProcessingMode,
    SceneSequenceV1,
    SourcePlatform,
    SourceProvenance,
    VideoV1,
    Visibility,
)
from vri.security import (
    InMemoryRateLimiter,
    SSRFError,
    UnsupportedSourceError,
    UploadValidationError,
    redact_dict,
    redact_exception,
    redact_text,
    screen_content_safety,
    validate_and_parse_video_url,
    validate_video_upload,
)
from vri.storage import SQLiteNumpyRepository
from vri.storage.sqlite_repo import InsufficientCreditsError


def make_settings(**overrides) -> Settings:
    defaults = dict(
        env="test",
        database_url="sqlite:///:memory:",
        jwt_secret="test-secret-32-bytes-minimum-123456",
        stripe_webhook_secret="whsec_test_secret_value_12345",
        admin_emails="admin@example.com",
    )
    defaults.update(overrides)
    return Settings(**defaults)


def test_secret_redaction_never_leaks_byok_or_keys() -> None:
    byok = "sk-proj-supersecretbyok1234567890abcdef"
    gemini = "AIzaSyD1234567890abcdefghijklmnopqrs"
    vri_key = "vri_live_abcdefghijklmnopqrstuvwxyz1234"
    msg = redact_text(f"Error calling provider with {byok} and {gemini} and {vri_key}")
    assert byok not in msg
    assert gemini not in msg
    assert vri_key not in msg
    assert msg.count("[REDACTED]") == 3

    nested = redact_dict(
        {
            "byok_whisper_key": "custom-secret-key",
            "headers": {"Authorization": f"Bearer {byok}"},
            "safe": "hello",
        }
    )
    assert nested["byok_whisper_key"] == "[REDACTED]"
    assert nested["headers"]["Authorization"] == "[REDACTED]"
    assert nested["safe"] == "hello"

    exc_text = redact_exception(RuntimeError(f"Auth failed for api_key={byok}"), extra_secrets=(byok,))
    assert byok not in exc_text


def test_ssrf_blocks_private_and_metadata_urls() -> None:
    for bad in (
        "http://127.0.0.1/video.mp4",
        "http://169.254.169.254/latest/meta-data/",
        "https://10.0.0.5/demo.mp4",
        "http://localhost:8000/test.mp4",
        "https://user:pass@youtube.com/watch?v=abc",
        "https://example.com:8443/demo.mp4",
    ):
        with pytest.raises(SSRFError):
            validate_and_parse_video_url(bad, resolve_dns=False)

    with pytest.raises(UnsupportedSourceError):
        validate_and_parse_video_url("file:///etc/passwd", resolve_dns=False)

    yt = validate_and_parse_video_url("https://youtu.be/dQw4w9WgXcQ", resolve_dns=False)
    assert yt.platform == SourcePlatform.YOUTUBE
    assert yt.external_id == "dQw4w9WgXcQ"
    assert yt.requires_official_api_only is True

    loom = validate_and_parse_video_url("https://www.loom.com/share/abc123def", resolve_dns=False)
    assert loom.platform == SourcePlatform.LOOM
    assert loom.external_id == "abc123def"


def test_upload_validation_and_safety_and_rate_limit() -> None:
    # Valid MP4 ftyp header
    mp4_header = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom"
    name = validate_video_upload(
        filename="../../evil/demo video?.mp4",
        content_type="video/mp4",
        header_bytes=mp4_header,
        total_size=1024,
        max_bytes=10_000,
    )
    assert "/" not in name and ".." not in name
    assert name.endswith(".mp4")

    # Spoofed extension with text magic bytes
    with pytest.raises(UploadValidationError):
        validate_video_upload(
            filename="shell.mp4",
            content_type="video/mp4",
            header_bytes=b"#!/bin/bash\nrm -rf /",
            total_size=128,
            max_bytes=10_000,
        )

    assert screen_content_safety("Linear product demo walkthrough").passed is True
    assert screen_content_safety("widevine crack drm rip tutorial").passed is False

    limiter = InMemoryRateLimiter(window_seconds=60)
    assert limiter.check_and_record("ip:1.2.3.4", 2)[0] is True
    assert limiter.check_and_record("ip:1.2.3.4", 2)[0] is True
    assert limiter.check_and_record("ip:1.2.3.4", 2)[0] is False


def test_auth_api_keys_and_visibility_isolation() -> None:
    settings = make_settings()
    repo = SQLiteNumpyRepository(":memory:")
    auth = AuthService(repo, settings)

    alice, alice_jwt = auth.signup(email="alice@test.io", password="StrongPassword123!", team_name="Alice Team")
    bob, _ = auth.signup(email="bob@test.io", password="StrongPassword123!")
    assert auth.authenticate_jwt(alice_jwt).user.user_id == alice.user_id

    key_rec, raw_key = auth.issue_api_key(alice, name="agent-prod", scopes=["search:read"])
    assert raw_key.startswith("vri_live_")
    assert key_rec.key_hash != raw_key
    principal = auth.authenticate_api_key(raw_key, required_scope="search:read")
    assert principal.user.user_id == alice.user_id

    with pytest.raises(AuthError):
        auth.authenticate_api_key(raw_key, required_scope="analyze:write")

    # Save a private video for Alice, a team video for Alice's team, and a shared video
    for idx, (vid, vis) in enumerate(
        [("vid_priv", Visibility.PRIVATE), ("vid_team", Visibility.TEAM), ("vid_shared", Visibility.SHARED)]
    ):
        video = VideoV1(
            video_id=vid,
            owner_id=alice.user_id,
            team_id=alice.team_id,
            visibility=vis,
            source_platform=SourcePlatform.DIRECT_UPLOAD,
            title=f"Video {vid}",
            duration_seconds=15.0,
            provenance=SourceProvenance(
                access_method=AccessMethod.AUTHORIZED_UPLOAD,
                permission_status=PermissionStatus.USER_AUTHORIZED,
            ),
        )
        repo.save_video(video)
        seq = SceneSequenceV1(
            sequence_id=f"seq_{idx}",
            video_id=vid,
            sequence_index=0,
            start_time=0.0,
            end_time=5.0,
            duration_seconds=5.0,
            observable_facts=ObservableFacts(shot_description="Clean SaaS dashboard zoom"),
            creative_interpretation=CreativeInterpretation(
                narrative_role=NarrativeRole.REVEAL,
                communication_goal="Show core workflow",
                why_it_works="High contrast focal zoom",
                reusability_guidance="Use 1.2x zoom on primary CTA",
                limitations_and_failure_cases="Avoid on dense tables",
            ),
        )
        repo.save_sequences(vid, [seq])
        repo.save_sequence_embedding(seq.sequence_id, vid, [1.0, 0.0, 0.0])

    # Bob only sees shared
    bob_hits = repo.search_sequence_vectors(
        query_vector=[1.0, 0.0, 0.0],
        viewer_user_id=bob.user_id,
        viewer_team_id=bob.team_id,
    )
    assert [v.video_id for _, v, _ in bob_hits] == ["vid_shared"]

    # Alice sees all three
    alice_hits = repo.search_sequence_vectors(
        query_vector=[1.0, 0.0, 0.0],
        viewer_user_id=alice.user_id,
        viewer_team_id=alice.team_id,
    )
    assert {v.video_id for _, v, _ in alice_hits} == {"vid_priv", "vid_team", "vid_shared"}


def test_billing_idempotency_and_stripe_webhook() -> None:
    settings = make_settings()
    repo = SQLiteNumpyRepository(":memory:")
    auth = AuthService(repo, settings)
    billing = BillingService(repo, settings)

    user, _ = auth.signup(email="founder@saas.io", password="StrongPassword123!")
    assert user.credits_balance == 25

    # Free user cannot use BYOK
    with pytest.raises(QuotaExceededError):
        billing.check_analysis_eligibility(user, processing_mode=ProcessingMode.BYOK)

    # Idempotent reserve
    e1 = billing.reserve_analysis_credits(user, job_id="job_1", processing_mode=ProcessingMode.MANAGED)
    e2 = billing.reserve_analysis_credits(user, job_id="job_1", processing_mode=ProcessingMode.MANAGED)
    assert e1.entry_id == e2.entry_id
    assert repo.get_user_by_id(user.user_id).credits_balance == 15

    # Cannot overdraft
    with pytest.raises(InsufficientCreditsError):
        repo.apply_credit_delta(
            entry_id="led_over",
            user_id=user.user_id,
            delta=-999,
            reason="overdraft",
            idempotency_key="overdraft_1",
        )

    # Signed Stripe webhook upgrades tier & grants monthly credits idempotently
    payload_obj = {
        "id": "evt_test_123",
        "type": "checkout.session.completed",
        "data": {
            "object": {
                "customer": "cus_123",
                "metadata": {
                    "user_id": user.user_id,
                    "item_type": "subscription",
                    "plan_or_pack_id": "pro",
                },
            }
        },
    }
    raw = json.dumps(payload_obj).encode("utf-8")
    ts = str(int(time.time()))
    sig = hmac.new(
        settings.stripe_webhook_secret.get_secret_value().encode("utf-8"),
        f"{ts}.".encode("utf-8") + raw,
        hashlib.sha256,
    ).hexdigest()
    header = f"t={ts},v1={sig}"

    res1 = billing.handle_stripe_webhook(raw, header)
    res2 = billing.handle_stripe_webhook(raw, header)
    assert res1["status"] == "processed"
    assert res2["status"] == "duplicate_ignored"

    updated = repo.get_user_by_id(user.user_id)
    assert updated.tier == "pro"
    assert updated.credits_balance == 15 + 250

    with pytest.raises(StripeSignatureError):
        billing.handle_stripe_webhook(raw, f"t={ts},v1=bad_sig")
