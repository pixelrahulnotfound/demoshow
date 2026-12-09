"""Tests for Phase 2: Real FFmpeg/OpenCV 9-stage pipeline, BYOK safety, and TTL cleanup."""

import subprocess
from pathlib import Path

import pytest

from vri.auth import AuthService
from vri.billing import BillingService
from vri.config import Settings
from vri.pipeline import PipelineRunner, PipelineSubmission
from vri.schemas.v1 import (
    AnalysisStatus,
    JobStage,
    ProcessingMode,
    SourcePlatform,
    Visibility,
)
from vri.storage import SQLiteNumpyRepository


def _create_synthetic_mp4(path: Path) -> None:
    """Create a 4.5s multi-scene MP4 with audio tone + distinct visual cuts using ffmpeg."""
    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "lavfi",
        "-i",
        "color=c=#0F172A:s=1280x720:d=1.5:r=24",
        "-f",
        "lavfi",
        "-i",
        "testsrc2=s=1280x720:d=1.5:r=24",
        "-f",
        "lavfi",
        "-i",
        "color=c=#2563EB:s=1280x720:d=1.5:r=24",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:duration=4.5",
        "-filter_complex",
        "[0:v][1:v][2:v]concat=n=3:v=1:a=0[v]",
        "-map",
        "[v]",
        "-map",
        "3:a",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-shortest",
        str(path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30, check=False)
    assert proc.returncode == 0, f"ffmpeg failed: {proc.stderr}"


def test_real_media_9_stage_pipeline_and_ttl_cleanup(tmp_path: Path) -> None:
    settings = Settings(
        env="test",
        database_url=f"sqlite:///{tmp_path / 'vri.db'}",
        temp_dir=tmp_path / "workspaces",
        jwt_secret="test-secret-32-bytes-minimum-123456",
        allow_local_inference_fallback=True,
    )
    repo = SQLiteNumpyRepository(str(tmp_path / "vri.db"))
    auth = AuthService(repo, settings)
    billing = BillingService(repo, settings)
    runner = PipelineRunner(repo, billing, settings)

    user, _ = auth.signup(email="creator@demo.io", password="StrongPassword123!")
    repo.update_user_tier_and_customer(user.user_id, tier="pro")

    upload_file = tmp_path / "staged_demo.mp4"
    _create_synthetic_mp4(upload_file)
    assert upload_file.exists()

    submission = PipelineSubmission(
        job_id="job_real_1",
        video_id="vid_real_1",
        owner_id=user.user_id,
        team_id=user.team_id,
        visibility=Visibility.PRIVATE,
        product_category="devtools",
        video_type="product_demo",
        processing_mode=ProcessingMode.BYOK,
        rights_confirmed=True,
        opt_in_contribute=False,
        attribution="Demo Creator",
        title="Acme Deploy Demo",
        upload_path=upload_file,
        original_filename="acme_deploy.mp4",
        content_type="video/mp4",
        byok_whisper_key="sk-ephemeral-whisper-secret-123456",
        byok_vlm_key="sk-ephemeral-vlm-secret-123456",
    )

    job = runner.enqueue(submission)
    assert job.status == AnalysisStatus.COMPLETED
    assert JobStage.PERSISTENCE_SETTLEMENT in job.completed_stages
    assert len(job.completed_stages) == 9

    # Zero default source retention: upload file and workspace must be deleted
    assert not upload_file.exists()
    assert not (settings.temp_dir / "job_real_1").exists()

    # Ephemeral BYOK keys must never be stored in video/job/eval payloads
    video = repo.get_video("vid_real_1")
    assert video is not None
    assert video.visibility == Visibility.PRIVATE
    assert video.width == 1280 and video.height == 720
    assert video.aspect_ratio == "16:9"
    assert 4.0 <= video.duration_seconds <= 5.0
    assert video.provenance.source_media_retained is False
    assert "sk-ephemeral" not in video.model_dump_json()

    seqs = repo.get_sequences_for_video("vid_real_1")
    assert len(seqs) >= 2
    for s in seqs:
        assert s.end_time > s.start_time
        assert s.observable_facts.shot_description
        assert s.creative_interpretation.why_it_works
        assert s.creative_interpretation.limitations_and_failure_cases

    # Credits settled at reduced BYOK rate (2 credits for <=1 min)
    refreshed_user = repo.get_user_by_id(user.user_id)
    assert refreshed_user.credits_balance == 25 - 2


def test_url_submission_metadata_only_and_private_even_if_opt_in_pending(tmp_path: Path) -> None:
    settings = Settings(
        env="test",
        database_url=f"sqlite:///{tmp_path / 'vri2.db'}",
        temp_dir=tmp_path / "workspaces2",
        jwt_secret="test-secret-32-bytes-minimum-123456",
    )
    repo = SQLiteNumpyRepository(str(tmp_path / "vri2.db"))
    auth = AuthService(repo, settings)
    billing = BillingService(repo, settings)
    runner = PipelineRunner(repo, billing, settings)

    user, _ = auth.signup(email="urluser@demo.io", password="StrongPassword123!")

    submission = PipelineSubmission(
        job_id="job_url_1",
        video_id="vid_url_1",
        owner_id=user.user_id,
        team_id=None,
        visibility=Visibility.PRIVATE,
        product_category="ai",
        video_type="launch_video",
        processing_mode=ProcessingMode.MANAGED,
        rights_confirmed=False,  # Metadata/captions only, not rights-confirmed for public sharing
        opt_in_contribute=True,
        attribution="YouTube Creator",
        title="AI Agent Launch Walkthrough",
        raw_url="https://www.youtube.com/watch?v=abc123XYZ",
        resolve_dns=False,
        fetch_remote_oembed=False,
    )
    job = runner.enqueue(submission)
    assert job.status == AnalysisStatus.COMPLETED

    video = repo.get_video("vid_url_1")
    assert video is not None
    assert video.source_platform == SourcePlatform.YOUTUBE
    # User always gets private report even when contribution is routed/rejected for shared corpus
    assert video.visibility == Visibility.PRIVATE
    ev = repo.get_evaluation_for_video("vid_url_1")
    assert ev is not None
    assert 0.0 <= ev.overall_quality_score <= 1.0
