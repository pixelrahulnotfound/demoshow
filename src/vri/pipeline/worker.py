"""Asynchronous 9-stage analysis pipeline runner with stage checkpoints, retries, and TTL cleanup."""

import asyncio
import logging
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from vri.billing import BillingService
from vri.config import Settings
from vri.pipeline.stage1_validation import (
    ValidatedSource,
    validate_upload_source,
    validate_url_source,
)
from vri.pipeline.stage2_media import WorkspaceManager, prepare_media
from vri.pipeline.stage3_segment import segment_video
from vri.pipeline.stage4_audio import analyze_audio_with_whisper
from vri.pipeline.stage5_visual import analyze_visual_segments
from vri.pipeline.stage6_narrative import infer_narrative_roles
from vri.pipeline.stage7_creative import build_creative_sequences
from vri.pipeline.stage8_eval import evaluate_video_and_route
from vri.pipeline.stage9_persist import persist_pipeline_outputs
from vri.retrieval.embeddings import (
    embed_text,
    sequence_to_embedding_text,
    video_to_embedding_text,
)
from vri.schemas.v1 import (
    AnalysisJob,
    AnalysisStatus,
    JobStage,
    ModelVersions,
    ProcessingMode,
    SourceProvenance,
    VideoAnalysisReportV1,
    VideoV1,
    Visibility,
)
from vri.security import redact_exception
from vri.storage.base import Repository

logger = logging.getLogger(__name__)


@dataclass
class PipelineSubmission:
    job_id: str
    video_id: str
    owner_id: str
    team_id: str | None
    visibility: Visibility
    product_category: str
    video_type: str
    processing_mode: ProcessingMode
    rights_confirmed: bool
    opt_in_contribute: bool
    attribution: str
    title: str | None = None
    # Upload input
    upload_path: Path | None = None
    original_filename: str | None = None
    content_type: str | None = None
    # URL input
    raw_url: str | None = None
    # Ephemeral BYOK keys (never persisted to DB, logs, or exceptions)
    byok_whisper_key: str | None = None
    byok_vlm_key: str | None = None
    # Control flags
    resolve_dns: bool = True
    fetch_remote_oembed: bool = True


class PipelineRunner:
    """Executes and tracks the 9-stage video analysis pipeline asynchronously."""

    def __init__(self, repo: Repository, billing: BillingService, settings: Settings) -> None:
        self.repo = repo
        self.billing = billing
        self.settings = settings
        self.workspaces = WorkspaceManager(settings.temp_dir, settings.media_ttl_seconds)
        self._tasks: set[asyncio.Task] = set()

    def _checkpoint(self, job: AnalysisJob, stage: JobStage) -> None:
        if stage not in job.completed_stages and stage != JobStage.COMPLETED:
            pass
        job.current_stage = stage
        job.updated_at = datetime.now(timezone.utc)
        self.repo.save_job(job)

    def _complete_stage(self, job: AnalysisJob, stage: JobStage) -> None:
        if stage not in job.completed_stages:
            job.completed_stages.append(stage)
        job.updated_at = datetime.now(timezone.utc)
        self.repo.save_job(job)

    def run_sync(self, submission: PipelineSubmission) -> VideoAnalysisReportV1:
        """Run all 9 stages synchronously with guaranteed ephemeral cleanup and credit safety."""
        job = self.repo.get_job(submission.job_id)
        if job is None:
            job = AnalysisJob(
                job_id=submission.job_id,
                video_id=submission.video_id,
                owner_id=submission.owner_id,
                team_id=submission.team_id,
                status=AnalysisStatus.RUNNING,
                processing_mode=submission.processing_mode,
            )
        job.status = AnalysisStatus.RUNNING
        job.attempts += 1
        self.repo.save_job(job)

        ws_dir: Path | None = None
        secrets_tuple = tuple(
            k for k in (submission.byok_whisper_key, submission.byok_vlm_key) if k
        )
        # Keep initial visibility strictly private or team; shared requires Stage 9 opt-in + approval
        initial_visibility = (
            Visibility.TEAM
            if submission.visibility == Visibility.TEAM and submission.team_id
            else Visibility.PRIVATE
        )

        try:
            ws_dir = self.workspaces.create_workspace(submission.job_id)

            # Stage 1: Source Validation
            self._checkpoint(job, JobStage.SOURCE_VALIDATION)
            if submission.upload_path is not None:
                validated: ValidatedSource = validate_upload_source(
                    file_path=submission.upload_path,
                    original_filename=submission.original_filename or "upload.mp4",
                    content_type=submission.content_type,
                    title=submission.title,
                    rights_confirmed=submission.rights_confirmed,
                    attribution=submission.attribution,
                    settings=self.settings,
                )
            elif submission.raw_url:
                validated = validate_url_source(
                    raw_url=submission.raw_url,
                    title=submission.title,
                    rights_confirmed=submission.rights_confirmed,
                    attribution=submission.attribution,
                    settings=self.settings,
                    resolve_dns=submission.resolve_dns,
                    fetch_remote_oembed=submission.fetch_remote_oembed,
                )
            else:
                raise ValueError("Submission must provide either an upload file or a supported URL.")
            self._complete_stage(job, JobStage.SOURCE_VALIDATION)

            # Stage 2: Media Preparation
            self._checkpoint(job, JobStage.MEDIA_PREPARATION)
            media = prepare_media(validated, ws_dir, self.settings)
            self._complete_stage(job, JobStage.MEDIA_PREPARATION)

            # Stage 3: Temporal Segmentation
            self._checkpoint(job, JobStage.TEMPORAL_SEGMENTATION)
            segments = segment_video(media)
            self._complete_stage(job, JobStage.TEMPORAL_SEGMENTATION)

            # Stage 4: Audio & Whisper
            self._checkpoint(job, JobStage.AUDIO_WHISPER)
            audio_res = analyze_audio_with_whisper(
                validated,
                media,
                segments,
                self.settings,
                byok_whisper_key=submission.byok_whisper_key,
            )
            self._complete_stage(job, JobStage.AUDIO_WHISPER)

            # Stage 5: Visual Analysis
            self._checkpoint(job, JobStage.VISUAL_ANALYSIS)
            facts_list, vlm_version = analyze_visual_segments(
                validated,
                media,
                segments,
                audio_res,
                self.settings,
                byok_vlm_key=submission.byok_vlm_key,
            )
            self._complete_stage(job, JobStage.VISUAL_ANALYSIS)

            # Stage 6: Narrative Analysis
            self._checkpoint(job, JobStage.NARRATIVE_ANALYSIS)
            narrative_pairs = infer_narrative_roles(segments, facts_list, media.duration_seconds)
            self._complete_stage(job, JobStage.NARRATIVE_ANALYSIS)

            # Stage 7: Creative Abstraction
            self._checkpoint(job, JobStage.CREATIVE_ABSTRACTION)
            sequences = build_creative_sequences(
                video_id=submission.video_id,
                source=validated,
                segments=segments,
                facts_list=facts_list,
                narrative_pairs=narrative_pairs,
                product_category=submission.product_category,
            )
            self._complete_stage(job, JobStage.CREATIVE_ABSTRACTION)

            # Build VideoV1 record (zero source media retained by default)
            now = datetime.now(timezone.utc)
            video = VideoV1(
                video_id=submission.video_id,
                owner_id=submission.owner_id,
                team_id=submission.team_id,
                visibility=initial_visibility,
                source_url=validated.source_url,
                source_platform=validated.source_platform,
                title=validated.title,
                creator_publisher=validated.creator_publisher,
                duration_seconds=media.duration_seconds,
                width=media.width,
                height=media.height,
                aspect_ratio=media.aspect_ratio,
                fps=media.fps,
                language=media.language,
                has_audio=media.has_audio,
                product_category=submission.product_category,
                video_type=submission.video_type,
                provenance=SourceProvenance(
                    access_method=validated.access_method,
                    permission_status=validated.permission_status,
                    attribution=validated.attribution,
                    rights_declaration=(
                        "Authorized by submitter"
                        if submission.rights_confirmed
                        else "Metadata/captions only"
                    ),
                    keyframe_retention_permitted=validated.keyframe_retention_permitted,
                    source_media_retained=False,
                    ttl_deleted_at=now,
                ),
                analysis_status=AnalysisStatus.COMPLETED,
                model_versions=ModelVersions(
                    whisper_version=audio_res.whisper_version,
                    vlm_version=vlm_version,
                    embedding_version=self.settings.embedding_model,
                    processing_mode=submission.processing_mode,
                ),
                full_transcript=audio_res.full_transcript,
                created_at=now,
                updated_at=now,
            )

            # Stage 8: Evaluation & Review Routing
            self._checkpoint(job, JobStage.EVALUATION_ROUTING)
            embed_key = submission.byok_vlm_key or submission.byok_whisper_key
            video_vec = embed_text(
                video_to_embedding_text(video, sequences), self.settings, byok_key=embed_key
            )
            seq_vecs = [
                embed_text(
                    sequence_to_embedding_text(video, seq), self.settings, byok_key=embed_key
                )
                for seq in sequences
            ]
            dup_id, max_sim = self.repo.find_most_similar_shared_video(
                video_vec, exclude_video_id=video.video_id
            )
            evaluation = evaluate_video_and_route(
                video=video,
                sequences=sequences,
                max_corpus_similarity=max_sim,
                duplicate_of_video_id=dup_id,
                settings=self.settings,
            )
            self._complete_stage(job, JobStage.EVALUATION_ROUTING)

            # Stage 9: Persistence & Settlement
            self._checkpoint(job, JobStage.PERSISTENCE_SETTLEMENT)
            video, evaluation, consent = persist_pipeline_outputs(
                repo=self.repo,
                billing=self.billing,
                settings=self.settings,
                job=job,
                video=video,
                sequences=sequences,
                video_vector=video_vec,
                sequence_vectors=seq_vecs,
                evaluation=evaluation,
                opt_in_contribute=submission.opt_in_contribute,
                rights_confirmed=submission.rights_confirmed,
            )
            self._complete_stage(job, JobStage.PERSISTENCE_SETTLEMENT)

            job.status = AnalysisStatus.COMPLETED
            job.current_stage = JobStage.COMPLETED
            job.updated_at = datetime.now(timezone.utc)
            self.repo.save_job(job)

            return VideoAnalysisReportV1(
                video=video,
                sequences=sequences,
                evaluation=evaluation,
                consent=consent,
            )

        except Exception as exc:
            safe_err = redact_exception(exc, extra_secrets=secrets_tuple)
            logger.warning("Pipeline job %s failed: %s", submission.job_id, safe_err)
            job.status = AnalysisStatus.FAILED
            job.error_message = safe_err
            job.updated_at = datetime.now(timezone.utc)
            self.repo.save_job(job)
            if job.credits_reserved > 0 and job.credits_settled == 0:
                self.billing.refund_analysis_credits(
                    user_id=job.owner_id,
                    job_id=job.job_id,
                    reserved_amount=job.credits_reserved,
                )
            raise
        finally:
            # Zero default retention: always clean ephemeral workspace and uploaded temp media
            self.workspaces.cleanup_workspace(ws_dir)
            if submission.upload_path and submission.upload_path.exists():
                submission.upload_path.unlink(missing_ok=True)
            # Clear ephemeral BYOK references
            submission.byok_whisper_key = None
            submission.byok_vlm_key = None

    def enqueue(self, submission: PipelineSubmission) -> AnalysisJob:
        """Create a queued job and launch asynchronous background execution."""
        job = AnalysisJob(
            job_id=submission.job_id,
            video_id=submission.video_id,
            owner_id=submission.owner_id,
            team_id=submission.team_id,
            status=AnalysisStatus.QUEUED,
            current_stage=JobStage.SOURCE_VALIDATION,
            processing_mode=submission.processing_mode,
        )
        user = self.repo.get_user_by_id(submission.owner_id)
        if user is None:
            raise KeyError(f"User not found: {submission.owner_id}")
        reserve_entry = self.billing.reserve_analysis_credits(
            user, job_id=job.job_id, processing_mode=submission.processing_mode
        )
        job.credits_reserved = abs(reserve_entry.delta)
        self.repo.save_job(job)

        async def _runner() -> None:
            try:
                await asyncio.to_thread(self.run_sync, submission)
            except Exception:
                # Error & refund already recorded on job inside run_sync
                pass

        try:
            loop = asyncio.get_running_loop()
            task = loop.create_task(_runner())
            self._tasks.add(task)
            task.add_done_callback(self._tasks.discard)
        except RuntimeError:
            # No active event loop (e.g., synchronous CLI invocation)
            try:
                self.run_sync(submission)
            except Exception:
                pass

        return self.repo.get_job(job.job_id) or job
