"""Versioned Schema v1.0.0 for Video Reference Intelligence."""

from datetime import datetime, timezone
from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field, model_validator


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class Visibility(str, Enum):
    PRIVATE = "private"
    TEAM = "team"
    SHARED = "shared"


class SourcePlatform(str, Enum):
    DIRECT_UPLOAD = "direct_upload"
    DIRECT_URL = "direct_url"
    YOUTUBE = "youtube"
    VIMEO = "vimeo"
    LOOM = "loom"
    OTHER = "other"


class AccessMethod(str, Enum):
    AUTHORIZED_UPLOAD = "authorized_upload"
    OFFICIAL_OEMBED_CAPTIONS = "official_oembed_captions"
    DIRECT_HTTPS_MEDIA = "direct_https_media"


class PermissionStatus(str, Enum):
    USER_AUTHORIZED = "user_authorized"
    PUBLIC_METADATA_ONLY = "public_metadata_only"
    TEAM_LICENSED = "team_licensed"
    TAKEDOWN_REMOVED = "takedown_removed"
    RESTRICTED = "restricted"


class AnalysisStatus(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class JobStage(str, Enum):
    SOURCE_VALIDATION = "source_validation"
    MEDIA_PREPARATION = "media_preparation"
    TEMPORAL_SEGMENTATION = "temporal_segmentation"
    AUDIO_WHISPER = "audio_whisper"
    VISUAL_ANALYSIS = "visual_analysis"
    NARRATIVE_ANALYSIS = "narrative_analysis"
    CREATIVE_ABSTRACTION = "creative_abstraction"
    EVALUATION_ROUTING = "evaluation_routing"
    PERSISTENCE_SETTLEMENT = "persistence_settlement"
    COMPLETED = "completed"


class ProcessingMode(str, Enum):
    MANAGED = "managed"
    BYOK = "byok"


class AudioEventType(str, Enum):
    VOICEOVER = "voiceover"
    MUSIC = "music"
    SFX = "sfx"
    SILENCE = "silence"


class AudioStorytellingMode(str, Enum):
    VOICEOVER_LED = "voiceover_led"
    TEXT_LED = "text_led"
    MUSIC_LED = "music_led"
    SILENT = "silent"
    HYBRID = "hybrid"


class NarrativeRole(str, Enum):
    HOOK = "hook"
    PROBLEM = "problem"
    REVEAL = "reveal"
    DEMONSTRATION = "demonstration"
    BENEFIT_PROOF = "benefit_proof"
    CLOSE = "close"
    TRANSITION = "transition"
    OTHER = "other"


class TriageDecision(str, Enum):
    AUTO_APPROVE = "auto_approve"
    AUTO_REJECT = "auto_reject"
    ADMIN_REVIEW = "admin_review"


class HumanReviewDecision(str, Enum):
    NOT_REQUIRED = "not_required"
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"
    EDITED_AND_APPROVED = "edited_and_approved"


class TakedownStatus(str, Enum):
    OPEN = "open"
    UNDER_REVIEW = "under_review"
    REMOVED = "removed"
    DISMISSED = "dismissed"


class ModelVersions(BaseModel):
    """Provenance of models used for analysis."""

    whisper_version: str = "whisper-1"
    vlm_version: str = "gpt-4o-mini"
    embedding_version: str = "text-embedding-3-small"
    processing_mode: ProcessingMode = ProcessingMode.MANAGED
    pipeline_version: str = "1.0.0"


class SourceProvenance(BaseModel):
    """Rights, attribution, and ingestion provenance for a source reference."""

    access_method: AccessMethod
    permission_status: PermissionStatus
    attribution: str = ""
    rights_declaration: str = ""
    keyframe_retention_permitted: bool = False
    source_media_retained: bool = False
    ttl_deleted_at: datetime | None = None


class TranscriptWord(BaseModel):
    word: str
    start_time: float = Field(ge=0.0)
    end_time: float = Field(ge=0.0)
    confidence: float = Field(default=0.9, ge=0.0, le=1.0)


class TranscriptSegment(BaseModel):
    segment_id: str
    start_time: float = Field(ge=0.0)
    end_time: float = Field(ge=0.0)
    text: str
    confidence: float = Field(default=0.9, ge=0.0, le=1.0)
    words: list[TranscriptWord] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_timestamps(self) -> "TranscriptSegment":
        if self.end_time < self.start_time:
            raise ValueError("TranscriptSegment end_time must be >= start_time")
        return self


class AudioEvent(BaseModel):
    event_type: AudioEventType
    start_time: float = Field(ge=0.0)
    end_time: float = Field(ge=0.0)
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)
    notes: str = ""

    @model_validator(mode="after")
    def _validate_timestamps(self) -> "AudioEvent":
        if self.end_time < self.start_time:
            raise ValueError("AudioEvent end_time must be >= start_time")
        return self


class ObservableFacts(BaseModel):
    """Strictly observable visual, UI, typography, and audio facts for a sequence."""

    shot_description: str
    ui_presentation: str = ""
    keyframe_refs: list[str] = Field(default_factory=list)
    camera_movement: str = "static"
    zoom_effects: str = "none"
    transitions: str = "hard_cut"
    motion_graphics: str = "none"
    typography: str = ""
    color_palette: list[str] = Field(default_factory=list)
    visual_hierarchy: str = ""
    cursor_treatment: str = "none"
    callouts: list[str] = Field(default_factory=list)
    audio_events: list[AudioEvent] = Field(default_factory=list)
    transcript_segments: list[TranscriptSegment] = Field(default_factory=list)


class CreativeInterpretation(BaseModel):
    """Creative reasoning, reusable abstraction, and transferability guidance."""

    narrative_role: NarrativeRole = NarrativeRole.DEMONSTRATION
    communication_goal: str
    audio_storytelling_mode: AudioStorytellingMode = AudioStorytellingMode.HYBRID
    techniques: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    why_it_works: str
    attention_direction: str = ""
    reusability_guidance: str
    limitations_and_failure_cases: str
    anti_copying_note: str = (
        "Adapt underlying pacing, hierarchy, and reveal mechanics; do not copy proprietary visuals or wording shot-for-shot."
    )
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)


class SceneSequenceV1(BaseModel):
    """Timestamped sequence unit with strict separation of observable facts and interpretations."""

    schema_version: Literal["1.0.0"] = "1.0.0"
    sequence_id: str
    video_id: str
    sequence_index: int = Field(ge=0)
    start_time: float = Field(ge=0.0)
    end_time: float = Field(gt=0.0)
    duration_seconds: float = Field(gt=0.0)
    observable_facts: ObservableFacts
    creative_interpretation: CreativeInterpretation

    @model_validator(mode="after")
    def _validate_range(self) -> "SceneSequenceV1":
        if self.end_time <= self.start_time:
            raise ValueError("SceneSequenceV1 end_time must be > start_time")
        return self


class VideoV1(BaseModel):
    """Top-level analyzed video metadata record (Schema v1.0.0)."""

    schema_version: Literal["1.0.0"] = "1.0.0"
    video_id: str
    owner_id: str
    team_id: str | None = None
    visibility: Visibility = Visibility.PRIVATE
    source_url: str | None = None
    source_platform: SourcePlatform
    title: str = "Untitled Product Video"
    creator_publisher: str | None = None
    duration_seconds: float = Field(ge=0.0)
    width: int = Field(default=0, ge=0)
    height: int = Field(default=0, ge=0)
    aspect_ratio: str = "16:9"
    fps: float = Field(default=30.0, ge=0.0)
    language: str = "en"
    has_audio: bool = True
    product_category: str = "saas"
    video_type: str = "product_demo"
    provenance: SourceProvenance
    analysis_status: AnalysisStatus = AnalysisStatus.QUEUED
    model_versions: ModelVersions = Field(default_factory=ModelVersions)
    full_transcript: str = ""
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)


class EvaluationV1(BaseModel):
    """Multi-dimensional quality, novelty, rights, and review evaluation (Schema v1.0.0)."""

    schema_version: Literal["1.0.0"] = "1.0.0"
    evaluation_id: str
    video_id: str
    # Distinct evaluation dimensions
    production_quality: float = Field(ge=0.0, le=1.0)
    storytelling: float = Field(ge=0.0, le=1.0)
    product_clarity: float = Field(ge=0.0, le=1.0)
    motion_design_execution: float = Field(ge=0.0, le=1.0)
    demonstration_usefulness: float = Field(ge=0.0, le=1.0)
    reusability: float = Field(ge=0.0, le=1.0)
    novelty: float = Field(ge=0.0, le=1.0)
    annotation_completeness: float = Field(ge=0.0, le=1.0)
    annotation_confidence: float = Field(ge=0.0, le=1.0)
    rights_eligibility: float = Field(ge=0.0, le=1.0)

    overall_quality_score: float = Field(ge=0.0, le=1.0)
    contribution_value_score: float = Field(ge=0.0, le=1.0)
    max_corpus_similarity: float = Field(default=0.0, ge=0.0, le=1.0)
    duplicate_of_video_id: str | None = None

    evaluator_provenance: str = "vri-evaluator-v1.0.0"
    dimension_explanations: dict[str, str] = Field(default_factory=dict)
    hard_rejection_flags: list[str] = Field(default_factory=list)
    triage_decision: TriageDecision
    human_review_decision: HumanReviewDecision = HumanReviewDecision.NOT_REQUIRED
    human_reviewer_id: str | None = None
    human_review_notes: str = ""
    reviewed_at: datetime | None = None
    created_at: datetime = Field(default_factory=utc_now)


class ContributionConsent(BaseModel):
    """Explicit opt-in record required before any eligible record enters the shared corpus."""

    consent_id: str
    video_id: str
    user_id: str
    opted_in: bool
    rights_confirmed: bool
    reward_credits_granted: int = 0
    consented_at: datetime = Field(default_factory=utc_now)


class TakedownReport(BaseModel):
    """Public rights-holder / DMCA reporting and takedown audit record."""

    takedown_id: str
    target_video_id: str | None = None
    target_source_url: str | None = None
    reporter_name: str
    reporter_email: str
    rights_holder_org: str = ""
    reason: str
    evidence_url: str | None = None
    status: TakedownStatus = TakedownStatus.OPEN
    resolution_notes: str = ""
    resolved_by: str | None = None
    created_at: datetime = Field(default_factory=utc_now)
    resolved_at: datetime | None = None


class AnalysisJob(BaseModel):
    """Asynchronous 9-stage pipeline job state."""

    job_id: str
    video_id: str
    owner_id: str
    team_id: str | None = None
    status: AnalysisStatus = AnalysisStatus.QUEUED
    current_stage: JobStage = JobStage.SOURCE_VALIDATION
    completed_stages: list[JobStage] = Field(default_factory=list)
    processing_mode: ProcessingMode = ProcessingMode.MANAGED
    credits_reserved: int = 0
    credits_settled: int = 0
    error_message: str | None = None
    attempts: int = 0
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)


class VideoAnalysisReportV1(BaseModel):
    """Complete private or shared analysis report returned to users and agents."""

    schema_version: Literal["1.0.0"] = "1.0.0"
    video: VideoV1
    sequences: list[SceneSequenceV1]
    evaluation: EvaluationV1 | None = None
    consent: ContributionConsent | None = None
    usage_restrictions: str = (
        "Reference knowledge only. Do not copy copyrighted visuals, brand assets, or copy shot-for-shot."
    )
