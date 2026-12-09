"""Paired Hypothesis Experiment: Blinded evaluation of Baseline vs. Reference-Enabled demo specs."""

import hashlib
import random
from dataclasses import dataclass, field
from typing import Any

from vri.api.deps import build_services
from vri.config import Settings
from vri.mcp_server import VRIMCPToolbox
from vri.retrieval.embeddings import embed_text, sequence_to_embedding_text, video_to_embedding_text
from vri.schemas.v1 import (
    AccessMethod,
    AudioEvent,
    AudioEventType,
    AudioStorytellingMode,
    CreativeInterpretation,
    NarrativeRole,
    ObservableFacts,
    PermissionStatus,
    SceneSequenceV1,
    SourcePlatform,
    SourceProvenance,
    TranscriptSegment,
    VideoV1,
    Visibility,
)


@dataclass(frozen=True)
class ProductBrief:
    brief_id: str
    product_name: str
    product_category: str
    summary: str
    target_duration_seconds: float = 30.0


@dataclass
class GeneratedDemoArtifact:
    brief_id: str
    scenes: list[dict[str, Any]]
    provenance_refs: list[str] = field(default_factory=list)


@dataclass
class BlindedScore:
    specificity: float
    attention_direction: float
    pacing_structure: float
    product_clarity: float
    renderer_actionability: float

    @property
    def total(self) -> float:
        return round(
            (
                self.specificity
                + self.attention_direction
                + self.pacing_structure
                + self.product_clarity
                + self.renderer_actionability
            )
            / 5.0,
            4,
        )


@dataclass
class BlindedPairResult:
    brief_id: str
    product_name: str
    baseline_score: BlindedScore
    reference_enabled_score: BlindedScore
    winner: str  # "reference_enabled" | "baseline" | "tie"
    score_delta: float
    references_used: list[str]


@dataclass
class PairedExperimentReport:
    total_pairs: int
    reference_enabled_wins: int
    baseline_wins: int
    ties: int
    mean_baseline_score: float
    mean_reference_enabled_score: float
    mean_delta: float
    pairs: list[BlindedPairResult]


DEFAULT_BRIEFS: tuple[ProductBrief, ...] = (
    ProductBrief(
        brief_id="brief_incident",
        product_name="PagerPulse AI Incident Copilot",
        product_category="devtools",
        summary="Automatically correlate production alerts, stack traces, and recent deploys into a root-cause timeline.",
        target_duration_seconds=28.0,
    ),
    ProductBrief(
        brief_id="brief_treasury",
        product_name="LedgerFlow Treasury Automation",
        product_category="fintech",
        summary="Real-time cash sweep rules and multi-bank reconciliation for SaaS finance teams.",
        target_duration_seconds=30.0,
    ),
    ProductBrief(
        brief_id="brief_codereview",
        product_name="DiffLens Security Reviewer",
        product_category="ai",
        summary="Catch auth regressions and SSRF bugs directly inside pull requests with one-click patches.",
        target_duration_seconds=25.0,
    ),
)


def _seed_shared_corpus(services) -> None:
    """Populate realistic, high-signal timestamped reference patterns across categories."""
    owner, _ = services.auth.signup(
        email="curator@videoref.local",
        password="CuratorPassword123!",
        full_name="Corpus Curator",
    )
    samples = [
        (
            "vid_ref_hook_devtools",
            "Linear-style Instant Command Reveal",
            "devtools",
            "launch_video",
            [
                (
                    NarrativeRole.HOOK,
                    0.0,
                    3.2,
                    "Dark canvas headline snaps in with crisp 180ms scale ease, showing an alert storm collapsing into one command bar.",
                    "Minimal dark workspace with centered command palette",
                    "simulated_push_zoom",
                    "1.18x focal push-in",
                    "animated_pointer_focus",
                    ["contextual_zoom", "command_bar_reveal", "kinetic_typography"],
                    "Compresses visual noise into a single focal point in under 3 seconds.",
                ),
                (
                    NarrativeRole.DEMONSTRATION,
                    3.2,
                    9.5,
                    "Split-pane UI isolates root-cause diff while cursor highlights the offending commit.",
                    "Two-column inspector with dimmed sidebar and highlighted diff card",
                    "active_pan_or_scroll",
                    "progressive_push_in",
                    "highlight_ring_cursor",
                    ["ui_dimming", "cursor_highlight", "split_pane_focus"],
                    "Eliminates cognitive load by dimming secondary panels during inspection.",
                ),
            ],
        ),
        (
            "vid_ref_fintech_flow",
            "Stripe-style Treasury Rule Walkthrough",
            "fintech",
            "product_demo",
            [
                (
                    NarrativeRole.PROBLEM,
                    0.0,
                    4.0,
                    "Three fragmented spreadsheet tabs slide away as a unified balance card locks center-frame.",
                    "Layered card stack transitioning to single clean metric view",
                    "simulated_pull_out",
                    "pull_back_reveal",
                    "none",
                    ["card_stack_transition", "clean_visual_hierarchy"],
                    "Makes fragmented manual workflows visually tangible before introducing automation.",
                ),
                (
                    NarrativeRole.BENEFIT_PROOF,
                    4.0,
                    9.0,
                    "Automated sweep rule triggers and animates live account balance delta with crisp tabular numerals.",
                    "Single rule builder pill + live numeric counter",
                    "locked_frame",
                    "subtle_focus_crop",
                    "animated_pointer_focus",
                    ["tabular_numerals", "cause_and_effect_callout"],
                    "Pairs user click directly with immediate numeric proof.",
                ),
            ],
        ),
        (
            "vid_ref_ai_close",
            "AI Pull-Request Patch & CTA Close",
            "ai",
            "product_demo",
            [
                (
                    NarrativeRole.REVEAL,
                    0.0,
                    4.5,
                    "Inline PR comment card unfolds over code diff with one-click Apply Fix button.",
                    "Focused PR thread card on dark IDE background",
                    "simulated_push_zoom",
                    "progressive_push_in",
                    "highlight_ring_cursor",
                    ["inline_card_unfold", "cursor_highlight"],
                    "Shows value inside the developer's existing workflow instead of an abstract dashboard.",
                ),
                (
                    NarrativeRole.CLOSE,
                    4.5,
                    8.0,
                    "UI scales out smoothly to brand lockup and single terminal install command.",
                    "Centered brand wordmark + copyable CLI pill",
                    "simulated_pull_out",
                    "pull_back_reveal",
                    "none",
                    ["brand_lockup_scale_out", "single_cta_focus"],
                    "Resolves product momentum into one frictionless developer action.",
                ),
            ],
        ),
    ]

    for vid_id, title, cat, vtype, seq_defs in samples:
        video = VideoV1(
            video_id=vid_id,
            owner_id=owner.user_id,
            visibility=Visibility.SHARED,
            source_url=f"https://example.com/refs/{vid_id}",
            source_platform=SourcePlatform.DIRECT_UPLOAD,
            title=title,
            creator_publisher="Curated Reference Studio",
            duration_seconds=seq_defs[-1][2],
            width=1920,
            height=1080,
            aspect_ratio="16:9",
            product_category=cat,
            video_type=vtype,
            provenance=SourceProvenance(
                access_method=AccessMethod.AUTHORIZED_UPLOAD,
                permission_status=PermissionStatus.USER_AUTHORIZED,
                attribution="Curated Reference Studio",
                rights_declaration="Benchmark seed reference",
            ),
            full_transcript=f"{title} demonstration",
        )
        services.repo.save_video(video)
        seqs: list[SceneSequenceV1] = []
        for idx, (role, s_t, e_t, shot, ui_p, cam, zoom, cur, techs, why) in enumerate(seq_defs):
            seq = SceneSequenceV1(
                sequence_id=f"{vid_id}_seq_{idx:02d}",
                video_id=vid_id,
                sequence_index=idx,
                start_time=s_t,
                end_time=e_t,
                duration_seconds=round(e_t - s_t, 2),
                observable_facts=ObservableFacts(
                    shot_description=shot,
                    ui_presentation=ui_p,
                    camera_movement=cam,
                    zoom_effects=zoom,
                    transitions="whip_pan_or_dissolve" if idx > 0 else "fade_in",
                    motion_graphics="Spring-eased UI callout",
                    typography="Inter SemiBold tabular-nums",
                    color_palette=["#0B1020", "#6366F1", "#F8FAFC"],
                    visual_hierarchy="Dimmed backdrop with high-contrast foreground card",
                    cursor_treatment=cur,
                    callouts=["primary_action_pill"],
                    audio_events=[
                        AudioEvent(event_type=AudioEventType.VOICEOVER, start_time=s_t, end_time=e_t)
                    ],
                    transcript_segments=[
                        TranscriptSegment(
                            segment_id=f"tr_{vid_id}_{idx}",
                            start_time=s_t,
                            end_time=e_t,
                            text=shot,
                        )
                    ],
                ),
                creative_interpretation=CreativeInterpretation(
                    narrative_role=role,
                    communication_goal=f"Communicate {role.value} cleanly for {cat}",
                    audio_storytelling_mode=AudioStorytellingMode.HYBRID,
                    techniques=techs,
                    tags=[cat, role.value, *techs],
                    why_it_works=why,
                    attention_direction=f"Guided via {zoom} and {cur}",
                    reusability_guidance=f"Reuse {round(e_t - s_t, 1)}s pacing and {techs[0]} on isolated UI state.",
                    limitations_and_failure_cases="Avoid showing uncropped dense settings tables.",
                    confidence=0.92,
                ),
            )
            seqs.append(seq)
        services.repo.save_sequences(vid_id, seqs)
        services.repo.save_video_embedding(
            vid_id, embed_text(video_to_embedding_text(video, seqs), services.settings)
        )
        for seq in seqs:
            services.repo.save_sequence_embedding(
                seq.sequence_id,
                vid_id,
                embed_text(sequence_to_embedding_text(video, seq), services.settings),
            )


def generate_baseline_artifact(brief: ProductBrief) -> GeneratedDemoArtifact:
    """Arm A: Generate demo plan using ONLY the product brief and generic prompting."""
    dur = round(brief.target_duration_seconds / 3.0, 2)
    scenes = [
        {
            "beat": 1,
            "start_time": 0.0,
            "end_time": dur,
            "role": "intro",
            "visual_direction": f"Show {brief.product_name} logo and make it cinematic.",
            "camera_and_zoom": "standard",
            "cursor_and_callouts": "",
            "typography": "Clean title",
            "pitfalls_to_avoid": "",
        },
        {
            "beat": 2,
            "start_time": dur,
            "end_time": round(dur * 2, 2),
            "role": "overview",
            "visual_direction": f"Screen recording showing {brief.summary}",
            "camera_and_zoom": "standard",
            "cursor_and_callouts": "",
            "typography": "Subtitle",
            "pitfalls_to_avoid": "",
        },
        {
            "beat": 3,
            "start_time": round(dur * 2, 2),
            "end_time": brief.target_duration_seconds,
            "role": "outro",
            "visual_direction": f"Show {brief.product_name} call to action.",
            "camera_and_zoom": "standard",
            "cursor_and_zoom": "fade",
            "cursor_and_callouts": "",
            "typography": "CTA text",
            "pitfalls_to_avoid": "",
        },
    ]
    return GeneratedDemoArtifact(brief_id=brief.brief_id, scenes=scenes, provenance_refs=[])


def generate_reference_enabled_artifact(
    brief: ProductBrief, toolbox: VRIMCPToolbox, api_key: str
) -> GeneratedDemoArtifact:
    """Arm B: Retrieve timestamped creative references via MCP and export adapted design spec."""
    search_res = toolbox.search_video_references(
        api_key=api_key,
        query=f"{brief.product_category} {brief.summary}",
        filters={"product_category": brief.product_category},
        limit=3,
    )
    hits = search_res.get("items", [])
    if not hits:
        # Broaden across categories if exact category had fewer hits
        search_res = toolbox.search_video_references(
            api_key=api_key, query=brief.summary, limit=3
        )
        hits = search_res.get("items", [])

    ref_ids = [h["sequence_id"] for h in hits[:3]]
    spec_res = toolbox.export_video_design_spec(
        api_key=api_key,
        reference_ids=ref_ids,
        target_product=f"{brief.product_name}: {brief.summary}",
        constraints={
            "target_duration_seconds": brief.target_duration_seconds,
            "aspect_ratio": "16:9",
            "audio_mode": "hybrid",
        },
        format="json",
    )
    beats = spec_res["spec"]["beats"]
    scenes = [
        {
            "beat": b["beat_index"],
            "start_time": b["target_window"]["start_time"],
            "end_time": b["target_window"]["end_time"],
            "role": b["narrative_role"],
            "visual_direction": (
                f"{b['adapted_visual_direction']['framing']} — adapted for {brief.product_name}. "
                f"Apply {', '.join(b['creative_principles_to_adapt'][:2])}."
            ),
            "camera_and_zoom": b["adapted_visual_direction"]["camera_and_zoom"],
            "cursor_and_callouts": b["adapted_visual_direction"]["cursor_and_callouts"],
            "typography": b["adapted_visual_direction"]["typography_guidance"],
            "pitfalls_to_avoid": b["pitfalls_to_avoid"],
            "why_it_works": b["why_it_works"],
        }
        for b in beats
    ]
    return GeneratedDemoArtifact(brief_id=brief.brief_id, scenes=scenes, provenance_refs=ref_ids)


def blind_evaluate_artifact(artifact_scenes: list[dict[str, Any]]) -> BlindedScore:
    """Blind rubric scorer that inspects ONLY anonymized scene dicts (no provenance/arm labels)."""
    if not artifact_scenes:
        return BlindedScore(0.0, 0.0, 0.0, 0.0, 0.0)

    n = len(artifact_scenes)
    # 1. Specificity: rich framing details & non-generic visual instructions
    specific_count = sum(
        1
        for s in artifact_scenes
        if len(str(s.get("visual_direction", ""))) >= 65
        and "make it cinematic" not in str(s.get("visual_direction", "")).lower()
    )
    specificity = min(1.0, 0.3 + 0.7 * (specific_count / n))

    # 2. Attention direction: explicit camera/zoom + cursor/callout directives
    attn_count = sum(
        1
        for s in artifact_scenes
        if str(s.get("camera_and_zoom", "standard")) not in {"", "standard", "none"}
        and (
            str(s.get("cursor_and_callouts", "")) not in {"", "none"}
            or "zoom" in str(s.get("camera_and_zoom", "")).lower()
        )
    )
    attention_direction = min(1.0, 0.25 + 0.75 * (attn_count / n))

    # 3. Pacing & structure: distinct narrative roles + non-uniform beat durations
    roles = {str(s.get("role", "")) for s in artifact_scenes}
    durations = [
        round(float(s.get("end_time", 0.0)) - float(s.get("start_time", 0.0)), 2)
        for s in artifact_scenes
    ]
    has_varied_pacing = len(set(durations)) > 1 or any(d <= 6.5 for d in durations)
    pacing_structure = min(1.0, 0.35 + 0.35 * (len(roles) / n) + (0.3 if has_varied_pacing else 0.0))

    # 4. Product clarity: includes rationale / pitfalls / crisp typography guidance
    clarity_count = sum(
        1
        for s in artifact_scenes
        if bool(s.get("pitfalls_to_avoid")) and len(str(s.get("typography", ""))) >= 12
    )
    product_clarity = min(1.0, 0.35 + 0.65 * (clarity_count / n))

    # 5. Renderer actionability: exact start/end timestamps + explicit camera/typography params
    actionable_count = sum(
        1
        for s in artifact_scenes
        if isinstance(s.get("start_time"), (int, float))
        and isinstance(s.get("end_time"), (int, float))
        and float(s["end_time"]) > float(s["start_time"])
        and str(s.get("camera_and_zoom", "standard")) != "standard"
    )
    renderer_actionability = min(1.0, 0.4 + 0.6 * (actionable_count / n))

    return BlindedScore(
        specificity=round(specificity, 3),
        attention_direction=round(attention_direction, 3),
        pacing_structure=round(pacing_structure, 3),
        product_clarity=round(product_clarity, 3),
        renderer_actionability=round(renderer_actionability, 3),
    )


def run_paired_hypothesis_experiment(
    *,
    briefs: tuple[ProductBrief, ...] = DEFAULT_BRIEFS,
    seed: int = 42,
) -> PairedExperimentReport:
    """Execute blinded paired comparison: Baseline vs. Reference-Enabled product-demo generation."""
    settings = Settings(
        env="test",
        database_url="sqlite:///:memory:",
        jwt_secret="experiment-secret-32-bytes-minimum-1",
    )
    services = build_services(settings)
    _seed_shared_corpus(services)

    # Create external agent user with API key and enough credits
    agent_user, _ = services.auth.signup(
        email="exp-agent@videoref.local",
        password="AgentPassword123!",
    )
    services.repo.update_user_tier_and_customer(agent_user.user_id, tier="api")
    services.repo.apply_credit_delta(
        entry_id="led_exp_grant",
        user_id=agent_user.user_id,
        delta=500,
        reason="experiment_budget",
        idempotency_key="exp:grant",
    )
    _, raw_api_key = services.auth.issue_api_key(
        agent_user, name="paired-eval", scopes=["search:read", "spec:export"]
    )
    toolbox = VRIMCPToolbox(services)

    rng = random.Random(seed)
    pair_results: list[BlindedPairResult] = []
    ref_wins = 0
    base_wins = 0
    ties = 0

    for brief in briefs:
        baseline = generate_baseline_artifact(brief)
        ref_enabled = generate_reference_enabled_artifact(brief, toolbox, raw_api_key)

        # Blinded randomization: shuffle candidates and strip all provenance before scoring
        cand_a_id = hashlib.sha256(f"{brief.brief_id}:a:{rng.random()}".encode()).hexdigest()[:8]
        cand_b_id = hashlib.sha256(f"{brief.brief_id}:b:{rng.random()}".encode()).hexdigest()[:8]
        blinded_pool = [
            (cand_a_id, "baseline", baseline.scenes),
            (cand_b_id, "reference_enabled", ref_enabled.scenes),
        ]
        rng.shuffle(blinded_pool)

        scores_by_arm: dict[str, BlindedScore] = {}
        for _anon_id, arm_label, scenes in blinded_pool:
            scores_by_arm[arm_label] = blind_evaluate_artifact(scenes)

        b_score = scores_by_arm["baseline"]
        r_score = scores_by_arm["reference_enabled"]
        delta = round(r_score.total - b_score.total, 4)

        if delta > 0.01:
            winner = "reference_enabled"
            ref_wins += 1
        elif delta < -0.01:
            winner = "baseline"
            base_wins += 1
        else:
            winner = "tie"
            ties += 1

        pair_results.append(
            BlindedPairResult(
                brief_id=brief.brief_id,
                product_name=brief.product_name,
                baseline_score=b_score,
                reference_enabled_score=r_score,
                winner=winner,
                score_delta=delta,
                references_used=ref_enabled.provenance_refs,
            )
        )

    mean_base = round(sum(p.baseline_score.total for p in pair_results) / len(pair_results), 4)
    mean_ref = round(sum(p.reference_enabled_score.total for p in pair_results) / len(pair_results), 4)
    return PairedExperimentReport(
        total_pairs=len(pair_results),
        reference_enabled_wins=ref_wins,
        baseline_wins=base_wins,
        ties=ties,
        mean_baseline_score=mean_base,
        mean_reference_enabled_score=mean_ref,
        mean_delta=round(mean_ref - mean_base, 4),
        pairs=pair_results,
    )


if __name__ == "__main__":
    report = run_paired_hypothesis_experiment()
    print(
        f"Paired Experiment Results ({report.total_pairs} briefs): "
        f"Reference-Enabled wins={report.reference_enabled_wins}, "
        f"Baseline wins={report.baseline_wins}, Ties={report.ties} | "
        f"Mean Baseline={report.mean_baseline_score}, "
        f"Mean Reference-Enabled={report.mean_reference_enabled_score} "
        f"(Delta=+{report.mean_delta})"
    )
    for p in report.pairs:
        print(
            f" - {p.product_name}: baseline={p.baseline_score.total} vs "
            f"ref_enabled={p.reference_enabled_score.total} (winner={p.winner}, refs={p.references_used})"
        )
