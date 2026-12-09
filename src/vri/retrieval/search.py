"""Hybrid semantic + structured metadata retrieval for timestamped video sequences."""

import base64
import json

from vri.config import Settings
from vri.retrieval.embeddings import embed_text, sequence_to_embedding_text
from vri.schemas.api import (
    SearchFilters,
    SearchReferenceHit,
    SearchReferencesRequest,
    SearchReferencesResponse,
)
from vri.schemas.v1 import PermissionStatus, SceneSequenceV1, VideoV1, Visibility
from vri.storage.base import Repository

DEFAULT_USAGE_RESTRICTIONS = (
    "Reference pattern only. Adapt timing, pacing, and visual hierarchy to your own assets; "
    "do not reproduce copyrighted footage, brand marks, or copy shot-for-shot."
)


def _encode_cursor(offset: int) -> str:
    return base64.urlsafe_b64encode(json.dumps({"offset": offset}).encode("utf-8")).decode("ascii")


def _decode_cursor(cursor: str | None) -> int:
    if not cursor:
        return 0
    try:
        data = json.loads(base64.urlsafe_b64decode(cursor.encode("ascii")).decode("utf-8"))
        return max(0, int(data.get("offset", 0)))
    except Exception:
        return 0


def _matches_text_filters(seq: SceneSequenceV1, filters: SearchFilters) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    facts = seq.observable_facts
    interp = seq.creative_interpretation

    if filters.visual_technique:
        needle = filters.visual_technique.lower().strip()
        hay = " ".join(
            [
                *interp.techniques,
                *interp.tags,
                facts.zoom_effects,
                facts.cursor_treatment,
                facts.motion_graphics,
                facts.ui_presentation,
            ]
        ).lower()
        if needle not in hay:
            return False, []
        reasons.append(f"matches visual technique '{filters.visual_technique}'")

    if filters.motion_transition:
        needle = filters.motion_transition.lower().strip()
        hay = f"{facts.camera_movement} {facts.zoom_effects} {facts.transitions} {facts.motion_graphics}".lower()
        if needle not in hay:
            return False, []
        reasons.append(f"matches motion/transition '{filters.motion_transition}'")

    if filters.style_descriptor:
        needle = filters.style_descriptor.lower().strip()
        hay = f"{facts.visual_hierarchy} {facts.typography} {facts.shot_description} {' '.join(interp.tags)}".lower()
        if needle not in hay:
            return False, []
        reasons.append(f"matches style '{filters.style_descriptor}'")

    return True, reasons


def _can_view(video: VideoV1, viewer_user_id: str | None, viewer_team_id: str | None) -> bool:
    if video.provenance.permission_status == PermissionStatus.TAKEDOWN_REMOVED:
        return False
    if video.visibility == Visibility.SHARED:
        return True
    if video.visibility == Visibility.PRIVATE and viewer_user_id and video.owner_id == viewer_user_id:
        return True
    if video.visibility == Visibility.TEAM and viewer_team_id and video.team_id == viewer_team_id:
        return True
    return False


def _build_hit(
    seq: SceneSequenceV1,
    video: VideoV1,
    score: float,
    query: str,
    extra_reasons: list[str],
) -> SearchReferenceHit:
    interp = seq.creative_interpretation
    rationale_parts = list(extra_reasons)
    if query.strip():
        rationale_parts.append(f"semantic alignment ({score:.2f}) with query '{query.strip()[:60]}'")
    rationale_parts.append(
        f"{interp.narrative_role.value} beat ({seq.duration_seconds:.1f}s) using {', '.join(interp.techniques[:3])}"
    )

    return SearchReferenceHit(
        sequence_id=seq.sequence_id,
        video_id=video.video_id,
        video_title=video.title,
        source_url=video.source_url,
        source_platform=video.source_platform.value,
        attribution=video.provenance.attribution or video.creator_publisher or "Authorized Contributor",
        visibility=video.visibility,
        start_time=seq.start_time,
        end_time=seq.end_time,
        duration_seconds=seq.duration_seconds,
        narrative_role=interp.narrative_role,
        shot_description=seq.observable_facts.shot_description,
        techniques=interp.techniques,
        why_it_works=interp.why_it_works,
        reusability_guidance=interp.reusability_guidance,
        confidence=interp.confidence,
        score=round(float(score), 4),
        match_rationale="; ".join(rationale_parts),
        usage_restrictions=DEFAULT_USAGE_RESTRICTIONS,
    )


class RetrievalService:
    """Hybrid structured + semantic retrieval over private, team, and shared references."""

    def __init__(self, repo: Repository, settings: Settings) -> None:
        self.repo = repo
        self.settings = settings

    def search_video_references(
        self,
        request: SearchReferencesRequest,
        *,
        viewer_user_id: str | None,
        viewer_team_id: str | None,
    ) -> SearchReferencesResponse:
        f = request.filters
        q_vec = embed_text(request.query, self.settings) if request.query.strip() else None

        candidates = self.repo.search_sequence_vectors(
            query_vector=q_vec,
            viewer_user_id=viewer_user_id,
            viewer_team_id=viewer_team_id,
            include_private=f.include_private,
            include_team=f.include_team,
            include_shared=f.include_shared,
            product_category=f.product_category,
            video_type=f.video_type,
            narrative_role=f.narrative_role.value if f.narrative_role else None,
            audio_mode=f.audio_mode.value if f.audio_mode else None,
            min_duration=f.min_duration,
            max_duration=f.max_duration,
            limit=200,
        )

        # Apply lexical boost + granular text filters
        query_tokens = {tok for tok in request.query.lower().split() if len(tok) >= 3}
        scored: list[tuple[SceneSequenceV1, VideoV1, float, list[str]]] = []
        for seq, video, vec_score in candidates:
            ok, reasons = _matches_text_filters(seq, f)
            if not ok:
                continue
            if f.product_category:
                reasons.append(f"category={video.product_category}")
            if f.narrative_role:
                reasons.append(f"role={f.narrative_role.value}")

            # Lexical overlap boost ensures exact domain terms rise cleanly in hybrid ranking
            lexical_boost = 0.0
            if query_tokens:
                doc_text = sequence_to_embedding_text(video, seq).lower()
                matched = sum(1 for t in query_tokens if t in doc_text)
                lexical_boost = 0.25 * (matched / len(query_tokens))

            combined = min(1.0, max(0.0, 0.75 * vec_score + lexical_boost))
            scored.append((seq, video, combined, reasons))

        scored.sort(key=lambda item: item[2], reverse=True)
        offset = _decode_cursor(request.cursor)
        page = scored[offset : offset + request.limit]
        next_cursor = _encode_cursor(offset + request.limit) if offset + request.limit < len(scored) else None

        hits = [_build_hit(seq, vid, sc, request.query, rsn) for seq, vid, sc, rsn in page]
        return SearchReferencesResponse(
            items=hits,
            next_cursor=next_cursor,
            total_matched=len(scored),
        )

    def get_similar_sequences(
        self,
        *,
        sequence_id: str,
        filters: SearchFilters,
        limit: int,
        viewer_user_id: str | None,
        viewer_team_id: str | None,
    ) -> list[SearchReferenceHit]:
        seed_seq = self.repo.get_sequence(sequence_id)
        if seed_seq is None:
            raise KeyError(f"Sequence not found: {sequence_id}")
        seed_video = self.repo.get_video(seed_seq.video_id)
        if seed_video is None or not _can_view(seed_video, viewer_user_id, viewer_team_id):
            raise PermissionError("You do not have access to this sequence.")

        seed_text = sequence_to_embedding_text(seed_video, seed_seq)
        q_vec = embed_text(seed_text, self.settings)

        candidates = self.repo.search_sequence_vectors(
            query_vector=q_vec,
            viewer_user_id=viewer_user_id,
            viewer_team_id=viewer_team_id,
            include_private=filters.include_private,
            include_team=filters.include_team,
            include_shared=filters.include_shared,
            product_category=filters.product_category,
            video_type=filters.video_type,
            narrative_role=filters.narrative_role.value if filters.narrative_role else None,
            audio_mode=filters.audio_mode.value if filters.audio_mode else None,
            min_duration=filters.min_duration,
            max_duration=filters.max_duration,
            limit=limit + 10,
        )

        hits: list[SearchReferenceHit] = []
        for seq, vid, score in candidates:
            if seq.sequence_id == sequence_id:
                continue
            ok, reasons = _matches_text_filters(seq, filters)
            if not ok:
                continue
            reasons.append(f"structurally similar to {sequence_id}")
            hits.append(_build_hit(seq, vid, score, "", reasons))
            if len(hits) >= limit:
                break
        return hits
