"""Authenticated, credit-metered MCP server and toolset for video-generation agents."""

import json
import os
import uuid
from typing import Any, Literal

try:
    from mcp.server.mcpserver import MCPServer as _MCPServer
except ImportError:  # pragma: no cover - mcp<2 compatibility
    from mcp.server.fastmcp import FastMCP as _MCPServer  # type: ignore[no-redef]

from vri.api.deps import AppServices, build_services
from vri.auth import AuthError, AuthenticatedPrincipal
from vri.billing import QuotaExceededError
from vri.config import Settings
from vri.retrieval import DEFAULT_USAGE_RESTRICTIONS, export_video_design_spec
from vri.retrieval.search import _can_view
from vri.schemas.api import SearchFilters, SearchReferencesRequest
from vri.schemas.v1 import VideoAnalysisReportV1


class VRIMCPToolbox:
    """Authenticated, credit-metered MCP tool handlers backed by AppServices."""

    def __init__(self, services: AppServices) -> None:
        self.services = services

    def _auth_and_meter(self, api_key: str, *, scope: str, is_export: bool = False) -> AuthenticatedPrincipal:
        if not api_key:
            raise AuthError("An issued VRI platform API key (vri_live_...) is required.")
        principal = self.services.auth.authenticate_api_key(api_key.strip(), required_scope=scope)
        req_id = uuid.uuid4().hex
        if is_export:
            self.services.billing.meter_design_spec_export(principal.user, request_id=req_id)
        else:
            self.services.billing.meter_retrieval_query(principal.user, request_id=req_id)
        return principal

    def search_video_references(
        self,
        *,
        api_key: str,
        query: str,
        filters: dict[str, Any] | None = None,
        limit: int = 10,
        cursor: str | None = None,
    ) -> dict[str, Any]:
        principal = self._auth_and_meter(api_key, scope="search:read")
        req = SearchReferencesRequest(
            query=query,
            filters=SearchFilters.model_validate(filters or {}),
            limit=max(1, min(50, limit)),
            cursor=cursor,
        )
        res = self.services.retrieval.search_video_references(
            req,
            viewer_user_id=principal.user.user_id,
            viewer_team_id=principal.user.team_id,
        )
        return res.model_dump(mode="json")

    def get_video_analysis(self, *, api_key: str, video_id: str) -> dict[str, Any]:
        principal = self._auth_and_meter(api_key, scope="search:read")
        video = self.services.repo.get_video(video_id)
        if video is None:
            raise KeyError(f"Video not found: {video_id}")
        if not _can_view(video, principal.user.user_id, principal.user.team_id):
            raise PermissionError("Access denied to this video analysis.")
        report = VideoAnalysisReportV1(
            video=video,
            sequences=self.services.repo.get_sequences_for_video(video_id),
            evaluation=self.services.repo.get_evaluation_for_video(video_id),
            consent=self.services.repo.get_consent_for_video(video_id),
        )
        return report.model_dump(mode="json")

    def get_sequence(self, *, api_key: str, sequence_id: str) -> dict[str, Any]:
        principal = self._auth_and_meter(api_key, scope="search:read")
        seq = self.services.repo.get_sequence(sequence_id)
        if seq is None:
            raise KeyError(f"Sequence not found: {sequence_id}")
        video = self.services.repo.get_video(seq.video_id)
        if video is None or not _can_view(video, principal.user.user_id, principal.user.team_id):
            raise PermissionError("Access denied to this sequence.")
        return {
            "sequence": seq.model_dump(mode="json"),
            "source_attribution": {
                "video_id": video.video_id,
                "title": video.title,
                "source_url": video.source_url,
                "source_platform": video.source_platform.value,
                "attribution": video.provenance.attribution or video.creator_publisher or "",
            },
            "usage_restrictions": DEFAULT_USAGE_RESTRICTIONS,
        }

    def get_similar_sequences(
        self,
        *,
        api_key: str,
        sequence_id: str,
        filters: dict[str, Any] | None = None,
        limit: int = 5,
    ) -> dict[str, Any]:
        principal = self._auth_and_meter(api_key, scope="search:read")
        hits = self.services.retrieval.get_similar_sequences(
            sequence_id=sequence_id,
            filters=SearchFilters.model_validate(filters or {}),
            limit=max(1, min(25, limit)),
            viewer_user_id=principal.user.user_id,
            viewer_team_id=principal.user.team_id,
        )
        return {"items": [h.model_dump(mode="json") for h in hits]}

    def export_video_design_spec(
        self,
        *,
        api_key: str,
        reference_ids: list[str],
        target_product: str,
        constraints: dict[str, Any] | None = None,
        format: Literal["json", "markdown"] = "json",
    ) -> dict[str, Any]:
        principal = self._auth_and_meter(api_key, scope="spec:export", is_export=True)
        return export_video_design_spec(
            repo=self.services.repo,
            reference_ids=reference_ids,
            target_product=target_product,
            constraints=constraints or {},
            fmt=format,
            viewer_user_id=principal.user.user_id,
            viewer_team_id=principal.user.team_id,
        )


def create_mcp_server(services: AppServices | None = None) -> _MCPServer:
    """Create an MCPServer instance exposing the 5 VRI tools."""
    svc = services or build_services()
    toolbox = VRIMCPToolbox(svc)
    mcp = _MCPServer("video-reference-intelligence")

    def _resolve_key(api_key: str | None) -> str:
        return api_key or os.environ.get("VRI_API_KEY", "")

    @mcp.tool()
    def search_video_references(
        query: str,
        filters: dict[str, Any] | None = None,
        limit: int = 10,
        cursor: str | None = None,
        api_key: str | None = None,
    ) -> str:
        """Hybrid search for timestamped creative video reference sequences."""
        result = toolbox.search_video_references(
            api_key=_resolve_key(api_key),
            query=query,
            filters=filters,
            limit=limit,
            cursor=cursor,
        )
        return json.dumps(result, indent=2)

    @mcp.tool()
    def get_video_analysis(video_id: str, api_key: str | None = None) -> str:
        """Fetch full Schema v1.0.0 analysis report for a video ID."""
        result = toolbox.get_video_analysis(api_key=_resolve_key(api_key), video_id=video_id)
        return json.dumps(result, indent=2)

    @mcp.tool()
    def get_sequence(sequence_id: str, api_key: str | None = None) -> str:
        """Fetch a single timestamped sequence with observable facts and creative interpretation."""
        result = toolbox.get_sequence(api_key=_resolve_key(api_key), sequence_id=sequence_id)
        return json.dumps(result, indent=2)

    @mcp.tool()
    def get_similar_sequences(
        sequence_id: str,
        filters: dict[str, Any] | None = None,
        limit: int = 5,
        api_key: str | None = None,
    ) -> str:
        """Retrieve structurally and semantically similar timestamped sequences."""
        result = toolbox.get_similar_sequences(
            api_key=_resolve_key(api_key),
            sequence_id=sequence_id,
            filters=filters,
            limit=limit,
        )
        return json.dumps(result, indent=2)

    @mcp.tool()
    def export_video_design_spec(
        reference_ids: list[str],
        target_product: str,
        constraints: dict[str, Any] | None = None,
        format: Literal["json", "markdown"] = "json",
        api_key: str | None = None,
    ) -> str:
        """Export an adaptable JSON or Markdown video design spec from reference sequences/videos."""
        result = toolbox.export_video_design_spec(
            api_key=_resolve_key(api_key),
            reference_ids=reference_ids,
            target_product=target_product,
            constraints=constraints,
            format=format,
        )
        if format == "markdown" and "markdown" in result:
            return result["markdown"]
        return json.dumps(result, indent=2)

    return mcp


def main() -> None:
    mcp = create_mcp_server(build_services(Settings()))
    mcp.run()


if __name__ == "__main__":
    main()
