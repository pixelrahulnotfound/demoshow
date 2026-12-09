"""End-to-end tests for Evaluation/Consent, Admin Review, Hybrid Retrieval, MCP, Web UI, and Takedowns."""

import subprocess
import time
from pathlib import Path

from fastapi.testclient import TestClient

from vri.api.app import create_app
from vri.config import Settings
from vri.mcp_server import VRIMCPToolbox, create_mcp_server


def _make_mp4(path: Path) -> None:
    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "lavfi",
        "-i",
        "color=c=#111827:s=1280x720:d=1.2:r=24",
        "-f",
        "lavfi",
        "-i",
        "testsrc2=s=1280x720:d=1.8:r=24",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=520:duration=3.0",
        "-filter_complex",
        "[0:v][1:v]concat=n=2:v=1:a=0[v]",
        "-map",
        "[v]",
        "-map",
        "2:a",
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
    assert proc.returncode == 0, proc.stderr


def _wait_for_job(client: TestClient, headers: dict, job_id: str) -> dict:
    for _ in range(40):
        resp = client.get(f"/v1/jobs/{job_id}", headers=headers)
        assert resp.status_code == 200
        data = resp.json()
        if data["status"] in {"completed", "failed"}:
            return data
        time.sleep(0.1)
    raise AssertionError(f"Job {job_id} did not finish in time")


def test_full_end_to_end_platform_flows(tmp_path: Path) -> None:
    settings = Settings(
        env="test",
        database_url=f"sqlite:///{tmp_path / 'app.db'}",
        temp_dir=tmp_path / "tmp_ws",
        jwt_secret="test-secret-32-bytes-minimum-123456",
        admin_emails="operator@videoref.local",
        allow_local_inference_fallback=True,
    )
    app = create_app(settings)
    client = TestClient(app)

    # 1. Web UI pages render cleanly
    for route in ("/", "/submit", "/explore", "/dashboard", "/admin/review", "/takedowns"):
        r = client.get(route)
        assert r.status_code == 200, f"Failed route {route}"

    # 2. Signup creator, admin, and external agent user
    creator_res = client.post(
        "/v1/auth/signup",
        json={"email": "creator@acme.io", "password": "StrongPassword123!", "team_name": "Acme"},
    )
    assert creator_res.status_code == 201
    creator_token = creator_res.json()["access_token"]
    creator_hdr = {"Authorization": f"Bearer {creator_token}"}

    admin_res = client.post(
        "/v1/auth/signup",
        json={"email": "operator@videoref.local", "password": "StrongPassword123!"},
    )
    assert admin_res.status_code == 201
    assert admin_res.json()["role"] == "admin"
    admin_hdr = {"Authorization": f"Bearer {admin_res.json()['access_token']}"}

    agent_res = client.post(
        "/v1/auth/signup",
        json={"email": "agent@buyer.ai", "password": "StrongPassword123!"},
    )
    assert agent_res.status_code == 201
    agent_hdr = {"Authorization": f"Bearer {agent_res.json()['access_token']}"}

    # Issue scoped API key for external agent
    key_res = client.post(
        "/v1/keys",
        headers=agent_hdr,
        json={"name": "remotion-mcp", "scopes": ["search:read", "spec:export"]},
    )
    assert key_res.status_code == 201
    agent_api_key = key_res.json()["api_key"]
    assert agent_api_key.startswith("vri_live_")

    # 3. Creator uploads an authorized MP4 (opt_in=False initially -> strictly private)
    mp4_path = tmp_path / "demo.mp4"
    _make_mp4(mp4_path)
    with mp4_path.open("rb") as f:
        up_res = client.post(
            "/v1/videos/upload",
            headers=creator_hdr,
            files={"file": ("linear_demo.mp4", f, "video/mp4")},
            data={
                "title": "Linear Issue Triage Product Reveal",
                "product_category": "devtools",
                "video_type": "product_demo",
                "visibility": "private",
                "processing_mode": "managed",
                "rights_confirmed": "true",
                "attribution": "Acme Studio",
                "opt_in_contribute": "false",
            },
        )
    assert up_res.status_code == 202
    job1 = _wait_for_job(client, creator_hdr, up_res.json()["job_id"])
    assert job1["status"] == "completed"
    vid1 = job1["video_id"]

    # External agent CANNOT see creator's private video
    assert client.get(f"/v1/videos/{vid1}/analysis", headers={"X-API-Key": agent_api_key}).status_code == 403

    # 4. Creator explicitly opts in -> borderline/local fallback routes to /admin/review (or auto-approves)
    consent_res = client.post(
        f"/v1/videos/{vid1}/consent",
        headers=creator_hdr,
        json={"opted_in": True, "rights_confirmed": True},
    )
    assert consent_res.status_code == 200

    # Ensure admin review queue workflow works (if pending, admin edits & approves -> promotes + grants +15 cr)
    q_res = client.get("/v1/admin/review", headers=admin_hdr)
    assert q_res.status_code == 200
    queue_ids = [item["video"]["video_id"] for item in q_res.json()]
    if vid1 in queue_ids:
        rev_res = client.post(
            f"/v1/admin/review/{vid1}",
            headers=admin_hdr,
            json={
                "decision": "edited_and_approved",
                "notes": "Clean demo pacing, curated tags.",
                "edited_tags": ["devtools", "curated_reveal", "zoom_focus"],
            },
        )
        assert rev_res.status_code == 200
        assert rev_res.json()["promoted_to_shared"] is True
        assert rev_res.json()["reward_credits_granted"] == 15

    # Verify creator received private report + contribution reward (25 - 10 + 15 = 30)
    me_res = client.get("/v1/auth/me", headers=creator_hdr)
    assert me_res.json()["credits_balance"] == 30

    # 5. External agent queries REST API & MCP tools against shared corpus
    search_res = client.post(
        "/v1/references/search",
        headers={"X-API-Key": agent_api_key},
        json={
            "query": "devtools product reveal",
            "filters": {"product_category": "devtools"},
            "limit": 5,
        },
    )
    assert search_res.status_code == 200
    hits = search_res.json()["items"]
    assert len(hits) >= 1
    first_seq_id = hits[0]["sequence_id"]
    assert hits[0]["match_rationale"]
    assert hits[0]["usage_restrictions"]

    # Export Markdown design spec via REST
    spec_res = client.post(
        "/v1/design-spec/export",
        headers={"X-API-Key": agent_api_key},
        json={
            "reference_ids": [first_seq_id],
            "target_product": "Cloud Cost Anomaly Copilot",
            "constraints": {"target_duration_seconds": 24, "aspect_ratio": "16:9"},
            "format": "markdown",
        },
    )
    assert spec_res.status_code == 200
    assert "Cloud Cost Anomaly Copilot" in spec_res.json()["markdown"]
    assert "Beat 1" in spec_res.json()["markdown"]

    # 6. MCP Server toolbox exercises all 5 required tools with metering
    mcp = create_mcp_server(app.state.services)
    assert mcp is not None
    toolbox = VRIMCPToolbox(app.state.services)
    mcp_search = toolbox.search_video_references(api_key=agent_api_key, query="devtools", limit=5)
    assert len(mcp_search["items"]) >= 1
    mcp_video = toolbox.get_video_analysis(api_key=agent_api_key, video_id=vid1)
    assert mcp_video["video"]["video_id"] == vid1
    mcp_seq = toolbox.get_sequence(api_key=agent_api_key, sequence_id=first_seq_id)
    assert mcp_seq["sequence"]["sequence_id"] == first_seq_id
    mcp_sim = toolbox.get_similar_sequences(api_key=agent_api_key, sequence_id=first_seq_id, limit=3)
    assert "items" in mcp_sim
    mcp_spec = toolbox.export_video_design_spec(
        api_key=agent_api_key,
        reference_ids=[vid1],
        target_product="AgentOps Monitor",
        constraints={"target_duration_seconds": 20},
        format="json",
    )
    assert mcp_spec["spec"]["target_product"] == "AgentOps Monitor"

    # 7. Public DMCA takedown submission & admin execution removes shared visibility
    td_res = client.post(
        "/v1/takedowns",
        json={
            "target_video_id": vid1,
            "reporter_name": "Legal Counsel",
            "reporter_email": "legal@rightsholder.com",
            "rights_holder_org": "Rightsholder Inc.",
            "reason": "Unauthorized sample submitted without final clearance.",
        },
    )
    assert td_res.status_code == 201
    td_id = td_res.json()["takedown_id"]

    res_td = client.post(
        f"/v1/admin/takedowns/{td_id}/resolve",
        headers=admin_hdr,
        json={"status": "removed", "resolution_notes": "Confirmed and removed from shared corpus."},
    )
    assert res_td.status_code == 200
    assert vid1 in res_td.json()["removed_video_ids"]

    # External agent can no longer search or fetch the removed video
    post_td_search = client.post(
        "/v1/references/search",
        headers={"X-API-Key": agent_api_key},
        json={"query": "devtools product reveal", "limit": 5},
    )
    assert post_td_search.status_code == 200
    assert all(item["video_id"] != vid1 for item in post_td_search.json()["items"])
