"""Integration tests for the FastAPI control plane, /demo-site, HITL endpoints, and dashboard."""

from __future__ import annotations

from fastapi.testclient import TestClient


def test_health_endpoint(api_client: TestClient) -> None:
    resp = api_client.get("/api/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["service"] == "hybrid-browser-agent"
    assert body["policy_mode"] == "strict"


def test_demo_site_serves_interactive_sandbox(api_client: TestClient) -> None:
    resp = api_client.get("/demo-site")
    assert resp.status_code == 200
    assert "text/html" in resp.headers["content-type"]
    assert "Delete Account" in resp.text
    assert "export-canvas" in resp.text
    assert "Search Records" in resp.text


def test_dashboard_root_serves_dark_mode_ui(api_client: TestClient) -> None:
    resp = api_client.get("/")
    assert resp.status_code == 200
    assert "text/html" in resp.headers["content-type"]
    assert "hybrid-browser-agent" in resp.text
    assert "One-Click Demo Launcher" in resp.text


def test_create_and_fetch_dom_and_vision_runs(api_client: TestClient) -> None:
    dom_resp = api_client.post(
        "/api/runs",
        json={"goal": "Search prod-api in deployment inventory", "target_url": "/demo-site"},
    )
    assert dom_resp.status_code == 200
    dom_body = dom_resp.json()
    assert dom_body["run"]["status"] == "completed"
    assert dom_body["breakdown"]["dom_steps"] >= 4
    assert dom_body["breakdown"]["vision_steps"] == 0

    vis_resp = api_client.post(
        "/api/runs",
        json={"goal": "Click Canvas Export Icon using vision", "target_url": "/demo-site"},
    )
    assert vis_resp.status_code == 200
    vis_body = vis_resp.json()
    assert vis_body["run"]["status"] == "completed"
    assert vis_body["breakdown"]["vision_steps"] == 1

    list_resp = api_client.get("/api/runs")
    assert list_resp.status_code == 200
    summary = list_resp.json()["summary"]
    assert summary["total_runs"] == 2
    assert summary["vision_steps"] == 1

    run_id = vis_body["run"]["run_id"]
    detail_resp = api_client.get(f"/api/runs/{run_id}")
    assert detail_resp.status_code == 200
    assert detail_resp.json()["run"]["run_id"] == run_id


def test_api_hitl_approve_and_conflict(api_client: TestClient) -> None:
    start_resp = api_client.post(
        "/api/runs",
        json={"goal": "Click Delete Account button", "target_url": "/demo-site"},
    )
    assert start_resp.status_code == 200
    run_id = start_resp.json()["run"]["run_id"]
    assert start_resp.json()["run"]["status"] == "paused_hitl"

    approve_resp = api_client.post(
        f"/api/runs/{run_id}/approve",
        json={"operator": "qa-lead", "note": "Verified safe sandbox"},
    )
    assert approve_resp.status_code == 200
    assert approve_resp.json()["run"]["status"] == "completed"

    conflict_resp = api_client.post(f"/api/runs/{run_id}/approve", json={"operator": "qa-lead"})
    assert conflict_resp.status_code == 409


def test_api_hitl_reject_and_404(api_client: TestClient) -> None:
    start_resp = api_client.post(
        "/api/runs",
        json={"goal": "Click Delete Account button", "target_url": "/demo-site"},
    )
    run_id = start_resp.json()["run"]["run_id"]

    reject_resp = api_client.post(
        f"/api/runs/{run_id}/reject",
        json={"operator": "sec-ops", "note": "Do not delete"},
    )
    assert reject_resp.status_code == 200
    assert reject_resp.json()["run"]["status"] == "rejected"

    not_found = api_client.post("/api/runs/run_missing/approve", json={"operator": "sec-ops"})
    assert not_found.status_code == 404
