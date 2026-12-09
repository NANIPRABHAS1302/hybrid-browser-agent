"""FastAPI control plane, built-in /demo-site sandbox, and dark-mode audit dashboard."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from browser_agent import __version__
from browser_agent.config import AgentConfig
from browser_agent.runner import HybridBrowserRunner
from browser_agent.store import RunDetail

STATIC_DIR = Path(__file__).resolve().parent / "static"
INDEX_HTML_PATH = STATIC_DIR / "index.html"


DEMO_SITE_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Hybrid Agent Sandbox // /demo-site</title>
  <style>
    body { background: #0a0a0d; color: #f4f4f5; font-family: system-ui, sans-serif; padding: 28px; max-width: 960px; margin: 0 auto; }
    h1 { color: #ef233c; margin-bottom: 6px; }
    .card { background: #14141a; border: 1px solid #27272a; border-radius: 8px; padding: 18px; margin: 16px 0; }
    label { display: block; font-size: 0.85rem; color: #a1a1aa; margin-bottom: 6px; }
    input { background: #09090b; color: #fff; border: 1px solid #3f3f46; border-radius: 6px; padding: 8px 10px; width: 280px; margin-right: 8px; }
    button { background: #27272a; color: #fff; border: 1px solid #52525b; border-radius: 6px; padding: 8px 14px; cursor: pointer; font-weight: 600; }
    button.danger { background: #991b1b; border-color: #ef233c; }
    button.primary { background: #ef233c; border-color: #ef233c; }
    table { width: 100%; border-collapse: collapse; margin-top: 12px; }
    th, td { border-bottom: 1px solid #27272a; padding: 8px; text-align: left; font-size: 0.9rem; }
    #status-banner { padding: 10px 14px; border-radius: 6px; background: #18181b; border-left: 3px solid #ef233c; margin-top: 12px; font-family: monospace; }
    canvas { border: 1px dashed #52525b; border-radius: 6px; cursor: pointer; display: block; margin-top: 10px; }
  </style>
</head>
<body>
  <h1>Hybrid Agent Sandbox</h1>
  <p>Local multi-step test bench for DOM ARIA actions, Vision Fallback (&lt;canvas&gt;), and HITL safety gating.</p>

  <div id="status-banner" role="status">Ready for agent interaction.</div>

  <section class="card">
    <h2>1. Searchable Deployment Inventory</h2>
    <label for="search-records">Search Records</label>
    <input id="search-records" aria-label="Search Records" placeholder="e.g. prod-api" />
    <button id="filter-btn" type="button">Filter Table</button>
    <table aria-label="Deployment Inventory">
      <thead>
        <tr><th>Service</th><th>Environment</th><th>Status</th></tr>
      </thead>
      <tbody id="inventory-body">
        <tr><td>prod-api</td><td>production</td><td>healthy</td></tr>
        <tr><td>billing-worker</td><td>production</td><td>degraded</td></tr>
        <tr><td>staging-gateway</td><td>staging</td><td>healthy</td></tr>
      </tbody>
    </table>
  </section>

  <section class="card">
    <h2>2. Operator Action Form (HITL Gated)</h2>
    <form id="operator-form">
      <div style="margin-bottom:10px;">
        <label for="operator-name">Operator Name</label>
        <input id="operator-name" aria-label="Operator Name" placeholder="Your name" />
      </div>
      <div style="margin-bottom:12px;">
        <label for="admin-password">Admin Password</label>
        <input id="admin-password" type="password" aria-label="Admin Password" placeholder="Sensitive field" />
      </div>
      <button type="submit" class="primary">Submit Request</button>
      <button id="delete-account-btn" type="button" class="danger">Delete Account</button>
    </form>
  </section>

  <section class="card">
    <h2>3. Non-ARIA Canvas Target (Vision Fallback)</h2>
    <p style="font-size:0.85rem;color:#a1a1aa;">This visual Export button is drawn on an HTML5 canvas with no ARIA button role, triggering Vision fallback.</p>
    <canvas id="export-canvas" width="240" height="54"></canvas>
  </section>

  <script>
    const banner = document.getElementById("status-banner");
    const rows = Array.from(document.querySelectorAll("#inventory-body tr"));
    document.getElementById("filter-btn").addEventListener("click", () => {
      const q = document.getElementById("search-records").value.trim().toLowerCase();
      let visible = 0;
      rows.forEach((tr) => {
        const match = !q || tr.textContent.toLowerCase().includes(q);
        tr.style.display = match ? "" : "none";
        if (match) visible += 1;
      });
      banner.textContent = `Filtered inventory for "${q}": ${visible} matching row(s).`;
    });

    document.getElementById("operator-form").addEventListener("submit", (e) => {
      e.preventDefault();
      const op = document.getElementById("operator-name").value || "anonymous";
      banner.textContent = `Request submitted by ${op}.`;
    });

    document.getElementById("delete-account-btn").addEventListener("click", () => {
      banner.textContent = "CRITICAL ACTION EXECUTED: Demo account marked for deletion.";
    });

    const canvas = document.getElementById("export-canvas");
    const ctx = canvas.getContext("2d");
    ctx.fillStyle = "#1f1f26";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.strokeStyle = "#ef233c";
    ctx.lineWidth = 2;
    ctx.strokeRect(2, 2, canvas.width - 4, canvas.height - 4);
    ctx.fillStyle = "#ffffff";
    ctx.font = "bold 14px monospace";
    ctx.fillText("EXPORT CANVAS REPORT", 28, 32);
    canvas.addEventListener("click", () => {
      banner.textContent = "VISION CLICK EXECUTED: Canvas export report triggered.";
    });
  </script>
</body>
</html>
"""


class StartRunRequest(BaseModel):
    """Payload to launch a hybrid browser agent run."""

    goal: str = Field(..., min_length=1, max_length=500, description="Natural-language goal for the agent.")
    target_url: str = Field(
        default="/demo-site",
        description="Target URL (or '/demo-site' for the built-in local HTML sandbox).",
    )
    custom_steps: list[dict[str, Any]] | None = Field(
        default=None,
        description="Optional explicit step plan overriding the rule-based planner.",
    )
    backend: Literal["playwright", "simulated"] | None = Field(
        default=None,
        description="Optional execution backend override ('playwright' or 'simulated').",
    )


class HitlDecisionRequest(BaseModel):
    """Payload for approving or rejecting a paused HITL action."""

    operator: str = Field(default="dashboard-operator", min_length=1, max_length=120)
    note: str | None = Field(default=None, max_length=500)


def create_app(
    config: AgentConfig | None = None,
    runner: HybridBrowserRunner | None = None,
) -> FastAPI:
    """Create and configure the FastAPI control plane application."""
    active_runner = runner or HybridBrowserRunner(config or AgentConfig.from_env())

    application = FastAPI(
        title="hybrid-browser-agent Control Plane",
        version=__version__,
        description="Hybrid DOM Accessibility-Tree + Vision-Fallback browser automation control plane.",
    )
    application.state.runner = active_runner

    @application.get("/", response_class=HTMLResponse)
    def serve_dashboard() -> HTMLResponse:
        """Serve the dark-mode red-and-black Hybrid Browser Agent dashboard."""
        if not INDEX_HTML_PATH.exists():
            raise HTTPException(status_code=500, detail="Dashboard template not found.")
        return HTMLResponse(content=INDEX_HTML_PATH.read_text(encoding="utf-8"))

    @application.get("/demo-site", response_class=HTMLResponse)
    def serve_demo_site() -> HTMLResponse:
        """Serve the built-in multi-step HTML sandbox for offline DOM + Vision + HITL testing."""
        return HTMLResponse(content=DEMO_SITE_HTML)

    @application.get("/api/health")
    def health_check() -> dict[str, Any]:
        """Return control plane status, active policy mode, vision provider, and run counters."""
        runs = active_runner.store.list_runs(limit=100)
        paused = sum(1 for item in runs if item.run.status == "paused_hitl")
        return {
            "status": "ok",
            "service": "hybrid-browser-agent",
            "version": __version__,
            "policy_mode": active_runner.config.policy_mode,
            "execution_backend": active_runner.config.execution_backend,
            "vision_provider": active_runner.perception.vision_provider.name,
            "allowed_domains": list(active_runner.config.allowed_domains),
            "total_runs": len(runs),
            "paused_hitl_runs": paused,
        }

    @application.post("/api/runs", response_model=RunDetail)
    async def start_run(payload: StartRunRequest, request: Request) -> RunDetail:
        """Start a hybrid DOM+Vision browser automation run."""
        resolved_url = payload.target_url.strip()
        if resolved_url.startswith("/"):
            base = str(request.base_url).rstrip("/")
            resolved_url = f"{base}{resolved_url}"
        return await active_runner.start_run(
            goal=payload.goal,
            target_url=resolved_url,
            custom_steps=payload.custom_steps,
            backend_override=payload.backend,
        )

    @application.get("/api/runs")
    def list_runs(limit: int = Query(default=30, ge=1, le=200)) -> dict[str, Any]:
        """List recent browser runs with DOM vs Vision breakdowns and traces."""
        items = active_runner.store.list_runs(limit=limit)
        total_steps = sum(item.breakdown.total_steps for item in items)
        dom_steps = sum(item.breakdown.dom_steps for item in items)
        vision_steps = sum(item.breakdown.vision_steps for item in items)
        paused_hitl = sum(1 for item in items if item.run.status == "paused_hitl")
        return {
            "summary": {
                "total_runs": len(items),
                "paused_hitl": paused_hitl,
                "total_steps": total_steps,
                "dom_steps": dom_steps,
                "vision_steps": vision_steps,
            },
            "runs": [item.model_dump(mode="json") for item in items],
        }

    @application.get("/api/runs/{run_id}", response_model=RunDetail)
    def get_run(run_id: str) -> RunDetail:
        """Fetch a single run with its full step trace and DOM vs Vision breakdown."""
        detail = active_runner.store.get_run_detail(run_id)
        if detail is None:
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
        return detail

    @application.post("/api/runs/{run_id}/approve", response_model=RunDetail)
    async def approve_run(run_id: str, payload: HitlDecisionRequest | None = None) -> RunDetail:
        """Approve a paused HITL step and resume execution."""
        req = payload or HitlDecisionRequest()
        try:
            return await active_runner.approve_run(run_id, approved_by=req.operator, note=req.note)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @application.post("/api/runs/{run_id}/reject", response_model=RunDetail)
    async def reject_run(run_id: str, payload: HitlDecisionRequest | None = None) -> RunDetail:
        """Reject a paused HITL step and abort the run."""
        req = payload or HitlDecisionRequest()
        try:
            return await active_runner.reject_run(run_id, rejected_by=req.operator, note=req.note)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    return application


app = create_app()
