# `hybrid-browser-agent` v1.0

A **Hybrid DOM Accessibility-Tree + Vision-Fallback** browser automation agent built with **Python 3.12**, **Playwright 1.65+**, **FastAPI**, and **SQLite** — featuring **Human-in-the-Loop (HITL) safety gates**, live step-by-step action traces, a built-in local `/demo-site` test bench, and a high-contrast dark-mode control plane.

---

## Architecture Overview

```mermaid
flowchart LR
    subgraph Operator["Operator & UI"]
        UI["Dark-Mode Control Plane<br/>(GET /)"]
        Sandbox["Built-In Local Sandbox<br/>(GET /demo-site)"]
    end

    subgraph Agent["hybrid-browser-agent v1.0"]
        API["FastAPI Control Plane<br/>/api/runs · /approve · /reject"]
        Planner["Rule-Based Action Planner<br/>(Offline Deterministic)"]
        Runner["Async Execution Loop<br/>(Playwright 1.65+ / Simulated)"]
        Safety["HITL Safety Gate<br/>ALLOW | REQUIRE_APPROVAL | DENY"]
        Store[("SQLite Trace Store<br/>runs + trace_steps")]
    end

    subgraph Perception["Hybrid Perception Engine"]
        DOM["Primary: DOM ARIA Tree<br/>page.aria_snapshot(mode='ai', boxes=True)<br/>+ page.get_by_ref()"]
        Vision["Fallback: Screenshot + VisionProvider<br/>MockVisionProvider | OpenAI | Gemini<br/>+ page.mouse.click(x, y)"]
    end

    UI --> API --> Runner
    Runner --> Planner
    Runner --> DOM
    DOM -.->|"ARIA miss (e.g. &lt;canvas&gt;)"| Vision
    DOM --> Safety
    Vision --> Safety
    Safety -->|ALLOW| Sandbox
    Safety -->|REQUIRE_APPROVAL| Store
    Safety -->|DENY| Store
    Runner --> Store
    API <-->|Approve / Reject| Store
```

---

## DOM Accessibility-Tree vs. Vision-Fallback

Pure vision agents are slow, costly, and fragile on dense pages; pure DOM agents fail on `<canvas>`, WebGL, or unlabelled icon controls. `hybrid-browser-agent` combines both in a deterministic two-stage perception pipeline:

1. **Primary — DOM Accessibility Tree (`DOM`)**:
   - Captures Playwright 1.65+'s AI-optimized accessibility tree via `page.aria_snapshot(mode="ai", boxes=True)`.
   - Parses semantic roles, accessible names, element refs (`e1`, `e2`, ...), and bounding boxes (`[box=x,y,w,h]`).
   - Interacts directly with `page.get_by_ref(ref)` — fast, zero-token, immune to brittle CSS class changes.
2. **Fallback — Compressed Screenshot + Vision Provider (`VISION`)**:
   - Triggered automatically when the target element does not exist in the ARIA tree (for example, the HTML5 `<canvas>` export button on `/demo-site`).
   - Captures a compressed JPEG screenshot (`page.screenshot(type="jpeg", quality=65)`), routes it to a pluggable `VisionProvider` (`MockVisionProvider` offline by default, or `OpenAIVisionProvider` / `GeminiVisionProvider` when `OPENAI_API_KEY` or `GEMINI_API_KEY` is set), and executes `page.mouse.click(x, y)`.
   - Every step trace explicitly records `perception_mode: "DOM" | "VISION"` so operators can audit DOM-vs-Vision ratios per run.

---

## Human-in-the-Loop (HITL) Safety Gate

Every proposed action passes through `SafetyGate` before touching the browser:

| Classification | Policy Rule | Examples |
| --- | --- | --- |
| **`DENY`** | Disallowed domains, dangerous URI schemes (`file://`, `javascript:`, `data:`, `chrome://`), embedded credentials (`user:pass@host`), or credential-exfiltration patterns (`?token=`, `?api_key=`, `sk-...`, `webhook.site`). | `file:///etc/passwd`, `https://evil.invalid/steal` |
| **`REQUIRE_APPROVAL`** | Pauses the run in SQLite (`status="paused_hitl"`) until an operator calls `/api/runs/{run_id}/approve` or `/reject`. Flags destructive, financial, credential, and (in `strict` mode) form-submit interactions. | `Delete Account`, `Submit Request`, `Complete Purchase`, `Checkout`, `Transfer`, `Admin Password` |
| **`ALLOW`** | Read-only navigation to allowlisted domains, safe searches, filters, and text extraction. | `Search Records`, `Filter Table`, `extract_text` |

---

## FastAPI Control Plane Endpoints

| Method & Path | Description |
| --- | --- |
| `GET /` | Dark-mode red-and-black control plane UI with live runs, DOM/Vision badges, HITL approval cards, and a one-click demo launcher. |
| `GET /demo-site` | Built-in multi-step HTML sandbox featuring a searchable inventory table, operator form with password input, destructive **Delete Account** button, and non-ARIA `<canvas>` export button. |
| `GET /api/health` | Service status, policy mode, active vision provider, allowlisted domains, and run counters. |
| `POST /api/runs` | Launch an agent run against `/demo-site` or any allowlisted URL (`playwright` or `simulated` backend). |
| `GET /api/runs` | List recent runs with aggregate DOM vs. Vision step telemetry. |
| `GET /api/runs/{run_id}` | Inspect a run's full step-by-step action trace and DOM/Vision breakdown. |
| `POST /api/runs/{run_id}/approve` | Approve a paused HITL step and resume execution of remaining steps. |
| `POST /api/runs/{run_id}/reject` | Reject a paused HITL step and cleanly abort the run. |

---

## Quickstart

### 1. Create Environment & Install Dependencies

```bash
python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
pip install --no-deps -e .
playwright install chromium
```

### 2. Start the FastAPI Control Plane & Local Sandbox

```bash
uvicorn browser_agent.api:app --host 127.0.0.1 --port 8000 --reload
```

- Control Plane Dashboard: **http://127.0.0.1:8000/**
- Built-In Local Sandbox: **http://127.0.0.1:8000/demo-site**

Click any preset in the **One-Click Demo Launcher** (`DOM Search Demo`, `Vision Fallback Demo`, `HITL Delete Gate`, or `Block Disallowed URL`) to watch live traces and approve/reject paused actions offline with zero API keys required.

### 3. Optional Environment Variables

| Variable | Default | Description |
| --- | --- | --- |
| `AGENT_ALLOWED_DOMAINS` | `localhost,127.0.0.1,example.com` | Comma-separated allowlisted hostnames. |
| `AGENT_POLICY_MODE` | `strict` | `strict` or `balanced` HITL policy mode. |
| `AGENT_HEADLESS` | `true` | Run Playwright Chromium headless. |
| `AGENT_MAX_STEPS` | `15` | Hard upper bound on steps per run. |
| `AGENT_VISION_PROVIDER` | `auto` | `auto`, `mock`, `openai`, or `gemini`. |
| `OPENAI_API_KEY` / `GEMINI_API_KEY` | *(unset)* | Optional keys enabling real multimodal vision fallback. |

---

## Test Results

```bash
pytest -v
```

Latest verified run (Python 3.12.10, `playwright 1.65.3`, `pytest 9.2.0`):

- **`40 passed` — 0 failed, 0 warnings**
- Covers:
  - `tests/test_safety.py` — Domain allowlist, `file://`/`javascript:`/`data:` scheme blocking, credential-exfiltration blocking, destructive/high-risk HITL gating (`submit`, `delete`, `purchase`, `checkout`, `transfer`, `password`), and `strict` vs `balanced` policy modes.
  - `tests/test_perception.py` — Playwright 1.65+ ARIA YAML snapshot parsing (`ref`, `role`, `name`, `box`), element matching, Vision fallback on ARIA miss, plus a live headless Chromium integration test using `page.aria_snapshot(mode="ai", boxes=True)` and `page.get_by_ref()`.
  - `tests/test_planner_and_runner.py` — Offline rule-based planning, DOM search execution, Vision fallback trace recording, disallowed domain denial, and full HITL `paused_hitl -> approve / reject` state transitions.
  - `tests/test_api.py` — FastAPI integration tests for `/`, `/demo-site`, `/api/health`, `/api/runs`, `/api/runs/{run_id}`, `/approve`, and `/reject` (including `404` and `409` handling).
