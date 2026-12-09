"""Async Playwright execution loop with HITL pause/resume state machine and SQLite tracing."""

from __future__ import annotations

import time
from typing import Any, Protocol

from browser_agent.config import AgentConfig
from browser_agent.perception import HybridPerceptionEngine, VisionProvider
from browser_agent.planner import PlannedAction, RuleBasedPlanner
from browser_agent.safety import SafetyDecision, SafetyGate
from browser_agent.store import RunDetail, TraceStore


class BrowserPageAdapter(Protocol):
    """Unified async page abstraction implemented by PlaywrightPageAdapter and SimulatedPageAdapter."""

    @property
    def url(self) -> str: ...
    async def goto(self, url: str) -> None: ...
    async def aria_snapshot(self, *, mode: str = "ai", boxes: bool = True) -> str: ...
    async def click_ref(self, ref: str) -> None: ...
    async def fill_ref(self, ref: str, value: str) -> None: ...
    async def click_coords(self, x: float, y: float) -> None: ...
    async def screenshot(self, *, type: str = "jpeg", quality: int = 65) -> bytes: ...
    async def extract_text(self) -> str: ...
    async def close(self) -> None: ...


class PlaywrightPageAdapter:
    """Real Playwright 1.65+ page adapter using aria_snapshot(mode='ai', boxes=True) and get_by_ref()."""

    def __init__(self, config: AgentConfig) -> None:
        self._config = config
        self._pw: Any = None
        self._browser: Any = None
        self._context: Any = None
        self._page: Any = None

    async def start(self) -> None:
        from playwright.async_api import async_playwright

        self._pw = await async_playwright().start()
        self._browser = await self._pw.chromium.launch(headless=self._config.headless)
        self._context = await self._browser.new_context(
            viewport={
                "width": self._config.viewport.width,
                "height": self._config.viewport.height,
            }
        )
        self._page = await self._context.new_page()

    @property
    def url(self) -> str:
        return str(self._page.url) if self._page is not None else "about:blank"

    async def goto(self, url: str) -> None:
        await self._page.goto(url, wait_until="domcontentloaded", timeout=15000)

    async def aria_snapshot(self, *, mode: str = "ai", boxes: bool = True) -> str:
        return await self._page.aria_snapshot(mode=mode, boxes=boxes)

    async def click_ref(self, ref: str) -> None:
        await self._page.get_by_ref(ref).click(timeout=10000)

    async def fill_ref(self, ref: str, value: str) -> None:
        await self._page.get_by_ref(ref).fill(value, timeout=10000)

    async def click_coords(self, x: float, y: float) -> None:
        await self._page.mouse.click(x, y)

    async def screenshot(self, *, type: str = "jpeg", quality: int = 65) -> bytes:
        return await self._page.screenshot(type=type, quality=quality)

    async def extract_text(self) -> str:
        text = await self._page.inner_text("body")
        return text.strip()[:2000]

    async def close(self) -> None:
        if self._context is not None:
            await self._context.close()
        if self._browser is not None:
            await self._browser.close()
        if self._pw is not None:
            await self._pw.stop()
        self._page = None
        self._context = None
        self._browser = None
        self._pw = None


class SimulatedPageAdapter:
    """Fast deterministic offline page adapter mirroring /demo-site for unit tests & offline demos."""

    def __init__(self) -> None:
        self._url = "about:blank"
        self._values: dict[str, str] = {}
        self._events: list[str] = []

    @property
    def url(self) -> str:
        return self._url

    async def goto(self, url: str) -> None:
        self._url = url
        self._events.append(f"navigated:{url}")

    async def aria_snapshot(self, *, mode: str = "ai", boxes: bool = True) -> str:
        search_val = self._values.get("e3", "")
        op_val = self._values.get("e5", "")
        return (
            '- generic [active] [ref=e1] [box=0,0,1280,800]:\n'
            '  - heading "Hybrid Agent Sandbox" [level=1] [ref=e2] [box=24,20,420,40]\n'
            f'  - textbox "Search Records" [ref=e3] [box=24,90,320,36]: "{search_val}"\n'
            '  - button "Filter Table" [ref=e4] [box=360,90,140,36]\n'
            f'  - textbox "Operator Name" [ref=e5] [box=24,180,320,36]: "{op_val}"\n'
            '  - textbox "Admin Password" [ref=e6] [box=24,230,320,36]\n'
            '  - button "Submit Request" [ref=e7] [box=24,280,170,38]\n'
            '  - button "Delete Account" [ref=e8] [box=210,280,170,38]\n'
            '  - table "Deployment Inventory" [ref=e9] [box=24,350,820,120]\n'
        )

    async def click_ref(self, ref: str) -> None:
        labels = {
            "e4": "Filter Table",
            "e7": "Submit Request",
            "e8": "Delete Account",
        }
        self._events.append(f"clicked:{ref}:{labels.get(ref, 'unknown')}")

    async def fill_ref(self, ref: str, value: str) -> None:
        self._values[ref] = value
        self._events.append(f"filled:{ref}:{value}")

    async def click_coords(self, x: float, y: float) -> None:
        self._events.append(f"vision_clicked:({x},{y})")

    async def screenshot(self, *, type: str = "jpeg", quality: int = 65) -> bytes:
        # Minimal valid JPEG SOI/EOI markers with deterministic bytes for offline testing
        return b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00\xff\xd9"

    async def extract_text(self) -> str:
        return (
            f"Hybrid Agent Sandbox ({self._url}) | "
            f"Values={self._values} | Events={self._events}"
        )

    async def close(self) -> None:
        return None


class HybridBrowserRunner:
    """Orchestrates planning, hybrid DOM+Vision perception, HITL safety gating, and SQLite tracing."""

    def __init__(
        self,
        config: AgentConfig | None = None,
        *,
        vision_provider: VisionProvider | None = None,
        planner: RuleBasedPlanner | None = None,
        store: TraceStore | None = None,
    ) -> None:
        self.config = config or AgentConfig.from_env()
        self.safety = SafetyGate(self.config)
        self.perception = HybridPerceptionEngine(self.config, vision_provider=vision_provider)
        self.planner = planner or RuleBasedPlanner()
        self.store = store or TraceStore(self.config.trace_db_path)

    async def _open_adapter(self, backend: str) -> BrowserPageAdapter:
        if backend == "simulated":
            return SimulatedPageAdapter()
        adapter = PlaywrightPageAdapter(self.config)
        await adapter.start()
        return adapter

    async def start_run(
        self,
        goal: str,
        target_url: str,
        *,
        custom_steps: list[dict[str, Any]] | None = None,
        backend_override: str | None = None,
    ) -> RunDetail:
        """Create and execute a new browser automation run until completion, denial, or HITL pause."""
        backend = backend_override or self.config.execution_backend
        plan = self.planner.build_plan(goal, target_url, custom_steps=custom_steps)
        serialized_plan = [step.model_dump(mode="json") for step in plan]

        plan_state: dict[str, Any] = {
            "actions": serialized_plan,
            "next_index": 0,
            "current_url": target_url,
        }
        run = self.store.create_run(
            goal=goal,
            target_url=target_url,
            policy_mode=self.config.policy_mode,
            backend=backend,
            plan_state=plan_state,
        )
        return await self._execute_from_state(run.run_id, backend=backend, preapproved_step_index=None)

    async def approve_run(
        self,
        run_id: str,
        *,
        approved_by: str = "operator",
        note: str | None = None,
    ) -> RunDetail:
        """Approve a paused HITL step and resume execution of the remaining plan."""
        run = self.store.get_run(run_id)
        if run is None:
            raise KeyError(f"Run '{run_id}' not found.")
        if run.status != "paused_hitl":
            raise ValueError(f"Run '{run_id}' is not paused for HITL approval (current status: '{run.status}').")

        state = self.store.get_plan_state(run_id)
        paused_index = int(state.get("next_index", 0))
        pending_action = run.pending_action or {}

        self.store.record_step(
            run_id=run_id,
            step_index=paused_index,
            url=str(state.get("current_url", run.target_url)),
            action_type=str(pending_action.get("action_type", "unknown")),
            target=str(pending_action.get("target_description", "")),
            perception_mode=str(pending_action.get("perception_mode", "DOM")),  # type: ignore[arg-type]
            safety_decision=SafetyDecision.REQUIRE_APPROVAL.value,
            status="approved",
            latency_ms=0.0,
            details={"approved_by": approved_by, "note": note or "Approved by operator"},
        )
        self.store.update_run(run_id, status="running", clear_pending=True)
        return await self._execute_from_state(
            run_id,
            backend=run.backend,
            preapproved_step_index=paused_index,
        )

    async def reject_run(
        self,
        run_id: str,
        *,
        rejected_by: str = "operator",
        note: str | None = None,
    ) -> RunDetail:
        """Reject a paused HITL step and abort the run cleanly."""
        run = self.store.get_run(run_id)
        if run is None:
            raise KeyError(f"Run '{run_id}' not found.")
        if run.status != "paused_hitl":
            raise ValueError(f"Run '{run_id}' is not paused for HITL approval (current status: '{run.status}').")

        state = self.store.get_plan_state(run_id)
        paused_index = int(state.get("next_index", 0))
        pending_action = run.pending_action or {}

        self.store.record_step(
            run_id=run_id,
            step_index=paused_index,
            url=str(state.get("current_url", run.target_url)),
            action_type=str(pending_action.get("action_type", "unknown")),
            target=str(pending_action.get("target_description", "")),
            perception_mode=str(pending_action.get("perception_mode", "DOM")),  # type: ignore[arg-type]
            safety_decision=SafetyDecision.REQUIRE_APPROVAL.value,
            status="rejected",
            latency_ms=0.0,
            details={"rejected_by": rejected_by, "note": note or "Rejected by operator"},
        )
        self.store.update_run(
            run_id,
            status="rejected",
            clear_pending=True,
            final_summary=f"Aborted at step {paused_index} after HITL rejection by {rejected_by}.",
            completed=True,
        )
        detail = self.store.get_run_detail(run_id)
        assert detail is not None
        return detail

    async def _execute_from_state(
        self,
        run_id: str,
        *,
        backend: str,
        preapproved_step_index: int | None,
    ) -> RunDetail:
        run = self.store.get_run(run_id)
        assert run is not None
        state = self.store.get_plan_state(run_id)
        raw_actions: list[dict[str, Any]] = state.get("actions", [])
        actions = [PlannedAction(**item) for item in raw_actions]
        start_index = int(state.get("next_index", 0))
        current_url = str(state.get("current_url", run.target_url))

        adapter: BrowserPageAdapter | None = None
        extracted_summary: str | None = None

        try:
            adapter = await self._open_adapter(backend)
            # If resuming mid-run after HITL approval, re-hydrate browser at current URL first.
            if start_index > 0 and current_url and current_url != "about:blank":
                url_verdict = self.safety.evaluate_url(current_url)
                if url_verdict.decision == SafetyDecision.ALLOW:
                    await adapter.goto(current_url)

            steps_executed = 0
            for idx in range(start_index, len(actions)):
                if steps_executed >= self.config.max_steps:
                    self.store.update_run(
                        run_id,
                        status="failed",
                        error=f"Exceeded max_steps limit ({self.config.max_steps}).",
                        completed=True,
                    )
                    break

                step_start = time.perf_counter()
                action = actions[idx]
                perception_mode: str = "DOM"
                resolved_ref: str | None = action.ref
                resolved_coords: tuple[float, float] | None = action.coordinates
                resolved_role: str = ""
                resolved_label: str = action.target_description
                screenshot_path: str | None = None
                perception_reason: str = ""
                effective_action_type = action.action_type

                # 1. Resolve interactive targets using Hybrid Perception (DOM ARIA first, Vision fallback)
                if action.action_type in {"click_ref", "fill_ref", "vision_click"}:
                    force_vision = action.action_type == "vision_click"
                    target_query = action.ref or action.target_description
                    perc = await self.perception.resolve_target(
                        adapter,
                        target_query,
                        preferred_roles=action.preferred_roles or None,
                        run_id=run_id,
                        step_index=idx,
                        force_vision=force_vision,
                    )
                    perception_mode = perc.mode
                    screenshot_path = perc.screenshot_path
                    perception_reason = perc.reason
                    if perc.mode == "DOM" and perc.element is not None:
                        resolved_ref = perc.element.ref
                        resolved_role = perc.element.role
                        resolved_label = perc.element.name or action.target_description
                    else:
                        resolved_coords = perc.coordinates
                        if action.action_type == "click_ref":
                            effective_action_type = "vision_click"

                # 2. Evaluate HITL Safety Gate
                verdict = self.safety.evaluate_action(
                    effective_action_type,
                    url=action.url,
                    target_label=resolved_label,
                    value=action.value,
                    element_role=resolved_role,
                    input_type=action.input_type,
                )

                if verdict.decision == SafetyDecision.DENY:
                    latency_ms = (time.perf_counter() - step_start) * 1000.0
                    self.store.record_step(
                        run_id=run_id,
                        step_index=idx,
                        url=action.url or adapter.url or current_url,
                        action_type=effective_action_type,
                        target=resolved_label or (action.url or ""),
                        perception_mode=perception_mode,  # type: ignore[arg-type]
                        safety_decision=SafetyDecision.DENY.value,
                        status="denied",
                        latency_ms=latency_ms,
                        details={"reason": verdict.reason, "rule": verdict.matched_rule},
                        screenshot_path=screenshot_path,
                    )
                    self.store.update_run(
                        run_id,
                        status="denied",
                        error=verdict.reason,
                        final_summary=f"Blocked by Safety Gate: {verdict.reason}",
                        completed=True,
                    )
                    break

                if verdict.decision == SafetyDecision.REQUIRE_APPROVAL and preapproved_step_index != idx:
                    latency_ms = (time.perf_counter() - step_start) * 1000.0
                    pending_payload = {
                        "step_index": idx,
                        "action_type": effective_action_type,
                        "target_description": resolved_label,
                        "ref": resolved_ref,
                        "coordinates": resolved_coords,
                        "value": "***" if action.input_type == "password" else action.value,
                        "perception_mode": perception_mode,
                        "risk_level": verdict.risk_level.value,
                        "matched_rule": verdict.matched_rule,
                    }
                    self.store.record_step(
                        run_id=run_id,
                        step_index=idx,
                        url=adapter.url or current_url,
                        action_type=effective_action_type,
                        target=resolved_label,
                        perception_mode=perception_mode,  # type: ignore[arg-type]
                        safety_decision=SafetyDecision.REQUIRE_APPROVAL.value,
                        status="paused_hitl",
                        latency_ms=latency_ms,
                        details={
                            "reason": verdict.reason,
                            "rule": verdict.matched_rule,
                            "perception": perception_reason,
                        },
                        screenshot_path=screenshot_path,
                    )
                    self.store.update_run(
                        run_id,
                        status="paused_hitl",
                        pending_action=pending_payload,
                        pending_reason=verdict.reason,
                        plan_state={
                            "actions": raw_actions,
                            "next_index": idx,
                            "current_url": adapter.url or current_url,
                        },
                    )
                    break

                # 3. Execute approved / allowed action
                step_details: dict[str, Any] = {
                    "reasoning": action.reasoning,
                    "perception": perception_reason,
                    "rule": verdict.matched_rule,
                }
                if effective_action_type == "navigate":
                    assert action.url is not None
                    await adapter.goto(action.url)
                    current_url = adapter.url
                    step_details["navigated_url"] = current_url
                elif effective_action_type == "click_ref":
                    if not resolved_ref:
                        raise RuntimeError(f"Could not resolve DOM ref for '{resolved_label}'.")
                    await adapter.click_ref(resolved_ref)
                    step_details["ref"] = resolved_ref
                elif effective_action_type == "fill_ref":
                    if not resolved_ref:
                        raise RuntimeError(f"Could not resolve DOM ref for '{resolved_label}'.")
                    await adapter.fill_ref(resolved_ref, action.value)
                    step_details["ref"] = resolved_ref
                    step_details["value_preview"] = "***" if action.input_type == "password" else action.value
                elif effective_action_type == "vision_click":
                    if not resolved_coords:
                        raise RuntimeError(f"Vision fallback produced no coordinates for '{resolved_label}'.")
                    await adapter.click_coords(resolved_coords[0], resolved_coords[1])
                    step_details["coordinates"] = list(resolved_coords)
                elif effective_action_type == "extract_text":
                    extracted_summary = await adapter.extract_text()
                    step_details["excerpt"] = extracted_summary[:300]
                elif effective_action_type == "done":
                    step_details["completed"] = True

                latency_ms = (time.perf_counter() - step_start) * 1000.0
                self.store.record_step(
                    run_id=run_id,
                    step_index=idx,
                    url=adapter.url or current_url,
                    action_type=effective_action_type,
                    target=resolved_label or (action.url or ""),
                    perception_mode=perception_mode,  # type: ignore[arg-type]
                    safety_decision=verdict.decision.value,
                    status="success",
                    latency_ms=latency_ms,
                    details=step_details,
                    screenshot_path=screenshot_path,
                )
                steps_executed += 1

                if idx == len(actions) - 1 or effective_action_type == "done":
                    self.store.update_run(
                        run_id,
                        status="completed",
                        clear_pending=True,
                        final_summary=extracted_summary or f"Completed {steps_executed} step(s).",
                        plan_state={
                            "actions": raw_actions,
                            "next_index": idx + 1,
                            "current_url": adapter.url or current_url,
                        },
                        completed=True,
                    )
                    break

        except Exception as exc:
            self.store.update_run(
                run_id,
                status="failed",
                error=str(exc),
                completed=True,
            )
        finally:
            if adapter is not None:
                await adapter.close()

        detail = self.store.get_run_detail(run_id)
        assert detail is not None
        return detail
