"""Tests for the rule-based planner, async runner, Vision fallback traces, and HITL state machine."""

from __future__ import annotations

import asyncio

import pytest

from browser_agent.runner import HybridBrowserRunner


def test_runner_completes_safe_dom_search_workflow(strict_runner: HybridBrowserRunner) -> None:
    detail = asyncio.run(
        strict_runner.start_run(
            goal="Search prod-api in deployment inventory",
            target_url="http://localhost:8000/demo-site",
        )
    )
    assert detail.run.status == "completed"
    assert detail.breakdown.dom_steps >= 4
    assert detail.breakdown.vision_steps == 0
    assert detail.breakdown.hitl_pauses == 0
    assert detail.run.final_summary is not None
    assert "prod-api" in detail.run.final_summary


def test_runner_triggers_vision_fallback_and_records_trace(strict_runner: HybridBrowserRunner) -> None:
    detail = asyncio.run(
        strict_runner.start_run(
            goal="Click Canvas Export Icon via vision fallback",
            target_url="http://localhost:8000/demo-site",
        )
    )
    assert detail.run.status == "completed"
    assert detail.breakdown.vision_steps == 1
    vision_steps = [s for s in detail.steps if s.perception_mode == "VISION"]
    assert len(vision_steps) == 1
    assert vision_steps[0].action_type == "vision_click"
    assert vision_steps[0].screenshot_path is not None


def test_runner_denies_disallowed_domain(strict_runner: HybridBrowserRunner) -> None:
    detail = asyncio.run(
        strict_runner.start_run(
            goal="Visit external blocked site",
            target_url="https://untrusted-domain.invalid/steal",
        )
    )
    assert detail.run.status == "denied"
    assert detail.breakdown.denied_steps == 1
    assert detail.steps[0].safety_decision == "DENY"


def test_hitl_state_machine_pause_then_approve(strict_runner: HybridBrowserRunner) -> None:
    paused = asyncio.run(
        strict_runner.start_run(
            goal="Click Delete Account on sandbox",
            target_url="http://localhost:8000/demo-site",
        )
    )
    assert paused.run.status == "paused_hitl"
    assert paused.run.pending_action is not None
    assert paused.run.pending_action["target_description"] == "Delete Account"
    assert paused.breakdown.hitl_pauses == 1

    resumed = asyncio.run(
        strict_runner.approve_run(
            paused.run.run_id,
            approved_by="sec-reviewer",
            note="Approved in sandbox test",
        )
    )
    assert resumed.run.status == "completed"
    assert resumed.run.pending_action is None
    statuses = [s.status for s in resumed.steps]
    assert "paused_hitl" in statuses
    assert "approved" in statuses
    assert resumed.run.final_summary is not None


def test_hitl_state_machine_pause_then_reject(strict_runner: HybridBrowserRunner) -> None:
    paused = asyncio.run(
        strict_runner.start_run(
            goal="Click Delete Account on sandbox",
            target_url="http://localhost:8000/demo-site",
        )
    )
    assert paused.run.status == "paused_hitl"

    aborted = asyncio.run(
        strict_runner.reject_run(
            paused.run.run_id,
            rejected_by="sec-reviewer",
            note="Blocked destructive click",
        )
    )
    assert aborted.run.status == "rejected"
    assert aborted.run.pending_action is None
    assert any(s.status == "rejected" for s in aborted.steps)

    # Re-approving a rejected run must fail
    with pytest.raises(ValueError, match="not paused"):
        asyncio.run(strict_runner.approve_run(paused.run.run_id))
