"""Shared pytest fixtures for fast, deterministic offline tests."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from browser_agent.api import create_app
from browser_agent.config import AgentConfig
from browser_agent.perception import MockVisionProvider
from browser_agent.runner import HybridBrowserRunner


@pytest.fixture()
def strict_config(tmp_path: Path) -> AgentConfig:
    return AgentConfig(
        allowed_domains=("localhost", "127.0.0.1", "testserver", "example.com"),
        headless=True,
        max_steps=15,
        output_dir=tmp_path / "traces",
        trace_db_path=tmp_path / "agent_traces.db",
        policy_mode="strict",
        vision_provider="mock",
        execution_backend="simulated",
        save_screenshots=True,
    )


@pytest.fixture()
def balanced_config(tmp_path: Path) -> AgentConfig:
    return AgentConfig(
        allowed_domains=("localhost", "127.0.0.1", "testserver", "example.com"),
        headless=True,
        max_steps=15,
        output_dir=tmp_path / "traces_balanced",
        trace_db_path=tmp_path / "agent_traces_balanced.db",
        policy_mode="balanced",
        vision_provider="mock",
        execution_backend="simulated",
        save_screenshots=True,
    )


@pytest.fixture()
def strict_runner(strict_config: AgentConfig) -> HybridBrowserRunner:
    return HybridBrowserRunner(strict_config, vision_provider=MockVisionProvider())


@pytest.fixture()
def api_client(strict_runner: HybridBrowserRunner) -> TestClient:
    app = create_app(runner=strict_runner)
    return TestClient(app)
