"""Configuration for domain allowlisting, Playwright runtime, traces, and safety policy."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator

PolicyMode = Literal["strict", "balanced"]
VisionProviderMode = Literal["auto", "mock", "openai", "gemini"]
ExecutionBackend = Literal["playwright", "simulated"]


class ViewportConfig(BaseModel):
    """Browser viewport dimensions in CSS pixels."""

    width: int = Field(default=1280, ge=320, le=3840)
    height: int = Field(default=800, ge=240, le=2160)


class AgentConfig(BaseModel):
    """Runtime configuration for hybrid-browser-agent."""

    allowed_domains: tuple[str, ...] = Field(
        default=("localhost", "127.0.0.1", "example.com"),
        description="Allowlisted hostnames that the browser agent is permitted to visit.",
    )
    headless: bool = Field(default=True, description="Run Chromium headless when True.")
    max_steps: int = Field(default=15, ge=1, le=100, description="Maximum action steps per run.")
    viewport: ViewportConfig = Field(default_factory=ViewportConfig)
    output_dir: Path = Field(
        default_factory=lambda: Path.cwd().resolve() / "traces",
        description="Directory where fallback screenshots and trace artifacts are saved.",
    )
    trace_db_path: Path = Field(
        default_factory=lambda: Path.cwd().resolve() / "browser_agent_traces.db",
        description="SQLite database storing runs, step traces, and HITL approval states.",
    )
    policy_mode: PolicyMode = Field(
        default="strict",
        description="'strict' gates all submit/destructive/credential actions; 'balanced' allows harmless search submits.",
    )
    vision_provider: VisionProviderMode = Field(
        default="auto",
        description="Vision fallback provider: auto, mock, openai, or gemini.",
    )
    execution_backend: ExecutionBackend = Field(
        default="playwright",
        description="Browser execution backend ('playwright' or deterministic 'simulated').",
    )
    save_screenshots: bool = Field(
        default=True,
        description="Persist compressed JPEG screenshots when vision fallback triggers.",
    )

    @field_validator("output_dir", "trace_db_path", mode="before")
    @classmethod
    def _resolve_path(cls, value: str | Path) -> Path:
        return Path(value).expanduser().resolve()

    @field_validator("allowed_domains", mode="before")
    @classmethod
    def _normalize_domains(cls, value: tuple[str, ...] | list[str] | str) -> tuple[str, ...]:
        if isinstance(value, str):
            items = [part.strip().lower() for part in value.split(",") if part.strip()]
        else:
            items = [str(part).strip().lower() for part in value if str(part).strip()]
        return tuple(dict.fromkeys(items))

    @classmethod
    def from_env(cls) -> "AgentConfig":
        """Load configuration from environment variables with safe defaults."""
        domains_env = os.getenv("AGENT_ALLOWED_DOMAINS", "localhost,127.0.0.1,example.com")
        headless_env = os.getenv("AGENT_HEADLESS", "true").strip().lower() not in {"0", "false", "no"}
        max_steps_env = int(os.getenv("AGENT_MAX_STEPS", "15"))
        policy_raw = os.getenv("AGENT_POLICY_MODE", "strict").strip().lower()
        policy_mode: PolicyMode = "balanced" if policy_raw == "balanced" else "strict"

        output_env = os.getenv("AGENT_OUTPUT_DIR")
        output_dir = Path(output_env).expanduser().resolve() if output_env else Path.cwd().resolve() / "traces"

        db_env = os.getenv("AGENT_TRACE_DB_PATH")
        trace_db_path = (
            Path(db_env).expanduser().resolve()
            if db_env
            else Path.cwd().resolve() / "browser_agent_traces.db"
        )

        vision_raw = os.getenv("AGENT_VISION_PROVIDER", "auto").strip().lower()
        vision_provider: VisionProviderMode = (
            vision_raw if vision_raw in {"auto", "mock", "openai", "gemini"} else "auto"  # type: ignore[assignment]
        )

        backend_raw = os.getenv("AGENT_EXECUTION_BACKEND", "playwright").strip().lower()
        backend: ExecutionBackend = "simulated" if backend_raw == "simulated" else "playwright"

        return cls(
            allowed_domains=domains_env,
            headless=headless_env,
            max_steps=max_steps_env,
            output_dir=output_dir,
            trace_db_path=trace_db_path,
            policy_mode=policy_mode,
            vision_provider=vision_provider,
            execution_backend=backend,
        )
