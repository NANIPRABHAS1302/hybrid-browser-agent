"""SQLite persistence for runs, step-by-step action traces, and HITL pause/resume state."""

from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Literal

from pydantic import BaseModel, Field

RunStatus = Literal["pending", "running", "paused_hitl", "completed", "rejected", "denied", "failed"]


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class TraceStep(BaseModel):
    """Single recorded step in a browser automation run."""

    id: int
    run_id: str
    step_index: int
    url: str
    action_type: str
    target: str
    perception_mode: Literal["DOM", "VISION"]
    safety_decision: str
    status: str
    latency_ms: float
    details: dict[str, Any] = Field(default_factory=dict)
    screenshot_path: str | None = None
    timestamp: str


class RunBreakdown(BaseModel):
    """DOM vs Vision and safety telemetry summary for a run."""

    total_steps: int
    dom_steps: int
    vision_steps: int
    hitl_pauses: int
    denied_steps: int
    avg_latency_ms: float


class RunRecord(BaseModel):
    """Top-level browser automation run state."""

    run_id: str
    goal: str
    target_url: str
    status: RunStatus
    policy_mode: str
    backend: str
    created_at: str
    updated_at: str
    completed_at: str | None = None
    final_summary: str | None = None
    pending_action: dict[str, Any] | None = None
    pending_reason: str | None = None
    error: str | None = None


class RunDetail(BaseModel):
    """Full run record together with step traces and DOM vs Vision breakdown."""

    run: RunRecord
    breakdown: RunBreakdown
    steps: list[TraceStep]


class TraceStore:
    """SQLite-backed store with lazy initialization for runs and step traces."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path).resolve()
        self._initialized = False

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode = WAL;")
            conn.execute("PRAGMA foreign_keys = ON;")
            if not self._initialized:
                self._apply_schema(conn)
                self._initialized = True
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _apply_schema(self, conn: sqlite3.Connection) -> None:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS runs (
                run_id TEXT PRIMARY KEY,
                goal TEXT NOT NULL,
                target_url TEXT NOT NULL,
                status TEXT NOT NULL,
                policy_mode TEXT NOT NULL,
                backend TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                completed_at TEXT,
                final_summary TEXT,
                pending_action_json TEXT,
                pending_reason TEXT,
                plan_state_json TEXT,
                error TEXT
            );

            CREATE TABLE IF NOT EXISTS trace_steps (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
                step_index INTEGER NOT NULL,
                url TEXT NOT NULL,
                action_type TEXT NOT NULL,
                target TEXT NOT NULL,
                perception_mode TEXT NOT NULL,
                safety_decision TEXT NOT NULL,
                status TEXT NOT NULL,
                latency_ms REAL NOT NULL,
                details_json TEXT NOT NULL,
                screenshot_path TEXT,
                timestamp TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_trace_steps_run
            ON trace_steps(run_id, step_index ASC, id ASC);
            """
        )

    def create_run(
        self,
        *,
        goal: str,
        target_url: str,
        policy_mode: str,
        backend: str,
        plan_state: dict[str, Any],
    ) -> RunRecord:
        run_id = f"run_{uuid.uuid4().hex[:12]}"
        now = _utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO runs (
                    run_id, goal, target_url, status, policy_mode, backend,
                    created_at, updated_at, plan_state_json
                ) VALUES (?, ?, ?, 'running', ?, ?, ?, ?, ?)
                """,
                (run_id, goal, target_url, policy_mode, backend, now, now, json.dumps(plan_state, default=str)),
            )
        record = self.get_run(run_id)
        assert record is not None
        return record

    def _row_to_run(self, row: sqlite3.Row) -> RunRecord:
        pending_raw = row["pending_action_json"]
        return RunRecord(
            run_id=row["run_id"],
            goal=row["goal"],
            target_url=row["target_url"],
            status=row["status"],
            policy_mode=row["policy_mode"],
            backend=row["backend"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            completed_at=row["completed_at"],
            final_summary=row["final_summary"],
            pending_action=json.loads(pending_raw) if pending_raw else None,
            pending_reason=row["pending_reason"],
            error=row["error"],
        )

    def get_run(self, run_id: str) -> RunRecord | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        return self._row_to_run(row) if row else None

    def get_plan_state(self, run_id: str) -> dict[str, Any]:
        with self._connect() as conn:
            row = conn.execute("SELECT plan_state_json FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        if row is None or not row["plan_state_json"]:
            return {}
        return json.loads(row["plan_state_json"])

    def update_run(
        self,
        run_id: str,
        *,
        status: RunStatus | None = None,
        final_summary: str | None = None,
        pending_action: dict[str, Any] | None = None,
        clear_pending: bool = False,
        pending_reason: str | None = None,
        plan_state: dict[str, Any] | None = None,
        error: str | None = None,
        completed: bool = False,
    ) -> RunRecord:
        now = _utc_now_iso()
        updates: list[str] = ["updated_at = ?"]
        params: list[Any] = [now]

        if status is not None:
            updates.append("status = ?")
            params.append(status)
        if final_summary is not None:
            updates.append("final_summary = ?")
            params.append(final_summary)
        if clear_pending:
            updates.append("pending_action_json = NULL")
            updates.append("pending_reason = NULL")
        else:
            if pending_action is not None:
                updates.append("pending_action_json = ?")
                params.append(json.dumps(pending_action, default=str))
            if pending_reason is not None:
                updates.append("pending_reason = ?")
                params.append(pending_reason)
        if plan_state is not None:
            updates.append("plan_state_json = ?")
            params.append(json.dumps(plan_state, default=str))
        if error is not None:
            updates.append("error = ?")
            params.append(error)
        if completed:
            updates.append("completed_at = ?")
            params.append(now)

        params.append(run_id)
        with self._connect() as conn:
            conn.execute(f"UPDATE runs SET {', '.join(updates)} WHERE run_id = ?", params)

        updated = self.get_run(run_id)
        if updated is None:
            raise KeyError(f"Run '{run_id}' not found.")
        return updated

    def record_step(
        self,
        *,
        run_id: str,
        step_index: int,
        url: str,
        action_type: str,
        target: str,
        perception_mode: Literal["DOM", "VISION"],
        safety_decision: str,
        status: str,
        latency_ms: float,
        details: dict[str, Any] | None = None,
        screenshot_path: str | None = None,
    ) -> TraceStep:
        ts = _utc_now_iso()
        rounded_latency = round(max(0.0, float(latency_ms)), 3)
        details_dict = details or {}
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO trace_steps (
                    run_id, step_index, url, action_type, target,
                    perception_mode, safety_decision, status, latency_ms,
                    details_json, screenshot_path, timestamp
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    step_index,
                    url,
                    action_type,
                    target,
                    perception_mode,
                    safety_decision,
                    status,
                    rounded_latency,
                    json.dumps(details_dict, default=str),
                    screenshot_path,
                    ts,
                ),
            )
            step_id = int(cur.lastrowid)

        return TraceStep(
            id=step_id,
            run_id=run_id,
            step_index=step_index,
            url=url,
            action_type=action_type,
            target=target,
            perception_mode=perception_mode,
            safety_decision=safety_decision,
            status=status,
            latency_ms=rounded_latency,
            details=details_dict,
            screenshot_path=screenshot_path,
            timestamp=ts,
        )

    def get_steps(self, run_id: str) -> list[TraceStep]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM trace_steps WHERE run_id = ? ORDER BY id ASC",
                (run_id,),
            ).fetchall()
        return [
            TraceStep(
                id=row["id"],
                run_id=row["run_id"],
                step_index=row["step_index"],
                url=row["url"],
                action_type=row["action_type"],
                target=row["target"],
                perception_mode=row["perception_mode"],
                safety_decision=row["safety_decision"],
                status=row["status"],
                latency_ms=row["latency_ms"],
                details=json.loads(row["details_json"]) if row["details_json"] else {},
                screenshot_path=row["screenshot_path"],
                timestamp=row["timestamp"],
            )
            for row in rows
        ]

    def get_run_detail(self, run_id: str) -> RunDetail | None:
        run = self.get_run(run_id)
        if run is None:
            return None
        steps = self.get_steps(run_id)
        total = len(steps)
        dom_steps = sum(1 for s in steps if s.perception_mode == "DOM")
        vision_steps = sum(1 for s in steps if s.perception_mode == "VISION")
        hitl_pauses = sum(1 for s in steps if s.safety_decision == "REQUIRE_APPROVAL")
        denied_steps = sum(1 for s in steps if s.safety_decision == "DENY")
        avg_latency = round(sum(s.latency_ms for s in steps) / total, 3) if total else 0.0

        return RunDetail(
            run=run,
            breakdown=RunBreakdown(
                total_steps=total,
                dom_steps=dom_steps,
                vision_steps=vision_steps,
                hitl_pauses=hitl_pauses,
                denied_steps=denied_steps,
                avg_latency_ms=avg_latency,
            ),
            steps=steps,
        )

    def list_runs(self, limit: int = 50) -> list[RunDetail]:
        bounded = max(1, min(limit, 200))
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT run_id FROM runs ORDER BY created_at DESC LIMIT ?",
                (bounded,),
            ).fetchall()
        details: list[RunDetail] = []
        for row in rows:
            item = self.get_run_detail(row["run_id"])
            if item is not None:
                details.append(item)
        return details
