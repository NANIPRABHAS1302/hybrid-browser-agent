"""Deterministic offline step-by-step action planner for hybrid browser workflows."""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, Field

ActionType = Literal["navigate", "click_ref", "fill_ref", "extract_text", "vision_click", "done"]


class PlannedAction(BaseModel):
    """Single atomic browser action emitted by the planner."""

    action_type: ActionType
    url: str | None = None
    target_description: str = ""
    ref: str | None = None
    value: str = ""
    coordinates: tuple[float, float] | None = None
    preferred_roles: tuple[str, ...] = Field(default_factory=tuple)
    input_type: str | None = None
    reasoning: str = ""


class RuleBasedPlanner:
    """Offline deterministic planner turning user goals or explicit step specs into browser actions."""

    def build_plan(
        self,
        goal: str,
        target_url: str,
        *,
        custom_steps: list[dict[str, Any]] | None = None,
    ) -> list[PlannedAction]:
        """Produce an ordered list of PlannedActions for a goal and target URL."""
        if custom_steps:
            return [PlannedAction(**step) for step in custom_steps]

        goal_clean = (goal or "").strip()
        goal_lower = goal_clean.lower()

        actions: list[PlannedAction] = [
            PlannedAction(
                action_type="navigate",
                url=target_url,
                target_description=target_url,
                reasoning=f"Navigate to target URL '{target_url}'.",
            )
        ]

        # 1. Search / filter workflow
        search_match = re.search(r"(?:search|filter|find)\s+(?:for\s+)?['\"]?([a-zA-Z0-9._ -]{2,40})['\"]?", goal_clean, re.IGNORECASE)
        if search_match and "canvas" not in goal_lower and "delete" not in goal_lower:
            query_term = search_match.group(1).strip()
            actions.append(
                PlannedAction(
                    action_type="fill_ref",
                    target_description="Search Records",
                    value=query_term,
                    preferred_roles=("textbox", "searchbox"),
                    reasoning=f"Fill the search input with '{query_term}'.",
                )
            )
            actions.append(
                PlannedAction(
                    action_type="click_ref",
                    target_description="Filter Table",
                    preferred_roles=("button",),
                    reasoning="Trigger table filter to narrow visible records.",
                )
            )

        # 2. Password input (triggers HITL approval)
        if "password" in goal_lower:
            actions.append(
                PlannedAction(
                    action_type="fill_ref",
                    target_description="Admin Password",
                    value="demo-placeholder-pass",
                    preferred_roles=("textbox",),
                    input_type="password",
                    reasoning="Enter password into sensitive credential field (HITL gated).",
                )
            )

        # 3. Form fill + submit (triggers HITL approval in strict mode)
        if "submit" in goal_lower or "contact" in goal_lower or "note" in goal_lower:
            actions.append(
                PlannedAction(
                    action_type="fill_ref",
                    target_description="Operator Name",
                    value="QA Automation Agent",
                    preferred_roles=("textbox",),
                    reasoning="Fill operator name in the sandbox form.",
                )
            )
            actions.append(
                PlannedAction(
                    action_type="click_ref",
                    target_description="Submit Request",
                    preferred_roles=("button",),
                    reasoning="Submit sandbox form (HITL gated in strict mode).",
                )
            )

        # 4. Vision fallback demo (targets an HTML <canvas> icon absent from the DOM ARIA tree)
        if any(tok in goal_lower for tok in ("canvas", "vision", "export icon", "visual")):
            actions.append(
                PlannedAction(
                    action_type="click_ref",
                    target_description="Canvas Export Icon",
                    preferred_roles=("button",),
                    reasoning="Attempt DOM ARIA lookup for Canvas Export Icon; fall back to Vision if absent.",
                )
            )

        # 5. Destructive action (Delete Account -> always triggers HITL approval)
        if any(tok in goal_lower for tok in ("delete", "remove account", "destroy")):
            actions.append(
                PlannedAction(
                    action_type="click_ref",
                    target_description="Delete Account",
                    preferred_roles=("button",),
                    reasoning="Click destructive 'Delete Account' button (HITL approval required).",
                )
            )

        # Always finish by extracting page state and completing cleanly
        actions.append(
            PlannedAction(
                action_type="extract_text",
                target_description="page_body",
                reasoning="Extract final visible text summary from the page.",
            )
        )
        actions.append(
            PlannedAction(
                action_type="done",
                target_description="complete",
                reasoning=f"Completed workflow for goal: '{goal_clean or 'inspect page'}'.",
            )
        )
        return actions
