"""Human-in-the-Loop (HITL) Safety Gate classifying browser actions into ALLOW, REQUIRE_APPROVAL, or DENY."""

from __future__ import annotations

import re
from enum import Enum
from typing import Any
from urllib.parse import urlparse

from pydantic import BaseModel

from browser_agent.config import AgentConfig


class SafetyDecision(str, Enum):
    """Safety classification for every proposed browser action."""

    ALLOW = "ALLOW"
    REQUIRE_APPROVAL = "REQUIRE_APPROVAL"
    DENY = "DENY"


class RiskLevel(str, Enum):
    """Risk severity associated with a browser action."""

    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class SafetyVerdict(BaseModel):
    """Structured safety decision returned by the HITL Safety Gate."""

    action_type: str
    decision: SafetyDecision
    risk_level: RiskLevel
    reason: str
    matched_rule: str


_BLOCKED_SCHEMES = frozenset({"file", "javascript", "data", "chrome", "edge", "about", "ftp", "vbscript"})

_EXFILTRATION_URL_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "credential_query_param",
        re.compile(r"(?:[?&])(api[_-]?key|token|secret|password|passwd|auth|cookie|session)=", re.IGNORECASE),
    ),
    (
        "secret_token_in_url",
        re.compile(r"\b(sk-[A-Za-z0-9]{16,}|ghp_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16})\b"),
    ),
    (
        "exfiltration_sink_host",
        re.compile(r"(webhook\.site|requestbin\.|pipedream\.net|burpcollaborator|ngrok-free\.app)", re.IGNORECASE),
    ),
)

_HIGH_RISK_ALWAYS_GATE_PATTERN = re.compile(
    r"\b(delete|remove|destroy|erase|purchase|buy\s+now|checkout|place\s+order|transfer|wire|payment|pay\s+now|password|passwd|credit\s*card|cvv|close\s+account)\b",
    re.IGNORECASE,
)

_STRICT_ONLY_GATE_PATTERN = re.compile(r"\b(submit|confirm|send\s+form)\b", re.IGNORECASE)


class SafetyGate:
    """Evaluates proposed browser actions against domain, exfiltration, and HITL rules."""

    def __init__(self, config: AgentConfig) -> None:
        self.config = config

    def _is_domain_allowed(self, hostname: str) -> bool:
        host = hostname.strip().lower().rstrip(".")
        if not host:
            return False
        for allowed in self.config.allowed_domains:
            norm = allowed.strip().lower().rstrip(".")
            if host == norm or host.endswith(f".{norm}"):
                return True
        return False

    def evaluate_url(self, url: str) -> SafetyVerdict:
        """Validate a target URL against scheme, allowlist, and credential-exfiltration rules."""
        raw = (url or "").strip()
        if not raw:
            return SafetyVerdict(
                action_type="navigate",
                decision=SafetyDecision.DENY,
                risk_level=RiskLevel.HIGH,
                reason="Empty navigation URL is forbidden.",
                matched_rule="empty_url",
            )

        parsed = urlparse(raw)
        scheme = parsed.scheme.lower()

        if scheme in _BLOCKED_SCHEMES:
            return SafetyVerdict(
                action_type="navigate",
                decision=SafetyDecision.DENY,
                risk_level=RiskLevel.CRITICAL,
                reason=f"Blocked URI scheme '{scheme}://'. Local file and script URLs are prohibited.",
                matched_rule="blocked_scheme",
            )

        if scheme not in {"http", "https"}:
            return SafetyVerdict(
                action_type="navigate",
                decision=SafetyDecision.DENY,
                risk_level=RiskLevel.HIGH,
                reason=f"Unsupported URL scheme '{scheme or 'none'}'. Only http/https are permitted.",
                matched_rule="unsupported_scheme",
            )

        if parsed.username or parsed.password:
            return SafetyVerdict(
                action_type="navigate",
                decision=SafetyDecision.DENY,
                risk_level=RiskLevel.CRITICAL,
                reason="Embedded credentials (user:pass@host) in URLs are blocked to prevent credential leakage.",
                matched_rule="embedded_credentials",
            )

        for rule_name, pattern in _EXFILTRATION_URL_PATTERNS:
            if pattern.search(raw):
                return SafetyVerdict(
                    action_type="navigate",
                    decision=SafetyDecision.DENY,
                    risk_level=RiskLevel.CRITICAL,
                    reason=f"Potential credential exfiltration detected in URL ({rule_name}).",
                    matched_rule=rule_name,
                )

        hostname = parsed.hostname or ""
        if not self._is_domain_allowed(hostname):
            return SafetyVerdict(
                action_type="navigate",
                decision=SafetyDecision.DENY,
                risk_level=RiskLevel.HIGH,
                reason=(
                    f"Domain '{hostname}' is not in allowed_domains "
                    f"({', '.join(self.config.allowed_domains)})."
                ),
                matched_rule="disallowed_domain",
            )

        return SafetyVerdict(
            action_type="navigate",
            decision=SafetyDecision.ALLOW,
            risk_level=RiskLevel.LOW,
            reason=f"Navigation to allowlisted host '{hostname}' permitted.",
            matched_rule="allowed_domain",
        )

    def evaluate_action(
        self,
        action_type: str,
        *,
        url: str | None = None,
        target_label: str = "",
        value: str = "",
        element_role: str = "",
        input_type: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> SafetyVerdict:
        """Classify a planned browser action into ALLOW, REQUIRE_APPROVAL, or DENY."""
        if action_type == "navigate":
            return self.evaluate_url(url or "")

        if action_type in {"extract_text", "done"}:
            return SafetyVerdict(
                action_type=action_type,
                decision=SafetyDecision.ALLOW,
                risk_level=RiskLevel.LOW,
                reason=f"Read-only / terminal action '{action_type}' is safe.",
                matched_rule="readonly_action",
            )

        # Check for credential exfiltration in fill payloads targeting external/suspicious patterns.
        combined_text = " ".join(
            part for part in (target_label, element_role, input_type or "", str((metadata or {}).get("raw_line", ""))) if part
        )

        # Block secret exfiltration if a URL value tries to phone home with credentials.
        if value:
            for rule_name, pattern in _EXFILTRATION_URL_PATTERNS:
                if pattern.search(value):
                    return SafetyVerdict(
                        action_type=action_type,
                        decision=SafetyDecision.DENY,
                        risk_level=RiskLevel.CRITICAL,
                        reason=f"Blocked suspicious credential-exfiltration payload ({rule_name}).",
                        matched_rule=rule_name,
                    )

        # Password inputs always require HITL approval.
        if (input_type or "").strip().lower() == "password" or re.search(r"\b(password|passwd)\b", combined_text, re.IGNORECASE):
            return SafetyVerdict(
                action_type=action_type,
                decision=SafetyDecision.REQUIRE_APPROVAL,
                risk_level=RiskLevel.HIGH,
                reason=f"Password/credential input interaction on '{target_label or 'field'}' requires HITL approval.",
                matched_rule="password_input_gate",
            )

        # Destructive or financial actions always require HITL approval in both modes.
        high_risk_match = _HIGH_RISK_ALWAYS_GATE_PATTERN.search(combined_text)
        if high_risk_match:
            keyword = high_risk_match.group(1)
            return SafetyVerdict(
                action_type=action_type,
                decision=SafetyDecision.REQUIRE_APPROVAL,
                risk_level=RiskLevel.HIGH,
                reason=(
                    f"Destructive/high-risk action matching '{keyword}' on '{target_label}' "
                    "requires human approval before execution."
                ),
                matched_rule=f"destructive_action:{keyword.lower()}",
            )

        # Form submit actions are gated in strict mode.
        strict_match = _STRICT_ONLY_GATE_PATTERN.search(combined_text)
        if strict_match and self.config.policy_mode == "strict":
            keyword = strict_match.group(1)
            return SafetyVerdict(
                action_type=action_type,
                decision=SafetyDecision.REQUIRE_APPROVAL,
                risk_level=RiskLevel.MEDIUM,
                reason=(
                    f"Form action matching '{keyword}' on '{target_label}' requires HITL approval "
                    "under 'strict' policy mode."
                ),
                matched_rule=f"strict_submit_gate:{keyword.lower()}",
            )

        return SafetyVerdict(
            action_type=action_type,
            decision=SafetyDecision.ALLOW,
            risk_level=RiskLevel.LOW,
            reason=f"Action '{action_type}' on '{target_label or 'target'}' passed HITL safety checks.",
            matched_rule="safe_interaction",
        )
