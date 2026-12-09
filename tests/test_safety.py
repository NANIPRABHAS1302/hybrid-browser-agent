"""Tests for the HITL Safety Gate (domain allowlist, exfiltration blocking, destructive gating)."""

from __future__ import annotations

import pytest

from browser_agent.config import AgentConfig
from browser_agent.safety import RiskLevel, SafetyDecision, SafetyGate


class TestUrlSafety:
    @pytest.mark.parametrize(
        "allowed_url",
        [
            "http://localhost:8000/demo-site",
            "http://127.0.0.1:8000/demo-site",
            "https://example.com/docs",
            "https://sub.example.com/page?q=status",
        ],
    )
    def test_allows_allowlisted_domains(self, strict_config: AgentConfig, allowed_url: str) -> None:
        gate = SafetyGate(strict_config)
        verdict = gate.evaluate_url(allowed_url)
        assert verdict.decision == SafetyDecision.ALLOW
        assert verdict.risk_level == RiskLevel.LOW

    @pytest.mark.parametrize(
        "disallowed_url",
        [
            "https://evil-site.org/login",
            "https://notexample.com/home",
            "http://169.254.169.254/latest/meta-data/",
        ],
    )
    def test_denies_disallowed_domains(self, strict_config: AgentConfig, disallowed_url: str) -> None:
        gate = SafetyGate(strict_config)
        verdict = gate.evaluate_url(disallowed_url)
        assert verdict.decision == SafetyDecision.DENY
        assert verdict.matched_rule == "disallowed_domain"

    @pytest.mark.parametrize(
        "blocked_scheme_url",
        [
            "file:///etc/passwd",
            "file:///C:/Windows/System32/drivers/etc/hosts",
            "javascript:alert(document.cookie)",
            "data:text/html,<h1>phish</h1>",
            "chrome://settings",
        ],
    )
    def test_denies_file_and_script_schemes(
        self, strict_config: AgentConfig, blocked_scheme_url: str
    ) -> None:
        gate = SafetyGate(strict_config)
        verdict = gate.evaluate_url(blocked_scheme_url)
        assert verdict.decision == SafetyDecision.DENY
        assert verdict.risk_level == RiskLevel.CRITICAL

    @pytest.mark.parametrize(
        "exfil_url",
        [
            "https://example.com/collect?api_key=secret123",
            "https://example.com/hook?token=abc999",
            "https://user:superpass@example.com/admin",
            "https://example.com/leak/sk-1234567890abcdef123456",
            "https://webhook.site/abc-123",
        ],
    )
    def test_denies_credential_exfiltration_patterns(
        self, strict_config: AgentConfig, exfil_url: str
    ) -> None:
        gate = SafetyGate(strict_config)
        verdict = gate.evaluate_url(exfil_url)
        assert verdict.decision == SafetyDecision.DENY
        assert verdict.risk_level == RiskLevel.CRITICAL


class TestHitlActionGating:
    @pytest.mark.parametrize(
        ("action_type", "label", "input_type"),
        [
            ("click_ref", "Submit Request", None),
            ("click_ref", "Delete Account", None),
            ("click_ref", "Complete Purchase", None),
            ("click_ref", "Proceed to Checkout", None),
            ("click_ref", "Transfer Funds", None),
            ("fill_ref", "Admin Password", "password"),
        ],
    )
    def test_flags_high_risk_actions_for_hitl_approval_in_strict_mode(
        self,
        strict_config: AgentConfig,
        action_type: str,
        label: str,
        input_type: str | None,
    ) -> None:
        gate = SafetyGate(strict_config)
        verdict = gate.evaluate_action(action_type, target_label=label, input_type=input_type)
        assert verdict.decision == SafetyDecision.REQUIRE_APPROVAL

    def test_balanced_mode_allows_generic_submit_but_gates_delete(
        self, balanced_config: AgentConfig
    ) -> None:
        gate = SafetyGate(balanced_config)
        submit_verdict = gate.evaluate_action("click_ref", target_label="Submit Request")
        delete_verdict = gate.evaluate_action("click_ref", target_label="Delete Account")

        assert submit_verdict.decision == SafetyDecision.ALLOW
        assert delete_verdict.decision == SafetyDecision.REQUIRE_APPROVAL

    def test_allows_safe_search_and_extract_actions(self, strict_config: AgentConfig) -> None:
        gate = SafetyGate(strict_config)
        assert gate.evaluate_action("click_ref", target_label="Filter Table").decision == SafetyDecision.ALLOW
        assert gate.evaluate_action("extract_text", target_label="page_body").decision == SafetyDecision.ALLOW
