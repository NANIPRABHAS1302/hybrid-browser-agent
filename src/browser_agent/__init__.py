"""hybrid-browser-agent: Hybrid DOM Accessibility-Tree + Vision-Fallback browser automation agent."""

__version__ = "1.0.0"

from browser_agent.config import AgentConfig, PolicyMode, ViewportConfig
from browser_agent.safety import RiskLevel, SafetyDecision, SafetyGate, SafetyVerdict

__all__ = [
    "__version__",
    "AgentConfig",
    "PolicyMode",
    "ViewportConfig",
    "RiskLevel",
    "SafetyDecision",
    "SafetyGate",
    "SafetyVerdict",
]
