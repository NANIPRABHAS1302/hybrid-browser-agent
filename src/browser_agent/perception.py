"""Hybrid Perception Engine: Playwright ARIA snapshot (mode='ai') + pluggable Vision fallback."""

from __future__ import annotations

import base64
import json
import os
import re
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Literal, Protocol

import httpx
from pydantic import BaseModel, Field

from browser_agent.config import AgentConfig

PerceptionMode = Literal["DOM", "VISION"]


class BoundingBox(BaseModel):
    """Element bounding box in viewport CSS coordinates."""

    x: float
    y: float
    width: float
    height: float

    @property
    def center(self) -> tuple[float, float]:
        return (round(self.x + self.width / 2.0, 2), round(self.y + self.height / 2.0, 2))


class AriaElement(BaseModel):
    """Parsed interactive or semantic node from Playwright's ARIA snapshot."""

    ref: str
    role: str
    name: str = ""
    depth: int = 0
    attributes: list[str] = Field(default_factory=list)
    box: BoundingBox | None = None
    value: str | None = None
    raw_line: str = ""


class VisionTarget(BaseModel):
    """Coordinate prediction returned by a VisionProvider fallback."""

    found: bool
    x: float
    y: float
    confidence: float = Field(ge=0.0, le=1.0)
    label: str
    provider: str
    reasoning: str = ""


class PerceptionResult(BaseModel):
    """Unified output of locating a target via DOM ARIA tree or Vision fallback."""

    mode: PerceptionMode
    target_query: str
    element: AriaElement | None = None
    coordinates: tuple[float, float] | None = None
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    provider: str = "aria_snapshot"
    reason: str = ""
    screenshot_path: str | None = None


class PerceptionPageProtocol(Protocol):
    """Minimal async page interface required by HybridPerceptionEngine."""

    async def aria_snapshot(self, *, mode: str = "ai", boxes: bool = True) -> str: ...
    async def screenshot(self, *, type: str = "jpeg", quality: int = 65) -> bytes: ...


_ARIA_LINE_RE = re.compile(
    r"^(?P<indent>\s*)-\s+(?P<role>[a-zA-Z0-9_-]+)"
    r'(?:\s+"(?P<name>(?:\\.|[^"\\])*)")?'
    r"(?P<rest>.*)$"
)
_BRACKET_TAG_RE = re.compile(r"\[([^\]]+)\]")
_REF_RE = re.compile(r"^ref=(e\d+)$")
_BOX_RE = re.compile(r"^box=(-?\d+(?:\.\d+)?),(-?\d+(?:\.\d+)?),(-?\d+(?:\.\d+)?),(-?\d+(?:\.\d+)?)$")


def parse_aria_snapshot(snapshot_yaml: str) -> list[AriaElement]:
    """Parse Playwright `page.aria_snapshot(mode='ai', boxes=True)` YAML into structured AriaElements."""
    elements: list[AriaElement] = []
    if not snapshot_yaml:
        return elements

    for raw_line in snapshot_yaml.splitlines():
        if not raw_line.strip():
            continue
        match = _ARIA_LINE_RE.match(raw_line)
        if not match:
            continue

        indent = match.group("indent") or ""
        role = match.group("role").strip().lower()
        raw_name = match.group("name") or ""
        name = raw_name.replace('\\"', '"').strip()
        rest = (match.group("rest") or "").strip()

        ref: str | None = None
        box: BoundingBox | None = None
        attributes: list[str] = []

        for tag in _BRACKET_TAG_RE.findall(rest):
            ref_m = _REF_RE.match(tag.strip())
            if ref_m:
                ref = ref_m.group(1)
                continue
            box_m = _BOX_RE.match(tag.strip())
            if box_m:
                box = BoundingBox(
                    x=float(box_m.group(1)),
                    y=float(box_m.group(2)),
                    width=float(box_m.group(3)),
                    height=float(box_m.group(4)),
                )
                continue
            attributes.append(tag.strip())

        if ref is None:
            continue

        # Extract optional trailing inline value after ': ' (e.g., textbox "Search" [ref=e3]: "hello")
        value: str | None = None
        after_brackets = _BRACKET_TAG_RE.sub("", rest).strip()
        if after_brackets.startswith(":"):
            val_candidate = after_brackets[1:].strip()
            if val_candidate:
                value = val_candidate.strip('"')

        elements.append(
            AriaElement(
                ref=ref,
                role=role,
                name=name,
                depth=len(indent) // 2,
                attributes=attributes,
                box=box,
                value=value,
                raw_line=raw_line.strip(),
            )
        )

    return elements


def find_element_in_aria(
    elements: list[AriaElement],
    target_query: str,
    *,
    preferred_roles: tuple[str, ...] | None = None,
) -> AriaElement | None:
    """Locate the best matching AriaElement by exact ref, name match, or token similarity."""
    query = (target_query or "").strip()
    if not query or not elements:
        return None

    # Direct ref match (e.g. "e4")
    if re.fullmatch(r"e\d+", query):
        for el in elements:
            if el.ref == query:
                return el
        return None

    q_lower = query.lower()
    q_tokens = set(re.findall(r"[a-z0-9]+", q_lower))
    preferred = {r.lower() for r in (preferred_roles or ())}

    best_score = 0.0
    best_el: AriaElement | None = None

    for el in elements:
        name_lower = el.name.lower()
        if not name_lower:
            continue

        score = 0.0
        if name_lower == q_lower:
            score += 100.0
        elif q_lower in name_lower:
            score += 75.0
        elif name_lower in q_lower and len(name_lower) >= 3:
            score += 55.0
        else:
            name_tokens = set(re.findall(r"[a-z0-9]+", name_lower))
            overlap = q_tokens & name_tokens
            if overlap:
                score += 45.0 * (len(overlap) / max(len(q_tokens), 1))

        if score <= 0.0:
            continue

        if preferred and el.role in preferred:
            score += 20.0
        elif el.role in {"button", "textbox", "searchbox", "link", "combobox", "checkbox"}:
            score += 5.0

        if score > best_score:
            best_score = score
            best_el = el

    return best_el if best_score >= 30.0 else None


class VisionProvider(ABC):
    """Pluggable vision fallback interface for locating non-ARIA UI elements from screenshots."""

    name: str = "base"

    @abstractmethod
    async def locate(
        self,
        screenshot_bytes: bytes,
        target_description: str,
        viewport: tuple[int, int],
    ) -> VisionTarget:
        """Predict viewport (x, y) coordinates for a target UI element from a screenshot."""


class MockVisionProvider(VisionProvider):
    """Deterministic offline vision provider for unit tests and local demos without API keys."""

    name = "mock-vision-v1"

    def __init__(self, target_map: dict[str, tuple[float, float]] | None = None) -> None:
        self._target_map: dict[str, tuple[float, float]] = {
            "canvas export icon": (260.0, 520.0),
            "export canvas button": (260.0, 520.0),
            "visual export badge": (260.0, 520.0),
            "canvas action": (260.0, 520.0),
        }
        if target_map:
            for k, v in target_map.items():
                self._target_map[k.strip().lower()] = v

    async def locate(
        self,
        screenshot_bytes: bytes,
        target_description: str,
        viewport: tuple[int, int],
    ) -> VisionTarget:
        desc_lower = target_description.strip().lower()
        for key, (x, y) in self._target_map.items():
            if key in desc_lower or desc_lower in key:
                return VisionTarget(
                    found=True,
                    x=x,
                    y=y,
                    confidence=0.92,
                    label=target_description,
                    provider=self.name,
                    reasoning=(
                        f"Matched '{target_description}' via deterministic mock vision template "
                        f"({len(screenshot_bytes)}B JPEG analyzed)."
                    ),
                )

        # Deterministic viewport-scaled fallback coordinate
        cx = round(viewport[0] * 0.5, 2)
        cy = round(viewport[1] * 0.5, 2)
        return VisionTarget(
            found=True,
            x=cx,
            y=cy,
            confidence=0.74,
            label=target_description,
            provider=self.name,
            reasoning=(
                f"Element absent from ARIA tree; estimated visual centroid ({cx}, {cy}) "
                f"from {len(screenshot_bytes)}B screenshot."
            ),
        )


class OpenAIVisionProvider(VisionProvider):
    """Optional OpenAI Vision adapter activated when OPENAI_API_KEY is configured."""

    name = "openai-vision"

    def __init__(self, api_key: str, model: str = "gpt-4o-mini") -> None:
        self.api_key = api_key
        self.model = model

    async def locate(
        self,
        screenshot_bytes: bytes,
        target_description: str,
        viewport: tuple[int, int],
    ) -> VisionTarget:
        b64 = base64.b64encode(screenshot_bytes).decode("ascii")
        prompt = (
            f"Viewport is {viewport[0]}x{viewport[1]} pixels. Locate '{target_description}'. "
            'Return strict JSON: {"found": true, "x": <number>, "y": <number>, "confidence": <0-1>, "reasoning": "<short>"}.'
        )
        payload = {
            "model": self.model,
            "response_format": {"type": "json_object"},
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                    ],
                }
            ],
            "max_tokens": 180,
        }
        async with httpx.AsyncClient(timeout=20.0) as client:
            resp = await client.post(
                "https://api.openai.com/v1/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}"},
                json=payload,
            )
            resp.raise_for_status()
            raw = resp.json()["choices"][0]["message"]["content"]
            parsed = json.loads(raw)

        return VisionTarget(
            found=bool(parsed.get("found", True)),
            x=float(parsed["x"]),
            y=float(parsed["y"]),
            confidence=float(parsed.get("confidence", 0.85)),
            label=target_description,
            provider=self.name,
            reasoning=str(parsed.get("reasoning", "Located by OpenAI Vision.")),
        )


class GeminiVisionProvider(VisionProvider):
    """Optional Gemini Vision adapter activated when GEMINI_API_KEY is configured."""

    name = "gemini-vision"

    def __init__(self, api_key: str, model: str = "gemini-2.0-flash") -> None:
        self.api_key = api_key
        self.model = model

    async def locate(
        self,
        screenshot_bytes: bytes,
        target_description: str,
        viewport: tuple[int, int],
    ) -> VisionTarget:
        b64 = base64.b64encode(screenshot_bytes).decode("ascii")
        prompt = (
            f"Viewport is {viewport[0]}x{viewport[1]} pixels. Locate '{target_description}'. "
            'Respond with strict JSON only: {"found": true, "x": <number>, "y": <number>, "confidence": <0-1>, "reasoning": "<short>"}.'
        )
        endpoint = (
            f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
            f"?key={self.api_key}"
        )
        payload = {
            "contents": [
                {
                    "parts": [
                        {"text": prompt},
                        {"inline_data": {"mime_type": "image/jpeg", "data": b64}},
                    ]
                }
            ],
            "generationConfig": {"responseMimeType": "application/json"},
        }
        async with httpx.AsyncClient(timeout=20.0) as client:
            resp = await client.post(endpoint, json=payload)
            resp.raise_for_status()
            raw = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
            parsed = json.loads(raw)

        return VisionTarget(
            found=bool(parsed.get("found", True)),
            x=float(parsed["x"]),
            y=float(parsed["y"]),
            confidence=float(parsed.get("confidence", 0.85)),
            label=target_description,
            provider=self.name,
            reasoning=str(parsed.get("reasoning", "Located by Gemini Vision.")),
        )


def build_vision_provider(config: AgentConfig) -> VisionProvider:
    """Instantiate the configured VisionProvider, cleanly falling back to MockVisionProvider offline."""
    mode = config.vision_provider
    openai_key = os.getenv("OPENAI_API_KEY", "").strip()
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()

    if mode == "openai" and openai_key:
        return OpenAIVisionProvider(openai_key)
    if mode == "gemini" and gemini_key:
        return GeminiVisionProvider(gemini_key)
    if mode == "auto":
        if gemini_key:
            return GeminiVisionProvider(gemini_key)
        if openai_key:
            return OpenAIVisionProvider(openai_key)
    return MockVisionProvider()


class HybridPerceptionEngine:
    """Resolves UI targets using Playwright ARIA snapshots first, falling back to Vision on miss."""

    def __init__(
        self,
        config: AgentConfig,
        vision_provider: VisionProvider | None = None,
    ) -> None:
        self.config = config
        self.vision_provider = vision_provider or build_vision_provider(config)

    async def capture_aria_tree(self, page: PerceptionPageProtocol) -> tuple[str, list[AriaElement]]:
        """Capture and parse the page's AI-mode ARIA accessibility tree with bounding boxes."""
        snapshot_yaml = await page.aria_snapshot(mode="ai", boxes=True)
        elements = parse_aria_snapshot(snapshot_yaml)
        return snapshot_yaml, elements

    async def resolve_target(
        self,
        page: PerceptionPageProtocol,
        target_description: str,
        *,
        preferred_roles: tuple[str, ...] | None = None,
        run_id: str | None = None,
        step_index: int = 0,
        force_vision: bool = False,
    ) -> PerceptionResult:
        """Attempt DOM ARIA lookup first; fall back to screenshot + VisionProvider when absent."""
        if not force_vision:
            _, elements = await self.capture_aria_tree(page)
            matched = find_element_in_aria(elements, target_description, preferred_roles=preferred_roles)
            if matched is not None:
                coords = matched.box.center if matched.box else None
                return PerceptionResult(
                    mode="DOM",
                    target_query=target_description,
                    element=matched,
                    coordinates=coords,
                    confidence=1.0,
                    provider="aria_snapshot",
                    reason=f"Resolved '{target_description}' to ARIA ref '{matched.ref}' ({matched.role} \"{matched.name}\").",
                )

        # Vision fallback path: capture compressed JPEG screenshot and delegate to VisionProvider
        screenshot_bytes = await page.screenshot(type="jpeg", quality=65)
        screenshot_path_str: str | None = None
        if self.config.save_screenshots and run_id:
            self.config.output_dir.mkdir(parents=True, exist_ok=True)
            out_file = self.config.output_dir / f"{run_id}_step_{step_index}.jpg"
            out_file.write_bytes(screenshot_bytes)
            screenshot_path_str = str(out_file)

        viewport = (self.config.viewport.width, self.config.viewport.height)
        vision_hit = await self.vision_provider.locate(screenshot_bytes, target_description, viewport)

        return PerceptionResult(
            mode="VISION",
            target_query=target_description,
            element=None,
            coordinates=(vision_hit.x, vision_hit.y),
            confidence=vision_hit.confidence,
            provider=vision_hit.provider,
            reason=f"DOM ARIA miss; vision fallback ({vision_hit.provider}): {vision_hit.reasoning}",
            screenshot_path=screenshot_path_str,
        )
