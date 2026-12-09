"""Tests for ARIA snapshot parsing, ref extraction, Vision fallback, and live Playwright integration."""

from __future__ import annotations

import asyncio
from pathlib import Path

from browser_agent.api import DEMO_SITE_HTML
from browser_agent.config import AgentConfig
from browser_agent.perception import (
    HybridPerceptionEngine,
    MockVisionProvider,
    find_element_in_aria,
    parse_aria_snapshot,
)
from browser_agent.runner import SimulatedPageAdapter

SAMPLE_ARIA_YAML = """- generic [active] [ref=e1] [box=0,0,1280,800]:
  - heading "Hybrid Agent Sandbox" [level=1] [ref=e2] [box=24,20,420,40]
  - textbox "Search Records" [ref=e3] [box=24,90,320,36]: "prod-api"
  - button "Filter Table" [ref=e4] [box=360,90,140,36]
  - button "Delete Account" [ref=e8] [box=210,280,170,38]
"""


def test_parse_aria_snapshot_extracts_refs_roles_names_and_boxes() -> None:
    elements = parse_aria_snapshot(SAMPLE_ARIA_YAML)
    assert len(elements) == 5

    by_ref = {el.ref: el for el in elements}
    assert by_ref["e2"].role == "heading"
    assert by_ref["e2"].name == "Hybrid Agent Sandbox"
    assert "level=1" in by_ref["e2"].attributes

    assert by_ref["e3"].role == "textbox"
    assert by_ref["e3"].value == "prod-api"
    assert by_ref["e3"].box is not None
    assert by_ref["e3"].box.center == (184.0, 108.0)

    assert by_ref["e8"].role == "button"
    assert by_ref["e8"].name == "Delete Account"


def test_find_element_in_aria_matches_name_and_ref() -> None:
    elements = parse_aria_snapshot(SAMPLE_ARIA_YAML)

    by_name = find_element_in_aria(elements, "Delete Account", preferred_roles=("button",))
    assert by_name is not None
    assert by_name.ref == "e8"

    by_ref = find_element_in_aria(elements, "e4")
    assert by_ref is not None
    assert by_ref.name == "Filter Table"

    missing = find_element_in_aria(elements, "Canvas Export Icon")
    assert missing is None


def test_hybrid_perception_uses_dom_first_and_falls_back_to_vision(
    strict_config: AgentConfig,
) -> None:
    engine = HybridPerceptionEngine(strict_config, vision_provider=MockVisionProvider())
    page = SimulatedPageAdapter()

    async def _run() -> tuple:
        dom_hit = await engine.resolve_target(page, "Filter Table", preferred_roles=("button",), run_id="run_test", step_index=1)
        vision_hit = await engine.resolve_target(page, "Canvas Export Icon", preferred_roles=("button",), run_id="run_test", step_index=2)
        return dom_hit, vision_hit

    dom_hit, vision_hit = asyncio.run(_run())

    assert dom_hit.mode == "DOM"
    assert dom_hit.element is not None
    assert dom_hit.element.ref == "e4"
    assert dom_hit.screenshot_path is None

    assert vision_hit.mode == "VISION"
    assert vision_hit.element is None
    assert vision_hit.coordinates == (260.0, 520.0)
    assert vision_hit.confidence >= 0.9
    assert vision_hit.screenshot_path is not None
    assert Path(vision_hit.screenshot_path).exists()


def test_real_playwright_aria_snapshot_get_by_ref_and_vision_fallback(tmp_path: Path) -> None:
    """Integration test against real Playwright 1.65+ Chromium using aria_snapshot(mode='ai', boxes=True)."""
    from playwright.async_api import async_playwright

    cfg = AgentConfig(
        output_dir=tmp_path / "pw_traces",
        trace_db_path=tmp_path / "pw.db",
        vision_provider="mock",
        save_screenshots=True,
    )
    engine = HybridPerceptionEngine(cfg, vision_provider=MockVisionProvider())

    async def _exercise_chromium() -> tuple:
        async with async_playwright() as pw:
            browser = await pw.chromium.launch(headless=True)
            page = await browser.new_page(viewport={"width": 1280, "height": 800})
            await page.set_content(DEMO_SITE_HTML)

            # 1. DOM ARIA lookup + get_by_ref interaction
            search_res = await engine.resolve_target(page, "Search Records", preferred_roles=("textbox",))
            filter_res = await engine.resolve_target(page, "Filter Table", preferred_roles=("button",))
            assert search_res.mode == "DOM" and search_res.element is not None
            assert filter_res.mode == "DOM" and filter_res.element is not None

            await page.get_by_ref(search_res.element.ref).fill("prod-api")
            await page.get_by_ref(filter_res.element.ref).click()
            banner_text = await page.locator("#status-banner").inner_text()

            # 2. Canvas icon is absent from ARIA tree -> triggers Vision fallback
            vision_res = await engine.resolve_target(
                page,
                "Canvas Export Icon",
                preferred_roles=("button",),
                run_id="pw_int",
                step_index=3,
            )
            await browser.close()
            return banner_text, vision_res

    banner_text, vision_res = asyncio.run(_exercise_chromium())
    assert "prod-api" in banner_text
    assert "1 matching row" in banner_text
    assert vision_res.mode == "VISION"
    assert vision_res.screenshot_path is not None
    assert Path(vision_res.screenshot_path).exists()
