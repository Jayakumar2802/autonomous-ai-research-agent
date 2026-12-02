"""Live tests against the real Gemini and Tavily APIs.

Deselected by default (they cost API calls). Run them with:  pytest -m integration
They are skipped automatically when the keys are not configured.
"""

from __future__ import annotations

import pytest

from utils.config import load_settings

SETTINGS = load_settings()
needs_keys = pytest.mark.skipif(not SETTINGS.keys_configured, reason="GEMINI_API_KEY and TAVILY_API_KEY are not set")


@pytest.mark.integration
@needs_keys
def test_live_search_returns_sources():
    from tools.web_search import WebSearchTool
    from utils.fault_injection import FaultInjector

    data = WebSearchTool(SETTINGS, FaultInjector()).search("Python programming language")
    assert data["result_count"] >= 1
    assert all(item["url"].startswith("http") for item in data["results"])


@pytest.mark.integration
@needs_keys
def test_live_model_plans_a_goal():
    from agent.llm_client import GeminiClient
    from agent.planner import validate_plan

    plan = validate_plan(GeminiClient(SETTINGS).create_plan("Compare Java Spring Boot and Python Django"))
    assert plan.steps


@pytest.mark.integration
@needs_keys
def test_live_end_to_end_with_induced_failure(tmp_path):
    from agent import build_orchestrator

    settings = SETTINGS.with_overrides(project_root=tmp_path, max_agent_iterations=8)
    events = list(build_orchestrator(settings, demo_failure=True).run("What is the Python programming language? Keep it brief."))
    assert any(e.type == "error" and e.data.get("simulated") for e in events)
    assert any(e.type == "recovery" for e in events)
    assert any(e.type == "report" for e in events)
    assert events[-1].data["status"] in {"completed", "incomplete"}
