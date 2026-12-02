"""Checks on the Gemini tool declarations. Skipped when google-genai is not installed."""

from __future__ import annotations

import pytest

pytest.importorskip("google.genai")

from agent.llm_client import json_ready, tool_declarations  # noqa: E402
from agent.planner import ALLOWED_TOOLS  # noqa: E402


def test_declared_tools_match_what_the_loop_accepts():
    names = {d.name for d in tool_declarations().function_declarations}
    assert names == {"web_search", "read_webpage", "calculate", "update_plan", "generate_report"}
    assert set(ALLOWED_TOOLS) <= names


def test_every_tool_asks_the_model_for_a_short_reason():
    for declaration in tool_declarations().function_declarations:
        assert "reason" in declaration.parameters_json_schema["required"], declaration.name


def test_payloads_sent_to_the_model_are_size_limited():
    cleaned = json_ready({"text": "x" * 10000, "n": 1, "items": ("a", {"b": None})})
    assert len(cleaned["text"]) == 6000 and cleaned["items"] == ["a", {"b": None}]
