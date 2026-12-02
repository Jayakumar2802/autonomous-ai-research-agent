"""Tests for goal/plan/LLM-output validation and the agent loop. The LLM is scripted."""

from __future__ import annotations

import pytest

from agent.orchestrator import ModelDecision
from agent.planner import parse_model_json, validate_goal, validate_plan
from tests.helpers import (
    RecordingPost,
    ScriptedLLM,
    call,
    final_status,
    kinds,
    make_orchestrator,
    report_args,
    run_all,
    sample_plan,
    search_ok,
)
from utils.error_handler import ErrorType, ToolError


# ----------------------------------------------------------------- goal validation


def test_goal_validation():
    assert validate_goal("  Compare A and B  ") == "Compare A and B"
    for bad in ("", "   ", None, 42):
        with pytest.raises(ToolError) as info:
            validate_goal(bad)  # type: ignore[arg-type]
        assert info.value.error_type == ErrorType.INVALID_INPUT
    with pytest.raises(ToolError):
        validate_goal("x" * 4001)


def test_invalid_goal_never_reaches_the_model(tmp_path):
    llm = ScriptedLLM([])
    events = run_all(make_orchestrator(tmp_path, llm), "   ")
    assert kinds(events) == ["error", "finished"]
    assert final_status(events) == "failed"
    assert llm.plan_calls == 0 and llm.next_action_calls == 0


# ----------------------------------------------------------------- LLM response validation


def test_model_json_parsing():
    assert parse_model_json('{"a": 1}') == {"a": 1}
    assert parse_model_json('```json\n{"a": 1}\n```') == {"a": 1}
    for bad in ("", "   ", "not json", "[1, 2]", '"text"', None):
        with pytest.raises(ToolError) as info:
            parse_model_json(bad)  # type: ignore[arg-type]
        assert info.value.error_type == ErrorType.VALIDATION


def test_plan_validation_accepts_a_good_plan():
    plan = validate_plan(sample_plan())
    assert plan.objective == "Test objective"
    assert [step.id for step in plan.steps] == [1, 2]
    assert plan.current_step().id == 1


def test_plan_validation_rejects_bad_plans():
    broken = []
    broken.append("not a dict")
    broken.append({**sample_plan(), "objective": ""})
    broken.append({**sample_plan(), "information_needed": []})
    broken.append({**sample_plan(), "steps": []})
    broken.append({**sample_plan(), "steps": ["str"]})
    broken.append({**sample_plan(), "steps": [{"id": 1, "description": "d", "candidate_tools": ["web_search"], "reason": ""}]})
    broken.append({**sample_plan(), "steps": [{"id": 1, "description": "d", "candidate_tools": ["rm_rf"], "reason": "r"}]})
    broken.append({**sample_plan(), "steps": [{"id": "x", "description": "d", "candidate_tools": ["web_search"], "reason": "r"}]})
    for payload in broken:
        with pytest.raises(ToolError) as info:
            validate_plan(payload)
        assert info.value.error_type == ErrorType.VALIDATION


def test_planning_failure_is_reported_honestly(tmp_path):
    llm = ScriptedLLM([], plan=ToolError(ErrorType.LLM_FAILURE, "model down", "llm", recoverable=False))
    events = run_all(make_orchestrator(tmp_path, llm))
    assert final_status(events) == "failed"
    report = [e for e in events if e.type == "report"][0].data["report"]
    assert "Planning failed" in report["summary"]
    assert report["main_findings"] == ["No verified findings were produced before the run stopped."]


def test_malformed_model_plan_is_rejected(tmp_path):
    llm = ScriptedLLM([], plan={"objective": "x"})
    events = run_all(make_orchestrator(tmp_path, llm))
    assert final_status(events) == "failed"
    assert llm.next_action_calls == 0


# ----------------------------------------------------------------- the loop


def test_happy_path_uses_only_the_tools_the_model_chose(tmp_path):
    llm = ScriptedLLM([call("web_search", query="ai news", step_id=1), ModelDecision("generate_report", report_args())])
    events = run_all(make_orchestrator(tmp_path, llm))
    assert kinds(events)[:3] == ["status", "plan", "step"]
    assert final_status(events) == "completed"
    report = [e for e in events if e.type == "report"][0].data["report"]
    assert report["tools_used"] == ["web_search", "generate_report"]
    assert "calculate" not in report["tools_used"] and "read_webpage" not in report["tools_used"]
    starts = [e.data["tool"] for e in events if e.type == "tool_start"]
    assert starts == ["web_search", "generate_report"]


def test_results_are_returned_to_the_model(tmp_path):
    llm = ScriptedLLM([call("web_search", query="ai news"), ModelDecision("generate_report", report_args())])
    run_all(make_orchestrator(tmp_path, llm))
    name, payload = llm.observations[0]
    assert name == "web_search" and payload["status"] == "ok"
    assert payload["data"]["results"][0]["url"] == "https://example.com/a"


def test_multiple_tools_in_one_run(tmp_path):
    llm = ScriptedLLM([
        call("web_search", query="gdp of x"),
        call("read_webpage", url="https://example.com/a"),
        call("calculate", expression="2 * 21"),
        ModelDecision("generate_report", report_args(source_references=[
            {"title": "A", "url": "https://example.com/a"}])),
    ])
    events = run_all(make_orchestrator(tmp_path, llm))
    report = [e for e in events if e.type == "report"][0].data["report"]
    assert report["tools_used"] == ["web_search", "read_webpage", "calculate", "generate_report"]
    assert [e.message for e in events if e.type == "tool_result"][2] == "2 * 21 = 42"
    assert report["unverified_references"] == []


def test_iteration_limit_is_enforced_and_a_partial_report_is_written(tmp_path):
    llm = ScriptedLLM([call("web_search", query="again")], final=ModelDecision("generate_report", report_args()))
    events = run_all(make_orchestrator(tmp_path, llm, max_agent_iterations=3))
    assert llm.next_action_calls == 3
    assert len([e for e in events if e.type == "step"]) == 3
    assert final_status(events) == "incomplete"
    assert any("Iteration limit" in e.message for e in events if e.type == "status")
    assert any(e.type == "report" for e in events)


def test_iteration_limit_without_a_model_report_falls_back_to_trace(tmp_path):
    llm = ScriptedLLM([call("web_search", query="again")], final=None)
    events = run_all(make_orchestrator(tmp_path, llm, max_agent_iterations=2))
    assert final_status(events) == "incomplete"
    report = [e for e in events if e.type == "report"][0].data["report"]
    assert "assembled from the execution trace" in report["important_observations"][0]
    assert all(f.startswith("Search returned") for f in report["main_findings"])


def test_model_that_never_picks_a_tool_is_stopped(tmp_path):
    llm = ScriptedLLM([ModelDecision(None, {}, "thinking out loud")])
    events = run_all(make_orchestrator(tmp_path, llm))
    assert final_status(events) == "incomplete"
    assert len(llm.messages) == 1  # one nudge, then it stops
    assert llm.next_action_calls == 2


def test_unknown_tool_is_rejected_and_fed_back(tmp_path):
    llm = ScriptedLLM([call("delete_files", path="/"), ModelDecision("generate_report", report_args())])
    events = run_all(make_orchestrator(tmp_path, llm))
    assert final_status(events) == "completed"
    assert llm.errors_seen()[0]["error_type"] == "validation"
    assert [e.data["tool"] for e in events if e.type == "tool_start"] == ["generate_report"]


def test_llm_failure_mid_run_ends_honestly(tmp_path):
    failure = ToolError(ErrorType.LLM_FAILURE, "The language model request failed.", "llm", recoverable=False)
    llm = ScriptedLLM([call("web_search", query="test query"), failure])
    events = run_all(make_orchestrator(tmp_path, llm))
    assert final_status(events) == "failed"
    report = [e for e in events if e.type == "report"][0].data["report"]
    assert "language model" in report["summary"]
    assert report["tools_used"] == ["web_search", "generate_report"]


def test_plan_revision_keeps_completed_steps(tmp_path):
    revised_steps = [
        {"id": 1, "description": "Search the web", "candidate_tools": ["web_search"], "reason": "Need current facts."},
        {"id": 3, "description": "Read the best source", "candidate_tools": ["read_webpage"], "reason": "Snippets were thin."},
    ]
    llm = ScriptedLLM([
        call("web_search", query="test query", step_id=1),
        call("update_plan", steps=revised_steps),
        ModelDecision("generate_report", report_args()),
    ])
    events = run_all(make_orchestrator(tmp_path, llm))
    plans = [e for e in events if e.type == "plan"]
    assert len(plans) == 2 and plans[1].data["reason"] == "Test reason."
    statuses = {s["id"]: s["status"] for s in plans[1].data["plan"]["steps"]}
    assert statuses[1] == "completed" and statuses[3] == "pending"


def test_invalid_plan_revision_is_rejected(tmp_path):
    llm = ScriptedLLM([call("update_plan", steps=[]), ModelDecision("generate_report", report_args())])
    events = run_all(make_orchestrator(tmp_path, llm))
    assert llm.errors_seen()[0]["error_type"] == "validation"
    assert final_status(events) == "completed"


def test_invalid_tool_input_goes_back_to_the_model(tmp_path):
    llm = ScriptedLLM([call("calculate", expression="__import__('os')"), call("calculate", expression="2+2"),
                       ModelDecision("generate_report", report_args())])
    events = run_all(make_orchestrator(tmp_path, llm))
    assert llm.errors_seen()[0]["error_type"] == "invalid_input"
    assert final_status(events) == "completed"


def test_invented_citations_are_flagged_in_the_final_report(tmp_path):
    llm = ScriptedLLM([call("web_search", query="test query"), ModelDecision("generate_report", report_args(
        source_references=[{"title": "Fake", "url": "https://fake.example/x"}]))])
    events = run_all(make_orchestrator(tmp_path, llm, post=RecordingPost(search_ok())))
    report = [e for e in events if e.type == "report"][0].data["report"]
    assert report["source_references"] == []
    assert report["unverified_references"][0]["url"] == "https://fake.example/x"


def test_logs_contain_no_secrets(tmp_path):
    from tests.helpers import TEST_GEMINI_KEY, TEST_TAVILY_KEY
    llm = ScriptedLLM([call("web_search", query=f"leak {TEST_TAVILY_KEY}"), ModelDecision("generate_report", report_args())])
    orchestrator = make_orchestrator(tmp_path, llm)
    run_all(orchestrator)
    log = orchestrator.logger.path.read_text(encoding="utf-8")
    assert TEST_GEMINI_KEY not in log and TEST_TAVILY_KEY not in log
    assert "[REDACTED]" in log and "tool_selected" in log and "plan" in log
