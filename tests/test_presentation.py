"""The UI reducer: orchestrator events in, a displayable run record out."""

from __future__ import annotations

import json

from agent.orchestrator import ModelDecision
from tests.helpers import RecordingPost, ScriptedLLM, call, make_orchestrator, report_args, run_all, search_ok
from utils.fault_injection import FaultInjector
from utils.presentation import apply_event, esc, new_run, plan_rows, report_json_text, tool_failures


def _replay(events):
    run = new_run("goal", 6)
    for event in events:
        apply_event(run, event.type, event.message, event.data)
    return run


def test_run_record_tracks_plan_tools_failure_and_recovery(tmp_path):
    injector = FaultInjector()
    injector.arm_search_timeout()
    llm = ScriptedLLM([call("web_search", query="test query"), call("web_search", query="test query"), ModelDecision("generate_report", report_args())])
    run = _replay(run_all(make_orchestrator(tmp_path, llm, post=RecordingPost(search_ok()), injector=injector)))
    assert run["status"] == "completed" and run["report"] is not None
    tools = [t for t in run["trace"] if t["kind"] == "tool"]
    assert [(t["tool"], t["status"]) for t in tools] == [("web_search", "error"), ("web_search", "ok"), ("generate_report", "ok")]
    assert tools[0]["error"]["simulated"] is True and "retry" in tools[0]["recovery"].lower()
    assert len(tool_failures(run)) == 1
    assert all(row["status"] == "completed" for row in plan_rows(run["plan"]))


def test_errors_without_a_tool_become_notices(tmp_path):
    run = _replay(run_all(make_orchestrator(tmp_path, ScriptedLLM([]), ), "  "))
    assert run["status"] == "failed"
    assert run["trace"][0]["kind"] == "notice"


def test_escaping_blocks_html_from_web_content():
    assert esc('<script>alert("x")</script>') == "&lt;script&gt;alert(&quot;x&quot;)&lt;/script&gt;"


def test_json_download_excludes_duplicate_markdown():
    text = report_json_text({"markdown": "# x", "summary": "s"})
    assert json.loads(text) == {"summary": "s"}
