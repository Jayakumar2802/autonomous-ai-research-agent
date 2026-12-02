"""Failure detection, retry and recovery. Mocked HTTP, scripted model.

The scripted model plays the part the real LLM plays: it reads the error payload
it was given and chooses the next action. These tests prove the loop delivers the
error, enforces retry limits, and reports failures honestly. They do not prove the
real Gemini model makes good choices; the live integration test covers that.
"""

from __future__ import annotations

from agent.orchestrator import ModelDecision
from tests.helpers import (
    FakeResponse,
    RecordingGet,
    RecordingPost,
    ScriptedLLM,
    call,
    final_status,
    make_orchestrator,
    report_args,
    run_all,
    search_ok,
    timeout,
)
from utils.fault_injection import FaultInjector


def _types(events, kind):
    return [e for e in events if e.type == kind]


def test_induced_failure_demo_detects_retries_and_recovers(tmp_path):
    injector = FaultInjector()
    injector.arm_search_timeout()
    post = RecordingPost(search_ok())
    llm = ScriptedLLM([
        call("web_search", query="ai news", step_id=1),   # fails: simulated timeout
        call("web_search", query="ai news", step_id=1),   # model chooses to retry
        ModelDecision("generate_report", report_args()),
    ])
    events = run_all(make_orchestrator(tmp_path, llm, post=post, injector=injector))

    # 1. detected and typed
    error = _types(events, "error")[0]
    assert error.data["error_type"] == "timeout" and error.data["simulated"] is True
    # 2. the model received it, with a retry budget
    first = llm.observations[0][1]
    assert first["status"] == "error" and first["error_type"] == "timeout"
    assert first["simulated"] is True and first["retries_remaining"] == 1 and first["attempt"] == 1
    # 3. recovery announced, then the retry really succeeded
    assert _types(events, "recovery")[0].data["retries_remaining"] == 1
    assert len(_types(events, "tool_result")) == 2  # search + report
    assert llm.observations[1][1]["status"] == "ok"
    # 4. the simulated fault sent no request; only the retry hit the (mocked) API
    assert len(post.calls) == 1
    assert injector.fired and not injector.armed
    # 5. run completes and the report admits the failure
    assert final_status(events) == "completed"
    report = _types(events, "report")[0].data["report"]
    assert any("Simulated web-search timeout" in item for item in report["failed_or_incomplete_tasks"])


def test_real_http_timeout_is_recovered_by_retry(tmp_path):
    post = RecordingPost(timeout(), search_ok())
    llm = ScriptedLLM([call("web_search", query="test query"), call("web_search", query="test query"), ModelDecision("generate_report", report_args())])
    events = run_all(make_orchestrator(tmp_path, llm, post=post))
    assert llm.errors_seen()[0]["error_type"] == "timeout"
    assert llm.errors_seen()[0]["simulated"] is False
    assert len(post.calls) == 2
    assert final_status(events) == "completed"


def test_network_failure_is_typed(tmp_path):
    import requests
    post = RecordingPost(requests.ConnectionError("dns"), search_ok())
    llm = ScriptedLLM([call("web_search", query="test query"), call("web_search", query="test query"), ModelDecision("generate_report", report_args())])
    run_all(make_orchestrator(tmp_path, llm, post=post))
    assert llm.errors_seen()[0]["error_type"] == "network"


def test_retry_limit_is_enforced_and_model_must_change_course(tmp_path):
    post = RecordingPost(timeout())  # always times out
    llm = ScriptedLLM([
        call("web_search", query="test query"),
        call("web_search", query="test query"),
        call("web_search", query="test query"),   # third try must be blocked without a request
        ModelDecision("generate_report", report_args(main_findings=[], failed_or_incomplete_tasks=["Search was unavailable."])),
    ])
    events = run_all(make_orchestrator(tmp_path, llm, post=post, max_tool_retries=2))
    assert len(post.calls) == 2
    assert llm.errors_seen()[-1]["retries_remaining"] == 0
    assert "Retry limit reached" in llm.errors_seen()[-1]["message"]
    assert final_status(events) == "completed"
    report = _types(events, "report")[0].data["report"]
    assert "Search was unavailable." in report["failed_or_incomplete_tasks"]
    assert report["main_findings"] == []  # no fabricated findings


def test_zero_retries_blocks_immediately(tmp_path):
    post = RecordingPost(timeout())
    llm = ScriptedLLM([call("web_search", query="test query"), call("web_search", query="test query"),
                       ModelDecision("generate_report", report_args(main_findings=[], failed_or_incomplete_tasks=["x"]))])
    run_all(make_orchestrator(tmp_path, llm, post=post, max_tool_retries=0))
    assert len(post.calls) == 1


def test_empty_search_results_let_the_model_rephrase(tmp_path):
    post = RecordingPost(FakeResponse(json_body={"results": []}), search_ok())
    llm = ScriptedLLM([call("web_search", query="zzzz"), call("web_search", query="broader query"),
                       ModelDecision("generate_report", report_args())])
    events = run_all(make_orchestrator(tmp_path, llm, post=post))
    assert llm.errors_seen()[0]["error_type"] == "empty_results"
    assert [c["json"]["query"] for c in post.calls] == ["zzzz", "broader query"]
    assert final_status(events) == "completed"


def test_inaccessible_page_leads_to_another_tool(tmp_path):
    get = RecordingGet(FakeResponse(status_code=404, text="gone", url="https://example.com/dead"))
    llm = ScriptedLLM([call("web_search", query="test query"), call("read_webpage", url="https://example.com/dead"),
                       call("web_search", query="alternative source"), ModelDecision("generate_report", report_args())])
    events = run_all(make_orchestrator(tmp_path, llm, get=get, post=RecordingPost(search_ok())))
    err = llm.errors_seen()[0]
    assert err["error_type"] == "http_error" and err["recoverable"] is False and err["tool"] == "read_webpage"
    assert final_status(events) == "completed"
    report = _types(events, "report")[0].data["report"]
    assert any("read_webpage" in item for item in report["failed_or_incomplete_tasks"])


def test_invalid_url_is_reported_back_without_a_request(tmp_path):
    get = RecordingGet(FakeResponse(text="x"))
    llm = ScriptedLLM([call("read_webpage", url="ftp://bad"), ModelDecision("generate_report", report_args(main_findings=[], failed_or_incomplete_tasks=["bad url"]))])
    run_all(make_orchestrator(tmp_path, llm, get=get))
    assert llm.errors_seen()[0]["error_type"] == "invalid_input"
    assert get.calls == []


def test_rejected_api_key_is_not_retried_blindly(tmp_path):
    post = RecordingPost(FakeResponse(status_code=401))
    llm = ScriptedLLM([call("web_search", query="test query"), ModelDecision("generate_report", report_args(main_findings=[], failed_or_incomplete_tasks=["Tavily key rejected"]))])
    run_all(make_orchestrator(tmp_path, llm, post=post))
    err = llm.errors_seen()[0]
    assert err["error_type"] == "api_error" and err["recoverable"] is False


def test_unexpected_tool_exception_is_contained_and_not_leaked(tmp_path):
    def boom(*args, **kwargs):
        raise RuntimeError("secret internal detail /home/user/.env")
    llm = ScriptedLLM([call("web_search", query="test query"), ModelDecision("generate_report", report_args(main_findings=[], failed_or_incomplete_tasks=["x"]))])
    events = run_all(make_orchestrator(tmp_path, llm, post=boom))
    err = llm.errors_seen()[0]
    assert err["error_type"] == "api_error"
    assert "secret internal detail" not in str(err)
    assert final_status(events) == "completed"


def test_unrecovered_failure_is_reported_never_faked(tmp_path):
    """Search keeps failing and the model never reports: the trace report must say so."""
    post = RecordingPost(timeout())
    llm = ScriptedLLM([call("web_search", query="test query")], final=None)
    events = run_all(make_orchestrator(tmp_path, llm, post=post, max_agent_iterations=3, max_tool_retries=2))
    assert final_status(events) == "incomplete"
    report = _types(events, "report")[0].data["report"]
    assert report["main_findings"] == ["No verified findings were produced before the run stopped."]
    assert len(report["failed_or_incomplete_tasks"]) >= 2
    assert report["source_references"] == []


def test_demo_mode_is_off_by_default(tmp_path):
    post = RecordingPost(search_ok())
    llm = ScriptedLLM([call("web_search", query="test query"), ModelDecision("generate_report", report_args())])
    events = run_all(make_orchestrator(tmp_path, llm, post=post))
    assert not _types(events, "error")
    assert len(post.calls) == 1
