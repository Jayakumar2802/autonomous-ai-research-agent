"""Unit tests for the four tools and their helpers. All HTTP is mocked."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import requests

from tests.helpers import (
    TEST_TAVILY_KEY,
    FakeResponse,
    RecordingGet,
    RecordingPost,
    make_settings,
    report_args,
    search_ok,
)
from tools.calculator import calculate
from tools.report_tool import build_trace_report, generate_report, render_markdown
from tools.web_search import WebSearchTool
from tools.webpage_reader import WebpageReader
from utils.error_handler import ErrorType, ToolError
from utils.fault_injection import FaultInjector
from utils.logger import redact


def _error_type(func, *args) -> ErrorType:
    with pytest.raises(ToolError) as info:
        func(*args)
    return info.value.error_type


# ----------------------------------------------------------------- calculator


def test_calculator_is_accurate():
    cases = {
        "2 + 3 * 4": 14,
        "(2 + 3) * 4": 20,
        "10 / 4": 2.5,
        "2 ** 10": 1024,
        "17 % 5": 2,
        "17 // 5": 3,
        "-5 + 2": -3,
        "6 / 3": 2,
        "1500000 * 0.15": 225000,
    }
    for expression, expected in cases.items():
        assert calculate(expression)["result"] == expected, expression


def test_calculator_rejects_unsafe_input():
    unsafe = [
        "__import__('os').system('echo hi')",
        "open('x')",
        "abs(-1)",
        "a + 1",
        "'a' * 3",
        "True + 1",
        "(1).__class__",
        "[1, 2]",
        "lambda: 1",
    ]
    for expression in unsafe:
        assert _error_type(calculate, expression) == ErrorType.INVALID_INPUT, expression


def test_calculator_validates_limits():
    assert _error_type(calculate, "") == ErrorType.INVALID_INPUT
    assert _error_type(calculate, "   ") == ErrorType.INVALID_INPUT
    assert _error_type(calculate, "1 / 0") == ErrorType.INVALID_INPUT
    assert _error_type(calculate, "2 ** 1000") == ErrorType.INVALID_INPUT
    assert _error_type(calculate, "1+" * 150 + "1") == ErrorType.INVALID_INPUT
    assert _error_type(calculate, "2 +") == ErrorType.INVALID_INPUT
    assert _error_type(calculate, None) == ErrorType.INVALID_INPUT


# ----------------------------------------------------------------- web search


def _search(post, **settings):
    tool = WebSearchTool(make_settings(Path("."), **settings), FaultInjector(), http_post=post)
    return tool


def test_search_returns_titles_urls_and_snippets():
    post = RecordingPost(search_ok())
    data = _search(post).search("  ai   news ")
    assert data["query"] == "ai news"
    assert data["result_count"] == 2
    first = data["results"][0]
    assert set(first) == {"title", "url", "snippet"}
    assert first["url"].startswith("https://")
    sent = post.calls[0]
    assert sent["timeout"] > 0
    assert sent["json"]["max_results"] == 5


def test_search_never_returns_the_api_key():
    data = _search(RecordingPost(search_ok())).search("query")
    assert TEST_TAVILY_KEY not in json.dumps(data)


def test_search_validates_input():
    tool = _search(RecordingPost(search_ok()))
    assert _error_type(tool.search, "") == ErrorType.INVALID_INPUT
    assert _error_type(tool.search, "x") == ErrorType.INVALID_INPUT
    assert _error_type(tool.search, "q" * 401) == ErrorType.INVALID_INPUT
    assert _error_type(tool.search, "valid query", 0) == ErrorType.INVALID_INPUT
    assert _error_type(tool.search, "valid query", 6) == ErrorType.INVALID_INPUT
    assert _error_type(tool.search, "valid query", "many") == ErrorType.INVALID_INPUT


def test_search_maps_network_failures():
    assert _error_type(_search(RecordingPost(requests.Timeout())).search, "query") == ErrorType.TIMEOUT
    assert _error_type(_search(RecordingPost(requests.ConnectionError())).search, "query") == ErrorType.NETWORK


def test_search_maps_http_and_payload_failures():
    cases = {
        401: (ErrorType.API_ERROR, False),
        429: (ErrorType.API_ERROR, True),
        500: (ErrorType.HTTP_ERROR, True),
        400: (ErrorType.HTTP_ERROR, False),
    }
    for status, (expected, recoverable) in cases.items():
        with pytest.raises(ToolError) as info:
            _search(RecordingPost(FakeResponse(status_code=status))).search("query")
        assert info.value.error_type == expected
        assert info.value.recoverable is recoverable
    assert _error_type(_search(RecordingPost(FakeResponse(json_body=None))).search, "query") == ErrorType.API_ERROR


def test_search_empty_results_is_an_error_not_a_fake_success():
    for body in ({"results": []}, {}, {"results": [{"title": "no url", "content": "x"}]}):
        assert _error_type(_search(RecordingPost(FakeResponse(json_body=body))).search, "query") == ErrorType.EMPTY_RESULTS


def test_search_without_key_fails_cleanly():
    tool = _search(RecordingPost(search_ok()), tavily_api_key="")
    assert _error_type(tool.search, "query") == ErrorType.API_ERROR


# ----------------------------------------------------------------- webpage reader


def _reader(get, **settings):
    return WebpageReader(make_settings(Path("."), **settings), http_get=get)


def _page(html: str, status: int = 200, content_type: str = "text/html", url: str = "https://example.com/p"):
    return FakeResponse(status_code=status, text=html, url=url, content_type=content_type)


def test_reader_extracts_visible_text_and_url():
    html = "<html><head><title>My Title</title><script>evil()</script><style>x{}</style></head><body><p>Hello</p> <p>world</p></body></html>"
    data = _reader(RecordingGet(_page(html))).read("https://example.com/p")
    assert data["title"] == "My Title"
    assert data["text"] == "My Title Hello world"
    assert "evil" not in data["text"]
    assert data["url"] == "https://example.com/p"


def test_reader_rejects_invalid_urls():
    reader = _reader(RecordingGet(_page("<p>x</p>")))
    for bad in ("", "   ", "not a url", "ftp://example.com/file", "file:///etc/passwd", "javascript:alert(1)", "//example.com"):
        assert _error_type(reader.read, bad) == ErrorType.INVALID_INPUT, bad


def test_reader_blocks_local_and_private_hosts():
    get = RecordingGet(_page("<p>secret</p>"))
    reader = _reader(get)
    for bad in ("http://localhost:8000", "http://127.0.0.1/", "http://192.168.1.5/admin", "http://10.0.0.1", "http://169.254.169.254/latest", "http://[::1]/", "http://printer.local/"):
        assert _error_type(reader.read, bad) == ErrorType.INVALID_INPUT, bad
    assert get.calls == []  # no request was ever made


def test_reader_handles_timeouts_and_network_errors():
    assert _error_type(_reader(RecordingGet(requests.Timeout())).read, "https://example.com") == ErrorType.TIMEOUT
    assert _error_type(_reader(RecordingGet(requests.ConnectionError())).read, "https://example.com") == ErrorType.NETWORK


def test_reader_handles_inaccessible_pages():
    with pytest.raises(ToolError) as info:
        _reader(RecordingGet(_page("nope", status=404))).read("https://example.com/missing")
    assert info.value.error_type == ErrorType.HTTP_ERROR
    assert info.value.recoverable is False
    with pytest.raises(ToolError) as info:
        _reader(RecordingGet(_page("down", status=503))).read("https://example.com/")
    assert info.value.recoverable is True


def test_reader_empty_page_is_an_error():
    assert _error_type(_reader(RecordingGet(_page("<html><script>x</script></html>"))).read, "https://example.com") == ErrorType.EMPTY_RESULTS


def test_reader_truncates_and_flags_long_pages():
    data = _reader(RecordingGet(_page("<p>" + "word " * 5000 + "</p>")), max_page_chars=500).read("https://example.com")
    assert len(data["text"]) == 500
    assert data["truncated"] is True


def test_reader_accepts_plain_text_content():
    data = _reader(RecordingGet(_page("plain   text body", content_type="text/plain"))).read("https://example.com/a.txt")
    assert data["text"] == "plain text body"


# ----------------------------------------------------------------- report tool


def test_report_has_every_required_section_and_both_files(tmp_path):
    report = generate_report(report_args(), tmp_path, seen_urls={"https://example.com/a"})
    markdown = report["markdown"]
    for heading in (
        "## Summary", "## Main findings", "## Detailed analysis", "## Important observations",
        "## Source references", "## Tools used", "## Tasks completed",
        "## Failed or incomplete tasks", "## Limitations", "## Final conclusion",
    ):
        assert heading in markdown, heading
    assert "# Test objective" in markdown
    assert Path(report["markdown_path"]).exists()
    assert Path(report["markdown_path"]).parent == tmp_path
    saved = json.loads(open(report["json_path"], encoding="utf-8").read())
    assert saved["research_objective"] == "Test objective"
    assert "markdown" not in saved
    assert saved["source_references"] == [{"title": "Result A", "url": "https://example.com/a"}]


def test_report_separates_unverified_sources(tmp_path):
    args = report_args(source_references=[
        {"title": "Real", "url": "https://example.com/a/"},
        {"title": "Invented", "url": "https://made-up.example/paper"},
    ])
    report = generate_report(args, tmp_path, seen_urls={"https://example.com/a"})
    assert [item["url"] for item in report["source_references"]] == ["https://example.com/a/"]
    assert [item["url"] for item in report["unverified_references"]] == ["https://made-up.example/paper"]
    assert any("not present in tool results" in item for item in report["limitations"])


def test_report_merges_tracked_tools_and_failures(tmp_path):
    report = generate_report(
        report_args(tools_used=[]), tmp_path, seen_urls=set(),
        tracked_tools=["web_search", "read_webpage"], tracked_failures=["web_search: timed out"],
    )
    assert report["tools_used"] == ["web_search", "read_webpage", "generate_report"]
    assert "web_search: timed out" in report["failed_or_incomplete_tasks"]


def test_report_validation_rejects_bad_payloads(tmp_path):
    for bad in (None, "text", []):
        with pytest.raises(ToolError):
            generate_report(bad, tmp_path)
    for missing in ("research_objective", "summary", "detailed_analysis", "final_conclusion"):
        with pytest.raises(ToolError):
            generate_report(report_args(**{missing: ""}), tmp_path)
    with pytest.raises(ToolError):
        generate_report(report_args(main_findings=[]), tmp_path)


def test_report_may_be_empty_of_findings_only_if_failures_are_listed(tmp_path):
    report = generate_report(report_args(main_findings=[], failed_or_incomplete_tasks=["search failed"]), tmp_path)
    assert "search failed" in report["markdown"]


def test_trace_report_does_not_invent_findings(tmp_path):
    raw = build_trace_report("goal", "stopped early", [], [], ["web_search: timed out"], [], set())
    assert raw["main_findings"] == ["No verified findings were produced before the run stopped."]
    report = generate_report(raw, tmp_path)
    assert "web_search: timed out" in render_markdown(report)


# ----------------------------------------------------------------- logger and fault injector


def test_redact_removes_keys_from_nested_data():
    secret = "my-custom-secret-value"
    data = {"a": f"key={secret}", "b": ["Bearer abc.def-123", {"c": "AIzaSyABCDEFGHIJKLMNOPQRSTUV"}], "d": "tvly-abcdefgh12345"}
    cleaned = json.dumps(redact(data, [secret]))
    for leaked in (secret, "abc.def-123", "AIzaSyABCDEFGHIJKLMNOPQRSTUV", "tvly-abcdefgh12345"):
        assert leaked not in cleaned


def test_fault_injector_fires_exactly_once():
    injector = FaultInjector()
    injector.check_search()  # disarmed: no effect
    injector.arm_search_timeout()
    with pytest.raises(ToolError) as info:
        injector.check_search()
    assert info.value.error_type == ErrorType.TIMEOUT
    assert info.value.simulated is True
    injector.check_search()  # latch released: passes
