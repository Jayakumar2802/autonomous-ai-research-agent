"""Shared test doubles. Nothing here touches the network.

ScriptedLLM replaces Gemini so the loop, limits and recovery logic can be tested
deterministically. It is used only in unit tests, never in the real application.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import requests

from agent.executor import Executor
from agent.orchestrator import AgentEvent, ModelDecision, ResearchOrchestrator
from tools.web_search import WebSearchTool
from tools.webpage_reader import WebpageReader
from utils.config import Settings
from utils.error_handler import ToolError
from utils.fault_injection import FaultInjector
from utils.logger import ExecutionLogger

TEST_GEMINI_KEY = "AIzaTESTKEY0123456789abcdefghij"
TEST_TAVILY_KEY = "tvly-TESTKEY-0123456789"


class FakeResponse:
    """Just enough of requests.Response for the tools."""

    def __init__(self, status_code: int = 200, json_body: Any = None, text: str = "", url: str = "", content_type: str = "text/html"):
        self.status_code = status_code
        self._json = json_body
        self.text = text
        self.url = url
        self.headers = {"Content-Type": content_type}

    def json(self) -> Any:
        if self._json is None:
            raise ValueError("no json")
        return self._json


def search_ok(query_hint: str = "x") -> FakeResponse:
    return FakeResponse(
        json_body={
            "results": [
                {"title": f"Result A {query_hint}", "url": "https://example.com/a", "content": "Snippet A"},
                {"title": f"Result B {query_hint}", "url": "https://example.org/b/", "content": "Snippet B"},
            ]
        }
    )


class RecordingPost:
    """Fake requests.post that replays queued responses or exceptions."""

    def __init__(self, *queue: Any) -> None:
        self.queue = list(queue)
        self.calls: list[dict[str, Any]] = []

    def __call__(self, url: str, **kwargs: Any) -> FakeResponse:
        self.calls.append({"url": url, **kwargs})
        item = self.queue.pop(0) if len(self.queue) > 1 else self.queue[0]
        if isinstance(item, Exception):
            raise item
        return item


class RecordingGet(RecordingPost):
    pass


class ScriptedLLM:
    """Plays a fixed list of ModelDecision objects and records what it was told."""

    def __init__(self, decisions: list[ModelDecision | ToolError], plan: dict[str, Any] | None = None, final: ModelDecision | None = None):
        self.decisions = list(decisions)
        self.plan = plan if plan is not None else sample_plan()
        self.final = final
        self.observations: list[tuple[str, dict[str, Any]]] = []
        self.messages: list[str] = []
        self.next_action_calls = 0
        self.plan_calls = 0

    def create_plan(self, goal: str) -> dict[str, Any]:
        self.plan_calls += 1
        if isinstance(self.plan, ToolError):
            raise self.plan
        return self.plan

    def begin(self, goal: str, plan: dict[str, Any]) -> None:
        self.began = True

    def next_action(self) -> ModelDecision:
        self.next_action_calls += 1
        if not self.decisions:
            return ModelDecision(None, {}, "")
        item = self.decisions.pop(0) if len(self.decisions) > 1 else self.decisions[0]
        if isinstance(item, ToolError):
            raise item
        return item

    def observe_tool(self, name: str, payload: dict[str, Any]) -> None:
        self.observations.append((name, payload))

    def observe_message(self, text: str) -> None:
        self.messages.append(text)

    def request_final_report(self, note: str) -> ModelDecision:
        self.messages.append(note)
        if self.final is None:
            return ModelDecision(None, {}, "")
        return self.final

    def errors_seen(self) -> list[dict[str, Any]]:
        return [payload for _, payload in self.observations if payload.get("status") == "error"]


def sample_plan() -> dict[str, Any]:
    return {
        "objective": "Test objective",
        "information_needed": ["facts"],
        "steps": [
            {"id": 1, "description": "Search the web", "candidate_tools": ["web_search"], "reason": "Need current facts."},
            {"id": 2, "description": "Write the report", "candidate_tools": ["generate_report"], "reason": "Deliver results."},
        ],
    }


def call(name: str, **arguments: Any) -> ModelDecision:
    arguments.setdefault("reason", "Test reason.")
    return ModelDecision(name, arguments)


def report_args(**overrides: Any) -> dict[str, Any]:
    body = {
        "research_objective": "Test objective",
        "summary": "A short summary.",
        "main_findings": ["Finding one."],
        "detailed_analysis": "Detailed analysis text.",
        "important_observations": ["Observation."],
        "source_references": [{"title": "Result A", "url": "https://example.com/a"}],
        "tools_used": ["web_search"],
        "tasks_completed": ["Searched the web"],
        "failed_or_incomplete_tasks": [],
        "limitations": ["Test limitation."],
        "final_conclusion": "Conclusion.",
        "reason": "Evidence is enough.",
    }
    body.update(overrides)
    return body


def make_settings(tmp_path: Path, **overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "gemini_api_key": TEST_GEMINI_KEY,
        "tavily_api_key": TEST_TAVILY_KEY,
        "project_root": tmp_path,
        "max_agent_iterations": 6,
        "max_tool_retries": 2,
    }
    values.update(overrides)
    return Settings(**values)


def make_orchestrator(
    tmp_path: Path,
    llm: ScriptedLLM,
    post: RecordingPost | None = None,
    get: RecordingGet | None = None,
    injector: FaultInjector | None = None,
    **settings_overrides: Any,
) -> ResearchOrchestrator:
    settings = make_settings(tmp_path, **settings_overrides)
    injector = injector or FaultInjector()
    executor = Executor(
        settings,
        injector,
        search_tool=WebSearchTool(settings, injector, http_post=post or RecordingPost(search_ok())),
        reader=WebpageReader(settings, http_get=get or RecordingGet(FakeResponse(url="https://example.com/a", text="<html><title>T</title><body>Page text</body></html>"))),
    )
    logger = ExecutionLogger(settings.log_dir, secrets=[TEST_GEMINI_KEY, TEST_TAVILY_KEY])
    return ResearchOrchestrator(llm=llm, executor=executor, settings=settings, logger=logger)


def run_all(orchestrator: ResearchOrchestrator, goal: str = "Research something") -> list[AgentEvent]:
    return list(orchestrator.run(goal))


def kinds(events: list[AgentEvent]) -> list[str]:
    return [event.type for event in events]


def final_status(events: list[AgentEvent]) -> str:
    return [event for event in events if event.type == "finished"][-1].data["status"]


def timeout() -> requests.Timeout:
    return requests.Timeout("simulated at the HTTP layer")
