"""Run one tool call and return either data or a typed error."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from agent.state import AgentState
from tools.calculator import calculate
from tools.report_tool import generate_report
from tools.web_search import WebSearchTool
from tools.webpage_reader import WebpageReader
from utils.config import Settings
from utils.error_handler import ErrorType, ToolError
from utils.fault_injection import FaultInjector


@dataclass
class ToolOutcome:
    ok: bool
    data: dict[str, Any]
    model_payload: dict[str, Any]
    error: ToolError | None = None


class Executor:
    """Validates a selected tool and executes it. The model does not run code."""

    def __init__(
        self,
        settings: Settings,
        fault_injector: FaultInjector | None = None,
        search_tool: WebSearchTool | None = None,
        reader: WebpageReader | None = None,
    ) -> None:
        self.settings = settings
        injector = fault_injector or FaultInjector()
        self.search_tool = search_tool or WebSearchTool(settings, injector)
        self.reader = reader or WebpageReader(settings)

    def execute(self, name: str, arguments: dict[str, Any], state: AgentState) -> ToolOutcome:
        try:
            data = self._dispatch(name, arguments, state)
        except ToolError as exc:
            return ToolOutcome(False, {}, {}, exc)
        except Exception:
            return ToolOutcome(
                False,
                {},
                {},
                ToolError(
                    ErrorType.API_ERROR,
                    f"{name} failed with an unexpected error.",
                    name,
                    recoverable=False,
                ),
            )
        return ToolOutcome(True, data, _model_view(name, data), None)

    def _dispatch(self, name: str, arguments: dict[str, Any], state: AgentState) -> dict[str, Any]:
        if name == "web_search":
            data = self.search_tool.search(
                arguments.get("query", ""),
                arguments.get("max_results"),
            )
            for item in data["results"]:
                state.add_url(item["url"])
            return data
        if name == "read_webpage":
            data = self.reader.read(str(arguments.get("url") or ""))
            state.add_url(data["url"])
            return data
        if name == "calculate":
            return calculate(str(arguments.get("expression") or ""))
        if name == "generate_report":
            return generate_report(
                arguments,
                self.settings.output_dir,
                seen_urls=set(state.seen_urls),
                tracked_tools=list(state.tools_used),
                tracked_failures=list(state.failed_tasks),
            )
        raise ToolError(
            ErrorType.VALIDATION,
            f"Unknown tool '{name}'.",
            name,
            recoverable=True,
        )


def summarize_output(name: str, data: dict[str, Any]) -> str:
    """Short user-facing summary. Full page text stays out of the log."""
    if name == "web_search":
        titles = "; ".join(item["title"] for item in data.get("results", [])[:3])
        return f"Search returned {data.get('result_count', 0)} results. {titles}".strip()
    if name == "read_webpage":
        return f"Read {data.get('url', 'the page')} ({len(data.get('text', ''))} characters)."
    if name == "calculate":
        return f"{data.get('expression')} = {data.get('result')}"
    if name == "generate_report":
        return "Structured report written."
    return f"{name} finished."


def _model_view(name: str, data: dict[str, Any]) -> dict[str, Any]:
    if name == "read_webpage":
        viewed = dict(data)
        viewed["text"] = str(data.get("text") or "")[:6000]
        return viewed
    if name == "generate_report":
        return {
            "status": "saved",
            "markdown_path": data.get("markdown_path"),
            "json_path": data.get("json_path"),
        }
    return data
