"""UI-independent helpers for the Streamlit app.

The app turns the orchestrator's event stream into a plain ``run`` dictionary.
Keeping that reducer here (no Streamlit import) means it can be unit tested.
All text that may contain web content is HTML-escaped before it reaches the page.
"""

from __future__ import annotations

import html
import json
from typing import Any

STATUS_LABELS = {
    "pending": "Pending",
    "in_progress": "In progress",
    "completed": "Done",
    "failed": "Failed",
    "running": "Running",
    "ok": "Succeeded",
    "error": "Failed",
}

RUN_STATUS_LABELS = {
    "running": "Running",
    "completed": "Completed",
    "incomplete": "Finished with gaps",
    "failed": "Failed",
}

TOOL_LABELS = {
    "web_search": "Web search",
    "read_webpage": "Webpage reader",
    "calculate": "Calculator",
    "generate_report": "Report generator",
    "update_plan": "Plan update",
}


def new_run(goal: str, max_iterations: int) -> dict[str, Any]:
    """Empty run record that apply_event fills in."""
    return {
        "goal": goal,
        "status": "running",
        "message": "Starting.",
        "plan": None,
        "plan_revisions": [],
        "iteration": 0,
        "max_iterations": max_iterations,
        "trace": [],
        "report": None,
        "log_path": "",
    }


def apply_event(run: dict[str, Any], event_type: str, message: str, data: dict[str, Any] | None) -> None:
    """Fold one orchestrator event into the run record."""
    data = data or {}
    if data.get("plan"):
        run["plan"] = data["plan"]

    if event_type == "status":
        run["message"] = message
    elif event_type == "plan":
        if data.get("reason"):
            run["plan_revisions"].append(data["reason"])
        run["message"] = message
    elif event_type == "step":
        run["iteration"] = int(data.get("iteration") or run["iteration"])
        run["message"] = message
    elif event_type == "tool_start":
        run["trace"].append(
            {
                "kind": "tool",
                "iteration": run["iteration"],
                "tool": data.get("tool", "unknown"),
                "status": "running",
                "reason": data.get("reason", ""),
                "arguments": data.get("arguments") or {},
                "summary": "",
                "error": None,
                "recovery": "",
            }
        )
        run["message"] = message
    elif event_type == "tool_result":
        entry = _last_running_tool(run)
        if entry is not None:
            entry["status"] = "ok"
            entry["summary"] = message
    elif event_type == "error":
        error = {
            "error_type": data.get("error_type", "unknown"),
            "message": message,
            "simulated": bool(data.get("simulated")),
            "attempt": data.get("attempt"),
            "retries_remaining": data.get("retries_remaining"),
        }
        entry = _last_running_tool(run)
        if entry is not None:
            entry["status"] = "error"
            entry["error"] = error
        else:
            run["trace"].append({"kind": "notice", "level": "error", "text": message, "error": error, "recovery": ""})
    elif event_type == "recovery":
        if run["trace"]:
            run["trace"][-1]["recovery"] = message
    elif event_type == "report":
        run["report"] = data.get("report")
    elif event_type == "finished":
        run["status"] = data.get("status", "failed")
        run["message"] = message


def _last_running_tool(run: dict[str, Any]) -> dict[str, Any] | None:
    if run["trace"]:
        last = run["trace"][-1]
        if last.get("kind") == "tool" and last.get("status") == "running":
            return last
    return None


def plan_rows(plan: dict[str, Any] | None) -> list[dict[str, str]]:
    """Flatten a plan for display."""
    if not plan:
        return []
    rows = []
    for step in plan.get("steps", []):
        rows.append(
            {
                "id": str(step.get("id", "")),
                "description": str(step.get("description", "")),
                "tools": ", ".join(step.get("candidate_tools", [])),
                "reason": str(step.get("reason", "")),
                "status": str(step.get("status", "pending")),
            }
        )
    return rows


def tool_failures(run: dict[str, Any]) -> list[dict[str, Any]]:
    """Every failed trace entry, for the error and recovery panel."""
    return [item for item in run["trace"] if item.get("error")]


def esc(value: Any) -> str:
    """HTML-escape any value for safe insertion into markup."""
    return html.escape(str(value), quote=True)


def format_arguments(arguments: dict[str, Any], limit: int = 160) -> str:
    """Short single-line view of tool input. Never includes credentials."""
    if not arguments:
        return ""
    text = json.dumps(arguments, ensure_ascii=False)
    return text if len(text) <= limit else text[: limit - 1] + "…"


def report_json_text(report: dict[str, Any]) -> str:
    """JSON download body: the report without its duplicated Markdown rendering."""
    payload = {key: value for key, value in report.items() if key != "markdown"}
    return json.dumps(payload, indent=2, ensure_ascii=False)
