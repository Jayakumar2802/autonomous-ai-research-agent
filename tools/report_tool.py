"""Turn a model-written report into Markdown and JSON files.

The tool formats supplied findings. It does not invent facts. Source URLs that
were not returned by search or the page reader are kept in a separate
unverified list.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from utils.error_handler import ErrorType, ToolError

REPORT_FIELDS = (
    "research_objective",
    "summary",
    "main_findings",
    "detailed_analysis",
    "important_observations",
    "source_references",
    "tools_used",
    "tasks_completed",
    "failed_or_incomplete_tasks",
    "limitations",
    "final_conclusion",
)


def normalize_url(url: str) -> str:
    cleaned = url.strip()
    if cleaned.endswith("/"):
        cleaned = cleaned[:-1]
    return cleaned


def generate_report(
    raw: dict[str, Any],
    output_dir: Path,
    seen_urls: set[str] | None = None,
    tracked_tools: list[str] | None = None,
    tracked_failures: list[str] | None = None,
) -> dict[str, Any]:
    """Validate the report, separate unverified URLs, and write both files."""
    if not isinstance(raw, dict):
        raise ToolError(
            ErrorType.VALIDATION,
            "The report payload must be an object.",
            "generate_report",
        )
    report = _coerce(raw)
    _require_text(report, "research_objective")
    _require_text(report, "summary")
    _require_text(report, "detailed_analysis")
    _require_text(report, "final_conclusion")

    verified, unverified = _split_sources(report["source_references"], seen_urls or set())
    report["source_references"] = verified
    report["unverified_references"] = unverified
    if unverified:
        note = (
            "Some URLs supplied in the draft were not present in tool results "
            "and were moved to unverified references."
        )
        if note not in report["limitations"]:
            report["limitations"].append(note)

    for tool_name in tracked_tools or []:
        if tool_name not in report["tools_used"] and tool_name != "generate_report":
            report["tools_used"].append(tool_name)
    if "generate_report" not in report["tools_used"]:
        report["tools_used"].append("generate_report")
    for failure in tracked_failures or []:
        if failure not in report["failed_or_incomplete_tasks"]:
            report["failed_or_incomplete_tasks"].append(failure)

    if not report["main_findings"] and not report["failed_or_incomplete_tasks"]:
        raise ToolError(
            ErrorType.VALIDATION,
            "The report needs findings or an explicit list of incomplete tasks.",
            "generate_report",
        )

    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    output_dir.mkdir(parents=True, exist_ok=True)
    markdown_path = output_dir / f"report_{stamp}.md"
    json_path = output_dir / f"report_{stamp}.json"
    report["generated_at"] = generated_at
    markdown = render_markdown(report)
    report["markdown"] = markdown
    report["markdown_path"] = str(markdown_path)
    report["json_path"] = str(json_path)
    markdown_path.write_text(markdown, encoding="utf-8")
    json_payload = {key: value for key, value in report.items() if key != "markdown"}
    json_path.write_text(json.dumps(json_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def build_trace_report(
    goal: str,
    status_note: str,
    evidence: list[dict[str, Any]],
    tools_used: list[str],
    failures: list[str],
    tasks_completed: list[str],
    seen_urls: set[str],
) -> dict[str, Any]:
    """Honest fallback when the model never produces a report.

    Findings are limited to summaries of tool outputs already captured.
    """
    findings = [str(item.get("summary") or "").strip() for item in evidence if item.get("summary")]
    references = [{"title": url, "url": url} for url in sorted(seen_urls) if url.startswith("http")]
    analysis = status_note
    if findings:
        analysis = status_note + "\n\nCaptured tool summaries:\n" + "\n".join(f"- {item}" for item in findings)
    return {
        "research_objective": goal,
        "summary": status_note,
        "main_findings": findings or ["No verified findings were produced before the run stopped."],
        "detailed_analysis": analysis,
        "important_observations": [
            "This report was assembled from the execution trace because a model-written report was not completed."
        ],
        "source_references": references,
        "tools_used": list(tools_used),
        "tasks_completed": list(tasks_completed),
        "failed_or_incomplete_tasks": list(failures) or [status_note],
        "limitations": [
            "Only information captured from tool results in this run is included.",
            "The model did not complete its own final report call.",
        ],
        "final_conclusion": (
            "The run ended before a model-written conclusion was available. "
            "Unfinished work is listed under failed or incomplete tasks."
        ),
    }


def render_markdown(report: dict[str, Any]) -> str:
    """Render the required sections in a stable order."""
    lines = [
        f"# {report['research_objective']}",
        "",
        f"_Generated {report.get('generated_at', '')}_",
        "",
        "## Summary",
        "",
        report["summary"],
        "",
        "## Main findings",
        "",
        _bullets(report["main_findings"], "No verified findings were recorded."),
        "",
        "## Detailed analysis",
        "",
        report["detailed_analysis"],
        "",
        "## Important observations",
        "",
        _bullets(report["important_observations"], "None recorded."),
        "",
        "## Source references",
        "",
        _sources(report["source_references"]),
        "",
        "## Unverified references",
        "",
        _sources(report.get("unverified_references") or []),
        "",
        "## Tools used",
        "",
        _bullets(report["tools_used"], "None."),
        "",
        "## Tasks completed",
        "",
        _bullets(report["tasks_completed"], "None recorded."),
        "",
        "## Failed or incomplete tasks",
        "",
        _bullets(report["failed_or_incomplete_tasks"], "None."),
        "",
        "## Limitations",
        "",
        _bullets(report["limitations"], "None recorded."),
        "",
        "## Final conclusion",
        "",
        report["final_conclusion"],
        "",
    ]
    return "\n".join(lines)


def _coerce(raw: dict[str, Any]) -> dict[str, Any]:
    report: dict[str, Any] = {}
    for field in REPORT_FIELDS:
        report[field] = raw.get(field)
    for field in (
        "main_findings",
        "important_observations",
        "tools_used",
        "tasks_completed",
        "failed_or_incomplete_tasks",
        "limitations",
    ):
        report[field] = _as_string_list(report[field])
    report["source_references"] = _as_references(report["source_references"])
    for field in ("research_objective", "summary", "detailed_analysis", "final_conclusion"):
        report[field] = "" if report[field] is None else str(report[field]).strip()
    return report


def _require_text(report: dict[str, Any], field: str) -> None:
    if not report[field]:
        raise ToolError(
            ErrorType.VALIDATION,
            f"The report field '{field}' is required.",
            "generate_report",
        )


def _as_string_list(value: Any) -> list[str]:
    if value is None or value == "":
        return []
    if isinstance(value, str):
        return [value.strip()] if value.strip() else []
    if isinstance(value, list):
        items = []
        for item in value:
            text = str(item).strip()
            if text:
                items.append(text)
        return items
    return [str(value).strip()]


def _as_references(value: Any) -> list[dict[str, str]]:
    if not value:
        return []
    if isinstance(value, str):
        return [{"title": value, "url": value}] if value.startswith("http") else []
    references = []
    if isinstance(value, dict):
        value = [value]
    if not isinstance(value, list):
        return []
    for item in value:
        if isinstance(item, str):
            if item.startswith("http"):
                references.append({"title": item, "url": item})
            continue
        if not isinstance(item, dict):
            continue
        url = str(item.get("url") or "").strip()
        title = str(item.get("title") or url).strip()
        if url:
            references.append({"title": title, "url": url})
    return references


def _split_sources(
    references: list[dict[str, str]],
    seen_urls: set[str],
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    known = {normalize_url(url) for url in seen_urls if url}
    verified = []
    unverified = []
    for item in references:
        if normalize_url(item["url"]) in known:
            verified.append(item)
        else:
            unverified.append(item)
    return verified, unverified


def _bullets(items: list[str], empty: str) -> str:
    if not items:
        return f"- {empty}"
    return "\n".join(f"- {item}" for item in items)


def _sources(items: list[dict[str, str]]) -> str:
    if not items:
        return "- None."
    lines = []
    for item in items:
        title = item.get("title") or item["url"]
        lines.append(f"- [{title}]({item['url']})")
    return "\n".join(lines)
