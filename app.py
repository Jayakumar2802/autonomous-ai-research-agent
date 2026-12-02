"""Streamlit front end for the Autonomous AI Research Agent.

Run with:  streamlit run app.py

The page does not decide anything. It feeds the goal to ResearchOrchestrator and
draws the events the loop emits: plan, tool calls, failures, recovery, report.
"""

from __future__ import annotations

import sys
import traceback
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent import build_orchestrator, load_settings  # noqa: E402
from utils.error_handler import ToolError  # noqa: E402
from utils.presentation import (  # noqa: E402
    RUN_STATUS_LABELS,
    STATUS_LABELS,
    TOOL_LABELS,
    apply_event,
    esc,
    format_arguments,
    new_run,
    plan_rows,
    report_json_text,
    tool_failures,
)

EXAMPLE_GOALS = {
    "Latest developments in AI": "Research the latest developments in Artificial Intelligence and summarise the most important ones.",
    "Spring Boot vs Django": "Compare Java Spring Boot and Python Django for building a REST API backend.",
    "Cybersecurity trends": "Research current cybersecurity trends and prepare a short report.",
    "Competitive landscape": "Analyse the competitive landscape of NVIDIA in AI hardware.",
}

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;500;600&display=swap');
html, body, [class*="st-"] { font-family: 'IBM Plex Sans', 'Segoe UI', system-ui, sans-serif; }
.block-container { max-width: 1180px; padding-top: 2rem; }
.hero h1 { font-size: 2rem; font-weight: 600; letter-spacing: -0.01em; margin: 0 0 .25rem 0; }
.hero p { color: #4B5565; margin: 0 0 1.25rem 0; max-width: 62ch; line-height: 1.55; }
.pill { display:inline-block; padding: 2px 10px; border-radius: 999px; font-size: .78rem; font-weight: 500; border: 1px solid transparent; }
.pill.pending { background:#EEF1F5; color:#475467; border-color:#D5DBE3; }
.pill.in_progress, .pill.running { background:#E8F0FE; color:#1D4ED8; border-color:#BFD2FB; }
.pill.completed, .pill.ok { background:#E6F4EC; color:#17703F; border-color:#B7DEC6; }
.pill.failed, .pill.error { background:#FDECEA; color:#B42318; border-color:#F4C2BC; }
.pill.incomplete { background:#FFF3E0; color:#9A5B00; border-color:#F2D7A8; }
.step { border-left: 3px solid #D5DBE3; padding: .15rem 0 .15rem .8rem; margin-bottom: .85rem; }
.step.in_progress { border-left-color:#1D4ED8; }
.step.completed { border-left-color:#17703F; }
.step.failed { border-left-color:#B42318; }
.step .what { font-weight:500; margin:.15rem 0; }
.step .why { color:#4B5565; font-size:.88rem; }
.mono { font-family: 'IBM Plex Mono', Consolas, monospace; font-size:.84rem; }
.trace { border:1px solid #D5DBE3; border-radius:6px; padding:.7rem .9rem; margin-bottom:.6rem; background:#FFFFFF; }
.trace.error { border-color:#F4C2BC; background:#FFF8F7; }
.trace .head { display:flex; gap:.6rem; align-items:center; flex-wrap:wrap; }
.trace .tool { font-weight:600; }
.trace .meta { color:#4B5565; font-size:.88rem; margin-top:.35rem; }
.trace .recovery { margin-top:.4rem; padding-top:.4rem; border-top:1px dashed #D5DBE3; font-size:.88rem; color:#17433F; }
.sim { font-size:.78rem; color:#9A5B00; font-weight:600; }
@media (prefers-color-scheme: dark) {
  .hero p, .step .why, .trace .meta { color:#9AA4B2; }
  .trace { background:#161B22; border-color:#30363D; }
  .trace.error { background:#2A1715; border-color:#6B2B25; }
  .trace .recovery { color:#8BD3C7; border-top-color:#30363D; }
}
</style>
"""


def main() -> None:
    st.set_page_config(page_title="Autonomous AI Research Agent", page_icon="🔎", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    st.session_state.setdefault("run", None)

    settings = load_settings()
    options = _sidebar(settings)

    st.markdown(
        '<div class="hero"><h1>Autonomous AI Research Agent</h1>'
        "<p>Give it a goal in plain language. A Gemini model drafts the plan, chooses which tool to use at "
        "each step, reads the results, recovers from failures, and writes a sourced report.</p></div>",
        unsafe_allow_html=True,
    )

    goal = _goal_input()
    start = st.button("Start agent", type="primary", disabled=not settings.keys_configured)
    if not settings.keys_configured:
        st.warning(
            "API keys are missing. Copy `.env.example` to `.env`, add GEMINI_API_KEY and TAVILY_API_KEY, "
            "then restart the app. Setup steps are in the README."
        )

    if start:
        _run_agent(goal, settings, options)
    elif st.session_state["run"] is not None:
        _render_all(st.session_state["run"], None)


# --------------------------------------------------------------------------- inputs


def _sidebar(settings) -> dict:
    with st.sidebar:
        st.subheader("Advanced settings")
        iterations = st.slider(
            "Maximum agent iterations", 1, 20, settings.max_agent_iterations,
            help="Hard cap on loop turns. Each turn is one model call.",
        )
        retries = st.slider(
            "Maximum retries per tool", 0, 5, settings.max_tool_retries,
            help="After this many failures the agent is told to switch tools or report.",
        )
        demo = st.checkbox(
            "Induce one web-search timeout (demo)",
            value=False,
            help="Test mode. The first search fails with a simulated timeout, then the agent retries for real.",
        )
        st.divider()
        st.caption(f"Model: `{settings.gemini_model}`")
        st.caption("Gemini key: " + ("configured" if settings.gemini_api_key else "missing"))
        st.caption("Tavily key: " + ("configured" if settings.tavily_api_key else "missing"))
    return {"iterations": iterations, "retries": retries, "demo": demo}


def _goal_input() -> str:
    if "goal_text" not in st.session_state:
        st.session_state["goal_text"] = ""
    st.caption("Try an example")
    columns = st.columns(len(EXAMPLE_GOALS))
    for column, (label, text) in zip(columns, EXAMPLE_GOALS.items()):
        if column.button(label, key=f"ex_{label}"):
            st.session_state["goal_text"] = text
    return st.text_area(
        "Research goal",
        key="goal_text",
        height=100,
        max_chars=4000,
        placeholder="For example: Compare Java Spring Boot and Python Django.",
    )


# --------------------------------------------------------------------------- run


def _run_agent(goal: str, settings, options: dict) -> None:
    settings = settings.with_overrides(
        max_agent_iterations=options["iterations"],
        max_tool_retries=options["retries"],
    )
    try:
        orchestrator = build_orchestrator(settings, demo_failure=options["demo"])
    except ToolError as exc:
        st.error(f"Could not start the agent: {exc.message}")
        return

    run = new_run(goal.strip(), settings.max_agent_iterations)
    run["log_path"] = str(orchestrator.logger.path)
    st.session_state["run"] = run
    slots = _make_slots()
    try:
        for event in orchestrator.run(goal):
            apply_event(run, event.type, event.message, event.data)
            _render_all(run, slots)
    except Exception as exc:  # noqa: BLE001 - last-resort guard
        # The traceback goes to the log (keys are redacted by the logger); the page shows only the type.
        orchestrator.logger.event(
            "ui_unexpected_error",
            error_type=exc.__class__.__name__,
            detail=str(exc)[:300],
            traceback=traceback.format_exc()[-3000:],
        )
        run["status"] = "failed"
        run["message"] = (
            f"The run stopped because of an unexpected internal error ({exc.__class__.__name__}). "
            "The full traceback is in the log file."
        )
        _render_all(run, slots)


def _make_slots() -> dict:
    return {
        "status": st.empty(),
        "body": st.empty(),
    }


# --------------------------------------------------------------------------- rendering


def _render_all(run: dict, slots: dict | None) -> None:
    """Draw the whole run. During a live run the same placeholders are reused."""
    # Widgets need a key that is unique per draw: the report is drawn twice in one live run.
    st.session_state["draw_count"] = st.session_state.get("draw_count", 0) + 1
    status_slot = slots["status"] if slots else st.empty()
    body_slot = slots["body"] if slots else st.empty()

    with status_slot.container():
        _render_status(run)
    with body_slot.container():
        left, right = st.columns([2, 3], gap="large")
        with left:
            st.subheader("Execution plan")
            _render_plan(run)
        with right:
            st.subheader("Tool execution log")
            _render_trace(run)
        failures = tool_failures(run)
        if failures:
            st.subheader("Errors and recovery")
            _render_failures(failures)
        if run["report"]:
            st.subheader("Research report")
            _render_report(run, st.session_state["draw_count"])
        if run["log_path"]:
            st.caption(f"Execution log: `{run['log_path']}`")


def _pill(status: str, label: str | None = None) -> str:
    return f'<span class="pill {esc(status)}">{esc(label or STATUS_LABELS.get(status, status))}</span>'


def _render_status(run: dict) -> None:
    label = RUN_STATUS_LABELS.get(run["status"], run["status"])
    st.markdown(
        f"{_pill(run['status'], label)} &nbsp; Iteration {run['iteration']} of {run['max_iterations']}",
        unsafe_allow_html=True,
    )
    st.progress(min(1.0, run["iteration"] / max(1, run["max_iterations"])))
    st.caption(run["message"])
    st.markdown(f"**Objective.** {esc(run['plan']['objective'] if run['plan'] else run['goal'])}", unsafe_allow_html=True)


def _render_plan(run: dict) -> None:
    rows = plan_rows(run["plan"])
    if not rows:
        st.caption("The plan appears here once the model has drafted it.")
        return
    for row in rows:
        st.markdown(
            f'<div class="step {esc(row["status"])}">{_pill(row["status"])}'
            f'<div class="what">{esc(row["id"])}. {esc(row["description"])}</div>'
            f'<div class="why">Tools: <span class="mono">{esc(row["tools"])}</span><br>{esc(row["reason"])}</div></div>',
            unsafe_allow_html=True,
        )
    for reason in run["plan_revisions"]:
        st.info(f"Plan revised: {reason}")


def _render_trace(run: dict) -> None:
    if not run["trace"]:
        st.caption("Tool calls appear here as the agent makes them.")
        return
    for entry in run["trace"]:
        if entry["kind"] == "notice":
            st.markdown(
                f'<div class="trace error"><div class="head">{_pill("error", "Notice")}</div>'
                f'<div class="meta">{esc(entry["text"])}</div>'
                f'{_recovery_html(entry)}</div>',
                unsafe_allow_html=True,
            )
            continue
        tool = TOOL_LABELS.get(entry["tool"], entry["tool"])
        simulated = ' <span class="sim">simulated fault</span>' if entry["error"] and entry["error"]["simulated"] else ""
        args = format_arguments(entry["arguments"])
        detail = entry["summary"] or (entry["error"]["message"] if entry["error"] else "")
        css = "error" if entry["status"] == "error" else ""
        st.markdown(
            f'<div class="trace {css}"><div class="head">'
            f'<span class="tool">Step {esc(entry["iteration"])}: {esc(tool)}</span>'
            f'<span class="mono">{esc(entry["tool"])}</span>{_pill(entry["status"])}{simulated}</div>'
            f'<div class="meta">Why: {esc(entry["reason"])}</div>'
            + (f'<div class="meta mono">Input: {esc(args)}</div>' if args else "")
            + (f'<div class="meta">Result: {esc(detail)}</div>' if detail else "")
            + _recovery_html(entry)
            + "</div>",
            unsafe_allow_html=True,
        )


def _recovery_html(entry: dict) -> str:
    return f'<div class="recovery">Recovery: {esc(entry["recovery"])}</div>' if entry.get("recovery") else ""


def _render_failures(failures: list[dict]) -> None:
    for entry in failures:
        error = entry["error"]
        source = TOOL_LABELS.get(entry.get("tool", ""), entry.get("tool", "agent"))
        tag = " (simulated, test mode)" if error["simulated"] else ""
        st.markdown(
            f"**{esc(source)}** failed with `{esc(error['error_type'])}`{tag}. {esc(error['message'])}",
            unsafe_allow_html=True,
        )
        if entry.get("recovery"):
            st.caption(f"Agent response: {entry['recovery']}")


def _render_report(run: dict, draw: int) -> None:
    report = run["report"]
    if run["status"] != "completed":
        st.warning("This run did not finish normally. The report states what is missing.")
    markdown_path = Path(report.get("markdown_path", ""))
    stem = markdown_path.stem or "research_report"
    left, right, _ = st.columns([1, 1, 3])
    left.download_button(
        "Download Markdown",
        data=report.get("markdown", ""),
        file_name=f"{stem}.md",
        mime="text/markdown",
        key=f"dl_md_{stem}_{draw}",
    )
    right.download_button(
        "Download JSON",
        data=report_json_text(report),
        file_name=f"{stem}.json",
        mime="application/json",
        key=f"dl_json_{stem}_{draw}",
    )
    with st.container(border=True):
        st.markdown(report.get("markdown", ""))  # safe mode: raw HTML in web text is not rendered


if __name__ == "__main__":
    main()
