"""The agent loop. The model plans and chooses tools; this module enforces limits."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any, Protocol

from agent.executor import Executor, ToolOutcome, summarize_output
from agent.planner import validate_goal, validate_plan
from agent.state import AgentState
from agent.report_generator import build_trace_report, generate_report
from utils.config import Settings
from utils.error_handler import ErrorType, ToolError
from utils.logger import ExecutionLogger

RESEARCH_TOOLS = {"web_search", "read_webpage", "calculate"}
CONTROL_TOOLS = {"update_plan", "generate_report"}
ALLOWED_FUNCTIONS = RESEARCH_TOOLS | CONTROL_TOOLS


@dataclass
class ModelDecision:
    """A public action from the model. Private chain-of-thought is not stored."""

    function_name: str | None
    arguments: dict[str, Any] = field(default_factory=dict)
    text: str = ""


class LanguageModel(Protocol):
    """The small surface the loop needs. Tests can substitute a scripted model."""

    def create_plan(self, goal: str) -> dict[str, Any]:
        """Return a plan object for the goal."""

    def begin(self, goal: str, plan: dict[str, Any]) -> None:
        """Start a tool-calling conversation."""

    def next_action(self) -> ModelDecision:
        """Ask the model for the next tool call."""

    def observe_tool(self, name: str, payload: dict[str, Any]) -> None:
        """Give the model the tool result or the typed error."""

    def observe_message(self, text: str) -> None:
        """Add a short instruction when the model did not select a tool."""

    def request_final_report(self, note: str) -> ModelDecision:
        """Ask once for a report after the iteration limit."""


@dataclass
class AgentEvent:
    type: str
    message: str
    data: dict[str, Any]


class ResearchOrchestrator:
    """Receive a goal, show a plan, then let the model act until it reports or stops."""

    def __init__(
        self,
        llm: LanguageModel,
        executor: Executor,
        settings: Settings,
        logger: ExecutionLogger,
    ) -> None:
        self.llm = llm
        self.executor = executor
        self.settings = settings
        self.logger = logger

    def run(self, goal: str) -> Iterator[AgentEvent]:
        try:
            goal = validate_goal(goal)
        except ToolError as exc:
            self.logger.event("invalid_goal", error=exc.to_payload())
            yield AgentEvent("error", exc.message, exc.to_payload())
            yield AgentEvent("finished", "Stopped because the goal is invalid.", {"status": "failed"})
            return

        self.logger.event("goal", goal=goal)
        yield AgentEvent("status", "Understanding the goal and drafting a plan.", {"phase": "planning"})

        try:
            plan = validate_plan(self.llm.create_plan(goal))
        except ToolError as exc:
            self.logger.event("planning_failed", error=exc.to_payload())
            yield AgentEvent("error", exc.message, exc.to_payload())
            yield from self._finish_from_trace(
                goal,
                None,
                f"Planning failed: {exc.message}",
                [],
                [],
                [exc.message],
                set(),
                "failed",
            )
            return

        state = AgentState(goal=goal, plan=plan)
        self.logger.event("plan", plan=plan.to_dict())
        yield AgentEvent("plan", "Execution plan created.", {"plan": plan.to_dict()})
        self.llm.begin(goal, plan.to_dict())

        nudges = 0
        while state.iteration < self.settings.max_agent_iterations:
            state.iteration += 1
            current = plan.current_step()
            yield AgentEvent(
                "step",
                f"Execution step {state.iteration} of {self.settings.max_agent_iterations}.",
                {
                    "iteration": state.iteration,
                    "max_iterations": self.settings.max_agent_iterations,
                    "current_step": current.to_dict() if current else None,
                    "plan": plan.to_dict(),
                },
            )
            self.logger.event(
                "iteration",
                iteration=state.iteration,
                current_step=current.to_dict() if current else None,
            )

            try:
                decision = self.llm.next_action()
            except ToolError as exc:
                self.logger.event("llm_error", error=exc.to_payload())
                yield AgentEvent("error", exc.message, exc.to_payload())
                yield from self._finish_from_state(state, exc.message, "failed")
                return

            if not decision.function_name:
                nudges += 1
                if nudges <= 1:
                    self.llm.observe_message(
                        "No tool was selected. Call exactly one of web_search, read_webpage, "
                        "calculate, update_plan, or generate_report."
                    )
                    yield AgentEvent(
                        "status",
                        "The model did not select a tool. Asking it to choose the next action.",
                        {},
                    )
                    continue
                yield from self._finish_from_state(
                    state,
                    "The model stopped without selecting a tool or writing the report.",
                    "incomplete",
                )
                return

            outcome = yield from self._handle_decision(state, decision)
            if outcome == "finished":
                return

        self.logger.event("iteration_limit", iteration=state.iteration)
        yield AgentEvent(
            "status",
            "Iteration limit reached. Asking for an honest partial report.",
            {"iteration": state.iteration},
        )
        yield from self._force_report(state)

    def _handle_decision(self, state: AgentState, decision: ModelDecision) -> Iterator[AgentEvent]:
        name = decision.function_name or ""
        arguments = decision.arguments if isinstance(decision.arguments, dict) else {}
        if name not in ALLOWED_FUNCTIONS:
            payload = ToolError(
                ErrorType.VALIDATION,
                f"Unknown tool '{name}'. Use a declared tool.",
                "llm",
            ).to_payload()
            self.llm.observe_tool(name or "unknown", payload)
            self.logger.event("unknown_tool", tool=name, error=payload)
            yield AgentEvent("error", payload["message"], payload)
            return

        if name == "update_plan":
            yield from self._revise_plan(state, arguments)
            return

        failures = state.failure_counts.get(name, 0)
        if name in RESEARCH_TOOLS and failures > 0 and failures >= self.settings.max_tool_retries:
            payload = ToolError(
                ErrorType.VALIDATION,
                f"Retry limit reached for {name}. Choose another tool or write the report.",
                name,
                recoverable=False,
            ).to_payload()
            payload["retries_remaining"] = 0
            self.llm.observe_tool(name, payload)
            self.logger.event("retry_blocked", tool=name)
            yield AgentEvent("error", payload["message"], payload)
            yield AgentEvent("recovery", payload["message"], {"tool": name, "retries_remaining": 0})
            return

        reason = str(arguments.get("reason") or "").strip()
        step_id = _optional_int(arguments.get("step_id"))
        public_arguments = {
            key: value
            for key, value in arguments.items()
            if key not in {"reason", "step_id"} and key not in _REPORT_BODY_KEYS
        }
        if name == "generate_report":
            public_arguments = {"fields": list(REPORT_PREVIEW_KEYS)}

        state.mark_tool_started(name, step_id)
        yield AgentEvent(
            "tool_start",
            f"Calling {name}.",
            {
                "tool": name,
                "status": "running",
                "reason": reason or "The model did not provide a short reason.",
                "arguments": public_arguments,
                "plan": state.plan.to_dict(),
            },
        )
        self.logger.event("tool_selected", tool=name, reason=reason, arguments=public_arguments)

        outcome = self.executor.execute(name, arguments, state)
        if not outcome.ok:
            yield from self._recover(state, name, outcome)
            return

        summary = summarize_output(name, outcome.data)
        state.mark_tool_succeeded(name, summary, step_id)
        self.logger.event("tool_result", tool=name, status="ok", summary=summary)
        yield AgentEvent(
            "tool_result",
            summary,
            {"tool": name, "status": "ok", "summary": summary, "plan": state.plan.to_dict()},
        )
        if name == "generate_report":
            state.finish_remaining_steps()
            self.logger.event("finished", status="completed")
            yield AgentEvent("report", "Report ready.", {"report": outcome.data, "plan": state.plan.to_dict()})
            yield AgentEvent("finished", "The research run is complete.", {"status": "completed"})
            return "finished"
        self.llm.observe_tool(name, {"status": "ok", "data": outcome.model_payload})
        return None

    def _revise_plan(self, state: AgentState, arguments: dict[str, Any]) -> Iterator[AgentEvent]:
        reason = str(arguments.get("reason") or "").strip() or "The plan was revised from new information."
        payload = {
            "objective": arguments.get("objective") or state.plan.objective,
            "information_needed": arguments.get("information_needed") or state.plan.information_needed,
            "steps": arguments.get("steps"),
        }
        try:
            revised = validate_plan(payload)
        except ToolError as exc:
            error = exc.to_payload()
            self.llm.observe_tool("update_plan", error)
            self.logger.event("replan_rejected", error=error)
            yield AgentEvent("error", exc.message, error)
            return
        for step in revised.steps:
            previous = state.plan.step_by_id(step.id)
            if previous and previous.description == step.description and previous.status == "completed":
                step.status = "completed"
        state.plan = revised
        self.llm.observe_tool("update_plan", {"status": "ok", "plan": revised.to_dict()})
        self.logger.event("plan_revised", reason=reason, plan=revised.to_dict())
        yield AgentEvent("plan", reason, {"plan": revised.to_dict(), "reason": reason})

    def _recover(self, state: AgentState, name: str, outcome: ToolOutcome) -> Iterator[AgentEvent]:
        error = outcome.error or ToolError(ErrorType.API_ERROR, f"{name} failed.", name)
        attempt = state.mark_tool_failed(name, error.message)
        remaining = max(0, self.settings.max_tool_retries - attempt)
        payload = error.to_payload()
        payload["attempt"] = attempt
        payload["retries_remaining"] = remaining
        if remaining > 0:
            payload["instruction"] = "You may retry this tool or choose a different one."
        else:
            payload["instruction"] = (
                "Retries for this tool are exhausted. Choose a different tool or call "
                "generate_report and describe the failure."
            )
        self.llm.observe_tool(name, payload)
        self.logger.event("tool_error", tool=name, error=payload)
        label = "Simulated failure" if error.simulated else "Tool failure"
        yield AgentEvent("error", f"{label}: {error.message}", payload)
        yield AgentEvent(
            "recovery",
            payload["instruction"],
            {"tool": name, "attempt": attempt, "retries_remaining": remaining, "simulated": error.simulated},
        )

    def _force_report(self, state: AgentState) -> Iterator[AgentEvent]:
        note = (
            "The iteration limit has been reached. Call generate_report now. "
            "Include only findings supported by tool results. List unfinished tasks. "
            "Do not invent sources."
        )
        try:
            decision = self.llm.request_final_report(note)
        except ToolError as exc:
            yield AgentEvent("error", exc.message, exc.to_payload())
            yield from self._finish_from_state(state, exc.message, "incomplete")
            return
        if decision.function_name != "generate_report":
            yield from self._finish_from_state(
                state,
                "The iteration limit was reached before the report tool was called.",
                "incomplete",
            )
            return
        outcome = self.executor.execute("generate_report", decision.arguments, state)
        if not outcome.ok:
            error = outcome.error or ToolError(ErrorType.VALIDATION, "The final report was invalid.", "generate_report")
            state.mark_tool_failed("generate_report", error.message)
            yield AgentEvent("error", error.message, error.to_payload())
            yield from self._finish_from_state(state, error.message, "incomplete")
            return
        state.finish_remaining_steps()
        self.logger.event("finished", status="incomplete")
        yield AgentEvent("report", "Partial report ready.", {"report": outcome.data, "plan": state.plan.to_dict()})
        yield AgentEvent(
            "finished",
            "The run stopped at the iteration limit after writing a partial report.",
            {"status": "incomplete"},
        )

    def _finish_from_state(self, state: AgentState, note: str, status: str) -> Iterator[AgentEvent]:
        yield from self._finish_from_trace(
            state.goal,
            state.plan,
            note,
            state.evidence,
            state.tools_used,
            state.failed_tasks,
            state.seen_urls,
            status,
            state.tasks_completed,
        )

    def _finish_from_trace(
        self,
        goal: str,
        plan: Any,
        note: str,
        evidence: list[dict[str, Any]],
        tools_used: list[str],
        failures: list[str],
        seen_urls: set[str],
        status: str,
        tasks_completed: list[str] | None = None,
    ) -> Iterator[AgentEvent]:
        raw = build_trace_report(
            goal,
            note,
            evidence,
            tools_used,
            failures,
            tasks_completed or [],
            seen_urls,
        )
        report = generate_report(raw, self.settings.output_dir, seen_urls=seen_urls)
        self.logger.event("finished", status=status, summary=note)
        plan_dict = plan.to_dict() if plan is not None else None
        yield AgentEvent("report", "A trace report was written because the run could not finish normally.", {"report": report, "plan": plan_dict})
        yield AgentEvent("finished", note, {"status": status})


_REPORT_BODY_KEYS = {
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
}
REPORT_PREVIEW_KEYS = tuple(sorted(_REPORT_BODY_KEYS))


def _optional_int(value: Any) -> int | None:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None
