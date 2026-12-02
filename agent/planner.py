"""Goal and plan checks. Invalid model output is rejected instead of being guessed."""

from __future__ import annotations

import json
import re
from typing import Any

from agent.state import PlanStep, ResearchPlan
from utils.error_handler import ErrorType, ToolError

ALLOWED_TOOLS = ("web_search", "read_webpage", "calculate", "generate_report")
MAX_GOAL_LENGTH = 4000


def validate_goal(goal: str) -> str:
    """Reject an empty or oversized goal before any model call."""
    if not isinstance(goal, str) or not goal.strip():
        raise ToolError(
            ErrorType.INVALID_INPUT,
            "Enter a research goal before starting the agent.",
            "goal",
            recoverable=False,
        )
    cleaned = goal.strip()
    if len(cleaned) > MAX_GOAL_LENGTH:
        raise ToolError(
            ErrorType.INVALID_INPUT,
            f"The goal must be {MAX_GOAL_LENGTH} characters or fewer.",
            "goal",
            recoverable=False,
        )
    return cleaned


def validate_plan(payload: Any) -> ResearchPlan:
    """Accept a plan only when the required fields and tool names are present."""
    if not isinstance(payload, dict):
        raise ToolError(
            ErrorType.VALIDATION,
            "The model plan was not a JSON object.",
            "planner",
            recoverable=True,
        )
    objective = str(payload.get("objective") or "").strip()
    if not objective:
        raise ToolError(
            ErrorType.VALIDATION,
            "The model plan did not include an objective.",
            "planner",
            recoverable=True,
        )
    information = payload.get("information_needed") or []
    if isinstance(information, str):
        information = [information]
    if not isinstance(information, list) or not information:
        raise ToolError(
            ErrorType.VALIDATION,
            "The model plan did not list the information it needs.",
            "planner",
            recoverable=True,
        )
    raw_steps = payload.get("steps")
    if not isinstance(raw_steps, list) or not raw_steps:
        raise ToolError(
            ErrorType.VALIDATION,
            "The model plan did not include any steps.",
            "planner",
            recoverable=True,
        )
    steps: list[PlanStep] = []
    for index, item in enumerate(raw_steps, start=1):
        if not isinstance(item, dict):
            raise ToolError(
                ErrorType.VALIDATION,
                "A plan step was not an object.",
                "planner",
                recoverable=True,
            )
        description = str(item.get("description") or "").strip()
        reason = str(item.get("reason") or "").strip()
        if not description or not reason:
            raise ToolError(
                ErrorType.VALIDATION,
                "Each plan step needs a description and a short reason.",
                "planner",
                recoverable=True,
            )
        tools = item.get("candidate_tools") or []
        if isinstance(tools, str):
            tools = [tools]
        if not isinstance(tools, list):
            raise ToolError(
                ErrorType.VALIDATION,
                "candidate_tools must be a list.",
                "planner",
                recoverable=True,
            )
        candidate = [str(name) for name in tools if str(name) in ALLOWED_TOOLS]
        if not candidate:
            raise ToolError(
                ErrorType.VALIDATION,
                "Each plan step must name at least one known tool.",
                "planner",
                recoverable=True,
            )
        try:
            step_id = int(item.get("id", index))
        except (TypeError, ValueError) as exc:
            raise ToolError(
                ErrorType.VALIDATION,
                "A plan step id was not an integer.",
                "planner",
                recoverable=True,
            ) from exc
        status = str(item.get("status") or "pending")
        if status not in {"pending", "in_progress", "completed", "failed"}:
            status = "pending"
        steps.append(
            PlanStep(
                id=step_id,
                description=description,
                candidate_tools=candidate,
                reason=reason,
                status=status,
            )
        )
    return ResearchPlan(
        objective=objective,
        information_needed=[str(item).strip() for item in information if str(item).strip()],
        steps=steps,
    )


def parse_model_json(text: str) -> dict[str, Any]:
    """Parse a model JSON payload and reject anything that is not an object."""
    if not isinstance(text, str) or not text.strip():
        raise ToolError(
            ErrorType.VALIDATION,
            "The model returned an empty plan.",
            "llm",
            recoverable=True,
        )
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?", "", cleaned, count=1, flags=re.IGNORECASE).strip()
        if cleaned.endswith("```"):
            cleaned = cleaned[: cleaned.rfind("```")].strip()
    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise ToolError(
            ErrorType.VALIDATION,
            "The model plan was not valid JSON.",
            "llm",
            recoverable=True,
        ) from exc
    if not isinstance(payload, dict):
        raise ToolError(
            ErrorType.VALIDATION,
            "The model plan JSON was not an object.",
            "llm",
            recoverable=True,
        )
    return payload
