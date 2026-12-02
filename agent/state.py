"""Mutable run state. This is the memory the loop shows to the user."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from tools.report_tool import normalize_url


@dataclass
class PlanStep:
    id: int
    description: str
    candidate_tools: list[str]
    reason: str
    status: str = "pending"

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "description": self.description,
            "candidate_tools": list(self.candidate_tools),
            "reason": self.reason,
            "status": self.status,
        }


@dataclass
class ResearchPlan:
    objective: str
    information_needed: list[str]
    steps: list[PlanStep]

    def to_dict(self) -> dict[str, Any]:
        return {
            "objective": self.objective,
            "information_needed": list(self.information_needed),
            "steps": [step.to_dict() for step in self.steps],
        }

    def current_step(self) -> PlanStep | None:
        for step in self.steps:
            if step.status != "completed":
                return step
        return None

    def step_by_id(self, step_id: int) -> PlanStep | None:
        for step in self.steps:
            if step.id == step_id:
                return step
        return None


@dataclass
class AgentState:
    """Facts gathered during one run. The model still chooses the next action."""

    goal: str
    plan: ResearchPlan
    iteration: int = 0
    seen_urls: set[str] = field(default_factory=set)
    tools_used: list[str] = field(default_factory=list)
    tasks_completed: list[str] = field(default_factory=list)
    failed_tasks: list[str] = field(default_factory=list)
    failure_counts: dict[str, int] = field(default_factory=dict)
    evidence: list[dict[str, Any]] = field(default_factory=list)

    def add_url(self, url: str) -> None:
        if url:
            self.seen_urls.add(url.strip())
            self.seen_urls.add(normalize_url(url))

    def mark_tool_started(self, tool_name: str, step_id: int | None) -> None:
        if tool_name not in self.tools_used and tool_name != "update_plan":
            self.tools_used.append(tool_name)
        step = self.plan.step_by_id(step_id) if step_id is not None else self.plan.current_step()
        if step and step.status == "pending":
            step.status = "in_progress"

    def mark_tool_succeeded(self, tool_name: str, summary: str, step_id: int | None) -> None:
        self.tasks_completed.append(summary)
        self.evidence.append({"tool": tool_name, "summary": summary})
        if step_id is None:
            return
        step = self.plan.step_by_id(step_id)
        if step:
            step.status = "completed"

    def mark_tool_failed(self, tool_name: str, message: str) -> int:
        self.failure_counts[tool_name] = self.failure_counts.get(tool_name, 0) + 1
        self.failed_tasks.append(f"{tool_name}: {message}")
        return self.failure_counts[tool_name]

    def finish_remaining_steps(self) -> None:
        for step in self.plan.steps:
            if step.status != "completed":
                step.status = "completed"
