"""Gemini client. Tool calls are returned to our loop; the SDK does not run them."""

from __future__ import annotations

import json
from typing import Any

from google import genai
from google.genai import types

from agent.orchestrator import ModelDecision
from agent.planner import parse_model_json as json_from_model_text
from utils.config import Settings
from utils.error_handler import ErrorType, ToolError
from utils.logger import redact

_PLAN_INSTRUCTION = """You are the planning component of an autonomous research agent.
Return only JSON that matches the requested schema.
Break the user's goal into 2 to 6 executable steps.
For each step, set candidate_tools to one or more of: web_search, read_webpage, calculate, generate_report.
Those names are hints for a later decision. They are not a fixed script.
The reason field is one short sentence a user can read. Do not include private chain-of-thought.
Do not invent facts, numbers, or sources.
"""

_AGENT_INSTRUCTION = """You are an autonomous research agent. You choose the next action yourself.
Rules:
- Call exactly one function each turn.
- Use web_search for current public information.
- Use read_webpage only for an http(s) URL from the user or from a search result.
- Use calculate only when the goal needs arithmetic. Skip it otherwise.
- Use update_plan when new information changes the remaining steps.
- Use generate_report when the collected evidence is enough, or when you must stop.
- Never invent facts, numbers, or URLs. Every source URL must come from a tool result.
- If a tool result has status "error", read error_type and instruction. Retry only when retries_remaining is greater than 0, otherwise switch tools or report the failure.
- The reason argument is one short sentence shown to the user. Do not write private reasoning.
- Do not call a tool that the goal does not need.
"""

_PLAN_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "objective": {"type": "string"},
        "information_needed": {"type": "array", "items": {"type": "string"}},
        "steps": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "description": {"type": "string"},
                    "candidate_tools": {"type": "array", "items": {"type": "string"}},
                    "reason": {"type": "string"},
                },
                "required": ["id", "description", "candidate_tools", "reason"],
            },
        },
    },
    "required": ["objective", "information_needed", "steps"],
}


def _reason_schema() -> dict[str, Any]:
    return {
        "type": "string",
        "description": "One short sentence telling the user why this action was chosen.",
    }


def tool_declarations() -> types.Tool:
    """The four research tools plus an explicit plan-revision action."""
    declarations = [
        types.FunctionDeclaration(
            name="web_search",
            description="Search the public web for current information. Returns titles, URLs, and snippets.",
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Specific search query."},
                    "max_results": {"type": "integer", "description": "How many results to request, from 1 to 5."},
                    "step_id": {"type": "integer", "description": "Plan step this call advances."},
                    "reason": _reason_schema(),
                },
                "required": ["query", "reason"],
            },
        ),
        types.FunctionDeclaration(
            name="read_webpage",
            description="Open one public http or https page and extract readable text.",
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "Absolute http or https URL."},
                    "step_id": {"type": "integer"},
                    "reason": _reason_schema(),
                },
                "required": ["url", "reason"],
            },
        ),
        types.FunctionDeclaration(
            name="calculate",
            description="Evaluate a numeric expression. Use only when the goal needs arithmetic.",
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "Arithmetic using numbers and + - * / // % **."},
                    "step_id": {"type": "integer"},
                    "reason": _reason_schema(),
                },
                "required": ["expression", "reason"],
            },
        ),
        types.FunctionDeclaration(
            name="update_plan",
            description="Replace the remaining plan after new information changes what should happen next.",
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "objective": {"type": "string"},
                    "information_needed": {"type": "array", "items": {"type": "string"}},
                    "steps": _PLAN_SCHEMA["properties"]["steps"],
                    "reason": _reason_schema(),
                },
                "required": ["steps", "reason"],
            },
        ),
        types.FunctionDeclaration(
            name="generate_report",
            description="Write the final structured research report from evidence already collected.",
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "research_objective": {"type": "string"},
                    "summary": {"type": "string"},
                    "main_findings": {"type": "array", "items": {"type": "string"}},
                    "detailed_analysis": {"type": "string"},
                    "important_observations": {"type": "array", "items": {"type": "string"}},
                    "source_references": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "title": {"type": "string"},
                                "url": {"type": "string"},
                            },
                            "required": ["title", "url"],
                        },
                    },
                    "tools_used": {"type": "array", "items": {"type": "string"}},
                    "tasks_completed": {"type": "array", "items": {"type": "string"}},
                    "failed_or_incomplete_tasks": {"type": "array", "items": {"type": "string"}},
                    "limitations": {"type": "array", "items": {"type": "string"}},
                    "final_conclusion": {"type": "string"},
                    "reason": _reason_schema(),
                },
                "required": [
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
                    "reason",
                ],
            },
        ),
    ]
    return types.Tool(function_declarations=declarations)


def json_ready(value: Any, limit: int = 6000) -> Any:
    """Make a tool payload safe to send back to the model."""
    if isinstance(value, dict):
        return {str(key): json_ready(item, limit) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_ready(item, limit) for item in value]
    if isinstance(value, str):
        return value[:limit]
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    return str(value)[:limit]


class GeminiClient:
    """Manual function calling against the Google Gen AI SDK."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        if not settings.gemini_api_key:
            raise ToolError(
                ErrorType.LLM_FAILURE,
                "GEMINI_API_KEY is not configured. Add it to the .env file.",
                "llm",
                recoverable=False,
            )
        timeout_ms = int(settings.llm_timeout_seconds * 1000)
        self._client = genai.Client(
            api_key=settings.gemini_api_key,
            http_options=types.HttpOptions(timeout=timeout_ms),
        )
        self._tool = tool_declarations()
        self.contents: list[types.Content] = []
        self._open_calls: list[Any] = []

    def create_plan(self, goal: str) -> dict[str, Any]:
        config_kwargs: dict[str, Any] = {
            "system_instruction": _PLAN_INSTRUCTION,
            "temperature": 0.2,
            "response_mime_type": "application/json",
        }
        if _supports("response_json_schema"):
            config_kwargs["response_json_schema"] = _PLAN_SCHEMA
        elif _supports("response_schema"):
            config_kwargs["response_schema"] = _PLAN_SCHEMA
        response = self._generate(
            [types.Content(role="user", parts=[types.Part.from_text(text=f"Create a plan for this goal:\n{goal}")])],
            types.GenerateContentConfig(**config_kwargs),
        )
        return json_from_model_text(response.text or "")

    def begin(self, goal: str, plan: dict[str, Any]) -> None:
        self.contents = [
            types.Content(
                role="user",
                parts=[
                    types.Part.from_text(
                        text=(
                            f"User goal:\n{goal}\n\nInitial plan:\n{json.dumps(plan, ensure_ascii=False)}\n\n"
                            "Choose the first tool."
                        )
                    )
                ],
            )
        ]
        self._open_calls = []

    def next_action(self) -> ModelDecision:
        response = self._generate(self.contents, self._action_config())
        self._remember_model_turn(response)
        calls = list(response.function_calls or [])
        self._open_calls = calls
        if not calls:
            return ModelDecision(None, {}, (response.text or "").strip())
        call = calls[0]
        arguments = dict(call.args or {})
        return ModelDecision(str(call.name), arguments, "")

    def observe_tool(self, name: str, payload: dict[str, Any]) -> None:
        safe_payload = json_ready(payload)
        parts: list[types.Part] = []
        matched = False
        for call in self._open_calls:
            if not matched and call.name == name:
                parts.append(self._response_part(call, safe_payload))
                matched = True
            else:
                parts.append(
                    self._response_part(
                        call,
                        {
                            "status": "error",
                            "error_type": "validation",
                            "message": "Only one tool is executed per turn. Call it again if it is still needed.",
                        },
                    )
                )
        if not parts:
            parts.append(
                types.Part(function_response=types.FunctionResponse(name=name or "unknown", response=safe_payload))
            )
        self._open_calls = []
        # The Gemini API accepts only "user" and "model" roles; tool results are sent as "user".
        self.contents.append(types.Content(role="user", parts=parts))

    def observe_message(self, text: str) -> None:
        self.contents.append(types.Content(role="user", parts=[types.Part.from_text(text=text)]))

    def request_final_report(self, note: str) -> ModelDecision:
        self.observe_message(note)
        return self.next_action()

    def _action_config(self) -> types.GenerateContentConfig:
        kwargs: dict[str, Any] = {
            "system_instruction": _AGENT_INSTRUCTION,
            "tools": [self._tool],
            "temperature": 0.2,
        }
        auto = getattr(types, "AutomaticFunctionCallingConfig", None)
        if auto is not None:
            kwargs["automatic_function_calling"] = auto(disable=True)
        return types.GenerateContentConfig(**kwargs)

    def _generate(self, contents: list[types.Content], config: types.GenerateContentConfig) -> Any:
        last_error: Exception | None = None
        for attempt in range(2):
            try:
                response = self._client.models.generate_content(
                    model=self.settings.gemini_model,
                    contents=contents,
                    config=config,
                )
            except Exception as exc:
                last_error = exc
                if attempt == 0 and _transient(exc):
                    continue
                raise ToolError(
                    ErrorType.LLM_FAILURE,
                    f"The language model request failed ({_public_error(exc, self.settings.gemini_api_key)}).",
                    "llm",
                    recoverable=False,
                ) from exc
            if not getattr(response, "candidates", None):
                raise ToolError(
                    ErrorType.LLM_FAILURE,
                    "The language model returned no candidates.",
                    "llm",
                    recoverable=True,
                )
            return response
        raise ToolError(
            ErrorType.LLM_FAILURE,
            f"The language model request failed ({_public_error(last_error, self.settings.gemini_api_key)}).",
            "llm",
            recoverable=False,
        )

    def _remember_model_turn(self, response: Any) -> None:
        candidate = response.candidates[0]
        content = getattr(candidate, "content", None)
        if content is not None:
            self.contents.append(content)

    @staticmethod
    def _response_part(call: Any, payload: dict[str, Any]) -> types.Part:
        """Build the function-response part for a call.

        Part.from_function_response() does not accept every field across SDK versions
        (for example `id`), so the underlying FunctionResponse type is built directly.
        """
        call_id = getattr(call, "id", None)
        response = types.FunctionResponse(name=call.name, response=payload, id=call_id or None)
        return types.Part(function_response=response)


def _supports(field_name: str) -> bool:
    fields = getattr(types.GenerateContentConfig, "model_fields", None)
    if isinstance(fields, dict):
        return field_name in fields
    return hasattr(types.GenerateContentConfig, field_name)


def _transient(exc: Exception) -> bool:
    text = str(exc).lower()
    return any(token in text for token in ("timeout", "429", "500", "502", "503", "504", "unavailable"))


def _public_error(exc: Exception | None, secret: str) -> str:
    """Safe, useful description of an SDK error: class, HTTP code/status and API message."""
    if exc is None:
        return "unknown error"
    parts = [exc.__class__.__name__]
    code = getattr(exc, "code", None)
    status = getattr(exc, "status", None)
    message = getattr(exc, "message", None) or str(exc)
    if code:
        parts.append(f"HTTP {code}")
    if status:
        parts.append(str(status))
    parts.append(" ".join(str(message).split())[:220])
    return str(redact(": ".join(parts), [secret]))[:400]
