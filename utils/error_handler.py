"""Typed failures the agent can show to the user and send back to the model."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any

import requests


class ErrorType(str, Enum):
    """Stable labels for failures. The model uses these to choose a recovery."""

    TIMEOUT = "timeout"
    NETWORK = "network"
    INVALID_INPUT = "invalid_input"
    EMPTY_RESULTS = "empty_results"
    HTTP_ERROR = "http_error"
    API_ERROR = "api_error"
    VALIDATION = "validation"
    LLM_FAILURE = "llm_failure"


@dataclass
class ToolError(Exception):
    """A handled failure. It is never turned into a fake successful result."""

    error_type: ErrorType
    message: str
    tool_name: str
    recoverable: bool = True
    simulated: bool = False

    def __str__(self) -> str:
        return self.message

    def to_payload(self) -> dict[str, Any]:
        return {
            "status": "error",
            "error_type": self.error_type.value,
            "message": self.message,
            "tool": self.tool_name,
            "recoverable": self.recoverable,
            "simulated": self.simulated,
        }


def classify_request_exception(exc: Exception, tool_name: str) -> ToolError:
    """Map a requests exception onto a typed tool error."""
    if isinstance(exc, requests.Timeout):
        return ToolError(
            ErrorType.TIMEOUT,
            f"{tool_name} timed out before a response arrived.",
            tool_name,
            recoverable=True,
        )
    if isinstance(exc, requests.RequestException):
        return ToolError(
            ErrorType.NETWORK,
            f"{tool_name} could not reach the remote service ({exc.__class__.__name__}).",
            tool_name,
            recoverable=True,
        )
    return ToolError(
        ErrorType.API_ERROR,
        f"{tool_name} failed with an unexpected error ({exc.__class__.__name__}).",
        tool_name,
        recoverable=False,
    )
