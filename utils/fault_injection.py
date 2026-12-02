"""One-shot fault injection used only for the recovery demonstration.

The first web search raises a simulated timeout. The latch then disarms, so the
next search is a real request. Nothing produced here is treated as research data.
"""

from __future__ import annotations

from utils.error_handler import ErrorType, ToolError


class FaultInjector:
    """Holds the test-mode latch. Production runs leave it disarmed."""

    def __init__(self) -> None:
        self.armed = False
        self.fired = False

    def arm_search_timeout(self) -> None:
        self.armed = True
        self.fired = False

    def check_search(self) -> None:
        if not self.armed or self.fired:
            return
        self.fired = True
        self.armed = False
        raise ToolError(
            error_type=ErrorType.TIMEOUT,
            message=(
                "Simulated web-search timeout (test mode). "
                "No search request was sent. Retry the search to continue."
            ),
            tool_name="web_search",
            recoverable=True,
            simulated=True,
        )
