"""Agent-facing report helpers.

The file writer and citation check live in tools.report_tool. This module is the
piece the orchestrator calls when it needs either the model's report or an
honest trace fallback.
"""

from tools.report_tool import build_trace_report, generate_report, render_markdown

__all__ = ["build_trace_report", "generate_report", "render_markdown"]
