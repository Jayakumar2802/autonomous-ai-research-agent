"""Tool implementations. Each one validates input and raises ToolError on failure."""

from tools.calculator import calculate
from tools.report_tool import generate_report
from tools.web_search import WebSearchTool
from tools.webpage_reader import WebpageReader

__all__ = ["WebSearchTool", "WebpageReader", "calculate", "generate_report"]
