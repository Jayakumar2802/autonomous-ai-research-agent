"""Environment-backed settings. API keys are read here and nowhere else."""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _as_int(name: str, default: int, minimum: int, maximum: int) -> int:
    raw = os.getenv(name, str(default)).strip()
    try:
        value = int(raw)
    except ValueError:
        return default
    return max(minimum, min(maximum, value))


def _as_float(name: str, default: float, minimum: float, maximum: float) -> float:
    raw = os.getenv(name, str(default)).strip()
    try:
        value = float(raw)
    except ValueError:
        return default
    return max(minimum, min(maximum, value))


@dataclass(frozen=True)
class Settings:
    """Runtime limits and credentials for one agent run."""

    gemini_api_key: str
    tavily_api_key: str
    gemini_model: str = "gemini-2.5-flash"
    max_agent_iterations: int = 8
    max_tool_retries: int = 2
    search_timeout_seconds: float = 20.0
    page_timeout_seconds: float = 15.0
    llm_timeout_seconds: float = 60.0
    max_search_results: int = 5
    max_page_chars: int = 8000
    project_root: Path = PROJECT_ROOT

    @property
    def log_dir(self) -> Path:
        return self.project_root / "logs"

    @property
    def output_dir(self) -> Path:
        return self.project_root / "outputs"

    def with_overrides(self, **changes: object) -> "Settings":
        return replace(self, **changes)

    @property
    def keys_configured(self) -> bool:
        return bool(self.gemini_api_key and self.tavily_api_key)


def load_settings() -> Settings:
    """Load .env from the project root, then read the process environment."""
    load_dotenv(PROJECT_ROOT / ".env")
    return Settings(
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        tavily_api_key=os.getenv("TAVILY_API_KEY", "").strip(),
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash",
        max_agent_iterations=_as_int("MAX_AGENT_ITERATIONS", 8, 1, 20),
        max_tool_retries=_as_int("MAX_TOOL_RETRIES", 2, 0, 5),
        search_timeout_seconds=_as_float("SEARCH_TIMEOUT_SECONDS", 20, 5, 60),
        page_timeout_seconds=_as_float("PAGE_TIMEOUT_SECONDS", 15, 5, 60),
        llm_timeout_seconds=_as_float("LLM_TIMEOUT_SECONDS", 60, 10, 180),
        max_search_results=_as_int("MAX_SEARCH_RESULTS", 5, 1, 5),
        max_page_chars=_as_int("MAX_PAGE_CHARS", 8000, 500, 20000),
    )
