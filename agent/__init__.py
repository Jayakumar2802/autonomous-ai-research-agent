"""Build the objects the CLI and Streamlit app share."""

from agent.executor import Executor
from agent.orchestrator import ResearchOrchestrator
from utils.config import Settings, load_settings
from utils.fault_injection import FaultInjector
from utils.logger import ExecutionLogger

__all__ = ["build_orchestrator", "load_settings"]


def build_orchestrator(settings: Settings, demo_failure: bool = False) -> ResearchOrchestrator:
    """Wire the live model, tools, logger, and optional one-shot search failure.

    GeminiClient is imported here, not at module level, so the rest of the package
    (and the mocked unit tests) can be used without the Google SDK installed.
    """
    from agent.llm_client import GeminiClient

    injector = FaultInjector()
    if demo_failure:
        injector.arm_search_timeout()
    logger = ExecutionLogger(
        settings.log_dir,
        secrets=[settings.gemini_api_key, settings.tavily_api_key],
    )
    return ResearchOrchestrator(
        llm=GeminiClient(settings),
        executor=Executor(settings, injector),
        settings=settings,
        logger=logger,
    )
