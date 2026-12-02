"""Command-line entry point for the autonomous research agent."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent import build_orchestrator, load_settings  # noqa: E402
from utils.error_handler import ToolError  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the autonomous AI research agent.")
    parser.add_argument("goal", help="Natural-language research goal.")
    parser.add_argument(
        "--demo-failure",
        action="store_true",
        help="Simulate one web-search timeout, then let the agent retry for real.",
    )
    parser.add_argument("--max-iterations", type=int, default=None, help="Override the iteration cap (1-20).")
    parser.add_argument(
        "--save-transcript",
        metavar="FILE",
        default=None,
        help="Also write everything printed to FILE (used to capture real execution transcripts).",
    )
    args = parser.parse_args(argv)

    # Windows consoles default to a legacy code page; reports contain non-ASCII text.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    settings = load_settings()
    if args.max_iterations is not None:
        settings = settings.with_overrides(max_agent_iterations=max(1, min(20, args.max_iterations)))
    if not settings.gemini_api_key or not settings.tavily_api_key:
        print("Add GEMINI_API_KEY and TAVILY_API_KEY to the .env file before running.", file=sys.stderr)
        return 2

    try:
        orchestrator = build_orchestrator(settings, demo_failure=args.demo_failure)
    except ToolError as exc:
        print(f"Could not start the agent: {exc.message}", file=sys.stderr)
        return 2

    transcript = _Tee(args.save_transcript) if args.save_transcript else None
    try:
        print(f"Goal: {args.goal}")
        print(f"Mode: {'induced-failure demo (one simulated search timeout)' if args.demo_failure else 'normal'}")
        print(f"Model: {settings.gemini_model}   Max iterations: {settings.max_agent_iterations}")
        print(f"Log file: {orchestrator.logger.path}")
        report = None
        for event in orchestrator.run(args.goal):
            _print_event(event)
            if event.type == "report":
                report = event.data.get("report")
        if report is None:
            return 1
        print("\nMarkdown report:", report.get("markdown_path"))
        print("JSON report:", report.get("json_path"))
        return 0
    finally:
        if transcript is not None:
            transcript.close()


class _Tee:
    """Copy stdout to a file for the lifetime of one run. Only printed output is saved."""

    def __init__(self, path: str) -> None:
        self._console = sys.stdout
        self._handle = open(path, "w", encoding="utf-8")  # noqa: SIM115 - closed in close()
        sys.stdout = self  # type: ignore[assignment]

    def write(self, text: str) -> int:
        self._console.write(text)
        return self._handle.write(text)

    def flush(self) -> None:
        self._console.flush()
        self._handle.flush()

    def close(self) -> None:
        sys.stdout = self._console
        self._handle.close()


def _print_event(event: object) -> None:
    event_type = getattr(event, "type", "")
    message = getattr(event, "message", "")
    data = getattr(event, "data", {}) or {}
    if event_type == "plan":
        print("\nPLAN")
        print(json.dumps(data.get("plan"), indent=2, ensure_ascii=False))
        if data.get("reason"):
            print("Revision reason:", data["reason"])
        return
    if event_type == "tool_start":
        print(f"\nTOOL {data.get('tool')}  status=running")
        print("Reason:", data.get("reason"))
        if data.get("arguments"):
            print("Input:", json.dumps(data["arguments"], ensure_ascii=False))
        return
    if event_type == "tool_result":
        print(f"TOOL {data.get('tool')}  status=ok")
        print(message)
        return
    if event_type == "error":
        simulated = " simulated" if data.get("simulated") else ""
        print(f"ERROR{simulated} [{data.get('error_type', 'unknown')}]: {message}")
        return
    if event_type == "recovery":
        print(f"RECOVERY: {message}")
        return
    if event_type == "report":
        print("\nFINAL REPORT\n")
        print(data.get("report", {}).get("markdown", ""))
        return
    if event_type == "finished":
        print(f"\nSTATUS: {data.get('status')} — {message}")
        return
    print(f"{event_type.upper()}: {message}")


if __name__ == "__main__":
    raise SystemExit(main())
