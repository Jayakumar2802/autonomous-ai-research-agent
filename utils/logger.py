"""Readable execution logs. Secret values are redacted before they are written."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


_SECRET_PATTERNS = (
    re.compile(r"AIza[0-9A-Za-z\-_]{20,}"),
    re.compile(r"tvly-[A-Za-z0-9\-_]{8,}"),
    re.compile(r"(?i)bearer\s+[A-Za-z0-9\-_\.]+"),
    re.compile(r"(?i)(api[_-]?key|token|secret)\s*[:=]\s*\S+"),
)


def redact(value: Any, secrets: list[str] | None = None) -> Any:
    """Remove API keys from strings, dicts, and lists."""
    if isinstance(value, dict):
        return {str(key): redact(item, secrets) for key, item in value.items()}
    if isinstance(value, list):
        return [redact(item, secrets) for item in value]
    if not isinstance(value, str):
        return value
    cleaned = value
    for secret in secrets or []:
        if secret:
            cleaned = cleaned.replace(secret, "[REDACTED]")
    for pattern in _SECRET_PATTERNS:
        cleaned = pattern.sub("[REDACTED]", cleaned)
    return cleaned


class ExecutionLogger:
    """Append-only text log for one agent run."""

    def __init__(self, log_dir: Path, secrets: list[str] | None = None) -> None:
        log_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        self.path = log_dir / f"agent_{stamp}.log"
        self.secrets = [item for item in (secrets or []) if item]
        self.path.write_text("Autonomous AI Research Agent execution log\n", encoding="utf-8")

    def event(self, kind: str, **fields: Any) -> None:
        timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        safe_fields = redact(fields, self.secrets)
        body = json.dumps(safe_fields, ensure_ascii=False, default=str)
        line = f"[{timestamp}] {kind}: {body}\n"
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(line)
