"""Four background events stay distinct in one log.

tool_repaired, sample_added, weights_produced, and weights_live are different
facts. Writing shipped=true does not emit weights_produced or weights_live.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from .settings import state_dir

SHANGHAI = ZoneInfo("Asia/Shanghai")

TOOL_REPAIRED = "tool_repaired"
SAMPLE_ADDED = "sample_added"
WEIGHTS_PRODUCED = "weights_produced"
WEIGHTS_LIVE = "weights_live"
WEIGHTS_ROLLED_BACK = "weights_rolled_back"

_KNOWN = {
    TOOL_REPAIRED,
    SAMPLE_ADDED,
    WEIGHTS_PRODUCED,
    WEIGHTS_LIVE,
    WEIGHTS_ROLLED_BACK,
}


def events_path() -> Path:
    return state_dir() / "events.jsonl"


def log_event(event: str, **detail: Any) -> dict[str, Any]:
    if event not in _KNOWN:
        raise ValueError(f"unknown pocket event: {event}")
    row = {
        "event": event,
        "recorded_at": datetime.now(SHANGHAI).strftime("%Y-%m-%d %H:%M:%S %Z"),
        **detail,
    }
    path = events_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return row


def load_events(path: Path | None = None) -> list[dict[str, Any]]:
    src = path or events_path()
    if not src.exists():
        return []
    rows = []
    for line in src.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def events_named(event: str, path: Path | None = None) -> list[dict[str, Any]]:
    return [row for row in load_events(path) if row.get("event") == event]
