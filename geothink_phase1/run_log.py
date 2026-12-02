"""将本轮 turn_trace 写成 JSONL 评测日志，不进入可见历史，也不代替 Store。"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import uuid4
from zoneinfo import ZoneInfo

from .config import DEFAULT_LOG_PATH
from .state import TutorState

SHANGHAI = ZoneInfo("Asia/Shanghai")


def now_iso() -> str:
    return datetime.now(SHANGHAI).isoformat()


def new_turn_id() -> str:
    ts = datetime.now(SHANGHAI).strftime("%Y%m%dT%H%M%S")
    return f"{ts}-{uuid4().hex[:8]}"


def append_run_log(
    state: TutorState,
    *,
    turn_id: str,
    thread_id: str,
    log_path: Path | str | None = None,
) -> Path:
    path = Path(log_path) if log_path else DEFAULT_LOG_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    traces = list(state.get("turn_trace") or [])
    total = sum(int(item.get("elapsed_ms") or 0) for item in traces)
    record: dict[str, Any] = {
        "turn_id": turn_id,
        "thread_id": thread_id,
        "time": now_iso(),
        "verify_enabled": bool(state.get("verify_enabled")),
        "selected_action": state.get("selected_action"),
        "rework_count": int(state.get("rework_count") or 0),
        "calls": traces,
        "total_elapsed_ms": total,
        "api_error": state.get("api_error"),
        "verify_status": state.get("verify_status"),
        "excluded_events": list(state.get("excluded_events") or []),
        "diagnosis_influenced_action": state.get("diagnosis_influenced_action"),
        "recommendation_reason": state.get("recommendation_reason"),
        "last_ask_kind": state.get("last_ask_kind"),
        "pending_probe_item_id": state.get("pending_probe_item_id") or "",
        "probe_streak": int(state.get("probe_streak") or 0),
        "verify_override_reason": state.get("verify_override_reason"),
        "calc_status": state.get("calc_status") or "",
        "claimable_skills": list(((state.get("diagnosis") or {}) or {}).get("claimable_skills") or []),
        "confirmed_gaps": list(((state.get("diagnosis") or {}) or {}).get("confirmed_gaps") or []),
    }
    # 评测日志不得写入密钥；也不把完整内部草稿作为必需字段
    line = json.dumps(record, ensure_ascii=False)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")
    return path
