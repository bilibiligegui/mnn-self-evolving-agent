"""验证过的样本与改进记录。三种改进分开记账；无留出任务证据不得写「小模型能力提高」。"""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Literal
from zoneinfo import ZoneInfo

from .settings import PROJECT_DIR

SHANGHAI = ZoneInfo("Asia/Shanghai")
DEFAULT_SAMPLE_PATH = PROJECT_DIR / "logs" / "pocket_verified_samples.jsonl"
DEFAULT_IMPROVEMENT_PATH = PROJECT_DIR / "logs" / "pocket_improvements.jsonl"

ImprovementKind = Literal["function_fix", "added_example", "updated_weights"]
SampleKind = Literal["summary_review", "tool_error", "function_fix"]

_SECRET_RE = re.compile(
    r"(DEEPSEEK_API_KEY|XAI_API_KEY|API_KEY|Bearer\s+[A-Za-z0-9\-_\.]+)",
    re.IGNORECASE,
)


def _now() -> str:
    return datetime.now(SHANGHAI).strftime("%Y-%m-%d %H:%M:%S %Z")


def redact(text: str) -> str:
    return _SECRET_RE.sub("[REDACTED]", text or "")


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def record_verified_sample(
    *,
    kind: SampleKind,
    payload: dict[str, Any],
    verified_by: str,
    path: Path | None = None,
) -> dict[str, Any]:
    """只收录经过原文核对或测试验证的修正版。禁止写入密钥。"""
    clean = json.loads(redact(json.dumps(payload, ensure_ascii=False)))
    row = {
        "kind": kind,
        "verified_by": verified_by,
        "recorded_at": _now(),
        "payload": clean,
        "for_finetune": True,
        "held_out_eval": False,
    }
    _append_jsonl(path or DEFAULT_SAMPLE_PATH, row)
    return row


def record_improvement(
    kind: ImprovementKind,
    *,
    detail: str,
    path: Path | None = None,
) -> dict[str, Any]:
    row = {
        "kind": kind,
        "detail": redact(detail),
        "recorded_at": _now(),
    }
    _append_jsonl(path or DEFAULT_IMPROVEMENT_PATH, row)
    return row


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def export_samples(dest: Path, *, source: Path | None = None) -> Path:
    rows = load_jsonl(source or DEFAULT_SAMPLE_PATH)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + ("\n" if rows else ""),
        encoding="utf-8",
    )
    return dest


def prompt_examples(kind: SampleKind | None = None, *, source: Path | None = None, limit: int = 5) -> list[dict[str, Any]]:
    rows = load_jsonl(source or DEFAULT_SAMPLE_PATH)
    if kind:
        rows = [r for r in rows if r.get("kind") == kind]
    return rows[-limit:]


def claim_capability_improved(held_out_metrics: dict[str, Any] | None) -> bool:
    """只有在未参与训练的任务上测到提升，才允许对外写「小模型能力提高」。"""
    if not held_out_metrics:
        return False
    if not held_out_metrics.get("held_out"):
        return False
    before = held_out_metrics.get("before")
    after = held_out_metrics.get("after")
    if before is None or after is None:
        return False
    try:
        return float(after) > float(before)
    except (TypeError, ValueError):
        return False
