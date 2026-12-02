"""验证过的样本与改进记录。三种改进分开记账；无留出任务证据不得写「小模型能力提高」。

样本要能直接用于微调：任务类型、必要输入、小模型原输出、核对后的目标、核对依据、来源模型版本。
同一错误不重复入库。摘要修正必须能在原始对话里找到数字、否定和用户更正。
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Literal
from zoneinfo import ZoneInfo

from .events import SAMPLE_ADDED, log_event
from .settings import state_dir

SHANGHAI = ZoneInfo("Asia/Shanghai")

ImprovementKind = Literal["function_fix", "added_example", "updated_weights"]
SampleKind = Literal["summary_review", "tool_error", "function_fix"]

_SECRET_RE = re.compile(
    r"(DEEPSEEK_API_KEY|XAI_API_KEY|API_KEY|Bearer\s+[A-Za-z0-9\-_\.]+)",
    re.IGNORECASE,
)
_NUMBER_RE = re.compile(r"(?<![\w.])(-?\d+(?:\.\d+)?)(?![\w.])")
_NEGATION_RE = re.compile(r"不是|并非|不要|没有|别|不能|不会|勿")
_NEGATED_NUMBER_RE = re.compile(r"(?:不是|并非|不要|没有)\s*(-?\d+(?:\.\d+)?)")


def _now() -> str:
    return datetime.now(SHANGHAI).strftime("%Y-%m-%d %H:%M:%S %Z")


def sample_log_path() -> Path:
    return state_dir() / "verified_samples.jsonl"


def improvement_log_path() -> Path:
    return state_dir() / "improvements.jsonl"


def redact(text: str) -> str:
    return _SECRET_RE.sub("[REDACTED]", text or "")


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def numbers_in(text: str) -> list[str]:
    return _NUMBER_RE.findall(text or "")


def _states_number_without_negation(summary: str, num: str) -> bool:
    for match in re.finditer(re.escape(num), summary or ""):
        start = max(0, match.start() - 8)
        window = summary[start : match.end()]
        if not _NEGATION_RE.search(window):
            return True
    return False


def check_summary_fidelity(original: str, summary: str) -> tuple[bool, str]:
    """摘要里的数字必须来自原文；被否定的数字不能在摘要里变成肯定事实。"""
    if not summary or not original:
        return False, "empty"
    original_numbers = set(numbers_in(original))
    for num in numbers_in(summary):
        if num not in original_numbers:
            return False, f"number_not_in_dialogue:{num}"
    for match in _NEGATED_NUMBER_RE.finditer(original):
        num = match.group(1)
        if num and _states_number_without_negation(summary, num):
            return False, f"dropped_negation:{num}"
    return True, "ok"


def _dedupe_key(row: dict[str, Any]) -> str:
    blob = {
        "kind": row.get("kind"),
        "task_family": row.get("task_family") or "",
        "task_type": row.get("task_type") or "",
        "model_output": row.get("model_output"),
        "target_output": row.get("target_output"),
        "verification_basis": row.get("verification_basis") or row.get("verified_by") or "",
    }
    raw = json.dumps(blob, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def record_verified_sample(
    *,
    kind: SampleKind,
    payload: dict[str, Any],
    verified_by: str,
    path: Path | None = None,
    task_type: str = "",
    inputs: Any = None,
    model_output: Any = None,
    target_output: Any = None,
    verification_basis: str = "",
    source_model_version: str = "",
    session_id: str = "",
    task_family: str = "",
    schedule: bool | None = None,
) -> dict[str, Any]:
    """只收录经过原文核对或测试验证的修正版。禁止写入密钥。相同错误只保留一条。"""
    clean = json.loads(redact(json.dumps(payload, ensure_ascii=False, default=str)))
    if not source_model_version:
        source_model_version = _source_model_version()
    row = {
        "kind": kind,
        "task_type": task_type or kind,
        "inputs": inputs if inputs is not None else clean,
        "model_output": model_output,
        "target_output": target_output,
        "verification_basis": verification_basis or verified_by,
        "source_model_version": source_model_version,
        "session_id": session_id,
        "task_family": task_family or task_type or kind,
        "verified_by": verified_by,
        "recorded_at": _now(),
        "payload": clean,
        "for_finetune": True,
        "held_out_eval": False,
    }
    row["dedupe_key"] = _dedupe_key(row)
    dest = path or sample_log_path()
    for existing in load_jsonl(dest):
        if existing.get("dedupe_key") == row["dedupe_key"]:
            existing["duplicate"] = True
            return existing
    _append_jsonl(dest, row)
    log_event(
        SAMPLE_ADDED,
        kind=kind,
        task_family=row["task_family"],
        dedupe_key=row["dedupe_key"],
        source_model_version=source_model_version,
    )
    if schedule is None:
        schedule = path is None
    if schedule:
        _schedule_training(dest)
    return row


def _source_model_version() -> str:
    try:
        from .mnn_backend import active_version_id

        return active_version_id()
    except Exception:
        return "unloaded"


def _schedule_training(path: Path) -> None:
    try:
        from .train import maybe_schedule_training

        maybe_schedule_training(path)
    except Exception:
        return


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
    _append_jsonl(path or improvement_log_path(), row)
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
    rows = load_jsonl(source or sample_log_path())
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + ("\n" if rows else ""),
        encoding="utf-8",
    )
    return dest


def prompt_examples(kind: SampleKind | None = None, *, source: Path | None = None, limit: int = 5) -> list[dict[str, Any]]:
    rows = load_jsonl(source or sample_log_path())
    if kind:
        rows = [r for r in rows if r.get("kind") == kind]
    return rows[-limit:]


def claim_capability_improved(held_out_metrics: dict[str, Any] | None) -> bool:
    """只有在未参与训练的任务上测到提升，才允许对外写「小模型能力提高」。

    这只是账本判断。它不代表评测程序跑过，也不代表权重大小已经切换。
    """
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
