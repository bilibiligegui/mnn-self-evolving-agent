"""后台流程：补工具、核对修正、留出评测后再决定是否更换提示或模型。

在线回答返回之前不得等待这里的编译、测试或评测。
"""

from __future__ import annotations

import threading
from typing import Any, Callable

from .learning import claim_capability_improved, record_verified_sample

_lock = threading.Lock()
_signals: list[dict[str, Any]] = []
_jobs: list[tuple[Any, ...]] = []
_threads: list[threading.Thread] = []
_shipped: list[dict[str, Any]] = []


def reset_background() -> None:
    join_background(timeout=0.2)
    with _lock:
        _signals.clear()
        _jobs.clear()
        _threads.clear()
        _shipped.clear()


def note_missing_tool(name: str, message: str) -> None:
    """记下一次「没有合适工具」。同类请求再次出现时排进后台，不在这里编译。"""
    with _lock:
        _signals.append({"kind": "missing_tool", "tool": name or "", "message": message or ""})
        similar = [row for row in _signals if row["kind"] == "missing_tool" and row["tool"] == (name or "")]
        if len(similar) >= 2:
            _jobs.append(("missing_tool", name or "", message or ""))


def enqueue_job(fn: Callable[[], None]) -> None:
    with _lock:
        _jobs.append(("callable", fn))


def _pop_job() -> tuple[Any, ...] | None:
    with _lock:
        if not _jobs:
            return None
        return _jobs.pop(0)


def detach_background_review(payload: dict[str, Any] | None = None) -> bool:
    """若有排队的后台工作，在新线程里做。调用方不得 join。"""
    del payload
    job = _pop_job()
    if job is None:
        return False

    def _run() -> None:
        try:
            if job[0] == "callable":
                job[1]()
            else:
                run_background_review(
                    [{"kind": "missing_tool", "tool": job[1], "message": job[2]}]
                )
        except Exception:
            return

    thread = threading.Thread(target=_run, name="geothink-background", daemon=True)
    thread.start()
    with _lock:
        _threads.append(thread)
    return True


def join_background(timeout: float = 2.0) -> None:
    with _lock:
        threads = list(_threads)
    for thread in threads:
        thread.join(timeout)


def verify_against_originals(original_text: str, quote: str) -> bool:
    """修正必须能在原始对话里找到依据，否则不保留。"""
    if not quote or not original_text:
        return False
    return quote in original_text


def consider_ship(held_out_metrics: dict[str, Any] | None) -> dict[str, Any]:
    """没有未参与训练的对话提升时，保留当前提示和模型。"""
    if claim_capability_improved(held_out_metrics):
        return {"shipped": True, "reason": "held_out_gain"}
    return {"shipped": False, "reason": "keep_current"}


def shipped_updates() -> list[dict[str, Any]]:
    with _lock:
        return list(_shipped)


def run_background_review(
    signals: list[dict[str, Any]],
    *,
    codegen: Callable[[Any], Any] | None = None,
    held_out: dict[str, Any] | None = None,
    originals: str = "",
) -> dict[str, Any]:
    """同步执行一轮后台复查，供测试和后台线程调用。不在在线回答里直接调用。"""
    result: dict[str, Any] = {
        "registered": [],
        "kept_failures": [],
        "verified": [],
        "rejected_corrections": [],
        "shipped": False,
        "ship_reason": "keep_current",
    }
    missing = [row for row in signals if row.get("kind") == "missing_tool"]
    spec = next((row.get("spec") for row in missing if row.get("spec") is not None), None)
    if len(missing) >= 2 and spec is not None and codegen is not None:
        outcome = codegen(spec)
        status = getattr(outcome, "status", None) or (outcome or {}).get("status")
        name = getattr(outcome, "name", None) or (outcome or {}).get("name") or getattr(spec, "name", "")
        if status == "accepted":
            register = signals[0].get("register") if signals else None
            if register is None:
                register = next((row.get("register") for row in missing if row.get("register")), None)
            if register is not None:
                register(spec, outcome)
            result["registered"].append(name)
        else:
            result["kept_failures"].append(
                {
                    "name": name,
                    "status": status,
                    "reason": getattr(outcome, "reason", "") or "",
                }
            )
    for row in signals:
        if row.get("kind") != "correction":
            continue
        quote = str(row.get("quote") or "")
        source = originals or str(row.get("original") or "")
        if verify_against_originals(source, quote):
            record_verified_sample(
                kind="summary_review",
                payload={"quote": quote, "original": source},
                verified_by="original_dialogue",
                path=row.get("sample_path"),
            )
            result["verified"].append(quote)
        else:
            result["rejected_corrections"].append(quote)
    decision = consider_ship(held_out)
    result["shipped"] = bool(decision["shipped"])
    result["ship_reason"] = decision["reason"]
    if decision["shipped"]:
        with _lock:
            _shipped.append({"held_out": held_out, "verified": list(result["verified"])})
    return result
