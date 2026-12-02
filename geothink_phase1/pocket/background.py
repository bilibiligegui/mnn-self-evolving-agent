"""后台流程：补工具、核对修正、留出评测后再决定是否更换提示或模型。

在线回答返回之前不得等待这里的编译、测试或评测。
"""

from __future__ import annotations

import threading
from typing import Any, Callable

from .learning import check_summary_fidelity, claim_capability_improved, record_verified_sample

_lock = threading.Lock()
_signals: list[dict[str, Any]] = []
_jobs: list[tuple[Any, ...]] = []
_threads: list[threading.Thread] = []
_shipped: list[dict[str, Any]] = []
_queued_keys: set[str] = set()
_epoch = 0


def current_epoch() -> int:
    with _lock:
        return _epoch


def reset_background() -> None:
    global _epoch
    with _lock:
        _epoch += 1
    join_background(timeout=0.2)
    with _lock:
        _signals.clear()
        _jobs.clear()
        _threads.clear()
        _shipped.clear()
        _queued_keys.clear()


def note_missing_tool(
    name: str,
    message: str,
    *,
    arguments: dict[str, Any] | None = None,
    thread_id: str = "",
) -> None:
    """记下一次「没有合适工具」。重复需求在后台生成，不在这个回合里编译。"""
    with _lock:
        _signals.append(
            {
                "kind": "missing_tool",
                "tool": name or "",
                "message": message or "",
                "arguments": arguments or {},
            }
        )
    from .demand import record_missing_tool

    key = record_missing_tool(name, message, arguments=arguments, thread_id=thread_id)
    if not key:
        return
    with _lock:
        if key in _queued_keys:
            return
        _queued_keys.add(key)
        _jobs.append(("missing_tool", key))


def note_cloud_demand(message: str, *, thread_id: str = "") -> None:
    """Pocket 选择了 use_cloud。只入队，不在回合里调用模型做需求分析。"""
    from .demand import record_cloud_demand

    if not record_cloud_demand(message, thread_id=thread_id):
        return
    with _lock:
        if "analyze_demands" in _queued_keys:
            return
        _queued_keys.add("analyze_demands")
        _jobs.append(("analyze_demands",))


def enqueue_demand_job(key: str) -> None:
    with _lock:
        if key in _queued_keys:
            return
        _queued_keys.add(key)
        _jobs.append(("missing_tool", key))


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

    epoch = current_epoch()

    def _run() -> None:
        try:
            if epoch != current_epoch():
                return
            if job[0] == "callable":
                job[1]()
            elif job[0] == "missing_tool":
                from .demand import run_production_for_key

                run_production_for_key(str(job[1]))
                if epoch != current_epoch():
                    from .tools import discard_tool

                    discard_tool(str(job[1]))
            elif job[0] == "analyze_demands":
                from .demand import run_production_cloud_analysis

                run_production_cloud_analysis()
            else:
                # 旧的薄记录没有规格，也不能再假装已经生成了工具。
                run_background_review(
                    [{"kind": "missing_tool", "tool": job[1], "message": job[2] if len(job) > 2 else ""}]
                )
        except Exception:
            return
        finally:
            with _lock:
                if job[0] == "missing_tool":
                    _queued_keys.discard(str(job[1]))
                elif job[0] == "analyze_demands":
                    _queued_keys.discard("analyze_demands")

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
            faithful, fidelity = check_summary_fidelity(source, quote)
            if not faithful:
                result["rejected_corrections"].append(quote)
                result.setdefault("fidelity_reasons", []).append(fidelity)
                continue
            record_verified_sample(
                kind="summary_review",
                task_type="summary_correction",
                task_family=str(row.get("task_family") or "summary"),
                session_id=str(row.get("session_id") or ""),
                inputs={"original": source},
                model_output=row.get("model_output"),
                target_output=quote,
                verification_basis="original_dialogue",
                payload={
                    "quote": quote,
                    "original": source,
                    "model_output": row.get("model_output"),
                    "fidelity": fidelity,
                },
                verified_by="original_dialogue",
                path=row.get("sample_path"),
                schedule=False,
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
