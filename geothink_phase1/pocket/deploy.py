"""评测和加载都通过之后，才切换在线会话。账本上的 shipped 字段不会触发切换。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .eval_heldout import METRICS
from .mnn_backend import probe_package, rollback_live, switch_live
from .settings import ship_min_delta, ship_min_samples


def report_is_shippable(report: dict[str, Any] | None) -> tuple[bool, str]:
    if not isinstance(report, dict):
        return False, "eval_not_run"
    if not report.get("produced_by_eval"):
        return False, "eval_not_run"
    counts = report.get("sample_counts") or {}
    try:
        held = int(counts.get("held_out") or 0)
    except (TypeError, ValueError):
        return False, "scores_missing"
    if held < ship_min_samples():
        return False, "too_few_held_out"
    by_metric = counts.get("by_metric") or {}
    for name in METRICS:
        try:
            count = int(by_metric.get(name) or 0)
        except (TypeError, ValueError):
            return False, f"missing_metric:{name}"
        if count < 1:
            return False, f"missing_metric:{name}"
    if report.get("before") is None or report.get("after") is None:
        return False, "scores_missing"
    try:
        before = float(report["before"])
        after = float(report["after"])
    except (TypeError, ValueError):
        return False, "scores_missing"
    if not after > before + ship_min_delta():
        return False, "below_threshold"
    return True, "ok"


def publish_candidate(candidate_dir: Path, report: dict[str, Any], *, version_id: str = "") -> dict[str, Any]:
    ok, reason = report_is_shippable(report)
    if not ok:
        return {"switched": False, "reason": reason}
    candidate_dir = Path(candidate_dir)
    trial = probe_package(candidate_dir)
    if not trial.get("ok"):
        return {"switched": False, "reason": "trial_failed:" + str(trial.get("reason") or "")}
    version = version_id or str(report.get("candidate_version") or candidate_dir.name)
    switched = switch_live(candidate_dir, version)
    return switched


def rollback() -> dict[str, Any]:
    return rollback_live()
