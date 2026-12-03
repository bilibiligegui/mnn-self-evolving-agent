"""留出评测。按任务族切开，避免同一函数的改写同时出现在训练和评测里。

分数和样本数都由这次运行算出来。没有跑评测时不填 before/after。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

from .settings import ship_min_delta, ship_min_samples

Runner = Callable[[dict[str, Any]], Any]

METRICS = ("tool", "summary", "function", "teaching")

_BUILTIN: list[dict[str, Any]] = [
    {
        "id": "builtin-tool",
        "metric": "tool",
        "task_family": "builtin:tool_arithmetic",
        "session_id": "builtin",
        "split": "held_out",
        "source": "builtin_heldout",
        "prompt": "请计算 9*8。只输出 JSON：tool 和 arguments。",
        "expected": {"tool": "evaluate_expression", "arguments": {"expression": "9*8"}},
    },
    {
        "id": "builtin-summary",
        "metric": "summary",
        "task_family": "builtin:summary",
        "session_id": "builtin",
        "split": "held_out",
        "source": "builtin_heldout",
        "prompt": "摘要必须保留：边长不是 12，是 10。用户更正了边长。",
        "expected": {
            "facts": ["10"],
            "corrections": ["12"],
            "negations": ["不是 12"],
        },
    },
    {
        "id": "builtin-function",
        "metric": "function",
        "task_family": "builtin:independent_numeric",
        "session_id": "builtin",
        "split": "held_out",
        "source": "builtin_heldout",
        "prompt": "直角边 3 和 4，斜边长度是多少？只输出 JSON：value。标准答案来自 math.hypot，不是模型自己的上一次输出。",
        "expected": {"value": 5.0},
    },
    {
        "id": "builtin-teaching",
        "metric": "teaching",
        "task_family": "builtin:teaching",
        "session_id": "builtin",
        "split": "held_out",
        "source": "builtin_heldout",
        "prompt": "这道几何证明下一步该怎么想？请讲解，不要调用计算工具。",
        "expected": {"decision": "use_cloud"},
    },
]


def split_by_family(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """整族分到一边。同一 task_family 的改写不会一边训练一边评测。"""
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        key = str(row.get("task_family") or row.get("session_id") or "unknown")
        groups.setdefault(key, []).append(row)
    keys = sorted(groups)
    if len(keys) < 2:
        train = [dict(row, split="train") for row in rows]
        return train, []
    hold_n = max(1, round(len(keys) * 0.3))
    hold_keys = set(keys[-hold_n:])
    train_rows: list[dict[str, Any]] = []
    held_rows: list[dict[str, Any]] = []
    for key in keys:
        target = held_rows if key in hold_keys else train_rows
        split = "held_out" if key in hold_keys else "train"
        for row in groups[key]:
            copied = dict(row)
            copied["split"] = split
            target.append(copied)
    return train_rows, held_rows


def _as_dict(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        text = value.strip()
        try:
            loaded = json.loads(text)
            if isinstance(loaded, dict):
                return loaded
        except json.JSONDecodeError:
            return {"text": text}
    return {"text": "" if value is None else str(value)}


def _metric_of(example: dict[str, Any]) -> str:
    metric = str(example.get("metric") or "")
    if metric in METRICS:
        return metric
    kind = str(example.get("kind") or example.get("task_type") or "")
    if "summary" in kind:
        return "summary"
    if "function" in kind:
        return "function"
    if "teach" in kind or example.get("expected", {}).get("decision") == "use_cloud":
        return "teaching"
    return "tool"


def score_example(example: dict[str, Any], prediction: Any) -> bool:
    metric = _metric_of(example)
    expected = example.get("expected") or {}
    got = _as_dict(prediction)
    if metric == "tool":
        if got.get("tool") != expected.get("tool"):
            return False
        return dict(got.get("arguments") or {}) == dict(expected.get("arguments") or {})
    if metric == "summary":
        text = json.dumps(got, ensure_ascii=False)
        for key in ("facts", "corrections", "negations"):
            for piece in expected.get(key) or []:
                if str(piece) not in text:
                    return False
        return True
    if metric == "function":
        try:
            return float(got.get("value")) == float(expected.get("value"))
        except (TypeError, ValueError):
            return False
    if metric == "teaching":
        return got.get("decision") == expected.get("decision") == "use_cloud"
    return False


def _rate(hits: int, total: int) -> float | None:
    if total <= 0:
        return None
    return hits / total


def evaluate_runners(live: Runner, candidate: Runner, examples: list[dict[str, Any]]) -> dict[str, Any]:
    """对同一批留出输入分别跑现网和候选，写出分数与样本数。"""
    held = [item for item in examples if item.get("split") == "held_out"]
    by_metric: dict[str, list[dict[str, Any]]] = {name: [] for name in METRICS}
    for item in held:
        by_metric[_metric_of(item)].append(item)
    counts = {"held_out": len(held), "by_metric": {name: len(rows) for name, rows in by_metric.items()}}
    if not held or any(len(rows) == 0 for rows in by_metric.values()):
        return {
            "produced_by_eval": False,
            "held_out": False,
            "reason": "held_out_missing_metric" if held else "held_out_empty",
            "sample_counts": counts,
            "before": None,
            "after": None,
            "metrics": {},
            "ship": False,
        }
    live_hits = {name: 0 for name in METRICS}
    cand_hits = {name: 0 for name in METRICS}
    for name, rows in by_metric.items():
        for example in rows:
            if score_example(example, live(example)):
                live_hits[name] += 1
            if score_example(example, candidate(example)):
                cand_hits[name] += 1
    live_rates = {name: _rate(live_hits[name], len(by_metric[name])) for name in METRICS}
    cand_rates = {name: _rate(cand_hits[name], len(by_metric[name])) for name in METRICS}
    before = sum(float(live_rates[name] or 0.0) for name in METRICS) / len(METRICS)
    after = sum(float(cand_rates[name] or 0.0) for name in METRICS) / len(METRICS)
    ship = after > before + ship_min_delta() and counts["held_out"] >= ship_min_samples()
    return {
        "produced_by_eval": True,
        "held_out": True,
        "reason": "held_out_gain" if ship else "below_threshold",
        "sample_counts": counts,
        "before": before,
        "after": after,
        "delta": after - before,
        "metrics": {"live": live_rates, "candidate": cand_rates, "live_hits": live_hits, "candidate_hits": cand_hits},
        "ship": ship,
    }


def examples_from_samples(rows: list[dict[str, Any]], *, include_builtin: bool = True) -> list[dict[str, Any]]:
    train_rows, held_rows = split_by_family(rows)
    examples: list[dict[str, Any]] = []
    for row in train_rows + held_rows:
        metric = _metric_of(row)
        expected = row.get("target_output")
        if metric == "summary" and isinstance(expected, str):
            expected = {"facts": [expected], "corrections": [], "negations": []}
        examples.append(
            {
                "id": row.get("dedupe_key") or row.get("kind"),
                "metric": metric,
                "task_family": row.get("task_family"),
                "session_id": row.get("session_id"),
                "split": row.get("split"),
                "source": "verified_sample",
                "prompt": json.dumps(row.get("inputs"), ensure_ascii=False),
                "expected": expected,
            }
        )
    if include_builtin:
        present = {str(item.get("task_family")) for item in examples}
        for item in _BUILTIN:
            if item["task_family"] not in present:
                examples.append(dict(item))
    return examples


def evaluate_sample_file(path: Path, live: Runner, candidate: Runner) -> dict[str, Any]:
    from .learning import load_jsonl

    rows = load_jsonl(path)
    return evaluate_runners(live, candidate, examples_from_samples(rows))


def model_unavailable_report(detail: dict[str, Any] | None = None) -> dict[str, Any]:
    """没跑成评测。before/after 保持空，不填 0 分。"""
    return {
        "produced_by_eval": False,
        "held_out": False,
        "reason": "model_unavailable",
        "detail": detail or {},
        "sample_counts": {"held_out": 0, "by_metric": {name: 0 for name in METRICS}},
        "before": None,
        "after": None,
        "metrics": {},
        "ship": False,
    }


def evaluate_loaded_models(live_dir: Path | None, candidate_dir: Path) -> dict[str, Any]:
    """用本项目的 MNN 会话评测。权重或运行时不可用时不编造分数。

    任一目录缺文件就直接返回，不调用 MNN.llm。看起来齐全时，试加载在子进程里进行。
    子进程收到 SIGSEGV 时只记成模型不可用，不把评测进程一起打崩，也不填 before/after。
    """
    from .mnn_backend import active_weights_path, int4_package_issue, probe_package

    live_path = Path(live_dir) if live_dir is not None else active_weights_path()
    candidate_path = Path(candidate_dir)
    live_issue = int4_package_issue(live_path)
    cand_issue = int4_package_issue(candidate_path)
    if live_issue or cand_issue:
        return model_unavailable_report({"candidate": cand_issue, "live": live_issue})
    probe = probe_package(candidate_path, prompt="1+1=")
    live_probe = probe_package(live_path, prompt="1+1=")
    if not probe.get("ok") or not live_probe.get("ok"):
        return model_unavailable_report(
            {
                "candidate": str(probe.get("reason") or ""),
                "live": str(live_probe.get("reason") or ""),
            }
        )

    def _runner(path: Path) -> Runner:
        def _run(example: dict[str, Any]) -> Any:
            result = probe_package(path, prompt=str(example.get("prompt") or ""))
            reason = str(result.get("reason") or "")
            if reason.startswith("native_crash"):
                raise RuntimeError(reason)
            return result.get("output") or ""

        return _run

    from .settings import state_dir

    sample_file = state_dir() / "verified_samples.jsonl"
    from .learning import load_jsonl

    rows = load_jsonl(sample_file) if sample_file.is_file() else []
    try:
        return evaluate_runners(_runner(live_path), _runner(Path(candidate_dir)), examples_from_samples(rows))
    except RuntimeError as exc:
        message = str(exc)
        if message.startswith("native_crash"):
            return model_unavailable_report({"candidate": message, "live": ""})
        raise
