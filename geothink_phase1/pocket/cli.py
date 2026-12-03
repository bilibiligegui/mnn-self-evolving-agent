"""最小复现入口。

  python -m geothink_phase1.pocket.cli generate-tool
  python -m geothink_phase1.pocket.cli train --snapshot DIR --output DIR
  python -m geothink_phase1.pocket.cli eval --report FILE
  python -m geothink_phase1.pocket.cli deploy --candidate DIR --report FILE
  python -m geothink_phase1.pocket.cli rollback

对话里的工具生成从 TutorSession.run_turn 进入，不从这里绕过。
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
from pathlib import Path


# 子进程标记。父进程负责接住原生 abort / 段错误，自己不调用 MNN.llm。
_EVAL_CHILD_ENV = "GEOTHINK_POCKET_EVAL_CHILD"
# 测试专用：子进程在加载模型前 abort。产品路径不会设置它。
_EVAL_CRASH_ENV = "GEOTHINK_POCKET_EVAL_CRASH_FOR_TEST"


def _print(payload: dict) -> None:
    print(json.dumps(payload, ensure_ascii=False, indent=2))


def _disable_core_dumps() -> None:
    try:
        import resource

        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    except (ImportError, OSError, ValueError):
        pass


def _write_report(path: Path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _read_report(path: Path) -> dict | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    if "reason" not in data or "before" not in data or "produced_by_eval" not in data:
        return None
    if data.get("produced_by_eval") is True:
        before = data.get("before")
        after = data.get("after")
        if isinstance(before, bool) or not isinstance(before, (int, float)):
            return None
        if isinstance(after, bool) or not isinstance(after, (int, float)):
            return None
    elif data.get("before") is not None:
        return None
    return data


def _signal_name(returncode: int) -> str:
    if returncode >= 0:
        return ""
    try:
        return signal.Signals(-returncode).name
    except ValueError:
        return str(-returncode)


def _emit(report_path: Path, report: dict) -> None:
    _print({"report": str(report_path), "reason": report.get("reason"), "ship": report.get("ship")})


def _eval_in_this_process(live: Path | None, candidate: Path, report_path: Path) -> int:
    _disable_core_dumps()
    if os.environ.get(_EVAL_CRASH_ENV) == "abort":
        os.abort()
    from geothink_phase1.pocket.eval_heldout import evaluate_loaded_models, model_unavailable_report

    try:
        report = evaluate_loaded_models(live, candidate)
    except Exception as exc:
        report = model_unavailable_report({"error": type(exc).__name__})
    if not isinstance(report, dict):
        report = model_unavailable_report({"error": "report_not_object"})
    _write_report(report_path, report)
    _emit(report_path, report)
    return 0 if report.get("produced_by_eval") else 2


def _eval_in_child(live: Path | None, candidate: Path, report_path: Path) -> int:
    """父进程不加载 MNN。子进程被信号杀掉时，仍写出 model_unavailable，退出码 2。"""
    from geothink_phase1.pocket.eval_heldout import model_unavailable_report

    _disable_core_dumps()
    cmd = [
        sys.executable,
        "-m",
        "geothink_phase1.pocket.cli",
        "eval",
        "--candidate",
        str(candidate),
        "--report",
        str(report_path),
    ]
    if live is not None:
        cmd.extend(["--live", str(live)])
    env = os.environ.copy()
    env[_EVAL_CHILD_ENV] = "1"
    try:
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
    except OSError as exc:
        report = model_unavailable_report({"spawn": type(exc).__name__})
        _write_report(report_path, report)
        _emit(report_path, report)
        return 2
    crashed = proc.returncode < 0 or proc.returncode not in (0, 2)
    report = None if crashed else _read_report(report_path)
    if report is None:
        report = model_unavailable_report(
            {
                "native_crash": proc.returncode < 0,
                "returncode": proc.returncode,
                "signal": _signal_name(proc.returncode),
            }
        )
        _write_report(report_path, report)
        _emit(report_path, report)
        _forward_child_logs(proc)
        return 2
    # 父进程只在 stdout 打一份 JSON。MNN 会把设备信息打到子进程 stdout。
    _emit(report_path, report)
    _forward_child_logs(proc)
    return 0 if report.get("produced_by_eval") and proc.returncode == 0 else 2


def _forward_child_logs(proc: subprocess.CompletedProcess[str]) -> None:
    if proc.stdout:
        try:
            json.loads(proc.stdout)
        except json.JSONDecodeError:
            sys.stderr.write(proc.stdout)
    if proc.stderr:
        sys.stderr.write(proc.stderr)


def _run_eval_command(live: Path | None, candidate: Path, report: Path) -> int:
    candidate = Path(candidate).expanduser().resolve()
    report = Path(report).expanduser().resolve()
    live_path = Path(live).expanduser().resolve() if live is not None else None
    if os.environ.get(_EVAL_CHILD_ENV) == "1":
        return _eval_in_this_process(live_path, candidate, report)
    return _eval_in_child(live_path, candidate, report)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="GeoThink pocket tool, train, eval, deploy, rollback")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("generate-tool", help="跑一轮已排队的缺工具后台任务")

    train = sub.add_parser("train", help="用快照微调并导出 MNN。缺依赖时失败，不复制 INT4 包。")
    train.add_argument("--snapshot", type=Path, required=True)
    train.add_argument("--output", type=Path, required=True)
    train.add_argument("--base", type=Path, default=None)

    ev = sub.add_parser("eval", help="留出评测。模型不可用时不写分数。")
    ev.add_argument("--candidate", type=Path, required=True)
    ev.add_argument("--live", type=Path, default=None)
    ev.add_argument("--report", type=Path, required=True)

    dep = sub.add_parser("deploy", help="只在评测报告可发布且试加载成功时切换")
    dep.add_argument("--candidate", type=Path, required=True)
    dep.add_argument("--report", type=Path, required=True)
    dep.add_argument("--version", default="")

    sub.add_parser("rollback", help="恢复上一份稳定权重")

    args = parser.parse_args(argv)
    if args.cmd == "generate-tool":
        from geothink_phase1.pocket.background import join_background
        from geothink_phase1.pocket.demand import resume_incomplete_demands, run_production_for_key

        keys = resume_incomplete_demands()
        results = [run_production_for_key(key) for key in keys]
        _print({"keys": keys, "results": [_public_result(item) for item in results]})
        join_background(0.1)
        return 0
    if args.cmd == "train":
        from geothink_phase1.pocket.train import run_training

        result = run_training(snapshot=args.snapshot, output_dir=args.output, base_weights=args.base)
        _print(result)
        return 0 if result.get("ok") else 2
    if args.cmd == "eval":
        return _run_eval_command(args.live, args.candidate, args.report)
    if args.cmd == "deploy":
        from geothink_phase1.pocket.deploy import publish_candidate

        report = json.loads(args.report.read_text(encoding="utf-8"))
        result = publish_candidate(args.candidate, report, version_id=args.version)
        _print(result)
        return 0 if result.get("switched") else 2
    if args.cmd == "rollback":
        from geothink_phase1.pocket.deploy import rollback

        result = rollback()
        _print(result)
        return 0 if result.get("rolled_back") else 2
    return 2


def _public_result(item: dict) -> dict:
    return {key: item.get(key) for key in ("status", "reason", "registered", "shipped", "ship_reason")}


if __name__ == "__main__":
    sys.exit(main())
