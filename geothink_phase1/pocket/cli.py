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
import sys
from pathlib import Path


def _print(payload: dict) -> None:
    print(json.dumps(payload, ensure_ascii=False, indent=2))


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
        from geothink_phase1.pocket.eval_heldout import evaluate_loaded_models

        report = evaluate_loaded_models(args.live, args.candidate)
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        _print({"report": str(args.report), "reason": report.get("reason"), "ship": report.get("ship")})
        return 0 if report.get("produced_by_eval") else 2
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
