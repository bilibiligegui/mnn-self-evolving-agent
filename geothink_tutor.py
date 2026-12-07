#!/usr/bin/env python3
"""GeoThink 第一阶段终端对话入口。"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# 保证以脚本方式运行时能导入 geothink_phase1
PROJECT_DIR = Path(__file__).resolve().parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from geothink_phase1.config import (  # noqa: E402
    DEEPSEEK_API_KEY_ENV,
    DEFAULT_LOG_PATH,
    DEFAULT_STUDENT_ID,
)
# 终端试跑仍用研究仓库里的内存 SQLite 准入。网站生产路径不导入它。
import geothink_phase1.admission  # noqa: E402,F401
from geothink_phase1.graph import TutorSession  # noqa: E402


def _parse_env_verify(value: str | None) -> bool | None:
    if value is None or value.strip() == "":
        return None
    text = value.strip().lower()
    if text in {"1", "true", "t", "yes", "y", "on", "verify"}:
        return True
    if text in {"0", "false", "f", "no", "n", "off", "no-verify", "no_verify"}:
        return False
    raise ValueError(f"无法解析 GEOTHINK_VERIFY={value!r}，请使用 1/0 或 true/false。")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="GeoThink 对话式几何教学助手（第一阶段：单轮教学）",
    )
    verify = parser.add_mutually_exclusive_group()
    verify.add_argument(
        "--verify",
        dest="verify_enabled",
        action="store_true",
        help="开启验证（默认）",
    )
    verify.add_argument(
        "--no-verify",
        dest="verify_enabled",
        action="store_false",
        help="关闭验证：跳过验证与返工，由主助手组织草稿后直接回复",
    )
    parser.set_defaults(verify_enabled=None)
    parser.add_argument("--student-id", default=DEFAULT_STUDENT_ID, help="学生标识，第一阶段默认 default")
    parser.add_argument("--thread-id", default=None, help="会话线程 ID，默认自动生成")
    parser.add_argument(
        "--log-path",
        default=str(DEFAULT_LOG_PATH),
        help="评测 JSONL 路径（默认 logs/geothink_runs.jsonl）",
    )
    return parser


def resolve_verify_enabled(cli_value: bool | None) -> bool:
    if cli_value is not None:
        return cli_value
    env_value = _parse_env_verify(os.environ.get("GEOTHINK_VERIFY"))
    if env_value is not None:
        return env_value
    return True


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    verify_enabled = resolve_verify_enabled(args.verify_enabled)
    has_key = bool(os.environ.get(DEEPSEEK_API_KEY_ENV, "").strip())
    session = TutorSession(
        verify_enabled=verify_enabled,
        student_id=args.student_id,
        thread_id=args.thread_id,
        log_path=args.log_path,
    )

    mode = "开验证" if verify_enabled else "关验证"
    print("GeoThink 几何教学助手（第一阶段）")
    print(f"验证：{mode}    输入 quit 或 Ctrl-D 结束。")
    if not has_key:
        print(f"未检测到环境变量 {DEEPSEEK_API_KEY_ENV}，本轮调用会提示重试。")
    print()

    while True:
        try:
            line = input("学生> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not line:
            continue
        if line.lower() in {"quit", "exit", "q"}:
            return 0
        state = session.run_turn(line)
        error = state.get("api_error")
        if error:
            print(f"系统> {error}")
        else:
            print(f"老师> {state.get('reply_text') or ''}")
        print()


if __name__ == "__main__":
    raise SystemExit(main())
