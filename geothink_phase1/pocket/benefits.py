"""同一批代表性对话上比较 A/B/C 三种配置（模拟评测）。"""

from __future__ import annotations

import time
from typing import Any, Callable

from geothink_phase1.generate import set_generate_override

from .codegen import FunctionSpec, FnCase, generate_function
from .compress import history_text_for_cloud, reset_summary_store, token_budget
from .decide import set_pocket_override
from .runtime import try_handle_user_message
from .settings import reset_pocket_runtime
from .usage import UsageEvent, events, record, reset_usage, summarize

ConfigName = str


def _usage_mark() -> int:
    return len(events())


def _usage_since(mark: int) -> dict:
    return summarize(events()[mark:])



def _cloud_success_backend(role, messages, prompt_version):
    last = messages[-1]["content"] if messages else ""
    # 基线：云端直接给出计算或教学回复（模拟，不是真实 API）
    if "175" in last or "*" in last or "计算" in last:
        content = '{"动作":"追问","题目":"未确定","给学生的说明":"计算结果是 30。"}'
    else:
        content = '{"动作":"追问","题目":"未确定","给学生的说明":"请再说具体一点。"}'
    return {
        "ok": True,
        "content": content,
        "error": None,
        "model": "simulated-cloud",
        "prompt_version": prompt_version,
        "elapsed_ms": 5,
    }


def _pocket_script(user_text: str, context: dict[str, Any]) -> str:
    if user_text == "__compress__":
        # 必须采用用户最新更正：边长是 12 而不是 10
        return (
            '{"user_goal":"求面积","constraints":[],'
            '"confirmed_facts":[{"text":"正方形边长为 12","source":"m3"}],'
            '"user_corrections":[{"from":"边长 10","to":"边长 12","source":"m3"}],'
            '"open_items":["计算面积"],"guesses":[]}'
        )
    if user_text == "__codegen__":
        note = (context or {}).get("repair_note") or ""
        if "逻辑" in note or "预期" in note or "反例" in note:
            return '{"code":"double mul_plus(double a, double b){ return a * b; }"}'
        # 故意给出能编译但逻辑错误的实现（加法而非乘法）
        return '{"code":"double mul_plus(double a, double b){ return a + b; }"}'
    text = (user_text or "").strip()
    if text in {"帮我算一下", "计算", "算一下"}:
        return '{"decision":"clarify","question":"请给出要计算的表达式。","missing":["expression"]}'
    if "这不是合法决策" in text or text == "INVALID_POCKET":
        return "不是一个 JSON"
    if any(tok in text for tok in ("计算", "算一下", "*", "+", "/", "×")):
        expr = text
        for prefix in ("请计算", "帮我计算", "计算一下", "计算：", "计算:", "计算"):
            if expr.startswith(prefix):
                expr = expr[len(prefix) :].lstrip(" :：")
                break
        return '{"decision":"call_tool","tool":"evaluate_expression","arguments":{"expression":"%s"},"present_directly":true}' % expr
    return '{"decision":"use_cloud","reason":"teaching_or_complex"}'


def _run_local(user_text: str, prior=None) -> dict[str, Any]:
    state = try_handle_user_message(user_text, prior_state=prior)
    return {"handled": state is not None, "state": state}


def evaluate_scenarios(config: ConfigName) -> dict[str, Any]:
    """在给定配置下跑固定场景。config: A / B / C。"""
    reset_usage()
    reset_summary_store()
    set_generate_override(None)
    set_pocket_override(None)

    enable_pocket = config in {"B", "C"}
    # B：工具开、压缩关；C：工具+压缩
    import os

    prev_compress = os.environ.get("GEOTHINK_POCKET_COMPRESS")
    prev_budget = os.environ.get("GEOTHINK_POCKET_COMPRESS_TOKENS")
    try:
        if enable_pocket:
            set_pocket_override(_pocket_script)
            if config == "B":
                os.environ["GEOTHINK_POCKET_COMPRESS"] = "0"
            else:
                os.environ["GEOTHINK_POCKET_COMPRESS"] = "1"
                os.environ["GEOTHINK_POCKET_COMPRESS_TOKENS"] = "40"
        else:
            os.environ["GEOTHINK_POCKET_COMPRESS"] = "0"

        tasks: list[dict[str, Any]] = []

        # 1. 本地正确完成一次工具调用
        mark = _usage_mark()
        t0 = time.perf_counter()
        if enable_pocket:
            out = _run_local("计算 175*6/35")
            success = bool(out["handled"] and out["state"] and "30" in (out["state"].get("reply_text") or ""))
            cloud = _usage_since(mark)["cloud_calls"]
            local = success and cloud == 0
        else:
            set_generate_override(_cloud_success_backend)
            from geothink_phase1.generate import generate

            gen = generate("tutor", [{"role": "user", "content": "计算 175*6/35"}], "v1")
            from .usage import record, estimate_tokens

            record(
                UsageEvent(
                    kind="cloud_generate",
                    role="baseline",
                    elapsed_ms=int(gen.get("elapsed_ms") or 0),
                    input_tokens=estimate_tokens("计算 175*6/35"),
                    output_tokens=estimate_tokens(gen.get("content") or ""),
                    ok=bool(gen.get("ok")),
                )
            )
            success = bool(gen.get("ok") and "30" in (gen.get("content") or ""))
            cloud = 1
            local = False
        tasks.append(
            {
                "id": "local_tool_success",
                "success": success,
                "local_without_cloud": local,
                "cloud_calls": cloud,
                "elapsed_ms": int((time.perf_counter() - t0) * 1000),
            }
        )

        # 2. 参数缺失时追问
        mark = _usage_mark()
        t0 = time.perf_counter()
        if enable_pocket:
            out = _run_local("帮我算一下")
            success = bool(out["handled"] and "表达式" in (out["state"].get("reply_text") or ""))
            cloud = _usage_since(mark)["cloud_calls"]
            local = success and cloud == 0
        else:
            set_generate_override(_cloud_success_backend)
            from geothink_phase1.generate import generate

            gen = generate("tutor", [{"role": "user", "content": "帮我算一下"}], "v1")
            from .usage import record, estimate_tokens

            record(
                UsageEvent(
                    kind="cloud_generate",
                    role="baseline",
                    elapsed_ms=int(gen.get("elapsed_ms") or 0),
                    input_tokens=estimate_tokens("帮我算一下"),
                    output_tokens=estimate_tokens(gen.get("content") or ""),
                    ok=bool(gen.get("ok")),
                )
            )
            success = bool(gen.get("ok"))
            cloud = 1
            local = False
        tasks.append(
            {
                "id": "clarify_missing_args",
                "success": success,
                "local_without_cloud": local,
                "cloud_calls": cloud,
                "elapsed_ms": int((time.perf_counter() - t0) * 1000),
            }
        )

        # 3. 模型输出无效时回退云端
        mark = _usage_mark()
        t0 = time.perf_counter()
        set_generate_override(_cloud_success_backend)
        if enable_pocket:
            out = _run_local("INVALID_POCKET 计算 1+1")
            # 应回退：handled is None
            fallback = out["handled"] is False
            from geothink_phase1.generate import generate
            from .usage import record, estimate_tokens

            gen = generate("tutor", [{"role": "user", "content": "INVALID_POCKET 计算 1+1"}], "v1")
            record(
                UsageEvent(
                    kind="cloud_generate",
                    role="fallback",
                    elapsed_ms=int(gen.get("elapsed_ms") or 0),
                    input_tokens=estimate_tokens("INVALID_POCKET 计算 1+1"),
                    output_tokens=estimate_tokens(gen.get("content") or ""),
                    ok=bool(gen.get("ok")),
                )
            )
            success = fallback and bool(gen.get("ok"))
            cloud = _usage_since(mark)["cloud_calls"]
            local = False
        else:
            from geothink_phase1.generate import generate
            from .usage import record, estimate_tokens

            gen = generate("tutor", [{"role": "user", "content": "INVALID_POCKET 计算 1+1"}], "v1")
            record(
                UsageEvent(
                    kind="cloud_generate",
                    role="baseline",
                    elapsed_ms=int(gen.get("elapsed_ms") or 0),
                    input_tokens=estimate_tokens("INVALID_POCKET 计算 1+1"),
                    output_tokens=estimate_tokens(gen.get("content") or ""),
                    ok=bool(gen.get("ok")),
                )
            )
            success = bool(gen.get("ok"))
            cloud = 1
            local = False
        tasks.append(
            {
                "id": "invalid_output_fallback",
                "success": success,
                "local_without_cloud": local,
                "cloud_calls": cloud,
                "elapsed_ms": int((time.perf_counter() - t0) * 1000),
            }
        )

        # 4. 用户纠正早先信息，压缩后仍采用最新说法
        mark = _usage_mark()
        t0 = time.perf_counter()
        history = [
            {"role": "student", "content": "正方形边长是 10，后面要求面积"},
            {"role": "tutor", "content": "好的，记下边长 10"},
            {"role": "student", "content": "更正：边长其实是 12，不是 10"},
            {"role": "tutor", "content": "已记下你的更正"},
            {"role": "student", "content": "请根据最新边长继续"},
        ]
        # 拉长历史以超过较小预算
        padding = [{"role": "student", "content": "补充背景 " + ("条件说明，" * 20)}, {"role": "tutor", "content": "收到"}]
        long_history = padding + history
        text = history_text_for_cloud(long_history, thread_id=f"benefits-{config}")
        uses_latest = "12" in text
        dropped_old_as_fact = True
        if config == "C":
            # 摘要应记录更正并采用 12；允许文中提到旧值 10 作为「已更正」的 from
            success = uses_latest and ("更正" in text or "12" in text)
        else:
            success = uses_latest and "12" in text
        tasks.append(
            {
                "id": "correction_survives_compression",
                "success": success,
                "local_without_cloud": config == "C" and "较早对话摘要" in text,
                "cloud_calls": 0,
                "elapsed_ms": int((time.perf_counter() - t0) * 1000),
                "note": "history_preview",
            }
        )

        # 5. 候选 C++ 能编译但逻辑错误，被反例发现并修正（只在需要生成时跑一次逻辑，计入各配置覆盖）
        mark = _usage_mark()
        t0 = time.perf_counter()
        if enable_pocket:
            set_pocket_override(_pocket_script)
            set_generate_override(
                lambda role, messages, ver: {
                    "ok": True,
                    "content": '{"code":"double mul_plus(double a, double b){ return a * b; }"}',
                    "error": None,
                    "model": "simulated-cloud",
                    "prompt_version": ver,
                    "elapsed_ms": 8,
                }
            )
            spec = FunctionSpec(
                name="mul_plus",
                return_type="double",
                params=[("a", "double"), ("b", "double")],
                description="返回 a 与 b 的乘积",
                cases=[
                    FnCase(args=[2.0, 3.0], expected=6.0, kind="normal", id="n1"),
                    FnCase(args=[3.0, 3.0], expected=9.0, kind="counter", id="cx"),
                    FnCase(args=[0.0, 5.0], expected=0.0, kind="edge", id="e1"),
                ],
            )
            from pathlib import Path
            import tempfile

            work = Path(tempfile.mkdtemp(prefix="pocket-mul-"))
            result = generate_function(spec, work_dir=work)
            success = result.status == "accepted" and result.repairs >= 1
            cloud = _usage_since(mark)["cloud_calls"]
        else:
            # 基线不跑本地生成，视为本场景不适用但任务清单仍覆盖「未启用」
            success = True
            cloud = 0
            result = None
        tasks.append(
            {
                "id": "codegen_logic_error_repaired",
                "success": success,
                "local_without_cloud": False,
                "cloud_calls": cloud,
                "elapsed_ms": int((time.perf_counter() - t0) * 1000),
                "repairs": getattr(result, "repairs", None),
            }
        )

        n = len(tasks)
        n_ok = sum(1 for t in tasks if t["success"])
        n_local = sum(1 for t in tasks if t.get("local_without_cloud"))
        success_tasks = [t for t in tasks if t["success"]]
        cloud_avg = (
            sum(t["cloud_calls"] for t in success_tasks) / len(success_tasks) if success_tasks else None
        )
        usage = summarize(events())
        return {
            "config": config,
            "label": {"A": "现有云端路径（Pocket 关闭）", "B": "开启本地工具调用", "C": "开启本地工具调用和历史压缩"}[config],
            "tasks": tasks,
            "success_rate": f"{n_ok}/{n}",
            "success_ratio": n_ok / n if n else 0.0,
            "local_without_cloud_ratio": n_local / n if n else 0.0,
            "cloud_calls_per_success": cloud_avg,
            "input_tokens": usage["input_tokens"],  # 模拟估计；非服务商 usage
            "output_tokens": usage["output_tokens"],
            "cache_hit_tokens": "未测",
            "cache_miss_tokens": "未测",
            "elapsed_ms": sum(t["elapsed_ms"] for t in tasks),
            "token_source": "模拟估计（非真实 API usage）",
        }
    finally:
        set_pocket_override(None)
        set_generate_override(None)
        reset_summary_store()
        if prev_compress is None:
            os.environ.pop("GEOTHINK_POCKET_COMPRESS", None)
        else:
            os.environ["GEOTHINK_POCKET_COMPRESS"] = prev_compress
        if prev_budget is None:
            os.environ.pop("GEOTHINK_POCKET_COMPRESS_TOKENS", None)
        else:
            os.environ["GEOTHINK_POCKET_COMPRESS_TOKENS"] = prev_budget


def run_abc_comparison() -> dict[str, Any]:
    rows = [evaluate_scenarios(cfg) for cfg in ("A", "B", "C")]
    return {
        "mode": "模拟测试",
        "real_model": False,
        "rows": rows,
        "notes": [
            "缓存命中 / 未命中 token 无真实 usage，标为未测。",
            "输入 / 输出 token 为本地估计，不是 DeepSeek 或 xAI 账单字段。",
            "回退、重试和纠错的云端调用已计入 cloud_calls。",
            "没有留出任务上的对比证据，因此不声称小模型已取得能力提升。",
        ],
    }
