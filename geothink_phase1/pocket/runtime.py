"""会话钩子：本地工具短路径。不覆盖 select_action。"""

from __future__ import annotations

import re
import threading
import time
from typing import Any

from geothink_phase1.config import API_ERROR_RETRY_MESSAGE, PROMPT_VERSION
from geothink_phase1.generate import generate
from geothink_phase1.state import TutorState, default_state
from geothink_phase1.parse import extract_json_object

from .calculation_intent import calculation_hold
from .confirmed_calculation import calculation_after_pause, resolve_confirmed_calculation
from .current_expression import explicit_single_expression
from .decide import PocketDecision, decide
from .settings import pocket_logic_enabled
from .tools import (
    ToolExecution,
    bind_arguments,
    execute_tool,
    find_tool,
    format_tool_reply,
)
from .usage import UsageEvent, estimate_tokens, record

_CALC_HINT_RE = re.compile(r"计算|求值|算一下|算一算")
_ARITH_RE = re.compile(
    r"[-+]?\d+(?:\.\d+)?(?:\s*[+\-*/×÷＊／^()]\s*[-+]?\d+(?:\.\d+)?)+"
)
_TEACH_CUE_RE = re.compile(r"三角形|提示|讲解|证明|面积比|同高|评分点|下一步")


def recover_calc_expression(text: str) -> str | None:
    """仅当用户明显在请求计算、且文本中有完整四则式时，补全小模型漏掉的参数。"""
    if not text or _TEACH_CUE_RE.search(text):
        return None
    if not _CALC_HINT_RE.search(text):
        return None
    match = _ARITH_RE.search(text)
    if not match:
        return None
    expr = (
        match.group(0)
        .replace("×", "*")
        .replace("÷", "/")
        .replace("＊", "*")
        .replace("／", "/")
        .strip()
    )
    return expr or None




def _context_from_state(state: dict[str, Any] | None, student_message: str) -> dict[str, Any]:
    visible = list((state or {}).get("visible_messages") or [])
    recent_lines = []
    for item in visible[-6:]:
        role = "学生" if item.get("role") == "student" else "老师"
        recent_lines.append(f"{role}：{item.get('content') or ''}")
    return {
        "recent_text": "\n".join(recent_lines),
        "student_message": student_message,
        "visible_messages": visible,
    }


def _append_visible(state: dict[str, Any], student_message: str, reply: str) -> list[dict[str, Any]]:
    visible = list(state.get("visible_messages") or [])
    visible.append({"role": "student", "content": student_message})
    visible.append({"role": "tutor", "content": reply})
    return visible


def _needs_cloud_explanation(decision: PocketDecision, execution: ToolExecution) -> bool:
    if decision.present_directly is False:
        return True
    if not execution.present_directly:
        return True
    return False


def _explain_with_cloud(
    student_message: str,
    tool_name: str,
    reply_body: str,
    result: Any,
    *,
    prior_state: dict[str, Any] | None = None,
) -> tuple[str, int]:
    """把已取得的工具结果交给云端解释，不再次调用工具。无密钥时不伪造回复，退回模板。"""
    visible = list((prior_state or {}).get("visible_messages") or [])
    try:
        from .compress import history_text_for_cloud

        history = history_text_for_cloud(
            visible,
            thread_id=str((prior_state or {}).get("thread_id") or "default"),
            tool_results_text=f"{tool_name}: {result}",
        )
    except Exception:
        history = ""
    messages = [
        {
            "role": "system",
            "content": (
                "根据已取得的工具结果回答学生。不要改动工具给出的数值，不要再发明一次计算。"
                "不要输出诊断内部字段。尽量简短。若你输出 JSON，请包含键「给学生的说明」。"
            ),
        },
        {
            "role": "user",
            "content": (
                f"{history}\n"
                f"学生原话：{student_message}\n"
                f"已调用工具：{tool_name}\n"
                f"工具结果：{result}\n"
                f"可直接展示的模板：{reply_body}"
            ),
        },
    ]
    started = time.perf_counter()
    gen = generate("tutor", messages, PROMPT_VERSION)
    elapsed = int((time.perf_counter() - started) * 1000)
    in_tok = estimate_tokens("".join(m["content"] for m in messages))
    out_tok = estimate_tokens(gen.get("content") or "")
    record(
        UsageEvent(
            kind="cloud_generate",
            role="pocket.explain",
            elapsed_ms=int(gen.get("elapsed_ms") or elapsed),
            input_tokens=in_tok,
            output_tokens=out_tok,
            ok=bool(gen.get("ok")),
            note=gen.get("error") or "",
        )
    )
    if not gen.get("ok") or not gen.get("content"):
        # 无密钥或失败：不伪造云端回复，使用已有模板
        return reply_body, 1
    text = gen["content"]
    obj = extract_json_object(text)
    if isinstance(obj, dict) and (obj.get("给学生的说明") or obj.get("reply")):
        return str(obj.get("给学生的说明") or obj.get("reply")), 1
    return text.strip(), 1


def _reply_without_calculation(
    student_message: str, prior_state: dict[str, Any] | None, reply: str, reason: str,
) -> TutorState:
    state = dict(prior_state or default_state(student_message=student_message))
    state.update(
        student_message=student_message,
        reply_text=reply,
        api_error=None,
        selected_action=None,
        visible_messages=_append_visible(state, student_message, reply),
        cloud_calls_this_turn=0,
    )
    state.pop("pocket_tool_results", None)
    record(UsageEvent(kind="pocket", role="clarify", skipped_cloud=True, ok=True, note=reason))
    return state  # type: ignore[return-value]


_DECIDE_UNFINISHED = object()


def _call_decide(student_message: str, ctx: dict[str, Any], timeout_s: float | None):
    """调用 decide。给出 timeout_s 时，到点仍未返回就放弃这次结果。

    研究路径不传 timeout_s，仍在当前线程里同步判断。
    超时后的线程如果稍后才返回，结果直接丢掉，不再改写已经走云端的回复。
    """
    if timeout_s is None:
        return decide(student_message, ctx)
    box: dict[str, Any] = {}

    def run() -> None:
        try:
            box["decision"] = decide(student_message, ctx)
        except Exception as exc:
            box["error"] = exc

    worker = threading.Thread(target=run, name="pocket-decide", daemon=True)
    worker.start()
    worker.join(timeout_s)
    if worker.is_alive():
        return _DECIDE_UNFINISHED
    if "error" in box:
        raise box["error"]
    return box.get("decision")


def try_handle_user_message(
    student_message: str,
    *,
    prior_state: dict[str, Any] | None = None,
    confirmed: bool = False,
    allow_cloud_explanation: bool = True,
    decide_timeout_s: float | None = None,
) -> TutorState | None:
    """若 Pocket 能在本地处理本轮（工具或追问），返回新状态；否则返回 None，由教学图继续（含 select_action）。"""
    hold = calculation_hold(student_message)
    if hold and hold != "teach":
        reply = {
            "defer": "好的，这轮先不计算。",
            "await_confirmation": "等你确认要算哪个式子，我再计算。",
            "quoted_example": "收到，先保留这段转述。",
        }[hold]
        return _reply_without_calculation(student_message, prior_state, reply, hold)

    ctx = _context_from_state(prior_state, student_message)
    waiting, resumed = (True, None) if hold == "teach" else calculation_after_pause(
        student_message, ctx["visible_messages"],
    )
    if resumed and resumed.kind == "clarify":
        return _reply_without_calculation(
            student_message, prior_state, resumed.question or "", resumed.reason or "clarify",
        )
    if not pocket_logic_enabled():
        return None
    decision = resumed or resolve_confirmed_calculation(student_message, ctx["visible_messages"])
    if decision is None:
        try:
            decision = _call_decide(student_message, ctx, decide_timeout_s)
        except Exception:
            return None
        if decision is _DECIDE_UNFINISHED or decision is None:
            return None
    recovered = recover_calc_expression(student_message)
    # 只补全已经是 call_tool（或缺表达式的 clarify）所漏掉的 expression。
    # 不得把 use_cloud 改写成 call_tool；parse 失败或 fallback_to_cloud 时也不得用启发式兜成本地计算。
    if recovered and decision.parse_ok and not decision.fallback_to_cloud:
        if decision.kind == "call_tool":
            args = dict(decision.arguments or {})
            if not args.get("expression"):
                _record_argument_correction(
                    decision,
                    recovered,
                    student_message,
                    thread_id=str((prior_state or {}).get("thread_id") or ""),
                )
                args["expression"] = recovered
                decision.arguments = args
        elif decision.kind == "clarify":
            args = dict(decision.arguments or {})
            missing = list(decision.missing or [])
            needs_expr = (not args.get("expression")) and (
                (not missing) or any(item in {"expression", "表达式", "expr"} for item in missing)
            )
            if needs_expr:
                _record_argument_correction(decision, recovered, student_message, thread_id=str((prior_state or {}).get("thread_id") or ""))
                args["expression"] = recovered
                decision.arguments = args
                decision.kind = "call_tool"
                decision.tool = decision.tool or "evaluate_expression"
                if decision.present_directly is None:
                    decision.present_directly = True

    thread_id = str((prior_state or {}).get("thread_id") or "")
    if decision.kind == "use_cloud" and decision.parse_ok and not decision.fallback_to_cloud:
        try:
            from .background import note_cloud_demand

            note_cloud_demand(student_message, thread_id=thread_id)
        except Exception:
            pass
    if waiting and decision.kind == "call_tool":
        selected = find_tool(decision.tool)
        if selected and selected.name in {"evaluate_expression", "calc_tool", "run_calculations"}:
            decision = PocketDecision(kind="use_cloud", reason="calculation_not_authorized")

    if decision.kind == "use_cloud" or decision.fallback_to_cloud or not decision.parse_ok:
        record(
            UsageEvent(
                kind="pocket",
                role="route",
                skipped_cloud=False,
                ok=True,
                note=decision.reason or "use_cloud",
            )
        )
        return None
    if decision.kind == "clarify":
        reply = decision.question or "请补充计算所需的表达式或必要参数。"
        return _reply_without_calculation(student_message, prior_state, reply, "clarify")

    # call_tool：先由 C++ 校验工具名、必填参数和权限，通过后才执行。
    spec = find_tool(decision.tool)
    from geothink_native import validate_tool_call
    from .tools import registered_tools

    allowed = [item.name for item in registered_tools()]
    if spec is None:
        status = validate_tool_call(decision.tool or "", allowed, [], [], confirmed=confirmed)
        record(UsageEvent(kind="pocket", role="route", ok=False, note=f"cpp_{status}", skipped_cloud=False))
        from .background import note_missing_tool

        try:
            note_missing_tool(
                decision.tool or "",
                student_message,
                arguments=dict(decision.arguments or {}),
                thread_id=thread_id,
            )
        except Exception:
            pass
        _maybe_record_wrong_tool(decision, student_message, thread_id=thread_id, recovered=recovered)
        return None
    required = [key for key, meta in spec.parameters.items() if meta.get("required")]
    provided = []
    raw_args = dict(decision.arguments or {})
    for key, meta in spec.parameters.items():
        names = [key, *list(meta.get("aliases") or [])]
        if any(raw_args.get(name) not in (None, "") for name in names):
            provided.append(key)
    try:
        status = validate_tool_call(
            spec.name,
            allowed,
            required,
            provided,
            requires_confirmation=spec.requires_confirmation,
            confirmed=confirmed,
        )
    except Exception as exc:
        record(UsageEvent(kind="pocket", role="route", ok=False, note=f"cpp_validate:{exc}", skipped_cloud=False))
        return None
    if status == "missing":
        reply = f"请补充以下参数后再试：{', '.join(name for name in required if name not in provided)}。"
        state = dict(prior_state or default_state(student_message=student_message))
        state["student_message"] = student_message
        state["reply_text"] = reply
        state["api_error"] = None
        state["selected_action"] = None
        state["visible_messages"] = _append_visible(state, student_message, reply)
        state["cloud_calls_this_turn"] = 0  # type: ignore[typeddict-item]
        record(UsageEvent(kind="pocket", role="clarify", skipped_cloud=True, ok=True, note="cpp_missing"))
        return state  # type: ignore[return-value]
    if status != "ok":
        record(UsageEvent(kind="pocket", role="route", ok=False, note=f"cpp_{status}", skipped_cloud=False))
        return None
    bound, err = bind_arguments(spec, decision.arguments)
    if err and err.startswith("missing:"):
        missing = err.split(":", 1)[1].split(",")
        reply = f"请补充以下参数后再试：{', '.join(missing)}。"
        state = dict(prior_state or default_state(student_message=student_message))
        state["student_message"] = student_message
        state["reply_text"] = reply
        state["api_error"] = None
        state["selected_action"] = None
        state["visible_messages"] = _append_visible(state, student_message, reply)
        state["cloud_calls_this_turn"] = 0  # type: ignore[typeddict-item]
        record(UsageEvent(kind="pocket", role="clarify", skipped_cloud=True, ok=True, note="missing_args"))
        return state  # type: ignore[return-value]
    if err or bound is None:
        record(UsageEvent(kind="pocket", role="route", ok=False, note=f"invalid_args:{err}", skipped_cloud=False))
        return None

    if spec.name in {"evaluate_expression", "calc_tool"} and not spec.side_effects and "requests" not in bound:
        explicit = explicit_single_expression(student_message)
        if explicit is not None:
            bound["expression"] = explicit

    execution = execute_tool(spec, bound, confirmed=confirmed)
    record(
        UsageEvent(
            kind="tool",
            role=spec.name,
            elapsed_ms=execution.elapsed_ms,
            ok=execution.ok,
            skipped_cloud=execution.ok and not _needs_cloud_explanation(decision, execution),
            note=execution.error or "",
        )
    )
    if execution.status_unknown and execution.timed_out:
        reply = format_tool_reply(spec, execution)
        state = dict(prior_state or default_state(student_message=student_message))
        state["student_message"] = student_message
        state["reply_text"] = reply
        state["api_error"] = None
        state["selected_action"] = None
        state["visible_messages"] = _append_visible(state, student_message, reply)
        # 不把同一调用交给云端重试，以免重复执行
        return state  # type: ignore[return-value]
    if not execution.ok:
        # 执行失败：沿用云端路径，但调用方不得在未核实前对副作用工具重试
        return None

    reply = format_tool_reply(spec, execution)
    cloud_calls = 0
    if _needs_cloud_explanation(decision, execution) and allow_cloud_explanation:
        reply, cloud_calls = _explain_with_cloud(
            student_message,
            spec.name,
            reply,
            execution.result,
            prior_state=prior_state,
        )
    else:
        record(UsageEvent(kind="pocket", role="present", skipped_cloud=True, ok=True, note="direct_template"))

    state = dict(prior_state or default_state(student_message=student_message))
    state["student_message"] = student_message
    state["reply_text"] = reply
    state["api_error"] = None if reply else API_ERROR_RETRY_MESSAGE
    state["selected_action"] = None
    state["visible_messages"] = _append_visible(state, student_message, reply)
    state["pocket_tool_results"] = execution.result  # type: ignore[typeddict-item]
    state["cloud_calls_this_turn"] = cloud_calls  # type: ignore[typeddict-item]
    return state  # type: ignore[return-value]


def _record_argument_correction(decision: PocketDecision, expression: str, student_message: str, *, thread_id: str) -> None:
    """模型漏了表达式，独立抽取器能补上。只记样本，不改变已经决定的工具路径。"""
    try:
        from .learning import record_verified_sample

        record_verified_sample(
            kind="tool_error",
            task_type="tool_arguments",
            task_family="arithmetic_expression",
            session_id=thread_id,
            inputs={"student_message": student_message},
            model_output={"tool": decision.tool, "arguments": dict(decision.arguments or {})},
            target_output={"tool": "evaluate_expression", "arguments": {"expression": expression}},
            verification_basis="recover_calc_expression",
            verified_by="recover_calc_expression",
            payload={
                "student_message": student_message,
                "model_tool": decision.tool,
                "model_arguments": dict(decision.arguments or {}),
                "expression": expression,
            },
            schedule=False,
        )
    except Exception:
        return


def _maybe_record_wrong_tool(decision: PocketDecision, student_message: str, *, thread_id: str, recovered: str | None) -> None:
    """选了不存在的工具，但原话其实是已注册计算。在线路径仍然回教学图。"""
    if not recovered or decision.tool == "evaluate_expression":
        return
    try:
        from .learning import record_verified_sample

        record_verified_sample(
            kind="tool_error",
            task_type="tool_choice",
            task_family="arithmetic_expression",
            session_id=thread_id,
            inputs={"student_message": student_message, "registered": ["evaluate_expression"]},
            model_output={"tool": decision.tool, "arguments": dict(decision.arguments or {})},
            target_output={"tool": "evaluate_expression", "arguments": {"expression": recovered}},
            verification_basis="recover_calc_expression",
            verified_by="recover_calc_expression",
            payload={
                "student_message": student_message,
                "model_tool": decision.tool,
                "expression": recovered,
            },
            schedule=False,
        )
    except Exception:
        return


def persist_short_circuit(session: Any, state: TutorState) -> TutorState:
    """把短路径结果写回会话：尚未启动图则暂存；已启动则 update_state，避免丢掉可见历史。"""
    session._pocket_state = state
    if getattr(session, "_started", False):
        config = {"configurable": {"thread_id": session.thread_id}}
        try:
            session.graph.update_state(
                config,
                {
                    "student_message": state.get("student_message") or "",
                    "visible_messages": list(state.get("visible_messages") or []),
                    "reply_text": state.get("reply_text") or "",
                    "api_error": state.get("api_error"),
                    "selected_action": None,
                },
            )
            return session.graph.get_state(config).values
        except Exception:
            return state
    return state
