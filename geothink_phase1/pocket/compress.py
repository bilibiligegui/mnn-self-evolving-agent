"""云端 generate() 前压缩较早对话。不覆盖 visible_messages 原文。"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from geothink_phase1.parse import extract_json_object

from .decide import pocket_override
from .settings import compression_enabled, keep_recent_turns, token_budget
from .usage import UsageEvent, estimate_tokens, record

SUMMARY_INSTRUCTIONS = (
    "请把较早的对话压缩成 JSON 摘要，不要输出 Markdown 围栏。"
    "必须区分已确认事实与猜测。至少保留：用户目标、明确约束、已确认事实、用户更正、待解决事项。"
    "保留关键数字、单位、标识符，并写上来源消息 ID（如 m3）。"
    "若用户更正了先前说法，摘要必须采用最新说法，并在 user_corrections 中记录。"
    "不要写入诊断概率、模型名、证据计数或验证内部意见。"
    '键：user_goal, constraints, confirmed_facts, user_corrections, open_items, guesses。'
    "confirmed_facts / user_corrections 中的项用 {text, source} 或 {from, to, source}。"
)


@dataclass
class SummaryRecord:
    thread_id: str
    up_to_index: int  # exclusive index in visible_messages that was summarized
    summary_text: str
    fingerprint: tuple[str, ...]
    raw: dict[str, Any] = field(default_factory=dict)


_store: dict[str, SummaryRecord] = {}


def reset_summary_store() -> None:
    _store.clear()


def message_id(index: int) -> str:
    return f"m{index + 1}"


def _fingerprint(messages: list[dict[str, Any]]) -> tuple[str, ...]:
    return tuple(f"{m.get('role')}:{(m.get('content') or '')}" for m in messages)


def format_messages_with_ids(messages: list[dict[str, Any]], start_index: int = 0) -> str:
    lines = []
    for i, item in enumerate(messages):
        role = "学生" if item.get("role") == "student" else "老师"
        lines.append(f"{message_id(start_index + i)} {role}：{item.get('content') or ''}")
    return "\n".join(lines) if lines else "（无）"


def render_raw_history(messages: list[dict[str, Any]] | None) -> str:
    if not messages:
        return "（尚无）"
    lines = []
    for item in messages:
        role = "学生" if item.get("role") == "student" else "老师"
        lines.append(f"{role}：{item.get('content', '')}")
    return "\n".join(lines)


def _split_keep(messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
    """较早消息 vs 最近几轮原文。一轮按一条学生消息计（其后老师回复同属该轮）。"""
    keep_turns = keep_recent_turns()
    if keep_turns <= 0 or not messages:
        return list(messages), [], len(messages)
    # 从末尾数 student 消息
    student_seen = 0
    cut = 0
    for i in range(len(messages) - 1, -1, -1):
        if messages[i].get("role") == "student":
            student_seen += 1
            if student_seen >= keep_turns:
                cut = i
                break
    else:
        return [], list(messages), 0
    return list(messages[:cut]), list(messages[cut:]), cut


def history_token_estimate(messages: list[dict[str, Any]] | None) -> int:
    return estimate_tokens(render_raw_history(messages))


def _summarize_with_backend(earlier: list[dict[str, Any]], start_index: int) -> tuple[str | None, dict[str, Any]]:
    body = (
        f"{SUMMARY_INSTRUCTIONS}\n"
        f"待压缩的较早消息：\n{format_messages_with_ids(earlier, start_index)}\n"
    )
    started = time.perf_counter()
    raw = ""
    try:
        override = pocket_override()
        if override is not None:
            raw = override("__compress__", {"messages_text": body, "earlier": earlier})
        else:
            from .mnn_backend import infer_text

            raw = infer_text(body)
    except Exception as exc:
        record(
            UsageEvent(
                kind="compress",
                role="summary",
                elapsed_ms=int((time.perf_counter() - started) * 1000),
                ok=False,
                note=f"summary_failed:{exc}",
            )
        )
        return None, {}
    elapsed = int((time.perf_counter() - started) * 1000)
    obj = extract_json_object(raw) if raw else None
    if not isinstance(obj, dict):
        # 摘要须为结构化 JSON；否则视为失败，退回原有全文上下文路径。
        record(UsageEvent(kind="compress", role="summary", elapsed_ms=elapsed, ok=False, note="invalid_summary"))
        return None, {}
    text = _format_summary_obj(obj)
    record(
        UsageEvent(
            kind="compress",
            role="summary",
            elapsed_ms=elapsed,
            input_tokens=estimate_tokens(body),
            output_tokens=estimate_tokens(raw),
            ok=True,
        )
    )
    return text, obj


def _format_summary_obj(obj: dict[str, Any]) -> str:
    def _items(value: Any) -> list[str]:
        if not value:
            return []
        if isinstance(value, str):
            return [value]
        out = []
        for item in value:
            if isinstance(item, dict):
                src = item.get("source") or item.get("来源") or ""
                if "from" in item or "to" in item:
                    out.append(f"{item.get('from')} → {item.get('to')}（{src}）".strip())
                else:
                    out.append(f"{item.get('text') or item.get('内容') or item}（{src}）".strip())
            else:
                out.append(str(item))
        return out

    lines = ["【较早对话摘要（仅供模型，不覆盖原文）】"]
    goal = obj.get("user_goal") or obj.get("用户目标")
    if goal:
        lines.append(f"用户目标：{goal}")
    constraints = _items(obj.get("constraints") or obj.get("约束"))
    if constraints:
        lines.append("明确约束：" + "；".join(constraints))
    facts = _items(obj.get("confirmed_facts") or obj.get("已确认事实"))
    if facts:
        lines.append("已确认事实：" + "；".join(facts))
    corrections = _items(obj.get("user_corrections") or obj.get("用户更正"))
    if corrections:
        lines.append("用户更正（以最新说法为准）：" + "；".join(corrections))
    open_items = _items(obj.get("open_items") or obj.get("待解决事项"))
    if open_items:
        lines.append("待解决事项：" + "；".join(open_items))
    guesses = _items(obj.get("guesses") or obj.get("猜测"))
    if guesses:
        lines.append("猜测（非事实）：" + "；".join(guesses))
    return "\n".join(lines)


def history_text_for_cloud(
    messages: list[dict[str, Any]] | None,
    *,
    thread_id: str = "default",
    tool_results_text: str = "",
) -> str:
    """供即将发给云端 generate() 的历史文本。失败时退回原文拼接。"""
    messages = list(messages or [])
    if not compression_enabled():
        return render_raw_history(messages)
    if history_token_estimate(messages) <= token_budget():
        return render_raw_history(messages)

    earlier, recent, cut = _split_keep(messages)
    if not earlier:
        text = render_raw_history(messages)
        if tool_results_text:
            text += "\n本轮工具结果：\n" + tool_results_text
        return text

    fp = _fingerprint(earlier)
    rec = _store.get(thread_id)
    if rec and rec.up_to_index == cut and rec.fingerprint == fp:
        summary = rec.summary_text
    else:
        summary, raw = _summarize_with_backend(earlier, 0)
        if not summary:
            # 摘要失败：退回项目原有上下文处理路径（全文）
            return render_raw_history(messages)
        _store[thread_id] = SummaryRecord(
            thread_id=thread_id,
            up_to_index=cut,
            summary_text=summary,
            fingerprint=fp,
            raw=raw,
        )
        summary = _store[thread_id].summary_text

    parts = [summary, "【最近几轮原文】", render_raw_history(recent)]
    if tool_results_text:
        parts.extend(["【本轮工具结果原文】", tool_results_text])
    return "\n".join(parts)


def cached_summary(thread_id: str) -> SummaryRecord | None:
    return _store.get(thread_id)
