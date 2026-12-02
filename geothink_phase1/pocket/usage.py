"""云端 / 本地调用记账。无真实 usage 的字段保持 None，报告中标为未测。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

Kind = Literal["cloud_generate", "pocket", "tool", "compress"]


@dataclass
class UsageEvent:
    kind: Kind
    role: str
    elapsed_ms: int = 0
    input_tokens: int | None = None
    output_tokens: int | None = None
    cache_hit_tokens: int | None = None
    cache_miss_tokens: int | None = None
    skipped_cloud: bool = False
    ok: bool = True
    note: str = ""
    extra: dict[str, Any] = field(default_factory=dict)


_events: list[UsageEvent] = []


def reset_usage() -> None:
    _events.clear()


def record(event: UsageEvent) -> UsageEvent:
    _events.append(event)
    return event


def events() -> list[UsageEvent]:
    return list(_events)


def estimate_tokens(text: str | None) -> int:
    """粗略估计，不是服务商真实 usage。中文约 1 token/字，ASCII 约 4 字符 1 token。"""
    if not text:
        return 0
    cjk = 0
    other = 0
    for ch in text:
        if ord(ch) > 127:
            cjk += 1
        else:
            other += 1
    return int(cjk + other / 4)


def summarize(evts: list[UsageEvent] | None = None) -> dict[str, Any]:
    evts = evts if evts is not None else _events
    cloud = [e for e in evts if e.kind == "cloud_generate"]
    local_ok = [e for e in evts if e.skipped_cloud and e.ok]
    in_toks = [e.input_tokens for e in evts if e.input_tokens is not None]
    out_toks = [e.output_tokens for e in evts if e.output_tokens is not None]
    return {
        "cloud_calls": len(cloud),
        "local_completed_without_cloud": len(local_ok),
        "input_tokens": sum(in_toks) if in_toks else None,
        "output_tokens": sum(out_toks) if out_toks else None,
        "cache_hit_tokens": None,  # 无真实 usage
        "cache_miss_tokens": None,
        "elapsed_ms": sum(int(e.elapsed_ms or 0) for e in evts),
        "event_count": len(evts),
    }
