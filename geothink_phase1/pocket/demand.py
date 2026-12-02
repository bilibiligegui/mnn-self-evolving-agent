"""把反复出现的纯函数需求收成一份 FunctionSpec。

在线回合只把原话记下来。分类、聚合和生成都在后台做，避免给每个 use_cloud 回合加一次同步模型调用。
预期结果只来自这里的独立公式，不来自候选 C++ 自己的输出。
"""

from __future__ import annotations

import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import fcntl

from .codegen import FnCase, FunctionSpec
from .learning import redact
from .settings import generated_tools_dir, state_dir
from .tools import find_tool, registered_tools

_STORE = "demands.json"
_LOCK = "demands.lock"
_THRESHOLD = 2
_MAX_ATTEMPTS = 3

_NUMBER_RE = re.compile(r"(?<![\w.])(-?\d+(?:\.\d+)?)(?![\w.])")
_STATED_RE = re.compile(r"(?:应该是|应当是|结果是|等于|得到)\s*(-?\d+(?:\.\d+)?)")
_TEACHING_RE = re.compile(r"证明|讲解|为什么|怎么做|思路|全等|相似|提示一下|评分点|下一步")
_DIRECT_RE = re.compile(r"是多少|等于多少|多长|有多长|计算|求斜边|求值|换成|转换|限制在|夹在")
_SIDE_RE = re.compile(r"删除|写入文件|写到文件|发邮件|联网|执行命令|上传|格式化|发送给")
_ARITH_RE = re.compile(r"[-+]?\d+(?:\.\d+)?(?:\s*[+\-*/×÷]\s*[-+]?\d+(?:\.\d+)?)+")


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _store_path() -> Path:
    return state_dir() / _STORE


def _empty() -> dict[str, Any]:
    return {"families": {}, "cloud_notes": []}


def _update(mutator: Callable[[dict[str, Any]], None]) -> None:
    path = _store_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = state_dir() / _LOCK
    with lock_path.open("a+", encoding="utf-8") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        try:
            data = _empty()
            if path.is_file():
                try:
                    loaded = json.loads(path.read_text(encoding="utf-8"))
                    if isinstance(loaded, dict):
                        data = loaded
                except (OSError, json.JSONDecodeError):
                    data = _empty()
            data.setdefault("families", {})
            data.setdefault("cloud_notes", [])
            mutator(data)
            tmp = path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            tmp.replace(path)
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def _read() -> dict[str, Any]:
    path = _store_path()
    if not path.is_file():
        return _empty()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return _empty()
    if not isinstance(data, dict):
        return _empty()
    data.setdefault("families", {})
    data.setdefault("cloud_notes", [])
    return data


def load_family(key: str) -> dict[str, Any] | None:
    return (_read().get("families") or {}).get(key)


def cloud_notes() -> list[dict[str, Any]]:
    return list(_read().get("cloud_notes") or [])


class _Family:
    def __init__(
        self,
        name: str,
        description: str,
        params: list[tuple[str, str]],
        input_ranges: dict[str, str],
        keywords: re.Pattern[str],
        oracle: Callable[..., float],
        extras: list[tuple[list[float], str]],
        why: str,
        parse_args: Callable[[str, dict[str, Any] | None], dict[str, Any] | None],
    ) -> None:
        self.name = name
        self.description = description
        self.params = params
        self.input_ranges = input_ranges
        self.keywords = keywords
        self.oracle = oracle
        self.extras = extras
        self.why = why
        self.parse_args = parse_args

    def matches_text(self, text: str) -> bool:
        return bool(self.keywords.search(text or ""))


def _hypot_oracle(a: float, b: float) -> float:
    return float(math.hypot(a, b))


def _celsius_oracle(c: float) -> float:
    return float(c) * 9.0 / 5.0 + 32.0


def _clamp_oracle(value: float, low: float, high: float) -> float:
    return float(min(high, max(low, value)))


def _parse_pair(text: str, arguments: dict[str, Any] | None, names: tuple[str, str]) -> dict[str, Any] | None:
    args: list[float] = []
    if arguments:
        try:
            if names[0] in arguments and names[1] in arguments:
                args = [float(arguments[names[0]]), float(arguments[names[1]])]
        except (TypeError, ValueError):
            args = []
    if len(args) < 2:
        nums = []
        for raw in _NUMBER_RE.findall(text or ""):
            try:
                nums.append(float(raw))
            except ValueError:
                continue
        stated = _STATED_RE.search(text or "")
        if stated and nums and float(stated.group(1)) == nums[-1] and len(nums) >= 3:
            nums = nums[:-1]
        args = nums[:2]
    if len(args) < 2:
        return None
    stated = _STATED_RE.search(text or "")
    if stated:
        try:
            claimed = float(stated.group(1))
        except ValueError:
            claimed = None
        if claimed is not None and abs(claimed - _hypot_oracle(args[0], args[1])) > 1e-6 * max(1.0, abs(claimed)):
            return {
                "conflict": True,
                "reason": "stated_result_disagrees_with_independent_oracle",
            }
    return {"args": args}


def _parse_celsius(text: str, arguments: dict[str, Any] | None) -> dict[str, Any] | None:
    value = None
    if arguments and arguments.get("celsius") is not None:
        try:
            value = float(arguments["celsius"])
        except (TypeError, ValueError):
            value = None
    if value is None:
        nums = [float(raw) for raw in _NUMBER_RE.findall(text or "")]
        stated = _STATED_RE.search(text or "")
        if stated and len(nums) >= 2 and float(stated.group(1)) == nums[-1]:
            nums = nums[:-1]
        if not nums:
            return None
        value = nums[0]
    stated = _STATED_RE.search(text or "")
    if stated:
        claimed = float(stated.group(1))
        if abs(claimed - _celsius_oracle(value)) > 1e-6 * max(1.0, abs(claimed)):
            return {"conflict": True, "reason": "stated_result_disagrees_with_independent_oracle"}
    return {"args": [value]}


def _parse_clamp(text: str, arguments: dict[str, Any] | None) -> dict[str, Any] | None:
    if arguments and all(arguments.get(name) is not None for name in ("value", "low", "high")):
        try:
            return {
                "args": [float(arguments["value"]), float(arguments["low"]), float(arguments["high"])]
            }
        except (TypeError, ValueError):
            return None
    nums = [float(raw) for raw in _NUMBER_RE.findall(text or "")]
    if len(nums) < 3:
        return None
    return {"args": nums[:3]}


_FAMILIES: dict[str, _Family] = {
    "hypotenuse": _Family(
        name="hypotenuse",
        description=(
            "计算直角三角形斜边长度：sqrt(a*a + b*b)。"
            "a 与 b 为有限非负数，绝对值不超过 1e6。无副作用。"
            "预期值由独立公式 math.hypot 给出，不能把候选程序的输出当作标准答案。"
        ),
        params=[("a", "double"), ("b", "double")],
        input_ranges={"a": "finite, 0 <= a <= 1e6", "b": "finite, 0 <= b <= 1e6"},
        keywords=re.compile(r"斜边|勾股|直角边|hypotenuse", re.IGNORECASE),
        oracle=_hypot_oracle,
        extras=[
            ([3.0, 4.0], "counter"),
            ([0.0, 0.0], "edge"),
            ([0.0, 5.0], "edge"),
            ([5.0, 12.0], "normal"),
        ],
        why="已注册的计算工具只接受显式四则式，不能根据直角边描述求斜边。",
        parse_args=lambda text, arguments: _parse_pair(text, arguments, ("a", "b")),
    ),
    "celsius_to_fahrenheit": _Family(
        name="celsius_to_fahrenheit",
        description=(
            "把摄氏温度换成华氏温度：F = C * 9/5 + 32。"
            "C 为有限实数，绝对值不超过 1e6。无副作用。"
            "预期值由该公式独立计算，不用候选程序的输出当标准答案。"
        ),
        params=[("celsius", "double")],
        input_ranges={"celsius": "finite, abs(celsius) <= 1e6"},
        keywords=re.compile(r"(摄氏|celsius).*(华氏|fahrenheit)|(华氏|fahrenheit).*(摄氏|celsius)", re.IGNORECASE),
        oracle=_celsius_oracle,
        extras=[
            ([0.0], "counter"),
            ([100.0], "normal"),
            ([-40.0], "edge"),
        ],
        why="已注册的计算工具没有摄氏到华氏的专用换算，用户给的是温度而不是写好的四则式。",
        parse_args=_parse_celsius,
    ),
    "clamp_range": _Family(
        name="clamp_range",
        description=(
            "把 value 限制在 [low, high] 内：min(high, max(low, value))。"
            "三个参数都是有限实数，且 low <= high。无副作用。"
            "预期值由该公式独立计算。"
        ),
        params=[("value", "double"), ("low", "double"), ("high", "double")],
        input_ranges={"value": "finite", "low": "finite, low <= high", "high": "finite"},
        keywords=re.compile(r"限制在|夹在|clamp", re.IGNORECASE),
        oracle=_clamp_oracle,
        extras=[
            ([12.0, 0.0, 10.0], "counter"),
            ([0.0, 0.0, 10.0], "edge"),
            ([10.0, 0.0, 10.0], "edge"),
            ([4.0, 0.0, 10.0], "normal"),
        ],
        why="已注册工具不会把一个数夹到给定闭区间里。",
        parse_args=_parse_clamp,
    ),
}


def _family_for(tool_name: str, message: str) -> tuple[str, str]:
    """返回 (family_key, reject_reason)。key 为空表示不要生成工具。"""
    text = message or ""
    if _SIDE_RE.search(text):
        return "", "side_effects_not_allowed"
    matched = [item for item in _FAMILIES.values() if item.matches_text(text) or item.name == (tool_name or "")]
    # 工具名精确命中优先，避免一句无关的话因为别的关键词撞上。
    named = [item for item in matched if item.name == (tool_name or "")]
    if named:
        matched = named
    if _TEACHING_RE.search(text) and not (matched and _DIRECT_RE.search(text) and not re.search(r"证明|讲解|为什么", text)):
        return "", "teaching_path"
    if re.search(r"证明|讲解|为什么", text):
        return "", "teaching_path"
    if len(matched) > 1:
        return "", "ambiguous_family"
    if len(matched) == 1:
        return matched[0].name, ""
    if tool_name:
        return f"tool:{tool_name}", ""
    if _ARITH_RE.search(text) and re.search(r"计算|算一下|求值", text):
        return "", "existing_tool:evaluate_expression"
    return "", "not_a_pure_function"


def _new_family(key: str, tool_name: str, why: str) -> dict[str, Any]:
    return {
        "key": key,
        "tool_name": tool_name,
        "count": 0,
        "utterances": [],
        "why_existing_insufficient": why,
        "status": "idle",
        "reason": "",
        "attempts": 0,
    }


def _tool_name_for(key: str) -> str:
    if key in _FAMILIES:
        return key
    if key.startswith("tool:"):
        return key.split(":", 1)[1]
    return key


def _why_for(key: str) -> str:
    family = _FAMILIES.get(key)
    if family is not None:
        names = ", ".join(spec.name for spec in registered_tools()) or "（无）"
        return f"{family.why} 当前工具：{names}。"
    return "调用了未注册工具，现有工具列表里没有同名实现。"


def _add_evidence(
    data: dict[str, Any],
    key: str,
    message: str,
    *,
    thread_id: str,
    arguments: dict[str, Any] | None,
) -> dict[str, Any]:
    families = data["families"]
    tool_name = _tool_name_for(key)
    rec = families.get(key)
    if rec is None:
        rec = _new_family(key, tool_name, _why_for(key))
        families[key] = rec
    text = redact(message or "")[:500]
    signature = (text, json.dumps(arguments or {}, ensure_ascii=False, sort_keys=True))
    known = {
        (item.get("text"), json.dumps(item.get("arguments") or {}, ensure_ascii=False, sort_keys=True))
        for item in rec["utterances"]
    }
    if signature not in known:
        rec["utterances"].append(
            {
                "text": text,
                "thread_id": thread_id,
                "arguments": arguments or {},
                "at": _now(),
            }
        )
        rec["utterances"] = rec["utterances"][-20:]
    rec["count"] = len(rec["utterances"])
    rec["why_existing_insufficient"] = _why_for(key)
    return rec


def _ready(rec: dict[str, Any]) -> bool:
    if int(rec.get("count") or 0) < _THRESHOLD:
        return False
    if rec.get("status") in {"generating", "accepted", "ambiguous", "rejected", "queued"}:
        return False
    if int(rec.get("attempts") or 0) >= _MAX_ATTEMPTS:
        return False
    manifest = generated_tools_dir() / str(rec.get("tool_name") or "") / "manifest.json"
    if manifest.is_file():
        try:
            if json.loads(manifest.read_text(encoding="utf-8")).get("status") == "accepted":
                rec["status"] = "accepted"
                return False
        except (OSError, json.JSONDecodeError):
            pass
    if find_tool(str(rec.get("tool_name") or "")) is not None and rec.get("status") == "accepted":
        return False
    return True


def record_missing_tool(
    name: str,
    message: str,
    *,
    arguments: dict[str, Any] | None = None,
    thread_id: str = "",
) -> str | None:
    """记下一次未注册工具。达到重复阈值时返回应排进后台的键，否则返回 None。"""
    key, reject = _family_for(name or "", message or "")
    box: dict[str, Any] = {"enqueue": None}

    def mutate(data: dict[str, Any]) -> None:
        if not key:
            data["cloud_notes"].append(
                {
                    "text": redact(message or "")[:500],
                    "thread_id": thread_id,
                    "at": _now(),
                    "source": "missing_tool",
                    "consumed": True,
                    "reason": reject,
                }
            )
            return
        rec = _add_evidence(data, key, message, thread_id=thread_id, arguments=arguments)
        if reject:
            rec["status"] = "rejected"
            rec["reason"] = reject
            return
        if _ready(rec):
            rec["status"] = "queued"
            box["enqueue"] = key

    _update(mutate)
    return box["enqueue"]


def record_cloud_demand(message: str, *, thread_id: str = "") -> bool:
    """只保存原话。返回 True 表示后台分析任务还没排上，调用方应入队。"""
    box = {"enqueue": False}

    def mutate(data: dict[str, Any]) -> None:
        pending = any(not item.get("consumed") for item in data["cloud_notes"])
        data["cloud_notes"].append(
            {
                "text": redact(message or "")[:500],
                "thread_id": thread_id,
                "at": _now(),
                "source": "use_cloud",
                "consumed": False,
                "reason": "",
            }
        )
        data["cloud_notes"] = data["cloud_notes"][-100:]
        # 已经有未消化的笔记时，正在跑或已经排队的分析会在结束前再看一眼。
        box["enqueue"] = not pending

    _update(mutate)
    return bool(box["enqueue"])


def build_function_spec(record: dict[str, Any]) -> tuple[FunctionSpec | None, str]:
    key = str(record.get("key") or "")
    family = _FAMILIES.get(key)
    if family is None:
        return None, "no_reliable_tests: demand does not identify a side-effect-free function with an independent oracle"
    normals: list[list[float]] = []
    for utterance in record.get("utterances") or []:
        parsed = family.parse_args(str(utterance.get("text") or ""), utterance.get("arguments") or {})
        if not parsed:
            continue
        if parsed.get("conflict"):
            return None, str(parsed.get("reason") or "ambiguous_demand")
        normals.append([float(value) for value in parsed["args"]])
    cases: list[FnCase] = []
    seen: set[tuple[float, ...]] = set()

    def add(args: list[float], kind: str) -> None:
        try:
            expected = family.oracle(*args)
        except (TypeError, ValueError):
            return
        if isinstance(expected, float) and not math.isfinite(expected):
            return
        marker = tuple(float(value) for value in args)
        if marker in seen:
            # 用户样例与边界样例相同时，保留更严格的 kind。
            for case in cases:
                if tuple(float(v) for v in case.args) == marker and kind in {"counter", "edge"}:
                    case.kind = kind
            return
        seen.add(marker)
        cases.append(FnCase(args=list(args), expected=expected, kind=kind, id=f"{kind}{len(cases)}"))

    for args in normals:
        add(args, "normal")
    for args, kind in family.extras:
        add(list(args), kind)
    kinds = {case.kind for case in cases}
    if "counter" not in kinds or "edge" not in kinds or len(cases) < 3:
        return None, "no_reliable_tests: not enough independent cases"
    return (
        FunctionSpec(
            name=family.name,
            return_type="double",
            params=list(family.params),
            description=family.description,
            cases=cases,
            input_ranges=dict(family.input_ranges),
        ),
        "",
    )


def _set_status(key: str, status: str, reason: str = "") -> None:
    def mutate(data: dict[str, Any]) -> None:
        rec = (data.get("families") or {}).get(key)
        if rec is None:
            return
        rec["status"] = status
        rec["reason"] = reason

    _update(mutate)


def _claim(key: str) -> bool:
    box = {"ok": False}

    def mutate(data: dict[str, Any]) -> None:
        rec = (data.get("families") or {}).get(key)
        if rec is None:
            return
        if rec.get("status") in {"generating", "accepted"}:
            return
        if int(rec.get("attempts") or 0) >= _MAX_ATTEMPTS:
            return
        manifest = generated_tools_dir() / str(rec.get("tool_name") or "") / "manifest.json"
        if manifest.is_file():
            try:
                if json.loads(manifest.read_text(encoding="utf-8")).get("status") == "accepted":
                    rec["status"] = "accepted"
                    rec["reason"] = ""
                    return
            except (OSError, json.JSONDecodeError):
                pass
        rec["status"] = "generating"
        rec["attempts"] = int(rec.get("attempts") or 0) + 1
        box["ok"] = True

    _update(mutate)
    return bool(box["ok"])


def run_production_for_key(key: str) -> dict[str, Any]:
    """后台入口：聚合成 FunctionSpec 后调用真正的 generate_function。"""
    record = load_family(key)
    if record is None:
        return {"status": "missing", "registered": []}
    if record.get("status") in {"generating", "accepted", "ambiguous", "rejected"}:
        return {"status": record.get("status"), "registered": []}
    manifest = generated_tools_dir() / str(record.get("tool_name") or "") / "manifest.json"
    if manifest.is_file():
        try:
            if json.loads(manifest.read_text(encoding="utf-8")).get("status") == "accepted":
                _set_status(key, "accepted", "")
                return {"status": "accepted", "registered": [record.get("tool_name")]}
        except (OSError, json.JSONDecodeError):
            pass
    spec, reason = build_function_spec(record)
    if spec is None:
        status = "rejected" if reason.startswith("side_effects") else "ambiguous"
        _set_status(key, status, reason)
        return {"status": status, "reason": reason, "registered": []}
    from .sandbox import isolation_available

    if not isolation_available():
        _set_status(key, "pending_isolation", "isolation_unavailable")
        return {"status": "pending_isolation", "reason": "isolation_unavailable", "registered": []}
    if not _claim(key):
        current = load_family(key) or {}
        return {"status": current.get("status") or "skipped", "registered": []}
    from .background import run_background_review
    from .codegen import generate_function

    utterances = list(record.get("utterances") or [])
    signals = [
        {
            "kind": "missing_tool",
            "tool": spec.name,
            "message": item.get("text") or "",
            "spec": spec,
        }
        for item in utterances[:2]
    ]
    while len(signals) < 2:
        signals.append(dict(signals[0]))
    try:
        reviewed = run_background_review(
            signals,
            codegen=lambda item: generate_function(item, register=False),
        )
    except Exception as exc:
        _set_status(key, "failed", f"worker_error:{type(exc).__name__}")
        return {"status": "failed", "reason": type(exc).__name__, "registered": []}
    if spec.name in (reviewed.get("registered") or []):
        _set_status(key, "accepted", "")
        from .codegen import recover_accepted_tools

        recover_accepted_tools()
    else:
        failure = (reviewed.get("kept_failures") or [{}])[0]
        _set_status(key, "failed", str(failure.get("reason") or failure.get("status") or "not_accepted"))
    reviewed["status"] = (load_family(key) or {}).get("status")
    return reviewed


def run_production_cloud_analysis() -> dict[str, Any]:
    """后台分类 use_cloud 原话。普通讲解、证明和一次性问答留在教学路径。"""
    box: dict[str, Any] = {"notes": []}

    def take(data: dict[str, Any]) -> None:
        pending = [item for item in data["cloud_notes"] if not item.get("consumed")]
        for item in pending:
            item["consumed"] = True
        box["notes"] = pending

    _update(take)
    produced: list[str] = []
    for note in box["notes"]:
        text = str(note.get("text") or "")
        key, reject = _family_for("", text)
        if not key or reject:
            def mark(data: dict[str, Any], text=text, reject=reject or "not_a_pure_function") -> None:
                for item in data["cloud_notes"]:
                    if item.get("text") == text and not item.get("reason"):
                        item["reason"] = reject
            _update(mark)
            continue
        should_run = {"go": False}

        def add(data: dict[str, Any], key=key, text=text, note=note) -> None:
            rec = _add_evidence(
                data,
                key,
                text,
                thread_id=str(note.get("thread_id") or ""),
                arguments={},
            )
            should_run["go"] = _ready(rec)

        _update(add)
        if should_run["go"]:
            result = run_production_for_key(key)
            if result.get("status") == "accepted":
                produced.append(key)
    # 分析期间新到的原话再看一轮，避免漏掉刚凑满的第二次请求。
    if any(not item.get("consumed") for item in cloud_notes()):
        again = run_production_cloud_analysis()
        produced.extend(again.get("produced") or [])
    return {"produced": produced, "examined": len(box["notes"])}


def resume_incomplete_demands() -> list[str]:
    """生成中断或隔离当时不可用时，重启后可以再排进后台。已验收的不再生成。"""
    keys: list[str] = []

    def mutate(data: dict[str, Any]) -> None:
        for key, rec in (data.get("families") or {}).items():
            manifest = generated_tools_dir() / str(rec.get("tool_name") or "") / "manifest.json"
            accepted = False
            if manifest.is_file():
                try:
                    accepted = json.loads(manifest.read_text(encoding="utf-8")).get("status") == "accepted"
                except (OSError, json.JSONDecodeError):
                    accepted = False
            if accepted:
                rec["status"] = "accepted"
                rec["reason"] = ""
                continue
            if rec.get("status") in {"generating", "pending_isolation", "queued"} and _ready(
                {**rec, "status": "idle"}
            ):
                rec["status"] = "queued"
                keys.append(key)

    _update(mutate)
    return keys
