"""从 phase1-prompts.md 加载 v1 角色提示词，并构造各节点系统提示。"""

from __future__ import annotations

import functools
from pathlib import Path

from .config import JSON_OUTPUT_INSTRUCTION, PROMPTS_PATH

_SECTION_MARKERS = {
    "shared": "======= 共用：共同目标",
    "tutor": "======= 角色一：主助手",
    "solver": "======= 角色二：解题",
    "verifier": "======= 角色三：验证",
    "tests": "======= 测试用例",
}

TUTOR_SCHEMA = """{
  "动作": "追问 | 下一步提示 | 完整解答",
  "教学要求": "",
  "题目": "",
  "已确认条件": [],
  "已确认步骤": [],
  "学生卡住的位置": "",
  "给学生的说明": ""
}"""

SOLVER_SCHEMA = """{
  "关键推导": [],
  "计算请求": [],
  "给学生看的草稿": ""
}"""

VERIFIER_SCHEMA = """{
  "结论": "通过 | 需修改 | 证据不足",
  "问题列表": [],
  "对主助手的建议": ""
}"""

COMPOSE_SCHEMA = """{
  "给学生的说明": ""
}"""


def _slice_between(text: str, start_prefix: str, end_prefix: str | None) -> str:
    start = text.find(start_prefix)
    if start < 0:
        raise FileNotFoundError(f"未在提示词文件中找到章节：{start_prefix}")
    start = text.find("=======", start)
    # skip the header line
    nl = text.find("\n", start)
    body_start = nl + 1 if nl >= 0 else start
    if end_prefix is None:
        return text[body_start:].strip()
    end = text.find(end_prefix, body_start)
    if end < 0:
        return text[body_start:].strip()
    return text[body_start:end].strip()


@functools.lru_cache(maxsize=4)
def load_prompt_sections(path: str | None = None) -> dict[str, str]:
    prompts_path = Path(path) if path else PROMPTS_PATH
    text = prompts_path.read_text(encoding="utf-8")
    return {
        "shared": _slice_between(text, _SECTION_MARKERS["shared"], _SECTION_MARKERS["tutor"]),
        "tutor": _slice_between(text, _SECTION_MARKERS["tutor"], _SECTION_MARKERS["solver"]),
        "solver": _slice_between(text, _SECTION_MARKERS["solver"], _SECTION_MARKERS["verifier"]),
        "verifier": _slice_between(text, _SECTION_MARKERS["verifier"], _SECTION_MARKERS["tests"]),
    }


def _json_block(schema: str) -> str:
    return f"{JSON_OUTPUT_INSTRUCTION}\n{schema}"


def select_action_system_prompt() -> str:
    parts = load_prompt_sections()
    return "\n\n".join(
        [
            parts["shared"],
            parts["tutor"],
            _json_block(TUTOR_SCHEMA),
        ]
    )


def draft_system_prompt() -> str:
    parts = load_prompt_sections()
    camel = (
        "开始工作前请先明确：共同目标是帮助学生理解平面几何；"
        "你的职责是起草关键推导和给学生看的草稿，不直接向学生发送消息；"
        "本轮只交付 JSON 中的三个字段：关键推导、计算请求、给学生看的草稿。"
    )
    return "\n\n".join(
        [
            parts["shared"],
            parts["solver"],
            camel,
            _json_block(SOLVER_SCHEMA),
        ]
    )


def verify_system_prompt() -> str:
    parts = load_prompt_sections()
    camel = (
        "开始工作前请先明确：共同目标是帮助学生理解平面几何；"
        "你的职责是对照原题检查每个关键推论，再检查中文表达、提示是否泄露答案；"
        "只把结论、问题列表、对主助手的建议交给主助手，不直接回复学生。"
    )
    return "\n\n".join(
        [
            parts["shared"],
            parts["verifier"],
            camel,
            _json_block(VERIFIER_SCHEMA),
        ]
    )


def compose_unverified_system_prompt() -> str:
    parts = load_prompt_sections()
    extra = (
        "你现在要把解题角色的「给学生看的草稿」组织成最终发给学生的中文正文。"
        "不得补做验证或返工。必须严格遵守本轮教学要求："
        "若教学要求是只给提示或下一步提示，不得把「关键推导」或草稿里未该发送的完整解答、最终答案或尚未讲到的中间结果写进回复。"
        "不要提及验证过程。只输出 JSON，把最终正文放在「给学生的说明」中。"
    )
    return "\n\n".join(
        [
            parts["shared"],
            parts["tutor"],
            extra,
            _json_block(COMPOSE_SCHEMA),
        ]
    )


def compose_partial_system_prompt() -> str:
    parts = load_prompt_sections()
    extra = (
        "验证未通过且本轮已经返工一次。请只向学生讲已确认的步骤，并简要说明疑点，"
        "不要把未通过的推导当成已确认事实，也不要把验证角色的内部意见（结论、问题列表、对主助手的建议）原样转发给学生。"
        "不得假装全部确定。只输出 JSON，把最终正文放在「给学生的说明」中。"
    )
    return "\n\n".join(
        [
            parts["shared"],
            parts["tutor"],
            extra,
            _json_block(COMPOSE_SCHEMA),
        ]
    )
