"""角色模型配置与常量。第一阶段提示词版本一律为 v1。"""

from __future__ import annotations

from pathlib import Path

ROLE_MODELS = {
    "tutor": {"provider": "deepseek", "model": "deepseek-chat"},
    "solver": {"provider": "deepseek", "model": "deepseek-chat"},
    "verifier": {"provider": "deepseek", "model": "deepseek-chat"},
}

PROMPT_VERSIONS = {
    "tutor.select_action": "v1",
    "tutor.compose_unverified": "v1",
    "tutor.compose_partial": "v1",
    "solver.draft": "v1",
    "verifier.verify": "v1",
}

PROMPT_VERSION = "v1"
DEEPSEEK_BASE_URL = "https://api.deepseek.com"
DEEPSEEK_CHAT_URL = "https://api.deepseek.com/chat/completions"
DEEPSEEK_API_KEY_ENV = "DEEPSEEK_API_KEY"
DEFAULT_MODEL = "deepseek-chat"

# 临时教学模型切换（默认仍是 DeepSeek，不要把 Grok 当成永久默认）
LLM_PROVIDER_ENV = "GEOTHINK_LLM_PROVIDER"
XAI_API_KEY_ENV = "XAI_API_KEY"
XAI_CHAT_URL = "https://api.x.ai/v1/chat/completions"
GROK_MODEL_ENV = "GEOTHINK_GROK_MODEL"
DEFAULT_GROK_MODEL = "grok-4.7"  # 当前官方稳定对话模型；依据 x.ai/api 与 docs.x.ai/developers/models（2026-12）
API_ERROR_RETRY_MESSAGE = "这一轮没能连上模型，请再试一次。"
DEFAULT_STUDENT_ID = "default"
GENERATE_TIMEOUT_S = 90.0

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = PACKAGE_DIR.parent
PROMPTS_PATH = PROJECT_DIR / "phase1-prompts.md"
DEFAULT_LOG_PATH = PROJECT_DIR / "logs" / "geothink_runs.jsonl"

GOLD_HINT_UTTERANCE = "为什么乘两个比例？先给我一点提示。"
GOLD_FULL_UTTERANCE = "请完整说明这道题，并给出 △ADE 的面积。"
GOLD_PROBLEM_TEXT = (
    "△ABC 的面积为 175，D 在 AB 上，E 在 AC 上，AD:DB＝2:3，AE:EC＝3:4。"
)
GOLD_FIRST_HINT_STEP = "已提示比较 ADC 与 ABC，等待学生作答"
GOLD_SECOND_HINT_STEP = "已提示比较 ADE 与 ADC，等待学生作答"

JSON_OUTPUT_INSTRUCTION = (
    "请严格只输出一个 JSON 对象，不要使用 Markdown 代码围栏，不要输出其他文字。"
    "键名必须与下面完全一致，不要改成英文或其他别名。"
)
