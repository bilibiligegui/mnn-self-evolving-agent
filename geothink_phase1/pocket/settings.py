"""Pocket 开关与路径。权重与 MNN 可用时默认开启；勿把假后端当成真实权重已加载。"""

from __future__ import annotations

import os
from pathlib import Path

POCKET_ENV = "GEOTHINK_POCKET"
POCKET_WEIGHTS_ENV = "GEOTHINK_POCKET_WEIGHTS"
POCKET_COMPRESS_ENV = "GEOTHINK_POCKET_COMPRESS"
POCKET_TOKEN_BUDGET_ENV = "GEOTHINK_POCKET_COMPRESS_TOKENS"
POCKET_KEEP_TURNS_ENV = "GEOTHINK_POCKET_KEEP_TURNS"
POCKET_MAX_REPAIRS_ENV = "GEOTHINK_POCKET_MAX_REPAIRS"

HF_REPO_ID = "taobao-mnn/MNN-Pocket-0.3B-MNN"
HF_REPO_URL = "https://huggingface.co/taobao-mnn/MNN-Pocket-0.3B-MNN"
HF_SOURCE_REPO = "https://huggingface.co/taobao-mnn/MNN-Pocket-0.3B"

PROJECT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_WEIGHTS_DIR = PROJECT_DIR / "models" / "MNN-Pocket-0.3B-MNN"
DEFAULT_TOKEN_BUDGET = 2048
DEFAULT_KEEP_TURNS = 2
DEFAULT_MAX_REPAIRS = 3

_truthy = {"1", "true", "t", "yes", "y", "on"}
_falsy = {"0", "false", "f", "no", "n", "off", ""}

# 仅在成功加载真实 MNN 会话后置 True；set_pocket_override 不得改写此项。
_real_weights_loaded = False
_disabled_reason = ""


def _flag(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


def _pocket_env_raw() -> str | None:
    """未设置时返回 None；设置了则返回去空白、小写后的值。"""
    if POCKET_ENV not in os.environ:
        return None
    return os.environ.get(POCKET_ENV, "").strip().lower()


def pocket_forced_off() -> bool:
    """显式 GEOTHINK_POCKET=0 / false / off / no 等必须强制关闭。"""
    raw = _pocket_env_raw()
    return raw is not None and raw in _falsy


def pocket_requested() -> bool:
    """未设置环境变量时视为请求开启；显式假值则关闭；显式真值则开启。"""
    raw = _pocket_env_raw()
    if raw is None:
        return True
    if raw in _falsy:
        return False
    return raw in _truthy


def weights_dir() -> Path:
    raw = _flag(POCKET_WEIGHTS_ENV)
    return Path(raw).expanduser() if raw else DEFAULT_WEIGHTS_DIR


def _looks_like_mnn_weights(path: Path) -> bool:
    if not path.is_dir():
        return False
    names = {p.name.lower() for p in path.iterdir() if p.is_file()}
    if any(n.endswith(".mnn") or n.endswith(".llm.mnn") for n in names):
        return True
    # 官方 MNN LLM 目录通常还有 llm.mnn / config.json / tokenizer.txt
    if "config.json" in names and any("mnn" in n for n in names):
        return True
    return False


def weights_available() -> bool:
    try:
        return _looks_like_mnn_weights(weights_dir())
    except OSError:
        return False


def mnn_runtime_importable() -> bool:
    try:
        import MNN  # noqa: F401
        return True
    except Exception:
        try:
            import mnn  # noqa: F401
            return True
        except Exception:
            return False


def real_runtime_ready() -> bool:
    return weights_available() and mnn_runtime_importable()


def real_weights_loaded() -> bool:
    """仅真实 MNN 权重加载成功后为 True。注入假后端时必须保持 False。"""
    return _real_weights_loaded


def mark_real_weights_loaded(value: bool) -> None:
    global _real_weights_loaded
    _real_weights_loaded = bool(value)


def token_budget() -> int:
    raw = _flag(POCKET_TOKEN_BUDGET_ENV)
    if not raw:
        return DEFAULT_TOKEN_BUDGET
    try:
        return max(1, int(raw))
    except ValueError:
        return DEFAULT_TOKEN_BUDGET


def keep_recent_turns() -> int:
    raw = _flag(POCKET_KEEP_TURNS_ENV)
    if not raw:
        return DEFAULT_KEEP_TURNS
    try:
        return max(0, int(raw))
    except ValueError:
        return DEFAULT_KEEP_TURNS


def max_repairs() -> int:
    raw = _flag(POCKET_MAX_REPAIRS_ENV)
    if not raw:
        return DEFAULT_MAX_REPAIRS
    try:
        return max(0, int(raw))
    except ValueError:
        return DEFAULT_MAX_REPAIRS


def compression_flag_on() -> bool:
    raw = _flag(POCKET_COMPRESS_ENV, "1").lower()
    if raw in _falsy:
        return False
    return True


def _override_present() -> bool:
    from .decide import pocket_override

    return pocket_override() is not None


def pocket_logic_enabled() -> bool:
    """是否运行 Pocket 逻辑（工具 / 压缩 / 起草）。

    测试注入假后端即可启用逻辑，但 real_weights_loaded() 仍为 False。
    生产路径：未显式关闭且官方权重与 MNN 运行时可用时默认开启。
    显式 GEOTHINK_POCKET=0（及 false/off/no 等既有假值）强制关闭。
    无权重或无法 import MNN 时自动关闭，走原云端教学路径。
    """
    global _disabled_reason
    if _override_present():
        _disabled_reason = ""
        return True
    if pocket_forced_off() or not pocket_requested():
        _disabled_reason = (
            "已显式关闭 Pocket（GEOTHINK_POCKET=0 或 false/off/no 等），"
            "即使权重和运行时可用也不会启用"
        )
        return False
    if not weights_available():
        _disabled_reason = (
            f"未找到可用权重（查找目录：{weights_dir()}），已自动关闭 Pocket，走原云端教学路径。"
            " 请从官方仓库合法下载后把路径设到 GEOTHINK_POCKET_WEIGHTS。"
            f" 源：{HF_SOURCE_REPO} ；端侧权重：{HF_REPO_URL}"
        )
        return False
    if not mnn_runtime_importable():
        _disabled_reason = (
            "已找到权重目录，但本环境无法 import MNN 运行时，已自动关闭 Pocket，走原云端教学路径"
        )
        return False
    _disabled_reason = ""
    return True


def compression_enabled() -> bool:
    return pocket_logic_enabled() and compression_flag_on()


def pocket_disabled_reason() -> str:
    if pocket_logic_enabled():
        return ""
    return _disabled_reason or "Pocket 未启用"


def reset_pocket_runtime() -> None:
    """测试隔离：清掉加载标记与假后端。"""
    global _real_weights_loaded, _disabled_reason
    _real_weights_loaded = False
    _disabled_reason = ""
    from .decide import set_pocket_override

    set_pocket_override(None)
    from .compress import reset_summary_store

    reset_summary_store()
    from .usage import reset_usage
    from .tools import reset_extra_tools

    reset_usage()
    reset_extra_tools()
