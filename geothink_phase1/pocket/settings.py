"""Pocket 是内建组件：启动时准备官方权重，不提供产品开关。

测试可通过 set_pocket_test_isolation 避免下载和真实模型。那不是产品设置。
假后端不得被当成真实权重已加载。
"""

from __future__ import annotations

import os
import sys
import threading
from pathlib import Path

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

_falsy = {"0", "false", "f", "no", "n", "off", ""}

# 仅在成功加载真实 MNN 会话后置 True；set_pocket_override 不得改写此项。
_real_weights_loaded = False
_init_error = ""
_fetch_error = ""
_test_isolation = False
# 同一次启动或同一轮里失败不重复下载；begin_pocket_attempt 之后会再试。
_attempt_generation = 0
_attempted_generation = -1
_init_lock = threading.Lock()


def _flag(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


def set_pocket_test_isolation(active: bool) -> None:
    """测试专用。为真时不下载权重、不加载真实模型。不是产品设置。"""
    global _test_isolation
    _test_isolation = bool(active)


def pocket_test_isolated() -> bool:
    return _test_isolation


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


def fetch_error() -> str:
    return _fetch_error


def pocket_initialization_error() -> str:
    """最近一次初始化失败说明。空字符串表示当前没有失败要报告。"""
    return _init_error


def begin_pocket_attempt() -> None:
    """新的一轮或新的一次启动。上一轮的初始化失败不会阻止再试。"""
    global _attempt_generation
    _attempt_generation += 1


def ensure_official_weights() -> bool:
    """权重不在时，从官方 Hugging Face 仓库下载到 weights_dir()。

    测试隔离时不下载。失败返回 False，不抛异常，也不把组件标成关闭。
    """
    global _fetch_error
    try:
        if weights_available():
            return True
        if _test_isolation:
            return False
        from .fetch import fetch_official_weights

        fetch_official_weights(weights_dir())
    except Exception as exc:
        _fetch_error = type(exc).__name__
        return False
    if not weights_available():
        _fetch_error = _fetch_error or "incomplete"
        return False
    _fetch_error = ""
    return True


def initialize_pocket() -> bool:
    """准备内建 Pocket：缺权重就下载，然后确认 MNN 能否导入。

    成功返回 True。失败把原因写入 pocket_initialization_error()，返回 False，
    供本轮改走云端教学。下一次 begin_pocket_attempt() 会再试。不抛异常。
    """
    global _init_error, _attempted_generation, _fetch_error
    if _override_present():
        _init_error = ""
        return True
    if _test_isolation:
        return False
    if real_runtime_ready():
        _init_error = ""
        _fetch_error = ""
        return True
    with _init_lock:
        if real_runtime_ready():
            _init_error = ""
            return True
        if _attempted_generation == _attempt_generation and _init_error:
            return False
        _attempted_generation = _attempt_generation
        _fetch_error = ""
        if not weights_available():
            ensure_official_weights()
        if not weights_available():
            detail = _fetch_error or "missing"
            _init_error = (
                f"Pocket 初始化失败：官方权重尚未就绪（{detail}）。"
                f"目标目录 {weights_dir()}。"
                f"将从 {HF_REPO_URL} 再试。本轮教学仍走云端。"
            )
            return False
        if not mnn_runtime_importable():
            _init_error = (
                "Pocket 初始化失败：官方权重已在本地，但当前进程无法 import MNN。"
                "本轮教学仍走云端，下次仍会再试。"
            )
            return False
        _init_error = ""
        return True


def report_pocket_initialization_failure() -> str:
    """把初始化失败写到 stderr。没有失败时不做任何事。"""
    if not _init_error:
        return ""
    print(_init_error, file=sys.stderr)
    return _init_error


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


def state_dir() -> Path:
    """Demand, samples, training jobs, and the live model pointer. Not a product switch."""
    raw = _flag("GEOTHINK_POCKET_STATE_DIR")
    return Path(raw).expanduser() if raw else PROJECT_DIR / "logs" / "pocket_state"


def generated_tools_dir() -> Path:
    raw = _flag("GEOTHINK_GENERATED_TOOLS")
    return Path(raw).expanduser() if raw else PROJECT_DIR / "generated_tools"


def _positive_int(name: str, default: int) -> int:
    raw = _flag(name)
    if not raw:
        return default
    try:
        return max(1, int(raw))
    except ValueError:
        return default


def train_min_samples() -> int:
    return _positive_int("GEOTHINK_POCKET_TRAIN_MIN_SAMPLES", 8)


def ship_min_samples() -> int:
    return _positive_int("GEOTHINK_POCKET_SHIP_MIN_SAMPLES", 4)


def ship_min_delta() -> float:
    raw = _flag("GEOTHINK_POCKET_SHIP_MIN_DELTA")
    if not raw:
        return 0.0
    try:
        return float(raw)
    except ValueError:
        return 0.0


def rollback_error_threshold() -> int:
    return _positive_int("GEOTHINK_POCKET_ROLLBACK_ERRORS", 3)


def compression_flag_on() -> bool:
    raw = _flag(POCKET_COMPRESS_ENV, "1").lower()
    if raw in _falsy:
        return False
    return True


def _override_present() -> bool:
    from .decide import pocket_override

    return pocket_override() is not None


def pocket_logic_enabled() -> bool:
    """本轮能否使用 Pocket 逻辑（工具 / 压缩 / 起草）。

    测试注入假后端即可启用逻辑，但 real_weights_loaded() 仍为 False。
    产品路径没有关闭开关：先初始化官方权重和 MNN。初始化失败时返回 False，
    调用方本轮改走云端，并应报告 pocket_initialization_error()。
    """
    return initialize_pocket()


def compression_enabled() -> bool:
    return pocket_logic_enabled() and compression_flag_on()


def reset_pocket_runtime() -> None:
    """测试清理：清掉加载标记、初始化记录与假后端。不改变测试隔离。"""
    global _real_weights_loaded, _init_error, _fetch_error, _attempt_generation, _attempted_generation
    _real_weights_loaded = False
    _init_error = ""
    _fetch_error = ""
    _attempt_generation = 0
    _attempted_generation = -1
    from .decide import set_pocket_override

    set_pocket_override(None)
    from .compress import reset_summary_store

    reset_summary_store()
    from .usage import reset_usage
    from .tools import reset_extra_tools

    reset_usage()
    reset_extra_tools()
    try:
        from .mnn_backend import reset_sessions

        reset_sessions()
    except Exception:
        pass
