"""真实 MNN-Pocket-0.3B-MNN 生成会话。

生产路径：未显式关闭且官方权重与 MNN 运行时可用时，
经 MNN.llm.create(config.json) + load() 建立会话，用 response() 推理。
set_pocket_override 不得把 real_weights_loaded 置为 True。
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

from .settings import (
    HF_REPO_ID,
    HF_REPO_URL,
    mark_real_weights_loaded,
    mnn_runtime_importable,
    real_weights_loaded,
    weights_available,
    weights_dir,
)

_SKIP_REASON = ""
_session: Any = None
_lock = threading.Lock()


def config_json_path() -> Path:
    return weights_dir() / "config.json"


def _runtime_config_path() -> Path:
    """在官方权重目录生成采样更确定的会话配置，不改写官方 config.json。

    MNN 会在 config 同目录寻找 llm_config.json / 权重，因此必须写在权重目录内。
    """
    return weights_dir() / "config.geothink-runtime.json"


def _write_runtime_config() -> Path:
    official = config_json_path()
    data = json.loads(official.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        data = {}
    data["sampler_type"] = "greedy"
    data["temperature"] = 0.0
    data["top_k"] = 1
    data["top_p"] = 0.0
    data["min_p"] = 0.0
    dest = _runtime_config_path()
    dest.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return dest


def real_model_skip_reason() -> str:
    if real_weights_loaded() and _session is not None:
        return ""
    if _SKIP_REASON:
        return _SKIP_REASON
    if not weights_available():
        return (
            "未找到本地 MNN-Pocket-0.3B-MNN 权重"
            f"（目录 {weights_dir()} 不存在或没有 .mnn 文件）。"
            " 主验收不自动下载。如需真实推理，请从官方仓库合法获取："
            f" {HF_REPO_URL} （模型卡对应 {HF_REPO_ID}），"
            " 并通过 GEOTHINK_POCKET_WEIGHTS 指向该目录。"
        )
    if not config_json_path().is_file():
        return f"权重目录存在，但缺少官方 config.json：{config_json_path()}"
    if not mnn_runtime_importable():
        return "已发现权重目录，但本环境无法 import MNN / mnn 运行时，已跳过真实模型测试。"
    return "真实 MNN 会话尚未成功加载。"


def _is_llm_session(obj: Any) -> bool:
    return obj is not None and hasattr(obj, "response") and hasattr(obj, "load")


def try_load_real_model() -> tuple[bool, str]:
    """加载官方 config 并建立 MNN LLM 生成会话。失败只返回原因。"""
    global _session, _SKIP_REASON
    with _lock:
        return _try_load_locked()


def _try_load_locked() -> tuple[bool, str]:
    global _session, _SKIP_REASON
    if _is_llm_session(_session):
        mark_real_weights_loaded(True)
        _SKIP_REASON = ""
        return True, ""
    if not weights_available():
        _SKIP_REASON = real_model_skip_reason()
        mark_real_weights_loaded(False)
        return False, _SKIP_REASON
    cfg = config_json_path()
    if not cfg.is_file():
        _SKIP_REASON = f"权重目录存在，但缺少官方 config.json：{cfg}"
        mark_real_weights_loaded(False)
        return False, _SKIP_REASON
    if not mnn_runtime_importable():
        _SKIP_REASON = real_model_skip_reason()
        mark_real_weights_loaded(False)
        return False, _SKIP_REASON
    try:
        import MNN.llm as mllm  # type: ignore

        cfg_path = cfg
        try:
            cfg_path = _write_runtime_config()
        except Exception:
            cfg_path = cfg
        llm = mllm.create(str(cfg_path))
        llm.load()
        try:
            # 官方 config.json 默认 mixed + temperature=0.8，结构化决策需要更确定的采样。
            llm.set_config({
                "temperature": 0.0,
                "top_k": 1,
                "top_p": 0.0,
                "sampler_type": "greedy",
            })
        except Exception:
            pass
        try:
            llm.generate_init()
        except Exception:
            pass
        _session = llm
        mark_real_weights_loaded(True)
        _SKIP_REASON = ""
        return True, ""
    except Exception as exc:
        _session = None
        mark_real_weights_loaded(False)
        _SKIP_REASON = f"加载 MNN LLM 会话失败：{type(exc).__name__}"
        return False, _SKIP_REASON


def infer_text(prompt: str | list[dict[str, str]]) -> str:
    """用已加载的官方权重做一次生成。每次独立回合，先 reset + generate_init。

    prompt 可以是普通字符串，也可以是 [{'role': 'system'|'user'|..., 'content': ...}, ...]，
    后者会按模型 chat template 分成 system/user 回合，避免把调度规则全部塞进 user。
    """
    if not isinstance(prompt, (str, list)):
        prompt = str(prompt)
    with _lock:
        ok, reason = _try_load_locked()
        if not ok or not real_weights_loaded() or not _is_llm_session(_session):
            raise RuntimeError(reason or "real MNN backend unavailable")
        model = _session
        try:
            model.reset()
        except Exception:
            pass
        try:
            # reset() 不会清掉 context.current_token；残留会污染下一轮首 token。
            model.generate_init()
        except Exception:
            pass
        if isinstance(prompt, list):
            flat = "\n".join(str(m.get("content", "")) for m in prompt if isinstance(m, dict))
        else:
            flat = prompt
        text = flat
        try:
            wrapped = model.apply_chat_template(prompt)
            if isinstance(wrapped, str) and wrapped.strip():
                text = wrapped
        except Exception:
            text = flat
        out = model.response(text, False)
        if out is None:
            return ""
        return str(out)


def official_download_hint() -> str:
    return (
        "请只从 Hugging Face 官方仓库下载："
        f" {HF_REPO_URL} 。不要使用非官方镜像，不要绕过许可或登录墙。"
        f" 仓库 id：{HF_REPO_ID}。"
    )
