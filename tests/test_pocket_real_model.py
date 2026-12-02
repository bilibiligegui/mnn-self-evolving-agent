from __future__ import annotations

import os
from pathlib import Path

import pytest

from geothink_phase1.generate import generate, set_generate_override
from geothink_phase1.pocket.decide import set_pocket_override
from geothink_phase1.pocket.mnn_backend import (
    infer_text,
    official_download_hint,
    real_model_skip_reason,
    try_load_real_model,
)
from geothink_phase1.pocket.runtime import try_handle_user_message
from geothink_phase1.pocket.settings import (
    pocket_logic_enabled,
    real_weights_loaded,
    reset_pocket_runtime,
    weights_available,
)

_SECRET_FILE = Path("/home/box/secrets/geothink-deepseek.env")


def _require_real_model() -> None:
    ok, reason = try_load_real_model()
    if not ok or not real_weights_loaded():
        # 权重或运行时确实不可用才跳过；不得因「未接入会话」跳过。
        pytest.skip(reason or real_model_skip_reason())


def _load_deepseek_key_into_env(monkeypatch) -> tuple[bool, str]:
    """进程内读取本机密钥文件。不返回、不记录密钥内容。"""
    if os.environ.get("DEEPSEEK_API_KEY", "").strip():
        return True, ""
    if not _SECRET_FILE.is_file():
        return False, "未找到本机密钥文件，跳过需要云端 DeepSeek 的部分"
    try:
        text = _SECRET_FILE.read_text(encoding="utf-8")
    except OSError:
        return False, "无法读取本机密钥文件，跳过需要云端 DeepSeek 的部分"
    found = False
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if not line.startswith("DEEPSEEK_API_KEY="):
            continue
        value = line.split("=", 1)[1].strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        if value:
            monkeypatch.setenv("DEEPSEEK_API_KEY", value)
            found = True
            break
    del text
    if not found:
        return False, "密钥文件中没有可用的 DEEPSEEK_API_KEY，跳过需要云端 DeepSeek 的部分"
    return True, ""


def test_official_download_hint_points_to_huggingface():
    hint = official_download_hint()
    assert "huggingface.co/taobao-mnn/MNN-Pocket-0.3B-MNN" in hint
    assert "非官方镜像" in hint


def test_real_model_loads_weights_and_infers():
    """真实冒烟：必须实际加载官方权重并推理，不得因未接入会话而跳过。"""
    if not weights_available():
        pytest.skip(real_model_skip_reason())
    ok, reason = try_load_real_model()
    assert ok, reason
    assert real_weights_loaded() is True
    assert "未接入" not in (reason or "")
    out = infer_text("1+1=")
    assert isinstance(out, str) and out.strip()
    assert "2" in out


def test_override_does_not_mark_real_weights_loaded(monkeypatch):
    reset_pocket_runtime()
    set_pocket_override(lambda user, ctx: '{"decision":"use_cloud","reason":"override"}')
    monkeypatch.setenv("GEOTHINK_POCKET", "1")
    assert pocket_logic_enabled() is True
    assert real_weights_loaded() is False


def test_real_local_tool_call_without_cloud(monkeypatch):
    _require_real_model()
    monkeypatch.setenv("GEOTHINK_POCKET", "1")
    monkeypatch.delenv("GEOTHINK_LLM_PROVIDER", raising=False)
    set_pocket_override(None)
    set_generate_override(
        lambda role, messages, ver: (_ for _ in ()).throw(RuntimeError("cloud should not run for local tool"))
    )
    assert pocket_logic_enabled() is True
    state = try_handle_user_message("请计算 175*6/35")
    assert real_weights_loaded() is True
    assert state is not None, "真实小模型应走出本地工具路径"
    assert "30" in (state.get("reply_text") or "")
    assert state.get("selected_action") is None


def test_real_invalid_output_falls_back_and_optional_cloud(monkeypatch):
    """真实模型直接生成非 JSON 时，解析失败并回退云端；不代替 select_action。"""
    from geothink_phase1.pocket.decide import parse_decision

    _require_real_model()
    monkeypatch.setenv("GEOTHINK_POCKET", "1")
    monkeypatch.delenv("GEOTHINK_LLM_PROVIDER", raising=False)
    set_pocket_override(None)
    set_generate_override(None)
    # 不用决策系统提示包裹，以便得到非 JSON 的真实生成（决策提示下模型常会改输出 use_cloud）。
    raw = infer_text("请用表情符号随便唱一首歌，不要输出JSON，不要提工具。啦啦啦")
    assert real_weights_loaded() is True
    decision = parse_decision(raw)
    assert decision.parse_ok is False
    assert decision.fallback_to_cloud is True
    assert decision.kind == "use_cloud"

    # 产品决策路径上，非工具请求不得由 Pocket 选定教学动作。
    state = try_handle_user_message("为什么乘两个比例？先给我一点提示。")
    assert state is None

    ready, why = _load_deepseek_key_into_env(monkeypatch)
    if not ready:
        pytest.skip(why)
    result = generate("tutor", [{"role": "user", "content": "请只输出一个 JSON 对象：{\"动作\":\"追问\",\"题目\":\"未确定\",\"给学生的说明\":\"好\"}"}], "v1")
    if not result.get("ok"):
        pytest.skip(f"DeepSeek 云端回退未能完成（error={result.get('error')}），不伪造回复")
    assert isinstance(result.get("content"), str) and result["content"].strip()


def test_real_compression_keeps_latest_correction(monkeypatch):
    _require_real_model()
    monkeypatch.setenv("GEOTHINK_POCKET", "1")
    monkeypatch.setenv("GEOTHINK_POCKET_COMPRESS", "1")
    monkeypatch.setenv("GEOTHINK_POCKET_COMPRESS_TOKENS", "50")
    monkeypatch.setenv("GEOTHINK_POCKET_KEEP_TURNS", "2")
    set_pocket_override(None)
    from geothink_phase1.pocket.compress import history_text_for_cloud, reset_summary_store

    reset_summary_store()
    messages = []
    for i in range(6):
        messages.append({"role": "student", "content": f"背景说明{i}：" + ("条件较长，" * 12)})
        messages.append({"role": "tutor", "content": "记下了"})
    messages.extend(
        [
            {"role": "student", "content": "正方形边长是 10 cm"},
            {"role": "tutor", "content": "记下 10 cm"},
            {"role": "student", "content": "更正：边长其实是 12 cm，不是 10"},
            {"role": "tutor", "content": "已更新"},
            {"role": "student", "content": "请按最新边长继续"},
        ]
    )
    text = history_text_for_cloud(messages, thread_id="real-corr")
    assert real_weights_loaded() is True
    assert "12" in text
