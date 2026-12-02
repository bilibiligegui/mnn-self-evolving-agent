from __future__ import annotations

from geothink_phase1.pocket.compress import (
    cached_summary,
    history_text_for_cloud,
    reset_summary_store,
)
from geothink_phase1.pocket.decide import set_pocket_override
from geothink_phase1.pocket.settings import compression_enabled


def _backend(user_text, context):
    if user_text != "__compress__":
        return '{"decision":"use_cloud"}'
    return (
        '{"user_goal":"求正方形面积","constraints":["只讨论正方形"],'
        '"confirmed_facts":[{"text":"边长为 12 cm","source":"m3"}],'
        '"user_corrections":[{"from":"边长 10 cm","to":"边长 12 cm","source":"m3"}],'
        '"open_items":["计算面积"],"guesses":[{"text":"可能还要涂色","source":"m1"}]}'
    )


def _long_history():
    early = []
    for i in range(8):
        early.append({"role": "student", "content": f"背景说明段落{i}：" + ("条件较长，" * 15)})
        early.append({"role": "tutor", "content": "记下了你的说明"})
    early.extend(
        [
            {"role": "student", "content": "正方形边长是 10 cm，后面要求面积"},
            {"role": "tutor", "content": "好的，记下边长 10 cm"},
            {"role": "student", "content": "更正：边长其实是 12 cm，不是 10"},
            {"role": "tutor", "content": "已按你的更正更新"},
            {"role": "student", "content": "请按最新边长继续"},
        ]
    )
    return early


def test_short_history_is_not_compressed(monkeypatch):
    set_pocket_override(_backend)
    monkeypatch.setenv("GEOTHINK_POCKET_COMPRESS", "1")
    text = history_text_for_cloud(
        [{"role": "student", "content": "你好"}, {"role": "tutor", "content": "请说题目"}],
        thread_id="short",
    )
    assert "较早对话摘要" not in text
    assert "你好" in text


def test_user_correction_is_kept_in_summary(monkeypatch):
    reset_summary_store()
    set_pocket_override(_backend)
    monkeypatch.setenv("GEOTHINK_POCKET_COMPRESS", "1")
    monkeypatch.setenv("GEOTHINK_POCKET_COMPRESS_TOKENS", "50")
    monkeypatch.setenv("GEOTHINK_POCKET_KEEP_TURNS", "2")
    assert compression_enabled() is True
    messages = _long_history()
    text = history_text_for_cloud(messages, thread_id="corr")
    assert "12 cm" in text or "12" in text
    assert "更正" in text
    # 原文未被覆盖：缓存只是摘要，visible 列表本身仍完整
    assert messages[-3]["content"].startswith("更正")
    rec = cached_summary("corr")
    assert rec is not None
    first = history_text_for_cloud(messages, thread_id="corr")
    # 同一段历史只压缩一次，再次调用复用
    assert first == text


def test_summary_failure_falls_back_to_original(monkeypatch):
    reset_summary_store()

    def _bad(user_text, context):
        if user_text == "__compress__":
            raise RuntimeError("boom")
        return '{"decision":"use_cloud"}'

    set_pocket_override(_bad)
    monkeypatch.setenv("GEOTHINK_POCKET_COMPRESS", "1")
    monkeypatch.setenv("GEOTHINK_POCKET_COMPRESS_TOKENS", "50")
    messages = _long_history()
    text = history_text_for_cloud(messages, thread_id="fail")
    assert "较早对话摘要" not in text
    assert "边长其实是 12" in text


def test_compression_does_not_write_into_visible_messages(monkeypatch):
    reset_summary_store()
    set_pocket_override(_backend)
    monkeypatch.setenv("GEOTHINK_POCKET_COMPRESS", "1")
    monkeypatch.setenv("GEOTHINK_POCKET_COMPRESS_TOKENS", "50")
    messages = _long_history()
    original = [dict(m) for m in messages]
    history_text_for_cloud(messages, thread_id="vis")
    assert messages == original
