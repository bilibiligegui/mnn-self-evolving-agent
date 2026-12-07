from __future__ import annotations

import pytest

from geothink_phase1.admission import reset_admission
from geothink_phase1.generate import set_generate_override
from geothink_phase1.pocket.background import reset_background
from geothink_phase1.pocket.settings import reset_pocket_runtime, set_pocket_test_isolation

# 教学用例会连续发消息，也会在一回合里多次调用云端。这里放宽间隔和额度，
# 避免把原有用例卷进网站限额。默认值由准入单测在未设置这些变量时核对。
_LOOSE_ADMISSION_QUOTAS = {
    "GEOTHINK_USER_HOURLY_MICRO_CNY": "1000000000000",
    "GEOTHINK_USER_HOURLY_WEIGHTED_TOKENS": "1000000000000",
    "GEOTHINK_USER_DAILY_MICRO_CNY": "1000000000000",
    "GEOTHINK_USER_DAILY_WEIGHTED_TOKENS": "1000000000000",
    "GEOTHINK_PLAIN_DAILY_MICRO_CNY": "1000000000000",
    "GEOTHINK_PLAIN_DAILY_WEIGHTED_TOKENS": "1000000000000",
    "GEOTHINK_AI_IP_DAILY_MICRO_CNY": "1000000000000",
    "GEOTHINK_AI_IP_DAILY_WEIGHTED_TOKENS": "1000000000000",
    "GEOTHINK_PLATFORM_DAILY_MICRO_CNY": "1000000000000",
    "GEOTHINK_PLATFORM_DAILY_WEIGHTED_TOKENS": "1000000000000",
}


@pytest.fixture(autouse=True)
def _reset_generate_override(tmp_path, monkeypatch):
    # 测试专用隔离：黄金教学用例不下载、不加载真实 Pocket 模型。
    # 要测初始化或真实权重时，在用例里调用 set_pocket_test_isolation(False)。
    monkeypatch.setenv("GEOTHINK_POCKET_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("GEOTHINK_GENERATED_TOOLS", str(tmp_path / "generated"))
    monkeypatch.setenv("GEOTHINK_AI_MIN_INTERVAL_SEC", "0")
    for name, value in _LOOSE_ADMISSION_QUOTAS.items():
        monkeypatch.setenv(name, value)
    reset_admission()
    set_pocket_test_isolation(True)
    yield
    set_generate_override(None)
    reset_background()
    reset_pocket_runtime()
    reset_admission()
    set_pocket_test_isolation(False)
    try:
        from geothink_phase1.pocket.train import set_trainer_for_test

        set_trainer_for_test(None)
    except Exception:
        pass
