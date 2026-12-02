from __future__ import annotations

import os

import pytest

from geothink_phase1.generate import set_generate_override
from geothink_phase1.pocket.settings import reset_pocket_runtime


@pytest.fixture(autouse=True)
def _reset_generate_override(monkeypatch):
    # 教学 / 黄金用例等测试显式关闭 Pocket，避免本机权重就绪时默认走真实推理。
    # 测「未设置时默认开启」的用例请自行 monkeypatch.delenv("GEOTHINK_POCKET")。
    if "GEOTHINK_POCKET" not in os.environ:
        monkeypatch.setenv("GEOTHINK_POCKET", "0")
    yield
    set_generate_override(None)
    reset_pocket_runtime()
