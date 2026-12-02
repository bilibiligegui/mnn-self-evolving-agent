from __future__ import annotations

import pytest

from geothink_phase1.generate import set_generate_override
from geothink_phase1.pocket.background import reset_background
from geothink_phase1.pocket.settings import reset_pocket_runtime, set_pocket_test_isolation


@pytest.fixture(autouse=True)
def _reset_generate_override():
    # 测试专用隔离：黄金教学用例不下载、不加载真实 Pocket 模型。
    # 要测初始化或真实权重时，在用例里调用 set_pocket_test_isolation(False)。
    set_pocket_test_isolation(True)
    yield
    set_generate_override(None)
    reset_background()
    reset_pocket_runtime()
    set_pocket_test_isolation(False)
