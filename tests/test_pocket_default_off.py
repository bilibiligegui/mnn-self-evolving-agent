from __future__ import annotations

from pathlib import Path

import geothink_native as native
from geothink_phase1.pocket.decide import set_pocket_override
from geothink_phase1.pocket.settings import (
    pocket_initialization_error,
    pocket_logic_enabled,
    pocket_test_isolated,
    real_runtime_ready,
    real_weights_loaded,
    reset_pocket_runtime,
    set_pocket_test_isolation,
)
from hybrid_diagnosis import AREA_ITEMS, AREA_SKILLS, diagnose


def test_test_isolation_skips_real_pocket_without_a_product_switch():
    assert pocket_test_isolated() is True
    assert pocket_logic_enabled() is False
    assert pocket_initialization_error() == ""
    assert real_weights_loaded() is False


def test_env_value_does_not_disable_pocket(monkeypatch):
    set_pocket_test_isolation(False)
    monkeypatch.setenv("GEOTHINK_POCKET", "0")
    monkeypatch.setattr(
        "geothink_phase1.pocket.settings.ensure_official_weights",
        lambda: False,
    )
    if real_runtime_ready():
        assert pocket_logic_enabled() is True
        assert pocket_initialization_error() == ""
    else:
        assert pocket_logic_enabled() is False
        assert "初始化失败" in pocket_initialization_error()
        assert "关闭" not in pocket_initialization_error()
    assert real_weights_loaded() is False


def test_missing_mnn_reports_init_failure_and_retries(monkeypatch):
    set_pocket_test_isolation(False)
    monkeypatch.setattr(
        "geothink_phase1.pocket.settings.weights_available",
        lambda: True,
    )
    monkeypatch.setattr(
        "geothink_phase1.pocket.settings.mnn_runtime_importable",
        lambda: False,
    )
    assert pocket_logic_enabled() is False
    reason = pocket_initialization_error()
    assert "初始化失败" in reason
    assert "MNN" in reason
    assert "关闭" not in reason
    assert pocket_logic_enabled() is False
    from geothink_phase1.pocket.settings import begin_pocket_attempt

    begin_pocket_attempt()
    assert pocket_logic_enabled() is False
    assert "初始化失败" in pocket_initialization_error()


def test_override_enables_logic_but_not_real_weights():
    reset_pocket_runtime()
    set_pocket_override(lambda user, ctx: '{"decision":"use_cloud"}')
    assert pocket_logic_enabled() is True
    assert real_weights_loaded() is False
    set_pocket_override(None)


def test_default_path_still_loads_native_library():
    native.reset_loader()
    assert native.native_enabled() is True
    path = Path(native.loaded_library_path() or "")
    assert path.resolve() == (Path(__file__).resolve().parents[1] / "native/build/libgeothink.so").resolve()


def test_diagnose_four_keys_unchanged_with_pocket_default_off():
    out = diagnose(
        AREA_SKILLS,
        AREA_ITEMS,
        [{"event_id": "e1", "item_id": "I1_AD_AB", "correct": True}],
        target="I2_ADC_ABC_height",
    )
    assert list(out.keys()) == [
        "mixed_prediction",
        "model_predictions",
        "skill_estimates",
        "evidence_counts",
    ]
