from __future__ import annotations

from pathlib import Path

import geothink_native as native
from geothink_phase1.pocket.decide import set_pocket_override
from geothink_phase1.pocket.settings import (
    pocket_disabled_reason,
    pocket_forced_off,
    pocket_logic_enabled,
    pocket_requested,
    real_runtime_ready,
    real_weights_loaded,
    reset_pocket_runtime,
)
from hybrid_diagnosis import AREA_ITEMS, AREA_SKILLS, diagnose


def test_pocket_defaults_on_when_weights_and_runtime_ready(monkeypatch):
    monkeypatch.delenv("GEOTHINK_POCKET", raising=False)
    assert pocket_forced_off() is False
    if not real_runtime_ready():
        assert pocket_requested() is True
        assert pocket_logic_enabled() is False
        assert pocket_disabled_reason()
        return
    assert pocket_requested() is True
    assert pocket_logic_enabled() is True
    # 默认开启逻辑并不等于已经加载真实权重
    assert real_weights_loaded() is False


def test_pocket_forced_off_even_when_runtime_ready(monkeypatch):
    for value in ("0", "false", "off", "no", "f", "n", ""):
        monkeypatch.setenv("GEOTHINK_POCKET", value)
        assert pocket_requested() is False
        assert pocket_forced_off() is True
        assert pocket_logic_enabled() is False
        reason = pocket_disabled_reason()
        assert "显式关闭" in reason


def test_pocket_auto_disabled_without_weights(monkeypatch, tmp_path):
    monkeypatch.delenv("GEOTHINK_POCKET", raising=False)
    monkeypatch.setenv("GEOTHINK_POCKET_WEIGHTS", str(tmp_path / "missing-weights"))
    assert pocket_requested() is True
    assert pocket_logic_enabled() is False
    reason = pocket_disabled_reason()
    assert "权重" in reason
    assert "自动关闭" in reason


def test_pocket_auto_disabled_when_mnn_unimportable(monkeypatch):
    monkeypatch.delenv("GEOTHINK_POCKET", raising=False)
    monkeypatch.setattr(
        "geothink_phase1.pocket.settings.weights_available",
        lambda: True,
    )
    monkeypatch.setattr(
        "geothink_phase1.pocket.settings.mnn_runtime_importable",
        lambda: False,
    )
    assert pocket_requested() is True
    assert pocket_logic_enabled() is False
    reason = pocket_disabled_reason()
    assert "MNN" in reason
    assert "自动关闭" in reason


def test_override_enables_logic_but_not_real_weights(monkeypatch):
    monkeypatch.setenv("GEOTHINK_POCKET", "0")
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
