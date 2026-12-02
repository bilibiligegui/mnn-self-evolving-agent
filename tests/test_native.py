from __future__ import annotations

import os
from pathlib import Path

import pytest

from hybrid_diagnosis import (
    AREA_ITEMS,
    AREA_SKILLS,
    diagnose,
    diagnose_python,
    list_active_models,
    register_model,
    set_active_models,
)
from geothink_phase1.scoring import (
    assemble_confirmed_gaps,
    assemble_identifiable_evidence,
    normalize_probe_id,
    score_official_item,
    teaching_items,
)

REPO = Path(__file__).resolve().parents[1]
DEFAULT_SO = REPO / "native" / "build" / "libgeothink.so"


@pytest.fixture
def restore_native():
    yield
    os.environ.pop("GEOTHINK_NATIVE", None)
    os.environ.pop("GEOTHINK_NATIVE_LIB", None)
    import geothink_native as native

    native.reset_loader()


def test_default_loads_libgeothink_so(restore_native):
    import geothink_native as native

    native.reset_loader()
    assert native.native_enabled() is True
    path = native.loaded_library_path()
    assert path is not None
    resolved = Path(path).resolve()
    assert resolved == DEFAULT_SO.resolve()
    assert resolved.is_file()


def test_diagnose_default_path_matches_python_reference(restore_native):
    import geothink_native as native

    native.reset_loader()
    assert native.native_enabled() is True
    answers = [{"event_id": "e1", "item_id": "I1_AD_AB", "correct": True}]
    native_out = diagnose(AREA_SKILLS, AREA_ITEMS, answers, target="I2_ADC_ABC_height")
    py_out = diagnose_python(AREA_SKILLS, AREA_ITEMS, answers, target="I2_ADC_ABC_height")
    assert list(native_out.keys()) == [
        "mixed_prediction",
        "model_predictions",
        "skill_estimates",
        "evidence_counts",
    ]
    assert "identifiable_evidence" not in native_out
    assert "confirmed_gaps" not in native_out
    assert list(native_out["model_predictions"].keys()) == list(py_out["model_predictions"].keys())
    assert native_out["mixed_prediction"] == pytest.approx(py_out["mixed_prediction"], abs=1e-12)
    for name, value in py_out["model_predictions"].items():
        assert native_out["model_predictions"][name] == pytest.approx(value, abs=1e-12)
    for skill, value in py_out["skill_estimates"].items():
        assert native_out["skill_estimates"][skill] == pytest.approx(value, abs=1e-12)
    assert native_out["evidence_counts"] == py_out["evidence_counts"]


def test_fallback_when_geothink_native_is_zero(restore_native):
    import geothink_native as native

    os.environ["GEOTHINK_NATIVE"] = "0"
    native.reset_loader()
    assert native.native_enabled() is False
    assert native.loaded_library_path() is None
    answers = [{"event_id": "e1", "item_id": "I1_AD_AB", "correct": True}]
    out = diagnose(AREA_SKILLS, AREA_ITEMS, answers, target="I2_ADC_ABC_height")
    k1, k2 = AREA_SKILLS
    assert out["skill_estimates"][k1] == pytest.approx(0.81818, abs=0.02)
    assert out["skill_estimates"][k2] == pytest.approx(0.50, abs=0.01)
    assert out["evidence_counts"][k1] == 1
    assert out["evidence_counts"][k2] == 0
    assert score_official_item("S1", "AD/AB＝2/5") is True
    assert normalize_probe_id("S1'") == "S1′"


def test_missing_library_raises_when_not_disabled(restore_native, tmp_path):
    import geothink_native as native

    missing = tmp_path / "no-such-libgeothink.so"
    os.environ["GEOTHINK_NATIVE_LIB"] = str(missing)
    native.reset_loader()
    with pytest.raises(RuntimeError, match="找不到 libgeothink.so"):
        native.require_lib()


def test_extra_registered_model_merges_in_python_key_order(restore_native):
    import geothink_native as native

    native.reset_loader()
    assert native.native_enabled() is True
    original = list_active_models()

    def dummy(_skills, _items, _answers, _target):
        return {"prediction": 0.25, "skill_estimates": {s: 0.0 for s in _skills}}

    register_model("DummyNativeMerge", dummy, activate=False)
    try:
        set_active_models(["A-CDM", "DINA", "DummyNativeMerge"])
        answers = [{"event_id": "e1", "item_id": "I1_AD_AB", "correct": True}]
        out = diagnose(
            AREA_SKILLS,
            AREA_ITEMS,
            answers,
            target="I2_ADC_ABC_height",
            external_predictions={"ExtZ": 0.4},
        )
        assert list(out["model_predictions"].keys()) == ["A-CDM", "DINA", "DummyNativeMerge", "ExtZ"]
        preds = out["model_predictions"]
        expected = (preds["A-CDM"] + preds["DINA"] + preds["DummyNativeMerge"] + preds["ExtZ"]) / 4.0
        assert out["mixed_prediction"] == pytest.approx(expected, abs=1e-12)
        # skill_estimates still from DINA
        py = diagnose_python(AREA_SKILLS, AREA_ITEMS, answers, target="I2_ADC_ABC_height")
        for skill, value in py["skill_estimates"].items():
            assert out["skill_estimates"][skill] == pytest.approx(value, abs=1e-12)
    finally:
        set_active_models(original)


def test_whole_item_dict_answer_keeps_find_item_behavior(restore_native):
    import geothink_native as native

    native.reset_loader()
    custom = {
        "id": "TEMP_ONLY",
        "label": "temporary",
        "q": [1, 0],
        "s": 0.10,
        "g": 0.20,
    }
    answers = [{"event_id": "e1", "item": custom, "correct": True}]
    out = diagnose(AREA_SKILLS, AREA_ITEMS, answers, target="I2_ADC_ABC_height")
    py = diagnose_python(AREA_SKILLS, AREA_ITEMS, answers, target="I2_ADC_ABC_height")
    assert out["evidence_counts"] == py["evidence_counts"]
    assert out["mixed_prediction"] == pytest.approx(py["mixed_prediction"], abs=1e-12)
    for skill, value in py["skill_estimates"].items():
        assert out["skill_estimates"][skill] == pytest.approx(value, abs=1e-12)


def test_official_scoring_and_assemble_match_python(restore_native):
    import geothink_native as native
    from geothink_phase1.scoring import (
        _assemble_confirmed_gaps_python,
        _assemble_identifiable_evidence_python,
        _normalize_probe_id_python,
        _score_official_item_python,
    )

    native.reset_loader()
    samples = [
        ("S1", "AD/AB＝2/5"),
        ("S1'", "2/5"),
        ("S1", "2:3"),
        ("S1", "2/3"),
        ("S1", "不知道"),
        ("S1′", "AE/AC＝3/7"),
        ("S1`", "3/4"),
        ("S2", "面积比是 2/5，因为同高"),
        ("S2", "面积比是 2/5"),
        ("S2", "ADE 与 ABC 的面积比是 2/5，同高"),
        ("S2′", "面积比是 3/7，因为同高"),
        ("C1", "AD/AB＝2/5，所以 ADC 与 ABC 面积比等于 2/5，同高"),
        ("C1", "AD/AB＝2/3，面积比"),
        ("I1_AD_AB", "2/5"),
        ("unknown", "2/5"),
    ]
    for ident, text in samples:
        assert score_official_item(ident, text) == _score_official_item_python(ident, text)
        assert normalize_probe_id(ident) == _normalize_probe_id_python(ident)

    events = [
        {"event_id": "e1", "item_id": "S1", "correct": True},
        {"event_id": "e2", "item_id": "S2", "correct": False},
        {"event_id": "skip", "item_id": "NO_SUCH_ITEM", "correct": True},
        {"event_id": "e3", "item_id": "C1", "correct": True},
    ]
    ident = assemble_identifiable_evidence(events, skills=list(AREA_SKILLS), items=teaching_items())
    ident_py = _assemble_identifiable_evidence_python(
        events, skills=list(AREA_SKILLS), items=teaching_items()
    )
    assert ident == ident_py
    assert assemble_confirmed_gaps(ident) == _assemble_confirmed_gaps_python(ident_py)
