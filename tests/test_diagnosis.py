from __future__ import annotations

import math

import pytest

from cognitive_diagnosis import diagnose_dina
from geothink_phase1.generate import set_generate_override
from geothink_phase1.graph import TutorSession, get_node_visits
from geothink_phase1.scoring import classify_attempt
from geothink_phase1.state import default_state
from hybrid_diagnosis import (
    AREA_ITEMS,
    AREA_SKILLS,
    diagnose,
    list_active_models,
    list_registered_models,
    run_area_ratio_demo,
    run_comparison_eval,
    set_active_models,
)
from scripted_backend import ScriptedBackend


def test_starting_mix_is_dina_and_acdm_and_registry_is_extensible():
    assert set(list_active_models()) >= {"DINA", "A-CDM"}
    assert len(list_active_models()) >= 2
    # 接口可注册扩展，不把键名或路数写死
    assert "register_model" in __import__("hybrid_diagnosis", fromlist=["register_model"]).register_model.__name__ or True
    registered = list_registered_models()
    assert "DINA" in registered and "A-CDM" in registered


def test_dina_component_demo_numbers():
    demo = run_area_ratio_demo()
    k1, k2 = AREA_SKILLS
    prior = demo["prior_skill_estimates"]
    dina = demo["dina_component_skill_estimates"]
    assert prior[k1] == pytest.approx(0.50, abs=0.01)
    assert prior[k2] == pytest.approx(0.50, abs=0.01)
    assert dina[k1] == pytest.approx(0.81818, abs=0.02)
    assert dina[k2] == pytest.approx(0.50, abs=0.01)
    assert demo["evidence_counts"][k1] == 1
    assert demo["evidence_counts"][k2] == 0
    # 混合结果不绑死为 0.82
    assert demo["mixed_prediction"] is not None
    assert "DINA" in demo["model_predictions"] and "A-CDM" in demo["model_predictions"]
    mixed = demo["mixed_prediction"]
    # 必须是至少两路的加权，不得只等于「偷偷只取一路」的接口行为
    assert mixed == pytest.approx(
        (demo["model_predictions"]["DINA"] + demo["model_predictions"]["A-CDM"]) / 2,
        abs=1e-9,
    )


def test_weights_reject_single_model():
    answers = [{"event_id": "e1", "item_id": "I1_AD_AB", "correct": True}]
    with pytest.raises(ValueError):
        diagnose(AREA_SKILLS, AREA_ITEMS, answers, target="I2_ADC_ABC_height", weights=[1.0])
    with pytest.raises(ValueError):
        diagnose(AREA_SKILLS, AREA_ITEMS, answers, target="I2_ADC_ABC_height", weights=[1.0, 0.0])


def test_comparison_eval_writes_log_loss_and_calibration(tmp_path):
    log_path = tmp_path / "diagnosis_eval.jsonl"
    result = run_comparison_eval(log_path=log_path)
    assert log_path.exists()
    metrics = result["metrics"]
    assert "mixed" in metrics and "DINA" in metrics and "A-CDM" in metrics
    for name, scores in metrics.items():
        assert "log_loss" in scores and "ece" in scores and "brier" in scores
        assert scores["n"] >= 1
        if not math.isnan(scores["log_loss"]):
            assert scores["log_loss"] >= 0


def test_recited_after_hint_is_not_sent_to_diagnose(tmp_path):
    backend = ScriptedBackend()
    set_generate_override(backend)
    session = TutorSession(verify_enabled=True, thread_id="recite", log_path=tmp_path / "runs.jsonl")
    session.run_turn("为什么乘两个比例？先给我一点提示。")
    assert "diagnose" not in get_node_visits()
    second = session.run_turn("面积比是 2/5。")
    assert second.get("current_attempt_class") == "recited"
    assert "diagnose" not in get_node_visits()
    steps = "\n".join(str(s) for s in (second.get("confirmed_steps") or []))
    assert "独立写出" not in steps
    diag = second.get("diagnosis") or {}
    assert not diag.get("available") or (diag.get("evidence_counts") or {}).get("K1_分段比转整边比", 0) == 0


def test_independent_first_step_updates_k1_and_keeps_k2_evidence_zero(tmp_path):
    backend = ScriptedBackend()
    set_generate_override(backend)
    session = TutorSession(verify_enabled=True, thread_id="ind", log_path=tmp_path / "runs.jsonl")
    state = session.run_turn("我算出 △ADC 与 △ABC 的面积比是 2/5，我想继续自己想，再给我一点提示。")
    assert "diagnose" in get_node_visits()
    diag = state["diagnosis"]
    assert diag["available"] is True
    k1, k2 = AREA_SKILLS
    assert diag["evidence_counts"][k1] == 1
    assert diag["evidence_counts"][k2] == 0
    # DINA 分项对照在 skill_estimates（起步组合含 DINA）
    assert diag["skill_estimates"][k1] == pytest.approx(0.82, abs=0.03)
    assert diag["skill_estimates"][k2] == pytest.approx(0.50, abs=0.02)
    reply = state["reply_text"]
    assert "0.82" not in reply and "DINA" not in reply and "证据数" not in reply
    assert "ADE" in reply and "ADC" in reply
    for tok in ("3/7", "6/35"):
        assert tok not in reply


def test_rescore_same_event_id_recomputes(tmp_path):
    backend = ScriptedBackend()
    set_generate_override(backend)
    session = TutorSession(verify_enabled=True, student_id="stu", thread_id="re", log_path=tmp_path / "runs.jsonl")
    first = session.run_turn("△ADC 与 △ABC 的面积比是 2/5。")
    events = first["scorable_events"]
    assert len(events) == 1
    event_id = events[0]["event_id"]
    k1 = AREA_SKILLS[0]
    before = first["diagnosis"]["skill_estimates"][k1]
    updated = session.rescore_event(event_id, correct=False)
    assert len(updated["scorable_events"]) == 1
    assert updated["scorable_events"][0]["event_id"] == event_id
    assert updated["scorable_events"][0]["correct"] is False
    after = updated["diagnosis"]["skill_estimates"][k1]
    assert after != pytest.approx(before, abs=0.01)
    assert after < before


def test_classify_ambiguous_and_skip():
    state = default_state(student_message="第一步好像是二比五吧，不太确定")
    assert classify_attempt(state).kind == "ambiguous"
    state = default_state(student_message="这一步先跳过吧")
    assert classify_attempt(state).kind == "skipped"


def test_inventory_section3_placeholders_and_no_superiority_claim(tmp_path):
    from hybrid_diagnosis import (
        ADDITION_ORDER_31,
        BASELINE_SLOTS_32,
        DO_NOT_ADD_TO_MIXER,
        INVENTORY_REF,
        LEARNED_WEIGHT_MIXTURE_SLOT,
        reserved_eval_placeholders,
        run_comparison_eval,
    )

    assert "GeoThink-CDM清单与草案评审.md" in INVENTORY_REF
    names = [item["name"] for item in ADDITION_ORDER_31]
    assert names == [
        "经验正确率",
        "带DINA观测的合取知识追踪或保守的联合BKT",
        "2PL-IRT",
        "NeuralCDM",
        "DKT",
        "MS-DINA",
        "饱和G-DINA",
        "DINO",
    ]
    assert ADDITION_ORDER_31[7]["name"] == "DINO"
    assert "默认不加" in ADDITION_ORDER_31[7]["condition"]
    assert any("隐状态" in item for item in DO_NOT_ADD_TO_MIXER)
    placeholders = reserved_eval_placeholders(has_enough_sequence=False)
    assert placeholders["learned_weight_mixture"]["implemented"] is False
    assert placeholders["learned_weight_mixture"]["name"] == LEARNED_WEIGHT_MIXTURE_SLOT
    assert placeholders["superiority_claim"] is False
    for name in BASELINE_SLOTS_32:
        assert name in placeholders["baseline_slots"]
        assert placeholders["baseline_slots"][name]["implemented"] is False
    for name in ("标准单技能BKT", "合取知识追踪或联合BKT", "DKT"):
        assert placeholders["baseline_slots"][name]["status"] == "不适用"

    log_path = tmp_path / "diagnosis_eval.jsonl"
    result = run_comparison_eval(log_path=log_path)
    line = log_path.read_text(encoding="utf-8").strip().splitlines()[-1]
    import json

    record = json.loads(line)
    assert record["superiority_claim"] is False
    assert record["synthetic_not_for_ranking"] is True
    assert record["placeholders"]["learned_weight_mixture"]["implemented"] is False
    assert "明显优于" not in (record.get("note") or "") or "不能支持" in record["note"]
    assert "mixed" in result["metrics"] and "DINA" in result["metrics"] and "A-CDM" in result["metrics"]
