"""Flow B：样本、训练调度、留出分数、会话切换。

本文件没有真实 GPU 微调，也没有加载官方 MNN 权重。
会话对象是测试钩子。int4 目录不会被复制成“训练结果”。
"""

from __future__ import annotations

import json
import threading
from pathlib import Path

from geothink_phase1.pocket.deploy import publish_candidate, rollback
from geothink_phase1.pocket.eval_heldout import evaluate_runners, examples_from_samples, split_by_family
from geothink_phase1.pocket.events import (
    SAMPLE_ADDED,
    TOOL_REPAIRED,
    WEIGHTS_LIVE,
    WEIGHTS_PRODUCED,
    events_named,
)
from geothink_phase1.pocket.learning import (
    check_summary_fidelity,
    record_verified_sample,
    sample_log_path,
)
from geothink_phase1.pocket.mnn_backend import (
    active_version_id,
    infer_text,
    reset_sessions,
    set_session_loader_for_test,
)
from geothink_phase1.pocket.train import (
    EXPECTED_ARCHITECTURE,
    inspect_layout,
    join_training,
    maybe_schedule_training,
    resume_interrupted_jobs,
    run_training,
    set_trainer_for_test,
)


class _Session:
    def __init__(self, name: str, fail_after: int | None = None):
        self.name = name
        self.fail_after = fail_after
        self.calls = 0

    def load(self):
        return None

    def reset(self):
        return None

    def generate_init(self):
        return None

    def response(self, text, stream):
        self.calls += 1
        if self.fail_after is not None and self.calls > self.fail_after:
            raise RuntimeError("inference failed")
        return self.name


def test_samples_keep_basis_and_do_not_repeat(tmp_path):
    path = tmp_path / "samples.jsonl"
    first = record_verified_sample(
        kind="tool_error",
        task_type="tool_choice",
        task_family="arithmetic_expression",
        session_id="s1",
        inputs={"student_message": "请计算 1+1"},
        model_output={"tool": "missing"},
        target_output={"tool": "evaluate_expression", "arguments": {"expression": "1+1"}},
        verification_basis="recover_calc_expression",
        source_model_version="official",
        verified_by="recover_calc_expression",
        payload={"note": "Bearer sk-secret"},
        path=path,
        schedule=False,
    )
    second = record_verified_sample(
        kind="tool_error",
        task_type="tool_choice",
        task_family="arithmetic_expression",
        session_id="s1",
        inputs={"student_message": "请计算 1+1"},
        model_output={"tool": "missing"},
        target_output={"tool": "evaluate_expression", "arguments": {"expression": "1+1"}},
        verification_basis="recover_calc_expression",
        source_model_version="official",
        verified_by="recover_calc_expression",
        payload={"note": "again"},
        path=path,
        schedule=False,
    )
    assert second.get("duplicate") is True
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 1
    assert "sk-secret" not in lines[0]
    assert first["source_model_version"] == "official"
    assert first["verification_basis"] == "recover_calc_expression"
    assert events_named(SAMPLE_ADDED)


def test_summary_keeps_negation_and_rejects_invented_numbers():
    original = "学生说：边长不是 12 cm，是 10 cm"
    assert check_summary_fidelity(original, "边长不是 12，是 10")[0] is True
    ok, reason = check_summary_fidelity(original, "边长是 12 cm")
    assert ok is False
    assert "dropped_negation" in reason
    ok, reason = check_summary_fidelity(original, "边长是 99 cm")
    assert ok is False
    assert "99" in reason


def test_int4_package_is_not_a_training_run(tmp_path):
    base = tmp_path / "MNN-Pocket-0.3B-MNN"
    base.mkdir()
    (base / "llm.mnn").write_bytes(b"graph")
    (base / "llm.mnn.weight").write_bytes(b"int4")
    (base / "config.json").write_text("{}\n", encoding="utf-8")
    layout = inspect_layout(base)
    assert layout["kind"] == "int4_inference"
    assert layout["trainable"] is False
    output = tmp_path / "out"
    result = run_training(snapshot=tmp_path / "snap", output_dir=output, base_weights=base)
    assert result["ok"] is False
    assert result["reason"] == "int4_inference_package_is_not_trainable"
    assert result["weights_produced"] is False
    assert not (output / "llm.mnn.weight").exists()
    assert events_named(WEIGHTS_PRODUCED) == []


def test_missing_trainer_does_not_emit_weights(tmp_path):
    base = tmp_path / "MNN-Pocket-0.3B"
    base.mkdir()
    config = dict(EXPECTED_ARCHITECTURE)
    (base / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (base / "model.safetensors").write_bytes(b"not-a-real-tensor")
    (base / "tokenizer.json").write_text("{}\n", encoding="utf-8")
    (base / "chat_template.jinja").write_text("{{ messages }}\n", encoding="utf-8")
    result = run_training(snapshot=tmp_path / "snap", output_dir=tmp_path / "out", base_weights=base)
    assert result["ok"] is False
    assert result["weights_produced"] is False
    assert "exported_and_loaded" not in result["reason"]
    assert events_named(WEIGHTS_PRODUCED) == []
    assert events_named(WEIGHTS_LIVE) == []


def test_training_job_is_single_flight_and_can_resume(tmp_path, monkeypatch):
    monkeypatch.setenv("GEOTHINK_POCKET_TRAIN_MIN_SAMPLES", "2")
    entered = threading.Event()
    release = threading.Event()
    calls = {"n": 0}

    def _hook(job):
        calls["n"] += 1
        entered.set()
        release.wait(5)
        return {"ok": False, "reason": "test_hook_no_weights", "weights_produced": False}

    set_trainer_for_test(_hook)
    path = sample_log_path()
    for index, family in enumerate(("family-a", "family-b")):
        record_verified_sample(
            kind="tool_error",
            task_type="tool_choice",
            task_family=family,
            session_id=f"sess-{index}",
            inputs={"n": index},
            model_output={"tool": f"bad-{index}"},
            target_output={"tool": "evaluate_expression", "arguments": {"expression": str(index)}},
            verification_basis="test",
            verified_by="test",
            payload={"n": index},
            path=path,
            schedule=False,
        )
    first = maybe_schedule_training(path)
    assert first and first["scheduled"] is True
    assert entered.wait(5)
    second = maybe_schedule_training(path)
    assert second["scheduled"] is False
    assert second["reason"] == "job_already_running"
    release.set()
    join_training(5)
    assert calls["n"] == 1
    assert events_named(WEIGHTS_PRODUCED) == []

    from geothink_phase1.pocket.train import jobs_dir

    job_path = next(jobs_dir().glob("*.json"))
    job = json.loads(job_path.read_text(encoding="utf-8"))
    job["status"] = "running"
    job["pid"] = 999999
    job_path.write_text(json.dumps(job), encoding="utf-8")
    set_trainer_for_test(lambda current: {"ok": False, "reason": "resumed_hook", "weights_produced": False})
    restarted = resume_interrupted_jobs()
    join_training(5)
    assert restarted
    resumed = json.loads(job_path.read_text(encoding="utf-8"))
    assert resumed["status"] == "failed"
    assert resumed["failure_reason"] == "resumed_hook"
    assert resumed["snapshot"] == job["snapshot"]
    set_trainer_for_test(None)


def test_held_out_split_and_scores_are_counted(monkeypatch):
    monkeypatch.setenv("GEOTHINK_POCKET_SHIP_MIN_SAMPLES", "1")
    rows = []
    for index, text in enumerate(("斜边 3,4", "斜边 5,12")):
        rows.append(
            {
                "kind": "function_fix",
                "task_type": "function_repair",
                "task_family": "function:hypotenuse",
                "session_id": f"s-{index}",
                "dedupe_key": f"h{index}",
                "inputs": {"text": text},
                "target_output": {"value": 5.0 if index == 0 else 13.0},
            }
        )
    rows.append(
        {
            "kind": "tool_error",
            "task_type": "tool_choice",
            "task_family": "other-family",
            "session_id": "s-9",
            "dedupe_key": "t",
            "inputs": {},
            "target_output": {"tool": "evaluate_expression", "arguments": {"expression": "1+1"}},
        }
    )
    train_rows, held_rows = split_by_family(rows)
    train_families = {row["task_family"] for row in train_rows}
    held_families = {row["task_family"] for row in held_rows}
    assert train_families.isdisjoint(held_families)
    assert len([row for row in train_rows + held_rows if row["task_family"] == "function:hypotenuse"]) == 2
    assert all(
        (row in train_rows) == (other in train_rows)
        for row in train_rows + held_rows
        for other in train_rows + held_rows
        if row["task_family"] == other["task_family"]
    )

    examples = examples_from_samples(rows)

    def _live(example):
        return {"tool": "wrong", "arguments": {}, "value": 0, "decision": "call_tool", "text": "边长是 12"}

    def _candidate(example):
        return example["expected"]

    report = evaluate_runners(_live, _candidate, examples)
    assert report["produced_by_eval"] is True
    assert report["sample_counts"]["held_out"] >= 4
    for name in ("tool", "summary", "function", "teaching"):
        assert report["sample_counts"]["by_metric"][name] >= 1
    assert report["after"] > report["before"]
    assert report["ship"] is True


def test_passing_candidate_switches_and_bad_candidate_does_not(tmp_path, monkeypatch):
    monkeypatch.setenv("GEOTHINK_POCKET_ROLLBACK_ERRORS", "2")
    monkeypatch.setenv("GEOTHINK_POCKET_SHIP_MIN_SAMPLES", "1")
    stable = tmp_path / "stable"
    good = tmp_path / "candidate-good"
    corrupt = tmp_path / "candidate-corrupt"
    flaky = tmp_path / "candidate-flaky"
    for path in (stable, good, corrupt, flaky):
        path.mkdir()
    sessions = {
        stable.name: _Session("stable-ok"),
        good.name: _Session("good-ok"),
        flaky.name: _Session("flaky-ok", fail_after=2),
    }
    loads = {"n": 0}

    def _loader(path: Path):
        loads["n"] += 1
        if "corrupt" in Path(path).name:
            raise RuntimeError("corrupt weights")
        name = Path(path).name
        if name not in sessions:
            sessions[name] = _Session(name)
        return sessions[name]

    set_session_loader_for_test(_loader)
    report = {
        "produced_by_eval": True,
        "held_out": True,
        "before": 0.2,
        "after": 0.9,
        "ship": True,
        "sample_counts": {
            "held_out": 4,
            "by_metric": {"tool": 1, "summary": 1, "function": 1, "teaching": 1},
        },
    }
    weak = dict(report, before=0.9, after=0.2, ship=False)
    loads["n"] = 0
    refused = publish_candidate(good, weak, version_id="nope")
    assert refused["switched"] is False
    assert refused["reason"] == "below_threshold"
    assert loads["n"] == 0

    published = publish_candidate(good, report, version_id="good")
    assert published["switched"] is True
    assert active_version_id() == "good"
    assert infer_text("next") == "good-ok"
    assert events_named(WEIGHTS_LIVE)

    kept = publish_candidate(corrupt, report, version_id="corrupt")
    assert kept["switched"] is False
    assert "trial_failed" in kept["reason"]
    assert active_version_id() == "good"
    assert infer_text("still") == "good-ok"

    flaky_pub = publish_candidate(flaky, report, version_id="flaky")
    assert flaky_pub["switched"] is True
    try:
        infer_text("boom-1")
    except RuntimeError:
        pass
    try:
        infer_text("boom-2")
    except RuntimeError:
        pass
    assert active_version_id() == "good"
    assert infer_text("restored") == "good-ok"

    reset_sessions()
    assert active_version_id() == "good"
    set_session_loader_for_test(_loader)
    assert infer_text("after-restart") == "good-ok"
    manual = rollback()
    assert manual["rolled_back"] is True
