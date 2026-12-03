"""CLI eval 遇到残缺 INT4 目录时退出 2，不写分数，也不被原生库带走。

不需要官方权重。MNN 装上了也一样：缺 llm_config.json 时不会调用它。
子进程若 abort，父进程仍写出 reason=model_unavailable、before=null。
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from geothink_phase1.pocket.mnn_backend import int4_package_issue

REPO = Path(__file__).resolve().parents[1]


def _write_without_llm_config(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text(
        json.dumps(
            {
                "llm_model": "llm.mnn",
                "llm_weight": "llm.mnn.weight",
                "tokenizer_file": "tokenizer.mtok",
            }
        ),
        encoding="utf-8",
    )
    (path / "llm.mnn").write_bytes(b"graph")
    (path / "llm.mnn.weight").write_bytes(b"int4")
    (path / "tokenizer.mtok").write_bytes(b"tok")


def _write_structural(path: Path) -> None:
    _write_without_llm_config(path)
    (path / "llm_config.json").write_text(
        json.dumps({"hidden_size": 896, "layer_nums": 28, "model_type": "qwen3"}),
        encoding="utf-8",
    )


def _run(tmp: Path, candidate: Path, live: Path, extra: dict[str, str] | None = None):
    report = tmp / "eval.json"
    env = os.environ.copy()
    env["GEOTHINK_POCKET_STATE_DIR"] = str(tmp / "state")
    env.pop("GEOTHINK_POCKET_EVAL_CHILD", None)
    env.pop("GEOTHINK_POCKET_EVAL_CRASH_FOR_TEST", None)
    if extra:
        env.update(extra)
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "geothink_phase1.pocket.cli",
            "eval",
            "--candidate",
            str(candidate),
            "--live",
            str(live),
            "--report",
            str(report),
        ],
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    return proc, report


def _assert_contract(proc: subprocess.CompletedProcess[str], report: Path) -> dict:
    assert proc.returncode == 2, f"rc={proc.returncode}\nstdout={proc.stdout}\nstderr={proc.stderr}"
    summary = json.loads(proc.stdout)
    assert summary["reason"] == "model_unavailable"
    assert summary["ship"] is False
    body = json.loads(report.read_text(encoding="utf-8"))
    assert body["reason"] == "model_unavailable"
    assert body["before"] is None
    assert body["after"] is None
    assert body["produced_by_eval"] is False
    assert body["ship"] is False
    assert body["metrics"] == {}
    assert body["sample_counts"]["held_out"] == 0
    return body


def test_int4_package_issue_rejects_missing_llm_config(tmp_path):
    package = tmp_path / "int4"
    _write_without_llm_config(package)
    assert int4_package_issue(package) == "missing_file:llm_config.json"
    assert int4_package_issue(tmp_path / "missing") == "directory_missing"


def test_int4_package_issue_accepts_only_a_structural_package(tmp_path):
    package = tmp_path / "int4"
    _write_structural(package)
    assert int4_package_issue(package) == ""
    config = json.loads((package / "config.json").read_text(encoding="utf-8"))
    config["llm_model"] = "../llm.mnn"
    (package / "config.json").write_text(json.dumps(config), encoding="utf-8")
    assert int4_package_issue(package).startswith("bad_path:")
    config["llm_model"] = "llm.mnn"
    (package / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (package / "llm_config.json").write_text("{}\n", encoding="utf-8")
    assert int4_package_issue(package).startswith("incomplete_llm_config:")


def test_eval_cli_missing_llm_config_exits_2(tmp_path):
    candidate = tmp_path / "candidate"
    live = tmp_path / "live-missing"
    _write_without_llm_config(candidate)
    proc, report = _run(tmp_path, candidate, live)
    body = _assert_contract(proc, report)
    assert body["detail"]["candidate"] == "missing_file:llm_config.json"
    assert body["detail"]["live"] == "directory_missing"
    assert not (candidate / "config.geothink-runtime.json").exists()


def test_eval_cli_incomplete_base_does_not_open_the_candidate(tmp_path):
    candidate = tmp_path / "candidate"
    live = tmp_path / "live"
    _write_structural(candidate)
    _write_without_llm_config(live)
    proc, report = _run(tmp_path, candidate, live)
    body = _assert_contract(proc, report)
    assert body["detail"]["candidate"] == ""
    assert body["detail"]["live"] == "missing_file:llm_config.json"
    assert not (candidate / "config.geothink-runtime.json").exists()
    assert not (live / "config.geothink-runtime.json").exists()


def test_eval_cli_fake_weights_do_not_score_or_abort_the_process(tmp_path):
    candidate = tmp_path / "candidate"
    live = tmp_path / "live"
    _write_structural(candidate)
    _write_structural(live)
    proc, report = _run(tmp_path, candidate, live)
    body = _assert_contract(proc, report)
    assert body["before"] is None
    assert body["ship"] is False


def test_eval_cli_parent_survives_native_abort(tmp_path):
    candidate = tmp_path / "candidate"
    live = tmp_path / "live"
    _write_without_llm_config(candidate)
    _write_without_llm_config(live)
    proc, report = _run(
        tmp_path,
        candidate,
        live,
        {"GEOTHINK_POCKET_EVAL_CRASH_FOR_TEST": "abort"},
    )
    body = _assert_contract(proc, report)
    assert body["detail"]["native_crash"] is True
    assert body["detail"]["signal"] == "SIGABRT"
    assert body["detail"]["returncode"] < 0
    assert body["before"] is None
