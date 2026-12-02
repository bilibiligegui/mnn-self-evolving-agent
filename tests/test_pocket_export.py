"""官方 train 导出的命令、目的目录和失败路径。

这里没有官方权重，也不跑真实 llmexport / MNN。假的 llmexport 只复现
目的目录、export_args，以及 removeDupOps 把权重要截短这件事。
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from geothink_phase1.pocket.cli import main
from geothink_phase1.pocket.events import WEIGHTS_PRODUCED, events_named
from geothink_phase1.pocket.llmexport_guard import install_remove_dup_guard, weight_was_truncated
from geothink_phase1.pocket.mnn_backend import interpret_probe_process, probe_package, reset_sessions
from geothink_phase1.pocket.train import (
    EXPECTED_ARCHITECTURE,
    MIN_EXPORTED_WEIGHT_BYTES,
    build_export_command,
    exported_package_problems,
    load_train_config,
    run_training,
)

_FAKE_CONVERTER = '''
class MNNConverter:
    def removeDupOps(self, mnn_path):
        weight = str(mnn_path) + ".weight"
        with open(weight, "wb") as handle:
            handle.write(b"\\0" * 545280)
        with open(mnn_path, "wb") as handle:
            handle.write(b"truncated-graph")
        return mnn_path
'''

_FAKE_EXPORT = r'''
import argparse
import json
import os
import sys
from pathlib import Path

from utils.mnn_converter import MNNConverter


def _write_large(path: Path) -> None:
    size = 8 * 1024 * 1024 + 17
    with path.open("wb") as handle:
        handle.write(b"W")
        handle.seek(size - 1)
        handle.write(b"W")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--path", required=True)
    parser.add_argument("--dst_path", required=True)
    parser.add_argument("--export")
    parser.add_argument("--quant_bit")
    parser.add_argument("--quant_block")
    parser.add_argument("--disable_transformer_c4", action="store_true")
    parser.add_argument("--seperate_embed", action="store_true")
    args, _unknown = parser.parse_known_args()
    log = os.environ.get("GEOTHINK_EXPORT_ARGV_LOG", "")
    if log:
        Path(log).write_text(json.dumps(sys.argv), encoding="utf-8")
    mode = os.environ.get("GEOTHINK_FAKE_EXPORT_MODE", "guard")
    if mode == "stray":
        model = Path.cwd() / "model"
        model.mkdir(parents=True, exist_ok=True)
        (model / "llm.mnn").write_bytes(b"stray-graph")
        (model / "llm.mnn.weight").write_bytes(b"S" * 100)
        (model / "config.json").write_text("{}\n", encoding="utf-8")
        return
    dst = Path(args.dst_path)
    dst.mkdir(parents=True, exist_ok=True)
    (dst / "llm.mnn").write_bytes(b"graph-v1")
    (dst / "config.json").write_text('{"backend_type":"cpu"}\n', encoding="utf-8")
    (dst / "tokenizer.mtok").write_bytes(b"tok")
    if mode == "truncate":
        (dst / "llm.mnn.weight").write_bytes(b"\0" * 545280)
        return
    _write_large(dst / "llm.mnn.weight")
    if mode == "guard":
        MNNConverter().removeDupOps(str(dst / "llm.mnn"))


if __name__ == "__main__":
    main()
'''


class _Session:
    def load(self):
        return None

    def reset(self):
        return None

    def generate_init(self):
        return None

    def response(self, text, stream):
        return "2"


def _trainable_base(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text(json.dumps(dict(EXPECTED_ARCHITECTURE)), encoding="utf-8")
    (path / "model.safetensors").write_bytes(b"not-a-real-tensor")
    (path / "tokenizer.json").write_text("{}\n", encoding="utf-8")
    (path / "chat_template.jinja").write_text("{{ messages }}\n", encoding="utf-8")
    return path


def _snapshot(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    (path / "train.jsonl").write_text("{}\n", encoding="utf-8")
    (path / "manifest.json").write_text(
        json.dumps({"data_version": "snapshot-v"}) + "\n",
        encoding="utf-8",
    )
    return path


def _fake_exporter(root: Path) -> Path:
    utils = root / "utils"
    utils.mkdir(parents=True)
    (utils / "__init__.py").write_text("", encoding="utf-8")
    (utils / "mnn_converter.py").write_text(_FAKE_CONVERTER, encoding="utf-8")
    script = root / "llmexport.py"
    script.write_text(_FAKE_EXPORT, encoding="utf-8")
    return script


def _patch_trainer(monkeypatch):
    def _sft(base, snapshot, output_dir, cfg):
        merged = Path(output_dir) / "merged"
        merged.mkdir(parents=True, exist_ok=True)
        (merged / "config.json").write_text("{}\n", encoding="utf-8")
        return merged

    monkeypatch.setattr("geothink_phase1.pocket.train._missing_train_packages", lambda: [])
    monkeypatch.setattr("geothink_phase1.pocket.train._run_lora_sft", _sft)


def _argv_tail(command: list[str]) -> list[str]:
    return command[command.index("--path") :]


def test_export_command_uses_config_args_and_explicit_dest(tmp_path):
    merged = tmp_path / "merged"
    dst = tmp_path / "mnn.exporting"
    merged.mkdir()
    dst.mkdir()
    command = build_export_command(merged, dst, load_train_config())
    assert command[:3] == [sys.executable, "-m", "geothink_phase1.pocket.llmexport_guard"]
    assert _argv_tail(command) == [
        "--path",
        str(merged.resolve()),
        "--dst_path",
        str(dst.resolve()),
        "--export",
        "mnn",
        "--quant_bit",
        "4",
        "--quant_block",
        "64",
        "--disable_transformer_c4",
    ]
    custom = {
        "quant_bit": 4,
        "quant_block": 64,
        "export_args": [
            "--dst_path",
            "./model",
            "--export",
            "onnx",
            "--quant_bit",
            "8",
            "--quant_block",
            "128",
            "--seperate_embed",
        ],
    }
    custom_command = build_export_command(merged, dst, custom)
    assert _argv_tail(custom_command) == [
        "--path",
        str(merged.resolve()),
        "--dst_path",
        str(dst.resolve()),
        "--export",
        "mnn",
        "--quant_bit",
        "8",
        "--quant_block",
        "128",
        "--seperate_embed",
        "--disable_transformer_c4",
    ]
    assert "./model" not in custom_command
    bare = build_export_command(merged, dst, {"quant_bit": 4, "quant_block": 32})
    assert _argv_tail(bare)[-7:] == [
        "--export",
        "mnn",
        "--quant_bit",
        "4",
        "--quant_block",
        "32",
        "--disable_transformer_c4",
    ]


def test_truncated_weight_size_is_incomplete_and_known_shrink_is_detected(tmp_path):
    assert weight_was_truncated(170_753_266, 545_280)
    assert weight_was_truncated(170_753_266, None)
    assert not weight_was_truncated(170_753_266, 170_000_000)
    package = tmp_path / "pkg"
    package.mkdir()
    (package / "llm.mnn").write_bytes(b"graph")
    (package / "llm.mnn.weight").write_bytes(b"\0" * 545280)
    (package / "config.json").write_text("{}\n", encoding="utf-8")
    (package / "tokenizer.mtok").write_bytes(b"tok")
    problems = exported_package_problems(package)
    assert problems == ["llm.mnn.weight_truncated:545280"]
    weight = package / "llm.mnn.weight"
    with weight.open("wb") as handle:
        handle.write(b"W")
        handle.seek(MIN_EXPORTED_WEIGHT_BYTES)
        handle.write(b"W")
    assert exported_package_problems(package) == []


def test_remove_dup_guard_restores_only_a_truncated_weight(tmp_path):
    graph = tmp_path / "llm.mnn"
    weight = tmp_path / "llm.mnn.weight"
    graph.write_bytes(b"graph-v1")
    weight.write_bytes(b"W" * 4000)

    class Converter:
        def removeDupOps(self, mnn_path):
            Path(str(mnn_path) + ".weight").write_bytes(b"\0" * 100)
            Path(mnn_path).write_bytes(b"truncated-graph")
            return mnn_path

    install_remove_dup_guard(Converter)
    install_remove_dup_guard(Converter)
    Converter().removeDupOps(str(graph))
    assert graph.read_bytes() == b"graph-v1"
    assert weight.read_bytes() == b"W" * 4000

    kept = tmp_path / "kept"
    kept.mkdir()
    kept_graph = kept / "llm.mnn"
    kept_weight = kept / "llm.mnn.weight"
    kept_graph.write_bytes(b"graph-v1")
    kept_weight.write_bytes(b"W" * 4000)

    class Optimize:
        def removeDupOps(self, mnn_path):
            file = Path(str(mnn_path) + ".weight")
            file.write_bytes(file.read_bytes()[1:])
            Path(mnn_path).write_bytes(b"optimized-graph")
            return mnn_path

    install_remove_dup_guard(Optimize)
    Optimize().removeDupOps(str(kept_graph))
    assert kept_graph.read_bytes() == b"optimized-graph"
    assert kept_weight.read_bytes() == b"W" * 3999


def test_cli_train_publishes_package_after_remove_dup_truncation(tmp_path, monkeypatch, capsys):
    reset_sessions()
    script = _fake_exporter(tmp_path / "mnn-export")
    argv_log = tmp_path / "argv.json"
    monkeypatch.setenv("GEOTHINK_MNN_EXPORT", str(script))
    monkeypatch.setenv("GEOTHINK_FAKE_EXPORT_MODE", "guard")
    monkeypatch.setenv("GEOTHINK_EXPORT_ARGV_LOG", str(argv_log))
    _patch_trainer(monkeypatch)
    from geothink_phase1.pocket.mnn_backend import set_session_loader_for_test

    set_session_loader_for_test(lambda path: _Session())
    output = tmp_path / "OUT"
    try:
        code = main(
            [
                "train",
                "--snapshot",
                str(_snapshot(tmp_path / "snap")),
                "--output",
                str(output),
                "--base",
                str(_trainable_base(tmp_path / "base")),
            ]
        )
    finally:
        reset_sessions()
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["reason"] == "exported_and_loaded"
    assert payload["weights_produced"] is True
    assert payload["trial_inference"]["ok"] is True
    package = output / "mnn"
    assert package.is_dir()
    assert not (output / "mnn.exporting").exists()
    assert not (output / "mnn.rejected").exists()
    assert (package / "llm.mnn").read_bytes() == b"graph-v1"
    body = (package / "llm.mnn.weight").read_bytes()
    assert body[:1] == b"W"
    assert len(body) >= MIN_EXPORTED_WEIGHT_BYTES
    assert len(body) != 545280
    manifest = json.loads((output / "EXPORT_MANIFEST.json").read_text(encoding="utf-8"))
    assert manifest["published"] is True
    assert manifest["command"][1:3] == ["-m", "geothink_phase1.pocket.llmexport_guard"]
    assert "已恢复这一步之前的图和权重" in manifest["stderr_tail"]
    forwarded = json.loads(argv_log.read_text(encoding="utf-8"))
    assert forwarded[0].endswith("llmexport.py")
    assert forwarded[1:] == manifest["command"][3:]
    assert events_named(WEIGHTS_PRODUCED)
    assert manifest["llmexport"].endswith("llmexport.py")


def test_cli_train_rejects_truncated_export_without_weights_produced(tmp_path, monkeypatch, capsys):
    reset_sessions()
    script = _fake_exporter(tmp_path / "mnn-export")
    monkeypatch.setenv("GEOTHINK_MNN_EXPORT", str(script))
    monkeypatch.setenv("GEOTHINK_FAKE_EXPORT_MODE", "truncate")
    _patch_trainer(monkeypatch)
    output = tmp_path / "OUT"
    code = main(
        [
            "train",
            "--snapshot",
            str(_snapshot(tmp_path / "snap")),
            "--output",
            str(output),
            "--base",
            str(_trainable_base(tmp_path / "base")),
        ]
    )
    payload = json.loads(capsys.readouterr().out)
    assert code == 2
    assert payload["ok"] is False
    assert payload["weights_produced"] is False
    assert "llm.mnn.weight_truncated:545280" in payload["reason"]
    assert not (output / "mnn").exists()
    assert (output / "mnn.rejected" / "llm.mnn.weight").stat().st_size == 545280
    assert events_named(WEIGHTS_PRODUCED) == []


def test_train_does_not_adopt_default_model_directory(tmp_path, monkeypatch):
    reset_sessions()
    script = _fake_exporter(tmp_path / "mnn-export")
    monkeypatch.setenv("GEOTHINK_MNN_EXPORT", str(script))
    monkeypatch.setenv("GEOTHINK_FAKE_EXPORT_MODE", "stray")
    _patch_trainer(monkeypatch)
    output = tmp_path / "OUT"
    result = run_training(
        snapshot=_snapshot(tmp_path / "snap"),
        output_dir=output,
        base_weights=_trainable_base(tmp_path / "base"),
    )
    assert result["ok"] is False
    assert result["weights_produced"] is False
    assert result["reason"].startswith("mnn_export_incomplete")
    assert not (output / "mnn").exists()
    assert (output / "model" / "llm.mnn").read_bytes() == b"stray-graph"
    manifest = json.loads((output / "EXPORT_MANIFEST.json").read_text(encoding="utf-8"))
    assert manifest["ignored_default_model_dir"].endswith("/model")
    assert manifest["published"] is False
    assert events_named(WEIGHTS_PRODUCED) == []


def test_unloadable_package_is_not_published(tmp_path, monkeypatch):
    reset_sessions()
    script = _fake_exporter(tmp_path / "mnn-export")
    monkeypatch.setenv("GEOTHINK_MNN_EXPORT", str(script))
    monkeypatch.setenv("GEOTHINK_FAKE_EXPORT_MODE", "complete")
    _patch_trainer(monkeypatch)
    from geothink_phase1.pocket.mnn_backend import set_session_loader_for_test

    def _boom(path):
        raise RuntimeError("Read shape error! ReadQuanData_c return weightLength is 0")

    set_session_loader_for_test(_boom)
    output = tmp_path / "OUT"
    try:
        result = run_training(
            snapshot=_snapshot(tmp_path / "snap"),
            output_dir=output,
            base_weights=_trainable_base(tmp_path / "base"),
            config={
                "quant_bit": 4,
                "quant_block": 64,
                "export_args": ["--export", "mnn", "--quant_bit", "8", "--seperate_embed"],
            },
        )
    finally:
        reset_sessions()
    assert result["ok"] is False
    assert result["weights_produced"] is False
    assert result["reason"].startswith("trial_inference_failed:")
    assert "weightLength is 0" in result["reason"]
    assert result["trial_inference"]["ok"] is False
    assert not (output / "mnn").exists()
    rejected = output / "mnn.rejected" / "llm.mnn.weight"
    assert rejected.stat().st_size >= MIN_EXPORTED_WEIGHT_BYTES
    manifest = json.loads((output / "EXPORT_MANIFEST.json").read_text(encoding="utf-8"))
    assert manifest["published"] is False
    assert "--quant_bit" in manifest["command"]
    assert manifest["command"][manifest["command"].index("--quant_bit") + 1] == "8"
    assert "--seperate_embed" in manifest["command"]
    assert "--disable_transformer_c4" in manifest["command"]
    assert events_named(WEIGHTS_PRODUCED) == []


# 实机试加载的 stdout：先是合法 JSON，pymnn 紧接着把设备信息和 MNNLLM 日志打在同一条流上。
_CAPTURED_PROBE_STDOUT = (
    '{"ok": true, "reason": "", "output": "1+1=2。\\n"}'
    "The device supports: i8sdot:0, fp16:0, i8mm: 0, sve2: 0, sme2: 0, perfCores: 0\n"
    "[MNNLLM] response: text=<|im_start|>user\n"
    "1+1=<|im_end|>\n"
    "<|im_start|>assistant\n"
    ", stream=0, max_new_tokens=-1\n"
    "[MNNLLM] response: 1+1=2。\n\n"
)


def test_probe_accepts_json_with_trailing_runtime_logs():
    parsed = interpret_probe_process(0, _CAPTURED_PROBE_STDOUT, "")
    assert parsed["ok"] is True
    assert parsed["reason"] == ""
    assert parsed["output"] == "1+1=2。\n"
    pure = interpret_probe_process(0, '{"ok": true, "reason": "", "output": "2"}', "")
    assert pure == {"ok": True, "reason": "", "output": "2"}
    failed = interpret_probe_process(
        0,
        '{"ok": false, "reason": "empty_inference", "output": ""}\nThe device supports: i8mm: 0\n',
        "",
    )
    assert failed["ok"] is False
    assert failed["reason"] == "empty_inference"


def test_probe_subprocess_keeps_json_when_logs_are_not_utf8(tmp_path, monkeypatch):
    reset_sessions()
    from geothink_phase1.pocket import mnn_backend

    payload = '{"ok": true, "reason": "", "output": "2"}'.encode("utf-8") + b"\xff\xfe"

    def _run(argv, **kwargs):
        assert kwargs.get("text") is False
        return subprocess.CompletedProcess(argv, 0, stdout=payload, stderr=b"\xfflog")

    monkeypatch.setattr(mnn_backend.subprocess, "run", _run)
    parsed = probe_package(tmp_path / "pkg")
    assert parsed == {"ok": True, "reason": "", "output": "2"}

    def _crash(argv, **kwargs):
        assert kwargs.get("text") is False
        return subprocess.CompletedProcess(argv, -11, stdout=b"\xff", stderr=b"bad \xff weight")

    monkeypatch.setattr(mnn_backend.subprocess, "run", _crash)
    crashed = probe_package(tmp_path / "pkg")
    assert crashed["ok"] is False
    assert crashed["reason"] != "trial_output_unreadable"
    assert "native_crash:signal_11" in crashed["reason"]
    assert "weight" in crashed["reason"]


def test_probe_rejects_unreadable_stdout():
    for stdout in (
        "",
        "The device supports: i8sdot:0, fp16:0\n[MNNLLM] response: 1+1=2。\n",
        '{"ok": true',
        "not-json",
        "[1, 2, 3]",
        '{"reason": "", "output": "2"}',
    ):
        parsed = interpret_probe_process(0, stdout, "")
        assert parsed["ok"] is False
        assert parsed["reason"] == "trial_output_unreadable"
        assert parsed["output"] == ""
    crashed = interpret_probe_process(-11, _CAPTURED_PROBE_STDOUT, "Read shape error!")
    assert crashed["ok"] is False
    assert "exit_139" in crashed["reason"]


def test_sigsegv_is_a_failed_probe_and_eval_still_writes_a_report(tmp_path, monkeypatch):
    proc = subprocess.run(
        [sys.executable, "-c", "import os,signal; os.kill(os.getpid(), signal.SIGSEGV)"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == -11
    crash = interpret_probe_process(
        proc.returncode,
        "",
        "Read shape error! ReadQuanData_c return weightLength is 0\n",
    )
    assert crash["ok"] is False
    assert "native_crash:signal_11:exit_139" in crash["reason"]
    assert "weightLength is 0" in crash["reason"]

    reset_sessions()
    from geothink_phase1.pocket import mnn_backend

    real_run = subprocess.run

    def _run(argv, **kwargs):
        if not (len(argv) > 2 and "trial_infer" in str(argv[2])):
            return real_run(argv, **kwargs)
        assert argv[0] == sys.executable
        assert kwargs.get("check") is False
        return subprocess.CompletedProcess(
            argv,
            returncode=-11,
            stdout="",
            stderr="Read shape error! ReadQuanData_c return weightLength is 0\n",
        )

    monkeypatch.setattr(mnn_backend.subprocess, "run", _run)
    probed = probe_package(tmp_path / "missing-package")
    assert probed["ok"] is False
    assert "exit_139" in probed["reason"]

    from geothink_phase1.pocket.eval_heldout import evaluate_loaded_models

    def _structural(path: Path) -> None:
        path.mkdir()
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
        (path / "llm_config.json").write_text(
            json.dumps({"hidden_size": 896, "layer_nums": 28}),
            encoding="utf-8",
        )
        (path / "llm.mnn").write_bytes(b"graph")
        (path / "llm.mnn.weight").write_bytes(b"\0" * 545280)
        (path / "tokenizer.mtok").write_bytes(b"tok")

    candidate = tmp_path / "candidate"
    live = tmp_path / "live"
    _structural(candidate)
    _structural(live)
    held = evaluate_loaded_models(live, candidate)
    assert held["produced_by_eval"] is False
    assert held["before"] is None
    assert held["after"] is None
    assert held["ship"] is False
    assert "exit_139" in held["detail"]["candidate"]

    truncated = tmp_path / "truncated"
    truncated.mkdir()
    (truncated / "llm.mnn.weight").write_bytes(b"\0" * 545280)
    report = tmp_path / "eval.json"
    code = main(["eval", "--candidate", str(truncated), "--live", str(live), "--report", str(report)])
    assert code == 2
    body = json.loads(report.read_text(encoding="utf-8"))
    assert body["produced_by_eval"] is False
    assert body["reason"] == "model_unavailable"
    assert body["before"] is None
    assert body["after"] is None
    assert body["ship"] is False
    assert body["detail"]["candidate"] == "missing_file:config.json"
