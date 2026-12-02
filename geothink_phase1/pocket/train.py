"""把已核对样本做成一版可恢复的训练任务，并在依赖齐备时真正微调、导出。

在线对话不调用这里。INT4 推理包不能改名冒充训练产物。
只有导出目录里的图、权重和分词器都在，并且试加载成功，才记录 weights_produced。
那不等于权重要上线。不完整或加载失败的目录不会留在输出的 mnn/ 下。
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any, Callable

import fcntl

from .events import WEIGHTS_PRODUCED, log_event
from .learning import load_jsonl
from .settings import PROJECT_DIR, state_dir, train_min_samples

TRAINABLE_REPO = "taobao-mnn/MNN-Pocket-0.3B"
INFERENCE_REPO = "taobao-mnn/MNN-Pocket-0.3B-MNN"
EXPECTED_ARCHITECTURE = {
    "model_type": "qwen3",
    "hidden_size": 896,
    "num_hidden_layers": 28,
    "num_attention_heads": 14,
    "num_key_value_heads": 2,
    "head_dim": 64,
    "intermediate_size": 2560,
    "vocab_size": 65536,
}
# 现场坏包是 545280 字节；Pocket-0.3B 的 int4 外部权重大约 170MB。
# 门槛远高于那个截断结果，也远低于一份真实权重，用来拒绝不完整的包。
MIN_EXPORTED_WEIGHT_BYTES = 8 * 1024 * 1024
_TOKENIZER_FILES = ("tokenizer.mtok", "tokenizer.txt", "tokenizer.json")
_HOOK: Callable[[dict[str, Any]], dict[str, Any]] | None = None
_THREADS: list[threading.Thread] = []
_STARTED: set[str] = set()
_START_LOCK = threading.Lock()


def config_path() -> Path:
    return Path(__file__).with_name("train_config.json")


def load_train_config() -> dict[str, Any]:
    return json.loads(config_path().read_text(encoding="utf-8"))


def jobs_dir() -> Path:
    path = state_dir() / "train_jobs"
    path.mkdir(parents=True, exist_ok=True)
    return path


def set_trainer_for_test(fn: Callable[[dict[str, Any]], dict[str, Any]] | None) -> None:
    """测试专用。生产 CLI 不设置它，也不能用它宣称已经产出权重。"""
    global _HOOK
    _HOOK = fn


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inspect_layout(path: Path) -> dict[str, Any]:
    """区分可训练的 safetensors 目录和在线 INT4 MNN 包。"""
    path = Path(path)
    info: dict[str, Any] = {
        "path": str(path),
        "kind": "missing",
        "trainable": False,
        "architecture_ok": False,
        "mismatches": [],
        "files": [],
        "reason": "",
    }
    if not path.is_dir():
        info["reason"] = "path_missing"
        return info
    files = sorted(item.name for item in path.iterdir() if item.is_file())
    info["files"] = files
    names = {name.lower() for name in files}
    has_graph = "llm.mnn" in names or any(name.endswith(".mnn") and "weight" not in name for name in names)
    has_int4_weight = "llm.mnn.weight" in names
    has_tensor = any(name.endswith(".safetensors") or name.endswith(".bin") for name in names)
    config: dict[str, Any] = {}
    if (path / "config.json").is_file():
        try:
            loaded = json.loads((path / "config.json").read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                config = loaded
        except (OSError, json.JSONDecodeError):
            config = {}
    if has_graph and has_int4_weight and not has_tensor:
        info["kind"] = "int4_inference"
        info["reason"] = "int4_inference_package_is_not_trainable"
        return info
    if config.get("model_type") == "qwen3" and has_tensor:
        info["kind"] = "trainable"
        mismatches = []
        for key, expected in EXPECTED_ARCHITECTURE.items():
            if config.get(key) != expected:
                mismatches.append({"field": key, "expected": expected, "found": config.get(key)})
        info["mismatches"] = mismatches
        info["architecture_ok"] = not mismatches
        info["trainable"] = not mismatches
        tokenizer = (path / "tokenizer.json").is_file() or (path / "tokenizer_config.json").is_file()
        template = (path / "chat_template.jinja").is_file() or bool(
            isinstance(config.get("chat_template"), str) or _tokenizer_has_template(path)
        )
        if not tokenizer or not template:
            info["trainable"] = False
            info["reason"] = "tokenizer_or_chat_template_missing"
        elif mismatches:
            info["reason"] = "architecture_mismatch"
        else:
            info["reason"] = ""
        return info
    info["kind"] = "unknown"
    info["reason"] = "not_a_pocket_trainable_checkpoint"
    return info


def _tokenizer_has_template(path: Path) -> bool:
    cfg = path / "tokenizer_config.json"
    if not cfg.is_file():
        return False
    try:
        data = json.loads(cfg.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return isinstance(data, dict) and bool(data.get("chat_template"))


def _resolve_base(explicit: Path | None) -> Path:
    if explicit is not None:
        return Path(explicit)
    env = os.environ.get("GEOTHINK_POCKET_TRAIN_WEIGHTS", "").strip()
    if env:
        return Path(env).expanduser()
    return PROJECT_DIR / "models" / "MNN-Pocket-0.3B"


def run_training(
    *,
    snapshot: Path,
    output_dir: Path,
    base_weights: Path | None = None,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """真正的微调入口。缺权重、缺依赖或缺导出器时失败，不复制旧的 INT4 包。"""
    cfg = dict(config or load_train_config())
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    snapshot = Path(snapshot)
    base = _resolve_base(base_weights)
    result: dict[str, Any] = {
        "ok": False,
        "reason": "",
        "data_version": "",
        "base_weight_version": "",
        "config": cfg,
        "artifacts": [],
        "weights_produced": False,
        "trial_inference": None,
        "base_path": str(base),
    }
    manifest = snapshot / "manifest.json"
    if manifest.is_file():
        try:
            result["data_version"] = str(json.loads(manifest.read_text(encoding="utf-8")).get("data_version") or "")
        except (OSError, json.JSONDecodeError):
            result["data_version"] = ""
    layout = inspect_layout(base)
    result["layout"] = {key: layout[key] for key in ("kind", "trainable", "reason", "mismatches")}
    if layout["kind"] == "int4_inference":
        result["reason"] = "int4_inference_package_is_not_trainable"
        return result
    if not layout["trainable"]:
        result["reason"] = layout["reason"] or "trainable_weights_missing"
        result["download"] = (
            f"huggingface.co/{TRAINABLE_REPO} 是可训练权重。"
            f" huggingface.co/{INFERENCE_REPO} 只是在线 INT4 包，不能当作训练集起点。"
        )
        return result
    config_file = base / "config.json"
    result["base_weight_version"] = _file_sha256(config_file)
    missing = _missing_train_packages()
    if missing:
        result["reason"] = "missing_python_packages:" + ",".join(missing)
        return result
    try:
        merged = _run_lora_sft(base, snapshot, output_dir, cfg)
    except Exception as exc:
        result["reason"] = f"training_failed:{type(exc).__name__}:{exc}"
        return result
    export_script = os.environ.get("GEOTHINK_MNN_EXPORT", "").strip()
    if not export_script or not Path(export_script).is_file():
        result["reason"] = "mnn_llmexport_unavailable"
        result["artifacts"] = [str(merged)]
        return result
    produced = _export_mnn(merged, output_dir, export_script, cfg)
    if not produced.get("ok"):
        result["reason"] = produced.get("reason") or "export_failed"
        result["artifacts"] = produced.get("artifacts") or []
        return result
    from .mnn_backend import probe_package

    staging = Path(produced["mnn_dir"])
    trial = probe_package(staging, prompt="1+1=")
    safe_trial = {key: trial.get(key) for key in ("ok", "reason", "output")}
    result["trial_inference"] = safe_trial
    _note_manifest(output_dir, trial_inference=safe_trial)
    if not trial.get("ok"):
        rejected = _reject_export(staging)
        result["reason"] = "trial_inference_failed:" + str(trial.get("reason") or "")
        result["artifacts"] = [str(rejected), str(output_dir / "EXPORT_MANIFEST.json")]
        _note_manifest(output_dir, published=False, mnn_dir=str(rejected))
        return result
    final = _publish_export(staging, output_dir / "mnn")
    result["weights_produced"] = True
    result["artifacts"] = [str(final), str(output_dir / "EXPORT_MANIFEST.json")]
    _note_manifest(output_dir, published=True, mnn_dir=str(final))
    log_event(
        WEIGHTS_PRODUCED,
        data_version=result["data_version"],
        base_weight_version=result["base_weight_version"],
        artifacts=result["artifacts"],
    )
    result["ok"] = True
    result["reason"] = "exported_and_loaded"
    return result


def _missing_train_packages() -> list[str]:
    missing = []
    for name in ("torch", "transformers", "peft"):
        try:
            __import__(name)
        except Exception:
            missing.append(name)
    return missing


def _run_lora_sft(base: Path, snapshot: Path, output_dir: Path, cfg: dict[str, Any]) -> Path:
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(base))
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(str(base), torch_dtype=dtype)
    lora = LoraConfig(
        r=int(cfg.get("lora_r") or 8),
        lora_alpha=int(cfg.get("lora_alpha") or 16),
        lora_dropout=float(cfg.get("lora_dropout") or 0.05),
        target_modules=list(cfg.get("target_modules") or ["q_proj", "k_proj", "v_proj", "o_proj"]),
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    rows = load_jsonl(snapshot / "train.jsonl")
    if not rows:
        raise RuntimeError("empty_train_split")
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg.get("learning_rate") or 1e-4))
    model.train()
    steps = int(cfg.get("max_steps") or 1)
    for step in range(steps):
        row = rows[step % len(rows)]
        text = _row_to_chat(tokenizer, row)
        batch = tokenizer(text, return_tensors="pt", truncation=True, max_length=int(cfg.get("max_length") or 512))
        batch = {key: value.to(device) for key, value in batch.items()}
        labels = batch["input_ids"]
        outputs = model(**batch, labels=labels)
        loss = outputs.loss / int(cfg.get("gradient_accumulation_steps") or 1)
        loss.backward()
        if (step + 1) % int(cfg.get("gradient_accumulation_steps") or 1) == 0:
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
    merged_dir = output_dir / "merged"
    merged = model.merge_and_unload()
    merged.save_pretrained(str(merged_dir))
    tokenizer.save_pretrained(str(merged_dir))
    return merged_dir


def _row_to_chat(tokenizer: Any, row: dict[str, Any]) -> str:
    messages = [
        {"role": "user", "content": json.dumps(row.get("inputs"), ensure_ascii=False)},
        {"role": "assistant", "content": json.dumps(row.get("target_output"), ensure_ascii=False)},
    ]
    try:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    except Exception:
        return messages[0]["content"] + "\n" + messages[1]["content"]


def build_export_command(merged: Path, dst: Path, cfg: dict[str, Any]) -> list[str]:
    """拼出实际执行的 llmexport 命令。

    `--path` 和 `--dst_path` 由这里固定，避免 stock llmexport 写到 `./model`。
    `export_args` 里的其余参数原样保留；缺量化参数时才用配置顶层的 quant_bit / quant_block。
    总会带上 `--disable_transformer_c4`：pymnn 3.6.2 加载默认 C4 图会在 RoPE 上报错。
    新引擎仍能读非 C4 模型。
    """
    extra = _normalize_export_args(cfg)
    tail = _strip_owned_dest(extra)
    tail = _ensure_option(tail, "--export", "mnn")
    if "--quant_bit" not in tail and not any(item.startswith("--quant_bit=") for item in tail):
        tail.extend(["--quant_bit", str(cfg.get("quant_bit") or 4)])
    if "--quant_block" not in tail and not any(item.startswith("--quant_block=") for item in tail):
        tail.extend(["--quant_block", str(cfg.get("quant_block") or 64)])
    if "--disable_transformer_c4" not in tail:
        tail.append("--disable_transformer_c4")
    return [
        sys.executable,
        "-m",
        "geothink_phase1.pocket.llmexport_guard",
        "--path",
        str(Path(merged).resolve()),
        "--dst_path",
        str(Path(dst).resolve()),
        *tail,
    ]


def _normalize_export_args(cfg: dict[str, Any]) -> list[str]:
    raw = cfg.get("export_args")
    if isinstance(raw, list) and all(isinstance(item, str) for item in raw):
        return list(raw)
    return [
        "--export",
        "mnn",
        "--quant_bit",
        str(cfg.get("quant_bit") or 4),
        "--quant_block",
        str(cfg.get("quant_block") or 64),
    ]


def _strip_owned_dest(args: list[str]) -> list[str]:
    """去掉 export_args 里的 --path / --dst_path，目的目录只由调用方决定。"""
    out: list[str] = []
    skip = False
    for token in args:
        if skip:
            skip = False
            continue
        if token in {"--path", "--dst_path"}:
            skip = True
            continue
        if token.startswith("--path=") or token.startswith("--dst_path="):
            continue
        out.append(token)
    return out


def _ensure_option(args: list[str], flag: str, value: str) -> list[str]:
    out: list[str] = []
    seen = False
    index = 0
    while index < len(args):
        token = args[index]
        if token == flag and index + 1 < len(args):
            out.extend([flag, value])
            seen = True
            index += 2
            continue
        if token.startswith(flag + "="):
            out.extend([flag, value])
            seen = True
            index += 1
            continue
        out.append(token)
        index += 1
    if not seen:
        return [flag, value, *out]
    return out


def exported_package_problems(path: Path) -> list[str]:
    """列出还不能当作一份 MNN 包的原因。空列表表示文件层面齐全。"""
    path = Path(path)
    problems: list[str] = []
    graph = path / "llm.mnn"
    weight = path / "llm.mnn.weight"
    config = path / "config.json"
    if not graph.is_file() or graph.stat().st_size <= 0:
        problems.append("llm.mnn_missing")
    if not weight.is_file():
        problems.append("llm.mnn.weight_missing")
    else:
        size = weight.stat().st_size
        if size < MIN_EXPORTED_WEIGHT_BYTES:
            problems.append(f"llm.mnn.weight_truncated:{size}")
    if not config.is_file():
        problems.append("config.json_missing")
    else:
        try:
            loaded = json.loads(config.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            loaded = None
        if not isinstance(loaded, dict):
            problems.append("config.json_invalid")
    if not any((path / name).is_file() and (path / name).stat().st_size > 0 for name in _TOKENIZER_FILES):
        problems.append("tokenizer_missing")
    return problems


def _export_env() -> dict[str, str]:
    env = os.environ.copy()
    root = str(PROJECT_DIR)
    previous = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = root if not previous else root + os.pathsep + previous
    return env


def _write_manifest(output_dir: Path, marker: dict[str, Any]) -> None:
    (output_dir / "EXPORT_MANIFEST.json").write_text(
        json.dumps(marker, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _note_manifest(output_dir: Path, **fields: Any) -> None:
    path = output_dir / "EXPORT_MANIFEST.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        data = {}
    if not isinstance(data, dict):
        data = {}
    data.update(fields)
    _write_manifest(output_dir, data)


def _reject_export(staging: Path) -> Path:
    """不把未通过检查的目录留在官方输出名 mnn/ 上。"""
    rejected = staging.with_name("mnn.rejected")
    if rejected.exists():
        shutil.rmtree(rejected)
    if staging.exists():
        staging.rename(rejected)
    return rejected


def _publish_export(staging: Path, final: Path) -> Path:
    if final.exists():
        shutil.rmtree(final)
    final.parent.mkdir(parents=True, exist_ok=True)
    staging.rename(final)
    return final


def _export_mnn(merged: Path, output_dir: Path, export_script: str, cfg: dict[str, Any]) -> dict[str, Any]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    final = output_dir / "mnn"
    if final.exists():
        shutil.rmtree(final)
    staging = output_dir / "mnn.exporting"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    command = build_export_command(merged, staging, cfg)
    try:
        proc = subprocess.run(
            command,
            cwd=str(output_dir),
            env=_export_env(),
            capture_output=True,
            text=True,
            timeout=3600,
            check=False,
        )
    except subprocess.TimeoutExpired:
        rejected = _reject_export(staging)
        _write_manifest(
            output_dir,
            {
                "command": command,
                "returncode": None,
                "stdout_tail": "",
                "stderr_tail": "",
                "mnn_dir": str(rejected),
                "published": False,
                "problems": ["export_timeout"],
                "dst_path": str(rejected),
                "llmexport": export_script,
            },
        )
        return {
            "ok": False,
            "reason": "mnn_export_failed",
            "artifacts": [str(output_dir / "EXPORT_MANIFEST.json")],
        }
    problems = exported_package_problems(staging)
    stray = output_dir / "model"
    marker: dict[str, Any] = {
        "command": command,
        "returncode": proc.returncode,
        "stdout_tail": (proc.stdout or "")[-2000:],
        "stderr_tail": (proc.stderr or "")[-2000:],
        "mnn_dir": str(staging),
        "published": False,
        "problems": problems,
        "dst_path": str(staging.resolve()),
        "llmexport": export_script,
    }
    if (stray / "llm.mnn").is_file():
        marker["ignored_default_model_dir"] = str(stray)
    manifest = output_dir / "EXPORT_MANIFEST.json"
    if proc.returncode != 0 or problems:
        rejected = _reject_export(staging)
        marker["mnn_dir"] = str(rejected)
        _write_manifest(output_dir, marker)
        if proc.returncode != 0:
            reason = "mnn_export_failed"
        else:
            reason = "mnn_export_incomplete:" + ",".join(problems)
        return {"ok": False, "reason": reason, "artifacts": [str(manifest)]}
    _write_manifest(output_dir, marker)
    return {
        "ok": True,
        "mnn_dir": str(staging),
        "artifacts": [str(staging), str(manifest)],
    }


def _data_version(rows: list[dict[str, Any]]) -> str:
    keys = sorted(str(row.get("dedupe_key") or json.dumps(row, sort_keys=True, ensure_ascii=False)) for row in rows)
    return _sha256_text("\n".join(keys))


def _split_rows(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    from .eval_heldout import split_by_family

    return split_by_family(rows)


def _job_path(job_id: str) -> Path:
    return jobs_dir() / f"{job_id}.json"


def _write_job(job: dict[str, Any]) -> None:
    path = _job_path(str(job["id"]))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(job, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _read_job(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def _lock_jobs():
    path = state_dir() / "train.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("a+", encoding="utf-8")
    fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
    return handle


def list_jobs() -> list[dict[str, Any]]:
    rows = []
    for path in sorted(jobs_dir().glob("*.json")):
        job = _read_job(path)
        if job:
            rows.append(job)
    return rows


def maybe_schedule_training(sample_path: Path) -> dict[str, Any] | None:
    """新样本达到阈值且这批数据没有正在跑的任务时，写快照并在后台训练。"""
    rows = [row for row in load_jsonl(Path(sample_path)) if not row.get("duplicate")]
    if len(rows) < train_min_samples():
        return None
    version = _data_version(rows)
    handle = _lock_jobs()
    try:
        for job in list_jobs():
            if job.get("status") == "running" and _pid_alive(int(job.get("pid") or 0)):
                return {"scheduled": False, "reason": "job_already_running", "id": job.get("id")}
            if job.get("data_version") == version and job.get("status") in {"running", "succeeded", "pending"}:
                return {"scheduled": False, "reason": "batch_already_started", "id": job.get("id")}
        train_rows, held_rows = _split_rows(rows)
        job_id = "train-" + version[:12]
        snap = state_dir() / "train_snapshots" / version[:12]
        if not (snap / "manifest.json").is_file():
            snap.mkdir(parents=True, exist_ok=True)
            _write_jsonl(snap / "samples.jsonl", rows)
            _write_jsonl(snap / "train.jsonl", train_rows)
            _write_jsonl(snap / "heldout.jsonl", held_rows)
            (snap / "manifest.json").write_text(
                json.dumps(
                    {
                        "data_version": version,
                        "sample_count": len(rows),
                        "train_count": len(train_rows),
                        "heldout_count": len(held_rows),
                        "source": str(sample_path),
                    },
                    ensure_ascii=False,
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
        job = {
            "id": job_id,
            "status": "pending",
            "data_version": version,
            "sample_count": len(rows),
            "snapshot": str(snap),
            "base_weight_version": "",
            "config": load_train_config(),
            "artifacts": [],
            "failure_reason": "",
            "pid": 0,
        }
        _write_job(job)
    finally:
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        handle.close()
    _start_job(job)
    return {"scheduled": True, "id": job_id, "data_version": version}


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def _start_job(job: dict[str, Any]) -> None:
    job_id = str(job["id"])
    with _START_LOCK:
        if job_id in _STARTED:
            return
        _STARTED.add(job_id)

    def _target() -> None:
        current = dict(job)
        current["status"] = "running"
        current["pid"] = os.getpid()
        _write_job(current)
        try:
            if _HOOK is not None:
                outcome = _HOOK(current)
            else:
                outcome = run_training(
                    snapshot=Path(current["snapshot"]),
                    output_dir=Path(current["snapshot"]) / "output",
                    config=current.get("config") or load_train_config(),
                )
        except Exception as exc:
            outcome = {"ok": False, "reason": f"training_failed:{type(exc).__name__}", "weights_produced": False}
        current["status"] = "succeeded" if outcome.get("ok") else "failed"
        current["failure_reason"] = "" if outcome.get("ok") else str(outcome.get("reason") or "failed")
        current["base_weight_version"] = str(outcome.get("base_weight_version") or "")
        current["artifacts"] = list(outcome.get("artifacts") or [])
        current["weights_produced"] = bool(outcome.get("weights_produced"))
        current["pid"] = 0
        _write_job(current)
        with _START_LOCK:
            _STARTED.discard(job_id)

    thread = threading.Thread(target=_target, name=f"geothink-{job_id}", daemon=True)
    thread.start()
    _THREADS.append(thread)


def resume_interrupted_jobs() -> list[str]:
    """进程中断后，用同一份快照再跑。不另做一份数据，也不换掉正在服务的模型。"""
    restarted: list[str] = []
    handle = _lock_jobs()
    try:
        for job in list_jobs():
            if str(job.get("id")) in _STARTED:
                continue
            if job.get("status") not in {"running", "pending", "interrupted"}:
                continue
            if job.get("status") == "running" and _pid_alive(int(job.get("pid") or 0)):
                continue
            if job.get("status") == "running":
                job["status"] = "interrupted"
                job["failure_reason"] = job.get("failure_reason") or "interrupted"
                _write_job(job)
            snap = Path(str(job.get("snapshot") or ""))
            if not (snap / "manifest.json").is_file():
                job["status"] = "failed"
                job["failure_reason"] = "snapshot_missing"
                _write_job(job)
                continue
            job["status"] = "pending"
            _write_job(job)
            restarted.append(str(job["id"]))
            _start_job(job)
    finally:
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        handle.close()
    return restarted


def join_training(timeout: float = 5.0) -> None:
    for thread in list(_THREADS):
        thread.join(timeout)
