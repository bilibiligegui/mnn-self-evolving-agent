"""真实 MNN-Pocket-0.3B-MNN 生成会话。

生产路径在初始化完成后使用官方权重：
经 MNN.llm.create(config.json) + load() 建立会话，用 response() 推理。
set_pocket_override 不得把 real_weights_loaded 置为 True。
"""

from __future__ import annotations

import json
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

from .settings import (
    HF_REPO_ID,
    HF_REPO_URL,
    mark_real_weights_loaded,
    mnn_runtime_importable,
    real_weights_loaded,
    weights_available,
    weights_dir,
)

_SKIP_REASON = ""
_session: Any = None
_session_is_real = False
_test_loader: Any = None
_inflight = 0
_consecutive_errors = 0
_lock = threading.Lock()


def config_json_path() -> Path:
    return weights_dir() / "config.json"


def _runtime_config_path() -> Path:
    """在官方权重目录生成采样更确定的会话配置，不改写官方 config.json。

    MNN 会在 config 同目录寻找 llm_config.json / 权重，因此必须写在权重目录内。
    """
    return weights_dir() / "config.geothink-runtime.json"


def _write_runtime_config() -> Path:
    official = config_json_path()
    data = json.loads(official.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        data = {}
    data["sampler_type"] = "greedy"
    data["temperature"] = 0.0
    data["top_k"] = 1
    data["top_p"] = 0.0
    data["min_p"] = 0.0
    dest = _runtime_config_path()
    dest.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return dest


def real_model_skip_reason() -> str:
    if real_weights_loaded() and _session is not None:
        return ""
    if _SKIP_REASON:
        return _SKIP_REASON
    if not weights_available():
        return (
            "未找到本地 MNN-Pocket-0.3B-MNN 权重"
            f"（目录 {weights_dir()} 不存在或没有 .mnn 文件）。"
            " 启动时会从官方仓库自动下载到该目录："
            f" {HF_REPO_URL} （模型卡对应 {HF_REPO_ID}）。"
        )
    if not config_json_path().is_file():
        return f"权重目录存在，但缺少官方 config.json：{config_json_path()}"
    if not mnn_runtime_importable():
        return "已发现权重目录，但本环境无法 import MNN / mnn 运行时，已跳过真实模型测试。"
    return "真实 MNN 会话尚未成功加载。"


def _is_llm_session(obj: Any) -> bool:
    return obj is not None and hasattr(obj, "response") and hasattr(obj, "load")


def try_load_real_model() -> tuple[bool, str]:
    """加载官方 config 并建立 MNN LLM 生成会话。失败只返回原因。"""
    global _session, _SKIP_REASON
    with _lock:
        return _try_load_locked()


def _try_load_locked() -> tuple[bool, str]:
    global _session, _session_is_real, _SKIP_REASON
    if _is_llm_session(_session):
        if _session_is_real:
            mark_real_weights_loaded(True)
        _SKIP_REASON = ""
        return True, ""
    if _test_loader is not None:
        try:
            _session = _test_loader(active_weights_path())
        except Exception as exc:
            _session = None
            _session_is_real = False
            mark_real_weights_loaded(False)
            _SKIP_REASON = f"加载会话失败：{type(exc).__name__}"
            return False, _SKIP_REASON
        if not _is_llm_session(_session):
            _session = None
            _session_is_real = False
            mark_real_weights_loaded(False)
            _SKIP_REASON = "测试会话缺少 response/load"
            return False, _SKIP_REASON
        _session_is_real = False
        mark_real_weights_loaded(False)
        _SKIP_REASON = ""
        return True, ""
    path = active_weights_path()
    issue = int4_package_issue(path)
    if issue:
        if issue == "directory_missing" and (path == weights_dir() or not weights_available()):
            _SKIP_REASON = real_model_skip_reason()
        elif issue == "missing_file:config.json" and path != weights_dir():
            _SKIP_REASON = f"当前版本目录缺少 config.json：{path / 'config.json'}"
        else:
            _SKIP_REASON = f"模型目录不可用（{issue}）：{path}"
        mark_real_weights_loaded(False)
        return False, _SKIP_REASON
    if not mnn_runtime_importable():
        _SKIP_REASON = real_model_skip_reason()
        mark_real_weights_loaded(False)
        return False, _SKIP_REASON
    try:
        llm = _open_real_session(path)
    except Exception as exc:
        _session = None
        _session_is_real = False
        mark_real_weights_loaded(False)
        _SKIP_REASON = f"加载 MNN LLM 会话失败：{type(exc).__name__}"
        return False, _SKIP_REASON
    _session = llm
    _session_is_real = True
    mark_real_weights_loaded(True)
    _SKIP_REASON = ""
    return True, ""


def _infer_on(model: Any, prompt: str | list[dict[str, str]]) -> str:
    try:
        model.reset()
    except Exception:
        pass
    try:
        # reset() 不会清掉 context.current_token；残留会污染下一轮首 token。
        model.generate_init()
    except Exception:
        pass
    if isinstance(prompt, list):
        flat = "\n".join(str(item.get("content", "")) for item in prompt if isinstance(item, dict))
    else:
        flat = prompt
    text = flat
    try:
        wrapped = model.apply_chat_template(prompt)
        if isinstance(wrapped, str) and wrapped.strip():
            text = wrapped
    except Exception:
        text = flat
    out = model.response(text, False)
    if out is None:
        return ""
    return str(out)


def infer_text(prompt: str | list[dict[str, str]]) -> str:
    """用当前已切换的会话做一次生成。进行中的调用保留自己拿到的会话对象。"""
    global _inflight
    if not isinstance(prompt, (str, list)):
        prompt = str(prompt)
    with _lock:
        ok, reason = _try_load_locked()
        if not ok or not _is_llm_session(_session):
            raise RuntimeError(reason or "real MNN backend unavailable")
        model = _session
        version = active_version_id()
        _inflight += 1
    try:
        text = _infer_on(model, prompt)
    except Exception:
        _note_inference_error(model, version)
        raise
    finally:
        with _lock:
            _inflight = max(0, _inflight - 1)
    if not str(text).strip():
        _note_inference_error(model, version)
        return ""
    _note_inference_success(model, version)
    return text


def _version_file() -> Path:
    from .settings import state_dir

    return state_dir() / "model_versions.json"


def _read_versions() -> dict[str, Any]:
    path = _version_file()
    if not path.is_file():
        return {
            "current": {"id": "official", "path": str(weights_dir())},
            "previous_stable": None,
            "candidate": None,
        }
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        data = {}
    if not isinstance(data, dict):
        data = {}
    data.setdefault("current", {"id": "official", "path": str(weights_dir())})
    data.setdefault("previous_stable", None)
    data.setdefault("candidate", None)
    return data


def _write_versions(data: dict[str, Any]) -> None:
    path = _version_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def active_version_id() -> str:
    current = _read_versions().get("current") or {}
    return str(current.get("id") or "official")


def active_weights_path() -> Path:
    current = _read_versions().get("current") or {}
    raw = current.get("path")
    if raw and Path(raw).is_dir():
        return Path(raw)
    return weights_dir()


def set_session_loader_for_test(loader: Any) -> None:
    """测试专用会话工厂。不会把 real_weights_loaded 设为 True。"""
    global _test_loader, _session, _session_is_real
    with _lock:
        _test_loader = loader
        _session = None
        _session_is_real = False
    mark_real_weights_loaded(False)


def reset_sessions() -> None:
    global _session, _session_is_real, _test_loader, _inflight, _consecutive_errors, _SKIP_REASON
    with _lock:
        _session = None
        _session_is_real = False
        _test_loader = None
        _inflight = 0
        _consecutive_errors = 0
        _SKIP_REASON = ""
    mark_real_weights_loaded(False)


def _package_file(root: Path, relative: str) -> Path | None:
    """包内相对路径。绝对路径和 `..` 都不交给原生库。"""
    text = relative.strip()
    if not text or text.startswith(("/", "\\")):
        return None
    parts = Path(text).parts
    if not parts or any(part == ".." for part in parts):
        return None
    return root.joinpath(*parts)


def _nonempty_file(path: Path) -> bool:
    try:
        return path.is_file() and path.stat().st_size > 0
    except OSError:
        return False


def int4_package_issue(path: Path) -> str:
    """目录还不能交给 MNN.llm 时返回原因，否则返回空字符串。

    缺 llm_config.json 这类文件时，原生 create/load 会 abort 或段错误。
    那种信号 Python 的 try 接不住，所以要在 import MNN.llm 之前拒绝。
    """
    path = Path(path)
    if not path.exists():
        return "directory_missing"
    if not path.is_dir():
        return "not_a_directory"
    config_path = path / "config.json"
    if not _nonempty_file(config_path):
        return "missing_file:config.json"
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return "invalid_json:config.json"
    if not isinstance(config, dict):
        return "invalid_json:config.json"
    llm_name = config.get("llm_config", "llm_config.json")
    if not isinstance(llm_name, str):
        return "bad_path:llm_config"
    llm_path = _package_file(path, llm_name)
    if llm_path is None:
        return "bad_path:llm_config"
    if not _nonempty_file(llm_path):
        return f"missing_file:{llm_path.name}"
    try:
        llm_config = json.loads(llm_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return "invalid_json:llm_config.json"
    if not isinstance(llm_config, dict):
        return "invalid_json:llm_config.json"
    for key in ("hidden_size", "layer_nums"):
        value = llm_config.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            return f"incomplete_llm_config:{key}"
    for key, default in (
        ("llm_model", "llm.mnn"),
        ("llm_weight", "llm.mnn.weight"),
        ("tokenizer_file", "tokenizer.mtok"),
    ):
        raw = config.get(key, default)
        if not isinstance(raw, str):
            return f"bad_path:{key}"
        target = _package_file(path, raw)
        if target is None:
            return f"bad_path:{key}"
        if not _nonempty_file(target):
            return f"missing_file:{target.name}"
    return ""


def _runtime_config_for(path: Path) -> Path:
    official = path / "config.json"
    data = json.loads(official.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        data = {}
    data["sampler_type"] = "greedy"
    data["temperature"] = 0.0
    data["top_k"] = 1
    data["top_p"] = 0.0
    data["min_p"] = 0.0
    dest = path / "config.geothink-runtime.json"
    dest.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return dest


def _open_real_session(path: Path) -> Any:
    issue = int4_package_issue(path)
    if issue:
        raise RuntimeError(f"model_unavailable:{issue}")
    import MNN.llm as mllm  # type: ignore

    cfg = path / "config.json"
    try:
        cfg = _runtime_config_for(path)
    except Exception:
        cfg = path / "config.json"
    llm = mllm.create(str(cfg))
    if llm is None:
        raise RuntimeError("model_unavailable:create_failed")
    loaded = llm.load()
    if loaded is False:
        raise RuntimeError("model_unavailable:load_failed")
    try:
        llm.set_config({
            "temperature": 0.0,
            "top_k": 1,
            "top_p": 0.0,
            "sampler_type": "greedy",
        })
    except Exception:
        pass
    try:
        llm.generate_init()
    except Exception:
        pass
    return llm


def _open_session(path: Path) -> tuple[Any, bool]:
    if _test_loader is not None:
        return _test_loader(path), False
    return _open_real_session(path), True


def trial_infer(path: Path, prompt: str = "1+1=") -> dict[str, Any]:
    """在隔离会话里试跑一次。不替换正在服务的会话。"""
    try:
        session, _is_real = _open_session(Path(path))
        if not _is_llm_session(session):
            return {"ok": False, "reason": "session_missing_response", "output": ""}
        text = _infer_on(session, prompt)
    except Exception as exc:
        return {"ok": False, "reason": f"{type(exc).__name__}:{exc}", "output": ""}
    if not str(text).strip():
        return {"ok": False, "reason": "empty_inference", "output": ""}
    return {"ok": True, "reason": "", "output": str(text), "session": session}


def interpret_probe_process(returncode: int, stdout: str, stderr: str) -> dict[str, Any]:
    """把试加载子进程的退出码收成失败原因。信号死亡不会冒充成功。

    子进程先写出一个 JSON 对象。pymnn 还会在同一条 stdout 后面追加设备信息和
    `[MNNLLM] response:` 日志，中间不一定换行。只解析开头的 JSON，后面的日志不算失败。
    """
    if returncode == 0:
        data = _probe_result_json(stdout)
        if data is None:
            return {"ok": False, "reason": "trial_output_unreadable", "output": ""}
        return {
            "ok": bool(data.get("ok")),
            "reason": str(data.get("reason") or ""),
            "output": str(data.get("output") or ""),
        }
    return {"ok": False, "reason": _probe_failure_reason(returncode, stderr), "output": ""}


def _probe_result_json(stdout: str) -> dict[str, Any] | None:
    text = (stdout or "").strip()
    if not text:
        return None
    try:
        data, _end = json.JSONDecoder().raw_decode(text)
    except json.JSONDecodeError:
        return None
    if isinstance(data, dict) and "ok" in data:
        return data
    return None


def _probe_failure_reason(returncode: int, stderr: str) -> str:
    if returncode < 0:
        signal_number = -returncode
        exit_code = 128 + signal_number
    elif returncode >= 128:
        exit_code = returncode
        signal_number = returncode - 128
    else:
        signal_number = 0
        exit_code = returncode
    tail = ""
    for line in reversed((stderr or "").splitlines()):
        if line.strip():
            tail = line.strip()[:300]
            break
    if signal_number:
        base = f"native_crash:signal_{signal_number}:exit_{exit_code}"
    else:
        base = f"trial_process_exit_{exit_code}"
    if tail:
        return base + ":" + tail
    return base


def probe_package(path: Path, prompt: str = "1+1=") -> dict[str, Any]:
    """试加载一个目录。真实运行时放在子进程里，SIGSEGV 只算失败。

    测试注入的会话没有原生崩溃，留在当前进程，方便切换逻辑继续拿到会话对象。
    """
    if _test_loader is not None:
        trial = trial_infer(path, prompt=prompt)
        return {key: trial.get(key) for key in ("ok", "reason", "output")}
    return _probe_in_subprocess(Path(path), prompt)


def _decode_probe_text(data: bytes | str | None) -> str:
    """MNN 日志不一定是合法 UTF-8。按字节收下再替换坏字节，避免整段结果被丢掉。"""
    if data is None:
        return ""
    if isinstance(data, str):
        return data
    return bytes(data).decode("utf-8", errors="replace")


def _probe_in_subprocess(path: Path, prompt: str) -> dict[str, Any]:
    code = (
        "import json,sys\n"
        "from pathlib import Path\n"
        "from geothink_phase1.pocket.mnn_backend import trial_infer\n"
        "result = trial_infer(Path(sys.argv[1]), prompt=sys.argv[2])\n"
        "sys.stdout.write(json.dumps({k: result.get(k) for k in ('ok','reason','output')}, ensure_ascii=False))\n"
    )
    try:
        proc = subprocess.run(
            [sys.executable, "-c", code, str(path), prompt],
            capture_output=True,
            text=False,
            timeout=600,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {"ok": False, "reason": "trial_timeout", "output": ""}
    return interpret_probe_process(
        proc.returncode,
        _decode_probe_text(proc.stdout),
        _decode_probe_text(proc.stderr),
    )


def switch_live(path: Path, version_id: str) -> dict[str, Any]:
    """试推理通过后，原子替换新请求使用的会话。进行中的请求仍持有旧对象。"""
    global _session, _session_is_real, _consecutive_errors
    trial = trial_infer(path)
    if not trial.get("ok") or trial.get("session") is None:
        return {"switched": False, "reason": trial.get("reason") or "trial_failed"}
    from .events import WEIGHTS_LIVE, log_event

    with _lock:
        versions = _read_versions()
        previous = versions.get("current")
        _session = trial["session"]
        _session_is_real = _test_loader is None
        _consecutive_errors = 0
        if _session_is_real:
            mark_real_weights_loaded(True)
        else:
            mark_real_weights_loaded(False)
        _write_versions(
            {
                "current": {"id": version_id, "path": str(Path(path))},
                "previous_stable": previous,
                "candidate": {"id": version_id, "path": str(Path(path))},
            }
        )
    log_event(WEIGHTS_LIVE, version=version_id, path=str(Path(path)))
    return {"switched": True, "reason": "live", "version": version_id}


def _rollback_locked() -> bool:
    global _session, _session_is_real, _consecutive_errors
    versions = _read_versions()
    previous = versions.get("previous_stable")
    if not isinstance(previous, dict) or not previous.get("path"):
        return False
    if not Path(str(previous["path"])).is_dir() and _test_loader is None:
        return False
    try:
        session, is_real = _open_session(Path(str(previous["path"])))
    except Exception:
        return False
    if not _is_llm_session(session):
        return False
    _session = session
    _session_is_real = is_real
    _consecutive_errors = 0
    if is_real:
        mark_real_weights_loaded(True)
    else:
        mark_real_weights_loaded(False)
    # 失败的候选留在 candidate，不能变成下一份稳定版本。
    _write_versions(
        {
            "current": previous,
            "previous_stable": previous,
            "candidate": versions.get("candidate"),
        }
    )
    return True


def rollback_live() -> dict[str, Any]:
    from .events import WEIGHTS_ROLLED_BACK, log_event

    with _lock:
        ok = _rollback_locked()
        version = active_version_id()
    if not ok:
        return {"rolled_back": False, "reason": "no_previous_stable", "version": version}
    log_event(WEIGHTS_ROLLED_BACK, version=version)
    return {"rolled_back": True, "reason": "restored_previous_stable", "version": version}


def _note_inference_success(model: Any, version: str) -> None:
    global _consecutive_errors
    with _lock:
        if model is _session and version == active_version_id():
            _consecutive_errors = 0


def _note_inference_error(model: Any, version: str) -> None:
    global _consecutive_errors
    from .settings import rollback_error_threshold

    rolled = False
    with _lock:
        if model is not _session or version != active_version_id():
            return
        _consecutive_errors += 1
        if _consecutive_errors >= rollback_error_threshold():
            rolled = _rollback_locked()
    if rolled:
        from .events import WEIGHTS_ROLLED_BACK, log_event

        log_event(WEIGHTS_ROLLED_BACK, version=active_version_id(), reason="inference_errors")


def official_download_hint() -> str:
    return (
        "官方权重由系统从 Hugging Face 仓库自动获取："
        f" {HF_REPO_URL} 。不要使用非官方镜像，不要绕过许可或登录墙。"
        f" 仓库 id：{HF_REPO_ID}。"
    )
