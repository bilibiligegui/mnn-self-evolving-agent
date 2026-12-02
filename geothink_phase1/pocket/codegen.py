"""独立流程：让 Pocket 起草可复用 C++ 纯函数，在隔离进程编译与测试。

候选代码不得加载进 TutorSession 或主 pytest 进程。
通过后写入 generated_tools/ 并注册为子进程调用的工具。
"""

from __future__ import annotations

import hashlib
import json
import platform
import shutil
import textwrap
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from geothink_phase1.config import PROMPT_VERSION
from geothink_phase1.generate import generate
from geothink_phase1.parse import extract_json_object

from .decide import pocket_override
from .events import TOOL_REPAIRED, log_event
from .sandbox import isolation_available, run_isolated
from .settings import generated_tools_dir, max_repairs, state_dir
from .tools import ToolSpec, register_tool
from .usage import UsageEvent, estimate_tokens, record

Status = Literal["accepted", "failed", "skipped_no_cloud"]


@dataclass
class FnCase:
    args: list[Any]
    expected: Any
    kind: str = "normal"  # normal / counter / edge
    id: str = ""


@dataclass
class FunctionSpec:
    name: str
    return_type: str
    params: list[tuple[str, str]]  # (name, type)
    description: str
    cases: list[FnCase] = field(default_factory=list)
    input_ranges: dict[str, str] = field(default_factory=dict)


@dataclass
class CodegenResult:
    status: Status
    name: str
    code: str = ""
    reason: str = ""
    repairs: int = 0
    accepted_dir: str | None = None
    last_failure: dict[str, Any] | None = None
    history: list[str] = field(default_factory=list)


def _signature(spec: FunctionSpec) -> str:
    params = ", ".join(f"{typ} {name}" for name, typ in spec.params)
    return f"{spec.return_type} {spec.name}({params})"


def _harness_source(spec: FunctionSpec) -> str:
    read_args = []
    call_args = []
    for i, (name, typ) in enumerate(spec.params, start=1):
        if typ in {"int", "int32_t", "int64_t", "long"}:
            read_args.append(f"    long long {name} = std::stoll(argv[{i}]);")
            call_args.append(name)
        elif typ in {"bool"}:
            read_args.append(f"    bool {name} = std::string(argv[{i}]) == \"1\" || std::string(argv[{i}]) == \"true\";")
            call_args.append(name)
        else:
            read_args.append(f"    double {name} = std::stod(argv[{i}]);")
            call_args.append(name)
    nparams = len(spec.params)
    ret = "double" if spec.return_type not in {"int", "int32_t", "int64_t", "long", "bool"} else "double"
    return textwrap.dedent(
        f"""\
        #include <cmath>
        #include <cstdlib>
        #include <iostream>
        #include <string>
        {spec.return_type} {spec.name}({', '.join(f'{t} {n}' for n, t in spec.params)});
        int main(int argc, char** argv) {{
            if (argc != {nparams + 2}) {{
                std::cerr << "usage\\n";
                return 2;
            }}
        {chr(10).join(read_args)}
            double expected = std::stod(argv[{nparams + 1}]);
            auto got = {spec.name}({', '.join(call_args)});
            double g = static_cast<double>(got);
            bool ok = std::fabs(g - expected) <= 1e-8 * std::max(1.0, std::fabs(expected));
            std::cout << "{{\\"got\\": " << g << ", \\"ok\\": " << (ok ? "true" : "false") << "}}" << std::endl;
            return ok ? 0 : 1;
        }}
        """
    )


def _extract_code(raw: str) -> str:
    obj = extract_json_object(raw)
    if isinstance(obj, dict):
        for key in ("code", "源码", "implementation", "cpp"):
            if obj.get(key):
                return str(obj[key])
    text = (raw or "").strip()
    if "```" in text:
        start = text.find("```")
        rest = text[start + 3 :]
        if rest.startswith("cpp") or rest.startswith("c++") or rest.startswith("C++"):
            rest = rest.split("\n", 1)[-1]
        end = rest.find("```")
        if end >= 0:
            return rest[:end].strip()
    return text


def _ask_pocket(spec: FunctionSpec, repair_note: str = "") -> str:
    sig = _signature(spec)
    cases = [
        {"id": c.id or f"c{i}", "args": c.args, "expected": c.expected, "kind": c.kind}
        for i, c in enumerate(spec.cases)
    ]
    prompt = (
        "请为下面的纯函数写 C++ 实现。只输出 JSON，键 code 为完整可编译源文件（含函数定义，不要写 main）。\n"
        f"签名：{sig}\n"
        f"行为：{spec.description}\n"
        f"样例：{json.dumps(cases, ensure_ascii=False)}\n"
        "不要访问网络，不要包含系统调用。使用 <cmath> 等标准头即可。\n"
    )
    if repair_note:
        prompt += "上一轮需要修正：\n" + repair_note + "\n"
    override = pocket_override()
    if override is not None:
        return override("__codegen__", {"spec": spec, "prompt": prompt, "repair_note": repair_note})
    from .mnn_backend import infer_text

    return infer_text(prompt)


def _ask_cloud_fix(spec: FunctionSpec, code: str, note: str) -> tuple[str | None, str]:
    messages = [
        {
            "role": "system",
            "content": "你修正一段 C++ 纯函数实现。只输出 JSON，键为 code。不要附加 Markdown。",
        },
        {
            "role": "user",
            "content": (
                f"签名：{_signature(spec)}\n行为：{spec.description}\n"
                f"当前代码：\n{code}\n\n问题：\n{note}\n"
            ),
        },
    ]
    started = time.perf_counter()
    result = generate("tutor", messages, PROMPT_VERSION)
    record(
        UsageEvent(
            kind="cloud_generate",
            role="pocket.codegen_fix",
            elapsed_ms=int(result.get("elapsed_ms") or (time.perf_counter() - started) * 1000),
            input_tokens=estimate_tokens(messages[1]["content"]),
            output_tokens=estimate_tokens(result.get("content") or ""),
            ok=bool(result.get("ok")),
            note=result.get("error") or "",
        )
    )
    if not result.get("ok") or not result.get("content"):
        err = result.get("error") or "cloud_failed"
        if err == "auth":
            return None, "skipped_no_cloud:无云端密钥，不伪造大模型修正"
        return None, f"cloud_fix_failed:{err}"
    return _extract_code(result["content"]), ""


def _compile(work: Path, spec: FunctionSpec, code: str) -> tuple[bool, str]:
    if not isolation_available():
        return False, "isolation_unavailable"
    work.mkdir(parents=True, exist_ok=True)
    impl = work / "impl.cpp"
    harness = work / "harness.cpp"
    binary = work / "harness"
    impl.write_text(code + "\n", encoding="utf-8")
    harness.write_text(_harness_source(spec), encoding="utf-8")
    proc = run_isolated(
        ["g++", "-std=c++17", "-O0", "-pipe", "-o", str(binary), str(impl), str(harness)],
        cwd=work,
        rw_paths=[work],
        timeout=30,
        cpu_seconds=20,
        address_space=1 << 30,
        file_size=64 << 20,
        no_fork=False,
    )
    if proc.isolation_error:
        return False, proc.isolation_error
    if proc.timed_out:
        return False, "compile_timeout"
    if proc.returncode != 0 or not binary.exists():
        return False, (proc.stderr or proc.stdout or "compile_failed")[:4000]
    return True, ""


def _run_case(binary: Path, spec: FunctionSpec, case: FnCase) -> dict[str, Any]:
    if not isolation_available():
        return {
            "ok": False,
            "error": "isolation_unavailable",
            "args": case.args,
            "expected": case.expected,
            "got": None,
            "kind": case.kind,
        }
    args = [str(binary), *[str(a) for a in case.args], str(case.expected)]
    proc = run_isolated(
        args,
        cwd=binary.parent,
        rw_paths=[binary.parent],
        timeout=10,
        cpu_seconds=2,
        address_space=256 << 20,
        file_size=1 << 20,
        no_fork=True,
    )
    if proc.isolation_error or proc.timed_out:
        return {
            "ok": False,
            "error": proc.isolation_error or "run_timeout",
            "args": case.args,
            "expected": case.expected,
            "got": None,
            "kind": case.kind,
        }
    got = None
    payload = None
    try:
        payload = json.loads(proc.stdout.strip().splitlines()[-1])
        got = payload.get("got")
    except Exception:
        payload = {"raw": proc.stdout, "err": proc.stderr}
    ok = proc.returncode == 0 and bool(payload and payload.get("ok"))
    return {
        "ok": ok,
        "args": case.args,
        "expected": case.expected,
        "got": got,
        "kind": case.kind,
        "stderr": (proc.stderr or "")[:500],
    }


def _case_payload(spec: FunctionSpec) -> list[dict[str, Any]]:
    return [
        {"args": c.args, "expected": c.expected, "kind": c.kind, "id": c.id}
        for c in spec.cases
    ]


def _publish_tree(staging: Path, dest: Path) -> None:
    """用完整目录替换已验收工具。替换中断时恢复上一份完整目录。"""
    root = dest.parent
    root.mkdir(parents=True, exist_ok=True)
    backup = root / f".{dest.name}.replaced"
    if backup.exists():
        shutil.rmtree(backup)
    if dest.exists():
        old_version = "previous"
        manifest = dest / "manifest.json"
        if manifest.is_file():
            try:
                old_version = str(json.loads(manifest.read_text(encoding="utf-8")).get("version") or "previous")
            except (OSError, json.JSONDecodeError):
                old_version = "previous"
        archive = root / ".versions" / dest.name / old_version
        if archive.exists():
            shutil.rmtree(archive)
        archive.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(dest, archive)
        dest.rename(backup)
    try:
        staging.rename(dest)
    except Exception:
        if backup.exists() and not dest.exists():
            backup.rename(dest)
        raise
    if backup.exists():
        shutil.rmtree(backup, ignore_errors=True)


def _write_accepted(
    spec: FunctionSpec,
    code: str,
    results: list[dict[str, Any]],
    binary: Path | None = None,
) -> Path:
    root = generated_tools_dir()
    root.mkdir(parents=True, exist_ok=True)
    dest = root / spec.name
    version = 1
    current = dest / "manifest.json"
    if current.is_file():
        try:
            version = int(json.loads(current.read_text(encoding="utf-8")).get("version") or 0) + 1
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            version = 1
    staging = root / f".{spec.name}.incoming"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    (staging / "impl.cpp").write_text(code + "\n", encoding="utf-8")
    tests = {
        "name": spec.name,
        "signature": _signature(spec),
        "description": spec.description,
        "input_ranges": spec.input_ranges,
        "cases": _case_payload(spec),
        "last_run": results,
    }
    (staging / "tests.json").write_text(json.dumps(tests, ensure_ascii=False, indent=2), encoding="utf-8")
    (staging / "README.md").write_text(
        f"# {spec.name}\n\n{_signature(spec)}\n\n{spec.description}\n",
        encoding="utf-8",
    )
    manifest = {
        "name": spec.name,
        "version": version,
        "status": "accepted",
        "return_type": spec.return_type,
        "params": [[name, typ] for name, typ in spec.params],
        "description": spec.description,
        "input_ranges": spec.input_ranges,
        "signature": _signature(spec),
        "cases": _case_payload(spec),
        "platform": platform.machine(),
        "system": platform.system(),
        "code_sha256": hashlib.sha256(code.encode("utf-8")).hexdigest(),
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (staging / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    if binary is not None and binary.is_file():
        target = staging / "harness"
        shutil.copy2(binary, target)
        target.chmod(0o755)
    _publish_tree(staging, dest)
    return dest


def _run_tool_binary(binary: Path, args: list[Any]) -> Any:
    if not isolation_available():
        raise RuntimeError("isolation_unavailable")
    proc = run_isolated(
        [str(binary), *[str(a) for a in args], "0"],
        cwd=binary.parent,
        rw_paths=[binary.parent],
        timeout=10,
        cpu_seconds=2,
        address_space=256 << 20,
        file_size=1 << 20,
        no_fork=True,
    )
    if proc.isolation_error:
        raise RuntimeError(proc.isolation_error)
    if proc.timed_out:
        raise RuntimeError("tool_timeout")
    try:
        payload = json.loads(proc.stdout.strip().splitlines()[-1])
        return payload.get("got")
    except Exception as exc:
        raise RuntimeError(proc.stderr or proc.stdout or str(exc)) from exc


def _subprocess_tool_handler(spec: FunctionSpec, dest: Path):
    def _handler(**kwargs: Any) -> Any:
        args = [kwargs[name] for name, _typ in spec.params]
        # 已验收二进制仍在沙箱子进程里跑，不加载进服务进程。
        binary = dest / "harness"
        if not binary.exists():
            ok, err = _compile(dest, spec, (dest / "impl.cpp").read_text(encoding="utf-8"))
            if not ok:
                raise RuntimeError(f"accepted tool missing binary: {err}")
        return _run_tool_binary(binary, args)

    return _handler


def register_accepted_tool(spec: FunctionSpec, dest: Path) -> None:
    params = {name: {"type": typ, "required": True} for name, typ in spec.params}
    register_tool(
        ToolSpec(
            name=spec.name,
            description=spec.description,
            handler=_subprocess_tool_handler(spec, dest),
            parameters=params,
            side_effects=False,
            present_directly=True,
        )
    )


def _remember_repair(
    spec: FunctionSpec,
    code: str,
    repairs: int,
    last_failure: dict[str, Any] | None,
    results: list[dict[str, Any]],
) -> None:
    if repairs <= 0:
        return
    failed = []
    prior_code = ""
    if isinstance(last_failure, dict):
        failed = list(last_failure.get("failed") or [])
        prior_code = str(last_failure.get("code") or "")
    try:
        from .learning import record_improvement, record_verified_sample

        record_verified_sample(
            kind="function_fix",
            task_type="function_repair",
            task_family=f"function:{spec.name}",
            inputs={
                "signature": _signature(spec),
                "description": spec.description,
                "cases": _case_payload(spec),
            },
            model_output=prior_code,
            target_output=code,
            verification_basis="independent_cases_passed",
            verified_by="independent_cases_passed",
            payload={
                "failing_counterexamples": failed,
                "post_repair_results": results,
                "repairs": repairs,
            },
        )
        record_improvement("function_fix", detail=f"{spec.name} repairs={repairs}")
        log_event(TOOL_REPAIRED, name=spec.name, repairs=repairs)
    except Exception:
        return


def generate_function(
    spec: FunctionSpec,
    *,
    work_dir: Path | None = None,
    register: bool = True,
) -> CodegenResult:
    if not isolation_available():
        return CodegenResult(
            status="failed",
            name=spec.name,
            reason="isolation_unavailable",
        )
    work = Path(work_dir) if work_dir else state_dir() / "codegen_work" / spec.name
    work.mkdir(parents=True, exist_ok=True)
    repairs = 0
    code = ""
    history: list[str] = []
    last_failure: dict[str, Any] | None = None
    budget = max_repairs()

    try:
        raw = _ask_pocket(spec)
        code = _extract_code(raw)
    except Exception as exc:
        return CodegenResult(status="failed", name=spec.name, reason=f"pocket_codegen_failed:{exc}")

    while True:
        history.append("attempt")
        ok, diag = _compile(work, spec, code)
        if not ok:
            last_failure = {"phase": "compile", "diagnostics": diag, "code": code}
            if diag == "isolation_unavailable" or str(diag).startswith("isolation_unavailable"):
                return CodegenResult(
                    status="failed",
                    name=spec.name,
                    code=code,
                    reason="isolation_unavailable",
                    repairs=repairs,
                    last_failure=last_failure,
                    history=history,
                )
            if repairs >= budget:
                return CodegenResult(
                    status="failed",
                    name=spec.name,
                    code=code,
                    reason="compile_failed_exhausted",
                    repairs=repairs,
                    last_failure=last_failure,
                    history=history,
                )
            note = (
                f"编译失败。函数需求：{_signature(spec)} / {spec.description}\n"
                f"候选代码：\n{code}\n编译器诊断：\n{diag}\n"
            )
            fixed, skip = _ask_cloud_fix(spec, code, note)
            if skip.startswith("skipped_no_cloud"):
                return CodegenResult(
                    status="skipped_no_cloud",
                    name=spec.name,
                    code=code,
                    reason=skip,
                    repairs=repairs,
                    last_failure=last_failure,
                    history=history,
                )
            if not fixed:
                return CodegenResult(
                    status="failed",
                    name=spec.name,
                    code=code,
                    reason=skip or "cloud_fix_failed",
                    repairs=repairs,
                    last_failure=last_failure,
                    history=history,
                )
            code = fixed
            repairs += 1
            continue

        results = [_run_case(work / "harness", spec, case) for case in spec.cases]
        failed = [item for item in results if not item.get("ok")]
        if not failed:
            dest = _write_accepted(spec, code, results, binary=work / "harness")
            if register:
                register_accepted_tool(spec, dest)
            _remember_repair(spec, code, repairs, last_failure, results)
            return CodegenResult(
                status="accepted",
                name=spec.name,
                code=code,
                repairs=repairs,
                accepted_dir=str(dest),
                history=history,
            )

        last_failure = {
            "phase": "logic",
            "failed": failed,
            "code": code,
        }
        if repairs >= budget:
            return CodegenResult(
                status="failed",
                name=spec.name,
                code=code,
                reason="logic_failed_exhausted",
                repairs=repairs,
                last_failure=last_failure,
                history=history,
            )
        bits = []
        for item in failed:
            bits.append(
                f"输入 {item['args']}，预期 {item['expected']}，实际 {item.get('got')}（{item.get('kind')}）"
            )
        note = "逻辑错误，测试未通过（含反例/边界）：\n" + "\n".join(bits)
        fixed, skip = _ask_cloud_fix(spec, code, note)
        if skip.startswith("skipped_no_cloud"):
            return CodegenResult(
                status="skipped_no_cloud",
                name=spec.name,
                code=code,
                reason=skip,
                repairs=repairs,
                last_failure=last_failure,
                history=history,
            )
        if not fixed:
            return CodegenResult(
                status="failed",
                name=spec.name,
                code=code,
                reason=skip or "cloud_fix_failed",
                repairs=repairs,
                last_failure=last_failure,
                history=history,
            )
        code = fixed
        repairs += 1


def spec_from_manifest(manifest: dict[str, Any]) -> FunctionSpec:
    cases = [
        FnCase(
            args=list(item.get("args") or []),
            expected=item.get("expected"),
            kind=str(item.get("kind") or "normal"),
            id=str(item.get("id") or ""),
        )
        for item in manifest.get("cases") or []
    ]
    params = [(str(name), str(typ)) for name, typ in manifest.get("params") or []]
    return FunctionSpec(
        name=str(manifest.get("name") or ""),
        return_type=str(manifest.get("return_type") or "double"),
        params=params,
        description=str(manifest.get("description") or ""),
        cases=cases,
        input_ranges=dict(manifest.get("input_ranges") or {}),
    )


def _restore_interrupted_publish(root: Path) -> None:
    if not root.is_dir():
        return
    for entry in list(root.iterdir()):
        if not entry.is_dir() or not entry.name.endswith(".replaced"):
            continue
        tool = entry.name[1 : -len(".replaced")]
        live = root / tool
        manifest = live / "manifest.json"
        if not manifest.is_file():
            if live.exists():
                shutil.rmtree(live, ignore_errors=True)
            entry.rename(live)


def _ensure_binary(dest: Path, spec: FunctionSpec, manifest: dict[str, Any]) -> bool:
    binary = dest / "harness"
    same_platform = binary.is_file() and manifest.get("platform") == platform.machine()
    if same_platform:
        return True
    source = dest / "impl.cpp"
    if not source.is_file() or not isolation_available():
        return False
    staging = dest.parent / f".{dest.name}.rebuild"
    if staging.exists():
        shutil.rmtree(staging)
    shutil.copytree(dest, staging, ignore=shutil.ignore_patterns("harness", "harness.prev"))
    ok, _err = _compile(staging, spec, source.read_text(encoding="utf-8"))
    rebuilt = staging / "harness"
    if not ok or not rebuilt.is_file():
        shutil.rmtree(staging, ignore_errors=True)
        return same_platform
    if binary.exists():
        previous = dest / "harness.prev"
        if previous.exists():
            previous.unlink()
        binary.rename(previous)
    shutil.move(str(rebuilt), str(binary))
    binary.chmod(0o755)
    manifest["platform"] = platform.machine()
    manifest["system"] = platform.system()
    (dest / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    shutil.rmtree(staging, ignore_errors=True)
    previous = dest / "harness.prev"
    if previous.exists():
        previous.unlink()
    return True


def recover_accepted_tools(root: Path | None = None) -> list[str]:
    """重启后重新登记已验收工具。失败或不完整版本不覆盖仍能用的版本。"""
    base = Path(root) if root is not None else generated_tools_dir()
    _restore_interrupted_publish(base)
    loaded: list[str] = []
    if not base.is_dir():
        return loaded
    for dest in sorted(base.iterdir()):
        if not dest.is_dir() or dest.name.startswith("."):
            continue
        manifest_path = dest / "manifest.json"
        if not manifest_path.is_file():
            continue
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if manifest.get("status") != "accepted":
            continue
        spec = spec_from_manifest(manifest)
        if not spec.name:
            continue
        if not _ensure_binary(dest, spec, manifest):
            continue
        register_accepted_tool(spec, dest)
        loaded.append(spec.name)
    return loaded
