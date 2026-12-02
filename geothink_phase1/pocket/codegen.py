"""独立流程：让 Pocket 起草可复用 C++ 纯函数，在隔离进程编译与测试。

候选代码不得加载进 TutorSession 或主 pytest 进程。
通过后写入 generated_tools/ 并注册为子进程调用的工具。
"""

from __future__ import annotations

import json
import os
import subprocess
import textwrap
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from geothink_phase1.config import PROMPT_VERSION
from geothink_phase1.generate import generate
from geothink_phase1.parse import extract_json_object

from .decide import pocket_override
from .settings import PROJECT_DIR, max_repairs
from .tools import ToolSpec, register_tool
from .usage import UsageEvent, estimate_tokens, record

WORKDIR = PROJECT_DIR / "pocket_work"
ACCEPTED_DIR = PROJECT_DIR / "generated_tools"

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
    work.mkdir(parents=True, exist_ok=True)
    impl = work / "impl.cpp"
    harness = work / "harness.cpp"
    binary = work / "harness"
    impl.write_text(code + "\n", encoding="utf-8")
    harness.write_text(_harness_source(spec), encoding="utf-8")
    cmd = ["g++", "-std=c++17", "-O0", "-pipe", "-o", str(binary), str(impl), str(harness)]
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(work),
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, f"compile_invoke_error:{exc}"
    if proc.returncode != 0 or not binary.exists():
        return False, (proc.stderr or proc.stdout or "compile_failed")[:4000]
    return True, ""


def _run_case(binary: Path, spec: FunctionSpec, case: FnCase) -> dict[str, Any]:
    args = [str(binary), *[str(a) for a in case.args], str(case.expected)]
    try:
        proc = subprocess.run(
            args,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {
            "ok": False,
            "error": str(exc),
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


def _write_accepted(spec: FunctionSpec, code: str, results: list[dict[str, Any]]) -> Path:
    dest = ACCEPTED_DIR / spec.name
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "impl.cpp").write_text(code + "\n", encoding="utf-8")
    tests = {
        "name": spec.name,
        "signature": _signature(spec),
        "description": spec.description,
        "cases": [
            {"args": c.args, "expected": c.expected, "kind": c.kind, "id": c.id}
            for c in spec.cases
        ],
        "last_run": results,
    }
    (dest / "tests.json").write_text(json.dumps(tests, ensure_ascii=False, indent=2), encoding="utf-8")
    (dest / "README.md").write_text(
        f"# {spec.name}\n\n{_signature(spec)}\n\n{spec.description}\n",
        encoding="utf-8",
    )
    return dest


def _subprocess_tool_handler(spec: FunctionSpec, dest: Path):
    def _handler(**kwargs: Any) -> Any:
        args = [kwargs[name] for name, _typ in spec.params]
        # 用已验收的二进制在子进程中运行，仍不把候选加载进主进程。
        binary = dest / "harness"
        if not binary.exists():
            # 复用最后一次工作副本：若仅保存了源码，则临时编译到 dest（仍在子进程的 g++ 中）
            work = dest
            ok, err = _compile(work, spec, (dest / "impl.cpp").read_text(encoding="utf-8"))
            if not ok:
                raise RuntimeError(f"accepted tool missing binary: {err}")
        # expected 占位：用 0 跑出来再返回 got
        dummy = 0
        proc = subprocess.run(
            [str(binary), *[str(a) for a in args], str(dummy)],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        try:
            payload = json.loads(proc.stdout.strip().splitlines()[-1])
            return payload.get("got")
        except Exception as exc:
            raise RuntimeError(proc.stderr or str(exc)) from exc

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


def generate_function(spec: FunctionSpec, *, work_dir: Path | None = None) -> CodegenResult:
    work = Path(work_dir) if work_dir else WORKDIR / spec.name
    if work.exists() and work.is_dir():
        # 隔离：每次使用独立子目录，避免污染
        pass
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
            dest = _write_accepted(spec, code, results)
            # 把通过的 harness 一并拷过去，供子进程调用
            try:
                binary = work / "harness"
                if binary.exists():
                    target = dest / "harness"
                    target.write_bytes(binary.read_bytes())
                    target.chmod(0o755)
            except OSError:
                pass
            register_accepted_tool(spec, dest)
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
