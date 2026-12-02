from __future__ import annotations

from pathlib import Path

from geothink_phase1.generate import set_generate_override
from geothink_phase1.pocket.codegen import FunctionSpec, FnCase, generate_function
from geothink_phase1.pocket.decide import set_pocket_override
from geothink_phase1.pocket.tools import find_tool


def test_candidate_is_not_loaded_into_pytest_process(tmp_path, monkeypatch):
    """候选实现只在隔离子进程编译运行；pytest 进程不应因此出现该符号。"""
    set_pocket_override(
        lambda user, ctx: '{"code":"double mul_plus(double a, double b){ return a + b; }"}'
    )

    def _fix(role, messages, ver):
        return {
            "ok": True,
            "content": '{"code":"double mul_plus(double a, double b){ return a * b; }"}',
            "error": None,
            "model": "sim",
            "prompt_version": ver,
            "elapsed_ms": 1,
        }

    set_generate_override(_fix)
    spec = FunctionSpec(
        name="mul_plus",
        return_type="double",
        params=[("a", "double"), ("b", "double")],
        description="返回乘积",
        cases=[
            FnCase(args=[2.0, 3.0], expected=6.0, kind="normal"),
            FnCase(args=[3.0, 3.0], expected=9.0, kind="counter"),
            FnCase(args=[0.0, 4.0], expected=0.0, kind="edge"),
        ],
    )
    result = generate_function(spec, work_dir=tmp_path / "work")
    assert result.status == "accepted"
    assert result.repairs >= 1
    assert result.last_failure is None or result.status == "accepted"
    # 主进程没有把候选扩展模块 import 进来
    import sys

    assert not any("mul_plus" in (name or "") and "pocket_work" in (name or "") for name in sys.modules)
    tool = find_tool("mul_plus")
    assert tool is not None
    assert tool.handler(a=2.0, b=5.0) == 10.0


def test_compile_failure_skips_cloud_fix_without_key(tmp_path, monkeypatch):
    set_pocket_override(lambda user, ctx: '{"code":"not valid c++ {{{"}')
    set_generate_override(None)
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.delenv("XAI_API_KEY", raising=False)
    spec = FunctionSpec(
        name="broken_fn",
        return_type="double",
        params=[("a", "double")],
        description="占位",
        cases=[FnCase(args=[1.0], expected=1.0, kind="normal")],
    )
    result = generate_function(spec, work_dir=tmp_path / "broken")
    assert result.status == "skipped_no_cloud"
    assert "密钥" in result.reason or "skipped_no_cloud" in result.reason
