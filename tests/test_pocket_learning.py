from __future__ import annotations

from geothink_phase1.pocket.learning import (
    claim_capability_improved,
    export_samples,
    prompt_examples,
    record_improvement,
    record_verified_sample,
)


def test_verified_sample_redacts_secrets_and_export(tmp_path):
    samples = tmp_path / "samples.jsonl"
    improvements = tmp_path / "improvements.jsonl"
    record_verified_sample(
        kind="tool_error",
        payload={
            "user": "计算 1+1",
            "tools": ["evaluate_expression"],
            "pocket_choice": "call_tool",
            "result": "2",
            "note": "Bearer sk-secret and DEEPSEEK_API_KEY=abc",
        },
        verified_by="test",
        path=samples,
    )
    record_improvement("function_fix", detail="mul_plus 反例修复", path=improvements)
    record_improvement("added_example", detail="增加 0 乘边界", path=improvements)
    text = samples.read_text(encoding="utf-8")
    assert "sk-secret" not in text
    assert "DEEPSEEK_API_KEY=abc" not in text
    assert "[REDACTED]" in text
    dest = tmp_path / "export.jsonl"
    export_samples(dest, source=samples)
    assert dest.exists()
    examples = prompt_examples("tool_error", source=samples)
    assert examples and examples[0]["kind"] == "tool_error"


def test_do_not_claim_improvement_without_held_out_evidence():
    assert claim_capability_improved(None) is False
    assert claim_capability_improved({"held_out": False, "before": 0.4, "after": 0.9}) is False
    assert claim_capability_improved({"held_out": True, "before": 0.4, "after": 0.9}) is True
