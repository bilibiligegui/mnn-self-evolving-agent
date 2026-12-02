from __future__ import annotations

from geothink_phase1.pocket.benefits import run_abc_comparison


def test_abc_simulated_comparison_covers_required_scenarios():
    report = run_abc_comparison()
    assert report["mode"] == "模拟测试"
    assert report["real_model"] is False
    rows = {row["config"]: row for row in report["rows"]}
    assert set(rows) == {"A", "B", "C"}
    required = {
        "local_tool_success",
        "clarify_missing_args",
        "invalid_output_fallback",
        "correction_survives_compression",
        "codegen_logic_error_repaired",
    }
    for cfg, row in rows.items():
        ids = {t["id"] for t in row["tasks"]}
        assert ids == required
        assert row["success_ratio"] == 1.0, (cfg, row["tasks"])
        assert row["cache_hit_tokens"] == "未测"
        assert row["cache_miss_tokens"] == "未测"
        assert row["token_source"].startswith("模拟估计")
    # B/C 应能本地完成工具调用且该任务不走云端
    b_tool = next(t for t in rows["B"]["tasks"] if t["id"] == "local_tool_success")
    c_tool = next(t for t in rows["C"]["tasks"] if t["id"] == "local_tool_success")
    a_tool = next(t for t in rows["A"]["tasks"] if t["id"] == "local_tool_success")
    assert a_tool["local_without_cloud"] is False and a_tool["cloud_calls"] >= 1
    assert b_tool["local_without_cloud"] is True and b_tool["cloud_calls"] == 0
    assert c_tool["local_without_cloud"] is True and c_tool["cloud_calls"] == 0
    # 无效输出在 B/C 上回退云端
    b_fb = next(t for t in rows["B"]["tasks"] if t["id"] == "invalid_output_fallback")
    assert b_fb["cloud_calls"] >= 1
    blob = str(report)
    assert "小模型能力提高" not in blob
    assert report.get("capability_improved") is not True
