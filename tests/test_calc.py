from __future__ import annotations

from geothink_phase1.calc_tool import evaluate_expression, run_calculations


def test_area_formula_is_30():
    assert evaluate_expression("175*6/35") == 30
    assert evaluate_expression("175 × 6／35") == 30


def test_run_calculations_reports_failure():
    results, elapsed = run_calculations(["1+1", "1/0"])
    assert results[0]["ok"] is True and results[0]["结果"] == 2
    assert results[1]["ok"] is False
    assert elapsed >= 0
