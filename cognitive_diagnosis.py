"""单独的 DINA 基线：在技能组合上做贝叶斯更新。

供混合入口的 DINA 一路复用，也可单独对照。不调用 generate() 或任何 LLM。
"""

from __future__ import annotations

from itertools import product
from typing import Any, Iterable


DEFAULT_S = 0.10
DEFAULT_G = 0.20


def skill_profiles(n: int) -> list[tuple[int, ...]]:
    return list(product((0, 1), repeat=n))


def item_q_vector(item: dict[str, Any], skills: list[str]) -> list[int]:
    if "q" in item:
        q = item["q"]
        if isinstance(q, dict):
            return [int(q.get(skill, q.get(skill.split("_", 1)[0], 0))) for skill in skills]
        return [int(v) for v in q]
    if "Q" in item:
        q = item["Q"]
        if isinstance(q, dict):
            return [int(q.get(skill, 0)) for skill in skills]
        return [int(v) for v in q]
    return [0] * len(skills)


def item_slip_guess(item: dict[str, Any]) -> tuple[float, float]:
    s = float(item.get("s", item.get("slip", DEFAULT_S)))
    g = float(item.get("g", item.get("guess", DEFAULT_G)))
    return s, g


def find_item(items: list[dict[str, Any]], answer: dict[str, Any]) -> dict[str, Any]:
    item_id = answer.get("item_id") or answer.get("item") or answer.get("评分点")
    if isinstance(item_id, dict):
        return item_id
    for item in items:
        if item.get("id") == item_id or item.get("item_id") == item_id or item.get("label") == item_id:
            return item
    raise KeyError(f"找不到评分点：{item_id!r}")


def dina_success_prob(profile: tuple[int, ...], q: Iterable[int], s: float, g: float) -> float:
    """所需技能全部掌握时成功率为 1-s，否则为 g。"""
    required = [i for i, flag in enumerate(q) if flag]
    if required and all(profile[i] == 1 for i in required):
        return 1.0 - s
    if not required:
        return 1.0 - s
    return g


def update_dina(
    skills: list[str],
    items: list[dict[str, Any]],
    answers: list[dict[str, Any]],
    prior: dict[tuple[int, ...], float] | None = None,
) -> dict[tuple[int, ...], float]:
    profiles = skill_profiles(len(skills))
    if prior is None:
        weights = {profile: 1.0 / len(profiles) for profile in profiles}
    else:
        weights = dict(prior)
    for answer in answers:
        item = find_item(items, answer)
        q = item_q_vector(item, skills)
        s, g = item_slip_guess(item)
        correct = bool(answer.get("correct", answer.get("is_correct", True)))
        updated: dict[tuple[int, ...], float] = {}
        for profile, weight in weights.items():
            p_correct = dina_success_prob(profile, q, s, g)
            updated[profile] = weight * (p_correct if correct else (1.0 - p_correct))
        total = sum(updated.values())
        if total <= 0:
            weights = {profile: 1.0 / len(profiles) for profile in profiles}
        else:
            weights = {profile: value / total for profile, value in updated.items()}
    return weights


def skill_estimates_from_weights(
    skills: list[str],
    weights: dict[tuple[int, ...], float],
) -> dict[str, float]:
    estimates: dict[str, float] = {}
    for index, skill in enumerate(skills):
        estimates[skill] = sum(weight for profile, weight in weights.items() if profile[index] == 1)
    return estimates


def predict_dina(
    weights: dict[tuple[int, ...], float],
    item: dict[str, Any],
    skills: list[str],
) -> float:
    q = item_q_vector(item, skills)
    s, g = item_slip_guess(item)
    return sum(weight * dina_success_prob(profile, q, s, g) for profile, weight in weights.items())


def diagnose_dina(
    skills: list[str],
    items: list[dict[str, Any]],
    answers: list[dict[str, Any]],
    target: str | None = None,
) -> dict[str, Any]:
    """DINA 单路对照：返回各技能掌握概率，以及目标题的答对概率（若给定 target）。"""
    weights = update_dina(skills, items, answers)
    estimates = skill_estimates_from_weights(skills, weights)
    target_prob = None
    if target:
        item = find_item(items, {"item_id": target})
        target_prob = predict_dina(weights, item, skills)
    return {
        "skill_estimates": estimates,
        "profile_weights": weights,
        "target_prediction": target_prob,
    }
