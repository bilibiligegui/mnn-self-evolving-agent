"""可扩展的混合诊断入口。

起步组合：DINA + A-CDM，第一阶段等权。diagnose() 可注册多路，按非负权重混合，
输出 mixed_prediction、各路 model_predictions、技能估计和独立证据数。键名和路数不写死。
等权只是起点。学权重（尚未实现）必须只在验证集上估计非负权重、必要时再校准，测试集只评一次，
不允许只传一路权重，也不得用测试集调权。禁止在本模块调用 generate() 或任何 LLM。

加路顺序与条件、对照评测对象和「怎样才算明显更好」的标准，一律以
/workspace/geothink-cdm-inventory/GeoThink-CDM清单与草案评审.md 第 3 节原文为准
（特别是 3.1 加路顺序与条件、3.2 对照评测），不要自撰另一套。每一路默认先当对照，
通过后再进入混合器。合成面积比示例只做机制检查，不能用来比较模型优劣或支持「明显优于」。
在按学生划分的真实或公开评测、且测试集只评一次之前，不要声称混合已经明显优于现有模型。
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from cognitive_diagnosis import (
    DEFAULT_G,
    DEFAULT_S,
    find_item,
    item_q_vector,
    item_slip_guess,
    predict_dina,
    skill_estimates_from_weights,
    skill_profiles,
    update_dina,
)

SHANGHAI = ZoneInfo("Asia/Shanghai")
DEFAULT_EVAL_LOG = Path(__file__).resolve().parent / "logs" / "diagnosis_eval.jsonl"

# 当前启用的起步组合。可通过 set_active_models / register_model 按第 3.1 节顺序再注册新路，不要写死路数。
_MODEL_REGISTRY: dict[str, Callable[..., dict[str, Any]]] = {}
_BASELINE_REGISTRY: dict[str, Callable[..., dict[str, Any]]] = {}
_ACTIVE_MODELS: list[str] = []

# ---------------------------------------------------------------------------
# 加路与对照：转录自清单第 3.1、3.2 节，不要在此另写一套加入条件。
# 来源：/workspace/geothink-cdm-inventory/GeoThink-CDM清单与草案评审.md
# ---------------------------------------------------------------------------
INVENTORY_REF = "/workspace/geothink-cdm-inventory/GeoThink-CDM清单与草案评审.md"

# 第 3.1 节：起步仍是 DINA + A-CDM 等权。每一路默认先当对照，通过后再进入混合器。
# 顺序与条件如下（完整条文以清单原文为准）。
ADDITION_ORDER_31 = [
    {
        "order": 1,
        "name": "经验正确率",
        "condition": (
            "先作为必须击败的基线；若把它以很小的非负权重加入后，留出集上的对数损失或校准改善，"
            "且不替代各路技能估计和证据数，可以进入预测混合。它不能单独承担知识点解释。"
        ),
    },
    {
        "order": 2,
        "name": "带DINA观测的合取知识追踪或保守的联合BKT",
        "condition": (
            "仅当同一技能在小单元里有多次独立练习机会。加入条件：在按时间逐题、目标作答发生前的留出预测上，"
            "对数损失低于当前混合，Brier 分数或校准不恶化，并且技能解释与直接证据的冲突不增加"
            "（例如不要把「该技能尚无独立作答」说成已经学会）。若几乎没有重复练习，学习率难以识别，加入通常无益。"
        ),
    },
    {
        "order": 3,
        "name": "2PL-IRT",
        "condition": (
            "只作为预测通道的候选，不写入给学生的知识点口头解释。加入条件：留出对数损失或校准改善。"
            "若预测变好、但出现「混合概率很高、解释却在强调某项并无证据的技能」这类不一致，"
            "则只把 2PL 用于练习排序，或仍不进入混合器。"
        ),
    },
    {
        "order": 4,
        "name": "NeuralCDM",
        "condition": (
            "仅当已有足够真实作答、接口只用目标作答发生前的预测、训练未使用测试学生或未来作答。"
            "加入条件：在留出学生上降低对数损失或改善校准。技能口头解释仍以 DINA、A-CDM 和直接证据为主。"
        ),
    },
    {
        "order": 5,
        "name": "DKT",
        "condition": (
            "同样只走预测通道，条件与 NeuralCDM 相同。它不承担技能解释；"
            "若只能提高下一题预测、却无法对齐评分点技能，不要把它的隐状态写进掌握度说明。"
        ),
    },
    {
        "order": 6,
        "name": "MS-DINA",
        "condition": (
            "仅在已经能判断或标注「实际展示的是哪一条解法」、并为不同解法写好策略 Q 行之后。"
            "加入条件：在多解法题目子集上改善预测或减少「会另一种解法却被判成未掌握」的误判。"
            "解法路由不稳定时加入，会把解法不确定和技能未掌握混在一起。"
        ),
    },
    {
        "order": 7,
        "name": "饱和G-DINA",
        "condition": (
            "优先作为单模型对照，而不是第三路默认加权。只有在题目参数估计稳定，并且把它的预测加入后"
            "留出损失仍有额外下降时才考虑。样本不足或参数顶死时等权加入，预期会把噪声平均进去。"
        ),
    },
    {
        "order": 8,
        "name": "DINO",
        "condition": (
            "默认不加。仅当某些评分点确实是「知其一即可」，或在这类题目子集上加入后损失下降。"
            "把它默认加到必须同时成立的几何分步题上，会在部分掌握时高估成功率。"
        ),
    },
]

# 第 3.1 节：即使目标是「能提高效果的路尽量多」，这些也不应加入混合器。
DO_NOT_ADD_TO_MIXER = [
    "未通过留出检验的任何一路",
    "用了测试学生、未来作答或目标题本身信息的神经模型",
    "参数不稳的饱和 G-DINA 的等权混合",
    "把 DINO 当作合取步骤的默认路",
    "已提示、复述老师答案或整题分与分步分双计的作答",
    "把不可解释的隐状态直接写成某项技能掌握度",
]

# 第 3.2 节对照对象：分项与等权混合现已计算；下列名称只作占位，本阶段不实现算法、不下载公开数据。
COMPONENT_SLOTS_32 = ("单独DINA", "单独A-CDM")
EQUAL_WEIGHT_MIXTURE_SLOT = "等权混合"
LEARNED_WEIGHT_MIXTURE_SLOT = "学习权重混合"  # 仅在验证集上学非负权重、必要时再校准，测试集只评一次；尚未实现

BASELINE_SLOTS_32 = (
    "经验正确率_题目边缘正确率",
    "经验正确率_技能相关历史正确率",
    "DINO",
    "饱和G-DINA",
    "2PL-IRT",
    "标准单技能BKT",
    "合取知识追踪或联合BKT",
    "MS-DINA",
    "NeuralCDM",
    "DKT",
)
# 没有时间顺序或没有足够序列长度的数据上，这些基线只标明「不适用」，不要硬跑出一个不可解释的分数。
SEQUENCE_REQUIRED_BASELINES_32 = {
    "标准单技能BKT",
    "合取知识追踪或联合BKT",
    "DKT",
}

AREA_SKILLS = ["K1_分段比转整边比", "K2_同高面积比等于底边比"]
AREA_ITEMS = [
    {
        "id": "I1_AD_AB",
        "label": "已知 AD:DB 为 2:3，写出 AD/AB",
        "q": [1, 0],
        "s": DEFAULT_S,
        "g": DEFAULT_G,
    },
    {
        "id": "I2_ADC_ABC_height",
        "label": "已给 AD/AB，说明为什么 △ADC 和 △ABC 的面积比等于它",
        "q": [0, 1],
        "s": DEFAULT_S,
        "g": DEFAULT_G,
    },
    {
        "id": "I3_transfer",
        "label": "在另一道题中从分段比推得同高两三角形面积比，并说明理由",
        "q": [1, 1],
        "s": DEFAULT_S,
        "g": DEFAULT_G,
    },
]


def register_model(name: str, fn: Callable[..., dict[str, Any]], *, activate: bool = True) -> None:
    """注册一路可解释诊断模型。fn(skills, items, answers, target) -> {prediction, skill_estimates?}。"""
    _MODEL_REGISTRY[name] = fn
    if activate and name not in _ACTIVE_MODELS:
        _ACTIVE_MODELS.append(name)


def register_baseline(name: str, fn: Callable[..., dict[str, Any]]) -> None:
    """注册对照基线的实现（不进入默认混合，只参加对照评测）。

    预留名称见 BASELINE_SLOTS_32（清单第 3.2 节）。本阶段不实现这些算法；
    以后按 3.1 先当对照，通过留出检验再考虑进入混合器。
    """
    _BASELINE_REGISTRY[name] = fn


def list_reserved_baseline_slots() -> list[str]:
    return list(BASELINE_SLOTS_32)


def reserved_eval_placeholders(*, has_enough_sequence: bool = False, allow_model_comparison: bool = False) -> dict[str, Any]:
    """整理第 3.2 节基线与学权重混合的占位状态，不调用未实现的算法。"""
    slots: dict[str, Any] = {}
    for name in BASELINE_SLOTS_32:
        if name in SEQUENCE_REQUIRED_BASELINES_32 and not has_enough_sequence:
            slots[name] = {
                "status": "不适用",
                "implemented": False,
                "reason": "没有时间顺序或没有足够序列长度的、按学生划分的评测数据，按清单第 3.2 节标明不适用，不硬跑分数。",
            }
        elif not allow_model_comparison:
            slots[name] = {
                "status": "reserved",
                "implemented": name in _BASELINE_REGISTRY,
                "reason": "合成数据或当前评测只做机制检查/入口打通，不能用来比较模型优劣；算法尚未实现。",
            }
        else:
            slots[name] = {
                "status": "registered" if name in _BASELINE_REGISTRY else "reserved",
                "implemented": name in _BASELINE_REGISTRY,
            }
    return {
        "inventory_ref": INVENTORY_REF,
        "addition_order_section": "3.1",
        "evaluation_section": "3.2",
        "components": list(COMPONENT_SLOTS_32),
        "equal_weight_mixture": {"name": EQUAL_WEIGHT_MIXTURE_SLOT, "implemented": True},
        "learned_weight_mixture": {
            "name": LEARNED_WEIGHT_MIXTURE_SLOT,
            "implemented": False,
            "status": "reserved_not_implemented",
            "rule": "仅在验证集上学习非负权重、必要时再校准，测试集只评一次；学生很少时以等权混合为正式结果。",
        },
        "baseline_slots": slots,
        "do_not_add_to_mixer": list(DO_NOT_ADD_TO_MIXER),
        "primary_metrics": ["log_loss", "brier"],
        "also_record": ["ece"],
        "auc_not_used_alone": True,
        "synthetic_not_for_ranking": not allow_model_comparison,
        "superiority_claim": False,
    }


def set_active_models(names: list[str]) -> None:
    missing = [name for name in names if name not in _MODEL_REGISTRY]
    if missing:
        raise KeyError(f"尚未注册的模型：{missing}")
    if len(names) < 2:
        raise ValueError("混合诊断至少启用两路模型，不允许只激活一路")
    _ACTIVE_MODELS.clear()
    _ACTIVE_MODELS.extend(names)


def list_registered_models() -> list[str]:
    return list(_MODEL_REGISTRY.keys())


def list_active_models() -> list[str]:
    return list(_ACTIVE_MODELS)


def acdm_success_prob(
    profile: tuple[int, ...],
    q: list[int],
    s: float,
    g: float,
    shares: list[float] | None = None,
) -> float:
    """A-CDM：每项已掌握的所需技能分别增加成功率，默认份额相等。"""
    required = [i for i, flag in enumerate(q) if flag]
    if not required:
        return 1.0 - s
    if shares is None:
        shares = [1.0 / len(required)] * len(required)
    mastered_share = 0.0
    for req_index, skill_index in enumerate(required):
        if profile[skill_index] == 1:
            mastered_share += shares[req_index]
    mastered_share = min(1.0, max(0.0, mastered_share))
    return g + (1.0 - s - g) * mastered_share


def _item_shares(item: dict[str, Any], q: list[int]) -> list[float] | None:
    raw = item.get("shares") or item.get("acdm_shares")
    required = [i for i, flag in enumerate(q) if flag]
    if not raw or not required:
        return None
    if isinstance(raw, dict):
        return None
    values = [float(v) for v in raw]
    if len(values) != len(required):
        return None
    total = sum(values)
    if total <= 0:
        return None
    return [v / total for v in values]


def update_acdm(
    skills: list[str],
    items: list[dict[str, Any]],
    answers: list[dict[str, Any]],
) -> dict[tuple[int, ...], float]:
    profiles = skill_profiles(len(skills))
    weights = {profile: 1.0 / len(profiles) for profile in profiles}
    for answer in answers:
        item = find_item(items, answer)
        q = item_q_vector(item, skills)
        s, g = item_slip_guess(item)
        shares = _item_shares(item, q)
        correct = bool(answer.get("correct", answer.get("is_correct", True)))
        updated: dict[tuple[int, ...], float] = {}
        for profile, weight in weights.items():
            p_correct = acdm_success_prob(profile, q, s, g, shares)
            updated[profile] = weight * (p_correct if correct else (1.0 - p_correct))
        total = sum(updated.values())
        if total <= 0:
            weights = {profile: 1.0 / len(profiles) for profile in profiles}
        else:
            weights = {profile: value / total for profile, value in updated.items()}
    return weights


def predict_acdm(
    weights: dict[tuple[int, ...], float],
    item: dict[str, Any],
    skills: list[str],
) -> float:
    q = item_q_vector(item, skills)
    s, g = item_slip_guess(item)
    shares = _item_shares(item, q)
    return sum(weight * acdm_success_prob(profile, q, s, g, shares) for profile, weight in weights.items())


def _run_dina(skills, items, answers, target) -> dict[str, Any]:
    weights = update_dina(skills, items, answers)
    prediction = None
    if target:
        prediction = predict_dina(weights, find_item(items, {"item_id": target}), skills)
    return {
        "prediction": prediction,
        "skill_estimates": skill_estimates_from_weights(skills, weights),
    }


def _run_acdm(skills, items, answers, target) -> dict[str, Any]:
    weights = update_acdm(skills, items, answers)
    prediction = None
    if target:
        prediction = predict_acdm(weights, find_item(items, {"item_id": target}), skills)
    return {
        "prediction": prediction,
        "skill_estimates": skill_estimates_from_weights(skills, weights),
    }


register_model("DINA", _run_dina, activate=True)
register_model("A-CDM", _run_acdm, activate=True)


def evidence_counts(
    skills: list[str],
    items: list[dict[str, Any]],
    answers: list[dict[str, Any]],
) -> dict[str, int]:
    counts = {skill: 0 for skill in skills}
    for answer in answers:
        item = find_item(items, answer)
        q = item_q_vector(item, skills)
        for index, skill in enumerate(skills):
            if q[index]:
                counts[skill] += 1
    return counts


def _normalize_weights(names: list[str], weights: list[float] | None) -> list[float]:
    if len(names) < 2:
        raise ValueError("混合诊断至少需要两路模型，不允许只传一路")
    if weights is None:
        return [1.0] * len(names)
    values = [max(0.0, float(v)) for v in weights]
    if len(values) < 2:
        raise ValueError("weights 不允许只传一路；至少需要两个非负权重")
    if len(values) < len(names):
        values.extend([0.0] * (len(names) - len(values)))
    values = values[: len(names)]
    nonzero = sum(1 for v in values if v > 0)
    if nonzero < 2:
        raise ValueError("weights 必须让至少两路模型获得正权重，不允许实际只混合一路")
    total = sum(values)
    if total <= 0:
        raise ValueError("weights 的和必须为正")
    return values


def diagnose_python(
    skills: list[str],
    items: list[dict[str, Any]],
    answers: list[dict[str, Any]],
    target: str,
    weights: list[float] | None = None,
    external_predictions: dict[str, float] | None = None,
) -> dict:
    """树内 Python 参考实现。仅在 GEOTHINK_NATIVE=0 时由 diagnose() 回退调用。"""
    active = list(_ACTIVE_MODELS)
    if len(active) < 2:
        raise RuntimeError("混合诊断尚未启用至少两路模型")

    per_model: dict[str, dict[str, Any]] = {}
    model_predictions: dict[str, float] = {}
    for name in active:
        result = _MODEL_REGISTRY[name](skills, items, answers, target)
        per_model[name] = result
        if target and result.get("prediction") is not None:
            model_predictions[name] = float(result["prediction"])

    if external_predictions:
        for name, value in external_predictions.items():
            if value is None:
                continue
            model_predictions[str(name)] = float(value)

    mixed: float | None = None
    if target:
        if len(model_predictions) < 2:
            raise RuntimeError("目标题上可用的分项预测少于两路，无法混合")
        names = list(model_predictions.keys())
        mix_weights = _normalize_weights(names, weights)
        total = sum(mix_weights)
        mixed = sum(mix_weights[i] * model_predictions[names[i]] for i in range(len(names))) / total

    if "DINA" in per_model and per_model["DINA"].get("skill_estimates"):
        estimates = per_model["DINA"]["skill_estimates"]
    else:
        # 无 DINA 时对已启用模型的技能估计做等权平均，仍不把单路预测当作混合答对概率
        estimate_maps = [m["skill_estimates"] for m in per_model.values() if m.get("skill_estimates")]
        estimates = {skill: 0.0 for skill in skills}
        if estimate_maps:
            for skill in skills:
                estimates[skill] = sum(m.get(skill, 0.0) for m in estimate_maps) / len(estimate_maps)

    return {
        "mixed_prediction": mixed,
        "model_predictions": model_predictions,
        "skill_estimates": estimates,
        "evidence_counts": evidence_counts(skills, items, answers),
    }


def diagnose(
    skills: list[str],
    items: list[dict[str, Any]],
    answers: list[dict[str, Any]],
    target: str,
    weights: list[float] | None = None,
    external_predictions: dict[str, float] | None = None,
) -> dict:
    """在普通 Python 中完成统计推断，禁止在此函数内调用 generate() 或任何 LLM API。

    起步组合为 DINA + A-CDM 等权混合，可通过 register_model 扩展。
    mixed_prediction 必须是至少两路预测的加权平均，不得把单路预测直接当作混合结果。
    skill_estimates 在 DINA 已启用时取 DINA 后验，便于合成示例中的 DINA 分项对照。
    内部转发 libgeothink.so；仅当启用名单恰好为 DINA+A-CDM 时整段走 C ABI。
    额外登记模型在 Python 运行，再按现有规则合并。
    """
    from geothink_native import diagnose_c, native_enabled

    if not native_enabled():
        return diagnose_python(skills, items, answers, target, weights, external_predictions)

    active = list(_ACTIVE_MODELS)
    if len(active) < 2:
        raise RuntimeError("混合诊断尚未启用至少两路模型")

    native_names = [name for name in active if name in {"DINA", "A-CDM"}]
    extra_names = [name for name in active if name not in {"DINA", "A-CDM"}]
    pair_order = [name for name in ("DINA", "A-CDM") if name in active]
    # 恰好两路且顺序与 C 库输出一致时，权重与 external 一并交由 C 混合。
    if not extra_names and native_names and list(active) == pair_order:
        return diagnose_c(skills, items, answers, target, weights, external_predictions)

    per_model: dict[str, dict[str, Any]] = {}
    c_out = None
    if native_names:
        c_out = diagnose_c(skills, items, answers, target, weights=None, external_predictions=None)
        if "DINA" in native_names:
            per_model["DINA"] = {
                "prediction": (c_out["model_predictions"].get("DINA") if target else None),
                "skill_estimates": c_out["skill_estimates"],
            }
        if "A-CDM" in native_names:
            per_model["A-CDM"] = {
                "prediction": (c_out["model_predictions"].get("A-CDM") if target else None),
            }

    for name in extra_names:
        result = _MODEL_REGISTRY[name](skills, items, answers, target)
        per_model[name] = result

    model_predictions: dict[str, float] = {}
    for name in active:
        result = per_model[name]
        if target and result.get("prediction") is not None:
            model_predictions[name] = float(result["prediction"])

    if external_predictions:
        for name, value in external_predictions.items():
            if value is None:
                continue
            model_predictions[str(name)] = float(value)

    mixed: float | None = None
    if target:
        if len(model_predictions) < 2:
            raise RuntimeError("目标题上可用的分项预测少于两路，无法混合")
        names = list(model_predictions.keys())
        mix_weights = _normalize_weights(names, weights)
        total = sum(mix_weights)
        mixed = sum(mix_weights[i] * model_predictions[names[i]] for i in range(len(names))) / total

    if "DINA" in per_model and per_model["DINA"].get("skill_estimates"):
        estimates = per_model["DINA"]["skill_estimates"]
    else:
        estimate_maps = [m["skill_estimates"] for m in per_model.values() if m.get("skill_estimates")]
        estimates = {skill: 0.0 for skill in skills}
        if estimate_maps:
            for skill in skills:
                estimates[skill] = sum(m.get(skill, 0.0) for m in estimate_maps) / len(estimate_maps)

    ev = c_out["evidence_counts"] if c_out is not None else evidence_counts(skills, items, answers)
    return {
        "mixed_prediction": mixed,
        "model_predictions": model_predictions,
        "skill_estimates": estimates,
        "evidence_counts": ev,
    }


def _clip_prob(value: float, eps: float = 1e-12) -> float:
    return min(1.0 - eps, max(eps, float(value)))


def log_loss(y_true: list[int], probs: list[float]) -> float:
    if not y_true:
        return float("nan")
    total = 0.0
    for y, p in zip(y_true, probs):
        p = _clip_prob(p)
        total += -(y * math.log(p) + (1 - y) * math.log(1.0 - p))
    return total / len(y_true)


def brier_score(y_true: list[int], probs: list[float]) -> float:
    if not y_true:
        return float("nan")
    return sum((float(p) - y) ** 2 for y, p in zip(y_true, probs)) / len(y_true)


def expected_calibration_error(y_true: list[int], probs: list[float], n_bins: int = 10) -> float:
    if not y_true:
        return float("nan")
    bins = [[] for _ in range(n_bins)]
    for y, p in zip(y_true, probs):
        index = min(n_bins - 1, max(0, int(float(p) * n_bins)))
        bins[index].append((y, float(p)))
    ece = 0.0
    n = len(y_true)
    for bucket in bins:
        if not bucket:
            continue
        acc = sum(y for y, _ in bucket) / len(bucket)
        conf = sum(p for _, p in bucket) / len(bucket)
        ece += (len(bucket) / n) * abs(acc - conf)
    return ece


def walk_forward_predictions(
    skills: list[str],
    items: list[dict[str, Any]],
    answers: list[dict[str, Any]],
    *,
    model_names: list[str] | None = None,
    include_baselines: bool = True,
) -> dict[str, list[float]]:
    """对每一个下一步作答，用此前历史做预测（含混合与各分项，可选对照基线）。"""
    names = model_names or list(_ACTIVE_MODELS)
    series: dict[str, list[float]] = {name: [] for name in names}
    series["mixed"] = []
    if include_baselines:
        for name in _BASELINE_REGISTRY:
            series[name] = []
    for index, answer in enumerate(answers):
        history = answers[:index]
        target = answer.get("item_id") or answer.get("item")
        result = diagnose(skills, items, history, target=str(target))
        series["mixed"].append(float(result["mixed_prediction"]))
        for name in names:
            series[name].append(float(result["model_predictions"][name]))
        if include_baselines:
            for name, fn in _BASELINE_REGISTRY.items():
                pred = fn(skills, items, history, target)
                series[name].append(float(pred["prediction"]))
    return series


def evaluate_predictions(y_true: list[int], series: dict[str, list[float]]) -> dict[str, dict[str, float]]:
    metrics: dict[str, dict[str, float]] = {}
    for name, probs in series.items():
        if len(probs) != len(y_true):
            continue
        metrics[name] = {
            "log_loss": log_loss(y_true, probs),
            "brier": brier_score(y_true, probs),
            "ece": expected_calibration_error(y_true, probs),
            "n": float(len(y_true)),
        }
    return metrics


def append_eval_log(
    metrics: dict[str, dict[str, float]],
    *,
    log_path: Path | str | None = None,
    note: str = "",
    extra: dict[str, Any] | None = None,
) -> Path:
    path = Path(log_path) if log_path else DEFAULT_EVAL_LOG
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "time": datetime.now(SHANGHAI).isoformat(),
        "inventory_ref": INVENTORY_REF,
        "active_models": list_active_models(),
        "registered_models": list_registered_models(),
        "mixture": EQUAL_WEIGHT_MIXTURE_SLOT,
        "metrics": metrics,
        "primary_metrics": ["log_loss", "brier"],
        "also_record": ["ece"],
        "auc_not_used_alone": True,
        "note": note,
        "superiority_claim": False,
    }
    if extra:
        record.update(extra)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    return path


def demo_eval_answers() -> list[dict[str, Any]]:
    """合成序列：只用于跑通评测入口与机制检查，不能用来比较模型优劣。"""
    return [
        {"event_id": "eval-1", "item_id": "I1_AD_AB", "correct": True},
        {"event_id": "eval-2", "item_id": "I2_ADC_ABC_height", "correct": True},
        {"event_id": "eval-3", "item_id": "I3_transfer", "correct": False},
        {"event_id": "eval-4", "item_id": "I1_AD_AB", "correct": True},
        {"event_id": "eval-5", "item_id": "I2_ADC_ABC_height", "correct": False},
        {"event_id": "eval-6", "item_id": "I3_transfer", "correct": True},
    ]


def run_comparison_eval(
    skills: list[str] | None = None,
    items: list[dict[str, Any]] | None = None,
    answers: list[dict[str, Any]] | None = None,
    *,
    log_path: Path | str | None = None,
) -> dict[str, Any]:
    skills = skills or list(AREA_SKILLS)
    items = items or list(AREA_ITEMS)
    answers = answers or demo_eval_answers()
    y_true = [int(bool(a.get("correct", a.get("is_correct", True)))) for a in answers]
    series = walk_forward_predictions(skills, items, answers)
    metrics = evaluate_predictions(y_true, series)
    placeholders = reserved_eval_placeholders(has_enough_sequence=False, allow_model_comparison=False)
    path = append_eval_log(
        metrics,
        log_path=log_path,
        note=(
            "合成面积比示例只做机制检查（有证据的技能会更新，证据为 0 不得断言掌握；"
            "已提示或复述不进入 diagnose）。按清单第 3.2 节，合成数据不能用来比较模型优劣，"
            "也不能支持「明显优于」。此处只计算等权混合与分项 DINA / A-CDM 的入口指标；"
            "第 3.2 节其余基线和学权重混合仅为占位，算法未实现，也不下载公开数据。"
        ),
        extra={"placeholders": placeholders, "synthetic_not_for_ranking": True},
    )
    return {"metrics": metrics, "log_path": str(path), "n": len(y_true), "placeholders": placeholders}


def run_area_ratio_demo() -> dict:
    """独立答对第一步后：有证据的 K1 应更新；K2 证据数为 0，不得断言掌握。

    当混合含 DINA 且该路使用演示参数 s=0.10、g=0.20 时，DINA 分项的 K1 约从 0.50 升到 0.82，
    K2 仍约为 0.50。这是 DINA 分项对照，不是混合结果的验收门槛。
    """
    skills = list(AREA_SKILLS)
    items = list(AREA_ITEMS)
    prior = _run_dina(skills, items, [], target=None)
    answers = [{"event_id": "demo-e1", "item_id": "I1_AD_AB", "correct": True}]
    result = diagnose(skills, items, answers, target="I2_ADC_ABC_height")
    dina = _run_dina(skills, items, answers, target="I2_ADC_ABC_height")
    result["prior_skill_estimates"] = prior["skill_estimates"]
    result["dina_component_skill_estimates"] = dina["skill_estimates"]
    result["dina_component_prediction"] = dina["prediction"]
    return result


def main() -> None:
    result = run_area_ratio_demo()
    k1, k2 = AREA_SKILLS
    prior = result["prior_skill_estimates"]
    dina_est = result["dina_component_skill_estimates"]
    ev = result["evidence_counts"]
    print("GeoThink 混合诊断演示")
    print("起步组合：DINA + A-CDM 等权（加路顺序与条件见清单第 3.1 节，不自撰另一套）")
    print(f"先验（DINA）：{k1}={prior[k1]:.2f}，{k2}={prior[k2]:.2f}")
    print("独立答对评分点：已知 AD:DB 为 2:3，写出 AD/AB")
    print(
        f"DINA 分项对照：{k1}={dina_est[k1]:.2f}（演示参数下约 0.82），"
        f"{k2}={dina_est[k2]:.2f}（仍约 0.50，证据数={ev[k2]}）"
    )
    print(f"独立证据数：{k1}={ev[k1]}，{k2}={ev[k2]}（无独立证据的技能不得被断言掌握）")
    print(f"分项预测 model_predictions={ {k: round(v, 4) for k, v in result['model_predictions'].items()} }")
    mixed = result["mixed_prediction"]
    print(f"混合预测 mixed_prediction={None if mixed is None else round(mixed, 4)}（不是 DINA 分项的验收门槛）")

    comparison = run_comparison_eval()
    print("机制检查用入口指标（等权混合与分项；合成数据不比较优劣，不声称优于现有模型）")
    for name, scores in comparison["metrics"].items():
        print(
            f"  {name}: log_loss={scores['log_loss']:.4f}  "
            f"brier={scores['brier']:.4f}  ece={scores['ece']:.4f}"
        )
    print("第 3.2 节基线与学权重混合均为占位，算法未实现；序列型基线在本合成示例上标明不适用。")
    print(f"评测日志：{comparison['log_path']}")
    print(f"加路与对照规则：{INVENTORY_REF} 第 3 节")


if __name__ == "__main__":
    main()
