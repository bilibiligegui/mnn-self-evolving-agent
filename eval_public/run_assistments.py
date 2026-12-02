#!/usr/bin/env python3
"""ASSISTments 2009–2010 skill-builder: sequence models + hint-filter drill.

Not geometry step items. Official corrected file, original==1 only.
Hinted/scaffold turns are not independent evidence and are not used to
update diagnosis or to treat 'marked wrong after a hint' as unmastered.
Walk-forward by order_id; params from train students only; val-only
weights; test once. Inventory §3.1–3.2.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import metrics as M
import models as MD
from protocol import (
    ASSIST_TEST_FRAC,
    ASSIST_TRAIN_FRAC,
    ASSIST_VAL_FRAC,
    BOOT_SEED,
    CLIP,
    DATA_DIR,
    HIGH_P_THRESHOLD,
    LOG_DIR,
    N_BOOT,
    SEED,
    SPLIT_DIR,
)

MIN_SKILL_TRAIN_OBS = 30
MIN_ITEM_TRAIN_OBS = 20
MIN_ITEM_FOR_2PL = 20


def load_filtered() -> pd.DataFrame:
    path = DATA_DIR / "assistments" / "skill_builder_data_2009_2010.csv"
    cols = [
        "order_id",
        "user_id",
        "problem_id",
        "original",
        "correct",
        "first_action",
        "hint_count",
        "skill_id",
        "skill_name",
        "opportunity",
    ]
    raw = pd.read_csv(path, usecols=cols, low_memory=False)
    filter_stats = {
        "n_rows_raw": int(len(raw)),
        "n_original_1": int((raw.original == 1).sum()),
        "n_original_0": int((raw.original == 0).sum()),
        "first_action_counts": {int(k): int(v) for k, v in raw.first_action.value_counts().items()},
        "hint_count_nonzero": int((raw.hint_count > 0).sum()),
    }
    o1 = raw[raw.original == 1].copy()
    hinted = o1[(o1.first_action != 0) | (o1.hint_count > 0)]
    filter_stats["n_original_1_hinted_or_scaffold"] = int(len(hinted))
    filter_stats["hinted_or_scaffold_correct_mean"] = float(hinted.correct.mean()) if len(hinted) else None
    filter_stats["hinted_or_scaffold_correct_zero_frac"] = (
        float((hinted.correct == 0).mean()) if len(hinted) else None
    )
    # Independent attempts: first try is an answer, no hint used.
    ind = o1[(o1.first_action == 0) & (o1.hint_count == 0)].copy()
    filter_stats["n_independent_original1"] = int(len(ind))
    filter_stats["n_independent_missing_skill"] = int(
        ind.skill_name.isna().sum() | 0
    )
    # more precise:
    filter_stats["n_independent_missing_skill_name"] = int(ind.skill_name.isna().sum())
    filter_stats["n_independent_missing_skill_id"] = int(ind.skill_id.isna().sum())
    use = ind[ind.skill_id.notna() & ind.skill_name.notna()].copy()
    use["skill_id"] = use["skill_id"].astype(str)
    use["skill_name"] = use["skill_name"].astype(str)
    use["user_id"] = use["user_id"].astype(str)
    use["problem_id"] = use["problem_id"].astype(str)
    use["correct"] = use["correct"].astype(int)
    use = use.sort_values(["user_id", "order_id"]).reset_index(drop=True)
    filter_stats["n_used_independent_with_skill"] = int(len(use))
    filter_stats["n_users_used"] = int(use.user_id.nunique())
    filter_stats["n_skill_ids"] = int(use.skill_id.nunique())
    filter_stats["n_skill_names"] = int(use.skill_name.nunique())
    filter_stats["n_problems"] = int(use.problem_id.nunique())
    filter_stats["filter_statement"] = (
        "只保留 original==1（官方修正版首次作答），且 first_action==0 且 "
        "hint_count==0（独立作答，未使用提示或脚手架）。已使用提示的回合"
        "不作为独立作答更新诊断，也不把因用过提示被记为错误当成未掌握的证据。"
        "保留各习题上的首次独立作答，以及同一技能上的后续独立练习"
        "（后者用于估计 BKT 学习率）。缺少 skill_id 或 skill_name 的独立作答不进入本演习。"
        "本文件每条 order_id 仅一行，标注按 skill_id 近似单技能。"
    )
    return use, filter_stats, raw.shape[0]


def student_split(users: np.ndarray):
    rng = np.random.default_rng(SEED)
    users = np.asarray(sorted(users.astype(str)))
    perm = rng.permutation(len(users))
    u = users[perm]
    n = len(u)
    n_train = int(round(n * ASSIST_TRAIN_FRAC))
    n_val = int(round(n * ASSIST_VAL_FRAC))
    # rest test; fix rounding to sum n
    if n_train + n_val >= n:
        n_val = max(1, n - n_train - 1)
    n_test = n - n_train - n_val
    return u[:n_train], u[n_train : n_train + n_val], u[n_train + n_val :]


def sequences_by_skill(df: pd.DataFrame) -> dict[str, list[np.ndarray]]:
    out: dict[str, list[np.ndarray]] = defaultdict(list)
    for (user, skill), g in df.groupby(["user_id", "skill_id"], sort=False):
        out[str(skill)].append(g["correct"].to_numpy(dtype=float))
    return out


def fit_all_bkt(train_df: pd.DataFrame, learn: bool) -> dict[str, MD.BKTSkill]:
    seqs = sequences_by_skill(train_df)
    fits = {}
    for skill, lst in seqs.items():
        n_obs = int(sum(len(s) for s in lst))
        if n_obs < MIN_SKILL_TRAIN_OBS:
            continue
        y, mask = MD.pad_sequences(lst)
        fits[skill] = MD.fit_bkt_padded(y, mask, learn=learn)
        fits[skill].skill = skill
    return fits


def skill_empirical(train_df: pd.DataFrame) -> dict[str, float]:
    means = train_df.groupby("skill_id")["correct"].mean()
    return {str(k): float(v) for k, v in means.items()}


def item_empirical(train_df: pd.DataFrame) -> dict[str, float]:
    cnt = train_df.groupby("problem_id")["correct"].agg(["mean", "size"])
    keep = cnt[cnt["size"] >= MIN_ITEM_TRAIN_OBS]
    return {str(k): float(v) for k, v in keep["mean"].items()}


def walk_forward_predict(df: pd.DataFrame, bkt: dict[str, MD.BKTSkill], default_p: float = 0.5):
    """Per-skill walk-forward; returns array aligned with df rows.

    Students start at p_L0 (or 0.5 if skill has no train fit).
    """
    preds = np.full(len(df), np.nan)
    # state[user, skill] = p_L
    state: dict[tuple[str, str], float] = {}
    # iterate in current dataframe order (must be user, order_id sorted,
    # but different users can be interleaved if we go row by row after sort)
    users = df["user_id"].to_numpy()
    skills = df["skill_id"].to_numpy()
    ys = df["correct"].to_numpy(dtype=int)
    for i in range(len(df)):
        u, s = str(users[i]), str(skills[i])
        par = bkt.get(s)
        key = (u, s)
        if par is None:
            p_corr = default_p
            # no update of a fitted state
            preds[i] = p_corr
            continue
        p_l = state.get(key, par.p_l0)
        p_corr, p_l_next = MD._bkt_predict_and_update(p_l, int(ys[i]), par.p_t, par.p_g, par.p_s)
        preds[i] = p_corr
        state[key] = p_l_next
    return preds


# ----- 2PL alternating, frequent items only -----


def fit_2pl_alt(train_df: pd.DataFrame, min_obs: int = MIN_ITEM_FOR_2PL, n_iter: int = 12):
    counts = train_df.groupby("problem_id").size()
    keep_items = set(counts[counts >= min_obs].index.astype(str))
    sub = train_df[train_df.problem_id.isin(keep_items)].copy()
    if sub.empty:
        return None
    users = sub.user_id.astype(str).unique()
    items = np.array(sorted(keep_items))
    u_index = {u: i for i, u in enumerate(users)}
    i_index = {it: j for j, it in enumerate(items)}
    ui = sub.user_id.astype(str).map(u_index).to_numpy()
    ii = sub.problem_id.astype(str).map(i_index).to_numpy()
    yy = sub.correct.to_numpy(dtype=float)
    n_u, n_i = len(users), len(items)
    # precomputed observation indices (avoid O(N) scans each iteration)
    user_rows = [np.where(ui == u)[0] for u in range(n_u)]
    item_rows = [np.where(ii == j)[0] for j in range(n_i)]
    # init
    means = np.clip(pd.Series(yy).groupby(ii).mean().reindex(range(n_i)).fillna(0.5).to_numpy(), 0.05, 0.95)
    a = np.ones(n_i)
    b = -np.log(means / (1.0 - means))
    theta = np.zeros(n_u)

    def sigmoid(z):
        return expit(np.clip(z, -30, 30))

    for _ in range(n_iter):
        for u in range(n_u):
            m = user_rows[u]
            if len(m) == 0:
                continue
            ai, bi, yi = a[ii[m]], b[ii[m]], yy[m]
            t = theta[u]
            for __ in range(5):
                p = np.clip(sigmoid(ai * (t - bi)), CLIP, 1 - CLIP)
                g = np.sum(ai * (yi - p)) - t
                h = -np.sum(ai * ai * p * (1 - p)) - 1.0
                t = t - g / h
            theta[u] = float(t)
        for j in range(n_i):
            m = item_rows[j]
            if len(m) == 0:
                continue
            th, yi = theta[ui[m]], yy[m]
            aj, bj = a[j], b[j]
            # simple coordinate: fix a, update b; fix b, update a (a>0.2)
            for __ in range(4):
                p = np.clip(sigmoid(aj * (th - bj)), CLIP, 1 - CLIP)
                # d/db: sum -a (y-p) wait p=sig(a(th-b)), dp/db = -a p(1-p)
                # ll = y log p + (1-y)log(1-p); d/db = sum (y-p) * (-a)
                gb = np.sum((yi - p) * (-aj))
                hb = -np.sum(aj * aj * p * (1 - p))
                if abs(hb) > 1e-8:
                    bj = bj - gb / hb
                p = np.clip(sigmoid(aj * (th - bj)), CLIP, 1 - CLIP)
                # d/da: p=sig(a(th-b)), dp/da=(th-b)p(1-p)
                ga = np.sum((yi - p) * (th - bj)) - (aj - 1.0) / (1.5 ** 2)
                ha = -np.sum((th - bj) ** 2 * p * (1 - p)) - 1.0 / (1.5 ** 2)
                if abs(ha) > 1e-8:
                    aj = aj - ga / ha
                aj = float(np.clip(aj, 0.2, 3.5))
            a[j], b[j] = float(aj), float(bj)
    return {"a": a, "b": b, "items": items, "i_index": i_index, "n_items": n_i, "n_users_train": n_u}


def walk_forward_2pl(df: pd.DataFrame, irt: dict | None, fallback: np.ndarray):
    if irt is None:
        return fallback.copy()
    a, b, i_index = irt["a"], irt["b"], irt["i_index"]
    preds = fallback.copy()
    theta: dict[str, float] = {}
    users = df.user_id.astype(str).to_numpy()
    items = df.problem_id.astype(str).to_numpy()
    ys = df.correct.to_numpy(dtype=float)
    for i in range(len(df)):
        u = users[i]
        it = items[i]
        t = theta.get(u, 0.0)
        if it in i_index:
            j = i_index[it]
            aj, bj = a[j], b[j]
            p = float(np.clip(expit(np.clip(aj * (t - bj), -30, 30)), CLIP, 1 - CLIP))
            preds[i] = p
            # Newton one/few steps after observing y
            y = ys[i]
            for __ in range(3):
                pcur = float(np.clip(expit(np.clip(aj * (t - bj), -30, 30)), CLIP, 1 - CLIP))
                g = aj * (y - pcur) - t
                h = -(aj * aj * pcur * (1 - pcur)) - 1.0
                t = t - g / h
            theta[u] = float(t)
        # else leave fallback; still could update theta if we had params
    return preds


def evidence_update_flags(df: pd.DataFrame) -> np.ndarray:
    """Independent evidence count for the skill *before* this attempt."""
    counts = {}
    ev = np.zeros(len(df), dtype=int)
    users = df.user_id.astype(str).to_numpy()
    skills = df.skill_id.astype(str).to_numpy()
    for i in range(len(df)):
        key = (users[i], skills[i])
        ev[i] = counts.get(key, 0)
        counts[key] = ev[i] + 1
    return ev


def metrics_block(y, p, sids):
    summ = M.summarize(y, p)
    ys, ps = M.student_lists(sids, y, p)
    summ["log_loss_student_bootstrap"] = M.bootstrap_ci(ys, ps, M.log_loss)
    summ["brier_student_bootstrap"] = M.bootstrap_ci(ys, ps, M.brier)
    summ["ece_student_bootstrap"] = M.bootstrap_ci(
        ys, ps, lambda yy, pp: M.ece(yy, pp)[0]
    )
    summ["log_loss_student_macro"] = M.macro_student(ys, ps, M.log_loss)
    summ["brier_student_macro"] = M.macro_student(ys, ps, M.brier)
    return summ


def main():
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    print("Loading and filtering ASSISTments...", flush=True)
    df, filter_stats, _ = load_filtered()
    users = df.user_id.unique()
    train_u, val_u, test_u = student_split(users)
    print(
        f"students train/val/test {len(train_u)}/{len(val_u)}/{len(test_u)} "
        f"attempts used {len(df)}",
        flush=True,
    )
    tr_set, va_set, te_set = set(train_u), set(val_u), set(test_u)
    train_df = df[df.user_id.isin(tr_set)].copy()
    val_df = df[df.user_id.isin(va_set)].copy()
    test_df = df[df.user_id.isin(te_set)].copy()

    split_rec = {
        "dataset": "ASSISTments 2009-2010 skill-builder (official corrected)",
        "seed": SEED,
        "filter": filter_stats,
        "train_n_students": int(len(train_u)),
        "val_n_students": int(len(val_u)),
        "test_n_students": int(len(test_u)),
        "train_n_attempts": int(len(train_df)),
        "val_n_attempts": int(len(val_df)),
        "test_n_attempts": int(len(test_df)),
        "train_students": list(map(str, train_u)),
        "val_students": list(map(str, val_u)),
        "test_students": list(map(str, test_u)),
        "min_skill_train_obs": MIN_SKILL_TRAIN_OBS,
        "annotation": "skill_id 作为知识点；本文件一题一次作答一行，近似单技能。同一 skill_name 可能对应多个 skill_id，按 skill_id 分条。",
        "temporal": "验证/测试按 order_id 时间顺序，用该生前面的独立作答预测后续独立作答。参数只在训练学生上估计。",
    }
    (SPLIT_DIR / "assistments_splits.json").write_text(
        json.dumps(
            {k: v for k, v in split_rec.items() if not k.endswith("_students")}
            | {
                "train_students": split_rec["train_students"],
                "val_students": split_rec["val_students"],
                "test_students": split_rec["test_students"],
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print("Fitting empirical rates, static CDM, BKT...", flush=True)
    skill_rate = skill_empirical(train_df)
    item_rate = item_empirical(train_df)
    global_rate = float(train_df.correct.mean())
    static_fits = fit_all_bkt(train_df, learn=False)
    print(f"  static skills fitted: {len(static_fits)}", flush=True)
    bkt_fits = fit_all_bkt(train_df, learn=True)
    print(f"  BKT skills fitted: {len(bkt_fits)}", flush=True)

    print("Fitting 2PL on frequent items (train students only)...", flush=True)
    irt = fit_2pl_alt(train_df)
    if irt:
        print(f"  2PL items: {irt['n_items']}", flush=True)
    else:
        print("  2PL 条件不足", flush=True)

    def predict_frame(part: pd.DataFrame) -> dict[str, np.ndarray]:
        n = len(part)
        p_skill = np.array(
            [skill_rate.get(str(s), global_rate) for s in part.skill_id.astype(str)],
            dtype=float,
        )
        p_item = np.array(
            [
                item_rate.get(str(it), skill_rate.get(str(s), global_rate))
                for it, s in zip(part.problem_id.astype(str), part.skill_id.astype(str))
            ],
            dtype=float,
        )
        p_static = walk_forward_predict(part, static_fits, default_p=global_rate)
        # fallback already global_rate when no fit
        p_bkt = walk_forward_predict(part, bkt_fits, default_p=global_rate)
        p_2pl = walk_forward_2pl(part, irt, p_skill)
        return {
            "skill_margin": p_skill,
            "item_margin": p_item,
            "static_cdm": p_static,  # DINA = A-CDM under single-skill annotation
            "bkt": p_bkt,
            "irt_2pl": p_2pl,
        }

    print("Walk-forward val...", flush=True)
    val_preds = predict_frame(val_df)
    print("Walk-forward test (once)...", flush=True)
    test_preds = predict_frame(test_df)
    val_y = val_df.correct.to_numpy(dtype=float)
    test_y = test_df.correct.to_numpy(dtype=float)
    val_sids = val_df.user_id.astype(str).to_numpy()
    test_sids = test_df.user_id.astype(str).to_numpy()

    # Degenerate official starter: DINA=A-CDM = static_cdm. Documented, not a two-way mix.
    val_preds["static_dina_eq_acdm"] = val_preds["static_cdm"]
    test_preds["static_dina_eq_acdm"] = test_preds["static_cdm"]
    # Sequential official two-way mix (documented degeneration + BKT, equal weight)
    val_preds["equal_static_bkt"] = 0.5 * val_preds["static_cdm"] + 0.5 * val_preds["bkt"]
    test_preds["equal_static_bkt"] = 0.5 * test_preds["static_cdm"] + 0.5 * test_preds["bkt"]

    # Learn weights on val
    w_static_bkt = MD.learn_nonneg_weights(val_preds, val_y, ["static_cdm", "bkt"])
    val_preds["learned_static_bkt"] = MD.mix_predict(
        {"static_cdm": val_preds["static_cdm"], "bkt": val_preds["bkt"]}, w_static_bkt
    )

    addition_log = []
    current_names = ["static_cdm", "bkt"]
    current_w = dict(w_static_bkt)
    current_p = MD.mix_predict({n: val_preds[n] for n in current_names}, current_w)
    current_ll = M.log_loss(val_y, current_p)
    current_ece = M.ece(val_y, current_p)[0]
    current_br = M.brier(val_y, current_p)

    ev_val = evidence_update_flags(val_df)
    required = np.ones((len(val_df), 1), dtype=int)  # single skill per row

    def incon(p, ev):
        return M.inconsistency_counts(
            p, required, ev.reshape(-1, 1), HIGH_P_THRESHOLD
        )

    base_incon = incon(current_p, ev_val)

    def maybe_add(name, role):
        nonlocal current_names, current_w, current_p, current_ll, current_ece, current_br
        names = current_names + [name]
        w = MD.learn_nonneg_weights(val_preds, val_y, names)
        p_try = MD.mix_predict({n: val_preds[n] for n in names}, w)
        ll, br = M.log_loss(val_y, p_try), M.brier(val_y, p_try)
        ec = M.ece(val_y, p_try)[0]
        inc = incon(p_try, ev_val)
        improved = (ll < current_ll - 1e-6) or (ec < current_ece - 1e-6)
        inc_ok = (
            inc["high_p_no_evidence_on_any_required"]
            <= base_incon["high_p_no_evidence_on_any_required"]
            and inc["high_p_some_required_skill_has_zero_evidence"]
            <= base_incon["high_p_some_required_skill_has_zero_evidence"]
        )
        entered = bool(improved and inc_ok)
        rec = {
            "candidate": name,
            "role": role,
            "entered_mixer": entered,
            "reason": (
                "val log loss or ECE improved and interpretation did not worsen"
                if entered
                else "no val gain or interpretation worsened; baseline only"
            ),
            "val_log_loss": ll,
            "val_brier": br,
            "val_ece": ec,
            "current_val_log_loss": current_ll,
            "weights_if_added": w,
            "inconsistency": inc,
        }
        addition_log.append(rec)
        if entered:
            current_names, current_w, current_p = names, w, p_try
            current_ll, current_ece, current_br = ll, ec, br
        return entered

    # 3.1: empirical first
    maybe_add("item_margin", "empirical")
    maybe_add("skill_margin", "empirical")
    # 2. BKT already in the documented two-way mix (repeated independent practice exists)
    addition_log.append(
        {
            "candidate": "conjunctive_kt_or_joint_bkt",
            "entered_mixer": False,
            "reason": (
                "标准单技能 BKT 已作为本数据集两路混合的一路（有重复独立练习）。"
                "本官方修正文件每个 order_id 仅一行、按 skill_id 近似单技能，"
                "没有多技能评分点可跑合取知识追踪，故合取 KT 不适用。"
            ),
        }
    )
    # 3. 2PL
    maybe_add("irt_2pl", "prediction_channel")
    addition_log.append(
        {
            "candidate": "neuralcdm",
            "entered_mixer": False,
            "reason": "本次未实现，不凑泄漏或不稳定对照分数。",
        }
    )
    addition_log.append(
        {
            "candidate": "dkt",
            "entered_mixer": False,
            "reason": "本次未实现 DKT（避免不完整实现充当对照）。序列对照以 BKT 为主。",
        }
    )
    addition_log.append(
        {
            "candidate": "ms_dina",
            "entered_mixer": False,
            "reason": "条件不足：无多策略 / 解法 Q 标注。",
        }
    )
    addition_log.append(
        {
            "candidate": "saturated_gdina",
            "entered_mixer": False,
            "reason": "条件不足：skill_id 约 135 个，饱和 G-DINA 的 2^K 剖面无法估计。",
        }
    )
    addition_log.append(
        {
            "candidate": "dino",
            "entered_mixer": False,
            "reason": "默认不加；本文件近似单技能，析取结构没有额外依据。",
        }
    )

    val_preds["learned_extended"] = MD.mix_predict(
        {n: val_preds[n] for n in current_names}, current_w
    )
    test_preds["learned_static_bkt"] = MD.mix_predict(
        {"static_cdm": test_preds["static_cdm"], "bkt": test_preds["bkt"]},
        w_static_bkt,
    )
    test_preds["learned_extended"] = MD.mix_predict(
        {n: test_preds[n] for n in current_names}, current_w
    )

    platt_log = {}
    for mname in ("equal_static_bkt", "learned_static_bkt", "learned_extended"):
        a, b = MD.fit_platt(val_y, val_preds[mname])
        cal = MD.apply_platt(val_preds[mname], a, b)
        keep = M.log_loss(val_y, cal) < M.log_loss(val_y, val_preds[mname]) - 1e-8
        platt_log[mname] = {
            "a": a,
            "b": b,
            "kept": keep,
            "val_log_loss_before": M.log_loss(val_y, val_preds[mname]),
            "val_log_loss_after": M.log_loss(val_y, cal),
        }
        if keep:
            val_preds[mname + "_calibrated"] = cal
            test_preds[mname + "_calibrated"] = MD.apply_platt(test_preds[mname], a, b)

    ev_test = evidence_update_flags(test_df)
    req_test = np.ones((len(test_df), 1), dtype=int)

    model_order = [
        "static_cdm",
        "static_dina_eq_acdm",
        "bkt",
        "equal_static_bkt",
        "learned_static_bkt",
        "learned_extended",
        "equal_static_bkt_calibrated",
        "learned_static_bkt_calibrated",
        "learned_extended_calibrated",
        "item_margin",
        "skill_margin",
        "irt_2pl",
    ]
    test_metrics = {}
    for name in model_order:
        if name not in test_preds:
            continue
        test_metrics[name] = metrics_block(test_y, test_preds[name], test_sids)

    val_metrics = {
        k: {kk: vv for kk, vv in M.summarize(val_y, p).items() if kk != "reliability"}
        for k, p in val_preds.items()
    }

    interpret = {}
    for name, p in test_preds.items():
        interpret[name] = M.inconsistency_counts(
            p, req_test, ev_test.reshape(-1, 1), HIGH_P_THRESHOLD
        )

    # First-attempt-of-skill subset: no prior independent evidence (ev==0)
    first = ev_test == 0
    later = ev_test > 0

    applicable = ["static_cdm", "bkt", "item_margin", "skill_margin", "irt_2pl"]

    def strongest(names):
        best, best_ll = None, None
        for n in names:
            if n not in test_metrics:
                continue
            ll = test_metrics[n]["log_loss"]
            if best is None or ll < best_ll:
                best, best_ll = n, ll
        return best

    strongest_baseline = strongest(applicable)

    def judgment(mix_name):
        if mix_name not in test_metrics:
            return {"mix": mix_name, "明显更好": False, "reason": "not produced"}
        ll = test_metrics[mix_name]["log_loss"]
        br = test_metrics[mix_name]["brier"]
        ece_m = test_metrics[mix_name]["ece"]
        beats = {}
        all_better = True
        for n in applicable:
            if n not in test_metrics:
                continue
            better = (ll < test_metrics[n]["log_loss"] - 1e-12) and (
                br < test_metrics[n]["brier"] - 1e-12
            )
            beats[n] = {
                "better_log_loss": ll < test_metrics[n]["log_loss"] - 1e-12,
                "better_brier": br < test_metrics[n]["brier"] - 1e-12,
            }
            if not better:
                all_better = False
        ys, ps_mix = M.student_lists(test_sids, test_y, test_preds[mix_name])
        ys, ps_base = M.student_lists(test_sids, test_y, test_preds[strongest_baseline])
        d_ll = M.bootstrap_delta_ci(ys, ps_mix, ps_base, M.log_loss)
        d_br = M.bootstrap_delta_ci(ys, ps_mix, ps_base, M.brier)
        ece_base = test_metrics[strongest_baseline]["ece"]
        cal_ok = ece_m <= ece_base + 0.01
        inc_m = interpret[mix_name]
        inc_b = interpret[strongest_baseline]
        interp_ok = (
            inc_m["high_p_no_evidence_on_any_required"]
            <= inc_b["high_p_no_evidence_on_any_required"]
            and inc_m["high_p_some_required_skill_has_zero_evidence"]
            <= inc_b["high_p_some_required_skill_has_zero_evidence"]
        )
        clearly = bool(
            all_better and d_ll["mix_better_ci"] and d_br["mix_better_ci"] and cal_ok and interp_ok
        )
        return {
            "mix": mix_name,
            "明显更好": clearly,
            "beats_every_component_and_applicable_baseline": all_better,
            "beats_detail": beats,
            "strongest_applicable_baseline": strongest_baseline,
            "delta_log_loss_vs_strongest": d_ll,
            "delta_brier_vs_strongest": d_br,
            "calibration_not_clearly_worse": cal_ok,
            "mix_ece": ece_m,
            "baseline_ece": ece_base,
            "interpretation_not_worse": interp_ok,
            "note": "结论只限于本数据集和该预登记划分。不是几何分步题，不能回答在 GeoThink 上已经更好。",
        }

    judgments = {}
    for name in (
        "equal_static_bkt",
        "learned_static_bkt",
        "learned_extended",
        "equal_static_bkt_calibrated",
        "learned_static_bkt_calibrated",
        "learned_extended_calibrated",
    ):
        if name in test_metrics:
            judgments[name] = judgment(name)

    # subset metrics for first vs later practice (transparency, not a second test hunt)
    subset_metrics = {}
    for label, mask in ("first_opportunity_of_skill", first), ("later_independent_practice", later):
        if mask.sum() == 0:
            continue
        subset_metrics[label] = {}
        sids = test_sids[mask]
        y = test_y[mask]
        for name in applicable + ["equal_static_bkt", "learned_extended"]:
            if name not in test_preds:
                continue
            subset_metrics[label][name] = {
                kk: vv
                for kk, vv in M.summarize(y, test_preds[name][mask]).items()
                if kk != "reliability"
            }

    result = {
        "dataset": "ASSISTments 2009-2010 skill-builder (official corrected)",
        "role": "一般数学技能上的序列模型与提示过滤演习，不是几何分步题。不能代替 GeoThink 学生作答。",
        "citation": "Feng, Heffernan & Koedinger (2009), https://doi.org/10.1007/s11257-009-9063-7",
        "source_page": "https://sites.google.com/site/assistmentsdata/home/2009-2010-assistment-data",
        "file": "official Drive id 1NNXHFRxcArrU0ZJSb9BIL56vmUt5FhlE",
        "filter": filter_stats,
        "split": {
            k: split_rec[k]
            for k in split_rec
            if k not in ("train_students", "val_students", "test_students")
        },
        "annotation_scheme": split_rec["annotation"],
        "dina_acdm_degeneracy": (
            "标注近似单技能时，DINA 与等权份额 A-CDM 在数学上等价，合取与加性互补变弱，"
            "等权 DINA+A-CDM 不能作为两路混合。本数据集以静态单技能 CDM（DINA=A-CDM）"
            "与 BKT 的等权混合作为正式两路起步，学习权重只在验证集上估计。这是同一套 3.1/3.2 "
            "规则在单技能标注下的退化处理，不是另写用法。"
        ),
        "bkt_skills_fitted": len(bkt_fits),
        "static_skills_fitted": len(static_fits),
        "bkt_params": {
            s: {"p_l0": p.p_l0, "p_t": p.p_t, "p_g": p.p_g, "p_s": p.p_s, "n_train_obs": p.n_train_obs}
            for s, p in bkt_fits.items()
        },
        "irt_2pl_items": None if irt is None else irt["n_items"],
        "learned_weights_static_bkt": w_static_bkt,
        "learned_weights_extended": current_w,
        "extended_mix_members": current_names,
        "platt": platt_log,
        "addition_log_val_only": addition_log,
        "val_metrics_not_for_claims": val_metrics,
        "test_metrics": {
            k: {kk: vv for kk, vv in rec.items() if kk != "reliability"}
            for k, rec in test_metrics.items()
        },
        "test_reliability": {k: rec["reliability"] for k, rec in test_metrics.items()},
        "interpretation_test": interpret,
        "subset_metrics_descriptive": subset_metrics,
        "judgments_32": judgments,
        "bootstrap": {"n_boot": N_BOOT, "seed": BOOT_SEED, "sampling_unit": "student"},
        "na_models": {
            "full_multi_skill_dina_acdm": "退化：近似单技能",
            "conjunctive_kt": "不适用：本文件无多技能评分点",
            "dkt": "本次未实现，不提供对照分数",
            "neuralcdm": "本次未实现，不提供对照分数",
            "ms_dina": "条件不足：无策略 Q",
            "saturated_gdina": "条件不足：技能数过大",
            "dino": "默认不加",
        },
    }
    out = LOG_DIR / "assistments_results.json"
    # drop huge bkt_params from pretty print? keep, 135 skills is fine
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    np.savez_compressed(
        LOG_DIR / "assistments_test_predictions.npz",
        y=test_y,
        student_ids=test_sids,
        ev_before=ev_test,
        **{k: v for k, v in test_preds.items()},
    )
    print("Wrote", out)
    print("Test log loss / Brier / ECE:")
    for k, rec in test_metrics.items():
        print(
            f"  {k:32s}  ll={rec['log_loss']:.5f}  brier={rec['brier']:.5f}  "
            f"ece={rec['ece']:.5f}  auc={rec['auc']}"
        )
    print("Judgments:")
    for k, rec in judgments.items():
        print(f"  {k}: 明显更好={rec['明显更好']}")
    return result


if __name__ == "__main__":
    main()
