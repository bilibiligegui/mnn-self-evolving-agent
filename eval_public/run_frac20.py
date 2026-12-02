#!/usr/bin/env python3
"""frac20 static CDM drill. No time order: BKT / conjunctive KT / DKT = N/A.

Follows inventory §3.1–3.2. Student split; item params from train students
only; fixed item holdout; val-only weights; test evaluated once.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Allow running from eval_public/ or repo root.
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import metrics as M
import models as MD
from protocol import (
    BOOT_SEED,
    DATA_DIR,
    FORMAL_FIRST_STAGE_MIX,
    FRAC20_HOLDOUT_ITEMS_1BASED,
    HIGH_P_THRESHOLD,
    LOG_DIR,
    N_BOOT,
    SEED,
    SPLIT_DIR,
    TEST_N_FRAC20,
    TRAIN_N_FRAC20,
    VAL_N_FRAC20,
    frac20_holdout_index,
)


def load_frac20():
    ddir = DATA_DIR / "frac20"
    dat = pd.read_csv(ddir / "dat.csv", index_col=0)
    q = pd.read_csv(ddir / "Q.csv", index_col=0)
    x = dat.to_numpy(dtype=float)
    qmat = q.to_numpy(dtype=int)
    student_ids = dat.index.to_numpy()
    item_names = dat.columns.to_numpy()
    skill_names = q.columns.to_numpy()
    prov = json.loads((ddir / "provenance.json").read_text(encoding="utf-8"))
    return x, qmat, student_ids, item_names, skill_names, prov


def make_split(n: int):
    assert n == TRAIN_N_FRAC20 + VAL_N_FRAC20 + TEST_N_FRAC20
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(n)
    train = perm[:TRAIN_N_FRAC20]
    val = perm[TRAIN_N_FRAC20 : TRAIN_N_FRAC20 + VAL_N_FRAC20]
    test = perm[TRAIN_N_FRAC20 + VAL_N_FRAC20 :]
    return train, val, test


def holdout_masks(j: int):
    hold = np.array(frac20_holdout_index(), dtype=int)
    obs = np.ones(j, dtype=bool)
    obs[hold] = False
    return obs, hold


def pack_split_preds(student_ids, hold, y, preds: dict):
    # flatten holdout: one row per student-item
    n = len(student_ids)
    h = len(hold)
    sid = np.repeat(student_ids, h)
    item = np.tile(hold, n)
    yy = y[:, hold].reshape(-1)
    out = {"student_id": sid, "item_index": item, "y": yy}
    for name, pmat in preds.items():
        out[name] = pmat[:, hold].reshape(-1)
    return out


def evidence_matrix(q, obs_mask):
    # evidence count for skill k = number of observed items requiring k
    # obs_mask (J,) same for all frac20 val/test students
    return (q[obs_mask].sum(axis=0)).astype(int)  # K,


def skill_class_on_holdout(skill_p, y_hold, q_hold, hold_names, skill_names):
    """For single-skill holdout items, compare skill P>=0.5 vs the item response."""
    rows = []
    for jloc, name in enumerate(hold_names):
        req = np.where(q_hold[jloc] == 1)[0]
        if len(req) != 1:
            continue
        k = req[0]
        pred = (skill_p[:, k] >= 0.5).astype(int)
        y = y_hold[:, jloc].astype(int)
        acc = float((pred == y).mean()) if len(y) else None
        rows.append(
            {
                "item": str(name),
                "skill": str(skill_names[k]),
                "n": int(len(y)),
                "classification_acc": acc,
                "mean_skill_p": float(skill_p[:, k].mean()),
                "mean_y": float(y.mean()),
            }
        )
    return rows


def metrics_block(y, p, sids):
    summ = M.summarize(y, p)
    ys, ps = M.student_lists(sids, y, p)
    summ["log_loss_student_bootstrap"] = M.bootstrap_ci(ys, ps, M.log_loss)
    summ["brier_student_bootstrap"] = M.bootstrap_ci(ys, ps, M.brier)
    summ["ece_student_bootstrap"] = M.bootstrap_ci(ys, ps, lambda yy, pp: M.ece(yy, pp)[0])
    summ["log_loss_student_macro"] = M.macro_student(ys, ps, M.log_loss)
    summ["brier_student_macro"] = M.macro_student(ys, ps, M.brier)
    return summ, ys, ps


def main():
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    SPLIT_DIR.mkdir(parents=True, exist_ok=True)

    x, q, student_ids, item_names, skill_names, prov = load_frac20()
    n, j = x.shape
    k = q.shape[1]
    train_idx, val_idx, test_idx = make_split(n)
    obs_mask, hold = holdout_masks(j)

    split_rec = {
        "dataset": "frac20",
        "seed": SEED,
        "q_matrix_version": "GDINA 2.13.2 realdata_Tatsuoka1990 (identical to GDINA 2.9.4 frac20)",
        "n_students": int(n),
        "n_items": int(j),
        "n_skills": int(k),
        "train_n": int(len(train_idx)),
        "val_n": int(len(val_idx)),
        "test_n": int(len(test_idx)),
        "train_students": student_ids[train_idx].tolist(),
        "val_students": student_ids[val_idx].tolist(),
        "test_students": student_ids[test_idx].tolist(),
        "holdout_items_1based": list(FRAC20_HOLDOUT_ITEMS_1BASED),
        "holdout_item_names": item_names[hold].tolist(),
        "observed_item_names": item_names[obs_mask].tolist(),
        "skill_labels": skill_names.tolist(),
        "note": "Item parameters estimated on train students only, using all 20 items of those students. Val/test skill state uses only the 15 observed items; holdout items are never used to estimate state.",
    }
    (SPLIT_DIR / "frac20_splits.json").write_text(
        json.dumps(split_rec, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    x_train = x[train_idx]
    print("Fitting DINA / A-CDM / DINO / G-DINA / 2PL on", len(train_idx), "train students...", flush=True)
    fits = {}
    for fam in ("dina", "acdm", "dino", "gdina"):
        # A-CDM equal-share M-step is numerical; allow more EM iterations.
        max_iter = 400 if fam == "acdm" else 200
        fits[fam] = MD.fit_cdm(x_train, q, fam, max_iter=max_iter)
        print(
            f"  {fam}: iter={fits[fam].n_iter} converged={fits[fam].converged} "
            f"ll={fits[fam].train_loglik:.2f}"
            + (
                f" unstable_items={fits[fam].gdina_unstable_items}"
                if fam == "gdina"
                else ""
            ),
            flush=True,
        )
    irt = MD.fit_2pl(x_train)
    print(f"  2pl: converged={irt.converged} nll={irt.train_nll:.2f}", flush=True)

    item_rate = MD.item_margin(x_train)
    skill_rate = MD.skill_related_rates(x_train, q)

    def predict_split(idx):
        xs = x[idx]
        mask = np.broadcast_to(obs_mask, xs.shape)
        out = {}
        skill_p = {}
        for fam in ("dina", "acdm", "dino", "gdina"):
            gamma = MD.posterior_from_observed(fits[fam], xs, obs_mask)
            out[fam] = MD.predict_items(fits[fam], gamma)
            skill_p[fam] = MD.skill_posterior(fits[fam], gamma)
        theta = MD.map_theta(irt, xs, mask)
        out["irt_2pl"] = MD.predict_2pl(irt, theta)
        out["item_margin"] = np.broadcast_to(item_rate, xs.shape).copy()
        out["skill_related_train"] = np.broadcast_to(skill_rate, xs.shape).copy()
        out["skill_related_student"] = MD.student_skill_related(
            xs, q, mask, skill_rate
        )
        return out, skill_p

    print("Predicting val (state from observed items only)...", flush=True)
    val_preds, val_skills = predict_split(val_idx)
    print("Predicting test (once; state from observed items only)...", flush=True)
    test_preds, test_skills = predict_split(test_idx)

    # Equal-weight official starter (DINA+A-CDM). Computed after components,
    # but weights were pre-registered and not tuned on val or test.
    for store in (val_preds, test_preds):
        store["equal_dina_acdm"] = 0.5 * store["dina"] + 0.5 * store["acdm"]

    # Learn non-negative weights on VAL holdout only.
    val_y_hold = x[val_idx][:, hold].reshape(-1)
    val_comp = {k: val_preds[k][:, hold].reshape(-1) for k in val_preds}

    # Pre-registered learned-weight candidates: starter components first.
    starter_names = ["dina", "acdm"]
    w_starter = MD.learn_nonneg_weights(val_comp, val_y_hold, starter_names)
    val_preds["learned_dina_acdm"] = MD.mix_predict(
        {n: val_preds[n] for n in starter_names}, w_starter
    )

    # §3.1 addition decisions on VAL only (never on test).
    addition_log = []
    current_mix_names = ["dina", "acdm"]
    current_w = dict(w_starter)
    current_val_p = MD.mix_predict({n: val_preds[n] for n in current_mix_names}, current_w)
    current_ll = M.log_loss(val_y_hold, current_val_p[:, hold].reshape(-1))
    current_brier = M.brier(val_y_hold, current_val_p[:, hold].reshape(-1))
    current_ece = M.ece(val_y_hold, current_val_p[:, hold].reshape(-1))[0]

    def interpret_counts(p_mat, skill_p_mat, idx):
        ev = evidence_matrix(q, obs_mask)
        ev_mat = np.broadcast_to(ev, (len(idx), q.shape[1])).copy()
        req = np.tile(q[hold], (len(idx), 1))
        p = p_mat[:, hold].reshape(-1)
        ev_rows = np.repeat(ev_mat, len(hold), axis=0)
        return M.inconsistency_counts(p, req, ev_rows, HIGH_P_THRESHOLD)

    def skill_class(skill_p_mat, idx):
        return skill_class_on_holdout(
            skill_p_mat,
            x[idx][:, hold],
            q[hold],
            item_names[hold],
            skill_names,
        )

    base_incon = interpret_counts(current_val_p, val_skills["dina"], val_idx)
    # Use mean of DINA/A-CDM skill posteriors for the starter mix explanation.
    mix_skill_val = 0.5 * val_skills["dina"] + 0.5 * val_skills["acdm"]
    base_skill_cls = skill_class(mix_skill_val, val_idx)

    def maybe_add(name, p_mat, role, skill_p_for_check=None):
        nonlocal current_mix_names, current_w, current_val_p, current_ll, current_brier, current_ece
        # Try adding as an extra channel; re-learn weights on val.
        names = current_mix_names + [name]
        w = MD.learn_nonneg_weights(val_comp, val_y_hold, names)
        p_try = MD.mix_predict({n: val_preds[n] for n in names}, w)
        yv = val_y_hold
        pv = p_try[:, hold].reshape(-1)
        ll = M.log_loss(yv, pv)
        br = M.brier(yv, pv)
        ec = M.ece(yv, pv)[0]
        incon = interpret_counts(p_try, skill_p_for_check if skill_p_for_check is not None else mix_skill_val, val_idx)
        improved_pred = (ll < current_ll - 1e-6) or (ec < current_ece - 1e-6)
        # Brier should not worsen if we rely on ECE/logloss improvement only when adding 2PL etc.
        brier_not_worse = br <= current_brier + 1e-6
        incon_not_worse = (
            incon["high_p_no_evidence_on_any_required"]
            <= base_incon["high_p_no_evidence_on_any_required"]
            and incon["high_p_some_required_skill_has_zero_evidence"]
            <= base_incon["high_p_some_required_skill_has_zero_evidence"]
        )
        # 2PL / empirical must not harm explanation; 2PL is prediction-only.
        entered = False
        reason = ""
        if role == "empirical":
            entered = improved_pred and incon_not_worse and (w.get(name, 0) >= 0)
            reason = (
                "val log loss or ECE improved and interpretation did not worsen"
                if entered
                else "no val log loss/ECE gain, or interpretation worsened; kept as baseline only"
            )
        elif role == "prediction_channel":
            entered = improved_pred and incon_not_worse
            reason = (
                "val log loss or ECE improved and explanation inconsistency did not increase"
                if entered
                else "failed val addition rule (prediction or inconsistency); kept as baseline only"
            )
        elif role == "gdina":
            unstable = len(fits["gdina"].gdina_unstable_items) > 0
            extra = ll < current_ll - 1e-6
            entered = (not unstable) and extra
            reason = (
                "stable item params and extra val log-loss drop"
                if entered
                else (
                    f"G-DINA has shrunken cells on items {fits['gdina'].gdina_unstable_items}; "
                    "not added to mixer (3.1: unstable or no extra loss drop)"
                    if unstable
                    else "no extra val log-loss drop; kept as single-model baseline"
                )
            )
        elif role == "dino":
            # Default not added unless this (non-disjunctive) data somehow benefits.
            # frac20 fraction subtraction is conjunctive; default stay out.
            entered = False
            reason = "DINO default not added on conjunctive fraction-subtraction items (3.1 item 8)"
        else:
            entered = False
            reason = "not eligible"

        rec = {
            "candidate": name,
            "role": role,
            "entered_mixer": entered,
            "reason": reason,
            "val_log_loss": ll,
            "val_brier": br,
            "val_ece": ec,
            "current_val_log_loss": current_ll,
            "weights_if_added": w,
            "inconsistency": incon,
        }
        addition_log.append(rec)
        if entered:
            current_mix_names = names
            current_w = w
            current_val_p = p_try
            current_ll, current_brier, current_ece = ll, br, ec
            val_comp  # already has name
        return entered

    # Order 3.1:
    # 1 empirical (item_margin first; skill-related also considered as the other official baseline)
    maybe_add("item_margin", val_preds["item_margin"], "empirical")
    maybe_add("skill_related_train", val_preds["skill_related_train"], "empirical")
    maybe_add("skill_related_student", val_preds["skill_related_student"], "empirical")
    # 2 conjunctive KT / BKT: N/A, no time order
    addition_log.append(
        {
            "candidate": "conjunctive_kt_or_joint_bkt",
            "entered_mixer": False,
            "reason": "不适用：frac20 是横断测验，没有可用的作答时间顺序，学习率无法识别。",
        }
    )
    # 3 2PL
    maybe_add("irt_2pl", val_preds["irt_2pl"], "prediction_channel")
    # 4 NeuralCDM, 5 DKT: not implemented / N/A
    addition_log.append(
        {
            "candidate": "neuralcdm",
            "entered_mixer": False,
            "reason": "本次未实现。不凑泄漏或不稳定对照分数。536 名学生、20 题的横断样本对 NeuralCDM 也偏紧。",
        }
    )
    addition_log.append(
        {
            "candidate": "dkt",
            "entered_mixer": False,
            "reason": "不适用：没有作答时间顺序。",
        }
    )
    # 6 MS-DINA: no official strategy Q in this GDINA object
    addition_log.append(
        {
            "candidate": "ms_dina",
            "entered_mixer": False,
            "reason": "条件不足：GDINA 2.13.2 realdata_Tatsuoka1990 只提供 20×8 单策略 Q，没有官方策略行。不自行编造多策略 Q。",
        }
    )
    # 7 G-DINA
    maybe_add("gdina", val_preds["gdina"], "gdina")
    # 8 DINO
    maybe_add("dino", val_preds["dino"], "dino")

    # Rebuild learned extended mix from frozen val decisions, apply to val/test.
    val_preds["learned_extended"] = MD.mix_predict(
        {n: val_preds[n] for n in current_mix_names}, current_w
    )
    test_preds["learned_dina_acdm"] = MD.mix_predict(
        {n: test_preds[n] for n in starter_names}, w_starter
    )
    test_preds["learned_extended"] = MD.mix_predict(
        {n: test_preds[n] for n in current_mix_names}, current_w
    )

    # Optional Platt on val for official equal mix and learned mixes; keep
    # only if val log loss improves. Freeze for test.
    platt_log = {}
    for mname in ("equal_dina_acdm", "learned_dina_acdm", "learned_extended"):
        pv = val_preds[mname][:, hold].reshape(-1)
        a, b = MD.fit_platt(val_y_hold, pv)
        cal = MD.apply_platt(pv, a, b)
        keep = M.log_loss(val_y_hold, cal) < M.log_loss(val_y_hold, pv) - 1e-8
        platt_log[mname] = {
            "a": a,
            "b": b,
            "kept": keep,
            "val_log_loss_before": M.log_loss(val_y_hold, pv),
            "val_log_loss_after": M.log_loss(val_y_hold, cal),
        }
        if keep:
            val_preds[mname + "_calibrated"] = MD.apply_platt(val_preds[mname], a, b)
            test_preds[mname + "_calibrated"] = MD.apply_platt(test_preds[mname], a, b)

    # ---- TEST ONCE ----
    test_y = x[test_idx][:, hold].reshape(-1)
    test_sids = np.repeat(student_ids[test_idx], len(hold))
    model_order = [
        "dina",
        "acdm",
        "equal_dina_acdm",
        "learned_dina_acdm",
        "learned_extended",
        "equal_dina_acdm_calibrated",
        "learned_dina_acdm_calibrated",
        "learned_extended_calibrated",
        "item_margin",
        "skill_related_train",
        "skill_related_student",
        "dino",
        "gdina",
        "irt_2pl",
    ]
    test_metrics = {}
    test_p_store = {}
    ys_ref = None
    for name in model_order:
        if name not in test_preds:
            continue
        p = test_preds[name][:, hold].reshape(-1)
        test_p_store[name] = p
        summ, ys, ps = metrics_block(test_y, p, test_sids)
        test_metrics[name] = summ
        if ys_ref is None:
            ys_ref = ys

    # Interpretation on test (equal-weight official mix + components).
    ev = evidence_matrix(q, obs_mask)
    req = np.tile(q[hold], (len(test_idx), 1))
    ev_rows = np.repeat(np.broadcast_to(ev, (len(test_idx), k)), len(hold), axis=0)
    interpret = {}
    for name in ("dina", "acdm", "equal_dina_acdm", "learned_dina_acdm", "learned_extended", "irt_2pl", "gdina", "dino"):
        if name not in test_preds:
            continue
        p = test_preds[name][:, hold].reshape(-1)
        interpret[name] = M.inconsistency_counts(p, req, ev_rows, HIGH_P_THRESHOLD)

    # Skill classification on the single-skill holdout item (item 8 / A7).
    # Mix explanation uses average of DINA and A-CDM skill posteriors.
    test_mix_skill = 0.5 * test_skills["dina"] + 0.5 * test_skills["acdm"]
    skill_cls = {
        "dina": skill_class(test_skills["dina"], test_idx),
        "acdm": skill_class(test_skills["acdm"], test_idx),
        "equal_dina_acdm": skill_class(test_mix_skill, test_idx),
        "dino": skill_class(test_skills["dino"], test_idx),
        "gdina": skill_class(test_skills["gdina"], test_idx),
    }

    # Applicable baselines / components for "明显更好".
    applicable = [
        "dina",
        "acdm",
        "item_margin",
        "skill_related_train",
        "skill_related_student",
        "dino",
        "gdina",
        "irt_2pl",
    ]
    # BKT, conjunctive KT, DKT, NeuralCDM, MS-DINA are not applicable / not scored.

    def strongest(names):
        best = None
        best_ll = None
        for n in names:
            ll = test_metrics[n]["log_loss"]
            if best is None or ll < best_ll:
                best, best_ll = n, ll
        return best

    strongest_baseline = strongest(applicable)

    def judgment(mix_name):
        if mix_name not in test_metrics:
            return {"mix": mix_name, "明显更好": False, "reason": "mix not produced"}
        ll = test_metrics[mix_name]["log_loss"]
        br = test_metrics[mix_name]["brier"]
        ece_m = test_metrics[mix_name]["ece"]
        beats = {}
        all_better = True
        for n in applicable:
            better_ll = ll < test_metrics[n]["log_loss"] - 1e-12
            better_br = br < test_metrics[n]["brier"] - 1e-12
            beats[n] = {"better_log_loss": better_ll, "better_brier": better_br}
            if not (better_ll and better_br):
                all_better = False
        # also must beat the other mix components already in applicable
        ys, ps_mix = M.student_lists(test_sids, test_y, test_p_store[mix_name])
        ys, ps_base = M.student_lists(test_sids, test_y, test_p_store[strongest_baseline])
        d_ll = M.bootstrap_delta_ci(ys, ps_mix, ps_base, M.log_loss)
        d_br = M.bootstrap_delta_ci(ys, ps_mix, ps_base, M.brier)
        ece_base = test_metrics[strongest_baseline]["ece"]
        # "校准不比该最强基线明显更差": ECE not clearly worse (allow tiny slack)
        cal_not_worse = ece_m <= ece_base + 0.01
        # interpretation not worse than strongest baseline if available
        incon_mix = interpret.get(mix_name, {})
        incon_base = interpret.get(strongest_baseline, interpret.get("dina"))
        interp_ok = True
        interp_note = "compared on pre-registered inconsistency counts"
        if incon_mix and incon_base:
            interp_ok = (
                incon_mix["high_p_no_evidence_on_any_required"]
                <= incon_base["high_p_no_evidence_on_any_required"]
                and incon_mix["high_p_some_required_skill_has_zero_evidence"]
                <= incon_base["high_p_some_required_skill_has_zero_evidence"]
            )
        # skill classification: equal mix vs components, not vs 2PL (2PL has no skill cls)
        skill_ok = True
        if mix_name in skill_cls and "dina" in skill_cls:
            def acc_of(rows):
                if not rows:
                    return None
                return float(np.mean([r["classification_acc"] for r in rows]))

            mix_acc = acc_of(skill_cls[mix_name]) if mix_name in skill_cls else acc_of(skill_cls["equal_dina_acdm"])
            dina_acc = acc_of(skill_cls["dina"])
            acdm_acc = acc_of(skill_cls["acdm"])
            if mix_acc is not None and dina_acc is not None and acdm_acc is not None:
                skill_ok = mix_acc + 1e-12 >= min(dina_acc, acdm_acc) - 1e-6
        ci_ok = d_ll["mix_better_ci"] and d_br["mix_better_ci"]
        clearly = bool(all_better and ci_ok and cal_not_worse and interp_ok and skill_ok)
        return {
            "mix": mix_name,
            "明显更好": clearly,
            "beats_every_component_and_applicable_baseline": all_better,
            "beats_detail": beats,
            "strongest_applicable_baseline": strongest_baseline,
            "delta_log_loss_vs_strongest": d_ll,
            "delta_brier_vs_strongest": d_br,
            "calibration_not_clearly_worse": cal_not_worse,
            "mix_ece": ece_m,
            "baseline_ece": ece_base,
            "interpretation_not_worse": interp_ok,
            "skill_classification_not_worse": skill_ok,
            "note": "即使全部满足，结论也只限于本数据集和该预登记划分，不能推广为优于文献中所有模型。本演习不能回答在 GeoThink 上已经更好。",
        }

    judgments = {
        "equal_dina_acdm": judgment("equal_dina_acdm"),
        "learned_dina_acdm": judgment("learned_dina_acdm"),
        "learned_extended": judgment("learned_extended"),
    }
    for cal in ("equal_dina_acdm_calibrated", "learned_dina_acdm_calibrated", "learned_extended_calibrated"):
        if cal in test_metrics:
            judgments[cal] = judgment(cal)

    # Val metrics (for addition decisions only; not for claims).
    val_sids = np.repeat(student_ids[val_idx], len(hold))
    val_metrics = {}
    for name, pmat in val_preds.items():
        p = pmat[:, hold].reshape(-1)
        val_metrics[name] = M.summarize(val_y_hold, p)

    na_models = {
        "bkt": "不适用：无时间顺序",
        "conjunctive_kt": "不适用：无时间顺序",
        "dkt": "不适用：无时间顺序",
        "neuralcdm": "本次未实现，不提供对照分数",
        "ms_dina": "条件不足：无官方多策略 Q 行",
    }

    result = {
        "dataset": "frac20",
        "role": "有专家 Q 矩阵的静态 CDM 演习；无时间顺序。不是 GeoThink 学生作答。",
        "q_matrix_version": split_rec["q_matrix_version"],
        "provenance": prov,
        "split": {
            "seed": SEED,
            "train_n": int(len(train_idx)),
            "val_n": int(len(val_idx)),
            "test_n": int(len(test_idx)),
            "holdout_items_1based": list(FRAC20_HOLDOUT_ITEMS_1BASED),
            "holdout_item_names": item_names[hold].tolist(),
            "observed_item_n": int(obs_mask.sum()),
        },
        "train_fits": {
            fam: {
                "n_iter": fits[fam].n_iter,
                "converged": fits[fam].converged,
                "train_loglik": fits[fam].train_loglik,
                "s": None if fits[fam].s is None else fits[fam].s.tolist(),
                "g": None if fits[fam].g is None else fits[fam].g.tolist(),
                "gdina_unstable_items": fits[fam].gdina_unstable_items,
            }
            for fam in fits
        },
        "irt_2pl": {"converged": irt.converged, "a": irt.a.tolist(), "b": irt.b.tolist()},
        "learned_weights_dina_acdm": w_starter,
        "learned_weights_extended": current_w,
        "extended_mix_members": current_mix_names,
        "platt": platt_log,
        "addition_log_val_only": addition_log,
        "na_models": na_models,
        "formal_first_stage_mix": FORMAL_FIRST_STAGE_MIX,
        "val_metrics_not_for_claims": {
            k: {kk: vv for kk, vv in rec.items() if kk != "reliability"}
            for k, rec in val_metrics.items()
        },
        "test_metrics": {
            k: {kk: vv for kk, vv in rec.items() if kk != "reliability"}
            for k, rec in test_metrics.items()
        },
        "test_reliability": {
            k: rec["reliability"] for k, rec in test_metrics.items()
        },
        "interpretation_test": interpret,
        "skill_classification_test_single_skill_holdout": skill_cls,
        "independent_evidence_counts_by_skill": {
            str(skill_names[i]): int(ev[i]) for i in range(k)
        },
        "judgments_32": judgments,
        "bootstrap": {"n_boot": N_BOOT, "seed": BOOT_SEED, "sampling_unit": "student"},
        "superiority_claim_allowed_only_if_32_met": True,
    }

    out_path = LOG_DIR / "frac20_results.json"
    # Drop huge reliability in the compact log already separated.
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False, default=str), encoding="utf-8")

    # Also store predictions for audit (test only, compact).
    pred_path = LOG_DIR / "frac20_test_predictions.npz"
    np.savez_compressed(
        pred_path,
        y=test_y,
        student_ids=test_sids.astype(str),
        item_index=np.tile(hold, len(test_idx)),
        **{k: v for k, v in test_p_store.items()},
    )
    print("Wrote", out_path)
    print("Test log loss / Brier / ECE:")
    for k, rec in test_metrics.items():
        print(f"  {k:32s}  ll={rec['log_loss']:.5f}  brier={rec['brier']:.5f}  ece={rec['ece']:.5f}  auc={rec['auc']}")
    print("Judgments:")
    for k, rec in judgments.items():
        print(f"  {k}: 明显更好={rec['明显更好']}")
    return result


if __name__ == "__main__":
    main()
