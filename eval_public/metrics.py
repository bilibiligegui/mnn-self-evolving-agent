"""Primary metrics (log loss, Brier) plus ECE, AUC, and student bootstrap."""

from __future__ import annotations

from typing import Callable, Sequence

import numpy as np

from protocol import CLIP, HIGH_P_THRESHOLD, N_BOOT, BOOT_SEED


def _clip(p: np.ndarray, eps: float = CLIP) -> np.ndarray:
    return np.clip(np.asarray(p, dtype=float), eps, 1.0 - eps)


def log_loss(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y, dtype=float)
    p = _clip(p)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def brier(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    return float(np.mean((p - y) ** 2))


def ece(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    y = np.asarray(y, dtype=float)
    p = _clip(p)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.digitize(p, bins[1:-1], right=False)
    total = len(y)
    err = 0.0
    reliability = []
    for b in range(n_bins):
        m = idx == b
        if not np.any(m):
            reliability.append(
                {"bin": b, "n": 0, "conf": None, "acc": None}
            )
            continue
        conf = float(p[m].mean())
        acc = float(y[m].mean())
        n = int(m.sum())
        err += n * abs(acc - conf)
        reliability.append({"bin": b, "n": n, "conf": conf, "acc": acc})
    return float(err / total), reliability


def auc(y: np.ndarray, p: np.ndarray) -> float | None:
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    n_pos = int(y.sum())
    n_neg = int(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(p)
    ranks = np.empty(len(p), dtype=float)
    ranks[order] = np.arange(1, len(p) + 1, dtype=float)
    # Average ranks for ties.
    # (Simple midrank via unique scan.)
    _, inv, counts = np.unique(p, return_inverse=True, return_counts=True)
    start = 0
    mid = np.empty(len(counts), dtype=float)
    for i, c in enumerate(counts):
        # ranks are 1..n in argsort order; midrank of this value group
        mid[i] = 0.5 * (start + 1 + start + c)
        start += c
    # unique is sorted by p, which matches increasing rank assignment
    # Rebuild midranks in original order:
    # easier: sort y by p and use Mann–Whitney
    order = np.argsort(p)
    y_s = y[order]
    p_s = p[order]
    # midranks
    ranks = np.zeros(len(p), dtype=float)
    i = 0
    r = 1
    while i < len(p):
        j = i + 1
        while j < len(p) and p_s[j] == p_s[i]:
            j += 1
        midrank = 0.5 * (r + r + (j - i) - 1)
        ranks[i:j] = midrank
        r += j - i
        i = j
    sum_pos = float(ranks[y_s == 1].sum())
    u = sum_pos - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))


def summarize(y: np.ndarray, p: np.ndarray) -> dict:
    ece_val, reliability = ece(y, p)
    return {
        "n": int(len(y)),
        "log_loss": log_loss(y, p),
        "brier": brier(y, p),
        "ece": ece_val,
        "auc": auc(y, p),
        "mean_p": float(np.mean(p)),
        "mean_y": float(np.mean(y)),
        "reliability": reliability,
    }


def student_lists(
    student_ids: Sequence, y: np.ndarray, p: np.ndarray
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    student_ids = np.asarray(student_ids)
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    ys, ps = [], []
    for s in np.unique(student_ids):
        m = student_ids == s
        ys.append(y[m])
        ps.append(p[m])
    return ys, ps


def bootstrap_ci(
    ys: list[np.ndarray],
    ps: list[np.ndarray],
    fn: Callable[[np.ndarray, np.ndarray], float],
    n_boot: int = N_BOOT,
    seed: int = BOOT_SEED,
) -> dict:
    rng = np.random.default_rng(seed)
    n = len(ys)
    stats = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        y = np.concatenate([ys[i] for i in idx])
        p = np.concatenate([ps[i] for i in idx])
        stats[b] = fn(y, p)
    point = fn(np.concatenate(ys), np.concatenate(ps))
    return {
        "point": float(point),
        "mean_boot": float(stats.mean()),
        "ci95": [float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))],
    }


def bootstrap_delta_ci(
    ys: list[np.ndarray],
    ps_mix: list[np.ndarray],
    ps_base: list[np.ndarray],
    fn: Callable[[np.ndarray, np.ndarray], float],
    n_boot: int = N_BOOT,
    seed: int = BOOT_SEED,
) -> dict:
    """Positive delta means the mix has a lower (better) score than the baseline."""
    rng = np.random.default_rng(seed)
    n = len(ys)
    stats = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        y = np.concatenate([ys[i] for i in idx])
        pm = np.concatenate([ps_mix[i] for i in idx])
        pb = np.concatenate([ps_base[i] for i in idx])
        stats[b] = fn(y, pb) - fn(y, pm)
    y_all = np.concatenate(ys)
    point = fn(y_all, np.concatenate(ps_base)) - fn(y_all, np.concatenate(ps_mix))
    lo, hi = float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))
    return {
        "point": float(point),
        "mean_boot": float(stats.mean()),
        "ci95": [lo, hi],
        "excludes_zero": bool(lo > 0 or hi < 0),
        "mix_better_ci": bool(lo > 0),
    }


def macro_student(ys: list[np.ndarray], ps: list[np.ndarray], fn) -> float:
    return float(np.mean([fn(y, p) for y, p in zip(ys, ps)]))


def inconsistency_counts(
    p: np.ndarray,
    required: np.ndarray,
    evidence: np.ndarray,
    threshold: float = HIGH_P_THRESHOLD,
) -> dict:
    """required, evidence: (n, K). evidence is independent-evidence counts."""
    p = np.asarray(p, dtype=float)
    required = np.asarray(required, dtype=int)
    evidence = np.asarray(evidence, dtype=int)
    high = p >= threshold
    ev_on_req = np.where(required == 1, evidence, 0)
    no_ev_all = high & (required.sum(axis=1) > 0) & (ev_on_req.sum(axis=1) == 0)
    any_missing = high & (required == 1).any(axis=1) & (
        ((required == 1) & (evidence == 0)).any(axis=1)
    )
    return {
        "n": int(len(p)),
        "n_high_p": int(high.sum()),
        "high_p_no_evidence_on_any_required": int(no_ev_all.sum()),
        "high_p_some_required_skill_has_zero_evidence": int(any_missing.sum()),
        "threshold": threshold,
    }
