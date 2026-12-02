"""CDM, 2PL, empirical, BKT, and linear-pool mixers for the public-data drill.

Item parameters are estimated only on training students. Skill state or
ability for val/test uses only allowed (non-holdout / already observed)
responses. Mixture weights and optional calibration are fit on validation
only.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logsumexp

from protocol import CLIP

Family = Literal["dina", "dino", "acdm", "gdina"]


def all_profiles(k: int) -> np.ndarray:
    m = 1 << k
    out = np.zeros((m, k), dtype=int)
    for i in range(m):
        for j in range(k):
            out[i, j] = (i >> (k - 1 - j)) & 1
    return out


def _clip(p: np.ndarray, eps: float = CLIP) -> np.ndarray:
    return np.clip(p, eps, 1.0 - eps)


def eta_dina(profiles: np.ndarray, q: np.ndarray) -> np.ndarray:
    # profiles (M,K), q (J,K) -> (M,J)
    req = q[None, :, :]
    has = profiles[:, None, :]
    ok = (has >= req) | (req == 0)
    return ok.all(axis=2).astype(float)


def eta_dino(profiles: np.ndarray, q: np.ndarray) -> np.ndarray:
    req = q[None, :, :]
    has = profiles[:, None, :]
    got = ((has == 1) & (req == 1)).any(axis=2)
    none = req.sum(axis=2) == 0
    return (got | none).astype(float)


def share_acdm(profiles: np.ndarray, q: np.ndarray) -> np.ndarray:
    req = q.sum(axis=1).astype(float)  # J
    req = np.where(req == 0, 1.0, req)
    num = profiles @ q.T  # M,J
    return num / req[None, :]


def reduced_codes(profiles: np.ndarray, q_row: np.ndarray) -> np.ndarray:
    skills = np.where(q_row == 1)[0]
    if len(skills) == 0:
        return np.zeros(len(profiles), dtype=int)
    bits = profiles[:, skills]
    weights = (1 << np.arange(len(skills) - 1, -1, -1))
    return (bits * weights).sum(axis=1).astype(int)


@dataclass
class CDMFit:
    family: str
    q: np.ndarray
    profiles: np.ndarray
    log_pi: np.ndarray
    s: np.ndarray | None = None
    g: np.ndarray | None = None
    # G-DINA: list of dicts per item {code: p, 'n_eff': ...}
    gdina_p: list[dict] | None = None
    gdina_unstable_items: list[int] = field(default_factory=list)
    n_iter: int = 0
    converged: bool = False
    train_loglik: float = 0.0


def irf_matrix(fit: CDMFit) -> np.ndarray:
    """P(X_j=1 | profile m), shape (M, J)."""
    profiles, q = fit.profiles, fit.q
    if fit.family == "dina":
        eta = eta_dina(profiles, q)
        p = fit.g[None, :] * (1.0 - eta) + (1.0 - fit.s[None, :]) * eta
    elif fit.family == "dino":
        eta = eta_dino(profiles, q)
        p = fit.g[None, :] * (1.0 - eta) + (1.0 - fit.s[None, :]) * eta
    elif fit.family == "acdm":
        sh = share_acdm(profiles, q)
        p = fit.g[None, :] + (1.0 - fit.s[None, :] - fit.g[None, :]) * sh
    elif fit.family == "gdina":
        j = q.shape[0]
        m = len(profiles)
        p = np.zeros((m, j))
        for jj in range(j):
            codes = reduced_codes(profiles, q[jj])
            table = fit.gdina_p[jj]
            p[:, jj] = np.array([table[int(c)] for c in codes], dtype=float)
    else:
        raise ValueError(fit.family)
    return _clip(p)


def _expected_complete_ll(gamma: np.ndarray, x: np.ndarray, p: np.ndarray) -> float:
    # gamma (n,M), x (n,J), p (M,J)
    lp = np.log(_clip(p))
    lq = np.log(_clip(1.0 - p))
    # sum_i sum_m gamma_im * sum_j [x log p + (1-x) log(1-p)]
    item = x @ lp.T + (1.0 - x) @ lq.T  # n,M
    return float(np.sum(gamma * item))


def _mstep_sg(
    gamma: np.ndarray,
    x: np.ndarray,
    eta: np.ndarray,
    s0: np.ndarray,
    g0: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    # Closed form for DINA/DINO: eta in {0,1}
    # gamma (n,M), x (n,J), eta (M,J)
    w = gamma.T @ np.ones(len(x))  # unused
    # expected masters for item j: sum_i sum_m gamma_im eta_mj
    em = gamma @ eta  # n,J  wait no: gamma (n,M) @ eta (M,J) -> n,J then sum n
    n_master = (gamma @ eta).sum(axis=0)
    n_non = (gamma @ (1.0 - eta)).sum(axis=0)
    # expected slips: masters with X=0
    slip_num = (gamma @ eta * (1.0 - x)).sum(axis=0)
    guess_num = (gamma @ (1.0 - eta) * x).sum(axis=0)
    s = np.divide(slip_num, n_master, out=np.full_like(s0, 0.15), where=n_master > 1e-8)
    g = np.divide(guess_num, n_non, out=np.full_like(g0, 0.15), where=n_non > 1e-8)
    s = np.clip(s, 0.01, 0.49)
    g = np.clip(g, 0.01, 0.49)
    # enforce 1-s > g (monotonicity)
    clash = (1.0 - s) <= g
    if np.any(clash):
        mid = 0.5 * ((1.0 - s) + g)
        s = np.where(clash, np.clip(1.0 - mid - 0.02, 0.01, 0.49), s)
        g = np.where(clash, np.clip(mid - 0.02, 0.01, 0.49), g)
    return s, g


def _mstep_acdm(gamma: np.ndarray, x: np.ndarray, share: np.ndarray, s0, g0):
    n, j = x.shape
    s = s0.copy()
    g = g0.copy()
    for jj in range(j):
        sh = share[:, jj]  # M
        # unique shares
        gj = float(g0[jj])
        sj = float(s0[jj])

        def nll(uv):
            u, v = uv
            p = np.clip(u + v * sh, CLIP, 1.0 - CLIP)  # M
            lp = np.log(p)
            lq = np.log(1.0 - p)
            # sum_i sum_m gamma_im [x_ij log p_m + (1-x) log(1-p)]
            # = sum_m (sum_i gamma_im x_ij) log p_m + (sum_i gamma_im (1-x)) log(1-p)
            w_pos = gamma.T @ x[:, jj]  # M
            w_neg = gamma.T @ (1.0 - x[:, jj])
            return -float(w_pos @ lp + w_neg @ lq)

        u0 = gj
        v0 = max(1.0 - sj - gj, 0.02)
        bounds = [(0.01, 0.49), (0.02, 0.97)]

        def cons(uv):
            return 0.98 - uv[0] - uv[0] * 0 - uv[1]

        res = minimize(
            nll,
            np.array([u0, v0]),
            method="L-BFGS-B",
            bounds=bounds,
        )
        u, v = res.x
        if u + v >= 0.99:
            v = max(0.02, 0.98 - u)
        g[jj] = float(np.clip(u, 0.01, 0.49))
        s[jj] = float(np.clip(1.0 - u - v, 0.01, 0.49))
    return s, g


def _mstep_gdina(gamma, x, profiles, q, item_means):
    j = x.shape[1]
    tables = []
    unstable = []
    for jj in range(j):
        codes = reduced_codes(profiles, q[jj])
        uniq = np.unique(codes)
        table = {}
        for c in uniq:
            msk = codes == c
            w = gamma[:, msk].sum(axis=1)  # n
            den = float(w.sum())
            num = float((w * x[:, jj]).sum())
            if den < 5.0:
                unstable.append(int(jj))
                # shrink toward item mean
                p = (num + 2.0 * item_means[jj]) / (den + 2.0)
            else:
                p = num / den
            table[int(c)] = float(np.clip(p, CLIP, 1.0 - CLIP))
        tables.append(table)
    return tables, sorted(set(unstable))


def _enforce_gdina_monotonicity(tables, q, profiles):
    """If code A is a subset of code B, require p_A <= p_B (average violations)."""
    out = []
    for jj, table in enumerate(tables):
        skills = np.where(q[jj] == 1)[0]
        if len(skills) == 0:
            out.append(dict(table))
            continue
        codes = sorted(table.keys())
        p = dict(table)
        # a few passes of pairwise repair
        for _ in range(len(skills) + 2):
            changed = False
            for c1 in codes:
                for c2 in codes:
                    if c1 == c2:
                        continue
                    # bits of c1 subset of c2?
                    if (c1 & c2) == c1 and p[c1] > p[c2]:
                        mid = 0.5 * (p[c1] + p[c2])
                        p[c1] = mid
                        p[c2] = mid
                        changed = True
            if not changed:
                break
        out.append({c: float(np.clip(v, CLIP, 1.0 - CLIP)) for c, v in p.items()})
    return out


def fit_cdm(
    x: np.ndarray,
    q: np.ndarray,
    family: Family,
    max_iter: int = 200,
    tol: float = 1e-6,
) -> CDMFit:
    x = np.asarray(x, dtype=float)
    q = np.asarray(q, dtype=int)
    n, j = x.shape
    k = q.shape[1]
    profiles = all_profiles(k)
    m = len(profiles)
    log_pi = np.full(m, -np.log(m))
    s = np.full(j, 0.15)
    g = np.full(j, 0.15)
    item_means = x.mean(axis=0)
    gdina_p = None
    if family == "gdina":
        # Uniform-class + item-mean init is a fixed point (every class gets the
        # same p, posterior stays uniform). Warm-start from a fitted DINA IRF
        # so reduced classes begin at a conjunctive pattern, then G-DINA can
        # freely move. Apply monotonicity after each M-step.
        warm = fit_cdm(x, q, "dina", max_iter=max_iter, tol=tol)
        p_warm = irf_matrix(warm)
        gdina_p = []
        for jj in range(j):
            codes = reduced_codes(profiles, q[jj])
            table = {}
            for c in np.unique(codes):
                table[int(c)] = float(p_warm[codes == c, jj].mean())
            gdina_p.append(table)
        gdina_p = _enforce_gdina_monotonicity(gdina_p, q, profiles)
        # reuse DINA pi as well
        log_pi = warm.log_pi.copy()
    fit = CDMFit(
        family=family,
        q=q,
        profiles=profiles,
        log_pi=log_pi,
        s=s,
        g=g,
        gdina_p=gdina_p,
    )
    prev_ll = -np.inf
    converged = False
    n_iter = 0
    for n_iter in range(1, max_iter + 1):
        p = irf_matrix(fit)  # M,J
        # log P(x_i | m)
        log_lik = x @ np.log(_clip(p)).T + (1.0 - x) @ np.log(_clip(1.0 - p)).T
        log_post = log_lik + fit.log_pi[None, :]
        log_post = log_post - logsumexp(log_post, axis=1, keepdims=True)
        gamma = np.exp(log_post)
        # pi
        pi = gamma.mean(axis=0) + 1e-8
        pi = pi / pi.sum()
        fit.log_pi = np.log(pi)
        if family in ("dina", "dino"):
            eta = eta_dina(profiles, q) if family == "dina" else eta_dino(profiles, q)
            fit.s, fit.g = _mstep_sg(gamma, x, eta, fit.s, fit.g)
        elif family == "acdm":
            sh = share_acdm(profiles, q)
            fit.s, fit.g = _mstep_acdm(gamma, x, sh, fit.s, fit.g)
        elif family == "gdina":
            fit.gdina_p, fit.gdina_unstable_items = _mstep_gdina(
                gamma, x, profiles, q, item_means
            )
            fit.gdina_p = _enforce_gdina_monotonicity(fit.gdina_p, q, profiles)
        ll = float(
            np.sum(logsumexp(log_lik + fit.log_pi[None, :], axis=1))
        )
        if abs(ll - prev_ll) < tol * max(1.0, abs(ll)):
            converged = True
            prev_ll = ll
            break
        prev_ll = ll
    fit.n_iter = n_iter
    fit.converged = converged
    fit.train_loglik = prev_ll
    return fit


def posterior_from_observed(
    fit: CDMFit, x_obs: np.ndarray, obs_mask: np.ndarray
) -> np.ndarray:
    """x_obs (n,J), obs_mask (J,) or (n,J). Returns gamma (n,M)."""
    x_obs = np.asarray(x_obs, dtype=float)
    p = irf_matrix(fit)
    if obs_mask.ndim == 1:
        mask = obs_mask[None, :]
    else:
        mask = obs_mask
    lp = np.log(_clip(p))
    lq = np.log(_clip(1.0 - p))
    # only observed items contribute
    # log_lik_im = sum_j mask_ij * (x log p + (1-x) log(1-p))
    log_lik = (x_obs * mask) @ lp.T + ((1.0 - x_obs) * mask) @ lq.T
    log_post = log_lik + fit.log_pi[None, :]
    log_post = log_post - logsumexp(log_post, axis=1, keepdims=True)
    return np.exp(log_post)


def predict_items(fit: CDMFit, gamma: np.ndarray, item_index: np.ndarray | None = None) -> np.ndarray:
    p = irf_matrix(fit)  # M,J
    pred = gamma @ p  # n,J
    if item_index is None:
        return pred
    return pred[:, item_index]


def skill_posterior(fit: CDMFit, gamma: np.ndarray) -> np.ndarray:
    return gamma @ fit.profiles.astype(float)  # n,K


# ----- empirical baselines -----


def item_margin(x_train: np.ndarray) -> np.ndarray:
    return x_train.mean(axis=0)


def skill_related_rates(x_train: np.ndarray, q: np.ndarray) -> np.ndarray:
    """For item j, mean of train rates of items that share at least one skill."""
    j = q.shape[0]
    rates = x_train.mean(axis=0)
    out = np.zeros(j)
    for jj in range(j):
        share = (q @ q[jj] > 0) & (np.arange(j) != jj)
        if not np.any(share):
            out[jj] = rates[jj]
        else:
            out[jj] = rates[share].mean()
    return out


def student_skill_related(
    x: np.ndarray,
    q: np.ndarray,
    obs_mask: np.ndarray,
    fallback: np.ndarray,
) -> np.ndarray:
    """Student mean on observed items that share a skill with the target.

    x, obs_mask: (n,J). Returns (n,J) predictions (fallback if no overlap).
    """
    n, j = x.shape
    out = np.broadcast_to(fallback, (n, j)).copy()
    related = (q @ q.T) > 0
    np.fill_diagonal(related, False)
    for i in range(n):
        observed = np.where(obs_mask[i])[0]
        if len(observed) == 0:
            continue
        for jj in range(j):
            use = [t for t in observed if related[jj, t]]
            if use:
                out[i, jj] = x[i, use].mean()
    return out


# ----- 2PL -----


@dataclass
class IRT2PL:
    a: np.ndarray
    b: np.ndarray
    train_nll: float = 0.0
    converged: bool = False


def _softplus(z):
    return np.where(z > 30, z, np.log1p(np.exp(np.clip(z, -30, 30))))


def fit_2pl(x: np.ndarray, max_iter: int = 200) -> IRT2PL:
    """Joint MAP: theta ~ N(0,1), log a unconstrained, b unconstrained."""
    x = np.asarray(x, dtype=float)
    n, j = x.shape
    # init: a=1, b = -logit(mean), theta=0
    means = np.clip(x.mean(axis=0), 0.05, 0.95)
    a_raw = np.zeros(j)
    b = -np.log(means / (1.0 - means))
    theta = np.zeros(n)

    def pack():
        return np.concatenate([a_raw, b, theta])

    def unpack(v):
        ar, bb, th = v[:j], v[j : 2 * j], v[2 * j :]
        aa = 0.2 + _softplus(ar)  # a > 0.2
        return aa, bb, th

    def nll(v):
        aa, bb, th = unpack(v)
        # p_ij = expit(a_j * (theta_i - b_j))
        logits = th[:, None] * aa[None, :] - bb[None, :] * aa[None, :]
        p = expit(np.clip(logits, -30, 30))
        p = _clip(p)
        ll = x * np.log(p) + (1.0 - x) * np.log(1.0 - p)
        prior_th = 0.5 * np.sum(th ** 2)
        # weak prior on a around 1, b around 0
        prior_a = 0.5 * np.sum(((aa - 1.0) / 1.5) ** 2)
        prior_b = 0.5 * np.sum((bb / 3.0) ** 2)
        return float(-np.sum(ll) + prior_th + prior_a + prior_b)

    v0 = pack()
    res = minimize(nll, v0, method="L-BFGS-B", options={"maxiter": max_iter})
    aa, bb, _ = unpack(res.x)
    return IRT2PL(a=aa, b=bb, train_nll=float(res.fun), converged=bool(res.success))


def map_theta(irt: IRT2PL, x: np.ndarray, obs_mask: np.ndarray) -> np.ndarray:
    """MAP theta from observed items only. x, obs_mask (n,J)."""
    x = np.asarray(x, dtype=float)
    mask = np.asarray(obs_mask, dtype=bool)
    n, j = x.shape
    thetas = np.zeros(n)
    a, b = irt.a, irt.b
    for i in range(n):
        m = mask[i]
        if not np.any(m):
            thetas[i] = 0.0
            continue
        yi = x[i, m]
        ai = a[m]
        bi = b[m]

        def nll(th):
            t = float(th[0])
            logits = ai * (t - bi)
            p = _clip(expit(np.clip(logits, -30, 30)))
            ll = yi * np.log(p) + (1.0 - yi) * np.log(1.0 - p)
            return float(-np.sum(ll) + 0.5 * t * t)

        res = minimize(nll, np.array([0.0]), method="L-BFGS-B")
        thetas[i] = float(res.x[0])
    return thetas


def predict_2pl(irt: IRT2PL, theta: np.ndarray, item_index=None) -> np.ndarray:
    logits = theta[:, None] * irt.a[None, :] - irt.b[None, :] * irt.a[None, :]
    p = _clip(expit(np.clip(logits, -30, 30)))
    if item_index is None:
        return p
    return p[:, item_index]


# ----- linear pool + optional Platt -----


def learn_nonneg_weights(preds: dict[str, np.ndarray], y: np.ndarray, names: list[str]) -> dict:
    y = np.asarray(y, dtype=float)
    mats = np.column_stack([_clip(preds[n]) for n in names])  # N, C

    def nll(z):
        # softmax -> simplex
        w = np.exp(z - z.max())
        w = w / w.sum()
        p = _clip(mats @ w)
        return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))

    z0 = np.zeros(len(names))
    res = minimize(nll, z0, method="L-BFGS-B")
    w = np.exp(res.x - res.x.max())
    w = w / w.sum()
    return {names[i]: float(w[i]) for i in range(len(names))}


def mix_predict(preds: dict[str, np.ndarray], weights: dict[str, float]) -> np.ndarray:
    acc = None
    for name, w in weights.items():
        cur = w * np.asarray(preds[name], dtype=float)
        acc = cur if acc is None else acc + cur
    return _clip(acc)


def fit_platt(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    y = np.asarray(y, dtype=float)
    z = np.log(_clip(p) / _clip(1.0 - p))

    def nll(ab):
        a, b = ab
        pp = _clip(expit(np.clip(a * z + b, -30, 30)))
        return float(-np.mean(y * np.log(pp) + (1.0 - y) * np.log(1.0 - pp)))

    res = minimize(nll, np.array([1.0, 0.0]), method="L-BFGS-B")
    return float(res.x[0]), float(res.x[1])


def apply_platt(p: np.ndarray, a: float, b: float) -> np.ndarray:
    z = np.log(_clip(p) / _clip(1.0 - p))
    return _clip(expit(np.clip(a * z + b, -30, 30)))


# ----- BKT (for sequential datasets only) -----


@dataclass
class BKTSkill:
    skill: str
    p_l0: float
    p_t: float
    p_g: float
    p_s: float
    n_train_obs: int = 0


def _bkt_predict_and_update(p_l: float, y: int, p_t: float, p_g: float, p_s: float):
    p_correct = p_l * (1.0 - p_s) + (1.0 - p_l) * p_g
    # posterior mastery after observing y
    if y == 1:
        num = p_l * (1.0 - p_s)
        den = p_correct
    else:
        num = p_l * p_s
        den = 1.0 - p_correct
    p_l_post = num / max(den, CLIP)
    p_l_next = p_l_post + (1.0 - p_l_post) * p_t
    return p_correct, p_l_next


def fit_bkt_skill(sequences: list[np.ndarray], max_iter: int = 50) -> BKTSkill:
    """Simple EM / numerical ML on independent 0/1 sequences for one skill."""
    # flatten init
    all_len = sum(len(s) for s in sequences)
    if all_len == 0:
        return BKTSkill("?", 0.3, 0.1, 0.2, 0.1, 0)

    def nll(v):
        # v in R^4, map to (0.01, 0.99)
        p_l0, p_t, p_g, p_s = 0.01 + 0.98 * expit(v)
        ll = 0.0
        for seq in sequences:
            p_l = p_l0
            for y in seq:
                p_corr, p_l = _bkt_predict_and_update(p_l, int(y), p_t, p_g, p_s)
                p_corr = min(max(p_corr, CLIP), 1.0 - CLIP)
                ll += np.log(p_corr) if y == 1 else np.log(1.0 - p_corr)
        return -float(ll)

    v0 = np.array([0.0, -1.5, -1.0, -1.5])  # roughly 0.5, 0.18, 0.27, 0.18
    res = minimize(nll, v0, method="L-BFGS-B", options={"maxiter": max_iter})
    p_l0, p_t, p_g, p_s = 0.01 + 0.98 * expit(res.x)
    return BKTSkill(
        skill="?",
        p_l0=float(p_l0),
        p_t=float(p_t),
        p_g=float(p_g),
        p_s=float(p_s),
        n_train_obs=int(all_len),
    )


def bkt_walk_forward(params: BKTSkill, seq: np.ndarray) -> np.ndarray:
    preds = np.empty(len(seq), dtype=float)
    p_l = params.p_l0
    for t, y in enumerate(seq):
        p_corr, p_l = _bkt_predict_and_update(
            p_l, int(y), params.p_t, params.p_g, params.p_s
        )
        preds[t] = p_corr
    return preds



def fit_bkt_padded(
    y: np.ndarray,
    mask: np.ndarray,
    max_iter: int = 80,
    learn: bool = True,
) -> BKTSkill:
    """Vectorized BKT (or static mastery if learn=False) on padded sequences.

    y, mask: (N, T) float/bool. mask True = real observation.
    """
    y = np.asarray(y, dtype=float)
    mask = np.asarray(mask, dtype=bool)
    n_obs = int(mask.sum())
    if n_obs == 0:
        return BKTSkill("?", 0.3, 0.1, 0.2, 0.1, 0)

    def nll(v):
        if learn:
            p_l0, p_t, p_g, p_s = 0.01 + 0.98 * expit(v)
        else:
            p_l0, p_g, p_s = 0.01 + 0.98 * expit(v)
            p_t = 0.0
        p_l = np.full(y.shape[0], p_l0, dtype=float)
        ll = 0.0
        t_max = y.shape[1]
        for t in range(t_max):
            m = mask[:, t]
            if not np.any(m):
                continue
            p_corr = p_l * (1.0 - p_s) + (1.0 - p_l) * p_g
            p_corr = np.clip(p_corr, CLIP, 1.0 - CLIP)
            yt = y[:, t]
            ll += float(
                np.sum(
                    m
                    * (yt * np.log(p_corr) + (1.0 - yt) * np.log(1.0 - p_corr))
                )
            )
            # update
            num = np.where(yt == 1.0, p_l * (1.0 - p_s), p_l * p_s)
            den = np.where(yt == 1.0, p_corr, 1.0 - p_corr)
            p_l_post = num / np.clip(den, CLIP, None)
            p_l = p_l_post + (1.0 - p_l_post) * p_t
            # students without an observation at t keep previous p_l
            p_l = np.where(m, p_l, p_l)  # already only updated from previous which is correct
            # Wait: we always computed update even for masked-out rows using yt=0/garbage.
            # Re-do: store previous and write back only where m.
        return -ll

    # The loop above incorrectly updates unmasked rows. Use a correct version:
    def nll_correct(v):
        if learn:
            p_l0, p_t, p_g, p_s = 0.01 + 0.98 * expit(v)
        else:
            p_l0, p_g, p_s = 0.01 + 0.98 * expit(v)
            p_t = 0.0
        p_l = np.full(y.shape[0], p_l0, dtype=float)
        ll = 0.0
        t_max = y.shape[1]
        for t in range(t_max):
            m = mask[:, t]
            if not np.any(m):
                continue
            p_corr = p_l * (1.0 - p_s) + (1.0 - p_l) * p_g
            p_corr = np.clip(p_corr, CLIP, 1.0 - CLIP)
            yt = y[:, t]
            ll += float(
                np.sum(
                    np.where(
                        m,
                        yt * np.log(p_corr) + (1.0 - yt) * np.log(1.0 - p_corr),
                        0.0,
                    )
                )
            )
            num = np.where(yt == 1.0, p_l * (1.0 - p_s), p_l * p_s)
            den = np.where(yt == 1.0, p_corr, 1.0 - p_corr)
            p_l_post = num / np.clip(den, CLIP, None)
            p_l_next = p_l_post + (1.0 - p_l_post) * p_t
            p_l = np.where(m, p_l_next, p_l)
        return -ll

    if learn:
        v0 = np.array([0.0, -1.5, -1.0, -1.5])
    else:
        v0 = np.array([0.0, -1.0, -1.5])
    res = minimize(nll_correct, v0, method="L-BFGS-B", options={"maxiter": max_iter})
    if learn:
        p_l0, p_t, p_g, p_s = 0.01 + 0.98 * expit(res.x)
    else:
        p_l0, p_g, p_s = 0.01 + 0.98 * expit(res.x)
        p_t = 0.0
    return BKTSkill(
        skill="?",
        p_l0=float(p_l0),
        p_t=float(p_t),
        p_g=float(p_g),
        p_s=float(p_s),
        n_train_obs=n_obs,
    )


def pad_sequences(seqs: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    if not seqs:
        return np.zeros((0, 0)), np.zeros((0, 0), dtype=bool)
    t = max(len(s) for s in seqs)
    y = np.zeros((len(seqs), t), dtype=float)
    mask = np.zeros((len(seqs), t), dtype=bool)
    for i, s in enumerate(seqs):
        L = len(s)
        if L == 0:
            continue
        y[i, :L] = s
        mask[i, :L] = True
    return y, mask
