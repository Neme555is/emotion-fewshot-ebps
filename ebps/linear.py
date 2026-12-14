# -*- coding: utf-8 -*-
"""EBPS and the linear comparators.

EBPS (empirical-Bayes prototype shrinkage):
    Delta_hat = (1 - kappa_K) * dbar + kappa_K * Delta_t,   kappa_K = tau2 / (tau2 + c * 2 * sigma2 / K)
    w = (Sigma + rho * mu * I)^-1 Delta_hat,                mu = tr(Sigma) / d
    s(x) = w^T [x - (1/2 - p+) Delta_hat]; a trial is labeled positive when s > 0.
On FACED p+ = 1/2, so the threshold term vanishes. (rho, c) is chosen per K on the inner targets.

Comparators: the population model (logistic regression on all source trials), MAP calibration (logistic
regression on the calibration trials with an isotropic Gaussian prior centered at the population model, after
Jayaram et al.), fixed kappa on a grid, and leave-one-pair-out cross-validation of kappa on the calibration trials
(after Lotte and Guan).
"""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from . import config


def kappa(tau2, sigma2, K, c):
    return tau2 / (tau2 + c * 2 * sigma2 / K)


def proto_diff(Xc, yc):
    return Xc[yc == 1].mean(0) - Xc[yc == 0].mean(0)


def apply_p(P, v):
    return v if P is None else P @ v


def shrunk_proto(src, pool, T, Xc, yc, c):
    """Delta_hat of EBPS for the calibration trials (Xc, yc)."""
    st = src.proto(pool, T)
    kap = kappa(src.tau2(pool, T), st['sigma2'], len(yc) // 2, c)
    return (1 - kap) * st['dbar'] + kap * (Xc[yc == 1].mean(0) - Xc[yc == 0].mean(0))


def ebps_score(src, pool, T, Xc, yc, Xt, rho, c):
    """Scores of the test trials Xt (FACED, no threshold term)."""
    m = shrunk_proto(src, pool, T, Xc, yc, c)
    if rho == 0:
        return Xt @ (src.proto(pool, T)['P_lw'] @ m)
    if np.isinf(rho):
        return Xt @ m
    return Xt @ (src.precision(pool, T, rho) @ m)


def kappa_score(P, dbar, dt, kap, Xt):
    """Fixed kappa: w = P [(1 - kappa) dbar + kappa Delta_t]; P = None is the identity."""
    return Xt @ apply_p(P, (1 - kap) * dbar + kap * dt)


def loo_kappa(P, dbar, Xc, yc, grid=config.KAPPA_GRID):
    """Leave-one-pair-out choice of kappa on the calibration trials (K >= 2).

    Each fold leaves out one positive and one negative trial; ties are broken by the summed margin and then by
    the smaller kappa.
    """
    i1, i0 = np.where(yc == 1)[0], np.where(yc == 0)[0]
    K = len(i1)
    assert K == len(i0) and K >= 2
    a = apply_p(P, dbar)
    best = None
    sc_acc = np.zeros(len(grid))
    sc_mar = np.zeros(len(grid))
    for i in range(K):
        keep1, keep0 = np.delete(i1, i), np.delete(i0, i)
        dt = Xc[keep1].mean(0) - Xc[keep0].mean(0)
        b = apply_p(P, dt - dbar)
        xo, yo = Xc[[i1[i], i0[i]]], np.array([1.0, -1.0])
        for j, kap in enumerate(grid):
            w = a + kap * b
            s = xo @ w
            sc_acc[j] += float(((s > 0) == (yo > 0)).sum())
            sc_mar[j] += float((yo * s).sum() / np.linalg.norm(w))
    for j, kap in enumerate(grid):
        key = (sc_acc[j], sc_mar[j], -kap)
        if best is None or key > best[0]:
            best = (key, kap)
    return best[1]


# ── MAP calibration ───────────────────────────────────────────────────────────
def _ce_objective(theta, F, o, y, c=1.0):
    """c * sum softplus(-s * l) + 0.5 * ||D||^2 with l = o + F D + b and s = 2y - 1; b is not penalized."""
    d = F.shape[1]
    D, b = theta[:d], theta[d]
    s = 2.0 * y - 1.0
    m = -s * (o + F @ D + b)
    g_l = c * (-s * expit(m))
    f = c * np.logaddexp(0.0, m).sum() + 0.5 * D @ D
    return f, np.concatenate([F.T @ g_l + D, [g_l.sum()]])


def anchored_fit(F, o, y, c=1.0):
    """Logistic regression with offset o (logits of the prior mean) and an L2 penalty on the deviation."""
    r = minimize(_ce_objective, np.zeros(F.shape[1] + 1), args=(F, o, y.astype(float), c), jac=True,
                 method='L-BFGS-B', options=dict(maxiter=5000, gtol=1e-7, ftol=1e-12))
    return r.x[:-1], r.x[-1]


def map_fit(Fp, o, y):
    """min sum softplus(-s (o + Fp v + b)) + 0.5 ||v||^2; v lies in the row space of Fp (solved after a QR step)."""
    Q, R = np.linalg.qr(Fp.T)
    c, b = anchored_fit(R.T, o, y)
    return Q @ c, b


def map_score(Xc, yc, Xt, mu, beta):
    """MAP calibration with prior N(mu, beta * I) on the weights: w = mu + sqrt(beta) v."""
    v, b = map_fit(np.sqrt(beta) * Xc, Xc @ mu, yc.astype(float))
    return Xt @ mu + (np.sqrt(beta) * Xt) @ v + b


# ── With a decision threshold (MPED, p+ = 1/3) ────────────────────────────────
def threshold_score(P, m, Xt, off):
    """w = P m; score w^T x - off * w^T m with off = 1/2 - p+."""
    w = P @ m
    return Xt @ w - off * float(w @ m)


def ebps_score_threshold(src, pool, T, Xc, yc, Xt, rho, c, off):
    m = shrunk_proto(src, pool, T, Xc, yc, c)
    if rho == 0:
        P = src.proto(pool, T)['P_lw']
    elif np.isinf(rho):
        P = np.eye(len(m))
    else:
        P = src.precision(pool, T, rho)
    return threshold_score(P, m, Xt, off)


def kappa_score_threshold(P, dbar, dt, kap, Xt, off):
    return threshold_score(P, (1 - kap) * dbar + kap * dt, Xt, off)


def loo_kappa_threshold(P, dbar, Xc, yc, off, grid=config.KAPPA_GRID):
    """Leave-one-pair-out choice of kappa with thresholded scores; same rule as :func:`loo_kappa`."""
    i1, i0 = np.where(yc == 1)[0], np.where(yc == 0)[0]
    K = len(i1)
    assert K == len(i0) and K >= 2
    acc_, mar = np.zeros(len(grid)), np.zeros(len(grid))
    for i in range(K):
        keep1, keep0 = np.delete(i1, i), np.delete(i0, i)
        dt = Xc[keep1].mean(0) - Xc[keep0].mean(0)
        xo, yo = Xc[[i1[i], i0[i]]], np.array([1.0, -1.0])
        for j, kap in enumerate(grid):
            m = dbar + kap * (dt - dbar)
            w = P @ m
            s = xo @ w - off * float(w @ m)
            acc_[j] += float(((s > 0) == (yo > 0)).sum())
            mar[j] += float((yo * s).sum() / np.linalg.norm(w))
    best = max(range(len(grid)), key=lambda j: (acc_[j], mar[j], -grid[j]))
    return grid[best]
