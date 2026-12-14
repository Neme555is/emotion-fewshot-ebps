# -*- coding: utf-8 -*-
"""What the decoder uses: activation patterns, single-band features and the reliability of individual differences.

* Activation pattern (Haufe et al.): A = Sigma w with Sigma the Ledoit-Wolf within-class covariance; EBPS's pattern is
  correlated with that of its population decoder (kappa = 0) for every calibration draw.
* Single-band variants: the columns of one band of the FACED trial features (no new z-scoring).
* Reliability: with all subjects as sources and averaged over the nine held-out pairs, the per-feature
  between-subject variance tau_j^2 (diagonal of the cross-covariance of video-disjoint halves, not truncated) and
  trial noise sigma_j^2 give R_j = tau_j^2 / (tau_j^2 + 2 sigma_j^2 / K) (tau_j^2 clipped at 0), K = 4.
"""
import numpy as np

from . import faced, linear, protocol
from .source import Source, crosscov

BAND_COLUMNS = {b: [i * 4 + j for i in range(len(faced.CHANNELS))] for j, b in enumerate(faced.FEATURE_BANDS)}
FEATURE_NAMES = [f'{c} {b}' for c in faced.CHANNELS for b in faced.FEATURE_BANDS]


def activation(P_lw, P, m):
    """Pattern of the decoder w = P m: A = Sigma w with Sigma = P_lw^-1 (equals m when P is P_lw)."""
    return np.linalg.solve(P_lw, linear.apply_p(P, m))


def band_variant(data, band):
    return {s: (X[:, BAND_COLUMNS[band]], y, v) for s, (X, y, v) in data.items()}


def pattern_fold(data, ds, folds, k, selected):
    """Correlation of EBPS's activation pattern with that of its population decoder, mean over the outer draws.
    ``selected[K]`` is the (rho, c) chosen for fold k."""
    subs = sorted(data)
    pool_eval = protocol.pools(folds, k, subs)[0]
    src = Source(data)
    res = {}
    for s in folds[k]:
        if s not in data:
            continue
        X, y, vids = data[s]
        out = {}
        for K in ds.KS:
            r, c = selected[K]
            cr = []
            for si, te, T, cal in ds.instances(s, y, vids, K, False):
                st = src.proto(pool_eval, T)
                P = src.precision(pool_eval, T, r)
                A = activation(st['P_lw'], P, linear.shrunk_proto(src, pool_eval, T, X[cal], y[cal], c))
                A0 = activation(st['P_lw'], P, st['dbar'])
                cr.append(float(np.corrcoef(A, A0)[0, 1]))
            out[K] = float(np.mean(cr))
        res[s] = out
    return res


def per_feature(src, pool, T):
    """Per-feature tau_j^2 (not truncated) and sigma_j^2 of the pool with the videos of T removed."""
    H = [src.halves(q, T) for q in pool]
    tau = np.zeros(H[0][0][0].shape[0])
    for s in range(src.n_splits):
        DA, DB = np.array([h[s][0] for h in H]), np.array([h[s][1] for h in H])
        tau += np.diag(crosscov(DA, DB)) / src.n_splits
    sig, n = np.zeros_like(tau), 0
    for q in pool:
        X, y, _ = src.data[q]
        keep = src.keep(q, T)
        Xk, yk = X[keep], y[keep]
        R = Xk - np.where(yk[:, None] == 1, Xk[yk == 1].mean(0), Xk[yk == 0].mean(0))
        sig += (R ** 2).sum(0)
        n += len(R)
    return tau, sig / n


def reliability(data, K=4):
    """R_j of every FACED feature with all subjects as sources, averaged over the nine held-out pairs."""
    src = Source(data)
    pool = tuple(sorted(data))
    tau, sig = [], []
    for T in faced.TEST_PAIRS:
        a, b = per_feature(src, pool, T)
        tau.append(a)
        sig.append(b)
    tau, s2 = np.mean(tau, 0), np.mean(sig, 0)
    rel = np.clip(tau, 0, None) / (np.clip(tau, 0, None) + 2 * s2 / K)
    return dict(tau2=tau, sigma2=s2, reliability=rel)
