# -*- coding: utf-8 -*-
"""Source-subject statistics, computed once per source pool and held-out video set T and cached.

For every source subject the videos in T are removed first, so no statistic sees the test videos.

* mean prototype difference  dbar = mean_q (xbar_q+ - xbar_q-)
* within-class covariance    Ledoit-Wolf estimate from the class-centered trials of all source subjects
* trial noise                sigma2 = mean squared within-class residual (averaged over features)
* between-subject variance   tau2 = tr[sym Cov_q(Delta_q^A, Delta_q^B)] / d over video-disjoint halves A, B,
                             averaged over two splits and bounded below by 1e-8
* population model           L2-regularized logistic regression on all source trials (class-balanced on MPED)
"""
import numpy as np

from . import faced


def lr_fit(X, y, C=1.0, balanced=False):
    from sklearn.linear_model import LogisticRegression
    m = LogisticRegression(C=C, max_iter=5000, class_weight='balanced' if balanced else None).fit(X, y)
    return m.coef_[0].copy(), float(m.intercept_[0])


def crosscov(A, B):
    """Symmetrized cross-covariance of two sets of subject-level vectors (rows are subjects)."""
    A, B = A - A.mean(0), B - B.mean(0)
    C = A.T @ B / (len(A) - 1)
    return (C + C.T) / 2


def precision_from_eig(p, V, rho):
    """(Sigma + rho * mu * I)^-1 from the eigendecomposition (p, V) of P = Sigma^-1, with mu = tr(Sigma) / d."""
    e = 1.0 / p
    return (V / (e + rho * e.mean())) @ V.T


def faced_half_a(v, which):
    """FACED: video v is in half A of split ``which`` by its index within its block."""
    return faced.VIDEO_POSITION[int(v)][1] in faced.HALF_SPLITS[which][0]


class Source:
    """Source subjects ``data = {sid: (X (n, d) trial features, y, video numbers)}``.

    ``in_half_a(v, which)`` defines the two video-disjoint splits; ``balanced`` weights the classes equally in the
    logistic regressions (MPED, where a third of the trials are positive).
    """

    def __init__(self, data, in_half_a=faced_half_a, balanced=False, n_splits=2):
        self.data = data
        self.in_half_a = in_half_a
        self.balanced = balanced
        self.n_splits = n_splits
        self.cache = {}

    def _get(self, key, fn):
        if key not in self.cache:
            self.cache[key] = fn()
        return self.cache[key]

    def keep(self, q, T):
        return ~np.isin(self.data[q][2], list(T))

    def population(self, pool, T, C=1.0):
        """(coefficients, intercept) of the population model with inverse regularization strength C."""
        def f():
            Xs = np.concatenate([self.data[q][0][self.keep(q, T)] for q in pool])
            ys = np.concatenate([self.data[q][1][self.keep(q, T)] for q in pool])
            return lr_fit(Xs, ys, C, self.balanced)
        return self._get(('pop', pool, T, C), f)

    def proto(self, pool, T):
        """Mean prototype difference, trial-noise variance, the Ledoit-Wolf precision matrix and its shrinkage
        intensity alpha."""
        def f():
            from sklearn.covariance import LedoitWolf
            D, R = [], []
            for q in pool:
                X, y, _ = self.data[q]
                k = self.keep(q, T)
                Xk, yk = X[k], y[k]
                m1, m0 = Xk[yk == 1].mean(0), Xk[yk == 0].mean(0)
                D.append(m1 - m0)
                R.append(Xk - np.where(yk[:, None] == 1, m1, m0))
            R = np.concatenate(R)
            lw = LedoitWolf().fit(R)
            return dict(dbar=np.mean(D, 0), sigma2=float((R ** 2).mean()), P_lw=np.linalg.inv(lw.covariance_),
                        alpha=float(lw.shrinkage_))
        return self._get(('proto', pool, T), f)

    def halves(self, q, T):
        """Prototype differences of subject q on the video-disjoint halves, one pair (A, B) per split."""
        def f():
            X, y, vids = self.data[q]
            keep = self.keep(q, T)
            out = []
            for which in range(self.n_splits):
                inA = np.array([self.in_half_a(v, which) for v in vids])
                mA, mB = keep & inA, keep & ~inA
                assert not (mA & mB).any() and ((mA | mB) == keep).all()
                assert len(set(y[mA].tolist())) == 2 and len(set(y[mB].tolist())) == 2
                dA = X[mA & (y == 1)].mean(0) - X[mA & (y == 0)].mean(0)
                dB = X[mB & (y == 1)].mean(0) - X[mB & (y == 0)].mean(0)
                out.append((dA, dB))
            return out
        return self._get(('half', q, T), f)

    def tau2(self, pool, T):
        """Between-subject variance of the individual prototype difference (per feature, averaged)."""
        def f():
            H = [self.halves(q, T) for q in pool]
            d = H[0][0][0].shape[0]
            t = 0.0
            for s in range(self.n_splits):
                DA, DB = np.array([h[s][0] for h in H]), np.array([h[s][1] for h in H])
                t += np.trace(crosscov(DA, DB)) / d / self.n_splits
            return max(float(t), 1e-8)
        return self._get(('tau2', pool, T), f)

    def precision(self, pool, T, rho):
        """(Sigma + rho * mu * I)^-1; rho = 0 returns the Ledoit-Wolf precision itself, rho = inf returns None."""
        if rho == 0:
            return self.proto(pool, T)['P_lw']
        if np.isinf(rho):
            return None
        eig = self._get(('peig', pool, T), lambda: np.linalg.eigh(self.proto(pool, T)['P_lw']))
        return self._get(('prec', pool, T, rho), lambda: precision_from_eig(*eig, rho))
