# -*- coding: utf-8 -*-
"""Normalization variants of the FACED trial features.

Online: the target's z-scoring statistics come from the 2K calibration trials of the current deployment only
(window mean and standard deviation of the first level, center of the second level); the scale of the second level
is the mean scale of the source subjects in the pool. The source side stays offline.

Shared standardization: no per-subject z-scoring; the trial means of the raw DE windows are standardized with the
mean and standard deviation over all subjects.
"""
import numpy as np

from . import faced, linear, protocol
from .source import Source
from . import config


def raw_trials(windows):
    """Raw DE windows of the valence trials, (24, 30 windows, 120)."""
    return windows[faced.VALENCE_VIDEOS - 1][..., faced.FEATURE_COLUMNS].astype(np.float64)


def stage1(R, idx):
    """z-score the windows with the mean and standard deviation of the windows of trials idx, then average per trial."""
    St = R[idx].reshape(-1, R.shape[-1])
    return ((R - St.mean(0)) / (St.std(0) + 1e-12)).mean(1)


def online_features(raw, cal, scale):
    M = stage1(raw, cal)
    return (M - M[cal].mean(0)) / scale


class PoolScale:
    """Mean over the pool of the per-feature standard deviation over trials after the offline first level."""

    def __init__(self, raws):
        self.sd = {s: stage1(r, np.arange(r.shape[0])).std(0) for s, r in raws.items()}
        self.c = {}

    def __call__(self, pool):
        if pool not in self.c:
            self.c[pool] = np.mean([self.sd[q] for q in pool], 0) + 1e-12
        return self.c[pool]


def online_fold(data, raws, ds, folds, k):
    """EBPS with online-normalized target features (FACED, strict protocol)."""
    subs = sorted(data)
    fold_of = {s: f for f, ss in enumerate(folds) for s in ss}
    pool_eval, pool_tune, tune_subs = protocol.pools(folds, k, subs)
    src = Source(data)
    scale = PoolScale({q: raws[q] for q in subs if fold_of[q] != k})
    acc = protocol.accuracy
    tot = {}
    for u in tune_subs:
        _, y, vids = data[u]
        for K in ds.KS:
            for si, te, T, cal in ds.instances(u, y, vids, K, True):
                Xo = online_features(raws[u], cal, scale(pool_tune))
                for x in config.EBPS_GRID:
                    t = tot.setdefault((K, x), [0.0, 0])
                    t[0] += acc(linear.ebps_score(src, pool_tune, T, Xo[cal], y[cal], Xo[te], *x), y[te])
                    t[1] += 1
    sel = {K: protocol.pick(config.EBPS_GRID, {x: tot[(K, x)][0] / tot[(K, x)][1] for x in config.EBPS_GRID})
           for K in ds.KS}
    res = {}
    for s in folds[k]:
        if s not in data:
            continue
        _, y, vids = data[s]
        out = {}
        for K in ds.KS:
            a = []
            for si, te, T, cal in ds.instances(s, y, vids, K, False):
                Xo = online_features(raws[s], cal, scale(pool_eval))
                a.append(acc(linear.ebps_score(src, pool_eval, T, Xo[cal], y[cal], Xo[te], *sel[K]), y[te]))
            out[K] = float(np.mean(a))
        res[s] = out
    return dict(fold=k, results=res, selected=sel)


def shared_standardization(raws):
    """{subject: (trial features, y, videos)} without per-subject z-scoring."""
    tm = {s: r.mean(1) for s, r in raws.items()}
    A = np.concatenate(list(tm.values()))
    m, sd = A.mean(0), A.std(0) + 1e-12
    y = (faced.VALENCE[faced.VALENCE_VIDEOS - 1] > 0).astype(int)
    return {s: ((x - m) / sd, y.copy(), faced.VALENCE_VIDEOS.copy()) for s, x in tm.items()}
