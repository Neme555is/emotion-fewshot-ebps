# -*- coding: utf-8 -*-
"""Strict protocol: subject folds, inner and outer source pools, held-out block pairs and calibration draws.

Each target subject holds out one positive and one negative block for testing; the videos of these blocks are
removed from every source subject. K calibration trials per class are drawn from the remaining trials of the
target. Hyperparameters are chosen on the targets of folds k+1 to k+3 (inner loop), which are excluded from
the inner source pool.
"""
import numpy as np

from . import config


def subject_folds(subjects, seed=config.SEED_FOLDS, n=config.N_FOLDS):
    perm = np.random.default_rng([seed]).permutation(sorted(subjects))
    return [sorted(int(s) for s in f) for f in np.array_split(perm, n)]


def pools(folds, k, subjects):
    """(outer source pool, inner source pool, inner targets) of fold k."""
    fold_of = {s: f for f, ss in enumerate(folds) for s in ss}
    n = len(folds)
    inner = {(k + i) % n for i in range(1, config.N_INNER_FOLDS + 1)}
    pool_eval = tuple(s for s in subjects if fold_of[s] != k)
    pool_tune = tuple(s for s in subjects if fold_of[s] != k and fold_of[s] not in inner)
    tune = [s for s in subjects if fold_of[s] in inner]
    assert not set(pool_tune) & set(tune) and not {fold_of[s] for s in pool_tune} & (inner | {k})
    return pool_eval, pool_tune, tune


def block_groups(blk, y):
    """Positive and negative block indices of one subject, each in presentation order."""
    ub = sorted(set(blk.tolist()))
    for b in ub:
        assert len(set(y[blk == b].tolist())) == 1, 'labels differ within a block'
    return [b for b in ub if y[blk == b][0] == 1], [b for b in ub if y[blk == b][0] == 0]


def instances(y, blk, vids, K, n_draw, seed):
    """Held-out pairs (one positive and one negative block) x draws of K calibration trials per class.

    Yields (pair index, test mask, T = held-out videos, calibration indices). K = 8 uses all eight remaining
    trials of each class once.
    """
    g1, g0 = block_groups(blk, y)
    si = 0
    for i in g1:
        for j in g0:
            te = (blk == i) | (blk == j)
            T = frozenset(int(v) for v in vids[te])
            p1, p0 = np.where(~te & (y == 1))[0], np.where(~te & (y == 0))[0]
            assert len(p1) == len(p0) == 8
            for d in range(1 if K == 8 else n_draw):
                if K == 8:
                    cal = np.concatenate([p1, p0])
                else:
                    rng = np.random.default_rng(list(seed) + [si, K, d])
                    cal = np.concatenate([rng.choice(p1, K, replace=False), rng.choice(p0, K, replace=False)])
                yield si, te, T, cal
            si += 1


def faced_seed(s, tune):
    """Random stream of the calibration draws of FACED subject ``s`` (outer evaluation or inner loop)."""
    return (config.SEED_DRAWS, config.STREAM_TUNE, s) if tune else (config.SEED_DRAWS, config.STREAM_EVAL, s, 0)


def accuracy(score, y):
    return float(((score > 0).astype(int) == y).mean())


def pick(cfgs, score):
    """Configuration with the highest mean inner accuracy; ties go to the earlier configuration."""
    cfgs = list(cfgs)
    return max(cfgs, key=lambda x: (score[x], -cfgs.index(x)))
