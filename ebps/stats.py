# -*- coding: utf-8 -*-
"""Paired subject-level statistics: bootstrap intervals, Bonferroni-adjusted simultaneous intervals, three-way
verdicts and the minimum detectable effect.

The primary quantity is the paired per-subject accuracy difference in percentage points. Every comparison has its
own random stream for the 2000 bootstrap resamples of the subjects: ``[SEED, item]`` on FACED and
``[SEED, 2, item]`` on MPED, where ``item`` numbers the comparison. Within a family of k comparisons the
simultaneous 90% interval takes the percentiles 5/k and 100 - 5/k.

Verdicts with the practical margin delta = 0.5 pp:
    lower bound above delta                       higher by >= delta
    upper bound below -delta                      lower by >= delta
    interval within (-delta, delta)               equivalent
    upper bound below delta, lower bound <= -delta  not higher by delta
    otherwise                                     inconclusive
"""
import numpy as np

from . import config

SEED = config.SEED_DRAWS
HIGHER, LOWER, EQUIVALENT, NOT_HIGHER, INCONCLUSIVE = (
    'higher by >= delta', 'lower by >= delta', 'equivalent', 'not higher by delta', 'inconclusive')


def stream(dataset, item):
    return [SEED, item] if dataset == 'faced' else [SEED, config.MPED_TAG, item]


def bootstrap(d, seed, n=config.N_BOOT):
    """Means of n resamples (with replacement) of the per-subject values d."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), (n, len(d)))
    return np.asarray(d, float)[idx].mean(1)


def mde(d):
    """Minimum detectable effect at 80% power (two-sided 5%) for the paired differences d."""
    from scipy.stats import norm
    return float((norm.ppf(0.975) + norm.ppf(0.8)) * np.std(d, ddof=1) / np.sqrt(len(d)))


def verdict(lo, hi, delta=config.DELTA):
    if lo > delta:
        return HIGHER
    if hi < -delta:
        return LOWER
    if hi < delta:
        return EQUIVALENT if lo > -delta else NOT_HIGHER
    return INCONCLUSIVE


def compare(d, dataset, item, n_family=None):
    """Point estimate, 95% interval and MDE of the paired differences d (pp); with ``n_family`` also the
    Bonferroni-adjusted simultaneous 90% interval and the verdict."""
    d = np.asarray(d, float)
    bo = bootstrap(d, stream(dataset, item))
    lo, hi = np.percentile(bo, [2.5, 97.5])
    out = dict(est=float(d.mean()), ci95=[float(lo), float(hi)], mde80=mde(d), n=int(len(d)), item=item)
    if n_family:
        a = 100 * 0.05 / n_family
        out['ci90_adj'] = [float(np.percentile(bo, a)), float(np.percentile(bo, 100 - a))]
        out['verdict'] = verdict(*out['ci90_adj'])
    return out
