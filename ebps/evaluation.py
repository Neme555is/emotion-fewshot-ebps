# -*- coding: utf-8 -*-
"""Strict-protocol evaluation of EBPS and the linear comparators for one outer fold.

Every configuration is scored on the inner targets (folds k+1 to k+3, inner source pool, 2 draws per block pair);
each method takes its configuration with the highest mean inner accuracy (ties to the earlier configuration),
which is then evaluated on the targets of fold k (outer source pool, 8 draws per block pair).

Methods (configurations in parentheses):
    population      population model (C in POP_C)
    map             MAP calibration (C in POP_C x prior scale in MAP_PRIOR)
    ebps            EBPS ((rho, c) in RHOS x CS)
    ebps_rho<r>     EBPS with rho fixed (c in CS); rho = 0 is the Ledoit-Wolf estimate, rho = inf the identity
    ebps_c1         EBPS with c = 1 (rho in RHOS)
    grid            fixed kappa on the grid ((rho, kappa) in RHOS x KAPPA_GRID)
    kappa1          the target's prototype difference alone (rho in RHOS, kappa = 1)
    kappa0          the population decoder of EBPS (rho of ebps, kappa = 0)
    loo             kappa by leave-one-pair-out cross-validation on the calibration trials (rho in RHOS; K >= 2)
    weights         list over KAPPA_GRID: EBPS with the weight fixed at each value instead of the closed form (rho of
                    ebps); descriptive curves of Fig. 2, not used for any selection

FACED reports accuracy; MPED reports balanced accuracy and uses the decision threshold of EBPS (p+ = 1/3).
"""
import numpy as np

from . import config, faced, linear, mped, protocol
from .source import Source

KAPPA_CFG = tuple((r, x) for r in config.RHOS for x in config.KAPPA_GRID)
MAP_CFG = tuple((C, b) for C in config.POP_C for b in config.MAP_PRIOR)


class Faced:
    name = 'faced'
    KS = (1, 2, 4, 8)
    accuracy = staticmethod(protocol.accuracy)
    ebps = staticmethod(linear.ebps_score)
    kappa = staticmethod(linear.kappa_score)
    loo = staticmethod(linear.loo_kappa)

    def __init__(self, positions):
        self.positions = positions

    def instances(self, s, y, vids, K, tune):
        blk = faced.presentation_blocks(vids, self.positions[s])
        n = config.N_DRAWS_TUNE if tune else config.N_DRAWS_EVAL
        return protocol.instances(y, blk, vids, K, n, protocol.faced_seed(s, tune))

    @staticmethod
    def test_pairs():
        return faced.TEST_PAIRS

    @staticmethod
    def source(data):
        return Source(data)


class Mped:
    name = 'mped'
    KS = (1, 2, 4)
    accuracy = staticmethod(mped.balanced_accuracy)

    @staticmethod
    def instances(s, y, vids, K, tune):
        n = config.N_DRAWS_TUNE if tune else config.N_DRAWS_EVAL
        return mped.instances(y, mped.pseudo_blocks(), vids, K, n, mped.seed(s, tune))

    @staticmethod
    def ebps(src, pool, T, Xc, yc, Xt, rho, c):
        return linear.ebps_score_threshold(src, pool, T, Xc, yc, Xt, rho, c, mped.THRESHOLD)

    @staticmethod
    def kappa(P, dbar, dt, x, Xt):
        return linear.kappa_score_threshold(np.eye(len(dbar)) if P is None else P, dbar, dt, x, Xt, mped.THRESHOLD)

    @staticmethod
    def loo(P, dbar, Xc, yc):
        return linear.loo_kappa_threshold(np.eye(len(dbar)) if P is None else P, dbar, Xc, yc, mped.THRESHOLD)

    @staticmethod
    def test_pairs():
        return mped.test_pairs()

    @staticmethod
    def source(data):
        return Source(data, mped.in_half_a, balanced=True)


def _scores(ds, src, pool, T, Xc, yc, Xt, yt, K, select=None):
    """Accuracies of all configurations for one calibration draw (or of the selected ones only)."""
    acc = ds.accuracy
    want = (lambda m, x: True) if select is None else (lambda m, x: x in select.get(m, ()))
    out = {'population': {}, 'map': {}, 'ebps': {}, 'grid': {}, 'loo': {}}
    for C in config.POP_C:
        if want('population', C):
            c, b = src.population(pool, T, C)
            out['population'][C] = acc(Xt @ c + b, yt)
    for C, beta in MAP_CFG:
        if want('map', (C, beta)):
            out['map'][(C, beta)] = acc(linear.map_score(Xc, yc, Xt, src.population(pool, T, C)[0], beta), yt)
    for x in config.EBPS_GRID:
        if want('ebps', x):
            out['ebps'][x] = acc(ds.ebps(src, pool, T, Xc, yc, Xt, *x), yt)
    dbar = src.proto(pool, T)['dbar']
    dt = linear.proto_diff(Xc, yc)
    for r in config.RHOS:
        P = src.precision(pool, T, r)
        for x in config.KAPPA_GRID:
            if want('grid', (r, x)):
                out['grid'][(r, x)] = acc(ds.kappa(P, dbar, dt, x, Xt), yt)
        if K >= 2 and want('loo', r):
            kap = ds.loo(P, dbar, Xc, yc)
            out['loo'][r] = (kap, acc(ds.kappa(P, dbar, dt, kap, Xt), yt))
    return out


def select(inner, KS):
    """Configuration of each method from the mean inner accuracies ``inner[K][method][cfg]``."""
    pick = protocol.pick
    sel = {}
    for K in KS:
        g, kp = inner[K]['ebps'], inner[K]['grid']
        s = {'population': pick(config.POP_C, inner[K]['population']),
             'map': pick(MAP_CFG, inner[K]['map']),
             'ebps': pick(config.EBPS_GRID, g),
             'ebps_c1': pick([(r, 1.0) for r in config.RHOS], g),
             'grid': pick(KAPPA_CFG, kp),
             'kappa1': pick([(r, 1.0) for r in config.RHOS], kp)}
        for r in config.RHOS:
            s['ebps_rho' + config.rho_name(r)] = pick([(r, c) for c in config.CS], g)
        s['kappa0'] = (s['ebps'][0], 0.0)
        if K >= 2:
            s['loo'] = pick(config.RHOS, inner[K]['loo'])
        sel[K] = s
    return sel


def _needed(s):
    """Configurations to score in the outer loop, per method."""
    ebps = {s['ebps'], s['ebps_c1']} | {s[m] for m in s if m.startswith('ebps_rho')}
    need = {'population': {s['population']}, 'map': {s['map']}, 'ebps': ebps,
            'grid': {s['grid'], s['kappa1']} | {(s['ebps'][0], x) for x in config.KAPPA_GRID}}
    if 'loo' in s:
        need['loo'] = {s['loo']}
    return need


def _record(s, a):
    out = {'population': a['population'][s['population']], 'map': a['map'][s['map']]}
    for m in ['ebps', 'ebps_c1'] + [m for m in s if m.startswith('ebps_rho')]:
        out[m] = a['ebps'][s[m]]
    for m in ('grid', 'kappa1', 'kappa0'):
        out[m] = a['grid'][s[m]]
    out['weights'] = [a['grid'][(s['ebps'][0], x)] for x in config.KAPPA_GRID]
    if 'loo' in s:
        out['loo'] = a['loo'][s['loo']][1]
    return out


def fold(ds, data, folds, k):
    """Records of the targets of fold k: {sid: {K: {method: mean accuracy}}}, the selection, the inner accuracies,
    the closed-form kappa_K (mean over the held-out pairs, per c) and the Ledoit-Wolf intensity of each pair."""
    subs = sorted(data)
    pool_eval, pool_tune, tune_subs = protocol.pools(folds, k, subs)
    src = ds.source(data)
    tot = {}
    for u in tune_subs:
        X, y, vids = data[u]
        for K in ds.KS:
            for si, te, T, cal in ds.instances(u, y, vids, K, True):
                assert not np.isin(vids[cal], list(T)).any()
                a = _scores(ds, src, pool_tune, T, X[cal], y[cal], X[te], y[te], K)
                for fam, d in a.items():
                    for x, v in d.items():
                        t = tot.setdefault((K, fam, x), [0.0, 0])
                        t[0] += v[1] if fam == 'loo' else v
                        t[1] += 1
    inner = {K: {} for K in ds.KS}
    for (K, fam, x), (s_, n) in tot.items():
        inner[K].setdefault(fam, {})[x] = s_ / n
    sel = select(inner, ds.KS)
    kappas, alphas = {}, []
    for T in ds.test_pairs():
        st, tau2 = src.proto(pool_eval, T), src.tau2(pool_eval, T)
        alphas.append(st['alpha'])
        for c in config.CS:
            for K in ds.KS:
                kappas.setdefault((c, K), []).append(float(linear.kappa(tau2, st['sigma2'], K, c)))
    res = {}
    for s in folds[k]:
        if s not in data:
            continue
        X, y, vids = data[s]
        out = {}
        for K in ds.KS:
            need = _needed(sel[K])
            per = {}
            for si, te, T, cal in ds.instances(s, y, vids, K, False):
                assert not te[cal].any() and not np.isin(vids[cal], list(T)).any()
                a = _scores(ds, src, pool_eval, T, X[cal], y[cal], X[te], y[te], K, select=need)
                for m, v in _record(sel[K], a).items():
                    per.setdefault(m, []).append(v)
            out[K] = {m: np.mean(v, axis=0).tolist() for m, v in per.items()}
        res[s] = out
    return dict(fold=k, results=res, selected=sel, inner=inner,
                kappa_closed={q: float(np.mean(v)) for q, v in kappas.items()}, lw_alpha=alphas)


def faced_data():
    """Trial features of the included FACED subjects, the dataset adaptor and the folds."""
    subs = faced.included()
    data, positions = {}, {}
    for s in subs:
        Xw, y, vids = faced.window_features(faced.de_windows(s))
        data[s] = (faced.trial_features(Xw), y, vids)
        positions[s] = {v: d['pos'] for v, d in faced.ratings(s).items()}
    return data, Faced(positions), protocol.subject_folds(subs)


def mped_data(features):
    """MPED trial features from the saved DE windows ``features`` (n_subjects, 28, 30, 120; float32)."""
    vi = np.array([list(mped.VIDEO_SEGMENTS).index(v) for v in mped.VALENCE_VIDEOS])
    data = {}
    for s in range(features.shape[0]):
        T, _ = mped.normalize(features[s][vi].astype(np.float64))
        data[s] = (T, mped.VALENCE_Y.copy(), mped.VALENCE_VIDEOS.copy())
    return data, Mped(), mped.subject_folds(len(data))


# ── Subjects held out only (trials split at random) ───────────────────────────
SUBJECTS_ONLY_DRAWS = (72, 18)            # draws per target (outer evaluation, inner loop)
SUBJECTS_ONLY_STREAMS = (103, 104)


def random_draws(y, K, n_draw, seed):
    """K random calibration trials per class, all other trials of the target for testing (same videos in the
    source data). Yields (test mask, calibration indices)."""
    p1, p0 = np.where(y == 1)[0], np.where(y == 0)[0]
    for d in range(n_draw):
        rng = np.random.default_rng(list(seed) + [K, d])
        cal = np.concatenate([rng.choice(p1, K, replace=False), rng.choice(p0, K, replace=False)])
        te = np.ones(len(y), bool)
        te[cal] = False
        yield te, cal


def subjects_only_seed(s, tune):
    return (config.SEED_DRAWS, SUBJECTS_ONLY_STREAMS[1 if tune else 0], s)


def subjects_only_fold(data, folds, k, KS=Faced.KS):
    """FACED with only subjects held out: EBPS and the population model; the source subjects keep all trials."""
    subs = sorted(data)
    pool_eval, pool_tune, tune_subs = protocol.pools(folds, k, subs)
    src = Source(data)
    T = frozenset()
    acc = protocol.accuracy
    tot = {}
    for u in tune_subs:
        X, y, _ = data[u]
        for K in KS:
            for te, cal in random_draws(y, K, SUBJECTS_ONLY_DRAWS[1], subjects_only_seed(u, True)):
                for x in config.EBPS_GRID:
                    t = tot.setdefault((K, 'ebps', x), [0.0, 0])
                    t[0] += acc(linear.ebps_score(src, pool_tune, T, X[cal], y[cal], X[te], *x), y[te])
                    t[1] += 1
                for C in config.POP_C:
                    c, b = src.population(pool_tune, T, C)
                    t = tot.setdefault((K, 'population', C), [0.0, 0])
                    t[0] += acc(X[te] @ c + b, y[te])
                    t[1] += 1
    sco = {key: s_ / n for key, (s_, n) in tot.items()}
    sel = {K: {'ebps': protocol.pick(config.EBPS_GRID, {x: sco[(K, 'ebps', x)] for x in config.EBPS_GRID}),
               'population': protocol.pick(config.POP_C, {C: sco[(K, 'population', C)] for C in config.POP_C})}
           for K in KS}
    res = {}
    for s in folds[k]:
        if s not in data:
            continue
        X, y, _ = data[s]
        out = {}
        for K in KS:
            a = {'ebps': [], 'population': []}
            c, b = src.population(pool_eval, T, sel[K]['population'])
            for te, cal in random_draws(y, K, SUBJECTS_ONLY_DRAWS[0], subjects_only_seed(s, False)):
                sc = linear.ebps_score(src, pool_eval, T, X[cal], y[cal], X[te], *sel[K]['ebps'])
                a['ebps'].append(acc(sc, y[te]))
                a['population'].append(acc(X[te] @ c + b, y[te]))
            out[K] = {m: float(np.mean(v)) for m, v in a.items()}
        res[s] = out
    return dict(fold=k, results=res, selected=sel)
