# -*- coding: utf-8 -*-
"""Every number reported in the paper, from the outputs of scripts 01-11.

usage: python scripts/13_paper_numbers.py   -> results/paper_numbers.md and results/statistics.json

Accuracies are averaged within subjects first and given in percent (balanced accuracy on MPED). A comparison is the
paired per-subject difference in percentage points (pp), written as "method minus comparator". Each comparison has a
fixed item number that seeds its bootstrap stream (ebps/stats.py), so its intervals are reproducible. Comparisons
in a claim family (Section III-D) get Bonferroni-adjusted simultaneous 90% intervals for the complete family fixed before
the runs, which also holds items not reported in the paper (another feature set, a per-feature shrinkage variant);
the other comparisons are descriptive, with unadjusted 95% intervals. The paper groups the verdict "not higher by
delta" (upper bound below delta, lower bound at or below -delta) with "inconclusive".
Sections whose inputs are missing are skipped with a note.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np  # noqa: E402

from ebps import config, decoder, faced, stats  # noqa: E402

KF, KM, K3 = (1, 2, 4, 8), (1, 2, 4), (1, 2, 4)
PUB = ('ITSA', 'MetaBaseline', 'MAML-EEG', 'MMR', 'SIML')
META = ('MAML-EEG', 'MMR', 'SIML')
KS = {'faced': KF, 'mped': KM}
NAME = {'faced': 'FACED', 'mped': 'MPED'}
BACKBONES = {'de': 'MLP on DE windows', 'cnn': 'EEGNet on EEG', 'gnn': 'DGCNN on DE windows'}

# Claim families (Section III-D): reported items (complete family fixed before the runs)
FAMILIES = [('Versus published few-shot methods', 'EBPS - M, 5 methods', '15 (30)', '15 (30)'),
            ('Versus FACE', 'EBPS - FACE; on MPED also the gain difference', '3 (6)', '6 (9)'),
            ('Closed-form coefficient', 'EBPS - (rho, kappa) grid, EBPS - (c = 1), EBPS - within-target '
             'cross-validation (K = 2, 4)', '8 (16)', '2 (4)'),
            ('Covariance shrinkage intensity', 'inner selection - Ledoit-Wolf, identity - Ledoit-Wolf', '6 (12)',
             '6 (12)'),
            ('Normalization with calibration trials only', 'online-normalized EBPS - EBPS', '3 (6)', '-')]


class Missing(Exception):
    pass


def load(*parts):
    path = os.path.join(config.RESULTS_DIR, *parts)
    if not os.path.exists(path):
        raise Missing(os.path.join(*parts))
    with open(path, encoding='utf-8') as f:
        return json.load(f)


# ── Formatting ────────────────────────────────────────────────────────────────
def num(x, nd=2, sign=True):
    s = f'{x:+.{nd}f}' if sign else f'{x:.{nd}f}'
    return s.replace('-', '−')


def ci(lohi, nd=2):
    return f'[{num(lohi[0], nd)}, {num(lohi[1], nd)}]'


def span(vals, nd=2, sign=True):
    lo, hi = min(vals), max(vals)
    return f'{num(lo, nd, sign)} to {num(hi, nd, sign)}'


def mde(sts):
    """Range of the MDE of several statistics, three decimals (round once to the precision of the paper)."""
    v = [s['mde80'] for s in sts]
    return f'MDE {min(v):.3f}-{max(v):.3f}'


def paper_verdict(lo, hi):
    v = stats.verdict(lo, hi)
    return stats.INCONCLUSIVE if v == stats.NOT_HIGHER else v


STATS = {}


def stat(name, d, dataset, item, n_family=None):
    """Statistic of the paired differences d (pp); stored under ``name`` in statistics.json."""
    st = stats.compare(d, dataset, item, n_family)
    st['verdict95'] = paper_verdict(*st['ci95'])
    if n_family:
        st['verdict'] = paper_verdict(*st['ci90_adj'])
    STATS[name] = st
    return st


def flipped(st):
    """The same comparison with the opposite direction (same bootstrap resamples)."""
    out = dict(st, est=-st['est'], ci95=[-st['ci95'][1], -st['ci95'][0]])
    out['verdict95'] = paper_verdict(*out['ci95'])
    if 'ci90_adj' in st:
        out['ci90_adj'] = [-st['ci90_adj'][1], -st['ci90_adj'][0]]
        out['verdict'] = paper_verdict(*out['ci90_adj'])
    return out


def show(st, adj=True):
    """'est [interval] (verdict; MDE)' with the adjusted interval if there is one."""
    if adj and 'ci90_adj' in st:
        return f'{num(st["est"])} {ci(st["ci90_adj"])} ({st["verdict"]}; MDE {st["mde80"]:.3f})'
    return f'{num(st["est"])} {ci(st["ci95"])} (95%: {st["verdict95"]}; MDE {st["mde80"]:.3f})'


# ── Per-subject accuracies in percent ─────────────────────────────────────────
class Results:
    def __init__(self):
        self.cache = {}

    def get(self, key, *parts):
        if key not in self.cache:
            self.cache[key] = load(*parts)
        return self.cache[key]

    def subjects(self, ds):
        return sorted(self.get(('lin', ds), 'linear', f'{ds}.json')['results'], key=int)

    def _arr(self, ds, f):
        return np.array([f(s) for s in self.subjects(ds)], float) * 100

    def lin(self, ds, m, K):
        r = self.get(('lin', ds), 'linear', f'{ds}.json')['results']
        return self._arr(ds, lambda s: r[s][str(K)][m])

    def few(self, ds, m, K):
        r = self.get(('few', ds), 'fewshot', f'{ds}.json')['results']
        return self._arr(ds, lambda s: r[s][m][str(K)])

    def face(self, ds, q, K=None):
        r = self.get(('face', ds), 'face', f'{ds}.json')
        return self._arr(ds, lambda s: r[s]['pre'] if q == 'pre' else r[s][q][str(K)])

    def so(self, m, K):
        if m in ('FACE', 'FACE0'):
            r = self.get('so_face', 'subjects_only', 'face.json')
        else:
            r = self.get('so_lin', 'subjects_only', 'linear.json')
        return self._arr('faced', lambda s: r[s][m][str(K)])

    def online(self, K):
        r = self.get('online', 'normalization', 'online.json')['results']
        return self._arr('faced', lambda s: r[s][str(K)])

    def shared(self, m, K):
        r = self.get('shared', 'normalization', 'shared.json')['results']
        return self._arr('faced', lambda s: r[s][str(K)][m])

    def band(self, b, m, K):
        r = self.get('bands', 'decoder', 'bands.json')[b]
        return self._arr('faced', lambda s: r[s][str(K)][m])

    def eog(self, m, K):
        r = self.get('eog', 'eog', 'mped.json')
        return self._arr('mped', lambda s: r[s][str(K)][m])

    def deep(self, bb, m, K):
        r = self.get(('deep', bb), 'deep', f'{bb}.json')['results']
        return self._arr('faced', lambda s: r[s][str(K)][m])


R = Results()


# ── Sections ──────────────────────────────────────────────────────────────────
def data_section(out):
    chk = load('data', 'faced_check.json')
    ex = {int(s): chk['ratio'][str(s)] for s in chk['excluded']}
    others = max(v for s, v in chk['ratio'].items() if int(s) not in ex)
    out += [f'- FACED subjects excluded (signal SD / batch median): '
            + ', '.join(f'subject {s}: {v:.0f} times' for s, v in sorted(ex.items(), key=lambda t: t[1])),
            f'- largest ratio among the other subjects: {others:.2f}',
            f'- subjects analysed: FACED {len(R.subjects("faced"))}, MPED {len(R.subjects("mped"))}']
    for ds in ('faced', 'mped'):
        a = [v for f in R.get(('lin', ds), 'linear', f'{ds}.json')['lw_alpha'].values() for v in f]
        out.append(f'- Ledoit-Wolf intensity alpha on {NAME[ds]} (median over folds and held-out pairs): '
                   f'{np.median(a):.3f}')


def accuracy_table(out):
    rows = [('Population model', lambda ds, K: R.lin(ds, 'population', K)),
            ('MAP calibration', lambda ds, K: R.lin(ds, 'map', K))]
    rows += [(m, lambda ds, K, m=m: R.few(ds, m, K)) for m in PUB]
    rows += [('FACE', lambda ds, K: R.face(ds, 'face', K)), ('EBPS', lambda ds, K: R.lin(ds, 'ebps', K))]
    cols = [('faced', K) for K in KF] + [('mped', K) for K in KM]
    mean = {}
    for name, f in rows:
        for ds, K in cols:
            try:
                mean[(name, ds, K)] = float(f(ds, K).mean())
            except Missing:
                pass
    best = {c: max((n for n, _ in rows if (n, *c) in mean), key=lambda n: mean[(n, *c)]) for c in cols}
    out += ['| Method | ' + ' | '.join(f'{NAME[ds]} K={K}' for ds, K in cols) + ' |', '|---' * (len(cols) + 1) + '|']
    for name, _ in rows:
        cells = []
        for c in cols:
            v = mean.get((name, *c))
            cells.append('' if v is None else (f'**{v:.2f}**' if best[c] == name else f'{v:.2f}'))
        out.append(f'| {name} | ' + ' | '.join(cells) + ' |')
    top = [c for c in cols if best[c] == 'EBPS']
    out += ['', f'- EBPS highest in {len(top)} of {len(cols)} settings: '
            + ', '.join(f'{NAME[ds]} K={K}' for ds, K in top)]
    for c in cols:
        if best[c] != 'EBPS':
            out.append(f'- {NAME[c[0]]} K={c[1]}: highest is {best[c]}, EBPS lower by '
                       f'{mean[(best[c], *c)] - mean[("EBPS", *c)]:.2f} pp')
    d = []
    for i, K in enumerate(KF):
        d.append((('faced', K), stat(f'faced/EBPS-MAP/{K}', R.lin('faced', 'ebps', K) - R.lin('faced', 'map', K),
                                     'faced', 107501 + i)))
    for i, K in enumerate(KM):
        d.append((('mped', K), stat(f'mped/EBPS-MAP/{K}', R.lin('mped', 'ebps', K) - R.lin('mped', 'map', K),
                                    'mped', 4501 + i)))
    out.append('- EBPS - MAP calibration (descriptive, 95%): '
               + '; '.join(f'{NAME[ds]} K={K} {num(st["est"])} {ci(st["ci95"])}' for (ds, K), st in d))
    out.append(f'  range {span([st["est"] for _, st in d])}; 95% interval excludes 0 at: '
               + ', '.join(f'{NAME[ds]} K={K}' for (ds, K), st in d if st['ci95'][0] > 0 or st['ci95'][1] < 0))


def published_differences(out):
    res = {}
    for ds, base, item0, n in (('faced', 'published', 107001, 30), ('mped', 'published', 4001, 30)):
        for j, m in enumerate(PUB):
            for i, K in enumerate(K3):
                res[(m, ds, K)] = stat(f'{ds}/{base}/EBPS-{m}/{K}', R.lin(ds, 'ebps', K) - R.few(ds, m, K), ds,
                                       item0 + 3 * j + i, n)
    for ds, base, item0, n in (('faced', 'FACE', 107031, 6), ('mped', 'FACE', 4031, 9)):
        for i, K in enumerate(K3):
            res[('FACE', ds, K)] = stat(f'{ds}/{base}/EBPS-FACE/{K}', R.lin(ds, 'ebps', K) - R.face(ds, 'face', K),
                                        ds, item0 + i, n)
    cols = [(ds, K) for ds in ('faced', 'mped') for K in K3]
    out += ['| M | ' + ' | '.join(f'{NAME[ds]} K={K}' for ds, K in cols) + ' |', '|---' * (len(cols) + 1) + '|']
    for m in PUB + ('FACE',):
        cells = []
        for ds, K in cols:
            st = res[(m, ds, K)]
            s = f'{num(st["est"])} {ci(st["ci90_adj"])}'
            cells.append(f'**{s}**' if st['verdict'] == stats.HIGHER else s)
        out.append(f'| {m} | ' + ' | '.join(cells) + ' |')
    out.append('')
    for ds in ('faced', 'mped'):
        two = [res[(m, ds, K)] for m in PUB[:2] for K in K3]
        three = [res[(m, ds, K)] for m in META for K in K3]
        fc = [res[('FACE', ds, K)] for K in K3]
        both = two + three + fc
        out += [f'- {NAME[ds]}: all six methods: higher by >= delta in {sum(s["verdict"] == stats.HIGHER for s in both)}, '
                f'lower in {sum(s["verdict"] == stats.LOWER for s in both)}, inconclusive in '
                f'{sum(s["verdict"] == stats.INCONCLUSIVE for s in both)} of {len(both)}, {mde(both)}',
                f'- {NAME[ds]}: ITSA and MetaBaseline, higher by >= delta in '
                f'{sum(s["verdict"] == stats.HIGHER for s in two)} of 6',
                f'- {NAME[ds]}: MAML-EEG, MMR, SIML: {span([s["est"] for s in three])} pp, higher by >= delta in '
                f'{sum(s["verdict"] == stats.HIGHER for s in three)} of 9, inconclusive in '
                f'{sum(s["verdict"] == stats.INCONCLUSIVE for s in three)}, {mde(three)}',
                f'- {NAME[ds]}: FACE: {span([s["est"] for s in fc])} pp, verdicts '
                f'{", ".join(s["verdict"] for s in fc)}, {mde(fc)}']
    v = [s['verdict'] for s in res.values()]
    out.append(f'- both datasets: {v.count(stats.HIGHER)} of {len(v)} comparisons higher by >= delta, '
               f'{v.count(stats.LOWER)} lower, {v.count(stats.INCONCLUSIVE)} inconclusive')
    return res


def closed_kappa(ds, K):
    """Closed-form kappa_K at the selected c, mean over folds."""
    lin = R.get(('lin', ds), 'linear', f'{ds}.json')
    return float(np.mean([lin['kappa_closed'][f][f'{lin["selected"][f][str(K)]["ebps"][1]:g}_{K}']
                          for f in lin['selected']]))


def weights(out):
    """Fig. 2(a), (b): accuracy of EBPS with the weight fixed by hand, and the closed-form weight."""
    for ds in ('faced', 'mped'):
        gap = []
        for K in KS[ds]:
            r = R.get(('lin', ds), 'linear', f'{ds}.json')['results']
            y = 100 * np.mean([r[s][str(K)]['weights'] for s in R.subjects(ds)], axis=0)
            e, i = R.lin(ds, 'ebps', K).mean(), int(y.argmax())
            gap.append(y[i] - e)
            out.append(f'- {NAME[ds]} K={K}: best fixed weight {config.KAPPA_GRID[i]:g} ({y[i]:.2f}%); closed-form '
                       f'weight {closed_kappa(ds, K):.2f} (EBPS {e:.2f}%, {y[i] - e:.2f} pp below)')
        out.append(f'- {NAME[ds]}: EBPS at most {max(gap):.2f} pp below the best fixed weight')


def gains(out, t3):
    f0 = [stat(f'faced/FACE-FACE0/{K}', R.face('faced', 'face', K) - R.face('faced', 'face0', K), 'faced',
               99908 + 4 * i) for i, K in enumerate(KF)]
    m0 = [float((R.face('mped', 'face', K) - R.face('mped', 'face0', K)).mean()) for K in KM]
    out += [f'- FACE - FACE-0: FACED {span([s["est"] for s in f0], 1, False)} (K = 1-8), '
            f'MPED {span(m0, 1, False)} (K = 1, 2, 4)',
            f'- FACE-0 mean accuracy: FACED {span([R.face("faced", "face0", K).mean() for K in KF], 1, False)}%, '
            f'MPED {span([R.face("mped", "face0", K).mean() for K in KM], 1, False)}%',
            f'- FACE-PRE mean accuracy: FACED {R.face("faced", "pre").mean():.1f}%, '
            f'MPED {R.face("mped", "pre").mean():.1f}%']
    pre_f = [stat(f'faced/FACE-PRE/{K}', R.face('faced', 'face', K) - R.face('faced', 'pre'), 'faced',
                  100249 + 2 * i) for i, K in enumerate(KF)]
    pre_m = [stat(f'mped/FACE-PRE/{K}', R.face('mped', 'face', K) - R.face('mped', 'pre'), 'mped', 2038 + 2 * i)
             for i, K in enumerate(KM)]
    out.append(f'- FACE - FACE-PRE: FACED {span([s["est"] for s in pre_f], 1)} (K = 1-8), '
               f'MPED {span([s["est"] for s in pre_m], 1)}')
    gp, g0, dp, d0 = [], [], [], []
    for i, K in enumerate(KF):
        a = R.lin('faced', 'ebps', K)
        g_pop, g_k0 = a - R.lin('faced', 'population', K), a - R.lin('faced', 'kappa0', K)
        g_face = R.face('faced', 'face', K) - R.face('faced', 'pre')
        gp.append(stat(f'faced/EBPS-population/{K}', g_pop, 'faced', 107509 + 4 * i))
        g0.append(stat(f'faced/EBPS-kappa0/{K}', g_k0, 'faced', 107510 + 4 * i))
        dp.append(stat(f'faced/gain_difference_population/{K}', g_pop - g_face, 'faced', 107511 + 4 * i))
        d0.append(stat(f'faced/gain_difference_kappa0/{K}', g_k0 - g_face, 'faced', 107512 + 4 * i))
    gm = []
    for i, K in enumerate(KM):
        a = R.lin('mped', 'ebps', K)
        g_pop, g_k0 = a - R.lin('mped', 'population', K), a - R.lin('mped', 'kappa0', K)
        gm.append(stat(f'mped/EBPS-population/{K}', g_pop, 'mped', 4507 + 3 * i))
        stat(f'mped/EBPS-kappa0/{K}', g_k0, 'mped', 4508 + 3 * i)
        stat(f'mped/gain_difference_kappa0/{K}', g_k0 - (R.face('mped', 'face', K) - R.face('mped', 'pre')), 'mped',
             4509 + 3 * i)
    out += [f'- EBPS - population model: FACED {span([s["est"] for s in gp], 1)} (K = 1-8), '
            f'MPED {span([s["est"] for s in gm], 1)}; at K = 4: FACED {num(gp[2]["est"], 1)}, '
            f'MPED {num(gm[2]["est"], 1)}',
            f'- FACED gain difference, EBPS - FACE, with the population logistic regression and FACE-PRE as '
            f'references: {span([s["est"] for s in dp])} ({", ".join(s["verdict95"] for s in dp)}; {mde(dp)})',
            f'- FACED gain difference with EBPS at kappa = 0 and FACE-PRE as references: '
            f'{span([s["est"] for s in d0])} ({", ".join(s["verdict95"] for s in d0)}; {mde(d0)})',
            f'- {mde(dp + d0)} over both references',
            f'- FACED EBPS - FACE (Fig. 2(c)): {span([t3[("FACE", "faced", K)]["est"] for K in K3])}']
    st = stat('faced/population-FACE-PRE', R.lin('faced', 'population', 1) - R.face('faced', 'pre'), 'faced', 100247)
    out.append(f'- FACED population logistic regression - FACE-PRE: {num(st["est"])} {ci(st["ci95"])}')
    dm = [stat(f'mped/FACE/gain_difference/{K}', (R.lin('mped', 'ebps', K) - R.lin('mped', 'population', K))
               - (R.face('mped', 'face', K) - R.face('mped', 'pre')), 'mped', 4037 + i, 9)
          for i, K in enumerate(K3)]
    out.append('- MPED gain difference (EBPS - population) - (FACE - FACE-PRE): '
               + '; '.join(f'K={K} {show(s)}' for K, s in zip(K3, dm)))


def shrinkage(out):
    def lin(ds, a, b, K):
        return R.lin(ds, a, K) - R.lin(ds, b, K)
    g = [stat(f'faced/coefficient/EBPS-grid/{K}', lin('faced', 'ebps', 'grid', K), 'faced', 107037 + i, 16)
         for i, K in enumerate(K3)]
    gm = [stat(f'mped/EBPS-grid/{K}', lin('mped', 'ebps', 'grid', K), 'mped', 4516 + 6 * i) for i, K in enumerate(KM)]
    c1 = [flipped(stat(f'faced/coefficient/c1-EBPS/{K}', lin('faced', 'ebps_c1', 'ebps', K), 'faced', 107043 + i, 16))
          for i, K in enumerate(K3)]
    for i, K in enumerate(KM):
        stat(f'mped/c1-EBPS/{K}', lin('mped', 'ebps_c1', 'ebps', K), 'mped', 4517 + 6 * i)
    lg = [stat(f'faced/coefficient/EBPS-loo/{K}', lin('faced', 'ebps', 'loo', K), 'faced', 107049 + i, 16)
          for i, K in enumerate((2, 4))]
    lm = [stat(f'mped/coefficient/EBPS-loo/{K}', lin('mped', 'ebps', 'loo', K), 'mped', 4040 + i, 4)
          for i, K in enumerate((2, 4))]
    k1 = [stat(f'faced/kappa1-EBPS/{K}', lin('faced', 'kappa1', 'ebps', K), 'faced', 107527 + 4 * i)
          for i, K in enumerate(KF)]
    k1m = [stat(f'mped/kappa1-EBPS/{K}', lin('mped', 'kappa1', 'ebps', K), 'mped', 4520 + 6 * i)
           for i, K in enumerate(KM)]
    out += [f'- EBPS - per-K grid of (rho, kappa): FACED {span([s["est"] for s in g])} '
            f'({", ".join(s["verdict"] for s in g)}; {mde(g)}); MPED {span([s["est"] for s in gm])} (descriptive)',
            f'- EBPS - (c = 1), FACED: {span([s["est"] for s in c1])} ({", ".join(s["verdict"] for s in c1)})',
            f'- EBPS - leave-one-pair-out kappa: FACED K=2, 4: {", ".join(num(s["est"]) for s in lg)}; MPED: '
            f'{", ".join(num(s["est"]) for s in lm)} (verdicts {", ".join(s["verdict"] for s in lg + lm)}; '
            f'{mde(lg + lm)})',
            f'- kappa = 1 (target prototype difference alone) - EBPS: FACED K = 1, 2, 4: '
            f'{span([s["est"] for s in k1[:3]], 1)}; MPED: {span([s["est"] for s in k1m], 1)}']
    for ds, it_i, it_s in (('faced', 106001, 106004), ('mped', 3001, 3004)):
        di = [stat(f'{ds}/shrinkage/identity-LW/{K}', R.lin(ds, 'ebps_rhoinf', K) - R.lin(ds, 'ebps_rho0', K), ds,
                   it_i + i, 12) for i, K in enumerate(K3)]
        ds_ = [stat(f'{ds}/shrinkage/selection-LW/{K}', R.lin(ds, 'ebps', K) - R.lin(ds, 'ebps_rho0', K), ds,
                    it_s + i, 12) for i, K in enumerate(K3)]
        out += [f'- {NAME[ds]} inner selection of rho - Ledoit-Wolf (rho = 0): {span([s["est"] for s in ds_])} '
                f'({", ".join(s["verdict"] for s in ds_)}; {mde(ds_)})',
                f'- {NAME[ds]} identity (rho = inf) - Ledoit-Wolf: {span([s["est"] for s in di])} '
                f'({", ".join(s["verdict"] for s in di)})']


def timing(out):
    t = load('timing.json')
    e, f = t['ebps'], t['face']
    ft = load('face', 'faced_timing.json')
    pre = float(np.median([v['pretrain'] for v in ft.values()]))
    total_face = float(sum(v['pretrain'] + sum(v[f'meta_deploy_{K}'] for K in (1, 2, 4)) for v in ft.values()))
    meta = [f['meta_train_s'][K] for K in ('1', '2', '4')]
    src = e['source_per_fold_pair']['median']
    dep_e, dep_f = e['deploy_per_call']['median'], f['deploy_per_call']['median']
    sel_share = e['inner_selection_per_fold']['median'] * 10 / e['estimated_total_s']
    out += [f'- source side per fold and held-out pair: EBPS {src:.3f} s; FACE pretraining {pre:.1f} s (median of '
            f'{len(ft)}) plus meta-training {min(meta):.1f}-{max(meta):.1f} s per K_train, together '
            f'{pre + sum(meta):.1f} s; ratio {(pre + sum(meta)) / src:.0f}',
            f'- one deployment: EBPS {dep_e * 1e6:.0f} us ({e["n_weights"]} weights), FACE {dep_f * 1e3:.0f} ms; '
            f'ratio {dep_f / dep_e:.0f}; FACE updates {f["n_params_adapted"]} of {f["n_params_trainable"]} '
            f'trainable parameters in {f["adapter_steps"]} steps',
            f'- full evaluation: EBPS {e["estimated_total_s"]:.1f} s (estimated from the medians; measured '
            f'{e["measured_total_s"]:.1f} s), {100 * sel_share:.0f}% of it for selecting (rho, c); FACE '
            f'{total_face:.0f} s; ratio {total_face / e["estimated_total_s"]:.0f}',
            f'- CPU {t.get("cpu", "?")}; GPU {f["device"]}']


def decoder_section(out):
    pat = load('decoder', 'patterns.json')
    for K in (4, 8):
        out.append(f'- activation-pattern correlation of EBPS with its decoder at kappa = 0, K = {K}: median '
                   f'{np.median([r[str(K)] for r in pat.values()]):.2f} over subjects')
    rel = load('decoder', 'reliability.json')
    r = np.array(rel['reliability'])
    names = rel['features']
    by_band = {b: float(r[decoder.BAND_COLUMNS[b]].mean()) for b in faced.FEATURE_BANDS}
    top = sorted(zip(r, names), reverse=True)[:5]
    out += [f'- reliability R_j at K = 4: median {np.median(r):.2f}; mean by band: '
            + ', '.join(f'{b} {v:.2f}' for b, v in by_band.items()),
            '- highest R_j: ' + ', '.join(f'{n} {v:.2f}' for v, n in top)]
    pop = {b: float(R.band(b, 'population', 4).mean()) for b in faced.FEATURE_BANDS}
    gain = {b: float((R.band(b, 'ebps', 4) - R.band(b, 'population', 4)).mean()) for b in faced.FEATURE_BANDS}
    out += ['- single band, population model at K = 4: ' + ', '.join(f'{b} {v:.1f}%' for b, v in pop.items()),
            '- single band, EBPS - population model at K = 4: '
            + ', '.join(f'{b} {num(v, 1)}' for b, v in gain.items())]


def discussion(out, t3):
    p0 = [float(R.so('population', K).mean()) for K in KF]
    fc = [float(R.so('FACE', K).mean()) for K in KF]
    g = [stat(f'subjects_only/FACE-FACE0/{K}', R.so('FACE', K) - R.so('FACE0', K), 'faced', 99996 + 4 * i)
         for i, K in enumerate(KF)]
    sf = [stat(f'subjects_only/EBPS-FACE/{K}', R.so('ebps', K) - R.so('FACE', K), 'faced', 107749 + 2 * i)
          for i, K in enumerate(KF)]
    for i, K in enumerate(KF):
        stat(f'subjects_only/EBPS-population/{K}', R.so('ebps', K) - R.so('population', K), 'faced', 107750 + 2 * i)
    out += [f'- subjects held out only: FACE {span(fc, 1, False)}% (K = 1-8), {span([s["est"] for s in g], 1)} '
            f'over FACE-0 (95% intervals including 0: {sum(s["ci95"][0] <= 0 <= s["ci95"][1] for s in g)} of 4)',
            f'- subjects held out only: population model {span(p0, 1, False)}%, '
            f'{span([p - float(R.lin("faced", "population", K).mean()) for p, K in zip(p0, KF)], 1)} pp above the '
            f'strict protocol; EBPS - FACE {span([s["est"] for s in sf], 1)}',
            f'- strict protocol, EBPS - FACE on FACED: {span([t3[("FACE", "faced", K)]["est"] for K in K3], 1)}']
    for ds in ('faced', 'mped'):
        kap = [closed_kappa(ds, K) for K in KS[ds]]
        out.append(f'- closed-form kappa_K at the selected c, mean over folds, {NAME[ds]}: '
                   + ', '.join(f'K={K} {v:.2f}' for K, v in zip(KS[ds], kap)))
    for ds in ('faced', 'mped'):
        pop = R.lin(ds, 'population', 4)
        out.append(f'- {NAME[ds]}, K = 4, gain over the population model: '
                   + ', '.join(f'{m} {num(float((R.few(ds, m, 4) - pop).mean()))}' for m in ('MAML-EEG', 'SIML'))
                   + f'; FACE over FACE-PRE {num(float((R.face(ds, "face", 4) - R.face(ds, "pre")).mean()))}')
    try:
        items = {'de': 99502, 'cnn': 99535, 'gnn': 99568}
        lows = []
        for bb in BACKBONES:
            d = [stat(f'deep/{bb}/MAP-MAP_linear/{K}', R.deep(bb, 'map', K) - R.lin('faced', 'map', K), 'faced',
                      items[bb] + 8 * i, 21) for i, K in enumerate(K3)]
            lows += [-s['est'] for s in d]
            out.append(f'- {bb} ({BACKBONES[bb]}): MAP calibration on the embeddings - MAP calibration on the trial '
                       f'features, K = 1, 2, 4: {", ".join(num(s["est"]) for s in d)}')
        out.append(f'- deep backbones below the linear pipeline by {min(lows):.1f}-{max(lows):.1f} pp')
    except Missing as e:
        out.append(f'- (deep backbones not available: {e})')
    on = R.lin('faced', 'population', 1)
    st = stat('faced/population_per_subject-shared', on - R.shared('population', 1), 'faced', 98505)
    out += [f'- one standardization for all subjects: population model {num(-st["est"])} pp; MAP calibration at '
            f'K = 4: {R.lin("faced", "map", 4).mean():.1f}% with and {R.shared("map", 4).mean():.1f}% without '
            f'per-subject z-scoring']
    dn = [stat(f'faced/online/online-EBPS/{K}', R.online(K) - R.lin('faced', 'ebps', K), 'faced', 107053 + i, 6)
          for i, K in enumerate(K3)]
    out.append('- online normalization, EBPS: ' + ', '.join(f'K={K} {num(s["est"])}' for K, s in zip(K3, dn))
               + f' ({", ".join(s["verdict"] for s in dn)}; {mde(dn)})')
    f_st = [STATS[f'faced/published/EBPS-{m}/{K}'] for m in PUB for K in K3] + \
        [STATS[f'faced/FACE/EBPS-FACE/{K}'] for K in K3]
    m_st = [STATS[f'mped/published/EBPS-{m}/{K}'] for m in PUB for K in K3] + \
        [STATS[f'mped/FACE/EBPS-FACE/{K}'] for K in K3]
    out.append(f'- comparisons with the published methods and FACE: FACED {mde(f_st)}, MPED {mde(m_st)}')
    full = {K: R.lin('mped', 'ebps', K) - R.lin('mped', 'ebps_rho0', K) for K in KM}
    eo = []
    for i, K in enumerate(KM):
        stat(f'mped/EBPS-LW/{K}', full[K], 'mped', 4552 + i)
        reg = R.eog('ebps', K) - R.eog('ebps_rho0', K)
        stat(f'mped/eog/EBPS-LW/{K}', reg, 'mped', 4561 + 2 * i)
        eo.append(stat(f'mped/eog/change_of_EBPS-LW/{K}', reg - full[K], 'mped', 4562 + 2 * i))
    out.append('- MPED, change of the gain of inner selection over Ledoit-Wolf when the horizontal EOG is regressed '
               'out: ' + '; '.join(f'K={K} {num(s["est"])} {ci(s["ci95"])}' for K, s in zip(KM, eo)))


def abstract(out, t3):
    three = {ds: [t3[(m, ds, K)] for m in META for K in K3] for ds in ('faced', 'mped')}
    out += [f'- versus MAML-EEG, MMR and SIML: FACED inconclusive in '
            f'{sum(s["verdict"] == stats.INCONCLUSIVE for s in three["faced"])} of 9; MPED higher by >= delta in '
            f'{sum(s["verdict"] == stats.HIGHER for s in three["mped"])} of 9',
            '- versus FACE: ' + ', '.join(f'{NAME[ds]} K={K} {t3[("FACE", ds, K)]["verdict"]}'
                                          for ds in ('faced', 'mped') for K in K3)]


def main():
    out = ['# Numbers of the paper', '',
           'Generated by scripts/13_paper_numbers.py from the results of scripts 01-11. Differences in pp, "method '
           'minus comparator"; intervals are Bonferroni-adjusted simultaneous 90% intervals for claim-family items '
           'and unadjusted 95% intervals otherwise. MDE: minimum detectable effect at 80% power.', '']
    sections = [('III-A Data and II-C Ledoit-Wolf intensity', data_section, ()),
                ('III-D. Claim families: reported items (complete family)', None, ()),
                ('Table I and Section IV-A. Mean accuracy (%)', accuracy_table, ()),
                ('Fig. 2(c) and Section IV-A. EBPS - M (pp), adjusted 90% intervals', published_differences, ()),
                ('Fig. 2(a), (b) and Section IV-B. Weight of the calibration trials', weights, ()),
                ('IV-B. Other weights and covariance shrinkage', shrinkage, ()),
                ('IV-C. Calibration gain', gains, ('t3',)),
                ('IV-D. Reliability of individual differences (the activation patterns appear only in version 1 on arXiv)',
                 decoder_section, ()),
                ('IV-E. Computational cost', timing, ()),
                ('V. Discussion', discussion, ('t3',)),
                ('Abstract (counts)', abstract, ('t3',))]
    t3 = None
    for title, fn, needs in sections:
        out += [f'## {title}', '']
        if fn is None:
            out += ['| Claim | Primary quantity | FACED | MPED |', '|---|---|---|---|']
            out += [f'| {a} | {b} | {c} | {d} |' for a, b, c, d in FAMILIES]
        elif needs and t3 is None:
            out.append('(needs the differences of Fig. 2(c))')
        else:
            try:
                r = fn(out, t3) if needs else fn(out)
                if fn is published_differences:
                    t3 = r
            except Missing as e:
                out.append(f'(not available: {e} is missing)')
        out.append('')
    text = '\n'.join(out)
    with open(config.out_path('paper_numbers.md'), 'w', encoding='utf-8') as f:
        f.write(text)
    with open(config.out_path('statistics.json'), 'w', encoding='utf-8') as f:
        json.dump(STATS, f, indent=1)
    sys.stdout.reconfigure(encoding='utf-8')
    print(text)


if __name__ == '__main__':
    main()
