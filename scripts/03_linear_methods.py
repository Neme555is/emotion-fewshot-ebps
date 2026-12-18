# -*- coding: utf-8 -*-
"""EBPS, the population model, MAP calibration and the shrinkage ablations under the strict protocol.

usage: python scripts/03_linear_methods.py [faced] [mped] [--jobs N]

Writes results/linear/<dataset>.json:
    results       {subject: {K: {method: mean accuracy over held-out pairs and draws}}}
                  (balanced accuracy on MPED; methods are listed in ebps/evaluation.py; "weights" holds one
                  accuracy per value of config.KAPPA_GRID)
    selected      {fold: {K: {method: configuration chosen on the inner targets}}}
    kappa_closed  {fold: {"c_K": closed-form kappa_K averaged over the held-out pairs}}
    lw_alpha      {fold: [Ledoit-Wolf shrinkage intensity of the outer source pool, one per held-out pair]}
MPED needs the DE windows of scripts/02_prepare_mped.py. Each fold runs single-threaded (about 30 s on FACED).
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np  # noqa: E402

from ebps import config, evaluation  # noqa: E402


def _cfg(x):
    if isinstance(x, tuple):
        return [config.rho_name(v) if isinstance(v, float) and np.isinf(v) else v for v in x]
    return config.rho_name(x) if isinstance(x, float) and np.isinf(x) else x


def _fold(ds, data, folds, k):
    from threadpoolctl import threadpool_limits
    with threadpool_limits(1):
        return evaluation.fold(ds, data, folds, k)


def run(name, jobs):
    from joblib import Parallel, delayed
    t0 = time.time()
    if name == 'faced':
        data, ds, folds = evaluation.faced_data()
    else:
        z = np.load(config.out_path('mped', 'de_windows.npz'))
        data, ds, folds = evaluation.mped_data(z['de_windows'])
    parts = Parallel(n_jobs=jobs)(delayed(_fold)(ds, data, folds, k) for k in range(len(folds)))
    out = {'results': {}, 'selected': {}, 'kappa_closed': {}, 'lw_alpha': {}}
    for p in parts:
        out['results'].update({str(s): {str(K): o for K, o in r.items()} for s, r in p['results'].items()})
        out['selected'][str(p['fold'])] = {str(K): {m: _cfg(x) for m, x in s.items()} for K, s in p['selected'].items()}
        out['kappa_closed'][str(p['fold'])] = {f'{c:g}_{K}': v for (c, K), v in p['kappa_closed'].items()}
        out['lw_alpha'][str(p['fold'])] = p['lw_alpha']
    out['results'] = dict(sorted(out['results'].items(), key=lambda kv: int(kv[0])))
    path = config.out_path('linear', f'{name}.json')
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=1)
    print(f'{name}: {len(out["results"])} subjects, {time.time() - t0:.0f} s -> {path}', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('datasets', nargs='*', default=['faced', 'mped'], help="any of faced, mped (default: all)")
    ap.add_argument('--jobs', type=int, default=8)
    a = ap.parse_args()
    if set(a.datasets) - {'faced', 'mped'}:
        ap.error("datasets: choose from faced, mped")
    for name in a.datasets:
        run(name, a.jobs)


if __name__ == '__main__':
    main()
