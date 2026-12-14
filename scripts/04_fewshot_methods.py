# -*- coding: utf-8 -*-
"""Published few-shot methods (ITSA, MetaBaseline, MAML-EEG, MMR, SIML) under the strict protocol.

usage: python scripts/04_fewshot_methods.py [faced] [mped] [--jobs N] [--folds k ...]

Writes results/fewshot/<dataset>.json:
    results   {subject: {method: {K: mean accuracy}}} (balanced accuracy on MPED)
    selected  {fold: {"K_method": configuration chosen on the inner targets}}
Folds run in parallel, each single-threaded on the CPU; on FACED one fold takes about 1.5 h, all ten about 2.5 h
with eight processes. Finished folds are kept in results/fewshot/<dataset>_folds/ and skipped when the script is
run again. MPED needs the DE windows of scripts/02_prepare_mped.py.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np  # noqa: E402

from ebps import config, evaluation, fewshot  # noqa: E402


def _fold(ds, data, folds, k, path):
    import torch
    from threadpoolctl import threadpool_limits
    torch.set_num_threads(1)
    with threadpool_limits(1):
        r = fewshot.fold(ds, data, folds, k, log=lambda msg: print(f'{ds.name} {msg}', flush=True))
    out = dict(fold=k, results={str(s): {m: {str(K): v for K, v in d.items()} for m, d in res.items()}
                                for s, res in r['results'].items()},
               selected={key: list(c) for key, c in r['selected'].items()})
    tmp = path + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=1)
    os.replace(tmp, path)
    return k


def run(name, jobs, only):
    from joblib import Parallel, delayed
    t0 = time.time()
    if name == 'faced':
        data, ds, folds = evaluation.faced_data()
    else:
        z = np.load(config.out_path('mped', 'de_windows.npz'))
        data, ds, folds = evaluation.mped_data(z['de_windows'])
    path = {k: config.out_path('fewshot', f'{name}_folds', f'fold{k}.json') for k in range(len(folds))}
    todo = [k for k in (only or range(len(folds))) if not os.path.exists(path[k])]
    for k in Parallel(n_jobs=jobs, return_as='generator_unordered')(delayed(_fold)(ds, data, folds, k, path[k])
                                                                   for k in todo):
        print(f'{name}: fold {k} done, {time.time() - t0:.0f} s', flush=True)
    if all(os.path.exists(p) for p in path.values()):
        out = {'results': {}, 'selected': {}}
        for k, p in path.items():
            with open(p, encoding='utf-8') as f:
                r = json.load(f)
            out['results'].update(r['results'])
            out['selected'][str(k)] = r['selected']
        out['results'] = dict(sorted(out['results'].items(), key=lambda kv: int(kv[0])))
        with open(config.out_path('fewshot', f'{name}.json'), 'w', encoding='utf-8') as f:
            json.dump(out, f, indent=1)
    print(f'{name}: {len(todo)} folds run, {time.time() - t0:.0f} s', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('datasets', nargs='*', default=['faced', 'mped'], help="any of faced, mped (default: all)")
    ap.add_argument('--jobs', type=int, default=8)
    ap.add_argument('--folds', type=int, nargs='*')
    a = ap.parse_args()
    if set(a.datasets) - {'faced', 'mped'}:
        ap.error("datasets: choose from faced, mped")
    for name in a.datasets:
        run(name, a.jobs, a.folds)


if __name__ == '__main__':
    main()
