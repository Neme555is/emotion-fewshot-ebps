# -*- coding: utf-8 -*-
"""FACED without the offline per-subject z-scoring (Section V, "Offline transductive setting and online use").

usage: python scripts/07_normalization.py [online] [shared] [--jobs N]

online  EBPS with the target's z-scoring statistics estimated from the 2K calibration trials of each deployment
        (second-level scale from the source subjects of the pool) -> results/normalization/online.json
shared  one standardization for all subjects (trial means of the raw DE windows standardized over all subjects);
        all methods of scripts/03 on these features -> results/normalization/shared.json
Records: {subject: {K: accuracy}} (online) and {subject: {K: {method: accuracy}}} (shared), plus the selections.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ebps import config, evaluation, faced, online  # noqa: E402


def _cfg(x):
    return [config.rho_name(x[0]), x[1]]


def _online_fold(data, raws, ds, folds, k):
    from threadpoolctl import threadpool_limits
    with threadpool_limits(1):
        return online.online_fold(data, raws, ds, folds, k)


def _shared_fold(ds, data, folds, k):
    from threadpoolctl import threadpool_limits
    with threadpool_limits(1):
        return evaluation.fold(ds, data, folds, k)


def main():
    from joblib import Parallel, delayed
    ap = argparse.ArgumentParser()
    ap.add_argument('parts', nargs='*', default=['online', 'shared'], help="any of online, shared (default: all)")
    ap.add_argument('--jobs', type=int, default=8)
    a = ap.parse_args()
    if set(a.parts) - {'online', 'shared'}:
        ap.error("parts: choose from online, shared")
    t0 = time.time()
    data, ds, folds = evaluation.faced_data()
    raws = {s: online.raw_trials(faced.de_windows(s)) for s in sorted(data)}
    order = lambda d: dict(sorted(d.items(), key=lambda kv: int(kv[0])))  # noqa: E731
    if 'online' in a.parts:
        parts = Parallel(n_jobs=a.jobs)(delayed(_online_fold)(data, raws, ds, folds, k) for k in range(len(folds)))
        out = {'results': {}, 'selected': {}}
        for p in parts:
            out['results'].update({str(s): {str(K): v for K, v in r.items()} for s, r in p['results'].items()})
            out['selected'][str(p['fold'])] = {str(K): _cfg(x) for K, x in p['selected'].items()}
        out['results'] = order(out['results'])
        with open(config.out_path('normalization', 'online.json'), 'w', encoding='utf-8') as f:
            json.dump(out, f, indent=1)
        print(f'online: {len(out["results"])} subjects, {time.time() - t0:.0f} s', flush=True)
    if 'shared' in a.parts:
        off = online.shared_standardization(raws)
        parts = Parallel(n_jobs=a.jobs)(delayed(_shared_fold)(ds, off, folds, k) for k in range(len(folds)))
        out = {'results': {}}
        for p in parts:
            out['results'].update({str(s): {str(K): o for K, o in r.items()} for s, r in p['results'].items()})
        out['results'] = order(out['results'])
        with open(config.out_path('normalization', 'shared.json'), 'w', encoding='utf-8') as f:
            json.dump(out, f, indent=1)
        print(f'shared standardization: {len(out["results"])} subjects, {time.time() - t0:.0f} s', flush=True)


if __name__ == '__main__':
    main()
