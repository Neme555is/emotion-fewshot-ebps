# -*- coding: utf-8 -*-
"""Deep backbones with MAP calibration on FACED (Section V, "Why calibration gains are small").

usage: python scripts/10_deep_backbones.py [de] [cnn] [gnn] [--steps train calibrate] [--jobs N]

train      GPU: one backbone per fold, held-out block pair and source pool (inner and outer; 180 per backbone,
           about 3 s each for de, 17 s for cnn and 4 s for gnn on one RTX 5070 Ti); the trial embeddings of all
           subjects -> results/deep/<backbone>/<inner|outer>_<fold>_<pair>.npz. Finished backbones are skipped.
calibrate  CPU: population model and MAP calibration on the z-scored embeddings with the inner selection of
           scripts/03 -> results/deep/<backbone>.json {subject: {K: {population, map}}}
The backbones are described in ebps/deep.py; cnn reads the preprocessed EEG (FACED Processed_data).
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np  # noqa: E402

from ebps import config, deep, evaluation, faced, protocol  # noqa: E402

BACKBONES = ('de', 'cnn', 'gnn')
STEPS = ('train', 'calibrate')


def emb_path(bb, level, k, T):
    return config.out_path('deep', bb, f'{level}_{k}_{deep.pair_key(T)}.npz')


def train(bb):
    import torch
    from threadpoolctl import threadpool_limits
    torch.set_num_threads(1)                    # CPU-side operations single-threaded, as in the runs of the paper
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    t0 = time.time()
    subs = faced.included()
    folds = protocol.subject_folds(subs)
    with threadpool_limits(1):
        X = deep.cnn_inputs(subs) if bb == 'cnn' else deep.de_inputs(subs)
    print(f'{bb}: inputs {X.shape}, {time.time() - t0:.0f} s', flush=True)
    log_path = config.out_path('deep', bb, 'train_log.json')
    log = {}
    if os.path.exists(log_path):
        with open(log_path, encoding='utf-8') as f:
            log = json.load(f)

    def save(level, k, T, E, info):
        np.savez(emb_path(bb, level, k, T), emb=E, subjects=np.array(subs))
        log[f'{level}_{k}_{deep.pair_key(T)}'] = info
        with open(log_path, 'w', encoding='utf-8') as f:
            json.dump(log, f, indent=1)

    deep.train(bb, X, subs, folds, dev, done=lambda level, k, T: os.path.exists(emb_path(bb, level, k, T)),
               save=save, log=lambda m: print(f'{m}, total {time.time() - t0:.0f} s', flush=True))


def _calibrate_fold(bb, subs, positions, folds, k):
    from threadpoolctl import threadpool_limits

    def load(level, T):
        z = np.load(emb_path(bb, level, k, T))
        assert list(z['subjects']) == list(subs)
        return z['emb']
    with threadpool_limits(1):
        return deep.calibrate_fold(load, subs, evaluation.Faced(positions), folds, k)


def calibrate(bb, jobs):
    from joblib import Parallel, delayed
    t0 = time.time()
    subs = faced.included()
    folds = protocol.subject_folds(subs)
    positions = {s: {v: d['pos'] for v, d in faced.ratings(s).items()} for s in subs}
    parts = Parallel(n_jobs=jobs)(delayed(_calibrate_fold)(bb, subs, positions, folds, k) for k in range(len(folds)))
    res, sel = {}, {}
    for p in parts:
        res.update({str(s): {str(K): o for K, o in r.items()} for s, r in p['results'].items()})
        sel[str(p['fold'])] = {str(K): {'population': s['population'], 'map': list(s['map'])}
                               for K, s in p['selected'].items()}
    out = {'results': dict(sorted(res.items(), key=lambda kv: int(kv[0]))), 'selected': sel}
    with open(config.out_path('deep', f'{bb}.json'), 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=1)
    print(f'{bb}: calibration of {len(res)} subjects, {time.time() - t0:.0f} s', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('backbones', nargs='*', default=list(BACKBONES), help='any of de, cnn, gnn (default: all)')
    ap.add_argument('--steps', nargs='+', default=list(STEPS), help='train and/or calibrate (default: both)')
    ap.add_argument('--jobs', type=int, default=8)
    a = ap.parse_args()
    if set(a.backbones) - set(BACKBONES) or set(a.steps) - set(STEPS):
        ap.error('backbones: de, cnn, gnn; steps: train, calibrate')
    for bb in a.backbones:
        if 'train' in a.steps:
            train(bb)
        if 'calibrate' in a.steps:
            calibrate(bb, a.jobs)


if __name__ == '__main__':
    main()
