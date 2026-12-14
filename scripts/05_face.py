# -*- coding: utf-8 -*-
"""FACE (reimplementation) under the strict protocol, with FACE-0 and FACE-PRE.

usage: python scripts/05_face.py [faced] [mped] [--folds k ...]

Writes results/face/<dataset>.json: {subject: {'face': {K: mean accuracy}, 'face0': {K: ...}, 'pre': ...}}
(balanced accuracy on MPED); for FACED also results/face/faced_timing.json, the wall time of pretraining and of
meta-training plus deployment per K_train for every fold and held-out pair (Section IV-D).
Runs on the GPU if one is available (cuDNN in deterministic mode); about 16 min per FACED fold and 7 min per MPED
fold on one RTX 5070 Ti. Finished folds are kept in results/face/<dataset>_folds/ and skipped on a rerun.
MPED needs the DE windows of scripts/02_prepare_mped.py.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np  # noqa: E402

from ebps import config, face, faced, mped, protocol  # noqa: E402


def _inputs_faced():
    subs = faced.included()
    Xw = np.stack([face.window_inputs(faced.window_features(faced.de_windows(s))[0]) for s in subs])
    Y = np.stack([(faced.VALENCE[faced.VALENCE_VIDEOS - 1] > 0).astype(int) for _ in subs])
    positions = {s: {v: d['pos'] for v, d in faced.ratings(s).items()} for s in subs}
    return subs, Xw.reshape(len(subs), 24, -1, face.C_CH, face.N_BAND), Y, positions


def _inputs_mped():
    z = np.load(config.out_path('mped', 'de_windows.npz'))['de_windows']
    vi = np.array([list(mped.VIDEO_SEGMENTS).index(v) for v in mped.VALENCE_VIDEOS])
    W = np.stack([mped.normalize(z[s][vi].astype(np.float64))[1] for s in range(z.shape[0])])
    Y = np.stack([mped.VALENCE_Y for _ in range(z.shape[0])])
    return W.reshape(z.shape[0], 24, -1, face.C_CH, face.N_BAND), Y


def run(name, fold_list):
    import torch
    torch.set_num_threads(1)                    # CPU-side operations single-threaded, as in the runs of the paper
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    t0 = time.time()
    if name == 'faced':
        subs, Xn, Yn, positions = _inputs_faced()
        folds = protocol.subject_folds(subs)
    else:
        Xn, Yn = _inputs_mped()
        folds = mped.subject_folds(Xn.shape[0])
    X = torch.as_tensor(Xn, dtype=torch.float32, device=dev)
    Y = torch.as_tensor(Yn, device=dev).long()
    for k in (fold_list or range(len(folds))):
        path = config.out_path('face', f'{name}_folds', f'fold{k}.json')
        if os.path.exists(path):
            continue
        def log(m):
            print(f'{name} {m}, {time.time() - t0:.0f} s', flush=True)
        if name == 'faced':
            tm = {}
            r = face.run_faced(X, Y, subs, folds, positions, dev, [k], log, timing=tm)
            with open(config.out_path('face', f'{name}_folds', f'timing{k}.json'), 'w', encoding='utf-8') as f:
                json.dump(tm, f, indent=1)
            out = {str(s): {'face': {str(K): d['FACE'][K] / d['_n'][K] for K in d['FACE']},
                            'face0': {str(K): d['FACE0'][K] / d['_n'][f'0_{K}'] for K in d['FACE0']},
                            'pre': d['PRE'] / d['_n']['PRE']} for s, d in r.items()}
        else:
            r = face.run_mped(X, Y, folds, dev, [k], log)
            out = {str(s): {'face': {str(K): float(np.mean(v)) for K, v in d['FACE'].items()},
                            'face0': {str(K): float(np.mean(v)) for K, v in d['FACE0'].items()},
                            'pre': float(np.mean(d['PRE']))} for s, d in r.items()}
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(out, f, indent=1)
    paths = [config.out_path('face', f'{name}_folds', f'fold{k}.json') for k in range(len(folds))]
    if all(os.path.exists(p) for p in paths):
        merged = {}
        for p in paths:
            with open(p, encoding='utf-8') as f:
                merged.update(json.load(f))
        with open(config.out_path('face', f'{name}.json'), 'w', encoding='utf-8') as f:
            json.dump(dict(sorted(merged.items(), key=lambda kv: int(kv[0]))), f, indent=1)
        if name == 'faced':
            tm = {}
            for k in range(len(folds)):
                with open(config.out_path('face', f'{name}_folds', f'timing{k}.json'), encoding='utf-8') as f:
                    tm.update(json.load(f))
            with open(config.out_path('face', f'{name}_timing.json'), 'w', encoding='utf-8') as f:
                json.dump(tm, f, indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('datasets', nargs='*', default=['faced', 'mped'], help="any of faced, mped (default: all)")
    ap.add_argument('--folds', type=int, nargs='*')
    a = ap.parse_args()
    if set(a.datasets) - {'faced', 'mped'}:
        ap.error("datasets: choose from faced, mped")
    for name in a.datasets:
        run(name, a.folds)


if __name__ == '__main__':
    main()
