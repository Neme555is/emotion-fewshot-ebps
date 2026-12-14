# -*- coding: utf-8 -*-
"""FACED with only subjects held out and trials split at random (the protocol of most earlier work).

usage: python scripts/06_subjects_only.py [linear] [face] [--jobs N] [--folds k ...]

linear  EBPS and the population model (72 random draws per target, 18 in the inner loop; the source subjects keep
        all trials, so the test videos are part of the source data) -> results/subjects_only/linear.json
face    FACE and FACE-0 on the same draws (GPU; one pretraining per fold) -> results/subjects_only/face.json
Records: {subject: {method: {K: mean accuracy}}}.
"""
import argparse
import importlib.util
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np  # noqa: E402

from ebps import config, evaluation, face, protocol  # noqa: E402


def _fold(data, folds, k):
    from threadpoolctl import threadpool_limits
    with threadpool_limits(1):
        return evaluation.subjects_only_fold(data, folds, k)


def linear(jobs):
    from joblib import Parallel, delayed
    t0 = time.time()
    data, _, folds = evaluation.faced_data()
    parts = Parallel(n_jobs=jobs)(delayed(_fold)(data, folds, k) for k in range(len(folds)))
    res = {}
    for p in parts:
        for s, out in p['results'].items():
            res[str(s)] = {m: {str(K): o[m] for K, o in out.items()} for m in ('ebps', 'population')}
    with open(config.out_path('subjects_only', 'linear.json'), 'w', encoding='utf-8') as f:
        json.dump(dict(sorted(res.items(), key=lambda kv: int(kv[0]))), f, indent=1)
    print(f'linear: {len(res)} subjects, {time.time() - t0:.0f} s', flush=True)


def run_face(fold_list):
    import torch
    torch.set_num_threads(1)                    # CPU-side operations single-threaded, as in the runs of the paper
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    t0 = time.time()
    spec = importlib.util.spec_from_file_location('face_script', os.path.join(os.path.dirname(__file__), '05_face.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    subs, Xn, Yn, _ = mod._inputs_faced()
    folds = protocol.subject_folds(subs)
    X = torch.as_tensor(Xn, dtype=torch.float32, device=dev)
    Y = torch.as_tensor(Yn, device=dev).long()
    for k in (fold_list or range(len(folds))):
        path = config.out_path('subjects_only', 'face_folds', f'fold{k}.json')
        if os.path.exists(path):
            continue
        r = face.run_faced_subjects_only(X, Y, subs, folds, dev, [k],
                                         lambda m: print(f'{m}, {time.time() - t0:.0f} s', flush=True))
        out = {str(s): {m: {str(K): float(np.mean(v)) for K, v in d[m].items()} for m in ('FACE', 'FACE0')}
               for s, d in r.items()}
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(out, f, indent=1)
    paths = [config.out_path('subjects_only', 'face_folds', f'fold{k}.json') for k in range(len(folds))]
    if all(os.path.exists(p) for p in paths):
        merged = {}
        for p in paths:
            with open(p, encoding='utf-8') as f:
                merged.update(json.load(f))
        with open(config.out_path('subjects_only', 'face.json'), 'w', encoding='utf-8') as f:
            json.dump(dict(sorted(merged.items(), key=lambda kv: int(kv[0]))), f, indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('parts', nargs='*', default=['linear', 'face'], help="any of linear, face (default: all)")
    ap.add_argument('--jobs', type=int, default=8)
    ap.add_argument('--folds', type=int, nargs='*')
    a = ap.parse_args()
    if set(a.parts) - {'linear', 'face'}:
        ap.error("parts: choose from linear, face")
    if 'linear' in a.parts:
        linear(a.jobs)
    if 'face' in a.parts:
        run_face(a.folds)


if __name__ == '__main__':
    main()
