# -*- coding: utf-8 -*-
"""MPED with the horizontal EOG regressed out of the DE windows (Section V, "Limitations").

usage: python scripts/09_eog.py [--jobs N]

The log power of the horizontal EOG (1-8 Hz, per 1-s window) is regressed out of every DE window within each
session (least squares on [1, EOG power], no labels), the windows are normalized as in the main analysis, and all
methods of scripts/03 are rerun -> results/eog/mped.json {subject: {K: {method: balanced accuracy}}}.
Needs results/mped/signals.npz and results/mped/de_windows.npz of scripts/02.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np  # noqa: E402

from ebps import config, evaluation, mped  # noqa: E402


def _fold(ds, data, folds, k):
    from threadpoolctl import threadpool_limits
    with threadpool_limits(1):
        return evaluation.fold(ds, data, folds, k)


def main():
    from joblib import Parallel, delayed
    from threadpoolctl import threadpool_limits
    ap = argparse.ArgumentParser()
    ap.add_argument('--jobs', type=int, default=8)
    a = ap.parse_args()
    t0 = time.time()
    sig = np.load(config.out_path('mped', 'signals.npz'))
    feat = np.load(config.out_path('mped', 'de_windows.npz'))
    vi = np.array([list(mped.VIDEO_SEGMENTS).index(v) for v in mped.VALENCE_VIDEOS])
    data = {}
    with threadpool_limits(1):
        for s in range(feat['de_windows'].shape[0]):
            e = mped.eog_log_power(sig['heog'][s][vi])
            W = mped.regress_sessions(feat['de_windows'][s][vi].astype(np.float64), e)
            data[s] = (mped.normalize(W)[0], mped.VALENCE_Y.copy(), mped.VALENCE_VIDEOS.copy())
    _, ds, folds = evaluation.mped_data(feat['de_windows'])
    parts = Parallel(n_jobs=a.jobs)(delayed(_fold)(ds, data, folds, k) for k in range(len(folds)))
    res = {}
    for p in parts:
        res.update({str(s): {str(K): o for K, o in r.items()} for s, r in p['results'].items()})
    with open(config.out_path('eog', 'mped.json'), 'w', encoding='utf-8') as f:
        json.dump(dict(sorted(res.items(), key=lambda kv: int(kv[0]))), f, indent=1)
    print(f'EOG-regressed MPED: {len(res)} subjects, {time.time() - t0:.0f} s', flush=True)


if __name__ == '__main__':
    main()
