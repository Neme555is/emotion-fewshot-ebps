# -*- coding: utf-8 -*-
"""What the FACED decoder uses (Section IV-E).

usage: python scripts/08_decoder.py [reliability] [patterns] [bands] [--jobs N]

reliability  R_j = tau_j^2 / (tau_j^2 + 2 sigma_j^2 / K) of the 120 features at K = 4, with all subjects as
             sources and averaged over the nine held-out block pairs -> results/decoder/reliability.json
patterns     correlation between the activation pattern of EBPS and that of its decoder at kappa = 0, mean over the
             outer draws of each target, with the (rho, c) selected in scripts/03 -> results/decoder/patterns.json
bands        all methods of scripts/03 on the features of one band (delta, theta, alpha or beta)
             -> results/decoder/bands.json  {band: {subject: {K: {method: accuracy}}}}
patterns needs results/linear/faced.json of scripts/03.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np  # noqa: E402

from ebps import config, decoder, evaluation, faced  # noqa: E402


def _limited(fn, *args):
    from threadpoolctl import threadpool_limits
    with threadpool_limits(1):
        return fn(*args)


def _order(d):
    return dict(sorted(d.items(), key=lambda kv: int(kv[0])))


def _selected_ebps(k):
    """(rho, c) of EBPS chosen for fold k in scripts/03, {K: (rho, c)}."""
    with open(config.out_path('linear', 'faced.json'), encoding='utf-8') as f:
        sel = json.load(f)['selected'][str(k)]
    return {int(K): (config.INF if s['ebps'][0] == 'inf' else float(s['ebps'][0]), float(s['ebps'][1]))
            for K, s in sel.items()}


def main():
    from joblib import Parallel, delayed
    ap = argparse.ArgumentParser()
    ap.add_argument('parts', nargs='*', default=['reliability', 'patterns', 'bands'],
                    help="any of reliability, patterns, bands (default: all)")
    ap.add_argument('--jobs', type=int, default=8)
    a = ap.parse_args()
    if set(a.parts) - {'reliability', 'patterns', 'bands'}:
        ap.error("parts: choose from reliability, patterns, bands")
    t0 = time.time()
    data, ds, folds = evaluation.faced_data()
    if 'reliability' in a.parts:
        r = _limited(decoder.reliability, data)
        out = {'features': decoder.FEATURE_NAMES, 'K': 4,
               **{q: [float(v) for v in r[q]] for q in ('tau2', 'sigma2', 'reliability')}}
        with open(config.out_path('decoder', 'reliability.json'), 'w', encoding='utf-8') as f:
            json.dump(out, f, indent=1)
        print(f'reliability: median {np.median(r["reliability"]):.4f}, {time.time() - t0:.0f} s', flush=True)
    if 'patterns' in a.parts:
        parts = Parallel(n_jobs=a.jobs)(delayed(_limited)(decoder.pattern_fold, data, ds, folds, k, _selected_ebps(k))
                                        for k in range(len(folds)))
        res = {}
        for p in parts:
            res.update({str(s): {str(K): v for K, v in r.items()} for s, r in p.items()})
        with open(config.out_path('decoder', 'patterns.json'), 'w', encoding='utf-8') as f:
            json.dump(_order(res), f, indent=1)
        print(f'activation patterns: {len(res)} subjects, {time.time() - t0:.0f} s', flush=True)
    if 'bands' in a.parts:
        jobs = [(b, k) for b in faced.FEATURE_BANDS for k in range(len(folds))]
        variants = {b: decoder.band_variant(data, b) for b in faced.FEATURE_BANDS}
        parts = Parallel(n_jobs=a.jobs)(delayed(_limited)(evaluation.fold, ds, variants[b], folds, k) for b, k in jobs)
        out = {b: {} for b in faced.FEATURE_BANDS}
        for (b, _), p in zip(jobs, parts):
            out[b].update({str(s): {str(K): o for K, o in r.items()} for s, r in p['results'].items()})
        with open(config.out_path('decoder', 'bands.json'), 'w', encoding='utf-8') as f:
            json.dump({b: _order(r) for b, r in out.items()}, f, indent=1)
        print(f'single-band variants: {time.time() - t0:.0f} s', flush=True)


if __name__ == '__main__':
    main()
