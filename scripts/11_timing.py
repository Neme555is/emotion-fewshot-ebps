# -*- coding: utf-8 -*-
"""Computational cost of EBPS and FACE on FACED (Section IV-D).

usage: python scripts/11_timing.py [ebps] [face]

ebps  one CPU thread: the source side per fold and held-out pair (prototype statistics, between-subject variance and
      the precision matrices of all rho), the inner selection of (rho, c) per fold and one deployment, over the
      full strict-protocol evaluation
face  GPU: pretraining and meta-training for K_train = 1, 2, 4 on fold 1 and its first held-out pair, one deployment
      (10 adapter steps and scoring; two draws per K for the fold's targets after one warm-up call) and the number
      of trainable and adapted parameters
-> results/timing.json (medians and quartiles). The duration of the full FACE evaluation is recorded by
scripts/05_face.py (results/face/faced_timing.json). Timings depend on the machine.
"""
import argparse
import json
import os
import platform
import sys
from time import perf_counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np  # noqa: E402

from ebps import config, evaluation, face, faced, linear, protocol  # noqa: E402
from ebps.source import Source  # noqa: E402


def _q(v):
    v = np.asarray(v, float)
    return dict(median=float(np.median(v)), q25=float(np.percentile(v, 25)), q75=float(np.percentile(v, 75)), n=len(v))


def ebps_timing():
    from threadpoolctl import threadpool_limits
    data, ds, folds = evaluation.faced_data()
    subs = sorted(data)
    acc = protocol.accuracy
    src_T, src_fold, inner, dep = [], [], [], []
    dep_tot, n_calls = 0.0, 0
    with threadpool_limits(1):
        for k in range(len(folds)):
            pool_eval, pool_tune, tune_subs = protocol.pools(folds, k, subs)
            src = Source(data)
            tf = 0.0
            for T in faced.TEST_PAIRS:
                t = perf_counter()
                src.proto(pool_eval, T)
                src.tau2(pool_eval, T)
                for r in config.RHOS:
                    src.precision(pool_eval, T, r)
                dt = perf_counter() - t
                src_T.append(dt)
                tf += dt
            src_fold.append(tf)
            t = perf_counter()
            tot = {(K, x): 0.0 for K in ds.KS for x in config.EBPS_GRID}
            for u in tune_subs:
                X, y, vids = data[u]
                for K in ds.KS:
                    for si, te, T, cal in ds.instances(u, y, vids, K, True):
                        for x in config.EBPS_GRID:
                            tot[(K, x)] += acc(linear.ebps_score(src, pool_tune, T, X[cal], y[cal], X[te], *x), y[te])
            sel = {K: protocol.pick(config.EBPS_GRID, {x: tot[(K, x)] for x in config.EBPS_GRID}) for K in ds.KS}
            inner.append(perf_counter() - t)
            for s in folds[k]:
                if s not in data:
                    continue
                X, y, vids = data[s]
                n_all, t_all = 0, 0.0
                for K in ds.KS:
                    inst = list(ds.instances(s, y, vids, K, False))
                    t = perf_counter()
                    for si, te, T, cal in inst:
                        linear.ebps_score(src, pool_eval, T, X[cal], y[cal], X[te], *sel[K])
                    t_all += perf_counter() - t
                    n_all += len(inst)
                dep.append(t_all / n_all)
                dep_tot += t_all
                n_calls += n_all
            print(f'EBPS fold {k}: source side {tf:.2f} s, inner selection {inner[-1]:.2f} s', flush=True)
    d = next(iter(data.values()))[0].shape[1]
    est = float(np.median(src_fold) * len(folds) + np.median(inner) * len(folds) + np.median(dep) * n_calls)
    return dict(source_per_fold_pair=_q(src_T), source_per_fold=_q(src_fold), inner_selection_per_fold=_q(inner),
                deploy_per_call=_q(dep), n_calls=n_calls, measured_total_s=float(sum(src_fold) + sum(inner) + dep_tot),
                estimated_total_s=est, n_weights=d, n_source_statistics=d * d + d + 2)


def face_timing():
    import torch
    torch.set_num_threads(1)                    # CPU-side operations single-threaded, as in the runs of the paper
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    dev = 'cuda'
    sync = torch.cuda.synchronize
    subs = faced.included()
    folds = protocol.subject_folds(subs)
    positions = {s: {v: d['pos'] for v, d in faced.ratings(s).items()} for s in subs}
    Xw = np.stack([face.window_inputs(faced.window_features(faced.de_windows(s))[0]) for s in subs])
    X = torch.as_tensor(Xw.reshape(len(subs), 24, -1, face.C_CH, face.N_BAND), device=dev)
    vids = faced.VALENCE_VIDEOS
    y = (faced.VALENCE[vids - 1] > 0).astype(int)
    Y = torch.as_tensor(np.stack([y] * len(subs)), device=dev).long()
    pos = {s: i for i, s in enumerate(subs)}
    FACE, _, _ = face.make_modules()
    k, T = 1, faced.TEST_PAIRS[0]
    fold_of = {s: f for f, ss in enumerate(folds) for s in ss}
    targets = list(folds[k])
    pool_idx = np.array([pos[s] for s in subs if fold_of[s] != k])
    kept = np.where(~np.isin(vids, list(T)))[0]
    kept_of = {si: kept for si in pool_idx}
    idx = np.array([(si, t, w) for si in pool_idx for t in kept for w in range(X.shape[2])])
    blocks = sorted({faced.VIDEO_POSITION[int(v)][0] for v in T})
    torch.manual_seed(face.seed_of(k, *blocks, 7))
    base = FACE().to(dev)
    sync()
    t = perf_counter()
    hg, hc = face.pretrain(base, X, Y, idx, face.seed_of(k, *blocks), dev)
    sync()
    pre = perf_counter() - t
    state = {n: v.detach().clone() for n, v in base.state_dict().items()}
    meta, dep = {}, []
    warm = True
    for Kt in (1, 2, 4):
        torch.manual_seed(face.seed_of(k, *blocks, Kt, 7))
        net = FACE().to(dev)
        net.load_state_dict(state)
        sync()
        t = perf_counter()
        face.meta_train(net, X, Y, pool_idx, kept_of, Kt, face.seed_of(k, *blocks, Kt))
        sync()
        meta[str(Kt)] = perf_counter() - t
        net.train()
        for s in targets:
            blk = faced.presentation_blocks(vids, positions[s])
            Xs = X[pos[s]]
            for K in ([Kt] if Kt < 4 else [4, 8]):
                inst = [(te, cal) for _, te, T_, cal in protocol.instances(y, blk, vids, K, config.N_DRAWS_EVAL,
                                                                           protocol.faced_seed(s, False)) if T_ == T]
                inst = inst[:2] if len(inst) >= 2 else inst * 2
                for te, cal in inst:
                    if warm:
                        face.deploy(net, Xs, y, cal)
                        warm = False
                    sync()
                    t = perf_counter()
                    face.deploy(net, Xs, y, cal)
                    sync()
                    dep.append(perf_counter() - t)
        print(f'FACE: meta-training for K_train = {Kt}, {meta[str(Kt)]:.1f} s', flush=True)
    theta = set(face.theta_names(net))
    return dict(fold=k, pair=blocks, pretrain_s=pre, meta_train_s=meta, deploy_per_call=_q(dep),
                n_params_trainable=int(sum(p.numel() for p in net.parameters() if p.requires_grad)),
                n_params_adapted=int(sum(p.numel() for n, p in net.named_parameters() if n in theta)),
                n_params_pretrain_heads=int(sum(p.numel() for m in (hg, hc) for p in m.parameters())),
                adapter_steps=face.M_INNER, device=torch.cuda.get_device_name(0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('parts', nargs='*', default=['ebps', 'face'], help='any of ebps, face (default: both)')
    a = ap.parse_args()
    if set(a.parts) - {'ebps', 'face'}:
        ap.error('parts: choose from ebps, face')
    path = config.out_path('timing.json')
    res = {}
    if os.path.exists(path):
        with open(path, encoding='utf-8') as f:
            res = json.load(f)
    res['cpu'] = platform.processor()
    for part in a.parts:
        res[part] = ebps_timing() if part == 'ebps' else face_timing()
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(res, f, indent=1)


if __name__ == '__main__':
    main()
