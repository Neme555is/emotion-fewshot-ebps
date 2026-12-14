# -*- coding: utf-8 -*-
"""FACE (Liu, Chen and Zhang, IEEE Trans. Affect. Comput., early access 2026), reimplemented from Section III and
Algorithm 1 of the paper; the authors' code is not public.

Input: 1-s DE windows of the 30 shared channels x 4 bands. A dynamic graph-convolution encoder and a CNN on a
32 x 32 scalp image are fused by cross-view attention and an adapter. Pretraining trains both encoders with linear
heads (label-smoothed cross-entropy); with summed outputs these heads form FACE's own population model (FACE-PRE).
Meta-training learns all parameters by MAML over episodes of the source subjects, and deployment takes ten gradient
steps on the attention, adapter and output parameters with the calibration trials. FACE-0 is the meta-trained
model before these steps. Hyperparameters that the paper does not give were fixed before the runs.
"""
import numpy as np

from . import config, faced

C_CH, N_BAND, D_G = 30, 4, 120
HEADS, D_A, R_RED, H_GCN, CNN_CH = 2, 32, 2, 16, 64
PRE_EPOCHS, PRE_BATCH, PRE_LR, SMOOTH = 50, 256, 1e-3, 0.1
N_EPISODES, N_SUBJ, Q_WIN, M_INNER, ALPHA, BETA = 50, 2, 20, 10, 0.01, 1e-3
META_PREFIX = ('q_s.', 'k_s.', 'k_g.', 'v_g.', 'o.', 'l1.', 'bn1.', 'l2.', 'bn2.', 'fc.')

# 10-10 names -> position on a 9 x 9 grid (rows from frontal to occipital)
GRID = {'Fp1': (0, 3), 'Fp2': (0, 5), 'F7': (2, 0), 'F3': (2, 2), 'Fz': (2, 4), 'F4': (2, 6), 'F8': (2, 8),
        'FC5': (3, 1), 'FC1': (3, 3), 'FC2': (3, 5), 'FC6': (3, 7),
        'T7': (4, 0), 'C3': (4, 2), 'Cz': (4, 4), 'C4': (4, 6), 'T8': (4, 8),
        'CP5': (5, 1), 'CP1': (5, 3), 'CP2': (5, 5), 'CP6': (5, 7),
        'P7': (6, 0), 'P3': (6, 2), 'Pz': (6, 4), 'P4': (6, 6), 'P8': (6, 8),
        'PO3': (7, 3), 'PO4': (7, 5), 'O1': (8, 3), 'Oz': (8, 4), 'O2': (8, 5)}


def _torch():
    import torch
    import torch.nn as nn
    import torch.nn.functional as Fn
    return torch, nn, Fn


def grid_flat():
    idx = [GRID[c][0] * 9 + GRID[c][1] for c in faced.CHANNELS]
    assert len(set(idx)) == C_CH
    return idx


def projection_matrix():
    """(1024, 30): channels to the 9 x 9 grid (empty cells 0), then bilinear interpolation to 32 x 32, as one matrix."""
    torch, _, Fn = _torch()
    E = torch.zeros(C_CH, 1, 81, dtype=torch.float64)
    E[torch.arange(C_CH), 0, torch.as_tensor(grid_flat())] = 1.0
    up = Fn.interpolate(E.view(C_CH, 1, 9, 9), size=(32, 32), mode='bilinear', align_corners=False)
    return up.view(C_CH, 1024).T.float()


def smooth_ce(logits, y, eps=SMOOTH):
    _, _, Fn = _torch()
    return Fn.cross_entropy(logits, y, label_smoothing=eps)


# ── Network ───────────────────────────────────────────────────────────────────
def make_modules():
    torch, nn, Fn = _torch()

    def bn1(d):
        return nn.BatchNorm1d(d, track_running_stats=False)

    def bn2(d):
        return nn.BatchNorm2d(d, track_running_stats=False)

    class DGCN(nn.Module):
        def __init__(self):
            super().__init__()
            self.A0 = nn.Parameter(torch.empty(C_CH, C_CH))
            nn.init.xavier_uniform_(self.A0)
            self.W1 = nn.Parameter(torch.empty(C_CH // R_RED, C_CH))
            self.W2 = nn.Parameter(torch.empty(C_CH, C_CH // R_RED))
            nn.init.xavier_uniform_(self.W1)
            nn.init.xavier_uniform_(self.W2)
            self.c1 = nn.Conv2d(1, H_GCN, (1, 3), padding=(0, 1))
            self.b1 = bn2(H_GCN)
            self.c2 = nn.Conv2d(H_GCN, 1, (1, 3), padding=(0, 1))
            self.b2 = bn2(1)
            self.bz = bn1(C_CH * N_BAND)

        def adjacency(self):
            A = torch.sigmoid(self.W2 @ torch.relu(self.W1 @ self.A0))
            return A / A.sum(1, keepdim=True)                       # L = D^-1 A_d

        def forward(self, x):                                       # x (N, C, B)
            h = self.b2(self.c2(torch.relu(self.b1(self.c1(x.unsqueeze(1)))))).squeeze(1)
            z = torch.einsum('cd,ndb->ncb', self.adjacency(), h) + x
            return self.bz(z.reshape(len(x), -1))

    class Conv3(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv2d(N_BAND, CNN_CH, 3, padding=1), bn2(CNN_CH), nn.ReLU(), nn.MaxPool2d(2),
                nn.Conv2d(CNN_CH, CNN_CH, 3, padding=1), bn2(CNN_CH), nn.ReLU(), nn.MaxPool2d(2),
                nn.Conv2d(CNN_CH, CNN_CH, 3, padding=1), bn2(CNN_CH), nn.ReLU())

        def forward(self, s):
            return self.net(s).flatten(1)                            # (N, 64 * 8 * 8)

    class FACE(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer('Pm', projection_matrix())
            self.gcn, self.cnn = DGCN(), Conv3()
            self.Wsg = nn.Linear(CNN_CH * 64, D_G)
            for n in ('q_s', 'k_s', 'k_g', 'v_g', 'o'):
                setattr(self, n, nn.Linear(D_G, D_G))
            self.l1, self.bn1 = nn.Linear(2 * D_G, D_A), bn1(D_A)
            self.l2, self.bn2 = nn.Linear(D_A, 2 * D_G), bn1(2 * D_G)
            self.fc = nn.Linear(2 * D_G, 2)

        def spatial(self, x):
            return torch.einsum('pc,ncb->nbp', self.Pm, x).reshape(len(x), N_BAND, 32, 32)

        def attn_weight(self, zt, zg):
            n, dh = len(zt), D_G // HEADS
            Q = self.q_s(zt).view(n, HEADS, dh)
            ss = (Q * self.k_s(zt).view(n, HEADS, dh)).sum(-1) / dh ** 0.5
            sg = (Q * self.k_g(zg).view(n, HEADS, dh)).sum(-1) / dh ** 0.5
            return torch.sigmoid(sg - ss)                            # Eq. 9: exp(sg) / (exp(ss) + exp(sg))

        def forward(self, x):
            zg = self.gcn(x)
            zt = self.Wsg(self.cnn(self.spatial(x)))
            A = self.attn_weight(zt, zg)
            Vg = self.v_g(zg).view(len(x), HEADS, D_G // HEADS)
            zu = torch.cat([zt + self.o((A.unsqueeze(-1) * Vg).reshape(len(x), D_G)), zg], 1)
            a = torch.relu(self.bn2(self.l2(torch.relu(self.bn1(self.l1(zu)))))) + zu
            return self.fc(a)

    return FACE, DGCN, Conv3


def theta_names(net):
    return [n for n, _ in net.named_parameters() if n.startswith(META_PREFIX)]


def adapt(net, params, x, y, steps=M_INNER, alpha=ALPHA, create_graph=False):
    """Inner loop: ``steps`` SGD steps on the attention, adapter and output parameters only."""
    torch, _, _ = _torch()
    from torch.func import functional_call
    names = theta_names(net)
    fast = dict(params)
    for _ in range(steps):
        loss = smooth_ce(functional_call(net, fast, (x,)), y)
        g = torch.autograd.grad(loss, [fast[n] for n in names], create_graph=create_graph)
        for n, gi in zip(names, g):
            fast[n] = fast[n] - alpha * gi
    return fast


# ── Training ──────────────────────────────────────────────────────────────────
def pretrain(net, X, Y, idx, seed, device, epochs=PRE_EPOCHS):
    """Supervised training of both encoders with linear heads; idx (n, 3) = (subject, trial, window).
    Returns the two heads (FACE-PRE uses them)."""
    torch, nn, _ = _torch()
    torch.manual_seed(seed)
    hg, hc = nn.Linear(D_G, 2).to(device), nn.Linear(CNN_CH * 64, 2).to(device)
    ps = list(net.gcn.parameters()) + list(net.cnn.parameters()) + list(hg.parameters()) + list(hc.parameters())
    opt = torch.optim.Adam(ps, lr=PRE_LR)
    g = torch.Generator(device=device).manual_seed(seed)
    I = torch.as_tensor(idx, device=device)
    net.train()
    for _ in range(epochs):
        perm = torch.randperm(len(I), device=device, generator=g)
        for i in range(0, len(I), PRE_BATCH):
            b = I[perm[i:i + PRE_BATCH]]
            if len(b) < 2:
                continue
            x, y = X[b[:, 0], b[:, 1], b[:, 2]], Y[b[:, 0], b[:, 1]]
            loss = smooth_ce(hg(net.gcn(x)), y) + smooth_ce(hc(net.cnn(net.spatial(x))), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    return hg, hc


def episode(rng, X, Y, si, kept, ytr, K):
    """Source subject si: support = all windows of K retained trials per class; query = Q_WIN windows per class from
    the other retained trials (disjoint trials)."""
    torch, _, _ = _torch()
    nw = X.shape[2]
    sup_t, qry = [], []
    for c in (1, 0):
        tr = kept[ytr == c]
        s = rng.choice(tr, K, replace=False)
        rest = np.setdiff1d(tr, s)
        assert not set(s.tolist()) & set(rest.tolist())
        sup_t.extend(s.tolist())
        flat = rng.choice(len(rest) * nw, Q_WIN, replace=False)
        qry.extend((int(rest[f // nw]), int(f % nw)) for f in flat)
    dev = X.device
    st = torch.as_tensor(sup_t, device=dev)
    xs = X[si, st].reshape(-1, X.shape[-2], X.shape[-1])
    ys = Y[si, st].repeat_interleave(nw)
    qt = torch.as_tensor([q[0] for q in qry], device=dev)
    qw = torch.as_tensor([q[1] for q in qry], device=dev)
    return xs, ys, X[si, qt, qw], Y[si, qt]


def meta_train(net, X, Y, pool_idx, kept_of, K, seed, n_ep=N_EPISODES, ep_fn=None):
    """MAML over episodes of N_SUBJ source subjects per step; ep_fn defaults to :func:`episode`."""
    torch, _, _ = _torch()
    from torch.func import functional_call
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    opt = torch.optim.Adam(net.parameters(), lr=BETA)
    Ynp = Y.cpu().numpy()
    net.train()
    for _ in range(n_ep):
        params = dict(net.named_parameters()) | dict(net.named_buffers())
        loss = 0.0
        for si in rng.choice(pool_idx, N_SUBJ, replace=False):
            kept = kept_of[si]
            xs, ys, xq, yq = (ep_fn or episode)(rng, X, Y, si, kept, Ynp[si, kept], K)
            fast = adapt(net, params, xs, ys, create_graph=True)
            loss = loss + smooth_ce(functional_call(net, fast, (xq,)), yq)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()


def predict(net, params, X_s):
    """All windows of the target's trials in one forward pass (batch statistics) -> trial scores (mean logit
    difference over windows)."""
    torch, _, _ = _torch()
    from torch.func import functional_call
    n_t, nw = X_s.shape[:2]
    with torch.no_grad():
        lg = functional_call(net, params, (X_s.reshape(n_t * nw, *X_s.shape[2:]),))
    return (lg[:, 1] - lg[:, 0]).view(n_t, nw).mean(1).cpu().numpy()


def deploy(net, X_s, y_s, cal):
    torch, _, _ = _torch()
    params = {n: p.detach() for n, p in net.named_parameters()} | dict(net.named_buffers())
    for n in theta_names(net):
        params[n] = params[n].clone().requires_grad_(True)
    nw = X_s.shape[1]
    ct = torch.as_tensor(cal, device=X_s.device)
    xs = X_s[ct].reshape(-1, *X_s.shape[2:])
    ys = torch.as_tensor(y_s[cal], device=X_s.device).repeat_interleave(nw)
    fast = adapt(net, params, xs, ys)
    return predict(net, {n: v.detach() for n, v in fast.items()}, X_s)


def seed_of(*parts):
    return int(np.random.SeedSequence([config.SEED_DRAWS, 99, *parts]).generate_state(1)[0])


def pretrain_weighted(net, X, Y, idx, seed, device, epochs=PRE_EPOCHS):
    """:func:`pretrain` with equal class weights w_c = n / (2 n_c) over the windows in idx (MPED)."""
    torch, nn, Fn = _torch()
    torch.manual_seed(seed)
    hg, hc = nn.Linear(D_G, 2).to(device), nn.Linear(CNN_CH * 64, 2).to(device)
    ps = list(net.gcn.parameters()) + list(net.cnn.parameters()) + list(hg.parameters()) + list(hc.parameters())
    opt = torch.optim.Adam(ps, lr=PRE_LR)
    g = torch.Generator(device=device).manual_seed(seed)
    I = torch.as_tensor(idx, device=device)
    yall = Y[I[:, 0], I[:, 1]]
    n1 = float((yall == 1).sum())
    n0 = float(len(yall) - n1)
    w = torch.tensor([len(yall) / (2 * n0), len(yall) / (2 * n1)], dtype=torch.float32, device=device)

    def ce(logits, y):
        return Fn.cross_entropy(logits, y, weight=w, label_smoothing=SMOOTH)
    net.train()
    for _ in range(epochs):
        perm = torch.randperm(len(I), device=device, generator=g)
        for i in range(0, len(I), PRE_BATCH):
            b = I[perm[i:i + PRE_BATCH]]
            if len(b) < 2:
                continue
            x, y = X[b[:, 0], b[:, 1], b[:, 2]], Y[b[:, 0], b[:, 1]]
            loss = ce(hg(net.gcn(x)), y) + ce(hc(net.cnn(net.spatial(x))), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    return hg, hc


def pre_scores(base, hg, hc, Xs):
    """FACE-PRE: summed window logit differences of the two pretrained encoders with their heads, averaged over the
    windows of each trial (batch statistics over all windows of the subject)."""
    torch, _, _ = _torch()
    xf = Xs.reshape(-1, *Xs.shape[2:])
    with torch.no_grad():
        lg, lc = hg(base.gcn(xf)), hc(base.cnn(base.spatial(xf)))
    dg = (lg[:, 1] - lg[:, 0]).reshape(Xs.shape[0], -1).mean(1).cpu().numpy()
    dc = (lc[:, 1] - lc[:, 0]).reshape(Xs.shape[0], -1).mean(1).cpu().numpy()
    return dg + dc


def window_inputs(Xw):
    """Window features (24, 30, 120) with the affine map of the trial z-scoring, so that their mean over windows is
    the trial feature; float32."""
    m = Xw.mean(1)
    return ((Xw - m.mean(0)) / (m.std(0) + 1e-12)).astype(np.float32)


def run_faced(X, Y, subjects, folds, positions, device, fold_list=None, log=print, timing=None):
    """FACE on FACED under the strict protocol.

    X (n_subjects, 24, 30 windows, 30 channels, 4 bands) and Y (n_subjects, 24) are tensors on ``device``. For every
    fold and held-out pair: pretraining on the retained trials of the outer source pool, FACE-PRE on the pair, then
    meta-training for K_train = 1, 2, 4 and deployment to the fold's targets (K_train = 4 serves K = 4 and 8);
    FACE-0 is the meta-trained model before adaptation. Model initializations draw from the global torch generator,
    which is reset before every fold to its state in an uninterrupted run, so folds can run separately.
    Returns {subject: {'FACE': {K: sum}, 'FACE0': {K: sum}, 'PRE': sum, '_n': {...}}} (sums of accuracies). If a
    dict ``timing`` is given, the wall time of pretraining and of meta-training plus deployment per K_train is
    stored in it for every fold and pair.
    """
    import time
    import torch
    from . import protocol
    pos = {s: i for i, s in enumerate(subjects)}
    FACE, _, _ = make_modules()
    fold_of = {s: f for f, ss in enumerate(folds) for s in ss}
    blocks = {T: sorted({faced.VIDEO_POSITION[int(v)][0] for v in T}) for T in faced.TEST_PAIRS}
    res = {}
    for k in (range(len(folds)) if fold_list is None else fold_list):
        prev = seed_of(300) if k == 0 else seed_of(k - 1, *blocks[faced.TEST_PAIRS[-1]], 4)
        torch.manual_seed(prev)
        targets = [s for s in folds[k] if s in pos]
        pool_idx = np.array([pos[s] for s in subjects if fold_of[s] != k])
        for T in faced.TEST_PAIRS:
            t1 = time.time()
            kept_of = {}
            for si in pool_idx:
                kept = np.where(~np.isin(faced.VALENCE_VIDEOS, list(T)))[0]
                kept_of[si] = kept
            idx = np.array([(si, t, w) for si in pool_idx for t in kept_of[si] for w in range(X.shape[2])])
            base = FACE().to(device)
            hg, hc = pretrain(base, X, Y, idx, seed_of(k, *blocks[T]), device)
            state = {n: v.detach().clone() for n, v in base.state_dict().items()}
            tm = {'pretrain': time.time() - t1}
            y_all = faced.VALENCE[faced.VALENCE_VIDEOS - 1] > 0
            te0 = np.isin(faced.VALENCE_VIDEOS, list(T))
            for s in targets:
                sc = pre_scores(base, hg, hc, X[pos[s]])
                r = res.setdefault(s, {'FACE': {}, 'FACE0': {}, 'PRE': 0.0, '_n': {}})
                r['PRE'] += float(((sc[te0] > 0) == y_all[te0]).mean())
                r['_n']['PRE'] = r['_n'].get('PRE', 0) + 1
            for Kt in (1, 2, 4):
                t2 = time.time()
                net = FACE().to(device)
                net.load_state_dict(state)
                meta_train(net, X, Y, pool_idx, kept_of, Kt, seed_of(k, *blocks[T], Kt))
                net.train()
                for s in targets:
                    vids = faced.VALENCE_VIDEOS
                    y = y_all.astype(int)
                    blk = faced.presentation_blocks(vids, positions[s])
                    Xs = X[pos[s]]
                    r = res[s]
                    for K in ([Kt] if Kt < 4 else [4, 8]):
                        for _, te, T_, cal in protocol.instances(y, blk, vids, K, config.N_DRAWS_EVAL,
                                                                 protocol.faced_seed(s, False)):
                            if T_ != T:
                                continue
                            sc = deploy(net, Xs, y, cal)
                            r['FACE'][K] = r['FACE'].get(K, 0.0) + float(((sc[te] > 0).astype(int) == y[te]).mean())
                            r['_n'][K] = r['_n'].get(K, 0) + 1
                        params0 = {n: p.detach() for n, p in net.named_parameters()} | dict(net.named_buffers())
                        sc0 = predict(net, params0, Xs)
                        r['FACE0'][K] = r['FACE0'].get(K, 0.0) + float(((sc0[te0] > 0).astype(int) == y[te0]).mean())
                        r['_n'][f'0_{K}'] = r['_n'].get(f'0_{K}', 0) + 1
                tm[f'meta_deploy_{Kt}'] = time.time() - t2
            if timing is not None:
                timing[f'{k}_{"-".join(map(str, blocks[T]))}'] = tm
            log(f'fold {k}, held-out blocks {blocks[T]} done')
    return res


def run_mped(X, Y, folds, device, fold_list=None, log=print):
    """FACE on MPED under the strict protocol (pseudo-block pairs), with class-weighted pretraining and balanced
    accuracy. K_train = 1, 2, 3 serve K = 1, 2, 4. Every model initialization is seeded.
    Returns {subject: {'FACE': {K: [accuracies]}, 'FACE0': {K: [...]}, 'PRE': [...]}}."""
    import torch
    from . import mped
    blk = mped.pseudo_blocks()
    vids, y = mped.VALENCE_VIDEOS, mped.VALENCE_Y
    FACE, _, _ = make_modules()
    fold_of = {s: f for f, ss in enumerate(folds) for s in ss}
    subjects = sorted(fold_of)

    def seed(*parts):
        return seed_of(config.MPED_TAG, *parts)
    res = {}
    for k in (range(len(folds)) if fold_list is None else fold_list):
        targets = list(folds[k])
        pool_idx = np.array([s for s in subjects if fold_of[s] != k])
        for i, j in mped.block_pairs(y, blk):
            T = frozenset(int(v) for v in vids[(blk == i) | (blk == j)])
            kept = np.where(~np.isin(vids, list(T)))[0]
            assert len(kept) == 16 and y[kept].sum() == 4
            kept_of = {si: kept for si in pool_idx}
            idx = np.array([(si, t, w) for si in pool_idx for t in kept for w in range(X.shape[2])])
            torch.manual_seed(seed(300, k, i, j, 0))
            base = FACE().to(device)
            hg, hc = pretrain_weighted(base, X, Y, idx, seed(k, i, j), device)
            state = {n: v.detach().clone() for n, v in base.state_dict().items()}
            te0 = np.isin(vids, list(T))
            for s in targets:
                sc = pre_scores(base, hg, hc, X[s])
                res.setdefault(s, {'FACE': {}, 'FACE0': {}, 'PRE': []})['PRE'].append(
                    mped.balanced_accuracy(sc[te0], y[te0]))
            for Kt in (1, 2, 3):
                torch.manual_seed(seed(300, k, i, j, Kt))
                net = FACE().to(device)
                net.load_state_dict(state)
                meta_train(net, X, Y, pool_idx, kept_of, Kt, seed(k, i, j, Kt))
                net.train()
                p0 = {n: p.detach() for n, p in net.named_parameters()} | dict(net.named_buffers())
                K = {1: 1, 2: 2, 3: 4}[Kt]
                for s in targets:
                    Xs = X[s]
                    sc0 = predict(net, p0, Xs)
                    r = res[s]
                    r['FACE0'].setdefault(K, []).append(mped.balanced_accuracy(sc0[te0], y[te0]))
                    for _, te, T_, cal in mped.instances(y, blk, vids, K, config.N_DRAWS_EVAL, mped.seed(s, False)):
                        if T_ != T:
                            continue
                        sc = deploy(net, Xs, y, cal)
                        r['FACE'].setdefault(K, []).append(mped.balanced_accuracy(sc[te], y[te]))
            log(f'fold {k}, held-out pseudo-blocks {i}, {j} done')
    return res


def run_faced_subjects_only(X, Y, subjects, folds, device, fold_list=None, log=print):
    """FACE on FACED with only subjects held out (trials split at random, the source subjects keep all trials):
    one pretraining per fold, meta-training for K_train = 1, 2, 4, 72 random calibration draws per target.
    Before every fold the global torch generator is reset to its state in the original sequential run (after the
    last meta-training of the previous fold, which used episodes of single windows with K = 10).
    Returns {subject: {'FACE': {K: [accuracies]}, 'FACE0': {K: [...]}}}."""
    import torch
    from . import evaluation
    pos = {s: i for i, s in enumerate(subjects)}
    FACE, _, _ = make_modules()
    fold_of = {s: f for f, ss in enumerate(folds) for s in ss}
    nw = X.shape[2]
    allk = {si: np.arange(24) for si in range(len(subjects))}
    y = (faced.VALENCE[faced.VALENCE_VIDEOS - 1] > 0).astype(int)
    res = {}
    for k in (range(len(folds)) if fold_list is None else fold_list):
        torch.manual_seed(seed_of(200) if k == 0 else seed_of(202, k - 1, 10))
        targets = [s for s in folds[k] if s in pos]
        pool_idx = np.array([pos[s] for s in subjects if fold_of[s] != k])
        idx = np.array([(si, t, w) for si in pool_idx for t in range(24) for w in range(nw)])
        base = FACE().to(device)
        pretrain(base, X, Y, idx, seed_of(200, k), device)
        state = {n: v.detach().clone() for n, v in base.state_dict().items()}
        for Kt in (1, 2, 4):
            net = FACE().to(device)
            net.load_state_dict(state)
            meta_train(net, X, Y, pool_idx, allk, Kt, seed_of(201, k, Kt))
            p0 = {n: p.detach() for n, p in net.named_parameters()} | dict(net.named_buffers())
            for s in targets:
                Xs = X[pos[s]]
                s0 = predict(net, p0, Xs)
                r = res.setdefault(s, {'FACE': {}, 'FACE0': {}})
                for K in ([Kt] if Kt < 4 else [4, 8]):
                    for te, cal in evaluation.random_draws(y, K, evaluation.SUBJECTS_ONLY_DRAWS[0],
                                                           evaluation.subjects_only_seed(s, False)):
                        sc = deploy(net, Xs, y, cal)
                        r['FACE'].setdefault(K, []).append(float(((sc[te] > 0).astype(int) == y[te]).mean()))
                        r['FACE0'].setdefault(K, []).append(float(((s0[te] > 0).astype(int) == y[te]).mean()))
        log(f'fold {k} done')
    return res
