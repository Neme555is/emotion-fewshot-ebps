# -*- coding: utf-8 -*-
"""Deep backbones with MAP calibration on their embeddings (FACED, Section V).

For every fold and held-out block pair, a backbone is trained on the source subjects (inner or outer source pool;
only the 16 retained trials of each) with one subject in six used for early stopping. It is then frozen, and the
trial embeddings of all subjects (mean over windows of the last hidden layer) are z-scored per subject. The
population model and MAP calibration of :mod:`ebps.evaluation` are applied to the embeddings with the same inner
selection, so they can be compared with MAP calibration on the trial features.

    de   MLP 120-256-64 on the 1-s DE windows
    cnn  EEGNet-8,2 (Lawhern et al., 2018) on 4-s windows (2-s step) of the preprocessed EEG, band-passed at
         4-30 Hz, downsampled to 125 Hz and aligned per subject (Euclidean alignment over all of its windows)
    gnn  DGCNN (Song et al., 2018) on the DE windows (30 channels as nodes, 4 bands as node features)
"""
import numpy as np

from . import config, faced, linear, protocol
from .evaluation import MAP_CFG
from .source import Source

BACKBONES = {'de': 1, 'cnn': 2, 'gnn': 3}
LEVELS = ('inner', 'outer')
EPOCHS, PATIENCE, BATCH = 30, 8, 256
FS_CNN, WIN, STEP = 125, 500, 250             # 4-s windows with a 2-s step at 125 Hz


def pair_key(T):
    return '-'.join(str(b) for b in sorted({faced.VIDEO_POSITION[int(v)][0] for v in T}))


def seed_of(bb, level, k, T):
    blocks = sorted({faced.VIDEO_POSITION[int(v)][0] for v in T})
    ss = np.random.SeedSequence([config.SEED_DRAWS, 96, BACKBONES[bb], LEVELS.index(level), k, *blocks])
    return int(ss.generate_state(1)[0])


def labels():
    vids = faced.VALENCE_VIDEOS
    return vids, (faced.VALENCE[vids - 1] > 0).astype(int)


# ── Inputs ────────────────────────────────────────────────────────────────────
def de_inputs(subjects):
    """DE windows (n_subjects, 24, 30, 120) with the affine map of the trial z-scoring (window mean = trial
    feature), float32."""
    X = np.zeros((len(subjects), 24, faced.N_SEC, 120), np.float32)
    for i, s in enumerate(subjects):
        Xw = faced.window_features(faced.de_windows(s))[0]
        m = Xw.mean(1)
        X[i] = (Xw - m.mean(0)) / (m.std(0) + 1e-12)
    return X


def ea_matrix(a):
    """Reference R^(-1/2) of Euclidean alignment; R is the mean covariance of all 4-s windows of a (24, 30, n)."""
    W = np.lib.stride_tricks.sliding_window_view(a, WIN, axis=-1)[..., ::STEP, :]
    R = np.einsum('tcwn,tdwn->cd', W, W) / (W.shape[0] * W.shape[2] * WIN)
    e, V = np.linalg.eigh(R)
    return (V / np.sqrt(e)) @ V.T


def cnn_inputs(subjects):
    """Preprocessed EEG of the valence trials, 4-30 Hz, 125 Hz, aligned per subject: (n_subjects, 24, 30, 3750)."""
    from scipy.signal import butter, sosfiltfilt
    sos = butter(4, [4, 30], btype='band', fs=faced.SFREQ, output='sos')
    vids, _ = labels()
    X = np.zeros((len(subjects), 24, len(faced.CHANNELS), FS_CNN * faced.N_SEC), np.float32)
    for i, s in enumerate(subjects):
        a = sosfiltfilt(sos, faced.load_eeg(s, dtype=np.float64)[vids - 1], axis=-1)[..., ::faced.SFREQ // FS_CNN]
        X[i] = np.einsum('cd,tdn->tcn', ea_matrix(a), a)
    return X


# ── Networks ──────────────────────────────────────────────────────────────────
def make_net(bb, n_ch=30, n_t=WIN, d=120):
    import torch
    import torch.nn as nn

    class MLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.f = nn.Sequential(nn.Linear(d, 256), nn.ReLU(), nn.Dropout(0.5), nn.Linear(256, 64), nn.ReLU())
            self.head = nn.Linear(64, 1)
            self.dim = 64

        def embed(self, x):
            return self.f(x)

        def forward(self, x):
            return self.head(self.embed(x)).squeeze(1)

        def constrain(self):
            pass

    class EEGNet(nn.Module):
        def __init__(self, F1=8, D=2, F2=16, k1=64, k2=16, p=0.25):
            super().__init__()
            self.f = nn.Sequential(
                nn.Conv2d(1, F1, (1, k1), padding=(0, k1 // 2), bias=False), nn.BatchNorm2d(F1),
                nn.Conv2d(F1, F1 * D, (n_ch, 1), groups=F1, bias=False), nn.BatchNorm2d(F1 * D), nn.ELU(),
                nn.AvgPool2d((1, 4)), nn.Dropout(p),
                nn.Conv2d(F1 * D, F1 * D, (1, k2), padding=(0, k2 // 2), groups=F1 * D, bias=False),
                nn.Conv2d(F1 * D, F2, 1, bias=False), nn.BatchNorm2d(F2), nn.ELU(),
                nn.AvgPool2d((1, 8)), nn.Dropout(p), nn.Flatten())
            self.f.eval()
            with torch.no_grad():
                self.dim = self.f(torch.zeros(1, 1, n_ch, n_t)).shape[1]
            self.f.train()
            self.head = nn.Linear(self.dim, 1)

        def embed(self, x):
            return self.f(x.unsqueeze(1))

        def forward(self, x):
            return self.head(self.embed(x)).squeeze(1)

        def constrain(self):
            """Max-norm constraints of EEGNet: 1 on the depthwise spatial filters, 0.25 on the output layer."""
            with torch.no_grad():
                w = self.f[2].weight
                w.copy_(torch.renorm(w, 2, 0, 1.0))
                self.head.weight.copy_(torch.renorm(self.head.weight, 2, 0, 0.25))

    class DGCNN(nn.Module):
        """Batch-normalized node features, learnable adjacency A (Xavier initialization, ReLU, D^-1/2 A D^-1/2),
        Chebyshev order 2 (I and A) with 32 hidden channels and ReLU, then 30*32 -> 64 -> ReLU."""

        def __init__(self, n_nodes=n_ch, n_feat=d // n_ch, hid=32, K=2):
            super().__init__()
            self.n, self.fdim, self.K = n_nodes, n_feat, K
            self.bn = nn.BatchNorm1d(n_feat)
            self.A = nn.Parameter(torch.empty(n_nodes, n_nodes))
            nn.init.xavier_normal_(self.A)
            self.theta = nn.ParameterList([nn.Parameter(torch.empty(n_feat, hid)) for _ in range(K)])
            for th in self.theta:
                nn.init.xavier_normal_(th)
            self.fc = nn.Linear(n_nodes * hid, 64)
            self.head = nn.Linear(64, 1)
            self.dim = 64

        def adj(self):
            A = torch.relu(self.A)
            dinv = 1.0 / torch.sqrt(A.sum(1) + 1e-10)
            return dinv[:, None] * A * dinv[None, :]

        def embed(self, x):
            x = x.reshape(-1, self.n, self.fdim)
            x = self.bn(x.transpose(1, 2)).transpose(1, 2)
            Ah = self.adj()
            sup, h = x, 0
            for k in range(self.K):
                if k > 0:
                    sup = torch.einsum('ij,bjf->bif', Ah, sup)
                h = h + sup @ self.theta[k]
            return torch.relu(self.fc(torch.relu(h).flatten(1)))

        def forward(self, x):
            return self.head(self.embed(x)).squeeze(1)

        def constrain(self):
            pass

    return {'de': MLP, 'cnn': EEGNet, 'gnn': DGCNN}[bb]()


class Windows:
    """All subjects' inputs on the device; get(s, t, w) returns window w of trial t of subject s."""

    def __init__(self, bb, X, device):
        import torch
        self.bb = bb
        self.X = torch.as_tensor(X, device=device)
        if bb == 'cnn':
            self.U = self.X.unfold(3, WIN, STEP)                 # (S, 24, 30, n_windows, WIN), a view
            self.nw = self.U.shape[3]
        else:
            self.nw = self.X.shape[2]

    def get(self, s, t, w):
        return self.U[s, t, :, w] if self.bb == 'cnn' else self.X[s, t, w]


def train_index(pool_idx, vids, T, nw, val_every=6):
    """(subject, trial, window) indices for training and early stopping; only trials whose videos are not in T."""
    val = set(pool_idx[5::val_every])
    keep = np.where(~np.isin(vids, list(T)))[0]
    assert len(keep) == 16
    tr, va = [], []
    for si in pool_idx:
        rows = [(si, t, w) for t in keep for w in range(nw)]
        (va if si in val else tr).extend(rows)
    return np.array(tr), np.array(va)


def fit_backbone(bb, win, y_all, tr_idx, va_idx, seed, device, epochs=EPOCHS):
    """Binary cross-entropy training with early stopping on the validation subjects (patience 8)."""
    import torch
    import torch.nn.functional as Fn
    torch.manual_seed(seed)
    net = make_net(bb).to(device)
    opt = (torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2) if bb != 'cnn'
           else torch.optim.Adam(net.parameters(), lr=1e-3))
    g = torch.Generator(device=device).manual_seed(seed)
    tr = torch.as_tensor(tr_idx, device=device)
    va = torch.as_tensor(va_idx, device=device)
    ytr = y_all[tr[:, 0], tr[:, 1]]
    yva = y_all[va[:, 0], va[:, 1]]
    best, best_state, bad, best_ep = float('inf'), None, 0, -1
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(tr), device=device, generator=g)
        for i in range(0, len(tr), BATCH):
            b = perm[i:i + BATCH]
            loss = Fn.binary_cross_entropy_with_logits(net(win.get(tr[b, 0], tr[b, 1], tr[b, 2])), ytr[b])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            net.constrain()
        net.eval()
        with torch.no_grad():
            vl = sum(Fn.binary_cross_entropy_with_logits(
                net(win.get(va[i:i + 4096, 0], va[i:i + 4096, 1], va[i:i + 4096, 2])), yva[i:i + 4096],
                reduction='sum').item() for i in range(0, len(va), 4096)) / len(va)
        if vl < best - 1e-6:
            best, bad, best_ep = vl, 0, ep
            best_state = {n: v.detach().clone() for n, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    net.load_state_dict(best_state)
    net.eval()
    return net, dict(best_epoch=best_ep, val_bce=best, epochs_run=ep + 1)


def embed_all(net, win, n_subjects):
    """Trial embeddings of all subjects (mean of the window embeddings), (n_subjects, 24, dim) float32."""
    import torch
    E = []
    with torch.no_grad():
        for s in range(n_subjects):
            t = torch.arange(24, device=win.X.device).repeat_interleave(win.nw)
            w = torch.arange(win.nw, device=win.X.device).repeat(24)
            e = net.embed(win.get(torch.full_like(t, s), t, w)).reshape(24, win.nw, -1)
            E.append(e.mean(1).cpu().numpy())
    return np.stack(E).astype(np.float32)


def jobs(folds):
    """(level, fold, held-out pair) of every backbone: the inner and the outer source pool of each fold."""
    return [(level, k, T) for k in range(len(folds)) for level in LEVELS for T in faced.TEST_PAIRS]


def train(bb, X, subjects, folds, device, done=lambda level, k, T: False, save=None, log=print):
    """Train the backbone for every (level, fold, pair) not yet ``done`` and pass its embeddings to ``save``."""
    import time
    import torch
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    win = Windows(bb, X, device)
    vids, y = labels()
    y_all = torch.as_tensor(np.stack([y] * len(subjects)), dtype=torch.float32, device=device)
    pos = {s: i for i, s in enumerate(subjects)}
    for level, k, T in jobs(folds):
        if done(level, k, T):
            continue
        t0 = time.time()
        outer, inner, _ = protocol.pools(folds, k, subjects)
        pool = outer if level == 'outer' else inner
        tr_idx, va_idx = train_index([pos[s] for s in pool], vids, T, win.nw)
        net, info = fit_backbone(bb, win, y_all, tr_idx, va_idx, seed_of(bb, level, k, T), device)
        info['seconds'] = time.time() - t0
        save(level, k, T, embed_all(net, win, len(subjects)), info)
        log(f'{bb} {level} fold {k} pair {pair_key(T)}: best epoch {info["best_epoch"]}, {info["seconds"]:.0f} s')


# ── Calibration on the embeddings (CPU) ───────────────────────────────────────
def _zscored(E, subjects):
    vids, y = labels()
    out = {}
    for i, s in enumerate(subjects):
        Z = E[i].astype(np.float64)
        out[s] = ((Z - Z.mean(0)) / (Z.std(0) + 1e-12), y, vids)
    return out


def _accuracies(src, pool, T, Zc, yc, Zt, yt, select=None):
    want = (lambda m, x: True) if select is None else (lambda m, x: x == select[m])
    acc = protocol.accuracy
    out = {'population': {}, 'map': {}}
    for C in config.POP_C:
        if want('population', C):
            c, b = src.population(pool, T, C)
            out['population'][C] = acc(Zt @ c + b, yt)
    for C, beta in MAP_CFG:
        if want('map', (C, beta)):
            out['map'][(C, beta)] = acc(linear.map_score(Zc, yc, Zt, src.population(pool, T, C)[0], beta), yt)
    return out


def calibrate_fold(load, subjects, ds, folds, k):
    """Population model and MAP calibration on the embeddings for the targets of fold k.

    ``load(level, T)`` returns the embeddings (n_subjects, 24, dim) of the backbone trained for (level, k, T), with
    subjects in the order of ``subjects``. Returns {subject: {K: {method: mean accuracy}}} and the selection."""
    vids, y = labels()
    pool_eval, pool_tune, tune_subs = protocol.pools(folds, k, subjects)
    tot = {}
    for T in faced.TEST_PAIRS:
        data = _zscored(load('inner', T), subjects)
        src = Source(data)
        for u in tune_subs:
            Z = data[u][0]
            for K in ds.KS:
                for si, te, T_, cal in ds.instances(u, y, vids, K, True):
                    if T_ != T:
                        continue
                    for m, d in _accuracies(src, pool_tune, T, Z[cal], y[cal], Z[te], y[te]).items():
                        for x, v in d.items():
                            t = tot.setdefault((K, m, x), [0.0, 0])
                            t[0] += v
                            t[1] += 1
    sel = {K: {'population': protocol.pick(config.POP_C, {C: tot[(K, 'population', C)][0] / tot[(K, 'population', C)][1]
                                                          for C in config.POP_C}),
               'map': protocol.pick(MAP_CFG, {x: tot[(K, 'map', x)][0] / tot[(K, 'map', x)][1] for x in MAP_CFG})}
           for K in ds.KS}
    rec = {}
    targets = [s for s in folds[k] if s in subjects]
    for T in faced.TEST_PAIRS:
        data = _zscored(load('outer', T), subjects)
        src = Source(data)
        for s in targets:
            Z = data[s][0]
            for K in ds.KS:
                for si, te, T_, cal in ds.instances(s, y, vids, K, False):
                    if T_ != T:
                        continue
                    a = _accuracies(src, pool_eval, T, Z[cal], y[cal], Z[te], y[te], sel[K])
                    for m in ('population', 'map'):
                        rec.setdefault((s, K, m), []).append(a[m][sel[K][m]])
    res = {s: {K: {m: float(np.mean(rec[(s, K, m)])) for m in ('population', 'map')} for K in ds.KS}
           for s in targets}
    return dict(fold=k, results=res, selected=sel)
