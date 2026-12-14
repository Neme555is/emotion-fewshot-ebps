# -*- coding: utf-8 -*-
"""Published few-shot methods, reimplemented on the trial features under the strict protocol.

* ITSA (Lai-Tan et al.): linear SVM on scaled source trials; the target is rotated onto the source class means
  by a truncated SVD of their cross-product, with a set-wise scale.
* MetaBaseline (Chen et al.): classifier pretraining, then episodic training of a cosine nearest-centroid head.
* MAML-EEG (Chen et al.) and MMR (Wang et al., inverted regularization in the inner loop): MAML with five inner
  steps; MMR adds the regularization delta.
* SIML (Ng and Guan): supervised training with a meta-update on validation subjects, fine-tuning at deployment.

Each method chooses between a linear and a one-hidden-layer (64 units) backbone and its other settings on the
inner targets. Episodes come from the retained source trials (the videos of the held-out pair are removed).
Everything runs on the CPU in float32, single-threaded.

MPED: source subjects keep 4 positive and 12 negative trials; episodes have K_train = min(K, 3) support trials per
class and 4 - K_train queries per class (negatives drawn at random); the non-episodic supervised training
(MetaBaseline stage 1, SIML's regular updates and validation loss) weights the classes equally; balanced accuracy.
"""
import math
import time
from functools import partial

import numpy as np
import torch
import torch.nn.functional as F
from torch.func import grad, vmap

from . import config, protocol

DT = torch.float32
HIDDEN = 64
# MetaBaseline (settings of the original paper)
MB1_EPOCHS, MB1_BATCH, MB1_LR, MB1_MILESTONE = 100, 128, 0.1, 90
MB2_STEPS, MB2_EPISODES, MB2_LR = 4000, 4, 0.001
MB_WD, MB_TEMP0 = 5e-4, 10.0
# MAML-EEG and MMR
MAML_ITERS, MAML_BATCH, MAML_STEPS, MAML_LR = 2000, 8, 5, 1e-3
MMR_DELTA = 5e-4
# SIML (settings of the original paper)
SIML_EPOCHS, SIML_BATCH, SIML_LR, SIML_WD = 200, 16, 0.01, 5e-4
ADAPT_STEPS = 200
# ITSA
SVM_C = (0.001, 0.01, 0.1, 1.0)
ITSA_VAR = 0.999

CFG = {
    'ITSA': [('ITSA', c) for c in SVM_C],
    'MetaBaseline': [('MB', bb) for bb in ('lin', 'mlp')],
    'MAML-EEG': [('MAML', bb, a) for bb in ('lin', 'mlp') for a in (0.01, 0.1)],
    'MMR': [('MMR', bb, a) for bb in ('lin', 'mlp') for a in (0.01, 0.1)],
    'SIML': [('SIML', 'lin', 'all', lr) for lr in (5e-4, 5e-3)]
    + [('SIML', 'mlp', sc, lr) for sc in ('head', 'all') for lr in (5e-4, 5e-3)],
}
METHODS = tuple(CFG)
MODEL_ID = {m: i for i, m in enumerate(('ITSA', 'MB', 'MB1', 'MAML', 'MMR', 'SIML'))}
STREAM_MODELS = 99


def k_train(K, dataset='faced'):
    """Support trials per class in the training episodes: min(K, 4) on FACED, min(K, 3) on MPED."""
    return min(K, 4) if dataset == 'faced' else min(K, 3)


def class_weights(y):
    """Weights with equal sums per class: w_c = n / (2 n_c)."""
    y = np.asarray(y).astype(int)
    n1 = int(y.sum())
    n0 = len(y) - n1
    return np.where(y == 1, len(y) / (2 * n1), len(y) / (2 * n0))


def weighted_bce(p, X, y, w):
    return (F.binary_cross_entropy_with_logits(logit(p, X), y, reduction='none') * w).sum() / w.sum()


# ── Helpers ───────────────────────────────────────────────────────────────────
def generator(*key):
    s = np.random.SeedSequence([int(x) for x in key]).generate_state(2)
    return torch.Generator().manual_seed(int(s[0]) * 2 ** 32 + int(s[1]))


def _lin_init(i, o, g):
    a = 1.0 / math.sqrt(i)
    return ((torch.rand(i, o, generator=g, dtype=DT) * 2 - 1) * a,
            (torch.rand(o, generator=g, dtype=DT) * 2 - 1) * a)


def init_classifier(bb, d, g):
    """Binary classifier: linear {w, b} or one hidden layer {W1, b1, W2, b2} (d -> 64 -> ReLU -> 1)."""
    if bb == 'lin':
        w, b = _lin_init(d, 1, g)
        return {'w': w[:, 0].contiguous(), 'b': b[0].clone()}
    W1, b1 = _lin_init(d, HIDDEN, g)
    W2, b2 = _lin_init(HIDDEN, 1, g)
    return {'W1': W1, 'b1': b1, 'W2': W2[:, 0].contiguous(), 'b2': b2[0].clone()}


def logit(p, X):
    if 'W1' in p:
        return torch.relu(X @ p['W1'] + p['b1']) @ p['W2'] + p['b2']
    return X @ p['w'] + p['b']


def bce(p, X, y):
    return F.binary_cross_entropy_with_logits(logit(p, X), y)


def l2(p):
    return sum((v * v).sum() for v in p.values())


def head_keys(p):
    return {'W2', 'b2'} if 'W1' in p else set(p)


class Adam:
    """Functional Adam / AdamW (decoupled weight decay); parameters may carry a batch dimension."""

    def __init__(self, p, lr, wd=0.0, b1=0.9, b2=0.999, eps=1e-8):
        self.m = {k: torch.zeros_like(v) for k, v in p.items()}
        self.v = {k: torch.zeros_like(v) for k, v in p.items()}
        self.t, self.lr, self.wd, self.b1, self.b2, self.eps = 0, lr, wd, b1, b2, eps

    @torch.no_grad()
    def step(self, p, g, lr=None, keys=None):
        self.t += 1
        lr = self.lr if lr is None else lr
        c1, c2 = 1 - self.b1 ** self.t, 1 - self.b2 ** self.t
        out = {}
        for k, v in p.items():
            if keys is not None and k not in keys:
                out[k] = v
                continue
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * g[k]
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * g[k] * g[k]
            out[k] = v - lr * (self.m[k] / c1) / ((self.v[k] / c2).sqrt() + self.eps) - lr * self.wd * v
        return out


# ── Source trials (videos in T removed) ───────────────────────────────────────
class SourceTrials:
    """Retained trials of the source pool: n_pos positive and n_neg negative per subject (8/8 FACED, 4/12 MPED)."""

    def __init__(self, data, pool, T, n_pos=8, n_neg=8, weighted=False):
        Xs, ys = [], []
        for q in pool:
            X, y, vids = data[q]
            k = ~np.isin(vids, list(T))
            assert k.sum() == n_pos + n_neg and y[k].sum() == n_pos, 'unexpected number of retained trials'
            Xs.append(X[k])
            ys.append(y[k])
        self.Xn, self.yn = np.stack(Xs), np.stack(ys)
        self.X = torch.tensor(self.Xn, dtype=DT)
        self.y = torch.tensor(self.yn, dtype=DT)
        self.Q, _, self.d = self.X.shape
        order = np.argsort(-self.yn, axis=1, kind='stable')
        self.n_pos, self.n_neg = n_pos, n_neg
        self.i1 = torch.tensor(order[:, :n_pos])
        self.i0 = torch.tensor(order[:, n_pos:])
        self.pool = tuple(pool)
        self.w = torch.tensor(class_weights(self.yn.reshape(-1)).reshape(self.yn.shape), dtype=DT) if weighted else None

    def episodes(self, subj, Kt, g):
        """One episode per subject in ``subj``: Kt support trials per class and n_pos - Kt queries per class."""
        B = len(subj)
        s1 = self.i1[subj].gather(1, torch.rand(B, self.n_pos, generator=g).argsort(1))
        s0 = self.i0[subj].gather(1, torch.rand(B, self.n_neg, generator=g).argsort(1))
        nq = self.n_pos - Kt
        sup = torch.cat([s1[:, :Kt], s0[:, :Kt]], 1)
        qry = torch.cat([s1[:, Kt:], s0[:, Kt:Kt + nq]], 1)
        Xb, yb = self.X[subj], self.y[subj]

        def take(idx):
            return Xb.gather(1, idx[..., None].expand(-1, -1, self.d)), yb.gather(1, idx)
        return (*take(sup), *take(qry))


# ── ITSA ──────────────────────────────────────────────────────────────────────
def itsa_rotation(S_bar, T_bar, var=ITSA_VAR):
    """Truncated SVD of S_bar T_bar^T, R = U V^T; a thin QR reduces the d x d SVD to 2 x 2 (same result)."""
    Qs, Rs = np.linalg.qr(S_bar)
    Qt, Rt = np.linalg.qr(T_bar)
    u, s, vt = np.linalg.svd(Rs @ Rt.T)
    cum = np.cumsum(s ** 2) / np.sum(s ** 2)
    nv = int(np.argmax(cum >= var) + 1)
    U, V = Qs @ u[:, :nv], Qt @ vt[:nv].T
    return U @ V.T


class ITSAModel:
    def __init__(self, S):
        X = S.Xn.reshape(-1, S.d)
        self.y = S.yn.reshape(-1)
        self.scale = np.linalg.norm(X, axis=1).mean()
        self.Xr = X / self.scale
        self.S_bar = np.column_stack([self.Xr[self.y == c].mean(0) for c in (0, 1)])
        self.svm = {}

    def coef(self, C):
        if C not in self.svm:
            from sklearn.svm import SVC
            m = SVC(C=C, kernel='linear', class_weight='balanced').fit(self.Xr, self.y)
            self.svm[C] = (m.coef_[0].copy(), float(m.intercept_[0]))
        return self.svm[C]

    def scores(self, Xall, Xc, yc, Xt, C):
        """Xall (B, n, d): all trials of each instance's target (set-wise scale only, no labels)."""
        w, b = self.coef(C)
        out = []
        for i in range(len(Xc)):
            sc = np.linalg.norm(Xall[i], axis=1).mean()
            xc = Xc[i] / sc
            T_bar = np.column_stack([xc[yc[i] == c].mean(0) for c in (0, 1)])
            R = itsa_rotation(self.S_bar, T_bar)
            out.append((Xt[i] / sc) @ R.T @ w + b)
        return np.array(out)


# ── MetaBaseline ──────────────────────────────────────────────────────────────
def mb_encode(p, X):
    z = X @ p['W'] + p['b']
    return torch.relu(z) if p['relu'] else z


def mb_logits(enc, temp, Zs, ys, Zq):
    """Cosine nearest centroid: Zs (B, n, H), ys (B, n), Zq (B, m, H) -> (B, m, 2), columns [class 0, class 1]."""
    c = torch.stack([(Zs * (ys == k)[..., None]).sum(1) / (ys == k).sum(1, keepdim=True) for k in (0, 1)], 1)
    return temp * torch.bmm(F.normalize(Zq, dim=-1), F.normalize(c, dim=-1).transpose(1, 2))


def train_mb_classifier(S, bb, g):
    W, b = _lin_init(S.d, HIDDEN, g)
    Wc, bc = _lin_init(HIDDEN, 2, g)
    ps = [t.requires_grad_() for t in (W, b, Wc, bc)]
    opt = torch.optim.SGD(ps, lr=MB1_LR, momentum=0.9, weight_decay=MB_WD)
    sch = torch.optim.lr_scheduler.MultiStepLR(opt, [MB1_MILESTONE], 0.1)
    X, y = S.X.reshape(-1, S.d), S.y.reshape(-1).long()
    cw = None if S.w is None else torch.tensor([len(y) / (2 * float((y == c).sum())) for c in (0, 1)], dtype=DT)
    p = {'W': W, 'b': b, 'relu': bb == 'mlp'}
    for _ in range(MB1_EPOCHS):
        perm = torch.randperm(len(y), generator=g)
        for i in range(0, len(y), MB1_BATCH):
            idx = perm[i:i + MB1_BATCH]
            loss = F.cross_entropy(mb_encode(p, X[idx]) @ Wc + bc, y[idx], weight=cw)
            opt.zero_grad()
            loss.backward()
            opt.step()
        sch.step()
    return {'W': W.detach().clone(), 'b': b.detach().clone(), 'relu': bb == 'mlp'}


def train_mb_episodes(S, p1, Kt, g):
    W, b = p1['W'].clone().requires_grad_(), p1['b'].clone().requires_grad_()
    temp = torch.tensor(MB_TEMP0, dtype=DT, requires_grad=True)
    opt = torch.optim.SGD([W, b, temp], lr=MB2_LR, momentum=0.9, weight_decay=MB_WD)
    p = {'W': W, 'b': b, 'relu': p1['relu']}
    for _ in range(MB2_STEPS):
        subj = torch.randperm(S.Q, generator=g)[:MB2_EPISODES]
        Xs, ys, Xq, yq = S.episodes(subj, Kt, g)
        lg = mb_logits(p, temp, mb_encode(p, Xs), ys, mb_encode(p, Xq))
        loss = F.cross_entropy(lg.reshape(-1, 2), yq.reshape(-1).long())
        opt.zero_grad()
        loss.backward()
        opt.step()
    return {'W': W.detach().clone(), 'b': b.detach().clone(), 'relu': p1['relu']}, float(temp.detach())


# ── MAML-EEG and MMR ──────────────────────────────────────────────────────────
def inner_adapt(p, Xs, ys, alpha, n, delta_in=0.0):
    def obj(q):
        return bce(q, Xs, ys) - 0.5 * delta_in * l2(q)
    for _ in range(n):
        gq = grad(obj)(p)
        p = {k: p[k] - alpha * gq[k] for k in p}
    return p


def task_loss(p, Xs, ys, Xq, yq, alpha, n, din, dout):
    pa = inner_adapt(p, Xs, ys, alpha, n, din)
    return bce(pa, Xq, yq) + 0.5 * dout * l2(pa)


def train_maml(S, bb, Kt, alpha, delta, g, iters=None):
    p = init_classifier(bb, S.d, g)
    opt = Adam(p, MAML_LR)
    f = partial(task_loss, alpha=alpha, n=MAML_STEPS, din=delta, dout=delta)

    def meta(p, a, b, c, e):
        return vmap(f, in_dims=(None, 0, 0, 0, 0))(p, a, b, c, e).mean()
    gm = grad(meta)
    for _ in range(MAML_ITERS if iters is None else iters):
        subj = torch.randperm(S.Q, generator=g)[:MAML_BATCH]
        p = opt.step(p, gm(p, *S.episodes(subj, Kt, g)))
    return p


def maml_scores(p, Xc, yc, Xt, alpha):
    """Xc (B, 2K, d), Xt (B, m, d); no regularization in the inner loop at deployment."""
    pa = vmap(partial(inner_adapt, alpha=alpha, n=MAML_STEPS), in_dims=(None, 0, 0))(p, Xc, yc)
    return vmap(logit)(pa, Xt)


# ── SIML ──────────────────────────────────────────────────────────────────────
def train_siml(S, bb, Kt, g, epochs=None):
    epochs = SIML_EPOCHS if epochs is None else epochs
    order = np.argsort(np.array(S.pool))
    valid = torch.tensor(sorted(order[5::6].tolist()))
    train = torch.tensor(sorted(set(range(S.Q)) - set(valid.tolist())))
    p = {k: v.clone().requires_grad_() for k, v in init_classifier(bb, S.d, g).items()}
    ps = list(p.values())
    opt = torch.optim.AdamW(ps, lr=SIML_LR, weight_decay=SIML_WD)
    Xtr, ytr = S.X[train].reshape(-1, S.d), S.y[train].reshape(-1)
    Xv, yv = S.X[valid].reshape(-1, S.d), S.y[valid].reshape(-1)
    if S.w is None:
        def loss_fn(q, X, y, idx=None):
            return bce(q, X, y)
    else:
        wtr, wv = S.w[train].reshape(-1), S.w[valid].reshape(-1)

        def loss_fn(q, X, y, idx=None):
            return weighted_bce(q, X, y, wv if idx is None else wtr[idx])
    nb = math.ceil(len(ytr) / SIML_BATCH)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * nb)
    best, best_p = np.inf, None
    for _ in range(epochs):
        perm = torch.randperm(len(ytr), generator=g)
        for i in range(0, len(ytr), SIML_BATCH):
            idx = perm[i:i + SIML_BATCH]
            loss = loss_fn(p, Xtr[idx], ytr[idx], idx)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sch.step()
        # meta-update: one step on each validation subject's support set, then one step with the summed query gradients
        Xs, ys, Xq, yq = S.episodes(valid, Kt, g)
        acc = [torch.zeros_like(t) for t in ps]
        for j in range(len(valid)):
            opt.zero_grad()
            bce(p, Xs[j], ys[j]).backward()
            opt.step()
            gq = torch.autograd.grad(bce(p, Xq[j], yq[j]), ps)
            acc = [a + b for a, b in zip(acc, gq)]
        opt.zero_grad()
        for t, a in zip(ps, acc):
            t.grad = a
        opt.step()
        with torch.no_grad():
            vl = float(loss_fn(p, Xv, yv))
        if vl < best:
            best, best_p = vl, {k: v.detach().clone() for k, v in p.items()}
    return best_p


def finetune_scores(p0, Xc, yc, Xt, lr, scope, steps=None):
    """Fine-tuning of B instances from p0 (AdamW, cosine schedule); Xt (B, m, d) -> scores (B, m)."""
    steps = ADAPT_STEPS if steps is None else steps
    B = Xc.shape[0]
    p = {k: v.expand(B, *v.shape).clone() for k, v in p0.items()}
    keys = head_keys(p0) if scope == 'head' else set(p0)
    opt = Adam(p, lr, wd=SIML_WD)
    gf = vmap(grad(bce))
    for t in range(steps):
        lr_t = lr * 0.5 * (1 + math.cos(math.pi * t / steps))
        p = opt.step(p, gf(p, Xc, yc), lr=lr_t, keys=keys)
    return vmap(logit)(p, Xt)


# ── Models per source pool and T ──────────────────────────────────────────────
class Bank:
    """Trained models of one fold, cached per (inner or outer pool, held-out videos T, configuration)."""

    def __init__(self, data, fold, dataset='faced'):
        self.data, self.fold, self.dataset = data, fold, dataset
        self.c = {}

    def _get(self, key, fn):
        if key not in self.c:
            self.c[key] = fn()
        return self.c[key]

    def S(self, tag, pool, T):
        shape = (8, 8, False) if self.dataset == 'faced' else (4, 12, True)
        return self._get(('S', tag, T), lambda: SourceTrials(self.data, pool, T, *shape))

    def _g(self, tag, T, *rest):
        head = (config.SEED_DRAWS,) if self.dataset == 'faced' else (config.SEED_DRAWS, config.MPED_TAG)
        return generator(*head, STREAM_MODELS, self.fold, {'tune': 0, 'eval': 1}[tag], *sorted(T), *rest)

    def model(self, tag, pool, T, cfg, Kt):
        kind = cfg[0]
        S = self.S(tag, pool, T)
        if kind == 'ITSA':
            return self._get(('ITSA', tag, T), lambda: ITSAModel(S))
        if kind == 'MB':
            bb = cfg[1]
            p1 = self._get(('MB1', tag, T, bb), lambda: train_mb_classifier(
                S, bb, self._g(tag, T, MODEL_ID['MB1'], bb == 'mlp')))
            return self._get(('MB', tag, T, bb, Kt), lambda: train_mb_episodes(
                S, p1, Kt, self._g(tag, T, MODEL_ID['MB'], bb == 'mlp', Kt)))
        if kind in ('MAML', 'MMR'):
            _, bb, a = cfg
            delta = MMR_DELTA if kind == 'MMR' else 0.0
            # MAML and MMR share the seed of a configuration, so they coincide at delta = 0
            return self._get((kind, tag, T, bb, a, Kt), lambda: train_maml(
                S, bb, Kt, a, delta, self._g(tag, T, MODEL_ID['MAML'], bb == 'mlp', int(a * 1000), Kt)))
        if kind == 'SIML':
            bb = cfg[1]
            return self._get(('SIML', tag, T, bb, Kt), lambda: train_siml(
                S, bb, Kt, self._g(tag, T, MODEL_ID['SIML'], bb == 'mlp', Kt)))
        raise ValueError(cfg)

    def drop(self, tag, T):
        for key in [k for k in self.c if k[1] == tag and k[2] == T]:
            del self.c[key]


def method_scores(bank, tag, pool, T, K, cfg, B):
    """Scores (n, m) of a batch of instances with the same (T, K): Xall (n, 24, d), Xc (n, 2K, d), yc, Xt (n, m, d)."""
    m = bank.model(tag, pool, T, cfg, k_train(K, bank.dataset))
    kind = cfg[0]
    if kind == 'ITSA':
        return m.scores(B['Xall'], B['Xc'], B['yc'], B['Xt'], cfg[1])
    tXc, tyc, tXt = (torch.tensor(B[k], dtype=DT) for k in ('Xc', 'yc', 'Xt'))
    with torch.no_grad():          # torch.func.grad is not affected by the outer no_grad
        if kind == 'MB':
            enc, temp = m
            lg = mb_logits(enc, temp, mb_encode(enc, tXc), tyc, mb_encode(enc, tXt))
            out = lg[..., 1] - lg[..., 0]
        elif kind in ('MAML', 'MMR'):
            out = maml_scores(m, tXc, tyc, tXt, cfg[2])
        else:
            _, bb, scope, lr = cfg
            out = finetune_scores(m, tXc, tyc, tXt, lr, scope)
    return out.detach().numpy()


def make_batch(data, items):
    def g(s, i):
        return data[s][i]
    return dict(sid=[s for s, _, _ in items],
                Xall=np.stack([g(s, 0) for s, _, _ in items]),
                Xc=np.stack([g(s, 0)[cal] for s, _, cal in items]),
                yc=np.stack([g(s, 1)[cal] for s, _, cal in items]).astype(float),
                Xt=np.stack([g(s, 0)[te] for s, te, _ in items]),
                yt=np.stack([g(s, 1)[te] for s, te, _ in items]))


def batch_accuracy(sc, yt):
    return ((sc > 0).astype(int) == yt).mean(1)


def batch_balanced_accuracy(sc, yt):
    pred = (sc > 0).astype(int)
    r1 = ((pred == 1) & (yt == 1)).sum(1) / (yt == 1).sum(1)
    r0 = ((pred == 0) & (yt == 0)).sum(1) / (yt == 0).sum(1)
    return 0.5 * (r1 + r0)


def collect(ds, data, subjects, tune):
    """Calibration draws grouped by (T, K): {(T, K): [(subject, test mask, calibration indices), ...]}."""
    jobs = {}
    for s in subjects:
        X, y, vids = data[s]
        for K in ds.KS:
            for si, te, T, cal in ds.instances(s, y, vids, K, tune):
                assert not te[cal].any()
                jobs.setdefault((T, K), []).append((s, te, cal))
    return jobs


def t_order(jobs):
    return sorted({T for T, _ in jobs}, key=sorted)


def fold(ds, data, folds, k, tune_limit=None, log=print):
    """Fold k: inner selection of every method's configuration, then outer evaluation.

    Returns {'results': {subject: {method: {K: mean accuracy}}}, 'selected': {"K_method": configuration}}.
    """
    t0 = time.time()
    subs = sorted(data)
    pool_eval, pool_tune, tune_subs = protocol.pools(folds, k, subs)
    tune_subs = tune_subs[:tune_limit]
    bank = Bank(data, k, ds.name)
    acc_of = batch_accuracy if ds.name == 'faced' else batch_balanced_accuracy
    all_cfg = [c for m in METHODS for c in CFG[m]]
    jobs = collect(ds, data, tune_subs, True)
    tot = {(K, c): [0.0, 0] for K in ds.KS for c in all_cfg}
    Ts = t_order(jobs)
    for i, T in enumerate(Ts):
        for K in ds.KS:
            if (T, K) not in jobs:
                continue
            B = make_batch(data, jobs[(T, K)])
            for c in all_cfg:
                a = acc_of(method_scores(bank, 'tune', pool_tune, T, K, c, B), B['yt'])
                tot[(K, c)][0] += float(a.sum())
                tot[(K, c)][1] += len(a)
        bank.drop('tune', T)
        log(f'[fold {k}] inner T {i + 1}/{len(Ts)}, {time.time() - t0:.0f} s')
    sel = {}
    for K in ds.KS:
        sco = {c: tot[(K, c)][0] / tot[(K, c)][1] for c in all_cfg}
        for m in METHODS:
            sel[(K, m)] = max(CFG[m], key=lambda c: (sco[c], -CFG[m].index(c)))
    targets = [s for s in folds[k] if s in data]
    jobs = collect(ds, data, targets, False)
    acc = {}
    Ts = t_order(jobs)
    for i, T in enumerate(Ts):
        for K in ds.KS:
            if (T, K) not in jobs:
                continue
            B = make_batch(data, jobs[(T, K)])
            for m in METHODS:
                a = acc_of(method_scores(bank, 'eval', pool_eval, T, K, sel[(K, m)], B), B['yt'])
                for s, v in zip(B['sid'], a):
                    acc.setdefault((s, m, K), []).append(float(v))
        bank.drop('eval', T)
        log(f'[fold {k}] outer T {i + 1}/{len(Ts)}, {time.time() - t0:.0f} s')
    res = {s: {m: {} for m in METHODS} for s in targets}
    for (s, m, K), v in acc.items():
        res[s][m][K] = float(np.mean(v))
    return dict(fold=k, results=res, selected={f'{K}_{m}': c for (K, m), c in sel.items()})
