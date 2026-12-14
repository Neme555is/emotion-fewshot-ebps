# -*- coding: utf-8 -*-
"""MPED (Song et al., IEEE Access 2019): segments, pseudo-blocks, preprocessing and trial features.

The database is read without running anything from it (the .m scripts are not used; .mat files are read with
scipy). ``raw_EEG_signals/<subject>/<subject>_d.mat`` holds segments raw_eeg1-17 (first session) and ``_dd.mat``
segments 18-34 (second session, at least 24 h later). Each segment has 67 rows at 1000 Hz: 62 EEG channels, M1
and M2 in the order of ``channels.mat``, then horizontal and vertical EOG and one unnamed row.

Segment labels: 0 rest, 1 neutral, 2 joy, 3 funny, 4 anger, 5 fear, 6 disgust, 7 sadness, 8 not part of the
database. Valence trials are the 8 positive (joy, funny) and 16 negative (anger, fear, disgust, sadness) videos,
12 per session. All subjects saw one video order, so presentation blocks do not exist; six pseudo-blocks of four
same-valence videos (two positive, four negative, half from each session) take their place.
"""
import os

import numpy as np

from . import config, faced

N_SEC, FS_RAW, FS = 30, 1000, 250
DE_BANDS = ((1, 4), (4, 8), (8, 14), (14, 30))             # the four bands of the FACED features
SEGMENT_LABELS = np.array([0, 2, 1, 4, 3, 5, 6, 7, 8, 1, 2, 3, 8, 6, 7, 4, 5,
                           0, 1, 5, 6, 2, 2, 1, 8, 7, 6, 4, 4, 3, 5, 3, 7, 8])
POSITIVE_LABELS, NEGATIVE_LABELS = (2, 3), (4, 5, 6, 7)
P_POS = 4 / 12                                            # positive share of the valence trials of a session
THRESHOLD = 0.5 - P_POS                                   # coefficient of the decision threshold of EBPS
HEOG_ROW, VEOG_ROW = 64, 65

# Pseudo-blocks: two positive (11, 12) and four negative (1-4). Members are (session, label, occurrence of the
# label in that session); the rule is checked against the segment numbers below.
POSITIVE_BLOCKS, NEGATIVE_BLOCKS = (11, 12), (1, 2, 3, 4)
_BLOCK_RULE = {11: [(1, 2, 1), (1, 3, 1), (2, 2, 1), (2, 3, 1)], 12: [(1, 2, 2), (1, 3, 2), (2, 2, 2), (2, 3, 2)],
               1: [(1, 4, 1), (1, 5, 1), (2, 6, 1), (2, 7, 1)], 2: [(1, 4, 2), (1, 5, 2), (2, 6, 2), (2, 7, 2)],
               3: [(2, 4, 1), (2, 5, 1), (1, 6, 1), (1, 7, 1)], 4: [(2, 4, 2), (2, 5, 2), (1, 6, 2), (1, 7, 2)]}
_BLOCKS_EXPECTED = {11: (2, 5, 22, 30), 12: (11, 12, 23, 32), 1: (4, 6, 21, 26), 2: (16, 17, 27, 33),
                    3: (28, 20, 7, 8), 4: (29, 31, 14, 15)}
# Video-disjoint halves within a pseudo-block (index after ordering by session, then presentation position).
# Positive blocks use split A in both splits.
SPLIT_A, SPLIT_B = ((0, 3), (1, 2)), ((0, 2), (1, 3))


def _segment_table():
    """The 28 video segments: [(segment, session, position in session, label, occurrence of the label)]."""
    rows, occ = [], {}
    for i, lab in enumerate(SEGMENT_LABELS):
        if not 1 <= lab <= 7:
            continue
        sess = 1 if i < 17 else 2
        pos = i if sess == 1 else i - 17
        occ[(sess, lab)] = occ.get((sess, lab), 0) + 1
        rows.append((i + 1, sess, pos, int(lab), occ[(sess, lab)]))
    return rows


SEGMENTS = _segment_table()
SEGMENT_INFO = {r[0]: r for r in SEGMENTS}
VIDEO_SEGMENTS = np.array([r[0] for r in SEGMENTS])
VALENCE_VIDEOS = np.array([r[0] for r in SEGMENTS if r[3] in POSITIVE_LABELS + NEGATIVE_LABELS])
VALENCE_Y = np.array([int(SEGMENT_INFO[v][3] in POSITIVE_LABELS) for v in VALENCE_VIDEOS])
VALENCE_SESSION = np.array([SEGMENT_INFO[v][1] for v in VALENCE_VIDEOS])


def _build_blocks():
    lut = {(s, lab, o): seg for seg, s, _, lab, o in SEGMENTS}
    blocks = {b: tuple(lut[m] for m in mem) for b, mem in _BLOCK_RULE.items()}
    for b, segs in blocks.items():
        assert set(segs) == set(_BLOCKS_EXPECTED[b]), (b, segs)
    assert sorted(v for segs in blocks.values() for v in segs) == sorted(VALENCE_VIDEOS.tolist())
    return blocks


BLOCKS = _build_blocks()
BLOCK_ORDER = {b: tuple(sorted(segs, key=lambda v: (SEGMENT_INFO[v][1], SEGMENT_INFO[v][2])))
               for b, segs in BLOCKS.items()}
VIDEO_POSITION = {v: (b, j) for b, segs in BLOCK_ORDER.items() for j, v in enumerate(segs)}


def in_half_a(v, which):
    """Whether video v is in half A of split ``which`` (0 or 1)."""
    b, j = VIDEO_POSITION[int(v)]
    return j in (SPLIT_A if (which == 0 or b in POSITIVE_BLOCKS) else SPLIT_B)[0]


def pseudo_blocks(vids=VALENCE_VIDEOS):
    return np.array([VIDEO_POSITION[int(v)][0] for v in vids])


# ── Subjects and folds ────────────────────────────────────────────────────────
def subject_names(root=None):
    d = os.path.join(root or config.MPED_ROOT, 'raw_EEG_signals')
    return sorted(s for s in os.listdir(d) if os.path.isdir(os.path.join(d, s)))


def subject_folds(n=23, n_fold=config.N_FOLDS):
    """Subjects 0-22 (names in alphabetical order) in 10 folds."""
    perm = np.random.default_rng([config.SEED_FOLDS, config.MPED_TAG]).permutation(n)
    return [sorted(int(s) for s in f) for f in np.array_split(perm, n_fold)]


# ── Channels ──────────────────────────────────────────────────────────────────
def channel_labels(root=None):
    import scipy.io as sio
    m = sio.loadmat(os.path.join(root or config.MPED_ROOT, 'channels.mat'), squeeze_me=True)
    return [str(x) for x in np.atleast_1d(m['chanlocs']['labels'])][:64]


def eeg_rows(labs):
    """Rows of the 62 EEG channels (without M1 and M2)."""
    rows = [r for r in range(64) if labs[r] not in ('M1', 'M2')]
    assert len(rows) == 62
    return rows


def shared_rows(labs):
    """Rows of the 30 channels shared with FACED, in the order of ``faced.CHANNELS``."""
    up = {n.upper(): i for i, n in enumerate(labs)}
    return [up[c.upper()] for c in faced.CHANNELS]


# ── Preprocessing ─────────────────────────────────────────────────────────────
def _filters():
    from scipy.signal import butter, iirnotch, tf2sos
    bp = butter(4, [0.05, 47.0], btype='bandpass', fs=FS_RAW, output='sos')
    b, a = iirnotch(50.0, 30.0, fs=FS_RAW)
    return bp, tf2sos(b, a)


def filter_segment(x, filt=None):
    """(67, n) at 1000 Hz to (67, 7500) at 250 Hz: zero-phase 0.05-47 Hz band-pass and 50 Hz notch, decimation,
    last 30 s."""
    from scipy.signal import sosfiltfilt
    bp, notch = filt or _filters()
    y = sosfiltfilt(notch, sosfiltfilt(bp, np.asarray(x, np.float64), axis=-1), axis=-1)
    y = y[:, ::FS_RAW // FS]
    assert y.shape[1] >= N_SEC * FS, y.shape
    return y[:, -N_SEC * FS:]


def robust_sd(x):
    return np.median(np.abs(x - np.median(x, axis=-1, keepdims=True)), axis=-1) * 1.4826


def find_bads(rsd):
    """rsd (28 segments, 62 channels) to bad channels: median over segments above 3 times or below 1/5 of the
    median over all channels."""
    med = np.median(rsd, axis=0)
    ref = np.median(med)
    return [int(i) for i in np.where((med > 3 * ref) | (med < ref / 5))[0]]


def _interp_info(labs62):
    """MNE info of the 60 of the 62 channels that have standard positions (CB1 and CB2 have none)."""
    import mne
    mont = mne.channels.make_standard_montage('standard_1020')
    up = {c.upper(): c for c in mont.ch_names}
    keep = [i for i, n in enumerate(labs62) if n.upper() in up]
    names = [up[labs62[i].upper()] for i in keep]
    info = mne.create_info(names, FS, 'eeg')
    info.set_montage(mont)
    return info, keep


def _interpolate(seg62, bads, info, keep):
    """Spherical-spline interpolation of the bad channels that have standard positions."""
    import mne
    out = np.array(seg62, np.float64, copy=True)
    kb = [keep.index(b) for b in bads if b in keep]
    if not kb:
        return out
    ep = mne.EpochsArray(out[:, keep], info.copy(), verbose='ERROR')
    ep.info['bads'] = [ep.ch_names[i] for i in kb]
    ep.interpolate_bads(reset_bads=True, verbose='ERROR')
    out[:, keep] = ep.get_data(copy=True)
    return out


def subject_signals(name, root=None, labs=None):
    """One subject to dict(eeg (28, 30, 7500) float32 after common average reference over the 30 shared channels,
    heog and veog (28, 7500) float32, bads [indices within the 62 EEG channels], bad_names). Segments are in the
    order of VIDEO_SEGMENTS."""
    import scipy.io as sio
    root = root or config.MPED_ROOT
    labs = labs or channel_labels(root)
    rows62, rows30 = eeg_rows(labs), shared_rows(labs)
    pos62 = [rows62.index(r) for r in rows30]
    filt = _filters()
    wanted = set(VIDEO_SEGMENTS.tolist())
    seg62, heo, veo = {}, {}, {}
    for part, rng in (('d', range(1, 18)), ('dd', range(18, 35))):
        m = sio.loadmat(os.path.join(root, 'raw_EEG_signals', name, f'{name}_{part}.mat'),
                        variable_names=[f'raw_eeg{i}' for i in rng if i in wanted])
        for i in rng:
            if i not in wanted:
                continue
            x = m[f'raw_eeg{i}']
            assert x.shape[0] == 67 and np.isfinite(x).all(), (name, i, x.shape)
            y = filter_segment(x, filt)
            seg62[i], heo[i], veo[i] = y[rows62], y[HEOG_ROW], y[VEOG_ROW]
        del m
    S = np.stack([seg62[i] for i in VIDEO_SEGMENTS])
    bads = find_bads(robust_sd(S))
    info, keep = _interp_info([labs[r] for r in rows62])
    S = _interpolate(S, bads, info, keep)
    x = S[:, pos62]
    eeg = x - x.mean(axis=-2, keepdims=True)
    return dict(eeg=eeg.astype(np.float32), heog=np.stack([heo[i] for i in VIDEO_SEGMENTS]).astype(np.float32),
                veog=np.stack([veo[i] for i in VIDEO_SEGMENTS]).astype(np.float32), bads=bads,
                bad_names=[labs[rows62[b]] for b in bads])


# ── Features ──────────────────────────────────────────────────────────────────
def de_of(x, n=FS):
    """Band-passed signal (..., L) to differential entropy of 1-s windows (..., L // n)."""
    w = x.reshape(*x.shape[:-1], -1, n)
    return 0.5 * np.log(2 * np.pi * np.e * w.var(-1))


def bandpass(x, lo, hi):
    from scipy.signal import butter, sosfiltfilt
    return sosfiltfilt(butter(4, [lo, hi], btype='bandpass', fs=FS, output='sos'), np.asarray(x, np.float64),
                       axis=-1)


def de_windows(eeg, bands=DE_BANDS):
    """(n, 30, 7500) to (n, 30 windows, 30 channels x 4 bands), feature index = channel * 4 + band as on FACED."""
    out = np.stack([de_of(bandpass(eeg, lo, hi)) for lo, hi in bands], -1)
    return out.transpose(0, 2, 1, 3).reshape(eeg.shape[0], N_SEC, -1)


def normalize(Xw, sess=VALENCE_SESSION):
    """Raw DE windows (24, 30, d) to (trial features (24, d), windows (24, 30, d)). Within each session: z-score over
    windows, mean over windows, z-score over trials. The windows get the same affine map, so their mean is the
    trial feature."""
    T = np.zeros((Xw.shape[0], Xw.shape[-1]))
    W = np.zeros(Xw.shape)
    for s in np.unique(sess):
        m = sess == s
        Z = faced.zscore(Xw[m])
        mt = Z.mean(1)
        mu, sd = mt.mean(0), mt.std(0) + 1e-12
        T[m] = (mt - mu) / sd
        W[m] = (Z - mu) / sd
    return T, W


# ── Strict protocol ───────────────────────────────────────────────────────────
def block_pairs(y, blk):
    """(positive block, negative block) pairs in the order of the block numbers."""
    bl = sorted(set(int(b) for b in blk))
    pos = [b for b in bl if (y[blk == b] == 1).all()]
    neg = [b for b in bl if (y[blk == b] == 0).all()]
    assert len(pos) + len(neg) == len(bl), 'pseudo-blocks must hold one class'
    return [(i, j) for i in pos for j in neg]


def instances(y, blk, vids, K, n_draw, seed):
    """Held-out pseudo-block pairs x draws of K calibration trials per class (K in 1, 2, 4)."""
    assert K in (1, 2, 4)
    for si, (i, j) in enumerate(block_pairs(y, blk)):
        te = (blk == i) | (blk == j)
        T = frozenset(int(v) for v in vids[te])
        p1, p0 = np.where(~te & (y == 1))[0], np.where(~te & (y == 0))[0]
        assert (y[te] == 1).sum() == 4 and (y[te] == 0).sum() == 4
        assert len(p1) == 4 and len(p0) == 12
        for d in range(n_draw):
            rng = np.random.default_rng(list(seed) + [si, K, d])
            cal = np.concatenate([rng.choice(p1, K, replace=False), rng.choice(p0, K, replace=False)])
            yield si, te, T, cal


def seed(s, tune):
    tag = config.MPED_TAG
    return (config.SEED_DRAWS, tag, config.STREAM_TUNE, s) if tune else \
        (config.SEED_DRAWS, tag, config.STREAM_EVAL, s, 0)


def test_pairs():
    blk = pseudo_blocks()
    return [frozenset(int(v) for v in VALENCE_VIDEOS[(blk == i) | (blk == j)]) for i, j in block_pairs(VALENCE_Y, blk)]


def balanced_accuracy(score, y):
    pred = (np.asarray(score) > 0).astype(int)
    return float(0.5 * ((pred[y == 1] == 1).mean() + (pred[y == 0] == 0).mean()))


# ── Horizontal EOG ────────────────────────────────────────────────────────────
def eog_log_power(eog):
    """EOG of the valence trials (24, 7500) to the log power of 1-8 Hz in 1-s windows, (24, 30)."""
    h = bandpass(np.asarray(eog, np.float64), 1.0, 8.0)
    return np.log(h.reshape(eog.shape[0], -1, FS).var(-1))


def regress_out(F, e):
    """Least-squares residual of every column of F (n, d) on [1, e] (no labels are read)."""
    A = np.c_[np.ones(len(e)), e]
    return F - A @ np.linalg.lstsq(A, F, rcond=None)[0]


def regress_sessions(W, e, sess=VALENCE_SESSION):
    """Regress the DE windows W (24, 30, d) on the EOG power e (24, 30) within each session."""
    R = np.zeros(W.shape)
    for s in np.unique(sess):
        m = sess == s
        R[m] = regress_out(W[m].reshape(-1, W.shape[-1]), e[m].reshape(-1)).reshape(W[m].shape)
    return R
