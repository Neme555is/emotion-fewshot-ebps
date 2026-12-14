# -*- coding: utf-8 -*-
"""FACED (Chen et al., Sci. Data 2023): reading, shared channels, presentation order and trial features.

* The preprocessed data and the DE features are pickles. Unpickling can execute code, so they are read with an
  unpickler that only admits the classes needed to rebuild numpy arrays.
* Ratings and the presentation order come from the BIDS events of the NEMAR mirror of FACED (nm000112),
  one row per video.
* The two recording batches have different channel orders (``Electrode_Location.xlsx``): subjects 0-60 have
  A1/A2 and T3-T6, subjects 61-122 have T7/T8/P7/P8 and two EOG channels. The 30 EEG channels shared by both
  batches are used.
"""
import csv
import os
import pickle

import numpy as np

from . import config

SUBJECTS = tuple(range(123))
EXCLUDED = (23, 30)        # signal standard deviation far above the batch median (see scripts/01)
N_VIDEOS, SFREQ, N_SEC = 28, 250, 30
DE_BANDS = ('delta', 'theta', 'alpha', 'beta', 'gamma')      # 1-4, 4-8, 8-14, 14-30, 30-47 Hz
FEATURE_BANDS = DE_BANDS[:4]                                  # the gamma band is not used
CHANNELS_BATCH1 = ['Fp1', 'Fp2', 'Fz', 'F3', 'F4', 'F7', 'F8', 'FC1', 'FC2', 'FC5', 'FC6', 'Cz', 'C3', 'C4', 'T3',
                   'T4', 'A1', 'A2', 'CP1', 'CP2', 'CP5', 'CP6', 'Pz', 'P3', 'P4', 'T5', 'T6', 'PO3', 'PO4', 'Oz', 'O1',
                   'O2']
CHANNELS_BATCH2 = ['Fp1', 'Fp2', 'Fz', 'F3', 'F4', 'F7', 'F8', 'FC1', 'FC2', 'FC5', 'FC6', 'Cz', 'C3', 'C4', 'T7',
                   'T8', 'CP1', 'CP2', 'CP5', 'CP6', 'Pz', 'P3', 'P4', 'P7', 'P8', 'PO3', 'PO4', 'Oz', 'O1', 'O2',
                   'HEOR', 'HEOL']
_RENAME = {'T3': 'T7', 'T4': 'T8', 'T5': 'P7', 'T6': 'P8'}      # 10-20 names to 10-10 names
CHANNELS = ['Fp1', 'Fp2', 'Fz', 'F3', 'F4', 'F7', 'F8', 'FC1', 'FC2', 'FC5', 'FC6', 'Cz', 'C3', 'C4', 'T7', 'T8',
            'CP1', 'CP2', 'CP5', 'CP6', 'Pz', 'P3', 'P4', 'P7', 'P8', 'PO3', 'PO4', 'Oz', 'O1', 'O2']
RATING_ITEMS = ['Joy', 'Tenderness', 'Inspiration', 'Amusement', 'Anger', 'Disgust', 'Fear', 'Sadness', 'Arousal',
                'Valence', 'Familiarity', 'Liking']
# Videos 1-12 are negative, 13-16 neutral and 17-28 positive (Stimuli_info.xlsx).
VALENCE = np.array([-1] * 12 + [0] * 4 + [1] * 12)
VALENCE_VIDEOS = np.array([v for v in range(1, N_VIDEOS + 1) if VALENCE[v - 1] != 0])
# Fixed blocks of four same-valence videos, keyed by their first video; block order is randomized per subject.
BLOCKS = {1: (1, 4, 7, 10), 2: (2, 5, 8, 11), 3: (3, 6, 9, 12),
          17: (17, 20, 23, 26), 18: (18, 21, 24, 27), 19: (19, 22, 25, 28)}
NEGATIVE_BLOCKS, POSITIVE_BLOCKS = (1, 2, 3), (17, 18, 19)
VIDEO_POSITION = {v: (b, j) for b, vs in BLOCKS.items() for j, v in enumerate(vs)}   # video -> (block, index)
# Video-disjoint halves for the between-subject variance: index within the block in A or B.
HALF_SPLITS = (((0, 1), (2, 3)), ((0, 2), (1, 3)))
# The nine held-out test pairs (one positive and one negative block).
TEST_PAIRS = [frozenset(BLOCKS[p] + BLOCKS[n]) for p in POSITIVE_BLOCKS for n in NEGATIVE_BLOCKS]
FEATURE_COLUMNS = [i for i in range(len(CHANNELS) * len(DE_BANDS)) if DE_BANDS[i % 5] in FEATURE_BANDS]

_ALLOWED = {('numpy.core.multiarray', '_reconstruct'), ('numpy._core.multiarray', '_reconstruct'),
            ('numpy', 'ndarray'), ('numpy', 'dtype'), ('numpy.core.multiarray', 'scalar'),
            ('numpy._core.multiarray', 'scalar'), ('numpy.core.numeric', '_frombuffer'),
            ('numpy._core.numeric', '_frombuffer')}


class _ArrayUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in _ALLOWED:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f'refusing to load {module}.{name}')


def _load_pickle(path):
    with open(path, 'rb') as f:
        a = _ArrayUnpickler(f).load()
    if not isinstance(a, np.ndarray):
        raise TypeError(f'{path}: not a numpy array')
    return a


def included():
    return [s for s in SUBJECTS if s not in EXCLUDED]


def batch(sid):
    return 1 if sid <= 60 else 2


def channel_names(sid):
    return CHANNELS_BATCH1 if batch(sid) == 1 else CHANNELS_BATCH2


def channel_index(sid):
    names = [_RENAME.get(c, c) for c in channel_names(sid)]
    return [names.index(c) for c in CHANNELS]


def load_de(sid, shared=True):
    """DE features, (28 videos, channels, 30 s, 5 bands), videos in the order of their numbers."""
    a = _load_pickle(os.path.join(config.FACED_ROOT, 'EEG_Features', 'DE', f'sub{sid:03d}.pkl.pkl'))
    return a[:, channel_index(sid)] if shared else a


def load_eeg(sid, shared=True, dtype=np.float32):
    """Preprocessed EEG, (28 videos, channels, 7500): the last 30 s of each video at 250 Hz."""
    a = _load_pickle(os.path.join(config.FACED_ROOT, 'Processed_data', f'sub{sid:03d}.pkl'))
    a = a[:, channel_index(sid)] if shared else a
    return np.ascontiguousarray(a, dtype=dtype)


def ratings(sid):
    """{video: {12 ratings, 'pos': presentation position 0-27}} from the NEMAR events file."""
    path = os.path.join(config.FACED_ROOT, 'nemar_events', f'sub-{sid:03d}_events.tsv')
    out, pos = {}, 0
    with open(path, encoding='utf-8-sig') as f:
        rows = sorted(csv.DictReader(f, delimiter='\t'), key=lambda r: float(r['onset']))
    for r in rows:
        if r['video_index'] in ('', 'n/a'):
            continue
        v = int(float(r['video_index']))
        out[v] = {k: float(r[k]) for k in RATING_ITEMS}
        out[v]['pos'] = pos
        pos += 1
    return out


def presentation_blocks(vids, positions):
    """Block index of each video in presentation order (0-6); checks that each block is one of the six fixed blocks."""
    p = np.array([positions[int(v)] for v in vids], float)
    blk = (p // 4).astype(int)
    for b in set(blk.tolist()):
        comp = tuple(sorted(int(v) for v in vids[blk == b]))
        assert comp in BLOCKS.values(), f'block {comp} is not one of the fixed blocks'
    return blk


def de_windows(sid):
    """(28 videos, 30 one-second windows, 30 channels x 5 bands); feature index = channel * 5 + band."""
    d = load_de(sid)
    return d.transpose(0, 2, 1, 3).reshape(N_VIDEOS, N_SEC, -1)


def zscore(x):
    """z-score over all windows of all trials, per feature."""
    m = x.reshape(-1, x.shape[-1]).mean(0)
    s = x.reshape(-1, x.shape[-1]).std(0) + 1e-12
    return (x - m) / s


def window_features(windows):
    """Valence trials of one subject: (24, 30 windows, 120) z-scored over its windows, labels and video numbers.

    ``windows`` is the output of :func:`de_windows`. No labels are read; the statistics use all valence trials.
    """
    vids = VALENCE_VIDEOS
    X = zscore(windows[..., FEATURE_COLUMNS][vids - 1])
    return X, (VALENCE[vids - 1] > 0).astype(int), vids


def trial_features(X):
    """Window features (24, 30, 120) to trial features (24, 120): mean over windows, then z-score over trials."""
    m = X.mean(1)
    return (m - m.mean(0)) / (m.std(0) + 1e-12)
