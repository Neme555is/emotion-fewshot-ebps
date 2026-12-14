# -*- coding: utf-8 -*-
"""MPED: preprocessing and DE windows.

usage: python scripts/02_prepare_mped.py [signals] [features]

signals   raw EEG -> results/mped/signals.npz: for every subject the 28 video segments (last 30 s) at 250 Hz after
          0.05-47 Hz band-pass and 50 Hz notch filtering, spherical-spline interpolation of bad channels and common
          average reference over the 30 channels shared with FACED (float32), the horizontal and vertical EOG and
          the names of the bad channels. Reads one .mat file at a time (about 1.5 GB each).
features  signals -> results/mped/de_windows.npz: differential entropy of 1-s windows in the four bands
          (n_subjects, 28 segments, 30 windows, 120), float32.
Subjects are numbered 0-22 in the alphabetical order of their folder names.
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np  # noqa: E402

from ebps import config, mped  # noqa: E402

SIGNALS = config.out_path('mped', 'signals.npz')
FEATURES = config.out_path('mped', 'de_windows.npz')


def signals():
    t0 = time.time()
    names = mped.subject_names()
    labs = mped.channel_labels()
    eeg, heog, veog, bads = [], [], [], []
    for i, n in enumerate(names):
        r = mped.subject_signals(n, labs=labs)
        eeg.append(r['eeg'])
        heog.append(r['heog'])
        veog.append(r['veog'])
        bads.append(';'.join(r['bad_names']))
        print(f'{i + 1}/{len(names)}: bad channels {r["bad_names"] or "none"}, {time.time() - t0:.0f} s', flush=True)
    np.savez(SIGNALS, eeg=np.stack(eeg), heog=np.stack(heog), veog=np.stack(veog), bads=np.array(bads),
             segments=mped.VIDEO_SEGMENTS)


def features():
    t0 = time.time()
    z = np.load(SIGNALS)
    assert (z['segments'] == mped.VIDEO_SEGMENTS).all()
    f = [mped.de_windows(z['eeg'][i].astype(np.float64)).astype(np.float32) for i in range(z['eeg'].shape[0])]
    np.savez(FEATURES, de_windows=np.stack(f), segments=mped.VIDEO_SEGMENTS)
    print(f'DE windows of {len(f)} subjects, {time.time() - t0:.0f} s', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('steps', nargs='*', default=['signals', 'features'], help="any of signals, features (default: all)")
    a = ap.parse_args()
    if set(a.steps) - {'signals', 'features'}:
        ap.error("steps: choose from signals, features")
    for step in a.steps:
        {'signals': signals, 'features': features}[step]()


if __name__ == '__main__':
    main()
