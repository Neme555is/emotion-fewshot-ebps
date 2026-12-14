# -*- coding: utf-8 -*-
"""FACED: signal scale of each subject and the two excluded subjects.

usage: python scripts/01_check_faced.py

The scale of a subject is the median over videos and channels (all 32) of the channel standard deviation of the
preprocessed data, divided by the median scale of the subjects of the same recording batch. Two subjects of the
first batch exceed this by more than two orders of magnitude and are excluded (ebps.faced.EXCLUDED); all other
subjects lie within a factor of 2.3. Writes results/data/faced_check.json.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np  # noqa: E402

from ebps import config, faced  # noqa: E402

LIMIT = 100.0


def main():
    scale = {}
    for s in faced.SUBJECTS:
        x = faced.load_eeg(s, shared=False, dtype=np.float64)
        assert x.shape == (faced.N_VIDEOS, 32, faced.N_SEC * faced.SFREQ) and np.isfinite(x).all(), s
        scale[s] = float(np.median(x.std(-1)))
    ref = {b: float(np.median([v for s, v in scale.items() if faced.batch(s) == b])) for b in (1, 2)}
    ratio = {s: v / ref[faced.batch(s)] for s, v in scale.items()}
    flagged = sorted(s for s, r in ratio.items() if r > LIMIT)
    others = max(r for s, r in ratio.items() if s not in flagged)
    for s in flagged:
        print(f'subject {s} (batch {faced.batch(s)}): {ratio[s]:.0f} times the batch median')
    print(f'largest ratio of the other subjects: {others:.2f}')
    assert tuple(flagged) == faced.EXCLUDED, flagged
    out = dict(batch_median=ref, scale={str(s): v for s, v in scale.items()},
               ratio={str(s): r for s, r in ratio.items()}, excluded=flagged, limit=LIMIT)
    with open(config.out_path('data', 'faced_check.json'), 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=1)


if __name__ == '__main__':
    main()
