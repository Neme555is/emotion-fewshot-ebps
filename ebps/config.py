# -*- coding: utf-8 -*-
"""Paths and constants shared by all scripts.

Data locations are read from environment variables:

``FACED_ROOT``
    The FACED download (``Processed_data/``, ``EEG_Features/DE/``, ``Recording_info.csv``) plus the
    BIDS events of its NEMAR mirror in ``nemar_events/`` (``sub-XXX_events.tsv``, ``participants.tsv``).
``MPED_ROOT``
    The MPED database as provided by its authors (``raw_EEG_signals/``, ``channels.mat``, ...).
``EBPS_RESULTS``
    Output directory; default ``results/`` in this repository.

The defaults of the two data paths are ``data/FACED`` and ``data/MPED`` in this repository.
"""
import os

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FACED_ROOT = os.environ.get('FACED_ROOT', os.path.join(REPO, 'data', 'FACED'))
MPED_ROOT = os.environ.get('MPED_ROOT', os.path.join(REPO, 'data', 'MPED'))
RESULTS_DIR = os.environ.get('EBPS_RESULTS', os.path.join(REPO, 'results'))

# ── Protocol ──────────────────────────────────────────────────────────────────
SEED_FOLDS = 20261123          # permutation of the subjects into folds
SEED_DRAWS = 20261124          # calibration draws, inner-loop draws and all later random streams
N_FOLDS = 10
N_INNER_FOLDS = 3              # folds k+1, k+2, k+3 are the inner (validation) targets of fold k
N_DRAWS_EVAL, N_DRAWS_TUNE = 8, 2
STREAM_EVAL, STREAM_TUNE = 90, 91
MPED_TAG = 2                   # extra element of the MPED random streams

# ── EBPS hyperparameters ──────────────────────────────────────────────────────
INF = float('inf')
RHOS = (0.0, 1.0, 3.0, 10.0, INF)        # covariance shrinkage rho; rho = 0 is Ledoit-Wolf, inf the identity
CS = (0.5, 1.0, 2.0)                     # scale c of the trial-noise term in kappa_K
EBPS_GRID = tuple((r, c) for r in RHOS for c in CS)      # ties go to the earlier entry
KAPPA_GRID = (0.0, 0.01, 0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0)

# ── Comparators ───────────────────────────────────────────────────────────────
POP_C = (0.001, 0.01, 0.1, 1.0)          # inverse L2 strength of the population model
MAP_PRIOR = (0.001, 0.01, 0.1, 1.0)      # prior scale of MAP calibration (16 combinations with POP_C)

# ── Statistics ────────────────────────────────────────────────────────────────
DELTA = 0.5                    # practical margin, percentage points
N_BOOT = 2000


def rho_name(r):
    return 'inf' if r == INF else f'{r:g}'


def out_path(*parts):
    path = os.path.join(RESULTS_DIR, *parts)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return path
