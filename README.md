# EBPS: empirical-Bayes prototype shrinkage for few-shot cross-subject EEG emotion recognition

When a decoder is calibrated with a few labeled trials of a new subject, how much weight should these trials
receive relative to the average of other subjects? EBPS computes this weight in closed form from the
between-subject variance and the trial noise of the source subjects, and shrinks the difference between the two
class means (prototypes) of the new subject accordingly. The covariance shrinkage is chosen on validation subjects.
Deployment is one matrix-vector product. The study recognizes positive versus negative emotion (valence) with
subjects and videos held out together.

The study compares EBPS with the population model, MAP calibration, five published few-shot methods (ITSA,
MetaBaseline, MAML-EEG, MMR, SIML) and a reimplementation of FACE on FACED (121 subjects) and MPED (23 subjects).
Every number in the paper is written by `scripts/13_paper_numbers.py` from the outputs of the other scripts.

## Contents

```
ebps/                      library
  config.py                paths (environment variables), seeds, hyperparameter grids
  faced.py                 FACED: reading, shared channels, presentation blocks, trial features
  mped.py                  MPED: segments, pseudo-blocks, preprocessing, DE windows, trial features, EOG regression
  protocol.py              folds, inner and outer source pools, held-out block pairs, calibration draws
  source.py                source-subject statistics (prototype difference, Ledoit-Wolf, tau^2, sigma^2)
  linear.py                EBPS, MAP calibration, fixed kappa, leave-one-pair-out cross-validation of kappa
  evaluation.py            strict-protocol evaluation of the linear methods for one fold; subjects-only protocol
  fewshot.py               ITSA, MetaBaseline, MAML-EEG, MMR and SIML (reimplementations)
  face.py                  FACE (reimplementation), FACE-0 and FACE-PRE
  online.py                online normalization and shared standardization of the FACED features
  decoder.py               activation patterns, single-band features, reliability of individual differences
  deep.py                  deep backbones (MLP, EEGNet, DGCNN) with MAP calibration on their embeddings
  stats.py                 bootstrap intervals, Bonferroni adjustment, verdicts, MDE
scripts/                   numbered pipeline (below)
LICENSE                    MIT
requirements.txt
```

## Installation

Python 3.10. Install PyTorch for your CUDA version from <https://pytorch.org>, then
`pip install -r requirements.txt` (the versions used for the paper). Run the scripts from the repository root.

## Data

* **FACED** (Chen et al., *Sci. Data* 10, 740, 2023): download the preprocessed data (`Processed_data/`), the DE
  features (`EEG_Features/DE/`) and `Recording_info.csv` from Synapse
  ([syn50614194](https://www.synapse.org/Synapse:syn50614194)), and the BIDS events of its NEMAR mirror
  ([nm000112](https://nemar.org/dataset/nm000112): `sub-XXX_events.tsv`, `participants.tsv`) into
  `nemar_events/`. The self-ratings and presentation order are read from these events. Set `FACED_ROOT` to the
  folder that contains the three.
* **MPED** (Song et al., *IEEE Access* 7, 12177-12191, 2019) is available from its authors on request. Set
  `MPED_ROOT` to the folder that contains `raw_EEG_signals/` and `channels.mat`.

Outputs go to `results/` (or to the folder given by `EBPS_RESULTS`).

## Pipeline

Run the steps in order; each script's docstring lists its options and outputs. GPU marks steps that train
networks (they also run on the CPU, much more slowly); CPU steps use `--jobs` processes, one thread each. The
durations were measured with eight processes on a 16-core desktop CPU and one RTX 5070 Ti.

| Step | Command | Output (`results/`) | Compute |
|---|---|---|---|
| 01 | `01_check_faced.py` | `data/faced_check.json` | CPU, minutes (reads all FACED recordings) |
| 02 | `02_prepare_mped.py` | `mped/signals.npz`, `mped/de_windows.npz` | CPU, about 8 min (one 1.5-GB file at a time) |
| 03 | `03_linear_methods.py` | `linear/` | CPU, about 2 min |
| 04 | `04_fewshot_methods.py` | `fewshot/` | CPU, about 1.5 h per FACED fold and 1.2 h per MPED fold in each process |
| 05 | `05_face.py` | `face/` | GPU, about 16 min per FACED fold and 7 min per MPED fold |
| 06 | `06_subjects_only.py` | `subjects_only/` | CPU (linear, 1 min); GPU (face, about 6 min per fold) |
| 07 | `07_normalization.py` | `normalization/` | CPU, about 2 min |
| 08 | `08_decoder.py` | `decoder/` | CPU, about 3 min; needs step 03 |
| 09 | `09_eog.py` | `eog/` | CPU, under 1 min; needs step 02 |
| 10 | `10_deep_backbones.py` | `deep/` | GPU (training, about 1 h for the three backbones); CPU (calibration) |
| 11 | `11_timing.py` | `timing.json` | one CPU thread and the GPU, minutes |
| 12 | `12_figure_overview.py` | `figures/` | seconds |
| 13 | `13_paper_numbers.py` | `paper_numbers.md`, `statistics.json` | seconds |
| 14 | `14_figure_results.py` | `figures/` | seconds; needs steps 03 and 13 |

Steps 04-06 and 10 keep finished folds or backbones and skip them when they are run again. MPED in steps 03-05
needs the DE windows of step 02.

## Scripts and the paper

| Script | Paper |
|---|---|
| 01, 02 | Section III-A (excluded FACED subjects; MPED preprocessing and features) |
| 03 | Table I and Fig. 2 (population model, MAP calibration, EBPS, accuracy at fixed weights); Section II-C (Ledoit-Wolf intensity); Sections IV-A to IV-C |
| 04 | Table I and Fig. 2(c) (published methods); Section V (gains of MAML-EEG and SIML) |
| 05 | Table I and Fig. 2(c) (FACE); Section IV-C (meta-learned initialization, FACE-PRE); Section IV-E (duration of the full FACE evaluation) |
| 06 | Section V (subjects held out only) |
| 07 | Section V (online use) |
| 08 | Section IV-D |
| 09 | Section V (limitations: horizontal EOG) |
| 10 | Section V (deep backbones) |
| 11 | Section IV-E; Abstract |
| 12 | Fig. 1 |
| 13 | Every number above, with the statistics of Section III-D |
| 14 | Fig. 2 |

Section, table and figure numbers refer to the current version of the paper. Version 1 on arXiv had a different
order: its Table II is now Table I, the intervals of its Table III are drawn in Fig. 2(c), and its Table I (claim
families) is written by script 13.

## Statistics

The primary quantity is the paired per-subject accuracy difference in percentage points. Intervals come from
2000 bootstrap resamples of the subjects; each comparison has a fixed item number that seeds its random stream
(`ebps/stats.py`, table in `scripts/13_paper_numbers.py`), so the intervals are reproducible. Comparisons of a
claim family have Bonferroni-adjusted simultaneous 90% intervals for the complete family fixed before the runs,
which also holds items that the paper does not report (another feature set, a per-feature shrinkage variant);
the remaining comparisons are descriptive with unadjusted 95% intervals. With the practical margin of 0.5 pp the
verdicts are "higher by >= delta", "equivalent", "lower by >= delta" and "inconclusive".

## Reproducibility

The code was ported from the code used for the paper and checked against its archived records:

- **Linear methods** (steps 03, 06 linear part, 07-09): every record (the accuracy of each subject, the selected
  hyperparameters, the closed-form kappa) is identical.
- **Published few-shot methods** (step 04, CPU): fold 0 of each dataset, with full training, gives identical
  accuracies and selections.
- **FACE and the deep backbones** (steps 05, 06, 10; GPU, cuDNN in deterministic mode): the folds and backbones
  checked on the GPU used for the paper give records and embeddings identical to the archive, and the
  calibration of step 10 reproduces all records from the archived embeddings. Other GPUs or library versions
  may give slightly different results.
- **Statistics and figures** (steps 12-14): from the archived records, the statistics of the paper (estimates,
  intervals, MDE) are identical, and Figs. 1 and 2 are pixel-identical.

Timings (step 11 and the durations recorded by step 05) depend on the machine.

## License

MIT, see `LICENSE`.
