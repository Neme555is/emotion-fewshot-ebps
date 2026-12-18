# -*- coding: utf-8 -*-
"""Fig. 2: weight of the calibration trials and differences from the published methods, IEEE double-column width.

(a) FACED, (b) MPED: mean accuracy of EBPS when the weight kappa is fixed at each value of config.KAPPA_GRID (rho as
    selected for EBPS); the black dots are EBPS itself, at the closed-form weight averaged over folds. Dashed line:
    uncalibrated population model. The curves are descriptive and were not used for any selection.
(c) EBPS minus each published method with Bonferroni-adjusted simultaneous 90% intervals; gray band: +-0.5 pp.
    Filled circles mark intervals that lie entirely beyond the band.

usage: python scripts/14_figure_results.py  -> results/figures/fig_results.pdf (TrueType fonts) and .png (600 dpi)
Needs results/linear/ (script 03) and results/statistics.json (script 13).
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np  # noqa: E402

from ebps import config  # noqa: E402

W, H = 7.16, 1.95                                         # inches, IEEE double-column width
RAMP = {1: '#EFA068', 2: '#D97428', 4: '#AC4A06', 8: '#5F2604'}   # number of trials K, light to dark
INK, GRAY, LIGHT, BAND = '#1A1A1A', '#5F6368', '#D6D9DE', '#E6E8EB'
KS = {'faced': (1, 2, 4, 8), 'mped': (1, 2, 4)}
NAME = {'faced': 'FACED', 'mped': 'MPED'}
METHODS = ('ITSA', 'MetaBaseline', 'MAML-EEG', 'MMR', 'SIML', 'FACE')
DELTA = 0.5                                               # practical margin in pp


def load(*parts):
    with open(os.path.join(config.RESULTS_DIR, *parts), encoding='utf-8') as f:
        return json.load(f)


def curves(lin, K):
    """Fixed weights, mean accuracy at each of them, closed-form weight and accuracy of EBPS."""
    r, sel = lin['results'], lin['selected']
    y = 100 * np.mean([r[s][str(K)]['weights'] for s in r], axis=0)
    kappa = np.mean([lin['kappa_closed'][f][f'{sel[f][str(K)]["ebps"][1]:g}_{K}'] for f in sel])
    return np.array(config.KAPPA_GRID), y, float(kappa), 100 * float(np.mean([r[s][str(K)]['ebps'] for s in r]))


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
                         'mathtext.fontset': 'stixsans', 'font.size': 7, 'pdf.fonttype': 42, 'axes.linewidth': 0.5,
                         'axes.edgecolor': GRAY, 'xtick.color': INK, 'ytick.color': INK, 'xtick.major.width': 0.5,
                         'ytick.major.width': 0.5, 'xtick.major.size': 2, 'ytick.major.size': 2})
    stat = load('statistics.json')
    fig = plt.figure(figsize=(W, H))

    def place(x0, y0, w, h):
        return fig.add_axes([x0 / W, y0 / H, w / W, h / H])

    for tag, ds, box in (('(a)', 'faced', (0.40, 0.34, 1.42, 1.40)), ('(b)', 'mped', (2.40, 0.34, 1.42, 1.40))):
        ax, lin = place(*box), load('linear', f'{ds}.json')
        r = lin['results']
        pop = 100 * float(np.mean([r[s]['1']['population'] for s in r]))
        ax.axhline(pop, color=GRAY, lw=0.7, ls=(0, (3, 2)), zorder=1)
        for K in KS[ds]:
            x, y, kappa, e = curves(lin, K)
            ax.plot(x, y, color=RAMP[K], lw=1.2, zorder=2, solid_capstyle='round')
            ax.plot(kappa, e, 'o', ms=4.4, mfc=INK, mec='white', mew=0.7, zorder=4)
            ax.text(1.02, y[-1], f'$K$ = {K}', fontsize=6.5, va='center', ha='left', color=INK,
                    transform=ax.get_yaxis_transform())
        ax.set_xscale('function', functions=(lambda v: np.sqrt(np.clip(v, 0, None)), lambda v: np.asarray(v) ** 2))
        ax.set_xlim(0, 1)
        ax.set_xticks([0, 0.05, 0.2, 0.5, 1])
        ax.set_xticklabels(['0', '0.05', '0.2', '0.5', '1'])
        ax.set_title(f'{tag} {NAME[ds]}', fontsize=7.5, fontweight='bold', loc='left', pad=3, color=INK)
        ax.set_xlabel('Weight $\\kappa$ on the target\'s own trials', fontsize=7, labelpad=2)
        if ds == 'faced':
            ax.set_ylabel('Accuracy (%)', fontsize=7, labelpad=2)
            ax.text(0.97, pop + 0.10, 'uncalibrated', fontsize=6, color=GRAY, ha='right', va='bottom',
                    transform=ax.get_yaxis_transform())
        else:                                             # legend of the black dots
            ax.plot(0.10, 0.12, 'o', ms=4.4, mfc=INK, mec='white', mew=0.7, transform=ax.transAxes, clip_on=False)
            ax.text(0.14, 0.12, 'EBPS\n(closed-form $\\kappa$)', fontsize=6.5, color=INK, ha='left', va='center',
                    linespacing=1.0, transform=ax.transAxes)
        for sp in ('top', 'right'):
            ax.spines[sp].set_visible(False)
        ax.tick_params(labelsize=6.5, pad=1.5)
        ax.grid(axis='y', color=LIGHT, lw=0.4)
        ax.set_axisbelow(True)

    off = {1: 0.25, 2: 0.0, 4: -0.25}
    for ds, box in (('faced', (4.80, 0.34, 1.06, 1.40)), ('mped', (5.98, 0.34, 1.10, 1.40))):
        ax = place(*box)
        ax.axvspan(-DELTA, DELTA, color=BAND, lw=0, zorder=0)
        ax.axvline(0, color=GRAY, lw=0.5, zorder=1)
        for j, m in enumerate(METHODS):
            row = len(METHODS) - 1 - j
            for K in (1, 2, 4):
                st = stat[f'{ds}/{"FACE" if m == "FACE" else "published"}/EBPS-{m}/{K}']
                lo, hi = st['ci90_adj']
                beyond = lo > DELTA or hi < -DELTA
                ax.plot([lo, hi], [row + off[K]] * 2, color=RAMP[K], lw=1.1, zorder=2, solid_capstyle='butt')
                ax.plot(st['est'], row + off[K], 'o', ms=3.4, mfc=RAMP[K] if beyond else 'white', mec=RAMP[K],
                        mew=0.8, zorder=3)
        ax.set_ylim(-0.55, len(METHODS) - 0.45)
        ax.set_yticks(range(len(METHODS)))
        ax.set_yticklabels(METHODS[::-1] if ds == 'faced' else [], fontsize=6.5)
        ax.tick_params(axis='y', length=0, pad=2)
        ax.tick_params(axis='x', labelsize=6.5, pad=1.5)
        for y in np.arange(0.5, len(METHODS) - 1):
            ax.axhline(y, color=LIGHT, lw=0.4, zorder=0)
        for sp in ('top', 'right', 'left'):
            ax.spines[sp].set_visible(False)
        ax.set_title(('(c) ' if ds == 'faced' else '') + NAME[ds], fontsize=7.5, fontweight='bold', loc='left', pad=3,
                     color=INK)
        ax.set_xlabel('EBPS minus method (pp)', fontsize=7, labelpad=2)
        if ds == 'mped':                                  # legend of K, on the line of the title
            ax.text(0.42, 1.052, '$K$ =', fontsize=6.5, color=INK, ha='left', va='center', transform=ax.transAxes)
            for K, u in ((1, 0.60), (2, 0.75), (4, 0.90)):
                ax.plot([u, u + 0.055], [1.048] * 2, color=RAMP[K], lw=1.4, transform=ax.transAxes, clip_on=False)
                ax.text(u + 0.068, 1.052, str(K), fontsize=6.5, color=INK, ha='left', va='center',
                        transform=ax.transAxes)
        ax.set_xlim(*((-2.6, 6.4) if ds == 'faced' else (-5.4, 15)))
        ax.set_xticks([-2, 0, 2, 4, 6] if ds == 'faced' else [-5, 0, 5, 10, 15])
    for ext, kw in (('pdf', {}), ('png', dict(dpi=600))):
        path = config.out_path('figures', 'fig_results.' + ext)
        fig.savefig(path, **kw)
        print(path)


if __name__ == '__main__':
    main()
