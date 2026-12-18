# -*- coding: utf-8 -*-
"""Fig. 1: overview of EBPS (a schematic; reads no data), IEEE double-column width.

(a) Source subjects: prototype differences Delta_q, their mean Delta_bar and between-subject spread tau; pooled
    within-class covariance Sigma_hat and trial noise sigma^2.
(b) Target subject: K labeled trials per class and the difference Delta_t of the class means.
(c) Empirical-Bayes prototype shrinkage: Delta_hat lies on the segment from Delta_bar to Delta_t at the fraction
    kappa_K of its length from Delta_bar; a dimension line marks the two parts.
(d) Linear decoder w = (Sigma_hat + rho mu I)^-1 Delta_hat.
(e) Validation subjects choose (rho, c) for each K; the filled cell only illustrates that one pair is chosen.
The geometry is illustrative: in (c) the ratio of tau to the noise radius matches the kappa_K drawn, and Delta_bar,
Delta_t and Delta_hat point in the same directions in all panels, but lengths are not to scale.

usage: python scripts/12_figure_overview.py  -> results/figures/fig_overview.png (600 dpi) and .pdf (TrueType fonts)
"""
import os

import numpy as np

OUT_DIR = os.path.join(os.environ.get('EBPS_RESULTS', os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), 'results')), 'figures')

W, H = 7.16, 1.80                                         # inches, IEEE double-column width
BLUE, BLUE_L, BLUE_F = '#0072B2', '#8FB9DD', '#E3EEF7'   # source subjects and population
ORANGE, ORANGE_F = '#D55E00', '#FBE8DB'                  # target subject
INK, GRAY, LIGHT = '#1A1A1A', '#5F6368', '#A3A8AE'
PANEL_FC, PANEL_EC = '#F6F7F9', '#D6D9DE'
DASH = (0, (2.5, 1.5))

BOX_A = (0.02, 0.84, 1.74, 1.60)                          # panels (x0, y0, x1, y1), inches
BOX_B = (0.02, 0.02, 1.74, 0.78)
BOX_C = (2.08, 0.02, 4.50, 1.60)
BOX_D = (4.84, 0.66, 7.14, 1.60)
BOX_E = (4.84, 0.02, 7.14, 0.52)
BUS = 1.70                                                # height of the line carrying Sigma_hat across panels


def rot(deg):
    t = np.deg2rad(deg)
    return np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])


def unit(deg):
    t = np.deg2rad(deg)
    return np.array([np.cos(t), np.sin(t)])


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Rectangle
    plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
                         'mathtext.fontset': 'stixsans', 'font.size': 7, 'pdf.fonttype': 42})
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.set_aspect('equal')
    ax.axis('off')

    def text(x, y, s, size=7, color=INK, ha='center', va='center', **kw):
        ax.text(x, y, s, fontsize=size, color=color, ha=ha, va=va, **kw)

    def panel(r, title, sub=None):
        x0, y0, x1, y1 = r
        ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle='round,pad=0,rounding_size=0.06',
                                    fc=PANEL_FC, ec=PANEL_EC, lw=0.6, zorder=0))
        text(x0 + 0.07, y1 - 0.085, title, 7.5, ha='left', weight='bold')
        if sub:
            text(x0 + 0.07, y1 - 0.2, sub, 6.2, GRAY, ha='left')

    def vec(p0, p1, color, lw=1.2, ms=7, z=3, sa=0.0, sb=0.0):
        ax.add_patch(FancyArrowPatch(tuple(p0), tuple(p1), arrowstyle='-|>', mutation_scale=ms, lw=lw,
                                     color=color, shrinkA=sa, shrinkB=sb, zorder=z))

    def link(p0, p1):
        vec(p0, p1, GRAY, lw=0.8, ms=6, z=1)

    def line(pts, color=GRAY, lw=0.6, z=2, **kw):
        pts = np.asarray(pts)
        ax.plot(pts[:, 0], pts[:, 1], color=color, lw=lw, zorder=z, solid_capstyle='butt', **kw)

    def origin(p):
        ax.plot(*p, 'o', ms=1.8, color=INK, zorder=5)
        text(p[0] - 0.06, p[1] - 0.05, '0', 6, GRAY)

    # (a) Source subjects
    panel(BOX_A, '(a) Source subjects', 'labeled; test videos removed')
    O = np.array([0.18, 0.93])
    M = O + 0.4 * unit(40)                                 # same direction as Delta_bar in (c)
    rng = np.random.default_rng(7)
    dq = M + rng.normal(0, 0.055, (14, 2))
    ax.scatter(dq[:, 0], dq[:, 1], s=4, color=BLUE_L, lw=0, zorder=2)
    ax.add_patch(Circle(M, 0.11, fill=False, ec=BLUE, lw=0.7, ls=DASH, zorder=2))
    vec(O, M, BLUE, lw=1.3)
    origin(O)
    mid = (O + M) / 2
    text(mid[0] - 0.08, mid[1] + 0.06, r'$\bar{\Delta}$', 8, BLUE)
    text(M[0] + 0.16, M[1] + 0.1, r'$\tau$', 8, BLUE)
    text(M[0] + 0.21, M[1] - 0.09, r'$\Delta_q$', 6.5, GRAY)
    E0 = np.array([1.28, 1.12])
    ax.add_patch(Ellipse(E0, 0.46, 0.17, angle=28, fc=BLUE_F, ec=BLUE, lw=0.7, zorder=2))
    res = (rng.normal(0, 1, (18, 2)) * [0.08, 0.027]) @ rot(28).T + E0
    ax.scatter(res[:, 0], res[:, 1], s=1.5, color=BLUE, lw=0, alpha=0.55, zorder=3)
    text(E0[0] - 0.02, 0.92, 'within-class', 6, GRAY, ha='right')
    text(E0[0] + 0.01, 0.925, r'$\hat{\Sigma},\ \sigma^2$', 7.5, BLUE, ha='left')

    # (b) Target subject
    panel(BOX_B, '(b) Target subject', r'$K$ labeled trials per class')
    pos = np.array([[1.06, 0.40], [1.34, 0.29]])          # Delta_t at about 7 degrees, as in (c)
    neg = np.array([[0.40, 0.20], [0.68, 0.33]])
    ax.scatter(pos[:, 0], pos[:, 1], marker='^', s=14, color=ORANGE, lw=0, zorder=3)
    ax.scatter(neg[:, 0], neg[:, 1], marker='v', s=14, color=ORANGE, lw=0, zorder=3)
    mp, mn = pos.mean(0), neg.mean(0)
    ax.scatter(*mp, marker='^', s=42, facecolor='white', edgecolor=ORANGE, lw=0.9, zorder=4)
    ax.scatter(*mn, marker='v', s=42, facecolor='white', edgecolor=ORANGE, lw=0.9, zorder=4)
    vec(mn, mp, ORANGE, lw=1.3, sa=4, sb=5)
    mid = (mp + mn) / 2
    text(mid[0] - 0.04, mid[1] + 0.1, r'$\Delta_t$', 8, ORANGE)
    text(mp[0] + 0.02, mp[1] - 0.13, r'$\bar{x}_t^{+}$', 6.5, GRAY)
    text(mn[0] + 0.02, mn[1] + 0.12, r'$\bar{x}_t^{-}$', 6.5, GRAY)
    for x, mk, lab in ((0.86, '^', 'positive'), (1.28, 'v', 'negative')):
        ax.scatter(x, 0.08, marker=mk, s=10, color=GRAY, lw=0, zorder=3)
        text(x + 0.05, 0.08, lab, 6, GRAY, ha='left')

    # (c) Empirical-Bayes prototype shrinkage
    panel(BOX_C, '(c) Prototype shrinkage', 'empirical Bayes, closed form')
    O, P, T = np.array([2.30, 0.66]), np.array([3.15, 1.20]), np.array([3.42, 0.70])
    tau, noise = 0.08, 0.13
    kap = tau ** 2 / (tau ** 2 + noise ** 2)               # about 0.27, consistent with the two radii
    S = P + kap * (T - P)
    ax.add_patch(Circle(P, tau, fc=BLUE_F, ec=BLUE, lw=0.7, ls=DASH, zorder=1))
    ax.add_patch(Circle(T, noise, fc=ORANGE_F, ec=ORANGE, lw=0.7, ls=DASH, zorder=1))
    line([P, T], lw=0.7, ls=(0, (1, 1.2)))
    vec(O, P, BLUE, lw=1.3)
    vec(O, T, ORANGE, lw=1.3)
    vec(O, S, INK, lw=1.7, ms=8, z=4)
    origin(O)
    u = (T - P) / np.linalg.norm(T - P)
    n = np.array([-u[1], u[0]])
    n = n if n[0] > 0 else -n                              # toward the empty space right of the segment
    off, tick = 0.19, 0.025                                # offset of the dimension line and half-length of its ticks
    for q in (P, S, T):
        line([q + (off - tick) * n, q + (off + tick) * n], color=INK, lw=0.6)
    line([P + off * n, T + off * n], color=INK, lw=0.6)
    text(*((P + S) / 2 + (off + 0.05) * n), r'$\kappa_K$', 7, ha='left')
    text(*((S + T) / 2 + (off + 0.05) * n), r'$1-\kappa_K$', 7, ha='left')
    text(*((O + P) / 2 + [-0.07, 0.07]), r'$\bar{\Delta}$', 8, BLUE)
    text(*((O + T) / 2 + [0.0, -0.08]), r'$\Delta_t$', 8, ORANGE)
    text(*(O + 0.62 * (S - O) + [0.03, -0.1]), r'$\hat{\Delta}$', 8, INK)
    text(P[0] - 0.12, P[1] + 0.08, r'$\tau$', 8, BLUE)
    text(T[0] + 0.17, T[1] - 0.1, r'$\sigma\sqrt{2c/K}$', 7, ORANGE, ha='left')
    xc = (BOX_C[0] + BOX_C[2]) / 2
    text(xc, 0.43, r'$\hat{\Delta} = (1-\kappa_K)\,\bar{\Delta} + \kappa_K\,\Delta_t$', 7.5)
    text(xc, 0.17, r'$\kappa_K = \dfrac{\tau^2}{\tau^2 + c\cdot 2\sigma^2/K}$', 7.5)

    # (d) Linear decoder
    panel(BOX_D, '(d) Linear decoder', r'ellipses: $\hat{\Sigma} + \rho\mu I$')
    C0 = np.array([5.47, 1.09])
    d = (S - O) / np.linalg.norm(S - O) * 0.4               # direction of Delta_hat, as in (c)
    ang, a, b = -32.0, 0.24, 0.085
    Sig = rot(ang) @ np.diag([a ** 2, b ** 2]) @ rot(ang).T
    w = np.linalg.solve(Sig, d)
    w /= np.linalg.norm(w)
    for m, mk in ((C0 + d / 2, '^'), (C0 - d / 2, 'v')):
        ax.add_patch(Ellipse(m, 2 * a, 2 * b, angle=ang, fc='#E9EBEE', ec=LIGHT, lw=0.7, zorder=1))
        ax.scatter(*m, marker=mk, s=16, color=INK, lw=0, zorder=3)
    bd = np.array([-w[1], w[0]])
    line([C0 - 0.26 * bd, C0 + 0.26 * bd], color=INK, lw=1.0)
    tip = C0 + 0.26 * w
    vec(C0, tip, INK, lw=1.5, ms=7, z=4)
    text(tip[0] + 0.07, tip[1] + 0.035, r'$w$', 8)
    text(6.55, 1.27, r'$w = (\hat{\Sigma} + \rho\mu I)^{-1}\,\hat{\Delta}$', 7.5)
    text(6.55, 1.08, r'$\mu = \mathrm{tr}\,\hat{\Sigma}\,/\,d$', 6.5, GRAY)
    text((BOX_D[0] + BOX_D[2]) / 2, 0.735,
         r'$w^{\mathrm{T}}[x - (\frac{1}{2} - p^{+})\,\hat{\Delta}] > 0$: positive', 7)

    # (e) Validation subjects
    panel(BOX_E, '(e) Validation subjects', 'taken from the source subjects')
    text(BOX_E[0] + 0.07, 0.19, r'choose $(\rho, c)$ for each $K$', 6.8, ha='left')
    text(BOX_E[0] + 0.07, 0.08, 'by mean accuracy', 6.2, GRAY, ha='left')
    gx, gy, cell = 6.6, 0.05, 0.093
    for i in range(5):
        for k in range(3):
            hit = (i, k) == (2, 1)
            ax.add_patch(Rectangle((gx + i * cell, gy + (2 - k) * cell), cell, cell, fc=INK if hit else 'white',
                                   ec=LIGHT, lw=0.5, zorder=2))
    for i, s in enumerate(('0', '1', '3', '10', r'$\infty$')):
        text(gx + (i + 0.5) * cell, gy + 3 * cell + 0.04, s, 5.5, GRAY)
    for k, s in enumerate(('0.5', '1', '2')):
        text(gx - 0.04, gy + (2 - k + 0.5) * cell, s, 5.5, GRAY, ha='right')
    text(gx + 2.5 * cell, gy + 3 * cell + 0.12, r'$\rho$', 7)
    text(gx - 0.22, gy + 1.5 * cell, r'$c$', 7)

    # Links between panels
    xm = (BOX_A[2] + BOX_C[0]) / 2
    link((BOX_A[2], 1.22), (BOX_C[0], 1.22))
    text(xm, 1.31, r'$\bar{\Delta},\ \tau^2$', 7)
    text(xm, 1.13, r'$\sigma^2$', 7)
    link((BOX_B[2], 0.4), (BOX_C[0], 0.4))
    text(xm, 0.49, r'$\Delta_t$', 7)
    xm = (BOX_C[2] + BOX_D[0]) / 2
    link((BOX_C[2], 1.13), (BOX_D[0], 1.13))
    text(xm, 1.23, r'$\hat{\Delta}$', 7)
    link((BOX_E[0], 0.27), (BOX_C[2], 0.27))
    text(xm, 0.35, r'$c$', 7)
    link((5.3, BOX_E[3]), (5.3, BOX_D[1]))
    text(5.37, 0.59, r'$\rho$', 7)
    line([(E0[0], BOX_A[3]), (E0[0], BUS), (6.55, BUS)], lw=0.8, z=1)
    link((6.55, BUS), (6.55, BOX_D[3]))
    ax.text((BOX_C[0] + BOX_C[2]) / 2, BUS, r'$\hat{\Sigma}$', fontsize=7, color=INK, ha='center', va='center',
            zorder=3, bbox=dict(boxstyle='square,pad=0.15', fc='white', ec='none'))

    os.makedirs(OUT_DIR, exist_ok=True)
    for ext in ('png', 'pdf'):
        out = os.path.join(OUT_DIR, f'fig_overview.{ext}')
        fig.savefig(out, dpi=600)
        print(out)


if __name__ == '__main__':
    main()
