"""JCTC schematic: the ESB workflow (Theory section) and the TOC graphic. Pure drawing; no data.
Writes paper/jctc/fig_workflow.png and paper/jctc/toc.png (3.25 x 1.75 in).
"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
INK, INK2, GRID, PAPER = '#0b0b0b', '#52514e', '#e4e3df', '#f6f5f2'
C_ESB, C_CAT, C_AN, C_LINE = '#2a78d6', '#eb6834', '#ffffff', '#9a9893'
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Helvetica', 'Arial', 'Liberation Sans', 'DejaVu Sans'], 'font.size': 7,
                     'mathtext.fontset': 'dejavusans'})


def arrow(ax, a, b, **kw):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>', mutation_scale=kw.pop('ms', 9), color=kw.pop('color', INK2), lw=kw.pop('lw', 1.0),
                                 shrinkA=0, shrinkB=0, **kw))


def box(ax, x, y, w, h, fc=PAPER, ec=GRID):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=1.6', fc=fc, ec=ec, lw=0.8, zorder=0))


def atom(ax, x, y, r, kind, z=3):
    fc, ec = {'an': (C_AN, INK2), 'cat': (C_CAT, C_CAT), 'mob': (C_ESB, C_ESB), 'site': ('white', C_ESB)}[kind]
    ax.add_patch(Circle((x, y), r, fc=fc, ec=ec, lw=0.9, zorder=z, ls='--' if kind == 'site' else '-'))


def panel_input(ax, ox, oy):
    for i in range(4):
        for j in range(3):
            atom(ax, ox + 3 + 5.2*i, oy + 2.5 + 5.6*j, 1.15, 'an')
    atom(ax, ox + 5.6, oy + 5.3, 1.0, 'cat'); atom(ax, ox + 16.0, oy + 5.3, 1.0, 'cat')
    atom(ax, ox + 5.6, oy + 10.9, 0.95, 'mob'); atom(ax, ox + 10.8, oy + 10.9, 0.95, 'site')
    arrow(ax, (ox + 6.7, oy + 10.9), (ox + 9.7, oy + 10.9), color=C_ESB, lw=1.1, ms=8)
    ax.text(ox + 5.6, oy + 12.3, '$x_0$', ha='center', va='bottom', fontsize=6.8, color=C_ESB)
    ax.text(ox + 10.8, oy + 12.3, '$x_1$', ha='center', va='bottom', fontsize=6.8, color=C_ESB)
    for k, (kind, lab) in enumerate([('an', 'anion'), ('cat', 'cation'), ('mob', 'mobile ion')]):
        x = ox + 2.4 + 7.0*k; atom(ax, x, oy - 2.4, 0.6, kind); ax.text(x + 1.0, oy - 2.4, lab, fontsize=5.6, color=INK2, va='center')


def panel_energy(ax, ox, oy):
    cx, cy = ox + 11, oy + 9.5
    atom(ax, cx, cy, 1.05, 'mob', z=5)
    ax.add_patch(Circle((cx, cy), 4.6, fc='none', ec=INK2, lw=0.7, ls=(0, (2, 2)), zorder=2))
    for ang, rr in [(100, 3.6), (215, 3.9), (330, 4.6)]:
        a = np.radians(ang); x, y = cx + rr*np.cos(a), cy + rr*np.sin(a); atom(ax, x, y, 1.15, 'an')
        if rr < 4.5:
            ax.plot([cx + rr*np.cos(a), cx + 4.6*np.cos(a)], [cy + rr*np.sin(a), cy + 4.6*np.sin(a)], color=C_ESB, lw=2.6, zorder=6, solid_capstyle='butt')
    atom(ax, cx + 7.2, cy + 5.6, 1.15, 'cat')
    arrow(ax, (cx + 6.0, cy + 4.6), (cx + 1.6, cy + 1.2), color=C_CAT, lw=1.0, ms=7)
    ax.text(cx - 5.4, cy + 6.6, '$c_j=d_{\\mathrm{eq},j}-r_j$', fontsize=6.2, color=C_ESB, ha='left')
    ax.text(cx + 8.8, cy + 7.6, '$q_j$', fontsize=6.5, color=C_CAT)
    ax.text(ox + 11, oy + 0.3, '$E(\\mathbf{x})=E_{\\mathrm{el}}+\\lambda E_{\\mathrm{st}}$', ha='center', va='top', fontsize=7.2, color=INK)
    ax.text(ox + 11, oy - 3.6, '$E_{\\mathrm{el}}=q_m\\sum_j q_j\\,\\mathrm{erfc}(r_j/\\ell)/r_j$,   $E_{\\mathrm{st}}=\\sum_j c_j^2$', ha='center', va='top', fontsize=5.9, color=INK2)


def panel_search(ax, ox, oy):
    x0, x1 = np.array([ox + 1.5, oy + 6.0]), np.array([ox + 23.5, oy + 10.5])
    ax.plot(*np.c_[x0, x1], color=C_LINE, lw=0.9, ls=(0, (3, 2)), zorder=1)
    rng = np.random.default_rng(7); mins = []
    lift = [0.4, 1.4, 2.4, 2.9, 2.3, 1.3, 0.4]; ht = [0.0, 0.5, 1.1, 1.7, 1.2, 0.6, 0.1]
    for k in range(7):
        s = (k + 1)/8; c = x0 + s*(x1 - x0)
        P = np.array([[-1.6, -5.2], [1.6, -3.6], [1.6, 5.4], [-1.6, 3.8]]) + c
        ax.add_patch(Polygon(P, closed=True, fc='#ecebe7' if k != 3 else '#d6e6f7', ec=INK2 if k != 3 else C_ESB, lw=0.6, alpha=0.95, zorder=2 + k))
        for a in np.linspace(-0.8, 0.8, 4):
            for b in np.linspace(-0.8, 0.8, 4):
                p = c + a*np.array([1.6, 0.8]) + b*np.array([0, 4.6])
                ax.plot(*p, '.', ms=1.4, color=INK2, zorder=2 + k)
        m = c + np.array([0.15*np.sin(k), lift[k]]); mins.append(m)
        ax.plot(*m, 'o', ms=3.0, color=C_ESB, zorder=10)
    mins = np.array([x0] + mins + [x1]); ax.plot(mins[:, 0], mins[:, 1], color=C_ESB, lw=1.3, zorder=9)
    ax.plot(*mins[4], marker='*', ms=9, color=C_ESB, mec='white', mew=0.5, zorder=11)
    atom(ax, *x0, 0.9, 'mob', z=12); atom(ax, *x1, 0.9, 'site', z=12)
    ax.text(mins[4][0] - 0.4, mins[4][1] + 2.2, '$\\mathbf{x}_{\\mathrm{TS}}$', fontsize=6.8, color=C_ESB, ha='center')
    ax.text(ox + 12.5, oy - 0.7, '$\\Delta E_{ES}=\\max_k\\,\\min_{\\mathbf{x}\\in P_k}E(\\mathbf{x})-\\bar E_{\\mathrm{ends}}$', ha='center', va='top', fontsize=6.6, color=INK)


def panel_out(ax, ox, oy, items):
    for i, (head, sub) in enumerate(items):
        y = oy + 15.0 - i*7.1
        ax.add_patch(FancyBboxPatch((ox, y - 2.4), 21, 5.6, boxstyle='round,pad=0,rounding_size=1.0', fc='white', ec=C_ESB, lw=0.8, zorder=2))
        ax.text(ox + 1.2, y + 1.3, head, fontsize=6.6, color=INK, fontweight='bold', va='center', zorder=3)
        ax.text(ox + 1.2, y - 1.0, sub, fontsize=5.9, color=INK2, va='center', zorder=3)


def workflow():
    fig = plt.figure(figsize=(7.2, 2.55)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 102); ax.set_ylim(-9, 27); ax.axis('off')
    heads = ['1  Input', '2  Surrogate energy', '3  Plane-wise minimax search', '4  Outputs and uses']
    subs = ['crystal structure, formal charges, end sites', 'frozen host; references from the end sites', '7 planes × 81 points = 569 evaluations', '≈4 s for 560 hops, one CPU core']
    X = [1, 26, 51, 79]; W = [23, 23, 26, 22]
    for k in range(4):
        box(ax, X[k], -8.5, W[k], 34.5)
        ax.text(X[k] + 1.2, 24.4, heads[k], fontsize=7.6, fontweight='bold', color=INK, va='center')
        ax.text(X[k] + 1.2, 21.6, subs[k], fontsize=5.9, color=INK2, va='center')
        if k < 3: arrow(ax, (X[k] + W[k] + 0.2, 9), (X[k + 1] - 0.2, 9), color=INK, lw=1.1, ms=10)
    panel_input(ax, X[0], -1.0); panel_energy(ax, X[1], 0.5); panel_search(ax, X[2] + 0.5, 1.5)
    panel_out(ax, X[3] + 0.5, -0.5, [('barrier $\\Delta E_{ES}$', 'ranks hops without NEB'), ('bottleneck $\\mathbf{x}_{\\mathrm{TS}}$ and path', 'locates the NEB saddle laterally'),
                                     ('prior for NEB campaigns', 'which NEB calculations to run')])
    out = REPO/'paper/jctc/fig_workflow.png'; fig.savefig(out, dpi=300); print(out)


def toc():
    fig = plt.figure(figsize=(3.25, 1.75)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 65); ax.set_ylim(-6, 29); ax.axis('off')
    box(ax, 0.5, -5.5, 34, 34, fc=PAPER); box(ax, 37, -5.5, 27.5, 34, fc=PAPER)
    ax.text(1.8, 26.0, 'electrostatic–steric barrier', fontsize=7.2, fontweight='bold', color=INK, va='center')
    ax.text(1.8, 22.6, 'from the crystal structure, no NEB', fontsize=5.9, color=INK2, va='center')
    panel_search(ax, 5.5, 1.5)
    ax.text(38.3, 26.0, 'ranks NEB barriers', fontsize=7.2, fontweight='bold', color=INK, va='center')
    import pandas as pd
    from matplotlib.ticker import NullLocator
    d = pd.read_csv(REPO/'code/results/jctc_figs/barriers.csv'); d = d[(d.set == 'LiTraj') & (d.y > 0)]
    x = d.ESB.clip(*d.ESB.quantile([0.005, 0.995])); y = d.y
    sub = fig.add_axes([0.655, 0.15, 0.32, 0.55])
    sub.scatter(x, y, s=1.4, color=C_ESB, alpha=0.4, lw=0, rasterized=True); sub.set_yscale('log')
    sub.yaxis.set_minor_locator(NullLocator()); sub.set_xticks([]); sub.set_yticks([])
    for sp in ('top', 'right'): sub.spines[sp].set_visible(False)
    for sp in ('left', 'bottom'): sub.spines[sp].set_color(INK2)
    sub.set_xlabel('$\\Delta E_{ES}$', fontsize=6.5, labelpad=1); sub.set_ylabel('DFT-NEB barrier', fontsize=5.8, labelpad=1)
    sub.patch.set_alpha(0)
    ax.text(50.7, 22.2, '1,681 LiTraj hops: ρ = 0.62 (Δd: 0.50)', fontsize=5.2, color=INK2, ha='center', va='center')
    out = REPO/'paper/jctc/toc.png'; fig.savefig(out, dpi=600); print(out)


if __name__ == '__main__':
    workflow(); toc()
