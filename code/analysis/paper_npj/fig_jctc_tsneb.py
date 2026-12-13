"""Figure 2 of the JCTC manuscript: transition-state location (round 54) and NEB initialization (round 55).

Reads code/results/tsgeom54/paths.csv and code/results/nebinit55/paths.csv; writes paper/jctc/fig_tsneb.png.
Style follows figs_npj.py (same palette and font sizes).
"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
INK, INK2, GRID = '#0b0b0b', '#52514e', '#e4e3df'
C_ESB, C_LINE = '#2a78d6', '#9a9893'
C_ION = {'Li': '#2a78d6', 'Na': '#eb6834', 'K': '#7d5fc9', 'Mg': '#e87ba4'}
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Helvetica', 'Arial', 'Liberation Sans', 'DejaVu Sans'], 'font.size': 7,
                     'axes.titlesize': 7.5, 'axes.labelsize': 7, 'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5, 'legend.fontsize': 6.3,
                     'axes.edgecolor': INK2, 'axes.linewidth': 0.6, 'xtick.color': INK2, 'ytick.color': INK2, 'axes.labelcolor': INK})
NEB_STEPS = 400


def letter(ax, s):
    ax.text(-0.2, 1.04, s, transform=ax.transAxes, fontsize=9, fontweight='bold', va='bottom', ha='left', color=INK)


def tidy(ax):
    ax.grid(True, color=GRID, lw=0.5, zorder=0); ax.set_axisbelow(True)
    for sp in ('top', 'right'): ax.spines[sp].set_visible(False)


def cdf(ax, v, **kw):
    v = np.sort(np.asarray(v)); ax.plot(v, np.arange(1, len(v) + 1)/len(v), **kw)


def main():
    t = pd.read_csv(REPO/'code/results/tsgeom54/paths.csv', dtype={'icsd': str})
    t = t[t.split == 'final']
    fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.05))
    fig.subplots_adjust(left=0.07, right=0.985, bottom=0.2, top=0.88, wspace=0.45)

    ax = axs[0]; tidy(ax)
    cdf(ax, t.e_lat_line, color=C_LINE, lw=1.3, label='straight line')
    cdf(ax, t.e_lat_esb, color=C_ESB, lw=1.3, label='ESB')
    ax.set_xlim(0, 1.5); ax.set_ylim(0, 1); ax.set_xlabel('lateral error vs NEB TS (Å)'); ax.set_ylabel('fraction of paths')
    ax.legend(frameon=False, loc='lower right'); letter(ax, 'a')

    ax = axs[1]; tidy(ax)
    q = pd.qcut(t.h_neb, 5); g = t.groupby(q, observed=True)
    xm = g.h_neb.median().to_numpy()
    for col, c, lab in [('e_lat_line', C_LINE, 'straight line'), ('e_lat_esb', C_ESB, 'ESB')]:
        med = g[col].median().to_numpy(); lo = g[col].quantile(0.25).to_numpy(); hi = g[col].quantile(0.75).to_numpy()
        ax.fill_between(xm, lo, hi, color=c, alpha=0.18, lw=0); ax.plot(xm, med, color=c, lw=1.3, marker='o', ms=3, label=lab)
    ax.set_xlabel('offset of NEB TS from line, h (Å)'); ax.set_ylabel('lateral error (Å)'); letter(ax, 'b')

    ax = axs[2]; tidy(ax)
    cdf(ax, t.dpath_line, color=C_LINE, lw=1.3, label='straight line')
    cdf(ax, t.dpath_esb, color=C_ESB, lw=1.3, label='ESB path')
    ax.set_xlim(0, 1.0); ax.set_ylim(0, 1); ax.set_xlabel('mean deviation from NEB images (Å)'); ax.set_ylabel('fraction of paths')
    ax.legend(frameon=False, loc='lower right'); letter(ax, 'c')

    ax = axs[3]; tidy(ax)
    f = REPO/'code/results/nebinit55/paths.csv'
    if f.exists():
        n = pd.read_csv(f, dtype={'icsd': str})
        sI = np.where(n.IDPP_converged, n.IDPP_steps, NEB_STEPS); sE = np.where(n.ESB_converged, n.ESB_steps, NEB_STEPS)
        top = max(sI.max(), sE.max())*1.08
        ax.plot([0, top], [0, top], color=INK2, lw=0.6, ls=(0, (3, 2)))
        for ion, c in C_ION.items():
            m = (n.ion == ion).to_numpy()
            ax.scatter(sI[m], sE[m], s=9, color=c, edgecolors='white', lw=0.3, label=ion, zorder=3)
        ax.set_xlim(0, top); ax.set_ylim(0, top)
        ax.legend(frameon=False, loc='upper left', bbox_to_anchor=(0.0, 0.82), ncol=2, handletextpad=0.1, columnspacing=0.6)
    ax.set_xlabel('CI-NEB steps, IDPP start'); ax.set_ylabel('CI-NEB steps, ESB start'); letter(ax, 'd')
    out = REPO/'paper/jctc/fig_tsneb.png'; fig.savefig(out, dpi=300); print(out)


if __name__ == '__main__':
    main()
