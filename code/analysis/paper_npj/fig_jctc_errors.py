"""JCTC figure: where ESB ranks well and where it does not (descriptive).
(a, b) Spearman rho of ESB and of the Delta d baseline within anion classes and hop-length bins (code/results/components25/subgroups.csv,
the subgroup analysis of round 25, extended here with nothing new). (c) Rank residual per hop: barrier percentile minus ESB percentile within ion
and set (code/results/jctc_figs/barriers.csv); negative = ESB ranks the hop as slower than it is.
Writes paper/jctc/fig_errors.png.
"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import rankdata  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
INK, INK2, GRID = '#0b0b0b', '#52514e', '#e4e3df'
C_ESB, C_DD = '#2a78d6', '#eb6834'
C_SET = {'UMA-final': '#2a78d6', 'LiTraj': '#1b4f91', 'Lit': '#7fb3ea'}
LAB_SET = {'UMA-final': 'UMA held-out', 'LiTraj': 'LiTraj (DFT)', 'Lit': 'literature (DFT)'}
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Helvetica', 'Arial', 'Liberation Sans', 'DejaVu Sans'], 'font.size': 7,
                     'axes.titlesize': 7.5, 'axes.labelsize': 7, 'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5, 'legend.fontsize': 6.3,
                     'axes.edgecolor': INK2, 'axes.linewidth': 0.6, 'xtick.color': INK2, 'ytick.color': INK2, 'axes.labelcolor': INK})
SETS = ['UMA-final', 'LiTraj', 'Lit']


def tidy(ax, axis='x'):
    ax.grid(True, axis=axis, color=GRID, lw=0.5, zorder=0); ax.set_axisbelow(True)
    for sp in ('top', 'right'): ax.spines[sp].set_visible(False)


def letter(ax, s, x=-0.3):
    ax.text(x, 1.03, s, transform=ax.transAxes, fontsize=9, fontweight='bold', va='bottom', color=INK)


def rho_panel(ax, g, levels, labels, title):
    y = 0; ticks = []
    for lev, lab in zip(levels, labels):
        rows = [(s, g[(g.set == s) & (g.level == lev)]) for s in SETS]
        rows = [(s, r.iloc[0]) for s, r in rows if len(r) and r.iloc[0].n >= 30]
        if not rows: continue
        ys = []
        for s, r in rows:
            ax.plot([r['baseline rho'], r['full ESB']], [y, y], color=GRID, lw=2.2, zorder=1, solid_capstyle='round')
            ax.plot(r['baseline rho'], y, 'o', ms=4, mfc='white', mec=C_DD, mew=1.1, zorder=3)
            ax.plot(r['full ESB'], y, 'o', ms=4.3, color=C_SET[s], zorder=4)
            ax.text(1.0, y, f'{int(r.n):,}', fontsize=5.6, color=INK2, va='center', ha='right', transform=ax.get_yaxis_transform())
            ys.append(y); y -= 1
        ticks.append((np.mean(ys), lab)); y -= 0.7
    ax.set_yticks([t for t, _ in ticks], [l for _, l in ticks]); ax.set_xlim(-0.35, 1.0); ax.set_xlabel('Spearman ρ within subgroup')
    ax.axvline(0, color=INK2, lw=0.6, ls=(0, (3, 2))); ax.set_title(title, pad=3); tidy(ax)


def main():
    g = pd.read_csv(REPO/'code/results/components25/subgroups.csv')
    fig = plt.figure(figsize=(7.2, 3.0))
    G = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.15], wspace=0.55, left=0.09, right=0.99, top=0.9, bottom=0.27)
    ax = fig.add_subplot(G[0]); letter(ax, 'a', -0.36)
    rho_panel(ax, g[g.by == 'chem'], ['oxide', 'sulfide', 'halide', 'nitride', 'mixed O/S'], ['oxides', 'sulfides', 'halides', 'nitrides', 'mixed'], 'by anion')
    ax = fig.add_subplot(G[1]); letter(ax, 'b', -0.36)
    rho_panel(ax, g[g.by == 'hopbin'], ['hop < 3 Å', '3 ≤ hop < 4 Å', 'hop ≥ 4 Å'], ['< 3 Å', '3–4 Å', '≥ 4 Å'], 'by hop length')
    # (c) rank residuals
    d = pd.read_csv(REPO/'code/results/jctc_figs/barriers.csv'); d['anion'] = d.anion.replace({'mixed O/S': 'mixed', 'other': 'mixed'})
    parts = []
    for (s, i), h in d[np.isfinite(d.ESB)].groupby(['set', 'ion']):
        h = h.copy(); n = len(h); h['res'] = (rankdata(h.y) - rankdata(h.ESB))/n*100; parts.append(h)
    d = pd.concat(parts)
    ax = fig.add_subplot(G[2]); letter(ax, 'c', -0.2)
    an = ['oxide', 'sulfide', 'halide', 'nitride']; w = 0.24
    for k, s in enumerate(SETS):
        for j, a in enumerate(an):
            v = d[(d.set == s) & (d.anion == a)].res.to_numpy()
            if len(v) < 30: continue
            x = j + (k - 1)*w*1.15
            bp = ax.boxplot(v, positions=[x], widths=w, showfliers=False, patch_artist=True, medianprops=dict(color=INK, lw=1.1),
                            whiskerprops=dict(color=C_SET[s], lw=0.8), capprops=dict(color=C_SET[s], lw=0.8))
            bp['boxes'][0].set(facecolor=C_SET[s], alpha=0.75, edgecolor=C_SET[s])
    ax.axhline(0, color=INK2, lw=0.6, ls=(0, (3, 2))); ax.set_xticks(range(len(an)), ['oxides', 'sulfides', 'halides', 'nitrides'])
    ax.set_xlim(-0.6, len(an) - 0.4); ax.set_ylim(-105, 105); ax.set_yticks([-80, -40, 0, 40, 80]); ax.set_ylabel('barrier percentile − ESB percentile'); ax.set_title('rank residual per hop (n ≥ 30)', pad=3)
    ax.text(0.02, 0.015, '↓ ESB ranks the hop too slow', transform=ax.transAxes, ha='left', va='bottom', fontsize=5.8, color=INK2)
    ax.text(0.02, 0.985, '↑ ESB ranks the hop too fast', transform=ax.transAxes, ha='left', va='top', fontsize=5.8, color=INK2)
    tidy(ax, 'y')
    h = [plt.Line2D([], [], ls='', marker='o', ms=4.3, color=C_SET[s], label=f'ESB, {LAB_SET[s]}') for s in SETS]
    h.append(plt.Line2D([], [], ls='', marker='o', ms=4, mfc='white', mec=C_DD, mew=1.1, label='Δd baseline of the set'))
    fig.legend(handles=h, loc='lower center', ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.0), handletextpad=0.2, columnspacing=1.2)
    out = REPO/'paper/jctc/fig_errors.png'; fig.savefig(out, dpi=300); print(out)


if __name__ == '__main__':
    main()
