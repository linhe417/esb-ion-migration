"""JCTC figure: ESB and Delta d against NEB barriers on the three test sets (descriptive view of the registered rho values).
Reads code/results/jctc_figs/barriers.csv (src/jctc_figdata.py); writes paper/jctc/fig_parity.png.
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
C_ION = {'Li': '#2a78d6', 'Na': '#eb6834', 'K': '#7d5fc9', 'Mg': '#e87ba4'}
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Helvetica', 'Arial', 'Liberation Sans', 'DejaVu Sans'], 'font.size': 7,
                     'axes.titlesize': 7.5, 'axes.labelsize': 7, 'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5, 'legend.fontsize': 6.3,
                     'axes.edgecolor': INK2, 'axes.linewidth': 0.6, 'xtick.color': INK2, 'ytick.color': INK2, 'axes.labelcolor': INK})


def pooled(v, y, ion):
    out = []
    for i in np.unique(ion):
        m = (ion == i) & np.isfinite(v) & np.isfinite(y)
        if m.sum() >= 5: out.append((np.corrcoef(rankdata(v[m]), rankdata(y[m]))[0, 1], m.sum()))
    return sum(a*n for a, n in out)/sum(n for _, n in out), sum(n for _, n in out)


def main():
    d = pd.read_csv(REPO/'code/results/jctc_figs/barriers.csv')
    cols = [('UMA-final', 'UMA held-out (UMA-NEB)', '$\\Delta d_{\\mathrm{lin}}$, straight path (Å)'),
            ('LiTraj', 'LiTraj, Li (DFT-NEB)', '$\\Delta d$ at the DFT-NEB TS (Å)'),
            ('Lit', 'Literature (DFT-NEB)', '$\\Delta d$, screening (Å)')]
    fig, axs = plt.subplots(2, 3, figsize=(7.2, 4.5), gridspec_kw=dict(hspace=0.55, wspace=0.32, left=0.08, right=0.99, top=0.93, bottom=0.17))
    for j, (nm, title, ddlab) in enumerate(cols):
        t = d[d.set == nm]
        if nm == 'Lit': t = t[np.isfinite(t.dd)]  # entries with the screening Delta d (as in the registered comparison)
        y = t.y.to_numpy(float); ion = t.ion.to_numpy()
        for i, (col, xlab) in enumerate([('ESB', '$\\Delta E_{ES}$ (e$^2$/4$\\pi\\varepsilon_0$Å)'), ('dd', ddlab)]):
            ax = axs[i, j]; x = t[col].to_numpy(float); m = np.isfinite(x) & (y > 0)
            lo, hi = np.nanpercentile(x[m], [0.5, 99.5]); xc = np.clip(x, lo, hi)
            for io in ['Li', 'Na', 'K', 'Mg']:
                k = m & (ion == io)
                if k.any(): ax.scatter(xc[k], y[k], s=3.5, color=C_ION[io], alpha=0.45, lw=0, zorder=2, rasterized=True)
            q = np.quantile(xc[m], np.linspace(0, 1, 11)); b = np.clip(np.digitize(xc[m], q[1:-1]), 0, 9)
            xm = [np.median(xc[m][b == k]) for k in range(10)]; ym = [np.median(y[m][b == k]) for k in range(10)]
            ax.plot(xm, ym, color=INK, lw=1.3, marker='o', ms=2.6, zorder=4)
            r, n = pooled(x, y, ion)
            ax.text(0.03, 0.97, f'ρ = {r:.2f}\nn = {n:,}', transform=ax.transAxes, va='top', ha='left', fontsize=6.6, color=INK,
                    bbox=dict(boxstyle='round,pad=0.25', fc='white', ec='none', alpha=0.85), zorder=5)
            ax.set_yscale('log'); ax.set_ylim(0.02, 8); ax.set_yticks([0.03, 0.1, 0.3, 1, 3], ['0.03', '0.1', '0.3', '1', '3'])
            ax.set_xlabel(xlab); ax.grid(True, color=GRID, lw=0.5, zorder=0); ax.set_axisbelow(True)
            for sp in ('top', 'right'): ax.spines[sp].set_visible(False)
            if j == 0: ax.set_ylabel('NEB barrier (eV)')
            if i == 0: ax.set_title(title, fontsize=7.5, pad=3)
            ax.text(-0.2 if j == 0 else -0.14, 1.04, 'abcdef'[i*3 + j], transform=ax.transAxes, fontsize=9, fontweight='bold', va='bottom', color=INK)
    h = [plt.Line2D([], [], ls='', marker='o', ms=4, color=C_ION[i], label=i) for i in C_ION]
    h.append(plt.Line2D([], [], color=INK, lw=1.3, marker='o', ms=2.6, label='median in deciles of the descriptor'))
    fig.legend(handles=h, loc='lower center', ncol=5, frameon=False, bbox_to_anchor=(0.5, 0.0), handletextpad=0.3, columnspacing=1.2)
    fig.text(0.005, 0.74, 'ESB', rotation=90, fontsize=8, fontweight='bold', color=INK, va='center')
    fig.text(0.005, 0.38, 'Δd', rotation=90, fontsize=8, fontweight='bold', color=INK, va='center')
    out = REPO/'paper/jctc/fig_parity.png'; fig.savefig(out, dpi=300); print(out)


if __name__ == '__main__':
    main()
