"""Figure: ESB v1.0 on classic solid electrolytes from COD (round 56, descriptive)."""
import json
from pathlib import Path
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
R = REPO/'code/results/classic56'
INK, INK2, GRID = '#0b0b0b', '#52514e', '#e4e3df'
C_AN = {'oxide': '#2a78d6', 'sulfide': '#e0a100', 'halide': '#1f9e74', 'nitride': '#b4469b'}
AN = {'LGPS': 'sulfide', 'LLZO': 'oxide', 'LPS': 'sulfide', 'LIC': 'halide', 'LGeP': 'oxide', 'Li3N': 'nitride',
      'LPS7': 'sulfide', 'LGS': 'sulfide', 'LSO': 'oxide'}
SHORT = {'LGPS': 'LGPS', 'LLZO': 'LLZO*', 'LPS': r'$\beta$-Li$_3$PS$_4$', 'LIC': 'Li$_3$InCl$_6$', 'LGeP': 'LiGe$_2$(PO$_4$)$_3$',
         'Li3N': 'Li$_3$N', 'LPS7': 'Li$_7$P$_3$S$_{11}$', 'LGS': 'Li$_4$GeS$_4$', 'LSO': 'Li$_4$SiO$_4$'}
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Helvetica', 'Arial', 'Liberation Sans', 'DejaVu Sans'], 'font.size': 7,
                     'axes.labelsize': 7, 'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5, 'legend.fontsize': 6.3,
                     'axes.edgecolor': INK2, 'axes.linewidth': 0.6, 'xtick.color': INK2, 'ytick.color': INK2, 'axes.labelcolor': INK})


def tidy(ax):
    ax.grid(True, color=GRID, lw=0.5, zorder=0); ax.set_axisbelow(True)
    for sp in ('top', 'right'): ax.spines[sp].set_visible(False)


def main():
    D = pd.read_csv(R/'classic56.csv'); res = json.loads((R/'results.json').read_text())
    fig, axs = plt.subplots(1, 2, figsize=(6.5, 2.6), gridspec_kw={'wspace': 0.32})
    off_a = {'LGPS': (4, -9), 'LLZO': (4, 2), 'LPS': (5, -4), 'LIC': (-4, 4), 'LGeP': (-4, 4), 'Li3N': (4, -3),
             'LPS7': (4, 2), 'LGS': (-5, -1), 'LSO': (5, -1)}
    off_b = {'LGPS': (4, 3), 'LLZO': (3, -10), 'LPS': (3, 6), 'LIC': (-4, -9), 'LGeP': (-4, 4), 'Li3N': (4, 3),
             'LPS7': (4, -9), 'LGS': (4, -6), 'LSO': (-4, 4)}
    for ax, (x, y, off) in zip(axs, [('esb_3d', 'Ea_exp', off_a), ('hop_3d', 'esb_3d', off_b)]):
        tidy(ax)
        for _, r in D.iterrows():
            ax.scatter(r[x], r[y], s=26, color=C_AN[AN[r.key]], edgecolor='white', lw=0.6, zorder=3,
                       marker='D' if 'Li-Li' in str(r.flag) else 'o')
            dx, dy = off[r.key]
            ax.annotate(SHORT[r.key], (r[x], r[y]), xytext=(dx, dy), textcoords='offset points', fontsize=5.8, color=INK,
                        ha='left' if dx > 0 else 'right')
    a, b = axs
    a.set_xlabel(r'structure-level ESB$_{\mathrm{3D}}$ ($e^2/4\pi\varepsilon_0$Å)'); a.set_ylabel('experimental $E_a$ (eV)')
    a.text(0.97, 0.03, f"Spearman $\\rho$ = {res['spearman']:.2f}\n95% CI [{res['ci95'][0]:.2f}, {res['ci95'][1]:.2f}], n = {res['n']}",
           transform=a.transAxes, va='bottom', ha='right', fontsize=6.2, color=INK2)
    a.set_xlim(-0.05, 0.27); a.set_ylim(0.1, 0.62)
    b.set_xlabel('hop length at the percolation threshold (Å)'); b.set_ylabel(r'ESB$_{\mathrm{3D}}$ ($e^2/4\pi\varepsilon_0$Å)')
    b.axvspan(5.0, 7.0, color='#f2f1ed', zorder=0); b.set_xlim(1.8, 7.0); b.set_ylim(-0.05, 0.27)
    b.text(6.95, -0.045, 'no Li–Li hop\nshorter than 5 Å', ha='right', va='bottom', fontsize=5.8, color=INK2)
    hs = [plt.Line2D([], [], marker='o', ls='', color=c, label=k, markersize=4.5) for k, c in C_AN.items()]
    hs.append(plt.Line2D([], [], marker='D', ls='', color='#9a9994', label='Li–Li < 2 Å after ordering', markersize=4))
    b.legend(handles=hs, loc='upper left', frameon=False, handletextpad=0.3)
    for ax, s in zip(axs, 'ab'):
        ax.text(-0.22, 1.03, s, transform=ax.transAxes, fontsize=9, fontweight='bold', va='bottom')
    out = REPO/'paper/jctc/fig_classic.png'; fig.savefig(out, dpi=400, bbox_inches='tight'); print(out)


if __name__ == '__main__':
    main()
