"""JCTC figure: ESB path, NEB images and straight line in three real hops of the UMA held-out split (two typical, one failure).
Each hop is drawn in the plane that contains the hop axis and the NEB transition state. Framework atoms within 1.6 A of that
plane are projected onto it. Uses the round-54 code (src/tsgeom54.py) and the UMA-NEB archive. Writes paper/jctc/fig_paths.png.
"""
import sys
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO/'code/analysis/src'))
import tsgeom54 as T  # noqa: E402

INK, INK2, GRID = '#0b0b0b', '#52514e', '#e4e3df'
C_ESB, C_LINE, C_CAT = '#2a78d6', '#9a9893', '#eb6834'
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Helvetica', 'Arial', 'Liberation Sans', 'DejaVu Sans'], 'font.size': 7,
                     'axes.titlesize': 7.5, 'axes.labelsize': 7, 'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5, 'legend.fontsize': 6.3,
                     'axes.edgecolor': INK2, 'axes.linewidth': 0.6, 'xtick.color': INK2, 'ytick.color': INK2, 'axes.labelcolor': INK})
CASES = [('48556', 26, 'typical'), ('2637', 56, 'typical'), ('118159', 199, 'failure')]


def geometry(z, icsd, path, ion, ts):
    imgs = [T.read_poscar(z.read(f'S1_data/{icsd}_{path}_{i}_relax').decode()) for i in range(7)]
    k, x0, pos = T.path_geometry(imgs, ion); x1 = pos[6]
    comp = imgs[0].composition + {ion: 1}; ox = T.oxidation_dict(comp)
    fw = imgs[0].copy(); fw.remove_sites([k])
    el = np.array([x.specie.symbol for x in fw]); q = np.array([ox.get(e, 0.0) for e in el]); cat = np.array([e not in T.ANIONS for e in el])
    L = float(np.linalg.norm(x1 - x0))
    cloud, _, _, elc, qc, catc = T._cloud(fw, el, q, cat, 0.5*L + 1.5 + 6.5 + 1.0)
    esb, mins, kstar, sl = T.esb_path_points(cloud, elc, qc, catc, x0, x1, T.Q_ION[ion], T.cutoffs(ion))
    u = (x1 - x0)/L; xn = pos[ts]; v = (xn - x0) - np.dot(xn - x0, u)*u; v /= np.linalg.norm(v); w = np.cross(u, v)
    proj = lambda X: np.c_[(X - x0) @ u, (X - x0) @ v]
    return dict(L=L, ion=ion, imgs=proj(pos), ts=ts, esb=proj(np.vstack([x0, mins, x1])), kstar=kstar, x_esb=proj(mins[kstar][None])[0],
                atoms=proj(cloud), off=np.abs((cloud - x0) @ w), el=elc, q=qc, cat=catc, mobile=(elc == ion))


def main():
    t = pd.read_csv(REPO/'code/results/tsgeom54/paths.csv', dtype={'icsd': str}).set_index(['icsd', 'path'])
    z = zipfile.ZipFile(T.ZIP)
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.75), gridspec_kw=dict(wspace=0.18, left=0.06, right=0.99, top=0.86, bottom=0.27))
    for j, (icsd, path, kind) in enumerate(CASES):
        r = t.loc[(icsd, path)]; g = geometry(z, icsd, path, r.ion, int(r.ts_image)); ax = axs[j]; L = g['L']
        win = (g['atoms'][:, 0] > -1.0) & (g['atoms'][:, 0] < 6.2) & (np.abs(g['atoms'][:, 1]) < 2.6) & (g['off'] < 1.6)
        for m, kw in [(win & ~g['cat'], dict(s=34, facecolors='white', edgecolors=INK2, linewidths=0.8)),
                      (win & g['cat'] & ~g['mobile'], dict(s=None, color=C_CAT, linewidths=0)),
                      (win & g['mobile'], dict(s=16, color='#c9c7c1', linewidths=0))]:
            if not m.any(): continue
            s = kw.pop('s')
            ax.scatter(g['atoms'][m, 0], g['atoms'][m, 1], s=s if s else 10 + 7*np.abs(g['q'][m]), zorder=2, **kw)
        ax.plot([0, L], [0, 0], color=C_LINE, lw=1.1, ls=(0, (4, 2)), zorder=3)
        ax.plot(g['imgs'][:, 0], g['imgs'][:, 1], color=INK, lw=1.0, marker='s', ms=3.2, zorder=4)
        ax.plot(*g['imgs'][g['ts']], marker='*', ms=10, color=INK, zorder=6, lw=0)
        ax.plot(g['esb'][:, 0], g['esb'][:, 1], color=C_ESB, lw=1.4, marker='o', ms=2.6, zorder=5)
        ax.plot(*g['x_esb'], marker='D', ms=5.5, color=C_ESB, mec='white', mew=0.6, zorder=7, lw=0)
        ax.set_aspect('equal'); ax.set_xlim(-1.0, 6.2); ax.set_ylim(-2.6, 2.6)
        ax.set_xlabel('along hop (Å)')
        if j == 0: ax.set_ylabel('toward NEB TS (Å)')
        for sp in ('top', 'right'): ax.spines[sp].set_visible(False)
        ax.set_title(f'{r.ion} hop, ICSD {icsd} ({kind})\nlateral error: ESB {r.e_lat_esb:.2f} Å, line {r.e_lat_line:.2f} Å', fontsize=6.8, pad=3)
        ax.text(-0.08 if j else -0.2, 1.1, 'abc'[j], transform=ax.transAxes, fontsize=9, fontweight='bold', va='bottom', color=INK)
    h = [plt.Line2D([], [], color=INK, lw=1.0, marker='s', ms=3.2, label='NEB images'),
         plt.Line2D([], [], ls='', marker='*', ms=8, color=INK, label='NEB TS'),
         plt.Line2D([], [], color=C_ESB, lw=1.4, marker='o', ms=2.6, label='ESB path (plane minima)'),
         plt.Line2D([], [], ls='', marker='D', ms=5, color=C_ESB, label='ESB bottleneck'),
         plt.Line2D([], [], color=C_LINE, lw=1.1, ls=(0, (4, 2)), label='straight line'),
         plt.Line2D([], [], ls='', marker='o', ms=5, mfc='white', mec=INK2, label='anion'),
         plt.Line2D([], [], ls='', marker='o', ms=5, color=C_CAT, label='framework cation'),
         plt.Line2D([], [], ls='', marker='o', ms=4, color='#c9c7c1', label='other mobile ions')]
    fig.legend(handles=h, loc='lower center', ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.0), handletextpad=0.3, columnspacing=1.3)
    out = REPO/'paper/jctc/fig_paths.png'; fig.savefig(out, dpi=300); print(out)


if __name__ == '__main__':
    main()
