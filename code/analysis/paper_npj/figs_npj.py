"""Figures 1-6 of the npj-format manuscript. Every value is read from the result files of the experiments it cites.
Run from the project root with experiments/feature_venv/bin/python (called by build_npj.py).
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gs
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT/'reports/paper_c2'))
import build_paper as BPP  # noqa: E402  (style constants and the per-path UMA table)

OUT = Path(__file__).resolve().parent
EXP = ROOT/'experiments'
INK, INK2, GRID = BPP.INK, BPP.INK2, BPP.GRID
# one hue per descriptor family; filled marker = NEB-free, open marker = requires an NEB
C_ESB, C_DD, C_BV, C_HOP, C_GREY = '#2a78d6', '#eb6834', '#7d5fc9', '#e87ba4', '#9a9893'
C_EL, C_ST = '#1b4f91', '#7fb3ea'          # ESB parts: darker / lighter step of the ESB hue
IONS = ['Li', 'Na', 'K', 'Mg']
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Helvetica', 'Arial', 'Liberation Sans', 'DejaVu Sans'], 'font.size': 7,
                     'axes.titlesize': 7.5, 'axes.labelsize': 7, 'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5, 'legend.fontsize': 6.3})


def J(p): return json.loads((EXP/p).read_text())


def letter(ax, s, x=-0.16, y=1.06, fx=None):
    if fx is not None:
        bb = ax.get_position(); ax.figure.text(fx, bb.y1 + 0.03, s, fontsize=9, fontweight='bold', va='bottom', ha='left', color=INK); return
    ax.text(x, y, s, transform=ax.transAxes, fontsize=9, fontweight='bold', va='bottom', ha='left', color=INK)


def tidy(ax, grid_axis='x'):
    ax.grid(True, axis=grid_axis, color=GRID, lw=0.5, zorder=0); ax.set_axisbelow(True)


def boot_rho(v, y, grp, ion=None, nb=2000, seed=53001):
    """95% cluster-bootstrap interval of Spearman rho (pooled within ion if ion is given)."""
    ug = np.unique(grp); ix = {u: np.where(grp == u)[0] for u in ug}; rng = np.random.default_rng(seed); out = []
    def stat(t):
        if ion is None: return spearmanr(v[t], y[t]).statistic
        r = [(spearmanr(v[t][ion[t] == i], y[t][ion[t] == i]).statistic, (ion[t] == i).sum()) for i in np.unique(ion[t])]
        r = [(a, n) for a, n in r if np.isfinite(a)]; return sum(a*n for a, n in r)/sum(n for _, n in r)
    for _ in range(nb): out.append(stat(np.concatenate([ix[u] for u in rng.choice(ug, len(ug))])))
    out = np.array(out); out = out[np.isfinite(out)]
    return stat(np.arange(len(v))), float(np.quantile(out, .025)), float(np.quantile(out, .975))


# ----------------------------------------------------------------------------------------------------- Figure 1
def fig1():
    from matplotlib.patches import Circle
    import v41_parts as V41
    fig = plt.figure(figsize=(7.2, 5.0))
    G = gs.GridSpec(2, 4, height_ratios=[1.0, 1.15], hspace=0.55, wspace=0.42, left=0.07, right=0.985, top=0.95, bottom=0.08)
    GREY = '#c9c7c0'
    panels = [('one contact', [(90, 0.70, 'anion'), (0, 1.22, 'anion'), (180, 1.22, 'anion'), (270, 1.22, 'anion')],
               'Δd = 0.30 Å\nΣc² = 0.09'),
              ('two contacts', [(90, 0.70, 'anion'), (270, 0.75, 'anion'), (0, 1.22, 'anion'), (180, 1.22, 'anion')],
               'Δd = 0.30 Å (same)\nΣc² = 0.15 (larger)'),
              ('charged neighbour', [(90, 0.70, 'cation'), (0, 1.22, 'anion'), (180, 1.22, 'anion'), (270, 1.22, 'anion')],
               'Δd, Σc² as in a\nE$_{el}$ larger')]
    for j, (title, nbrs, txt) in enumerate(panels):
        ax = fig.add_subplot(G[0, j])
        ax.add_patch(Circle((0, 0), 1.0, fill=False, ls=(0, (3, 2)), lw=0.8, ec=INK2))
        ax.add_patch(Circle((0, 0), 0.17, color=C_ESB, zorder=4))
        k = 0
        for ang, r, kind in nbrs:
            x, y = r*np.cos(np.radians(ang)), r*np.sin(np.radians(ang)); contracted = r < 1.0
            fc = C_DD if kind == 'cation' else ('#52514e' if contracted else GREY)
            ax.add_patch(Circle((x, y), 0.2, color=fc, zorder=3))
            if kind == 'cation': ax.text(x, y, '4+', ha='center', va='center', fontsize=5.5, color='white', zorder=5)
            if contracted:
                k += 1; ax.text(x + 0.27, y, f'$c_{k}$', ha='left', va='center', fontsize=7, color=INK)
        ax.set_xlim(-1.5, 1.5); ax.set_ylim(-1.5, 1.5); ax.set_aspect('equal'); ax.axis('off')
        ax.set_title(title, fontsize=7.2, color=INK, pad=2)
        ax.text(0, -1.62, txt, ha='center', va='top', fontsize=6.4, color=INK)
        letter(ax, 'abc'[j], x=-0.02, y=1.0)
    # (d) second-order expansion of a pair repulsion about the end-site distance (illustrative parameters)
    ax = fig.add_subplot(G[0, 3]); r0, b, z = 2.0, 0.30, 2*14.4
    A = z*b/r0**2*np.exp(r0/b); r = np.linspace(1.45, 2.9, 300)
    phi = lambda x: -z/x + A*np.exp(-x/b); k = -2*z/r0**3 + A/b**2*np.exp(-r0/b)
    ax.plot(r, phi(r) - phi(r0), color=INK, lw=1.3, label='Coulomb + Born–Mayer')
    rr = np.linspace(1.45, r0, 100); ax.plot(rr, 0.5*k*(rr - r0)**2, color=C_ESB, lw=1.3, ls=(0, (4, 2)), label='½ k c²')
    ax.axvline(r0, color=INK2, lw=0.6, ls=(0, (1.5, 1.5)))
    ax.annotate('', xy=(1.62, -0.25), xytext=(r0, -0.25), arrowprops=dict(arrowstyle='<->', lw=0.7, color=INK2))
    ax.text(1.81, -0.62, 'c = d$_{eq}$ − r', ha='center', fontsize=6.2, color=INK2)
    ax.text(r0 + 0.04, 1.1, 'd$_{eq}$', fontsize=6.4, color=INK2)
    ax.set_ylim(-0.8, 3.0); ax.set_xlim(1.45, 2.9); ax.set_xlabel('distance r (Å)'); ax.set_ylabel('pair energy (eV)')
    ax.legend(loc='upper center', frameon=False, fontsize=5.6, handlelength=1.8, bbox_to_anchor=(0.66, 0.97)); tidy(ax, 'y'); letter(ax, 'd')
    ax.set_title('contacts add as Σ ½ k$_j$ c$_j$²', fontsize=7.2, pad=2)
    # (e-g) worked example (Li vacancy hop in Li6BeZrF12, UMA held-out split)
    X = V41.example_hop(); pts, cart, q, cat, x0, x1, E = X['pts'], X['cart'], X['q'], X['cat'], X['x0'], X['x1'], X['E']
    H = x1 - x0; L = np.linalg.norm(H); u = H/L; st, its, kmin, nsl = X['st'], X['its'], X['kmin'], X['nsl']
    s_pl = np.arange(1, nsl + 1)/(nsl + 1); ref = 0.5*(E[0] + E[1]); esb = E[its] - ref
    v = pts[its] - (x0 + s_pl[st]*H); bb = v/np.linalg.norm(v); w = np.cross(u, bb)
    Aa, Bb, W = [(cart - x0) @ a_ for a_ in (u, bb, w)]; imin = 2 + np.arange(nsl)*81 + kmin; ist = 2 + np.arange(nsl)*81
    ax = fig.add_subplot(G[1, 0:2]); m = (np.abs(W) < 1.8) & (Aa > -1.8) & (Aa < L + 1.8) & (np.abs(Bb) < 2.6)
    ax.scatter(Aa[m & ~cat], Bb[m & ~cat], s=30, facecolors='white', edgecolors=INK2, lw=0.8, zorder=2, label='anion (F)')
    ax.scatter(Aa[m & cat], Bb[m & cat], s=8 + 12*q[m & cat], color=C_DD, edgecolors='white', lw=0.4, zorder=2, label='cation (larger = higher charge)')
    for s in s_pl: ax.plot([s*L, s*L], [-1.5, 1.5], color='#c9c7c0', lw=0.6, zorder=1)
    ax.plot([0, L], [0, 0], color=INK2, lw=0.7, ls='--', zorder=1)
    PA = np.r_[0, (pts[imin] - x0) @ u, L]; PB = np.r_[0, (pts[imin] - x0) @ bb, 0]
    ax.plot(PA, PB, color=C_ESB, lw=1.3, marker='o', ms=2.4, zorder=3, label='lowest point of each plane')
    ax.scatter([0, L], [0, 0], marker='s', s=26, facecolors='white', edgecolors='black', lw=0.9, zorder=4)
    ax.scatter([(pts[its] - x0) @ u], [(pts[its] - x0) @ bb], marker='*', s=110, color='black', edgecolors='white', lw=0.5, zorder=5, label='x$_{TS}$')
    ax.set_aspect('equal'); ax.set_xlim(-1.8, L + 1.8); ax.set_ylim(-2.6, 2.6)
    ax.set_xlabel('distance along hop (Å)'); ax.set_ylabel('transverse (Å)')
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=4, frameon=False, fontsize=5.6, handletextpad=0.2, columnspacing=0.7)
    ax.set_title('frozen framework, seven cross-sections of 81 points', fontsize=7.2, pad=16); letter(ax, 'e', fx=0.02)
    ax = fig.add_subplot(G[1, 2:4]); sx = np.r_[0, s_pl, 1]; el_, es_ = X['Eel'], 0.1*X['Est']
    ax.plot(sx, np.r_[E[0], E[ist], E[1]] - ref, color=C_GREY, ls='--', lw=1.0, marker='s', ms=2.4, label='ESB, straight line')
    ax.plot(sx, np.r_[E[0], E[imin], E[1]] - ref, color=INK, lw=1.4, marker='o', ms=2.8, label='ESB, optimised path')
    ax.plot(sx, np.r_[el_[0], el_[imin], el_[1]] - 0.5*(el_[0] + el_[1]), color=C_EL, lw=1.1, label='E$_{el}$ part')
    ax.plot(sx, np.r_[es_[0], es_[imin], es_[1]] - 0.5*(es_[0] + es_[1]), color=C_ST, lw=1.1, label='λE$_{st}$ part')
    ax.axhline(0, color=GRID, lw=0.8)
    ax.annotate('', xy=(s_pl[st], esb), xytext=(s_pl[st], 0), arrowprops=dict(arrowstyle='<->', lw=0.7, color='black'))
    ax.text(s_pl[st] + 0.03, 0.45*esb, f'ΔE$_{{ES}}$ = {esb:.3f}', fontsize=6.4, va='center')
    ax.set_xlabel('fractional position along hop'); ax.set_ylabel('E − mean of end sites (e²/4πε$_0$Å)')
    ax.set_ylim(top=1.25*max(E[ist] - ref)); ax.legend(loc='upper right', frameon=False, fontsize=5.8); tidy(ax, 'y')
    ax.set_title('max over planes of the plane minimum', fontsize=7.2, pad=16); letter(ax, 'f', fx=0.5)
    fig.savefig(OUT/'fig1.png', dpi=300); plt.close(fig)
    return {'esb': float(esb), 'straight': float((E[ist] - ref).max()), 'r_ts': float(np.linalg.norm(v))}


# ----------------------------------------------------------------------------------------------------- Figure 2
def bvpath_sets():
    from src import bvsepath52 as B52
    return B52.load()


def fig2():
    S = bvpath_sets(); res = {}
    fig = plt.figure(figsize=(7.2, 2.9))
    G = gs.GridSpec(1, 3, width_ratios=[1.25, 1, 1], wspace=0.5, left=0.165, right=0.99, top=0.9, bottom=0.25)
    # (a) LiTraj
    ax = fig.add_subplot(G[0]); R = pd.read_csv(EXP/'litraj20/results.csv').set_index('descriptor')
    rows = [('ESB (ΔE$_{ES}$)', 'ESB (NEB-free)', C_ESB, True), ('ESB, electrostatic part', 'ESB electrostatic only', C_EL, True),
            ('ESB, steric part', 'ESB steric only', C_ST, True), ('hop length', 'hop length', C_HOP, True),
            ('Δd at DFT-NEB TS', 'Δd at DFT-NEB TS', C_DD, False), ('BVSE-NEB barrier', 'BVSE-NEB barrier', C_BV, False)]
    lt = S.get('LiTraj')
    if lt is not None: rows.insert(4, ('BVSE-path (this work)', None, C_BV, True))
    for i, (lab, key, c, free) in enumerate(rows[::-1]):
        if key is None:
            t = lt['t']; m = np.isfinite(t.bv); v, lo, hi = boot_rho(t.bv.to_numpy()[m], lt['y'][m], lt['grp'][m])
        else:
            r = R.loc[key]; v, lo, hi = r.rho, r.lo95, r.hi95
        ax.errorbar(v, i, xerr=[[v - lo], [hi - v]], fmt='o', ms=4.2, color=c, mfc=c if free else 'white', mew=1.2, elinewidth=1.1, capsize=0, zorder=3)
        res[f'LiTraj {lab}'] = (v, lo, hi)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows[::-1]]); ax.set_xlim(0.35, 0.75)
    ax.set_xlabel('Spearman ρ with DFT barrier'); tidy(ax)
    ax.set_title('LiTraj, 1,681 Li hops (test I)' + ('' if lt is not None else '\nBVSE-path pending'), fontsize=7.2, pad=2); letter(ax, 'a', x=-0.62)
    ax.plot([], [], 'o', color=INK2, label='structure only'); ax.plot([], [], 'o', color=INK2, mfc='white', label='needs an NEB')
    ax.legend(loc='upper left', frameon=False, fontsize=5.8, handletextpad=0.2)
    # (b) literature and (c) UMA held-out: per ion and pooled
    e22 = pd.read_csv(EXP/'em22/results_bycomp.csv'); e22 = e22[e22.subset == 'all'].set_index('descriptor')
    lit = S['Lit']; t = lit['t']; mb = np.isfinite(t.bv.to_numpy(float))
    uma = S['UMA-final']; tu = uma['t']
    for j, (nm, title, base, blab) in enumerate([('Lit', 'Literature, 424 barriers (test II)', 'dd_author', 'Δd, screening'),
                                                ('UMA-final', 'UMA held-out, 1,180 paths', 'dd_lin', 'Δd, straight')]):
        ax = fig.add_subplot(G[j + 1]); rowsx = IONS + ['pooled']
        for k, ion in enumerate(rowsx):
            yk = len(rowsx) - 1 - k
            for off, desc, c in [(0.22, 'ESB', C_ESB), (0.0, base, C_DD), (-0.22, 'bv', C_BV)]:
                if nm == 'Lit' and desc != 'bv':
                    r = e22.loc[desc]; v, lo, hi = (r.pooled_within_ion_rho, r.lo95, r.hi95) if ion == 'pooled' else (r[f'rho_{ion}'], r[f'lo95_{ion}'], r[f'hi95_{ion}'])
                else:
                    s = lit if nm == 'Lit' else uma; tt = s['t']; vv = tt[desc].to_numpy(float); mm = np.isfinite(vv)
                    if ion != 'pooled': mm &= s['ion'] == ion
                    v, lo, hi = boot_rho(vv[mm], s['y'][mm], s['grp'][mm], ion=s['ion'][mm] if ion == 'pooled' else None)
                ax.errorbar(v, yk + off, xerr=[[v - lo], [hi - v]], fmt='o', ms=3.4, color=c, elinewidth=0.9, capsize=0, zorder=3)
                res[f'{nm} {ion} {desc}'] = (v, lo, hi)
        ax.axvline(0, color=INK2, lw=0.6, ls=(0, (3, 3))); ax.set_yticks(range(len(rowsx)), rowsx[::-1]); tidy(ax)
        ax.set_xlabel('Spearman ρ (95% CI)'); ax.set_title(title, fontsize=7.2, pad=2); letter(ax, 'bc'[j], x=-0.2)
        ax.plot([], [], 'o', color=C_ESB, label='ESB'); ax.plot([], [], 'o', color=C_DD, label=blab); ax.plot([], [], 'o', color=C_BV, label='BVSE-path')
        ax.legend(loc='upper center', bbox_to_anchor=(0.4, -0.2), ncol=3, frameon=False, fontsize=5.6, handletextpad=0.05, columnspacing=0.5)
    fig.savefig(OUT/'fig2.png', dpi=300); plt.close(fig)
    return res


# ----------------------------------------------------------------------------------------------------- Figure 3
def fig3():
    from src import theory51 as T51, components25 as C25
    fig = plt.figure(figsize=(7.2, 4.6))
    G = gs.GridSpec(2, 2, hspace=0.62, wspace=0.32, left=0.2, right=0.98, top=0.94, bottom=0.1)
    # (a) controlled ladder at the NEB TS
    ax = fig.add_subplot(G[0, 0]); st = pd.read_csv(EXP/'accumulation24/steps.csv'); st = st[st.location == 'NEB_TS']
    steps = [('max→sum over elements (v2 − v1)', r'largest $\rightarrow$ linear sum'), ('linear→squared, nearest (v3 − v2)', r'linear $\rightarrow$ squared'),
             ('nearest→all atoms, squared (v5 − v3)', r'nearest $\rightarrow$ all atoms'), ('end-site subtraction (v6 − v5)', 'subtract end sites')]
    sets = [('UMA final (held-out)', 'UMA held-out', C_ESB), ('UMA discovery', 'UMA discovery', C_ST), ('LiTraj (DFT)', 'LiTraj', C_EL)]
    names = st.set.unique().tolist()
    for i, (key, lab) in enumerate(steps):
        for j, (sk, sl, c) in enumerate(sets):
            sk2 = [n for n in names if n.startswith(sk.split(' (')[0])] if sk not in names else [sk]
            r = st[(st.set == sk2[0]) & (st.step == key)].iloc[0]; yy = len(steps) - 1 - i + (0.2 - 0.2*j)
            ax.errorbar(r.point, yy, xerr=[[r.point - r.lo95], [r.hi95 - r.point]], fmt='o', ms=3.4, color=c, elinewidth=0.9, capsize=0, zorder=3,
                        label=sl if i == 0 else None)
    ax.axvline(0, color=INK2, lw=0.6, ls=(0, (3, 3))); ax.set_yticks(range(len(steps)), [s[1] for s in steps[::-1]]); tidy(ax)
    ax.set_xlabel('change in Spearman ρ (95% CI)'); ax.set_title('one change at a time, at the NEB transition state', fontsize=7.2, pad=2)
    ax.legend(loc='upper center', bbox_to_anchor=(0.45, -0.3), ncol=3, frameon=False, fontsize=5.8); letter(ax, 'a', fx=0.02)
    # (b) truncation to the k nearest atoms of each element: gain of the steric part over the Δd baseline
    ax = fig.add_subplot(G[0, 1]); R = pd.read_csv(EXP/'neighbour23/ladder_results.csv'); K = ['1', '2', '3', '4', '6', 'all']
    lines = [(R[(R.set == 'UMA final (held-out)') & (R.ion == i)].iloc[0], f'UMA {i}') for i in IONS] + [(R[R.set == 'LiTraj (DFT)'].iloc[0], 'LiTraj')]
    mk = ['o', 's', '^', 'D', 'v']; ends = []
    for (r, lab), m_ in zip(lines, mk):
        yv = [r[f'steric_k{k}'] - r.rho_baseline for k in K]
        ax.plot(range(len(K)), yv, color=C_ESB if lab != 'LiTraj' else C_EL, lw=1.0, marker=m_, ms=3.0, mfc='white' if lab == 'LiTraj' else C_ESB)
        ends.append([yv[-1], lab])
    ends.sort()
    for i in range(1, len(ends)):
        if ends[i][0] - ends[i - 1][0] < 0.026: ends[i][0] = ends[i - 1][0] + 0.026
    for yv_, lab in ends: ax.text(len(K) - 1 + 0.12, yv_, lab, fontsize=5.8, va='center', color=INK)
    ax.axhline(0, color=INK2, lw=0.6, ls=(0, (3, 3))); ax.text(0.05, 0.012, 'Δd baseline', fontsize=5.8, color=INK2)
    ax.set_xticks(range(len(K)), K); ax.set_xlim(-0.3, len(K) + 0.6); tidy(ax, 'y')
    ax.set_xlabel('k nearest atoms per element in the steric sum'); ax.set_ylabel('ρ(steric part) − ρ(Δd)')
    ax.set_title('most of the gain is present at k = 1', fontsize=7.2, pad=2); letter(ax, 'b', fx=0.53)
    # (c, d) bond multiplicity at a fixed largest contraction
    S = C25.load_sets(); T51.attach(S)
    for j, (nm, title) in enumerate([('UMA-final', 'UMA held-out (1,180 paths)'), ('LiTraj', 'LiTraj DFT-NEB (1,681 hops)')]):
        ax = fig.add_subplot(G[1, j]); s = S[nm]; qq = T51.ts_quantities(s); y, ion = s['y'], s['ion']; rows = []
        for i in np.unique(ion):
            ix = np.where(ion == i)[0]; yp = 100*(rankdata(y[ix]) - 0.5)/len(ix); b = np.minimum((5*(rankdata(qq['Cmax'][ix]) - 0.5)/len(ix)).astype(int), 4)
            for k in range(5):
                jj = np.where(b == k)[0]
                if len(jj) < 4: continue
                hi = qq['m'][ix][jj] > np.median(qq['m'][ix][jj])
                for g, msk in (('hi', hi), ('lo', ~hi)): rows += [(k, g, vv) for vv in yp[jj][msk]]
        Rr = pd.DataFrame(rows, columns=['bin', 'g', 'yp'])
        for g, col, lab in (('lo', C_ST, 'fewer compressed contacts (m below bin median)'), ('hi', C_EL, 'more compressed contacts')):
            Gq = Rr[Rr.g == g].groupby('bin').yp; mu, se = Gq.mean(), Gq.std()/np.sqrt(Gq.size())
            ax.errorbar(mu.index + 1 + (0.06 if g == 'hi' else -0.06), mu, yerr=1.96*se, color=col, lw=1.4, marker='o', ms=3.6, capsize=1.5, elinewidth=0.7, label=lab)
        ax.set_xticks(range(1, 6)); ax.set_xlim(0.7, 5.3); ax.set_ylim(0, 100); tidy(ax, 'y')
        ax.set_xlabel('largest contraction C$_{max}$ at the ESB TS (quintile within ion)')
        if j == 0: ax.set_ylabel('barrier percentile within ion'); ax.legend(loc='upper left', frameon=False, fontsize=5.8)
        ax.set_title(title, fontsize=7.2, pad=2); letter(ax, 'cd'[j], fx=[0.02, 0.53][j])
    fig.savefig(OUT/'fig3.png', dpi=300); plt.close(fig)


# ----------------------------------------------------------------------------------------------------- Figure 4
def fig4():
    fig = plt.figure(figsize=(7.2, 2.7))
    G = gs.GridSpec(1, 3, width_ratios=[1.15, 1, 0.95], wspace=0.55, left=0.075, right=0.985, top=0.88, bottom=0.27)
    P = pd.read_csv(EXP/'components25/parts_by_path.csv'); S = bvpath_sets()
    sets = [('UMA-final', 'UMA\nheld-out'), ('UMA-disc', 'UMA\ndiscovery'), ('LiTraj', 'LiTraj\n(DFT)'), ('Lit', 'literature\n(DFT)')]
    ax = fig.add_subplot(G[0])
    for i, (nm, lab) in enumerate(sets):
        for off, var, c, lb in [(-0.24, 'Full ESB, optimised path', C_ESB, 'full ESB'), (-0.08, 'Electrostatic only, optimised path', C_EL, 'electrostatic part'),
                                (0.08, 'Steric only, optimised path', C_ST, 'steric part')]:
            r = P[(P.set == nm) & (P.variant == var)].iloc[0]
            ax.errorbar(i + off, r.rho, yerr=[[r.rho - r.lo95], [r.hi95 - r.rho]], fmt='o', ms=3.6, color=c, elinewidth=0.9, capsize=0, zorder=3, label=lb if i == 0 else None)
        base = {'UMA-final': 'baseline: Δd_lin', 'UMA-disc': 'baseline: Δd at NEB TS (authors)', 'LiTraj': 'baseline: Δd at DFT-NEB TS', 'Lit': "baseline: Δd screening (authors' code)"}[nm]
        r = P[(P.set == nm) & (P.variant == base)].iloc[0]
        ax.errorbar(i + 0.24, r.rho, yerr=[[r.rho - r.lo95], [r.hi95 - r.rho]], fmt='o', ms=3.6, color=C_DD, mfc='white' if nm in ('UMA-disc', 'LiTraj') else C_DD,
                    elinewidth=0.9, capsize=0, zorder=3, label='Δd baseline of the set' if i == 0 else None)
    ax.set_xticks(range(len(sets)), [s[1] for s in sets]); ax.set_ylim(0, 0.85); ax.set_ylabel('Spearman ρ (95% CI)'); tidy(ax, 'y')
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False, fontsize=5.8, columnspacing=0.8)
    ax.set_title('the balance of the two parts depends on the data', fontsize=7.2, pad=2); letter(ax, 'a', x=-0.25)
    # (b) steric-weight scan at the frozen screening length
    ax = fig.add_subplot(G[1]); Lc = pd.read_csv(EXP/'components25/landscape.csv'); Lc = Lc[(Lc.rho_A == 1.5) & (Lc.path == 'opt')].sort_values('lambda')
    lam = Lc['lambda'].to_numpy(); xs = np.arange(len(lam))
    for col, lab, c, m_ in [('UMA-final', 'UMA held-out', C_ESB, 'o'), ('LiTraj', 'LiTraj', C_EL, 's'), ('Lit', 'literature', C_ST, '^')]:
        ax.plot(xs, Lc[col], color=c, lw=1.2, marker=m_, ms=3.0, label=lab)
    i01 = int(np.where(np.isclose(lam, 0.1))[0][0]); ax.axvline(i01, color=INK2, lw=0.6, ls=(0, (3, 3))); ax.text(i01 + 0.1, 0.33, 'v1.0', fontsize=5.8, color=INK2)
    ax.set_xticks(xs, ['0' if l == 0 else ('∞' if np.isinf(l) else f'{l:g}') for l in lam], rotation=45); ax.set_ylim(0.3, 0.8)
    ax.set_xlabel(r'steric weight λ ($\ell$ = 1.5 Å)'); ax.set_ylabel('pooled within-ion ρ'); tidy(ax, 'y')
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.33), ncol=3, frameon=False, fontsize=5.8, columnspacing=0.8)
    ax.set_title('post hoc scan: a broad plateau', fontsize=7.2, pad=2); letter(ax, 'b', x=-0.28)
    # (c) transfer of tuned parameters
    ax = fig.add_subplot(G[2]); T = pd.read_csv(EXP/'components25/transfer.csv')
    M = T[['UMA-final', 'LiTraj', 'Lit']].to_numpy(float); rl = ['tuned on\nUMA dev.', 'tuned on\nLiTraj', 'tuned on\nliterature', 'v1.0\n(frozen)']
    im = ax.imshow(M, cmap='Blues', vmin=0.3, vmax=0.8, aspect='auto')
    for a_ in range(M.shape[0]):
        for b_ in range(M.shape[1]):
            ax.text(b_, a_, f'{M[a_, b_]:.2f}', ha='center', va='center', fontsize=6.2, color='white' if M[a_, b_] > 0.62 else INK)
    ax.set_xticks(range(3), ['UMA\nheld-out', 'LiTraj', 'literature']); ax.set_yticks(range(4), rl); ax.tick_params(length=0)
    for sp_ in ax.spines.values(): sp_.set_visible(False)
    ax.set_title('tuned weights do not transfer', fontsize=7.2, pad=2); letter(ax, 'c', x=-0.55)
    fig.savefig(OUT/'fig4.png', dpi=300); plt.close(fig)


# ----------------------------------------------------------------------------------------------------- Figure 5
def fig5():
    C = pd.read_csv(EXP/'alcurves53/curves.csv'); chk = J('alcurves53/checks.json'); assert all(chk.values())
    fig = plt.figure(figsize=(7.2, 2.55))
    G = gs.GridSpec(1, 3, wspace=0.36, left=0.07, right=0.985, top=0.88, bottom=0.33)
    style = {'random order (mean of 200)': (C_GREY, (0, (3, 3)), 1.0, 'random order'), 'hop length': (C_HOP, '-', 1.0, 'hop length'),
             'BVSE-NEB order': (C_BV, '-', 1.0, 'BVSE-NEB order'), 'ESB order': (C_ESB, (0, (4, 2)), 1.2, 'ESB order'),
             'active learning without ESB': (C_GREY, '-', 1.3, 'active learning, no ESB'), 'active learning with ESB prior': (C_ESB, '-', 1.6, 'active learning + ESB prior')}
    for j, (pool, title) in enumerate([('P1 LiTraj', 'LiTraj: 372 fast of 1,681 hops'), ('P2f UMA-final Li', 'UMA held-out Li: 67 fast of 472')]):
        ax = fig.add_subplot(G[j]); D = C[C.pool == pool]
        for strat, (c, ls, lw, lab) in style.items():
            d = D[D.strategy == strat]
            if not len(d): continue
            if strat.startswith('active'):
                g = d.groupby('n').found; med, lo, hi = g.median(), g.min(), g.max()
                ax.fill_between(med.index, 100*lo, 100*hi, color=c, alpha=0.18, lw=0); ax.plot(med.index, 100*med, color=c, ls=ls, lw=lw, label=lab)
            else:
                ax.plot(d.n, 100*d.found, color=c, ls=ls, lw=lw, label=lab)
        ax.axhline(90, color=INK2, lw=0.5, ls=(0, (1, 2))); ax.set_ylim(0, 102); ax.set_xlim(0, D.n.max())
        ax.set_xlabel('NEB calculations'); tidy(ax, 'both')
        if j == 0: ax.set_ylabel('fast paths (< 0.3 eV) found (%)')
        ax.set_title(title, fontsize=7.2, pad=2); letter(ax, 'ab'[j], x=-0.2)
        if j == 0: fig.legend(*ax.get_legend_handles_labels(), loc='lower center', bbox_to_anchor=(0.36, 0.0), ncol=3, frameon=False, fontsize=5.8, columnspacing=0.8, handlelength=1.8)
    # (c) static screening on the held-out split, mean over the four ions
    d = BPP.load(); N = {'curves': {}}; fin = d[d.split == 'final']
    ax = fig.add_subplot(G[2]); fr = np.linspace(0, 1, 51); acc = {k: [] for k in ('C2', 'dd_lin', 'hop')}
    for ion in IONS:
        g = fin[fin.ion == ion].dropna(subset=[BPP.C2, 'dd_lin']); low = (g.E_KRA < BPP.THR[ion]).to_numpy()
        for k, col in [('C2', BPP.C2), ('dd_lin', 'dd_lin'), ('hop', 'hop_A')]:
            o = np.argsort(g[col].to_numpy()); found = np.cumsum(low[o])/low.sum(); acc[k].append(np.interp(fr*len(g), np.arange(1, len(g) + 1), found, left=0))
    ax.plot(fr*100, fr*100, color=C_GREY, lw=0.9, ls=(0, (3, 3)))
    for k, c, lab in [('hop', C_HOP, 'hop length'), ('dd_lin', C_DD, 'Δd, straight path'), ('C2', C_ESB, 'ESB')]:
        ax.plot(fr*100, 100*np.mean(acc[k], 0), color=c, lw=1.4, label=lab)
    i50 = 25; vals = {k: float(100*np.mean(acc[k], 0)[i50]) for k in acc}
    ax.set_xlim(0, 100); ax.set_ylim(0, 102); tidy(ax, 'both'); ax.set_xlabel('NEB budget (% of paths, ranked)')
    ax.set_ylabel('low-barrier paths found (%)'); ax.legend(loc='lower right', frameon=False, fontsize=5.8)
    ax.set_title('static ranking, UMA held-out (4-ion mean)', fontsize=7.2, pad=2); letter(ax, 'c', x=-0.2)
    fig.savefig(OUT/'fig5.png', dpi=300); plt.close(fig)
    return {'top half found (mean of ions)': vals}


# ----------------------------------------------------------------------------------------------------- Figure 6
SERIES = {'20': 'argyrodite Li$_{6+x}$PS$_5$X', '10': 'Li$_4$SnS$_4$', '17': 'LAGP NASICON', '5': 'Li–Zn–P–S', '64': 'LLTO perovskite',
          '12': 'Li$_2$MgCl$_4$', '15': 'Nb/Y garnet', '138': 'LiTi$_{2−x}$Sn$_x$(PO$_4$)$_3$'}


def fig6():
    s49 = J('delta49/results_49b_series.json'); dp = J('coop36/doping_premise.json')
    b = pd.read_csv(EXP/'dope37/real_b.csv'); nser = b.groupby(b.group.astype(str)).size()
    order = sorted(SERIES, key=lambda k: -nser[k])
    fig = plt.figure(figsize=(7.2, 2.7))
    G = gs.GridSpec(1, 2, width_ratios=[1.1, 1], wspace=0.42, left=0.2, right=0.985, top=0.88, bottom=0.3)
    ax = fig.add_subplot(G[0])
    for i, k in enumerate(order):
        yy = len(order) - 1 - i
        for off, src, c, lab in [(0.22, s49['-ESB_3D'], C_ESB, 'ESB'), (0.0, s49['-DD'], C_DD, 'Δd$_{3D}$'), (-0.22, dp['-E_3D'], C_BV, 'BVSE E$_{3D}$')]:
            ax.plot(src['per series rho'][k], yy + off, 'o', ms=3.6, color=c, label=lab if i == 0 else None, zorder=3)
    ax.axvline(0, color=INK2, lw=0.6, ls=(0, (3, 3))); ax.set_xlim(-1.1, 1.1)
    ax.set_yticks(range(len(order)), [f'{SERIES[k]} ({nser[k]})' for k in order][::-1]); tidy(ax)
    ax.set_xlabel('Spearman ρ with log σ(RT) within the series')
    mE, mD, mB = s49['-ESB_3D']['mean rho'], s49['-DD']['mean rho'], dp['-E_3D']['mean rho']
    ax.set_title(f'eight doping series: mean ρ ESB {mE:.2f}, Δd {mD:.2f}, BVSE {mB:.2f}'.replace('-', '−'), fontsize=7.2, pad=2)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.2), frameon=False, fontsize=5.8, ncol=3, columnspacing=0.8, handletextpad=0.1); letter(ax, 'a', fx=0.01)
    # (b) cross-family: Li-Li clashes in ordered approximants
    ax = fig.add_subplot(G[1])
    M = pd.DataFrame(J('usm_md34/manifest.json')).merge(pd.read_csv(EXP/'audit_lili.csv')[['mid', 'min_LiLi']], on='mid', how='left')
    M['ESB'] = pd.to_numeric(M.ESB_3D, errors='coerce'); M['clash'] = (M.min_LiLi < 2.0).astype(float); e = M[np.isfinite(M.ESB)]
    for cl, c, lab in [(0, C_ESB, 'no Li–Li clash'), (1, C_DD, 'Li–Li < 2 Å')]:
        x = e[e.clash == cl]; ax.scatter(x.ESB, x.logsig, s=9, color=c, alpha=0.75, edgecolors='white', lw=0.3, label=f'{lab} (n = {len(x)})', zorder=3)
    r_all = spearmanr(-e.ESB, e.logsig).statistic; r_flag = spearmanr(M.clash, M.logsig).statistic
    r_nc = spearmanr(-e[e.clash == 0].ESB, e[e.clash == 0].logsig).statistic
    ax.text(0.98, 0.03, f'ρ(−ESB, log σ): all {r_all:.2f}, clash-free {r_nc:.2f}\nρ(clash flag, log σ) = {r_flag:.2f}', transform=ax.transAxes,
            ha='right', va='bottom', fontsize=5.9, color=INK)
    ax.set_xlabel('structure-level ESB, ΔE$_{ES,3D}$'); ax.set_ylabel('log$_{10}$ σ(RT) (S cm$^{-1}$)'); tidy(ax, 'both')
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False, fontsize=5.8, columnspacing=0.8); ax.set_title('across families the signal is a disorder artefact', fontsize=7.2, pad=2)
    letter(ax, 'b', x=-0.2)
    fig.savefig(OUT/'fig6.png', dpi=300); plt.close(fig)
    return {'rho_all': r_all, 'rho_flag': r_flag, 'rho_noclash': r_nc, 'n': len(M), 'n_esb': len(e), 'n_clash': int(M.clash.sum()), 'n_nc': int((e.clash == 0).sum())}


def all_figs():
    out = {'fig1': fig1(), 'fig2': fig2()}; fig3(); fig4(); out['fig5'] = fig5(); out['fig6'] = fig6()
    return out


if __name__ == '__main__':
    print(json.dumps(all_figs(), indent=1, default=float))
