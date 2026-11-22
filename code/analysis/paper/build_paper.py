"""Build the paper-style PDF (version 4: rounds 13-51; v4 additions in v4_parts.py). All numbers are read from the result files.
Version 4.3 (2026-11-18) applies v43_parts.py (corrections, grid disclosure, references, declarations) after v42_parts.py; version 4.2 is kept as build_paper_v42.py / paper_v42.pdf.
Version 4.2 (2026-11-18) applies v42_parts.py (data volume and provenance) after v41_parts.py on top of v4_parts.py; version 4.1 is kept as build_paper_v41.py / paper_v41.pdf, version 4 as build_paper_v4.py / paper_v4.pdf, version 3 as build_paper_v3.py / paper_v3.pdf.
Version 1 (rounds 13-17) is kept as build_paper_v1_rounds13-17.py / paper_v1_rounds13-17.pdf.

Run (project root): experiments/feature_venv/bin/python -W ignore reports/paper_c2/build_paper.py
Then: Chrome headless prints reports/paper_c2/paper.html -> paper.pdf (see main()).
"""
import json
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(Path(__file__).resolve().parent))
OUT = ROOT/'reports/paper_c2'
EXP = ROOT/'experiments'
IONS = ['Li', 'Na', 'K', 'Mg']
THR = {'Li': 0.5, 'Na': 0.5, 'K': 0.5, 'Mg': 1.5}
C2 = 'C2_r1.5_deq_l0.1'
# categorical slots in fixed order (dataviz reference palette, light mode)
COL = {'C2': '#2a78d6', 'dd_neb': '#eb6834', 'dd_lin': '#1baf7a', 'dd_free': '#eda100', 'hop': '#e87ba4'}
INK, INK2, GRID = '#0b0b0b', '#52514e', '#e4e3df'
rng = np.random.default_rng(61130)

plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'], 'font.size': 8.5,
                     'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.6,
                     'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'legend.frameon': False})


def auc(low, s):
    return 50*(average_precision_score(low, s) + average_precision_score(1-low, -s))


def resid(v, *zs):
    rv = rankdata(v); X = np.column_stack([np.ones(len(rv))] + [rankdata(z) for z in zs])
    return rv - X @ np.linalg.lstsq(X, rv, rcond=None)[0]


def boot_diff(g, a, b, y, low, grp, nb=2000):
    ug = np.unique(grp); idx = {u: np.where(grp == u)[0] for u in ug}; dr, da = [], []
    for _ in range(nb):
        t = np.concatenate([idx[u] for u in rng.choice(ug, len(ug))])
        if not 0 < low[t].sum() < len(t): continue
        dr.append(spearmanr(g[a].to_numpy()[t], y[t]).statistic - spearmanr(g[b].to_numpy()[t], y[t]).statistic)
        da.append(auc(low[t], -g[a].to_numpy()[t]) - auc(low[t], -g[b].to_numpy()[t]))
    return np.quantile(dr, [.025, .975]), np.quantile(da, [.025, .975])


def f1(x): return f'{x:.1f}'
def f2(x): return f'{x:.2f}'
def ci(lo, hi): return '<span class="nw">' + f'[{lo:.2f}, {hi:.2f}]'.replace('-', '−') + '</span>'
def sgn(x, fmt='+.2f'): return format(x, fmt).replace('-', '−')


def load():
    d = pd.read_csv(EXP/'surrogate15/analysis_table.csv', dtype={'icsd': str})
    P = pd.read_csv(EXP/'transfer_desc/paths.csv', dtype={'icsd': str})[['icsd', 'path', 'ion', 'hop_A']]
    d = d.drop(columns=[c for c in ['hop_A'] if c in d]).merge(P, on=['icsd', 'path', 'ion'])
    V = pd.read_csv(EXP/'coulomb14/validation_pairs.csv', dtype={'icsd': str})[['icsd', 'path', 'ion', 'S1_dd']]
    return d.merge(V, on=['icsd', 'path', 'ion'], how='left')


def numbers(d):
    N = {}
    fin, disc = d[d.split == 'final'], d[d.S1_dd.notna()]
    rows = []
    for ion in IONS:
        g = fin[fin.ion == ion].dropna(subset=[C2, 'dd_lin']).reset_index(drop=True); y = g.E_KRA.to_numpy(); low = (y < THR[ion]).astype(int)
        (rl, rh), (al, ah) = boot_diff(g, C2, 'dd_lin', y, low, g.icsd.to_numpy())
        h = disc[disc.ion == ion].dropna(subset=[C2, 'S1_dd']).reset_index(drop=True); yh = h.E_KRA.to_numpy(); lowh = (yh < THR[ion]).astype(int)
        (rl2, rh2), (al2, ah2) = boot_diff(h, C2, 'S1_dd', yh, lowh, h.icsd.to_numpy())
        rows.append({'ion': ion, 'fin_n': len(g), 'fin_s': g.icsd.nunique(),
                     'fin_rho_c2': spearmanr(g[C2], y).statistic, 'fin_rho_dl': spearmanr(g.dd_lin, y).statistic, 'fin_rho_ci': (rl, rh),
                     'fin_auc_c2': auc(low, -g[C2]), 'fin_auc_dl': auc(low, -g.dd_lin), 'fin_auc_hop': auc(low, -g.hop_A), 'fin_auc_ci': (al, ah),
                     'disc_n': len(h), 'disc_s': h.icsd.nunique(),
                     'disc_rho_c2': spearmanr(h[C2], yh).statistic, 'disc_rho_dd': spearmanr(h.S1_dd, yh).statistic, 'disc_rho_ci': (rl2, rh2),
                     'disc_auc_c2': auc(lowh, -h[C2]), 'disc_auc_dd': auc(lowh, -h.S1_dd), 'disc_auc_ci': (al2, ah2)})
    N['pp'] = pd.DataFrame(rows)
    N['s15'] = pd.read_csv(EXP/'surrogate15/final_results.csv')
    N['s15sum'] = json.loads((EXP/'surrogate15/summary.json').read_text())
    c = pd.read_csv(EXP/'coulomb14/results.csv'); N['c14'] = c[c.set == 'confirmation']
    N['c14sum'] = json.loads((EXP/'coulomb14/summary.json').read_text())
    N['ddf'] = json.loads((EXP/'dd_free14/summary.json').read_text())
    N['e2'] = pd.read_csv(EXP/'transfer_desc/E2_residual_screen.csv')
    N['a17'] = json.loads((EXP/'paper_checks17/17a_summary.json').read_text()); N['a17ion'] = pd.read_csv(EXP/'paper_checks17/17a_per_ion.csv')
    N['ts'] = pd.read_csv(EXP/'paper_checks17/17b_ts_location.csv')
    sd = pd.read_csv(EXP/'paper_checks17/17c_single_descriptors.csv'); piv = sd.pivot(index='descriptor', columns='ion', values='AUC')
    piv['mean'] = piv.mean(1); N['rank'] = piv.sort_values('mean', ascending=False)
    N['kahle'] = json.loads((EXP/'kahle_c2/summary.json').read_text()); N['kres'] = pd.read_csv(EXP/'kahle_c2/results.csv')
    # screening curves on the final split
    curves = {}
    for ion in IONS:
        g = fin[fin.ion == ion].dropna(subset=[C2, 'dd_lin']); low = (g.E_KRA < THR[ion]).to_numpy(); fr = np.linspace(0, 1, 51); cc = {}
        for k, col in [('C2', C2), ('dd_lin', 'dd_lin'), ('hop', 'hop_A')]:
            o = np.argsort(g[col].to_numpy()); found = np.cumsum(low[o])/low.sum()
            cc[k] = np.interp(fr*len(g), np.arange(1, len(g)+1), found, left=0)
        curves[ion] = (fr, cc)
    N['curves'] = curves
    # round 18: Δd at the ESB TS and the combination
    N['c18'] = pd.read_csv(EXP/'combo18/final_results.csv').set_index('ion')
    N['c18d'] = pd.read_csv(EXP/'combo18/discovery_descriptive.csv').set_index('ion')
    N['c18s'] = json.loads((EXP/'combo18/summary.json').read_text())
    # round 19: ablation and sensitivity
    ab = pd.read_csv(EXP/'esb_ablation/ablation_results.csv'); N['abl'] = ab.groupby('set').mean(numeric_only=True)
    sens = pd.read_csv(EXP/'esb_ablation/sensitivity_final.csv'); sp = sens[sens.lam > 0]
    N['sens'] = {r: (sp[sp.ref == r].mean_rho_final.min(), sp[sp.ref == r].mean_rho_final.max()) for r in ['deq', 'radii']}
    # round 20: LiTraj independent DFT test
    N['l20'] = pd.read_csv(EXP/'litraj20/results.csv').set_index('descriptor')
    N['l20s'] = json.loads((EXP/'litraj20/summary.json').read_text())
    sub = pd.read_csv(EXP/'litraj20/subgroups.csv'); N['l20chem'] = sub[sub.by == 'chem'].set_index('level')
    lt = pd.read_csv(EXP/'litraj20/analysis_table.csv'); lt['r'] = lt.ESB.rank(pct=True); rej = lt.dd_NEB > 0.65
    N['dis'] = {'n_rej': int(rej.sum()), 'rej_low': float((lt[rej].em_dft < 0.5).mean()),
                'n_miss': int((rej & (lt.r <= 0.3)).sum()), 'miss_low': float((lt[rej & (lt.r <= 0.3)].em_dft < 0.5).mean()),
                'miss_med': float(lt[rej & (lt.r <= 0.3)].em_dft.median()),
                'n_both': int((~rej & (lt.r <= 0.3)).sum()), 'both_low': float((lt[~rej & (lt.r <= 0.3)].em_dft < 0.5).mean()),
                'base': float((lt.em_dft < 0.5).mean()), 'n': len(lt), 'oxide_share': float((lt.chem == 'oxide').mean())}
    inner = lt[(lt.ts_image > 0) & (lt.ts_image < lt.n_images - 1)].reset_index(drop=True); y = inner.em_dft.to_numpy()
    g = inner.material_id.to_numpy(); ug = np.unique(g); gi = {u: np.where(g == u)[0] for u in ug}; r2 = np.random.default_rng(61160); dv = []
    for _ in range(2000):
        tt = np.concatenate([gi[u] for u in r2.choice(ug, len(ug))])
        dv.append(spearmanr(inner.ESB.to_numpy()[tt], y[tt]).statistic - spearmanr(inner.dd_NEB.to_numpy()[tt], y[tt]).statistic)
    N['inner'] = {'n': len(inner), 'n_end': len(lt) - len(inner), 'esb': spearmanr(inner.ESB, y).statistic, 'dd': spearmanr(inner.dd_NEB, y).statistic,
                  'ci': tuple(np.quantile(dv, [.025, .975]))}
    # round 21: BVEL13k screen
    from src.screen21_eval import load as s21load
    d21 = s21load(); ok = d21[d21.C2_3D.notna()]
    def sp21(a, b):
        x = ok[[a, b]].dropna(); return spearmanr(x[a], x[b]).statistic, len(x)
    D21 = pd.DataFrame([json.loads(p.read_text()) for p in (EXP/'screen21/dd').glob('*.json')])
    N['s21'] = {'pool_all': len(pd.read_csv(EXP/'screen21/pool_all.csv')), 'pool': len(d21), 'finite': len(ok),
                'n_dd': len(D21), 'dd_gt': int((D21.dd_3D > 0.65).sum()), 'dd_med': float(D21.dd_3D.median()),
                'bv_esb': sp21('C2_3D', 'BVSE_E3D'), 'bv_hop': sp21('hop_3D', 'BVSE_E3D'),
                'dft_esb': sp21('C2_3D', 'dft_min_Em'), 'dft_hop': sp21('hop_3D', 'dft_min_Em'), 'dft_ec': sp21('Ec_3D', 'dft_min_Em')}
    N['s21g'] = pd.read_csv(EXP/'screen21/group_summary.csv')
    N['s21c'] = pd.read_csv(EXP/'screen21/candidates_dd_missed.csv').set_index('material_id')
    N['s21k'] = pd.read_csv(EXP/'screen21/known_conductors_check.csv').groupby('known').esb_rank.min()
    # round 22: literature DFT-NEB set across ions (composition-cluster bootstrap, deviation D1)
    r22 = pd.read_csv(EXP/'em22/results_bycomp.csv'); N['em22'] = r22[r22.subset == 'all'].set_index('descriptor')
    N['em22m'] = r22[r22.subset == 'matched'].set_index('descriptor')
    N['em22s'] = json.loads((EXP/'em22/summary_bycomp.json').read_text())
    N['em22sub'] = pd.read_csv(EXP/'em22/subsets_bycomp.csv').set_index('subset')
    N['em22x'] = pd.read_csv(EXP/'em22/exploratory_other_ions_bycomp.csv').set_index('ion')
    # round 23: neighbour-truncation ladder
    N['n23'] = pd.read_csv(EXP/'neighbour23/ladder_results.csv'); N['n23s'] = json.loads((EXP/'neighbour23/summary.json').read_text())
    # round 24: controlled comparison of the accumulation with Δd
    N['a24'] = pd.read_csv(EXP/'accumulation24/ladder_rho.csv'); N['a24s'] = pd.read_csv(EXP/'accumulation24/steps.csv')
    # round 25: parts x path, subgroups, parameter tuning
    for k, f in [('c25p', 'parts_by_path'), ('c25g', 'subgroups'), ('c25o', 'optimisation'), ('c25t', 'transfer'), ('c25l', 'landscape')]:
        N[k] = pd.read_csv(EXP/f'components25/{f}.csv')
    return N


def fig_auc(N):
    pp, s15 = N['pp'], N['s15'].set_index('ion')
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.75), sharey=True)
    x = np.arange(len(IONS))
    series_a = [('ΔE$_{ES}$ (NEB-free)', 'C2', [s15.loc[i, 'AUC_C2'] for i in IONS]),
                ('Δd, straight path (NEB-free)', 'dd_lin', [s15.loc[i, 'AUC_dd_lin'] for i in IONS]),
                ("Δd, authors' screening code (NEB-free)", 'dd_free', [s15.loc[i, 'AUC_dd_free'] for i in IONS])]
    series_b = [('ΔE$_{ES}$ (NEB-free)', 'C2', pp.disc_auc_c2.tolist()), ('Δd at NEB transition state (authors)', 'dd_neb', pp.disc_auc_dd.tolist())]
    for ax, series, title in [(axes[0], series_a, '(a) Held-out test split, NEB-free baselines'), (axes[1], series_b, '(b) Discovery subset, NEB-based Δd')]:
        w = 0.8/len(series)
        for k, (lab, key, vals) in enumerate(series):
            ax.bar(x - 0.4 + w*(k + 0.5), vals, width=w*0.88, color=COL[key], label=lab, zorder=3)
        ax.axhline(50, color=INK2, lw=0.6, ls=(0, (3, 3)), zorder=2)
        ax.set_xticks(x, IONS); ax.set_ylim(40, 92); ax.set_title(title, fontsize=8.5, color=INK, loc='left')
        ax.yaxis.grid(True, color=GRID, lw=0.6, zorder=0)
        ax.legend(fontsize=6.8, loc='upper left', bbox_to_anchor=(0, -0.12), ncol=1)
    axes[0].set_ylabel('Macro-averaged AUC-PR')
    fig.tight_layout(); fig.savefig(OUT/'fig1_auc.png', dpi=300); plt.close(fig)


def fig_struct():
    t = pd.read_csv(EXP/'paper_checks17/17a_table.csv', dtype={'icsd': str})
    fig, axes = plt.subplots(2, 4, figsize=(7.0, 3.3))
    for j, ion in enumerate(IONS):
        g = t[t.ion == ion]
        for i, (col, key, lab) in enumerate([('C2_3D', 'C2', 'ΔE$_{ES,3D}$'), ('dd3D_author', 'dd_neb', 'Δd$_{3D}$ (authors)')]):
            ax = axes[i, j]
            ax.scatter(g[col], g.E3D, s=14, color=COL[key], edgecolor='white', linewidth=0.6, zorder=3)
            r = spearmanr(g[col], g.E3D).statistic
            ax.set_title(f'{ion} (n = {len(g)}), ρ = {r:.2f}'.replace('-', '−'), fontsize=7.5, loc='left', color=INK)
            ax.grid(True, color=GRID, lw=0.5, zorder=0); ax.tick_params(labelsize=6.5)
            if j == 0: ax.set_ylabel('3D barrier (eV)', fontsize=7.5)
            if i == 1 or True: ax.set_xlabel(lab, fontsize=7.5)
    fig.tight_layout(); fig.savefig(OUT/'fig2_structure.png', dpi=300); plt.close(fig)


def fig_screen(N):
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 2.1), sharey=True)
    for ax, ion in zip(axes, IONS):
        fr, cc = N['curves'][ion]
        ax.plot(fr*100, fr*100, color=INK2, lw=0.8, ls=(0, (3, 3)), label='random')
        for k, lab in [('hop', 'hop length'), ('dd_lin', 'Δd (straight path)'), ('C2', 'ΔE$_{ES}$ (ESB)')]:
            ax.plot(fr*100, cc[k]*100, color=COL[k], lw=1.6, label=lab)
        ax.set_title(ion, fontsize=8.5, loc='left'); ax.set_xlabel('NEB budget (% of paths)', fontsize=7.5)
        ax.grid(True, color=GRID, lw=0.5); ax.set_xlim(0, 100); ax.set_ylim(0, 102); ax.tick_params(labelsize=6.5)
    axes[0].set_ylabel('Low-barrier paths found (%)', fontsize=7.5); axes[-1].legend(fontsize=6.5, loc='lower right')
    fig.tight_layout(); fig.savefig(OUT/'fig3_screening.png', dpi=300); plt.close(fig)


def fig_kahle():
    t = pd.read_csv(EXP/'kahle_c2/analysis_table.csv')
    raw = {}
    for p in (EXP/'kahle_c2/desc').glob('*.json'):
        r = json.loads(p.read_text()); raw[r['name']] = r
    fig, axes = plt.subplots(1, 2, figsize=(5.6, 2.4), sharey=True)
    for ax, (col, key, lab) in zip(axes, [('C2_3D', 'C2', 'ΔE$_{ES,3D}$'), ('dd_3D', 'dd_neb', "Δd$_{3D}$ (authors' code)")]):
        capped = t.name.map(lambda n: raw.get(n, {}).get(col) is None or (isinstance(raw[n].get(col), float) and np.isnan(raw[n].get(col)))).to_numpy()
        ax.scatter(t[col][~capped], t.logD[~capped], s=14, color=COL[key], edgecolor='white', linewidth=0.6, zorder=3, label='percolating')
        ax.scatter(t[col][capped], t.logD[capped], s=14, facecolor='none', edgecolor=COL[key], linewidth=0.9, zorder=3, label='no 3D network within cutoff')
        ax.set_title(f'ρ = {spearmanr(t[col], t.logD).statistic:+.2f} (n = {len(t)})'.replace('-', '−'), fontsize=7.5, loc='left')
        ax.set_xlabel(lab, fontsize=7.5); ax.grid(True, color=GRID, lw=0.5, zorder=0); ax.tick_params(labelsize=6.5)
    axes[0].set_ylabel('log$_{10}$ D$_{Li}$(1000 K) / cm$^2$ s$^{-1}$', fontsize=7.5)
    axes[1].legend(fontsize=6.5, loc='upper center', bbox_to_anchor=(-0.05, -0.2), ncol=2)
    fig.tight_layout(); fig.savefig(OUT/'fig_kahle.png', dpi=300); plt.close(fig)


LADDER_K = ['1', '2', '3', '4', '6', 'all']


def fig_ladder(N):
    R = N['n23']
    panels = [(R[(R.set == 'UMA final (held-out)') & (R.ion == i)].iloc[0], f'UMA held-out, {i}', 'Δd$_{lin}$') for i in IONS] + \
             [(R[R.set == 'LiTraj (DFT)'].iloc[0], 'LiTraj DFT, Li', 'Δd at DFT-NEB TS')]
    fig, axes = plt.subplots(1, 5, figsize=(7.0, 2.25), sharey=True)
    x = np.arange(len(LADDER_K))
    for ax, (r, title, blab) in zip(axes, panels):
        ax.axhline(r.rho_baseline, color=INK2, lw=0.9, ls=(0, (1.5, 1.5)), zorder=2, label=f'Δd baseline')
        ax.plot(x, [r[f'full_k{k}'] for k in LADDER_K], color=COL['C2'], lw=1.6, marker='o', ms=3.6, zorder=4, label='full ESB')
        ax.plot(x, [r[f'steric_k{k}'] for k in LADDER_K], color=COL['C2'], lw=1.3, ls=(0, (4, 2)), marker='s', ms=3.2, mfc='white', zorder=3,
                label='steric term only')
        ax.set_title(f'{title} (n = {int(r.n)})', fontsize=7.2, loc='left', color=INK)
        ax.set_xticks(x, LADDER_K); ax.tick_params(labelsize=6.5); ax.grid(True, axis='y', color=GRID, lw=0.5, zorder=0)
        ax.set_xlabel('k nearest atoms per element', fontsize=6.8)
    axes[0].set_ylabel('Spearman ρ with barrier', fontsize=7.5); axes[0].set_ylim(0.40, 0.84)
    axes[-1].legend(fontsize=6.3, loc='upper right')
    fig.tight_layout(); fig.savefig(OUT/'fig_ladder.png', dpi=300); plt.close(fig)


L20_LAB = {'ESB (NEB-free)': 'ΔE$_{ES}$ (ESB)', 'combo (NEB-free)': 'ESB + Δd combination', 'Δd@ESB-TS (NEB-free)': 'Δd at ESB TS',
           'Δd at DFT-NEB TS': 'Δd at DFT-NEB TS', 'BVSE-NEB barrier': 'BVSE-NEB barrier', 'hop length': 'hop length',
           'ESB steric only': 'ESB, steric term only', 'ESB electrostatic only': 'ESB, electrostatic term only'}
NEEDS_NEB = {'Δd at DFT-NEB TS', 'BVSE-NEB barrier'}


def fig_litraj(N):
    R = N['l20'].sort_values('rho'); dis = N['dis']
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 2.75), gridspec_kw={'width_ratios': [1.35, 1]})
    for i, (name, r) in enumerate(R.iterrows()):
        c = COL['dd_neb'] if name in NEEDS_NEB else COL['C2']
        a1.errorbar(r.rho, i, xerr=[[r.rho - r.lo95], [r.hi95 - r.rho]], fmt='o', ms=5, color=c, ecolor=c, elinewidth=1.3, capsize=0, zorder=3)
    a1.set_yticks(range(len(R)), [L20_LAB[n] for n in R.index]); a1.tick_params(labelsize=6.8)
    a1.set_xlabel('Spearman ρ with DFT-NEB barrier (95% CI)', fontsize=7.5); a1.grid(True, axis='x', color=GRID, lw=0.5, zorder=0)
    a1.set_title(f'(a) LiTraj, {dis["n"]:,} Li hops', fontsize=8.5, loc='left')
    a1.plot([], [], 'o', color=COL['C2'], label='NEB-free'); a1.plot([], [], 'o', color=COL['dd_neb'], label='requires an NEB')
    a1.legend(fontsize=6.6, loc='lower right')
    groups = [('all\nhops', dis['n'], dis['base']), ('rejected\nby Δd', dis['n_rej'], dis['rej_low']),
              ('rejected\nby Δd,\nESB top 30%', dis['n_miss'], dis['miss_low']), ('kept\nby Δd,\nESB top 30%', dis['n_both'], dis['both_low'])]
    for j, (lab, n, s) in enumerate(groups):
        a2.bar(j, s*100, width=0.62, color=COL['C2'] if j == 2 else '#b9b7b0', zorder=3)
        a2.text(j, s*100 + 2, f'{s*100:.0f}%\nn = {n:,}', ha='center', va='bottom', fontsize=6.4, color=INK)
    a2.set_xticks(range(len(groups)), [g[0] for g in groups]); a2.tick_params(axis='x', labelsize=6.2); a2.tick_params(axis='y', labelsize=6.5)
    a2.set_ylim(0, 100); a2.set_ylabel('Hops with DFT barrier < 0.5 eV (%)', fontsize=7.2); a2.grid(True, axis='y', color=GRID, lw=0.5, zorder=0)
    a2.set_title('(b) Hops a Δd > 0.65 Å filter rejects (post hoc)', fontsize=8.0, loc='left')
    fig.tight_layout(); fig.savefig(OUT/'fig_litraj.png', dpi=300); plt.close(fig)


def fig_schematic():
    from matplotlib.patches import Circle
    GREY = '#b9b7b0'
    panels = [('(a) One contact', [(90, 0.70, 'anion'), (0, 1.22, 'anion'), (180, 1.22, 'anion'), (270, 1.22, 'anion')],
               r'$\Delta d = c_1 = 0.30$ Å' + '\n' + r'$\Sigma c^2 = 0.09$,  $E_{el}$ low'),
              ('(b) Two contacts', [(90, 0.70, 'anion'), (270, 0.75, 'anion'), (0, 1.22, 'anion'), (180, 1.22, 'anion')],
               r'$\Delta d = 0.30$ Å (same as a)' + '\n' + r'$\Sigma c^2 = 0.15$ (larger)'),
              ('(c) One contact, charged neighbour', [(90, 0.70, 'cation'), (0, 1.22, 'anion'), (180, 1.22, 'anion'), (270, 1.22, 'anion')],
               r'$\Delta d$ and $\Sigma c^2$ as in (a)' + '\n' + r'$E_{el}$ larger')]
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.75))
    for ax, (title, nbrs, txt) in zip(axes, panels):
        ax.add_patch(Circle((0, 0), 1.0, fill=False, ls=(0, (3, 2)), lw=0.9, ec=INK2))
        ax.add_patch(Circle((0, 0), 0.17, color=COL['C2'], zorder=4))
        ax.text(0, -0.36, 'mobile ion', ha='center', va='top', fontsize=6.2, color=INK2)
        k = 0
        for ang, r, kind in nbrs:
            x, y = r*np.cos(np.radians(ang)), r*np.sin(np.radians(ang)); contracted = r < 1.0
            fc = COL['dd_neb'] if kind == 'cation' else ('#52514e' if contracted else GREY)
            ax.add_patch(Circle((x, y), 0.2, color=fc, zorder=3))
            if kind == 'cation': ax.text(x, y, '4+', ha='center', va='center', fontsize=6.0, color='white', zorder=5)
            if contracted:
                k += 1; ax.text(x + 0.28, y, f'$c_{k}$', ha='left', va='center', fontsize=7.5, color=INK)
        ax.set_xlim(-1.55, 1.55); ax.set_ylim(-1.55, 1.55); ax.set_aspect('equal'); ax.axis('off')
        ax.set_title(title, fontsize=7.8, loc='left', color=INK)
        ax.text(0, -1.75, txt, ha='center', va='top', fontsize=7.0, color=INK)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.88, bottom=0.25, wspace=0.08)
    fig.savefig(OUT/'fig_schematic.png', dpi=300); plt.close(fig)


def fig_independent(N):
    import matplotlib.gridspec as gs
    R = N['l20'].sort_values('rho'); dis = N['dis']; e22 = N['em22']
    fig = plt.figure(figsize=(7.2, 3.0)); g = gs.GridSpec(1, 3, width_ratios=[1.45, 0.9, 1.0], wspace=0.55)
    a1, a2, a3 = fig.add_subplot(g[0]), fig.add_subplot(g[1]), fig.add_subplot(g[2])
    for i, (name, r) in enumerate(R.iterrows()):
        c = COL['dd_neb'] if name in NEEDS_NEB else COL['C2']
        a1.errorbar(r.rho, i, xerr=[[r.rho - r.lo95], [r.hi95 - r.rho]], fmt='o', ms=4.5, color=c, ecolor=c, elinewidth=1.2, capsize=0, zorder=3)
    a1.set_yticks(range(len(R)), [L20_LAB[n] for n in R.index]); a1.tick_params(labelsize=6.2)
    a1.set_xlabel('Spearman ρ (95% CI)', fontsize=7.0); a1.grid(True, axis='x', color=GRID, lw=0.5, zorder=0)
    a1.set_title(f'(a) LiTraj, {dis["n"]:,} Li hops', fontsize=8.0, loc='left')
    a1.plot([], [], 'o', color=COL['C2'], label='NEB-free'); a1.plot([], [], 'o', color=COL['dd_neb'], label='requires an NEB')
    a1.legend(fontsize=6.0, loc='lower right')
    rows = ['Li', 'Na', 'K', 'Mg', 'pooled']
    for j, ion in enumerate(rows):
        for off, desc, col, lab in [(0.15, 'ESB', COL['C2'], 'ΔE$_{ES}$'), (-0.15, 'dd_author', COL['dd_free'], "Δd, authors' screening code")]:
            r = e22.loc[desc]
            v, lo, hi = (r.pooled_within_ion_rho, r.lo95, r.hi95) if ion == 'pooled' else (r[f'rho_{ion}'], r[f'lo95_{ion}'], r[f'hi95_{ion}'])
            a2.errorbar(v, len(rows) - 1 - j + off, xerr=[[v - lo], [hi - v]], fmt='o', ms=4.0, color=col, ecolor=col, elinewidth=1.1, capsize=0, zorder=3,
                        label=lab if j == 0 else None)
    a2.axvline(0, color=INK2, lw=0.6, ls=(0, (3, 3)))
    a2.set_yticks(range(len(rows)), list(reversed([r if r == 'pooled' else f'{r}' for r in rows]))); a2.tick_params(labelsize=6.5)
    a2.set_xlabel('Spearman ρ (95% CI)', fontsize=7.0); a2.grid(True, axis='x', color=GRID, lw=0.5, zorder=0)
    a2.set_title('(b) Literature, 4 ions', fontsize=8.0, loc='left'); a2.legend(fontsize=5.8, loc='lower center', bbox_to_anchor=(0.5, -0.42))
    groups = [('all\nhops', dis['n'], dis['base']), ('rejected\nby Δd', dis['n_rej'], dis['rej_low']),
              ('rejected\nby Δd,\nESB top\n30%', dis['n_miss'], dis['miss_low']), ('kept\nby Δd,\nESB top\n30%', dis['n_both'], dis['both_low'])]
    for j, (lab, n, s) in enumerate(groups):
        a3.bar(j, s*100, width=0.62, color=COL['C2'] if j == 2 else '#b9b7b0', zorder=3)
        a3.text(j, s*100 + 2, f'{s*100:.0f}%\nn = {n:,}', ha='center', va='bottom', fontsize=5.8, color=INK)
    a3.set_xticks(range(len(groups)), [x[0] for x in groups]); a3.tick_params(axis='x', labelsize=5.8); a3.tick_params(axis='y', labelsize=6.5)
    a3.set_ylim(0, 100); a3.set_xlim(-0.75, 3.6); a3.set_ylabel('DFT barrier < 0.5 eV (%)', fontsize=6.8); a3.grid(True, axis='y', color=GRID, lw=0.5, zorder=0)
    a3.set_title('(c) LiTraj, Δd > 0.65 Å filter', fontsize=8.0, loc='left')
    fig.subplots_adjust(left=0.17, right=0.99, top=0.9, bottom=0.27)
    fig.savefig(OUT/'fig_independent.png', dpi=300); plt.close(fig)


def html(N):
    pp = N['pp'].set_index('ion'); c14 = N['c14']; a = N['a17']; ai = N['a17ion'].set_index('ion'); ts = N['ts']; k = N['kahle']; kr = N['kres'].set_index('descriptor')
    e2 = N['e2']; bv = e2[e2.descriptor == 'BVSE-cation-KRA'].set_index('ion').partial_given_dd
    rk = N['rank']; c2rank = list(rk.index).index(C2) + 1
    s15 = N['s15sum']
    cn = c14[c14.level == 'NEB_free'].set_index('ion'); ct = c14[c14.level == 'NEB_TS'].set_index('ion')
    abl_n = c14[c14.level == 'ablation_nearest_charge'].set_index('ion'); abl_c = c14[c14.level == 'ablation_count_only'].set_index('ion')
    w = a['within_ion_rho']; prim = a['PRIMARY within-ion rho(C2_3D) - rho(dd3D_author)']
    tsm = ts.groupby('ion')[['err_mid', 'err_dd_lin', 'err_C2', 'ts_offaxis']].median()
    kp = k['PRIMARY |rho(C2_3D)| - |rho(dd_3D)|']
    l20, l20s, lch, dis, inner = N['l20'], N['l20s'], N['l20chem'], N['dis'], N['inner']
    c18, c18d, c18s, ab, sens = N['c18'], N['c18d'], N['c18s'], N['abl'], N['sens']
    s21, s21g, s21c, s21k = N['s21'], N['s21g'], N['s21c'], N['s21k']
    e22, e22s, e22sub, e22x, e22m = N['em22'], N['em22s'], N['em22sub'], N['em22x'], N['em22m']
    n23, n23s = N['n23'], N['n23s']

    def tr(cells, head=False):
        tag = 'th' if head else 'td'; return '<tr>' + ''.join(f'<{tag}>{c}</{tag}>' for c in cells) + '</tr>'
    def m(x): return str(x).replace('-', '−')
    def cis(s):
        lo, hi = [float(v) for v in str(s).strip('[]').split(',')]; return ci(lo, hi)
    def pct(x): return f'{100*x:.0f}%'
    # ---- existing tables (rounds 14-17)
    t1 = ''.join(tr([i, f"{int(cn.loc[i,'structures'])} / {int(cn.loc[i,'paths'])}", f"{f2(cn.loc[i,'partial'])} {ci(cn.loc[i,'lo95'], cn.loc[i,'hi95'])}",
                     f"{f1(cn.loc[i,'AUC_dd'])} → {f1(cn.loc[i,'AUC_dd+ec'])}", f"{f2(ct.loc[i,'partial'])} {ci(ct.loc[i,'lo95'], ct.loc[i,'hi95'])}",
                     f"{f1(ct.loc[i,'AUC_dd'])} → {f1(ct.loc[i,'AUC_dd+ec'])}"]) for i in IONS)
    t2 = ''.join(tr([i, f"{int(pp.loc[i,'fin_s'])} / {int(pp.loc[i,'fin_n'])}", f"{f2(pp.loc[i,'fin_rho_c2'])} / {f2(pp.loc[i,'fin_rho_dl'])}", ci(*pp.loc[i,'fin_rho_ci']),
                     f"{f1(pp.loc[i,'fin_auc_c2'])} / {f1(pp.loc[i,'fin_auc_dl'])}", m(f"[{pp.loc[i,'fin_auc_ci'][0]:.1f}, {pp.loc[i,'fin_auc_ci'][1]:.1f}]"), f1(pp.loc[i,'fin_auc_hop'])]) for i in IONS)
    t3 = ''.join(tr([i, f"{int(pp.loc[i,'disc_s'])} / {int(pp.loc[i,'disc_n'])}", f"{f2(pp.loc[i,'disc_rho_c2'])} / {f2(pp.loc[i,'disc_rho_dd'])}", ci(*pp.loc[i,'disc_rho_ci']),
                     f"{f1(pp.loc[i,'disc_auc_c2'])} / {f1(pp.loc[i,'disc_auc_dd'])}", m(f"[{pp.loc[i,'disc_auc_ci'][0]:.1f}, {pp.loc[i,'disc_auc_ci'][1]:.1f}]")]) for i in IONS)
    t_struct = ''.join(tr([i, int(ai.loc[i, 'n']), f2(ai.loc[i, 'rho_C2_3D']), m(f2(ai.loc[i, 'rho_dd3D_author'])), f2(ai.loc[i, 'rho_hop_3D']),
                           f1(ai.loc[i, 'AUC_C2_3D']), f1(ai.loc[i, 'AUC_dd3D_author'])]) for i in IONS)
    t5 = ''.join(tr([i, f2(tsm.loc[i, 'err_C2']), f2(tsm.loc[i, 'err_dd_lin']), f2(tsm.loc[i, 'err_mid']), f2(tsm.loc[i, 'ts_offaxis'])]) for i in IONS)
    nice = {C2: '<b>ΔE<sub>ES</sub> (this work, NEB-free)</b>', 'dd(TS_d),all': 'Δd at NEB TS (authors)', 'dd(TS_d)  - Cation': 'Δd<sub>cation</sub> at NEB TS',
            'BVSE-cation-KRA': 'BVSE cation term (KRA)', 'distance_deviation-TS': 'distance deviation (TS)', 'distance_deviation_cation-TS': 'distance deviation, cation (TS)',
            'perc_channel_expansion': 'channel expansion (NEB)', 'hop_A': 'hop length', 'bottleneck_radius-TS': 'bottleneck radius (TS)', 'BVSE-TS': 'BVSE (TS)'}
    top = rk.head(8)
    t4 = ''.join(tr([nice.get(n, n.replace('_', ' ')), *[f1(top.loc[n, i]) for i in IONS], f1(top.loc[n, 'mean'])]) for n in top.index)
    t_kahle = ''.join(tr([lab, f"{sgn(kr.loc[c,'rho_vs_logD'])} {ci(kr.loc[c,'lo95'], kr.loc[c,'hi95'])}", f1(kr.loc[c, 'macro_AUCPR_median_split'])])
                      for c, lab in [('C2_3D', 'ΔE<sub>ES,3D</sub>'), ('dd_3D', 'Δd<sub>3D</sub> (authors\' code)'), ('hop_3D', 'hop<sub>3D</sub>'), ('Ec_3D', 'E<sub>c,3D</sub>')])
    def names(lst): return ', '.join(lst[:-1]) + ' and ' + lst[-1] if len(lst) > 1 else (lst[0] if lst else 'no ion')
    sig_rho = names([i for i in IONS if pp.loc[i, 'fin_rho_ci'][0] > 0]); sig_auc = names([i for i in IONS if pp.loc[i, 'fin_auc_ci'][0] > 0])
    found = {ion: {kk: np.interp(0.5, N['curves'][ion][0], N['curves'][ion][1][kk]) for kk in ['C2', 'dd_lin', 'hop']} for ion in IONS}
    # ---- round 18 table
    t_c18 = ''.join(tr([i, f"{int(c18.loc[i,'structures'])} / {int(c18.loc[i,'paths'])}", f2(c18.loc[i, 'rho_ESB']), f2(c18.loc[i, 'rho_dd_esbts']), f2(c18.loc[i, 'rho_combo']),
                        cis(c18.loc[i, 'P2_combo_minus_ESB_CI']), f"{f2(c18.loc[i, 'rho_dd_esbts_matched'])} / {f2(c18.loc[i, 'rho_dd_free_matched'])}",
                        cis(c18.loc[i, 'P1_ddesbts_minus_ddfree_CI'])]) for i in IONS)
    p1_ions = names([i for i in IONS if float(c18.loc[i, 'P1_ddesbts_minus_ddfree_CI'].strip('[]').split(',')[0]) > 0])
    # ---- round 19 ablation table
    fin, dsc = ab.loc['final (held-out)'], ab.loc['discovery (authors KRA)']
    L = l20['rho']; LA = l20['AUC']
    def lit(name): return f"{f2(L[name])} / {f1(LA[name])}" if name else '—'
    abl_rows = [('Full ESB (v1.0)', 'full', 'ESB (NEB-free)'), ('Steric term only', 'steric_only', 'ESB steric only'), ('Electrostatic term only', 'elec_only', 'ESB electrostatic only'),
                ('Straight path (no minimax)', 'straight_path', None), ('Nearest cation only (electrostatics)', 'nearest_cation', None),
                ('Unit charges', 'unit_charge', None), ('Other mobile ions excluded from electrostatics', 'no_mobile_in_elec', None),
                ('Control: Δd<sub>lin</sub>', 'dd_lin', None)]
    t_abl = ''.join(tr([lab, f"{f2(fin['rho_'+v])} / {f1(fin['auc_'+v])}", f"{f2(dsc['rho_'+v])} / {f1(dsc['auc_'+v])}", lit(ln)]) for lab, v, ln in abl_rows)
    t_abl += tr(['Control: Δd at NEB TS', '—', f"{f2(dsc['rho_S1_dd'])} / {f1(dsc['auc_S1_dd'])}", lit('Δd at DFT-NEB TS')])
    # ---- round 23 ladder table
    rows23 = [(n23[(n23.set == 'UMA final (held-out)') & (n23.ion == i)].iloc[0], f'UMA held-out, {i}') for i in IONS] + [(n23[n23.set == 'LiTraj (DFT)'].iloc[0], 'LiTraj (DFT), Li')]
    def r2s(v): return '—' if not np.isfinite(v) else f2(v)
    t23 = ''.join(tr([lab, int(r.n), f2(r.rho_baseline), f2(r.steric_k1), f2(r.steric_k2), f2(r.steric_k3), f2(r.steric_kall), r2s(r.steric_R2),
                      f"{m(sgn(r.steric_all_minus_k2))} {ci(r.steric_all_minus_k2_lo95, r.steric_all_minus_k2_hi95)}"]) for r, lab in rows23)
    u = n23[n23.set == 'UMA final (held-out)']; lt23 = n23[n23.set == 'LiTraj (DFT)'].iloc[0]
    ub, u1, u2, ua = u.rho_baseline.mean(), u.steric_k1.mean(), u.steric_k2.mean(), u.steric_kall.mean(); gain = ua - ub
    sh1, sh2, sh3 = (u1 - ub)/gain, (u2 - u1)/gain, (ua - u2)/gain
    lg = lt23.steric_kall - lt23.rho_baseline; lsh1 = (lt23.steric_k1 - lt23.rho_baseline)/lg
    R2ion = n23s['UMA final per-ion R2']
    # ---- LiTraj table
    l20_order = ['ESB (NEB-free)', 'combo (NEB-free)', 'Δd@ESB-TS (NEB-free)', 'hop length', 'ESB steric only', 'ESB electrostatic only', 'Δd at DFT-NEB TS', 'BVSE-NEB barrier']
    needs = {'Δd at DFT-NEB TS': 'DFT-NEB', 'BVSE-NEB barrier': 'BVSE-NEB'}
    t_l20 = ''.join(tr([L20_LAB[n].replace('$_{ES}$', '<sub>ES</sub>'), needs.get(n, 'structure only'), f"{f2(l20.loc[n,'rho'])} {ci(l20.loc[n,'lo95'], l20.loc[n,'hi95'])}",
                        f1(l20.loc[n, 'AUC'])]) for n in l20_order)
    H1, H2, H3 = l20s['H1 combo − Δd_NEB'], l20s['H2 ESB − Δd_NEB'], l20s['H3 ESB − BVSE-NEB']
    def chem(lv, col): return f2(lch.loc[lv, col])
    # ---- round 22 table
    e22_rows = [('ΔE<sub>ES</sub> (ESB)', 'ESB'), ('ESB + Δd combination', 'combo'), ('Δd at ESB TS', 'dd_at_ESB_TS'), ("Δd, authors' screening code", 'dd_author'),
                ('Δd<sub>lin</sub>', 'dd_lin'), ('hop length', 'hop_A'), ('ESB, electrostatic term only', 'ESB_elec_only'), ('ESB, steric term only', 'ESB_steric_only')]
    t22 = ''.join(tr([lab, f"{f2(e22.loc[c,'pooled_within_ion_rho'])} {ci(e22.loc[c,'lo95'], e22.loc[c,'hi95'])}", *[m(f2(e22.loc[c, f'rho_{i}'])) for i in IONS]])
                  for lab, c in e22_rows)
    n22 = {i: int(e22.loc['ESB', f'n_{i}']) for i in IONS}; H22 = e22s['H2 ESB per-ion CI']
    sig22 = names([i for i in IONS if H22[i][1] > 0])
    # ---- round 21 table
    gl = {0: 'ΔE<sub>ES</sub> top 10%, rejected by Δd (Δd<sub>3D</sub> &gt; 0.65 Å)', 2: 'ΔE<sub>ES</sub> top 10%, kept by Δd', 3: 'Rest of pool', 4: 'Whole pool'}
    t21 = ''.join(tr([gl[j], int(s21g.loc[j, 'n']), f2(s21g.loc[j, 'BVSE_E3D_median']), f"{pct(s21g.loc[j, 'BVSE_E3D<0.5_share'])} [{100*s21g.loc[j,'share_lo95']:.0f}–{100*s21g.loc[j,'share_hi95']:.0f}%]",
                      int(s21g.loc[j, 'with_DFT'])]) for j in [0, 2, 3, 4])
    def cand(mp): return s21c.loc[mp]
    kn = {nm: f'{100*v:.1f}%' for nm, v in s21k.items()}
    ab_mean = lambda v: f2(fin['rho_'+v])
    a24, a24s = N['a24'], N['a24s']
    def a24r(st, loc='NEB_TS'): return a24[(a24.set == st) & (a24.location == loc)].iloc[0]
    A_U, A_D, A_L = a24r('UMA final (held-out)'), a24r('UMA discovery (authors KRA)'), a24r('LiTraj (DFT)')
    b4rows = [('(1) Δd: largest linear contraction over elements', 'v1_dd_max'), ('(2) Sum over elements, nearest atom, linear', 'v2_sum_el_lin'),
              ('(3) Sum over elements, nearest atom, squared', 'v3_sum_el_sq'), ('(4) Sum over all atoms, linear', 'v4_sum_all_lin'),
              ('(5) Sum over all atoms, squared (E<sub>st</sub>)', 'v5_sum_all_sq'), ('(6) E<sub>st</sub> minus end-site average', 'v6_sum_all_sq_kra')]
    t_b4 = ''.join(tr([lab, f2(A_U[v]), f2(A_D[v]), f2(A_L[v])]) for lab, v in b4rows)
    def stp(st, step):
        r = a24s[(a24s.set == st) & (a24s.location == 'NEB_TS') & (a24s.step == step)].iloc[0]; return f"{m(sgn(r.point))} {ci(r.lo95, r.hi95)}"
    b5rows = [('Largest → linear sum over elements, (1) → (2)', 'max→sum over elements (v2 − v1)'), ('Linear → squared, (2) → (3)', 'linear→squared, nearest (v3 − v2)'),
              ('Nearest → all atoms, squared, (3) → (5)', 'nearest→all atoms, squared (v5 − v3)'), ('End-site subtraction, (5) → (6)', 'end-site subtraction (v6 − v5)'),
              ('<b>Total, (1) → (5)</b>', 'total v5 − v1')]
    t_b5 = ''.join(tr([lab, stp('UMA final (held-out)', s), stp('UMA discovery (authors KRA)', s), stp('LiTraj (DFT)', s)]) for lab, s in b5rows)
    def stv(st, step): return a24s[(a24s.set == st) & (a24s.location == 'NEB_TS') & (a24s.step == step)].iloc[0]
    hU, hL = stv('UMA final (held-out)', 'total v5 − v1'), stv('LiTraj (DFT)', 'total v5 − v1')
    c25p, c25g, c25o, c25t, c25l = N['c25p'], N['c25g'], N['c25o'], N['c25t'], N['c25l']
    S4 = ['UMA-final', 'UMA-disc', 'LiTraj', 'Lit']
    def pv(sn, var):
        r = c25p[(c25p.set == sn) & (c25p.variant == var)]; return r.iloc[0] if len(r) else None
    def cell(r): return '—' if r is None else f"{f2(r.rho)} ({f1(r.AUC)})"
    parts6 = [('Full ESB, optimised path (v1.0)', 'Full ESB, optimised path'), ('Full ESB, straight path', 'Full ESB, straight path'),
              ('Electrostatic part only, optimised path', 'Electrostatic only, optimised path'), ('Electrostatic part only, straight path', 'Electrostatic only, straight path'),
              ('Steric part only, optimised path', 'Steric only, optimised path'), ('Steric part only, straight path', 'Steric only, straight path')]
    parts6c = [('Full ESB (v1.0)', 'Full ESB, optimised path'), ('Electrostatic part only', 'Electrostatic only, optimised path'), ('Steric part only', 'Steric only, optimised path')]
    t6 = ''.join(tr([lab] + [cell(pv(s, v)) for s in S4]) for lab, v in parts6c)
    base6 = [('Δd<sub>lin</sub> (NEB-free)', {'UMA-final': 'baseline: Δd_lin', 'Lit': 'baseline: Δd_lin'}),
             ("Δd, authors' screening code (NEB-free)", {'UMA-final': "baseline: Δd screening (authors' code)", 'Lit': "baseline: Δd screening (authors' code)"}),
             ('Δd at the NEB transition state', {'UMA-disc': 'baseline: Δd at NEB TS (authors)', 'LiTraj': 'baseline: Δd at DFT-NEB TS'}),
             ('BVSE-NEB barrier', {'LiTraj': 'baseline: BVSE-NEB barrier'})]
    t6 += ''.join(tr([f'<i>{lab}</i>'] + [cell(pv(s, mp[s])) if s in mp else '—' for s in S4]) for lab, mp in base6)
    def pr(s, v): return pv(s, v).rho
    dpath = {s: pr(s, 'Full ESB, optimised path') - pr(s, 'Full ESB, straight path') for s in S4}
    def pdiff(part, s): return pr(s, f'{part}, optimised path') - pr(s, f'{part}, straight path')
    t11 = ''.join(tr([lab] + [f"{f2(pr(s, part + ', optimised path'))} / {f2(pr(s, part + ', straight path'))} ({m(sgn(pdiff(part, s)))})" for s in S4])
                  for lab, part in [('Full ESB', 'Full ESB'), ('Electrostatic part only', 'Electrostatic only'), ('Steric part only', 'Steric only')])
    O = c25o.set_index('set')
    def clean(sx): return str(sx).replace('tuned on UMA dev: ', '').replace('5-fold CV; chosen: ', '').replace(', optimised path', '').replace(', straight path', ' (straight)')
    t7 = ''.join(tr([lab, f2(O.loc[s, 'v1.0']), f2(O.loc[s, 'fair estimate']), '—' if not np.isfinite(O.loc[s, 'v1.0 on the same folds']) else f2(O.loc[s, 'v1.0 on the same folds']),
                     f2(O.loc[s, 'in-sample best']), clean(O.loc[s, 'fair estimate params'])])
                 for s, lab in [('UMA-final', 'UMA held-out (tuned on development split)'), ('LiTraj', 'LiTraj (5-fold CV)'), ('Lit', 'Literature set (5-fold CV)')])
    Tt = c25t.copy(); Tt['mean'] = Tt[['UMA-final', 'LiTraj', 'Lit']].mean(axis=1); Tt = Tt.set_index('tuned on')
    tC3 = ''.join(tr([{'UMA': 'UMA development split', 'LiTraj': 'LiTraj', 'Lit': 'Literature set', 'v1.0 (frozen)': '<b>v1.0 (frozen)</b>'}[k], Tt.loc[k, 'params'].replace(', optimised path', ''),
                      *[m(f2(Tt.loc[k, c])) for c in ['UMA-final', 'LiTraj', 'Lit', 'mean']]]) for k in ['UMA', 'LiTraj', 'Lit', 'v1.0 (frozen)'])
    Ls = c25l[(c25l.rho_A == 1.5) & (c25l.path == 'opt')].copy(); Ls['mean'] = Ls[['UMA-final', 'LiTraj', 'Lit']].mean(axis=1)
    tC4 = ''.join(tr(['∞ (steric only)' if np.isinf(r['lambda']) else ('0 (electrostatic only)' if r['lambda'] == 0 else f"{r['lambda']:g}") + (' (v1.0)' if r['lambda'] == 0.1 else ''),
                      *[f2(r[c]) for c in ['UMA-final', 'LiTraj', 'Lit', 'mean']]]) for _, r in Ls.iterrows())
    L003 = Ls[Ls['lambda'] == 0.03].iloc[0]
    G = c25g.copy(); setlab = {'UMA-final': 'held-out', 'UMA-disc': 'discovery', 'LiTraj': 'LiTraj', 'Lit': 'literature'}
    def gtab(sets):
        out = ''
        for s in sets:
            for _, r in G[G.set == s].iterrows():
                out += tr([f"{setlab[s]}: {r.level}".replace('ΔE_end', 'ΔE<sub>end</sub>'), int(r.n), m(f2(r['full ESB'])), m(f2(r['electrostatic only'])), m(f2(r['steric only'])), m(f2(r['full ESB, straight path'])),
                           m(f2(r['baseline rho'])), f"{m(sgn(r['ESB − baseline']))} {ci(r.lo95, r.hi95)}"])
        return out
    tC1, tC2 = gtab(['UMA-final', 'UMA-disc']), gtab(['LiTraj', 'Lit'])
    def gv(s, lvl, col='ESB − baseline'): return G[(G.set == s) & (G.level == lvl)].iloc[0][col]
    npos, nneg, nsub = int((G.lo95 > 0).sum()), int((G.hi95 < 0).sum()), len(G)
    tmean = {k: Tt.loc[k, 'mean'] for k in Tt.index}
    ovu = n23[n23.set == 'UMA final (held-out)'].set_index('ion'); ovl = n23[n23.set == 'LiTraj (DFT)'].iloc[0]
    ovg = ovu.steric_overall_k2 - ovu.steric_overall_k1
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>ESB: a NEB-free electrostatic–steric barrier</title>
<style>
@page {{ size: A4; margin: 20mm 19mm 20mm 19mm; }}
body {{ font-family: "Times New Roman", Times, serif; font-size: 10.4pt; line-height: 1.38; color: #111; margin: 0; }}
h1 {{ font-size: 16.5pt; line-height: 1.22; text-align: center; margin: 0 0 8pt 0; font-weight: bold; }}
.authors {{ text-align: center; font-size: 10.5pt; margin-bottom: 2pt; }}
.affil, .date {{ text-align: center; font-size: 9pt; color: #333; }}
.note {{ text-align: center; font-size: 8.5pt; color: #555; font-style: italic; margin: 3pt 0 10pt; }}
.abstract {{ border-top: 0.6pt solid #222; border-bottom: 0.6pt solid #222; padding: 6pt 0; margin: 6pt 0 10pt; font-size: 9.6pt; text-align: justify; }}
.abstract b {{ font-variant: small-caps; }}
.kw {{ font-size: 9pt; margin-top: 4pt; }}
h2 {{ font-size: 11.5pt; margin: 12pt 0 4pt; break-after: avoid; page-break-after: avoid; }} h3 {{ break-after: avoid; page-break-after: avoid; }} h3 {{ font-size: 10.4pt; font-style: italic; font-weight: bold; margin: 8pt 0 3pt; }}
p {{ text-align: justify; margin: 0 0 6pt; hyphens: auto; }}
table {{ border-collapse: collapse; margin: 4pt auto 4pt; font-size: 8.6pt; }}
th, td {{ padding: 1.7pt 6pt; text-align: center; }} thead th {{ border-top: 0.9pt solid #000; border-bottom: 0.5pt solid #000; }}
tbody tr:last-child td {{ border-bottom: 0.9pt solid #000; }} td:first-child, th:first-child {{ text-align: left; }}
.cap {{ font-size: 8.8pt; text-align: justify; margin: 2pt 0 10pt; }} .cap b {{ font-weight: bold; }}
figure {{ margin: 6pt 0 4pt; text-align: center; break-inside: avoid; }} figure img {{ width: 100%; }}
.tbl {{ break-inside: avoid; }}
.nw {{ white-space: nowrap; }}
.eq {{ text-align: center; margin: 6pt 0; font-size: 10.6pt; }}
.refs p {{ font-size: 8.5pt; line-height: 1.3; text-indent: -14pt; padding-left: 14pt; margin-bottom: 1.5pt; text-align: left; }}
</style></head><body>
<h1>Beyond maximum contraction: an NEB-free electrostatic–steric barrier for screening solid-state ion migration</h1>
<div class="authors">Linhe Zheng</div><div class="affil">UNSW Sydney, Australia</div><div class="date">13 November 2026</div>
<div class="note">Preprint draft, version 3 — not peer reviewed. Confirmatory analyses were pre-registered; post hoc analyses are labelled as such.</div>

<div class="abstract"><b>Abstract.</b> The distance-contraction descriptor Δd of Saravanan and Mo ranks ion-migration barriers by the single largest contraction of a neighbour distance at the transition state, which in its benchmark is located by a nudged-elastic-band (NEB) calculation. We ask what this maximum discards and introduce the electrostatic–steric barrier (ESB), ΔE<sub>ES</sub>, an NEB-free surrogate barrier with two parts, a screened Coulomb repulsion from all cations and a squared steric contraction summed over all neighbours, which needs only the crystal structure and formal charges. Developed and frozen on the authors' UMA-NEB data (3,179 paths), ESB outperforms every NEB-free form of Δd on held-out structures, matches the NEB-based Δd, locates the transition state more accurately and lets an NEB campaign recover 78–92% of low-barrier paths while computing only half of them. In two pre-registered independent tests it beats Δd: on {dis['n']:,} DFT-NEB Li hops (LiTraj) against Δd evaluated at the DFT transition state (Spearman ρ {f2(L['ESB (NEB-free)'])} versus {f2(L['Δd at DFT-NEB TS'])}; difference {sgn(H2['point'])} {ci(H2['lo95'], H2['hi95'])}), and on {e22s['main_n']} literature DFT-NEB barriers for Li, Na, K and Mg against the authors' NEB-free screening Δd (pooled within-ion ρ {f2(e22m.loc['ESB','pooled_within_ion_rho'])} versus {f2(e22m.loc['dd_author','pooled_within_ion_rho'])}; significant for {sig22}). A bond-valence NEB barrier remains stronger on LiTraj (ρ {f2(L['BVSE-NEB barrier'])}). Controlled comparisons show that squaring contractions before summing them is the decisive step, that the nearest atom of each element carries most of the gain and the second contact most of the rest, and that the electrostatic part separates geometrically similar bottlenecks; the balance between the two parts depends on the data, and re-tuned weights do not transfer between data sets. ESB does not predict first-principles diffusion coefficients, and once three-dimensional percolation is considered it rarely disagrees with Δd in a screen of {s21['pool']:,} Materials Project structures. It is a fast filter for migration-barrier calculations, not a predictor of macroscopic transport.
<div class="kw"><b>Keywords:</b> solid-state electrolytes; ion migration; descriptors; nudged elastic band; bond-valence; high-throughput screening</div></div>

<h2>1. Introduction</h2>
<p>Fast screening of solid-state ionic conductors relies on structural descriptors that rank migration barriers without explicit transition-state searches. DFT-NEB calculations are accurate but expensive; bond-valence site energies (BVSE) [5] are physically grounded but still require a path search on an empirical energy landscape; design principles such as body-centred-cubic anion frameworks [6], concerted migration [7] and high-entropy site-energy overlap [8] explain specific families but are not computed per path. Saravanan and Mo recently introduced the distance-contraction descriptor Δd, the largest reduction in the mobile ion's nearest-neighbour distance at the transition state relative to the end sites, and showed that it transfers across Li, Na, K and Mg chemistries [1]. Its benchmark accuracy, however, is obtained with the transition-state (TS) position taken from UMA-based climbing-image NEB calculations [1, 3].</p>
<p>Δd has two structural limitations. Written as max<sub>j</sub> c<sub>j</sub>, where c<sub>j</sub> is the contraction of the distance to neighbour j, it keeps only the single largest contraction and discards every other contact that acts at the same time; and it does not distinguish whether the atom being approached is an anion or a highly charged cation (Fig. 1).</p>
<figure><img src="fig_schematic.png" style="width:88%"><div class="cap"><b>Figure 1.</b> What Δd discards. The dashed circle marks the equilibrium distance seen at the end sites; filled neighbours inside it are contracted. (a) and (b) have the same largest contraction and therefore the same Δd, but (b) has a second contact, which the squared sum Σc<sup>2</sup> registers. (a) and (c) have identical geometry, but in (c) the contracted neighbour is a highly charged cation, which only the electrostatic part E<sub>el</sub> registers.</div></figure>
<p>This work makes four contributions. (i) We construct ESB, a two-part surrogate barrier that needs no NEB, and show in two pre-registered tests on independent DFT-NEB barriers that it outperforms Δd, including Δd evaluated at the true DFT transition state. (ii) We identify what Δd discards: a squared accumulation of contractions in place of the single largest one, the second contact of each element, and the identity of the approached atoms. (iii) We show that the electrostatic and steric parts are complementary, with weights that depend on the data set. (iv) We delimit the scope: ESB ranks single-hop barriers and prioritises NEB calculations, but does not predict macroscopic transport. Parameters were frozen in a written specification before any independent test, and every confirmatory decision rule was registered before the corresponding computation.</p>

<h2>2. Data</h2>
<h3>2.1 UMA-NEB barriers (development and held-out test)</h3>
<p>The figshare record of Ref. [1] provides seven CI-NEB images and energies for 3,195 paths in 383 structures (Li 176, K 101, Na 67, Mg 38 structures). After excluding paths with ambiguous ion assignment or unphysical intermediate contacts, 3,179 paths in 382 structures remain. The target is the kinetically resolved activation barrier E<sub>KRA</sub> = E<sub>TS</sub> − (E<sub>IS</sub> + E<sub>FS</sub>)/2 [4], computed from the image energies. For symmetric hops it coincides with the published values; for asymmetric hops the published E<sub>KRA</sub> differs, so comparisons with the authors' descriptor values (supplementary table S1) are restricted to the 209 structures whose barrier sets agree (the <i>discovery subset</i>, 822 paths). Supplementary table S4 provides structure-level three-dimensional (3D) percolation barriers. On 12 paths with DFT-NEB references (table S6), UMA and DFT barriers agree with Spearman ρ = 0.98.</p>
<h3>2.2 LiTraj DFT-NEB barriers (independent test I)</h3>
<p>LiTraj [10] provides DFT (PBE) climbing-image NEB barriers for {dis['n']:,} Li vacancy hops in {l20s['materials']} Materials Project structures (nebDFT2k, MIT licence), together with BVSE-NEB barriers for the same hops; {pct(dis['oxide_share'])} of the hops are in oxides.</p>
<h3>2.3 Literature DFT-NEB barriers (independent test II, across ions)</h3>
<p>The compilation of Devi et al. [11] (Zenodo version 1.0, CC BY 4.0) contains 621 DFT-NEB barriers from published studies, 88% computed with GGA and most for electrode materials, each with relaxed initial and final structures but no intermediate images. The ESB specification defines the mobile-ion charge and element cutoffs for Li, Na, K and Mg, which leaves {e22s['main_n']} barriers.</p>
<h3>2.4 BVEL13k screening pool</h3>
<p>The BVEL13k subset of LiTraj lists BVSE 1D/2D/3D percolation barriers for {s21['pool_all']:,} Li-containing Materials Project structures, which we use as a screening pool.</p>
<h3>2.5 First-principles diffusion</h3>
<p>From the Materials Cloud archive of Kahle, Marcolongo and Marzari [2] we extracted, by byte-range reading of the AiiDA export, 122 relaxed starting structures and the first-principles MD Li diffusion coefficients; 121 have D(1000 K), of which 36 show no measurable diffusion (D ≤ 0).</p>
<h3>2.6 Leakage control</h3>
<p>All ESB values use only the end-point structures and formal charges; no NEB image or energy enters any NEB-free descriptor. Parameters were chosen only on the UMA development split. Table 1 lists the role of each data set and the order in which each was first evaluated with the frozen descriptor. LiTraj and the literature set were later reused in exploratory analyses (Sections 4.4–4.6 and 5), so results labelled post hoc on these sets are not independent evidence.</p>
<div class="tbl"><table><thead><tr><th>Data set</th><th>Role</th><th>Size</th><th>Used to choose parameters</th><th>Order of first evaluation</th></tr></thead><tbody>
<tr><td>UMA-NEB, development split (incl. discovery subset)</td><td>development</td><td>1,999 paths</td><td>yes</td><td>—</td></tr>
<tr><td>UMA-NEB, held-out split</td><td>internal held-out test</td><td>1,180 paths</td><td>no</td><td>1</td></tr>
<tr><td>Kahle FPMD</td><td>transport test</td><td>121 structures</td><td>no</td><td>2</td></tr>
<tr><td>LiTraj nebDFT2k</td><td>independent test I (pre-registered)</td><td>{dis['n']:,} hops</td><td>no</td><td>3</td></tr>
<tr><td>BVEL13k</td><td>screening pool</td><td>{s21['pool']:,} structures</td><td>no</td><td>4</td></tr>
<tr><td>Literature DFT-NEB</td><td>independent test II (pre-registered)</td><td>{e22s['main_n']} barriers</td><td>no</td><td>5</td></tr>
</tbody></table>
<div class="cap"><b>Table 1.</b> Role of each data set. The ESB parameters were fixed before the held-out split was evaluated, and the complete specification (version 1.0) was written down and hashed before independent tests I and II and the screen.</div></div>

<h2>3. Methods</h2>
<h3>3.1 Δd</h3>
<p>With c<sub>j</sub>(x) = max(0, d<sup>eq</sup><sub>j</sub> − r<sub>j</sub>(x)) the contraction of the distance r<sub>j</sub> from position x to atom j relative to its end-site equilibrium distance, Δd(x) = max<sub>e</sub> (d<sup>eq</sup><sub>e</sub> − r<sub>e,min</sub>(x)) is the largest contraction over elements e, taken for the nearest atom of each element; whenever it is positive it equals max<sub>j</sub> c<sub>j</sub>, an L<sub>∞</sub>-type maximum. We compare four forms: (a) the authors' value at the NEB TS (S1); (b) a straight-path NEB-free variant, Δd<sub>lin</sub>, with the framework fixed at the initial state and references equal to nearest-neighbour distances at the end sites; (c) the authors' screening Δd, which minimises Δd along its own curved path, obtained with a bitwise-exact port of their public code that is about 400 times faster [1] (structures handled with pymatgen [9]) and mapped onto NEB paths by endpoint and hop-vector matching; and (d) the structural percolation Δd<sub>3D</sub>. The electrostatic term E<sub>c</sub>(x) = Σ<sub>j∈cations</sub> q<sub>j</sub> erfc(r<sub>j</sub>/ρ)/r<sub>j</sub> uses formal oxidation states q<sub>j</sub> (exact fast oxidation-state assignment), including other mobile ions.</p>
<h3>3.2 The electrostatic–steric barrier (ESB)</h3>
<p>ESB treats the mobile ion as a probe that moves through the frozen framework of the relaxed vacancy cell (the mobile ion removed) and assigns it a surrogate energy E(x) made of two parts.</p>
<p><b>Part 1: electrostatic repulsion.</b> The first part is a screened Coulomb sum over all cations,</p>
<div class="eq">E<sub>el</sub>(x) = q<sub>m</sub> Σ<sub>j∈cations</sub> q<sub>j</sub> erfc(r<sub>j</sub>/ρ) / r<sub>j</sub>,</div>
<p>where q<sub>m</sub> is the mobile-ion charge, q<sub>j</sub> the formal oxidation state of cation j (other mobile ions included), r<sub>j</sub> its distance from x and ρ a screening length; E<sub>el</sub> = q<sub>m</sub>E<sub>c</sub> with E<sub>c</sub> from Section 3.1. The screening keeps the sum local, but it counts every nearby cation with its charge, so a hop that passes between several highly charged cations costs more than one that passes a single monovalent neighbour at the same distance.</p>
<p><b>Part 2: steric contraction.</b> The second part penalises approach closer than the equilibrium distances seen at the end sites,</p>
<div class="eq">E<sub>st</sub>(x) = Σ<sub>j</sub> max(0, d<sup>eq</sup><sub>j</sub> − r<sub>j</sub>)<sup>2</sup>,</div>
<p>where d<sup>eq</sup><sub>j</sub> is the mean end-site distance to neighbours of the same element as atom j within the element-specific cutoffs of Ref. [1]. The term is zero while every neighbour stays at or beyond its equilibrium distance and grows quadratically with each contraction. Δd uses the same references but keeps only the largest linear contraction, taken over the nearest atom of each element; E<sub>st</sub> instead adds up the squared contractions of all atoms of all elements.</p>
<p><b>Barrier.</b> The two parts are combined as E(x) = E<sub>el</sub>(x) + λ E<sub>st</sub>(x), and the barrier takes the kinetically resolved form ΔE<sub>ES</sub> = E(x<sub>TS</sub>) − [E(x<sub>IS</sub>) + E(x<sub>FS</sub>)]/2, where x<sub>IS</sub> and x<sub>FS</sub> are the end sites and x<sub>TS</sub> is the bottleneck of E on the best path between them, located by the path search described in Section 5.1. Structure-level ΔE<sub>ES,3D</sub> is the smallest barrier threshold at which the hops below it connect into a 3D periodic network (Appendix A). ESB has two parameters, ρ and λ, selected on development data from a grid of 48 combinations (ρ ∈ {{1.5, 2, 3}} Å; two reference definitions; λ ∈ {{0 … ∞}}) and frozen at ρ = {s15['frozen'].split('_')[1][1:]} Å, d<sup>eq</sup> references, λ = 0.1. The parameters were fixed before any independent test, and the complete specification (version 1.0: parameters, references, path grid, charge assignment, combination rule and code hashes) was written down and hashed before the tests of Sections 4.2, 4.3 and 4.7. No NEB, MLIP or DFT calculation is involved; Section 4.5 removes each part in turn, and Section 5 examines the path search and the parameter values.</p>
<h3>3.3 Accumulation over the k strongest contacts</h3>
<p>To relate ESB to Δd we sort the contractions of the atoms of each element at a point, c<sub>e,(1)</sub> ≥ c<sub>e,(2)</sub> ≥ …, and define S<sub>k</sub>(x) = Σ<sub>e</sub> Σ<sub>j≤k</sub> c<sub>e,(j)</sub><sup>2</sup>. With k = 1 it keeps only the nearest atom of each element, the information that Δd uses, but squares and sums the contractions instead of taking their maximum; with k = all it is the steric part E<sub>st</sub> of ESB. A global variant that ranks the contractions over all elements, S<sub>k</sub><sup>glob</sup>, satisfies S<sub>1</sub><sup>glob</sup> = Δd<sup>2</sup> whenever Δd &gt; 0, so the two rank paths identically when both are evaluated at the same point with the same references; S<sub>2</sub><sup>glob</sup> − S<sub>1</sub><sup>glob</sup> then isolates the second contact. Per-element truncation is used in the main text; the global variant is reported in Section 5.3.</p>
<h3>3.4 Δd at the ESB transition state and a parameter-free combination</h3>
<p>Because ESB predicts a TS location (x<sub>TS</sub>, Section 5.1), Δd can be evaluated there without NEB. For this Δd@ESB-TS we froze, on the discovery subset, the authors' mean-distance references, which agree better with S1 than nearest-neighbour references (Pearson {c18s['ref_choice_pearson_vs_S1']['dd_esbts_mean']:.2f} versus {c18s['ref_choice_pearson_vs_S1']['dd_esbts_nn']:.2f}). The combination is the within-ion average of the percentile ranks of ΔE<sub>ES</sub> and Δd@ESB-TS and has no fitted parameters.</p>
<h3>3.5 Splits and statistics</h3>
<p>UMA paths were split by structure into a discovery subset (the 209 matched structures), a development split (discovery plus a random half of the remaining structures) and a held-out final split (the other half), with parameters frozen before the final split was evaluated. We report Spearman ρ, macro-averaged AUC-PR for low-barrier classification (0.5 eV for Li/Na/K and 1.5 eV for Mg, as in Ref. [1]), rank-residual partial Spearman correlations, grouped (by structure) five-fold cross-validated logistic models and bootstrap intervals that resample structures, materials (LiTraj) or compositions (literature set); multi-ion results are pooled as the path-weighted mean of within-ion ρ. Proportions carry Wilson intervals.</p>

<h2>4. Results</h2>
<p>Section 4 reports the frozen specification v1.0. Four pre-registered analyses that did not reach their goal are reported in full in Appendix B and summarised here. Evaluating Δd at the ESB transition state, or combining it with ΔE<sub>ES</sub> by rank averaging, did not improve on ΔE<sub>ES</sub> alone (B.1). Against structure-level percolation barriers, ΔE<sub>ES,3D</sub> and Δd<sub>3D</sub> are statistically tied, and neither ranks the Mg structures (B.2). Neither descriptor predicts first-principles diffusion coefficients at 1000 K (B.3). At a common transition-state point, the squared steric sum alone beats Δd on the UMA held-out split but not significantly on LiTraj (B.4). The failed comparison with the bond-valence NEB barrier belongs to independent test I and is reported in Section 4.2.</p>
<h3>4.1 Benchmark on the authors' data</h3>
<figure><img src="fig1_auc.png"><div class="cap"><b>Figure 2.</b> Single-descriptor macro AUC-PR for low-barrier classification. (a) Held-out final split, paths with a matched screening-code value; all descriptors NEB-free. (b) Discovery subset with the authors' NEB-TS Δd and their barriers. The dashed line marks random classification (50). The ESB parameters were selected on a development set that includes this subset, which slightly favours ΔE<sub>ES</sub>.</div></figure>
<p>Against NEB-free baselines on the held-out split, the pre-registered criterion (AUC-PR gain ≥ 5 and a positive ρ-difference interval in at least three ions) was met in all four ions with respect to the authors' screening Δd (Fig. 2a). That baseline turns out to be weak per path, however: it correlates only 0.18–0.59 with the NEB-TS Δd and 0.06–0.55 with the barrier, although its structural Δd<sub>3D</sub> agrees with the authors' published values (ρ = 0.86–0.96). The stricter comparison with Δd<sub>lin</sub> over all held-out paths is given in Table 2: ΔE<sub>ES</sub> is better in every ion; the ρ difference is significant for {sig_rho} and the AUC-PR difference for {sig_auc}. Hop length is a strong baseline on this split, but ΔE<sub>ES</sub> retains partial ρ = 0.33–0.64 beyond it.</p>
<div class="tbl"><table><thead>{tr(['Ion', 'Structures / paths', 'ρ ΔE<sub>ES</sub> / Δd<sub>lin</sub>', 'Δρ 95% CI', 'AUC-PR ΔE<sub>ES</sub> / Δd<sub>lin</sub>', 'ΔAUC 95% CI', 'AUC-PR hop'], True)}</thead><tbody>{t2}</tbody></table>
<div class="cap"><b>Table 2.</b> Held-out final split, all paths: ΔE<sub>ES</sub> versus the NEB-free straight-path Δd. Intervals are 95% structure-bootstrap intervals of the difference (ΔE<sub>ES</sub> minus Δd).</div></div>
<div class="tbl"><table><thead>{tr(['Ion', 'Structures / paths', 'ρ ΔE<sub>ES</sub> / Δd<sub>NEB</sub>', 'Δρ 95% CI', 'AUC-PR ΔE<sub>ES</sub> / Δd<sub>NEB</sub>', 'ΔAUC 95% CI'], True)}</thead><tbody>{t3}</tbody></table>
<div class="cap"><b>Table 3.</b> Discovery subset: NEB-free ΔE<sub>ES</sub> versus the authors' NEB-TS Δd on the authors' barriers (descriptive, since the subset lies in the development data).</div></div>
<p>Relative to the NEB-based Δd, ΔE<sub>ES</sub> is significantly better for K in ρ and indistinguishable for Li, Na and Mg (Table 3). When both are available, adding ΔE<sub>ES</sub> to the NEB-based Δd raises the cross-validated AUC-PR by 0.5 (Li) to 12.5 (K) points. Among all 49 single descriptors on the discovery subset, ΔE<sub>ES</sub> ranks {c2rank}{'st' if c2rank == 1 else 'th'} by mean AUC-PR (Table 4), just ahead of the NEB-TS Δd; the Δd cation component alone (77.3) nearly matches the full Δd, whereas the anion component is weak (64.2), in line with Ref. [1].</p>
<div class="tbl"><table><thead>{tr(['Descriptor', 'Li', 'Na', 'K', 'Mg', 'Mean'], True)}</thead><tbody>{t4}</tbody></table>
<div class="cap"><b>Table 4.</b> The eight best of 49 single descriptors by mean macro AUC-PR on the discovery subset. All entries except ΔE<sub>ES</sub> and hop length require NEB geometry.</div></div>

<p><b>Transition-state location and screening efficiency.</b> The ΔE<sub>ES</sub> minimax point lies closer to the NEB TS than the straight-path Δd maximum or the hop midpoint in every ion (Table 5); for reference, the NEB TS itself lies 0.38–0.47 Å off the straight line. Ranking paths by ΔE<sub>ES</sub> and computing only the top half by NEB recovers {min(found[i]['C2'] for i in IONS)*100:.0f}–{max(found[i]['C2'] for i in IONS)*100:.0f}% of low-barrier paths, against {min(found[i]['dd_lin'] for i in IONS)*100:.0f}–{max(found[i]['dd_lin'] for i in IONS)*100:.0f}% when ranking by Δd<sub>lin</sub> (Fig. 3).</p>
<figure><img src="fig3_screening.png"><div class="cap"><b>Figure 3.</b> Screening efficiency on the held-out split: share of low-barrier paths recovered when NEB is run only on the top-ranked fraction of paths.</div></figure>
<div class="tbl"><table><thead>{tr(['Ion', 'ΔE<sub>ES</sub>', 'Δd<sub>lin</sub>', 'midpoint', 'NEB TS off-axis'], True)}</thead><tbody>{t5}</tbody></table>
<div class="cap"><b>Table 5.</b> Median distance (Å) between the predicted and the NEB transition-state positions of the mobile ion, over all 3,179 paths.</div></div>

<h3>4.2 Independent test I: DFT-NEB barriers for Li</h3>
<p>With the specification frozen, ΔE<sub>ES</sub> was evaluated once on the LiTraj DFT-NEB barriers (Table 6, Fig. 4a). Both pre-registered comparisons with Δd evaluated at the DFT-NEB transition state passed: ΔE<sub>ES</sub> − Δd<sub>NEB</sub> = {sgn(H2['point'])} {ci(H2['lo95'], H2['hi95'])} and combination − Δd<sub>NEB</sub> = {sgn(H1['point'])} {ci(H1['lo95'], H1['hi95'])} in Spearman ρ. The third failed: the BVSE-NEB barrier, which requires an NEB on the bond-valence energy landscape, is stronger than ΔE<sub>ES</sub> ({sgn(H3['point'])} {ci(H3['lo95'], H3['hi95'])}). The advantage over Δd is not caused by the {inner['n_end']} hops whose highest-energy image is an end point: on the {inner['n']:,} hops with an interior transition state, ρ is {inner['esb']:.2f} for ΔE<sub>ES</sub> and {inner['dd']:.2f} for Δd<sub>NEB</sub> (difference interval {ci(*inner['ci'])}, post hoc). By chemistry, ΔE<sub>ES</sub> leads Δd for oxides (n = {int(lch.loc['oxide','n']):,}; ρ {chem('oxide','rho ESB (NEB-free)')} versus {chem('oxide','rho Δd at DFT-NEB TS')}) and halides ({chem('halide','rho ESB (NEB-free)')} versus {chem('halide','rho Δd at DFT-NEB TS')}), is level for nitrides ({chem('nitride','rho ESB (NEB-free)')} versus {chem('nitride','rho Δd at DFT-NEB TS')}), and every descriptor is weak for sulfides (n = {int(lch.loc['sulfide','n'])}; ΔE<sub>ES</sub> {chem('sulfide','rho ESB (NEB-free)')}, Δd {chem('sulfide','rho Δd at DFT-NEB TS')}, BVSE {chem('sulfide','rho BVSE-NEB barrier')}).</p>
<p>A post hoc disagreement analysis asks what a Δd filter would discard. The screening threshold Δd &gt; 0.65 Å, applied to the DFT-NEB Δd, rejects {dis['n_rej']:,} of the {dis['n']:,} hops. Of the {dis['n_miss']} rejected hops that ΔE<sub>ES</sub> places in its top 30%, {pct(dis['miss_low'])} have DFT barriers below 0.5 eV (median {dis['miss_med']:.2f} eV), compared with {pct(dis['base'])} overall and {pct(dis['rej_low'])} among all rejected hops (Fig. 4c).</p>
<div class="tbl"><table><thead>{tr(['Descriptor', 'Requires', 'ρ [95% CI]', 'AUC-PR'], True)}</thead><tbody>{t_l20}</tbody></table>
<div class="cap"><b>Table 6.</b> Independent test on {dis['n']:,} LiTraj DFT-NEB barriers ({l20s['materials']} materials). Intervals resample materials (5,000 bootstrap draws). AUC-PR uses the 0.5 eV threshold.</div></div>
<figure><img src="fig_independent.png"><div class="cap"><b>Figure 4.</b> Independent tests. (a) Spearman ρ with the LiTraj DFT-NEB barriers; blue descriptors need only the crystal structure, orange ones an NEB. (b) Literature DFT-NEB barriers: ΔE<sub>ES</sub> and the authors' NEB-free screening Δd per ion and pooled within ion, with 95% composition-bootstrap intervals. (c) Share of low-barrier LiTraj hops among those that a Δd threshold of 0.65 Å would reject or keep, split by the ΔE<sub>ES</sub> rank (post hoc).</div></figure>

<h3>4.3 Independent test II: literature DFT-NEB barriers across ions</h3>
<p>To test transfer across ions we used the literature compilation of Ref. [11]. Specification v1.0 defines q<sub>m</sub> and the element cutoffs only for Li, Na, K and Mg; after removing {621 - e22s['usable']} entries with an ambiguous mover and {e22s['usable'] - e22s['main_n']} entries for other ions, {e22s['main_n']} barriers remain (Li {n22['Li']}, Na {n22['Na']}, Mg {n22['Mg']}, K {n22['K']}; {e22s['clusters']} distinct compositions, of which {e22s['in_uma_dev']} entries share a composition with the development structures). The data give the NEB end points but no transition state, so the comparison is with the authors' NEB-free screening Δd, matched for {e22s['matched_n']} entries. All three pre-registered criteria passed (Table 7, Fig. 4b). ΔE<sub>ES</sub> exceeded the screening Δd (pooled within-ion ρ {f2(e22m.loc['ESB','pooled_within_ion_rho'])} versus {f2(e22m.loc['dd_author','pooled_within_ion_rho'])} on matched entries; difference {sgn(e22s['H1 ESB − Δd(author), matched']['point'])} {ci(e22s['H1 ESB − Δd(author), matched']['lo95'], e22s['H1 ESB − Δd(author), matched']['hi95'])}); its interval excluded zero for {sig22}, but not for K ({f2(H22['K'][0])} {ci(H22['K'][1], H22['K'][2])}, n = {n22['K']}); and it exceeded hop length, which carries no signal here ({sgn(e22s['H3 ESB − hop, all']['point'])} {ci(e22s['H3 ESB − hop, all']['lo95'], e22s['H3 ESB − hop, all']['hi95'])}). Correlations are lower than on LiTraj, as expected for barriers from heterogeneous DFT settings; on the GGA-only subset (n = {int(e22sub.loc['GGA only','n'])}) ΔE<sub>ES</sub> reaches {f2(e22sub.loc['GGA only','ESB'])}. As on LiTraj, the electrostatic term alone performs as well as the full ESB ({f2(e22.loc['ESB_elec_only','pooled_within_ion_rho'])}), and the steric term alone is weaker ({f2(e22.loc['ESB_steric_only','pooled_within_ion_rho'])}). Δd is better than ΔE<sub>ES</sub> only for K. For Ca, which lacks the cutoffs needed for the steric term, the electrostatic term alone gives ρ = {f2(e22x.loc['Ca','rho_ESB_elec_only'])} (n = {int(e22x.loc['Ca','n'])}; exploratory). The pre-registered bootstrap clustered by the dataset's system label, which turned out to be unique per entry; clustering by composition, as reported here, leaves every verdict unchanged.</p>
<div class="tbl"><table><thead>{tr(['Descriptor', 'Pooled within-ion ρ [95% CI]', f'Li ({n22["Li"]})', f'Na ({n22["Na"]})', f'K ({n22["K"]})', f'Mg ({n22["Mg"]})'], True)}</thead><tbody>{t22}</tbody></table>
<div class="cap"><b>Table 7.</b> Independent cross-ion test on literature DFT-NEB barriers [11]. Intervals resample compositions (5,000 draws). The screening Δd is available for {e22s['matched_n']} of {e22s['main_n']} entries.</div></div>

<h3>4.4 What Δd discards</h3>
<p>Three analyses locate the information that ESB adds to Δd: the residual screen and confirmation on the development data that motivated the electrostatic part, a controlled ladder that changes one ingredient of the steric scoring at a time, and a truncation of the steric sum to the k nearest atoms of each element.</p>
<p><b>Development evidence.</b> On the discovery subset, the true NEB channel expansion, a direct measure of lattice relaxation, adds little beyond Δd: partial ρ is 0.09–0.24 and the cross-validated AUC-PR changes by −1.2 to +2.2 points. A post hoc screen of every S1 descriptor (188 tests) instead singles out the BVSE cation term, whose partial ρ given Δd is {f2(bv['Li'])} (Li), {f2(bv['Na'])} (Na), {f2(bv['K'])} (K) and {f2(bv['Mg'])} (Mg). The screen thus points to charge-weighted repulsion from framework cations rather than lattice response; the ladder and the truncation below refine this picture.</p>
<p>The straight-path Coulomb term E<sub>c,lin</sub> was then tested on structures not used in the screen (Table 8). The pre-registered criterion (partial ρ &gt; 0 and an AUC-PR gain ≥ 2 in at least three ions) was met in all four ions, both NEB-free and at the NEB TS. Accumulation over many cations carries most of the rank information (partial ρ {abl_c.partial.min():.2f}–{abl_c.partial.max():.2f} with unit charges), while the nearest charged cation alone is weaker ({abl_n.partial.min():.2f}–{abl_n.partial.max():.2f}).</p>
<div class="tbl"><table><thead>{tr(['Ion', 'Structures / paths', 'Partial ρ (NEB-free)', 'AUC-PR Δd<sub>lin</sub> → + E<sub>c</sub>', 'Partial ρ (NEB TS)', 'AUC-PR (NEB TS)'], True)}</thead><tbody>{t1}</tbody></table>
<div class="cap"><b>Table 8.</b> Cation Coulomb repulsion beyond Δd on the confirmation structures. Partial ρ is Spearman ρ(E<sub>c</sub>, E<sub>KRA</sub> | Δd) with 95% structure-bootstrap intervals; AUC-PR from grouped cross-validated logistic models. Here Δd is our implementation, which correlates only 0.46–0.67 with the authors' values; the comparison with the authors' Δd is in Table 3.</div></div>

<p><b>Controlled ladder at a common point.</b> To separate how contacts are combined from where they are evaluated, we computed a ladder of steric forms at the same point, the NEB transition state, with the same unrelaxed initial-state framework, the authors' mean end-site references and no electrostatics (Table 9). Each step changes one ingredient (Table 10). Summing the contractions linearly over elements never helps ({m(sgn(stv('UMA discovery (authors KRA)', 'max→sum over elements (v2 − v1)').point))} on the discovery subset and {m(sgn(stv('LiTraj (DFT)', 'max→sum over elements (v2 − v1)').point))} on LiTraj, significant only on LiTraj). Squaring the contractions before summing them is the only step that helps significantly on every data set ({m(sgn(stv('UMA final (held-out)', 'linear→squared, nearest (v3 − v2)').point))} to {m(sgn(stv('UMA discovery (authors KRA)', 'linear→squared, nearest (v3 − v2)').point))}). Adding all atoms helps on UMA but hardly on LiTraj, and subtracting the end-site values helps on LiTraj but not on UMA. Evaluating the ladder at the ESB transition state gives the same pattern. A squared sum acts as a soft maximum: the largest contraction still dominates, but secondary contractions are added instead of discarded.</p>
<div class="tbl"><table><thead>{tr(['Steric form at the NEB transition state', 'UMA held-out', 'UMA discovery', 'LiTraj'], True)}</thead><tbody>{t_b4}</tbody></table>
<div class="cap"><b>Table 9.</b> Steric forms evaluated at the same point, with the same framework and references: Spearman ρ with the barrier (UMA: path-weighted mean of within-ion ρ).</div></div>
<div class="tbl"><table><thead>{tr(['Step', 'UMA held-out', 'UMA discovery', 'LiTraj'], True)}</thead><tbody>{t_b5}</tbody></table>
<div class="cap"><b>Table 10.</b> Change in ρ for each step of Table 9, with 95% bootstrap intervals (structures for UMA, materials for LiTraj; 2,000 draws).</div></div>
<p><b>Which neighbours carry the gain.</b> Δd keeps only the nearest atom of each element. To measure how much of ESB's advantage comes from the neighbours that Δd discards, we truncated the steric term to the k nearest atoms of each element (k = 1, 2, 3, 4, 6, all) and tested the pre-registered hypothesis that the information beyond the nearest neighbour comes almost entirely from the second neighbour, using the recovered fraction R<sub>2</sub> = (ρ<sub>k=2</sub> − ρ<sub>k=1</sub>)/(ρ<sub>all</sub> − ρ<sub>k=1</sub>) (Table 11, Fig. 5). The hypothesis was partially supported. The mean R<sub>2</sub> over ions is {n23s['UMA final mean R2 (steric ladder)']:.2f} on the UMA held-out split and {n23s['LiTraj R2 (steric ladder)']:.2f} on LiTraj, and the interval of ρ<sub>all</sub> − ρ<sub>k=2</sub> contains zero in every set; Mg, however, needs more distant neighbours (R<sub>2</sub> = {R2ion['Mg']:.2f}), so the per-ion criterion was not met. The larger result is how little additional neighbours matter overall. With only the nearest atom of each element, the steric barrier already reaches a mean held-out ρ of {u1:.2f} against {ub:.2f} for Δd<sub>lin</sub>: about {pct(sh1)} of its gain over Δd is present before any further neighbour is added, the second neighbour adds about {pct(sh2)} and more distant neighbours about {pct(sh3)}. On LiTraj, ρ is {f2(lt23.steric_k1)} at k = 1, {f2(lt23.steric_k2)} at k = 2 and {f2(lt23.steric_kall)} with all neighbours, against {f2(lt23.rho_baseline)} for Δd at the DFT-NEB TS ({pct(lsh1)} of the gain at k = 1). Additional neighbours matter only for K and Mg; for Li and Na a truncation at k = 2–3 is as good as or better than the full sum. The main advantage therefore lies in how contacts are combined rather than in how many are counted. This agrees with the controlled ladder above (Tables 9 and 10). Evaluating the Δd form at the ESB transition state recovers only part of the difference (Appendix B.1, Table B1).</p>
<div class="tbl"><table><thead>{tr(['Data set', 'n', 'ρ Δd', 'ρ k = 1', 'k = 2', 'k = 3', 'all', 'R<sub>2</sub>', 'ρ<sub>all</sub> − ρ<sub>k=2</sub>'], True)}</thead><tbody>{t23}</tbody></table>
<div class="cap"><b>Table 11.</b> Steric term truncated to the k nearest atoms of each element. The Δd baseline is Δd<sub>lin</sub> on UMA and Δd at the DFT-NEB TS on LiTraj. R<sub>2</sub> is not computed when ρ<sub>all</sub> − ρ<sub>k=1</sub> &lt; 0.02 (Na); values above 1 mean that k = 2 exceeds the full sum. Bracketed values are 95% bootstrap intervals.</div></div>
<figure><img src="fig_ladder.png"><div class="cap"><b>Figure 5.</b> Spearman ρ of the steric-only barrier (dashed) and the full ESB (solid) when the steric term keeps only the k nearest atoms of each element; the dotted line is the Δd baseline.</div></figure>

<h3>4.5 The two parts of ESB</h3>
<p>Table 12 evaluates each part of ESB on all four data sets, with the optimised path. On the UMA barriers the steric part alone retains almost all of the performance (held-out ρ {f2(pr('UMA-final', 'Steric only, optimised path'))} versus {f2(pr('UMA-final', 'Full ESB, optimised path'))} for the full ESB) and the electrostatic part alone is weaker ({f2(pr('UMA-final', 'Electrostatic only, optimised path'))}). On the two independent DFT sets the order reverses: electrostatics alone matches or beats the full ESB (LiTraj {f2(pr('LiTraj', 'Electrostatic only, optimised path'))} versus {f2(pr('LiTraj', 'Full ESB, optimised path'))}; literature set {f2(pr('Lit', 'Electrostatic only, optimised path'))} versus {f2(pr('Lit', 'Full ESB, optimised path'))}), and the steric part alone is the weakest. Both parts therefore carry information that Δd lacks, and their relative weight depends on the data. Further UMA-only ablations (electrostatics from the nearest cation only, unit charges, other mobile ions excluded) change the mean held-out ρ by at most about 0.01. The path search and the parameter values are examined separately in Section 5.</p>
<div class="tbl"><table><thead>{tr(['Variant', 'UMA held-out', 'UMA discovery', 'LiTraj (DFT)', 'Literature (DFT)'], True)}</thead><tbody>{t6}</tbody></table>
<div class="cap"><b>Table 12.</b> The parts of ESB on all four data sets (optimised path): pooled within-ion Spearman ρ (macro AUC-PR). Italic rows are the Δd and BVSE baselines available for each set; the authors' screening Δd is available only for matched paths. 95% bootstrap intervals are listed in the supplementary result tables; formal comparisons with Δd are in Sections 4.1, 4.2 and 4.3.</div></div>
<h3>4.6 Results across conditions</h3>
<p>Appendix C (Tables C1 and C2) breaks every data set down by ion, chemistry, hop length and data-set-specific conditions ({nsub} subgroups with at least 30 paths). ΔE<sub>ES</sub> exceeds the Δd baseline of its data set with an interval above zero in {npos} subgroups and falls below it with an interval below zero in {nneg}. The advantage is largest where Δd is weakest: LiTraj hops whose highest-energy DFT image is an end point ({m(sgn(gv('LiTraj', 'TS at end image')))}), Mg and Li in the literature set ({m(sgn(gv('Lit', 'Mg')))} and {m(sgn(gv('Lit', 'Li')))}), LiTraj halides ({m(sgn(gv('LiTraj', 'halide')))}) and short hops on the UMA held-out split ({m(sgn(gv('UMA-final', 'hop < 3 Å')))}). It vanishes or reverses, without a significant difference, for K in the literature set ({m(sgn(gv('Lit', 'K')))}), for halides on the UMA held-out split ({m(sgn(gv('UMA-final', 'halide')))}), and for short and medium hops on the discovery subset, where Δd is evaluated at the NEB transition state ({m(sgn(gv('UMA-disc', 'hop < 3 Å')))} and {m(sgn(gv('UMA-disc', '3 ≤ hop < 4 Å')))}). Sulfides are the weakest chemistry for every descriptor on both DFT sets (ΔE<sub>ES</sub> ρ {f2(gv('LiTraj', 'sulfide', 'full ESB'))} on LiTraj and {f2(gv('Lit', 'sulfide', 'full ESB'))} on the literature set). Within hop-length bins all correlations drop, because hop length itself carries part of the ranking, but ΔE<sub>ES</sub> keeps its lead in the long-hop bin of every data set.</p>

<h3>4.7 Application: screening Materials Project structures</h3>
<p>We applied ΔE<sub>ES,3D</sub> to the BVEL13k structures after excluding compounds with redox-active transition metals (mostly electronic conductors), cells with more than 100 atoms and cells with fewer than two Li ({s21['pool']:,} of {s21['pool_all']:,} structures). ΔE<sub>ES,3D</sub> is finite for {s21['finite']:,}; the rest have no 3D Li network within 7 Å. The authors' Δd<sub>3D</sub> was computed for the ΔE<sub>ES</sub> top 20% ({s21['n_dd']}). Pre-registered "Δd-missed" candidates are structures in the ΔE<sub>ES</sub> top 10% with Δd<sub>3D</sub> &gt; 0.65 Å. Only {int(s21g.loc[0,'n'])} of {int(s21g.loc[0,'n'] + s21g.loc[2,'n'])} qualify: at the structure level the threshold is lenient (median Δd<sub>3D</sub> {s21['dd_med']:.2f} Å in the ΔE<sub>ES</sub> top 20%; {s21['dd_gt']} above 0.65 Å), because percolation selects the easiest network and absorbs most path-level disagreements. The four are Li<sub>6</sub>PS<sub>5</sub>Cl (mp-985592; Δd<sub>3D</sub> {cand('mp-985592').dd_3D:.2f} Å, BVSE E<sub>3D</sub> {cand('mp-985592').BVSE_E3D:.2f} eV), a known superionic conductor, here in its ordered Materials Project approximant; LiAlTe<sub>2</sub> (mp-4586; {cand('mp-4586').dd_3D:.2f} Å, {cand('mp-4586').BVSE_E3D:.2f} eV); and two likely false positives, CsLi<sub>2</sub>BS<sub>3</sub> (mp-559238; BVSE E<sub>3D</sub> {cand('mp-559238').BVSE_E3D:.2f} eV) and a Cmcm LiIO<sub>3</sub> entry with a 2.09 Å Li–Li contact (mp-1180548), whose 3D network requires a 6.6 Å hop on which ΔE<sub>ES</sub> is negative (BVSE E<sub>3D</sub> {cand('mp-1180548').BVSE_E3D:.2f} eV, although E<sub>1D</sub> is 0.13 eV).</p>
<p>The ΔE<sub>ES</sub> ranking itself enriches low BVSE barriers (Table 13). Known conductors rank high (best polymorph, percentile of the ranking): Li<sub>3</sub>N {kn.get('Li3N')} (first of {s21['finite']:,}), Li<sub>4</sub>GeS<sub>4</sub> {kn.get('Li4GeS4')}, Li<sub>3</sub>PS<sub>4</sub> {kn.get('Li3PS4')}, Li<sub>6</sub>PS<sub>5</sub>Cl {kn.get('argyrodite Li6PS5Cl')}, Li<sub>7</sub>P<sub>3</sub>S<sub>11</sub> {kn.get('Li7P3S11')} and LLZO {kn.get('LLZO')}. NASICON LiTi<sub>2</sub>(PO<sub>4</sub>)<sub>3</sub>, whose Li transport proceeds via vacant sites that neither descriptor represents, ranks low or does not percolate. Over the pool, ΔE<sub>ES,3D</sub> correlates with the BVSE E<sub>3D</sub> at ρ = {s21['bv_esb'][0]:.2f} (hop length {s21['bv_hop'][0]:.2f}); against the lowest DFT barrier of the {s21['dft_esb'][1]} materials that also appear in nebDFT2k, it reaches {s21['dft_esb'][0]:.2f} (hop length {s21['dft_hop'][0]:.2f}, electrostatic term alone {s21['dft_ec'][0]:.2f}; post hoc). Because ESB and BVSE both rest on electrostatics, agreement with BVSE is partly shared physics rather than independent validation, and the stability and band gaps of the candidates remain unchecked.</p>
<div class="tbl"><table><thead>{tr(['Group', 'n', 'Median BVSE E<sub>3D</sub> (eV)', 'E<sub>3D</sub> &lt; 0.5 eV [95% CI]', 'In nebDFT2k'], True)}</thead><tbody>{t21}</tbody></table>
<div class="cap"><b>Table 13.</b> BVEL13k screen. "Rest of pool" includes the {s21['pool'] - s21['finite']} structures without a 3D network within 7 Å.</div></div>

<h2>5. Optimisation</h2>
<p>ESB involves two kinds of optimisation: the search for the best path between the end sites, which also locates the transition state, and the choice of its two parameters. Both are examined here, after the main results, on all four data sets. The parameter analysis is post hoc; the frozen specification v1.0 used throughout Section 4 is not changed by it.</p>
<h3>5.1 Path optimisation</h3>
<p><b>Method.</b> The framework atoms within 0.5L + 8 Å of the hop midpoint (L, hop length) are kept, including periodic images. The straight hop from x<sub>IS</sub> to x<sub>FS</sub> is cut by seven equally spaced planes perpendicular to the hop direction. On each plane, E is evaluated at the straight-line point and at 80 offsets around it (radii 0.15–1.5 Å in steps of 0.15 Å, eight directions 45° apart), and the minimum over these 81 points is taken as the lowest crossing of that plane. The plane whose lowest crossing is highest is the bottleneck, its minimising point is the predicted transition state x<sub>TS</sub>, and E(x<sub>TS</sub>) enters the barrier of Section 3.2. Any continuous path between the end sites must cross every plane, so with exact minimisation over whole planes this max–min value would be a lower bound on the saddle energy of the best path; on the finite grid it is an approximation obtained without an elastic band, at a cost of 2 + 7 × 81 = 569 energy evaluations per hop. A vectorised implementation agrees with the reference implementation at ρ = 0.998 over all 3,179 UMA paths and takes well under a second per path. As a control, the straight-path variant takes only the straight-line point of each plane.</p>
<p><b>Effect.</b> Table 14 compares the optimised with the straight path for each part of ESB. For the full ESB the path search improves ρ on three of the four data sets ({m(sgn(pdiff('Full ESB', 'UMA-disc')))} on the discovery subset, {m(sgn(pdiff('Full ESB', 'LiTraj')))} on LiTraj and {m(sgn(pdiff('Full ESB', 'Lit')))} on the literature set) and is neutral on the UMA held-out split ({m(sgn(pdiff('Full ESB', 'UMA-final')))}). The steric part gains on every set except the held-out split, and the electrostatic part gains most on LiTraj ({m(sgn(pdiff('Electrostatic only', 'LiTraj')))}) but loses on the held-out split ({m(sgn(pdiff('Electrostatic only', 'UMA-final')))}). The same search places the predicted transition state closer to the NEB transition state than the straight-line Δd maximum or the hop midpoint (Section 4.1, Table 5), which is what allows Δd to be evaluated at the ESB transition state (Section 3.4).</p>
<div class="tbl"><table><thead>{tr(['Part', 'UMA held-out', 'UMA discovery', 'LiTraj (DFT)', 'Literature (DFT)'], True)}</thead><tbody>{t11}</tbody></table>
<div class="cap"><b>Table 14.</b> Optimised versus straight path: pooled within-ion Spearman ρ, optimised / straight (difference).</div></div>
<h3>5.2 Parameter optimisation</h3>
<p><b>Sensitivity.</b> On the UMA held-out split the performance forms a broad plateau: with element-specific equilibrium references every λ &gt; 0 gives a mean ρ of {sens['deq'][0]:.2f}–{sens['deq'][1]:.2f}, whereas references from ionic-radius sums give {sens['radii'][0]:.2f}–{sens['radii'][1]:.2f}. The element-specific references, not the exact parameter values, are essential.</p>
<p><b>Re-tuning.</b> We re-tuned the parameters on a finer grid (ρ ∈ {{1, 1.5, 2, 3}} Å, λ ∈ {{0, 0.01, 0.03, 0.1, 0.3, 1, 3, 10, ∞}}, optimised or straight path) to see how much the frozen specification leaves on the table (Table 15). On UMA, tuning on the development split does not beat v1.0 on the held-out split. Within LiTraj and the literature set, five-fold cross-validated tuning gains about 0.03 over v1.0 on the same folds and always selects electrostatics alone or almost alone.</p>
<div class="tbl"><table><thead>{tr(['Data set', 'v1.0 (frozen)', 'Re-tuned, fair estimate', 'v1.0 on the same folds', 'In-sample best (upper bound)', 'Selected parameters'], True)}</thead><tbody>{t7}</tbody></table>
<div class="cap"><b>Table 15.</b> Parameter re-tuning (post hoc). The fair estimate tunes on data that are not evaluated: the UMA development split for UMA, and the other four folds of a five-fold grouped split for LiTraj and the literature set. The in-sample best chooses the parameters on the evaluation data and is therefore optimistic.</div></div>
<p><b>Transfer.</b> The tuned weights do not transfer between data sets (Table 16): weights tuned on either DFT set lose 0.13–0.14 on UMA, and weights tuned on UMA lose on both DFT sets. Averaged over the three evaluation sets, the frozen v1.0 ({f2(tmean['v1.0 (frozen)'])}) is better than any single-set optimum ({f2(tmean['UMA'])}, {f2(tmean['LiTraj'])} and {f2(tmean['Lit'])}).</p>
<div class="tbl"><table><thead>{tr(['Tuned on', 'Parameters', 'UMA held-out', 'LiTraj', 'Literature', 'Mean'], True)}</thead><tbody>{tC3}</tbody></table>
<div class="cap"><b>Table 16.</b> Transfer of tuned parameters between data sets (pooled within-ion ρ). Each row uses the parameters that are best on its source data. The LiTraj and literature entries on the diagonal are therefore in-sample; the UMA row is tuned on the development split and evaluated on the held-out split.</div></div>
<p><b>Steric weight.</b> A scan of λ at the frozen screening length (Table 17) suggests that a smaller steric weight, λ = 0.03, would be better than v1.0 on all three sets at once (ρ {f2(L003['UMA-final'])}, {f2(L003['LiTraj'])} and {f2(L003['Lit'])}). Because it was found on the evaluation data, it is a candidate for a revised specification that must be tested on new data, not a result.</p>
<div class="tbl"><table><thead>{tr(['λ (ρ = 1.5 Å, optimised path)', 'UMA held-out', 'LiTraj', 'Literature', 'Mean'], True)}</thead><tbody>{tC4}</tbody></table>
<div class="cap"><b>Table 17.</b> Scan of the steric weight λ at the frozen screening length (post hoc, evaluated on the evaluation data).</div></div>

<h3>5.3 Candidates for a revised specification</h3>
<p>Three changes suggested by this work are candidates for a version 2 of ESB. None has yet been tested on data that were not used to find it. (i) A smaller steric weight, λ ≈ 0.03 (Table 17). (ii) Truncating the steric sum after the two strongest contacts, ESB<sub>2</sub> = E<sub>el</sub> + λ(c<sub>(1)</sub><sup>2</sup> + c<sub>(2)</sub><sup>2</sup>), motivated by Section 4.4. In the v1.0 setting, the global two-contact sum S<sub>2</sub><sup>glob</sup> improves on S<sub>1</sub><sup>glob</sup> = Δd<sup>2</sup> by {m(sgn(ovg.min()))} to {m(sgn(ovg.max()))} on the four UMA held-out ions but by only {m(sgn(ovl.steric_overall_k2 - ovl.steric_overall_k1, '+.3f'))} on LiTraj, so its benefit depends on the data and on the implementation. (iii) A connected path search on a finer grid (11 planes × 181 points) with a longer screening length (2.5 Å). In an exploratory analysis this variant reached ρ = 0.68 on the LiTraj hops with valid oxidation states and 0.74 on the official LiTraj test subset, and each of its two parts added significant information to the other; because its parameters were chosen after LiTraj had been inspected, these values are not evidence of generalisation. Each candidate will be frozen in a written specification and tested once, together with S<sub>2</sub>, the electrostatic part alone and Δd, on a DFT-NEB data set that has not been used in this work.</p>
<h2>6. Discussion</h2>
<p><b>From the largest contraction to a soft maximum.</b> Δd records only the largest contraction. The controlled ladder and the truncation analysis show that the decisive change is to square contractions before adding them: a squared sum still lets the largest contraction dominate, but it adds secondary contractions instead of discarding them, whereas a plain linear sum is no better than Δd. Most of the steric gain is present when only the nearest atom of each element is kept, the second contact supplies most of the rest, and more distant neighbours add little except for K and Mg. We do not interpret this as two-dimensional confinement of the mobile ion; it shows only that a bottleneck is better described by its two strongest contacts than by one.</p>
<p><b>Why the electrostatic part is needed.</b> The steric part measures how strongly the mobile ion is squeezed; the electrostatic part measures by whom. Identical contractions next to a highly charged cation or next to an anion carry different energy costs, and only E<sub>el</sub> separates them. On both independent DFT sets the electrostatic part alone is as good as or better than the full ESB, whereas on the UMA barriers the steric part dominates. The present electrostatic part is a cation-repulsion proxy with formal charges; it omits anion attraction, dielectric screening and polarisation, which may explain why sulfides remain the weakest chemistry for every descriptor.</p>
<p><b>Why the balance depends on the data.</b> The data sets differ in level of theory (machine-learning potential versus DFT), chemistry mix ({pct(dis['oxide_share'])} of LiTraj hops are in oxides; the literature set is dominated by electrodes) and selection, so a shift in the optimal balance is not surprising. It is notable that the frozen balance, which is not optimal on either independent set, still beats Δd evaluated at the true DFT transition state, and that no re-tuned balance does better on average across the data sets (Section 5.2). Keeping both parts is therefore the robust choice; a smaller steric weight is the natural candidate for a revised specification.</p>
<p><b>Bond-valence methods.</b> The BVSE-NEB barrier is stronger than ΔE<sub>ES</sub> on LiTraj, but it requires an NEB on the BVSE landscape, and the LiTraj DFT paths derive from the BVSE-NEB search [10], which may favour it. A path-level comparison with an NEB-free bond-valence quantity is still missing; at the structure level, ΔE<sub>ES,3D</sub> and the BVSE percolation barrier agree closely (ρ = {s21['bv_esb'][0]:.2f}).</p>
<p><b>Screening.</b> Once percolation is taken into account, Δd and ΔE<sub>ES</sub> agree on almost all top-ranked structures, so the value of ΔE<sub>ES</sub> lies in path-level ranking and cost rather than in a distinct set of discoveries. The Li<sub>6</sub>PS<sub>5</sub>Cl case nevertheless shows that a hard Δd threshold can discard a known superionic conductor.</p>
<p><b>Scope and limitations.</b> ESB is suited to ranking single-hop barriers, assigning NEB calculations and screening from end-point structures. It does not address defect and carrier concentrations, concerted migration, finite-temperature lattice dynamics or experimental conductivity, and it does not predict high-temperature first-principles diffusion. Like Δd it fails for Mg structure-level barriers (Appendix B) and is weak for sulfides; it can become negative when end sites are destabilised by short contacts between mobile ions or on long hops, and it does not model interstitial or vacant-site mechanisms. The cross-ion test rests on heterogeneous literature barriers and on only {n22['K']} K entries. Further limitations: the development barriers come from a machine-learning potential; our barrier definition differs from the published one for asymmetric hops; one quarter of the UMA paths could not be matched to the screening code; the ESB parameters were chosen on data that overlap the discovery subset; and the screening candidates have not been checked for stability or band gap, nor validated by DFT or AIMD.</p>

<h2>7. Conclusion</h2>
<p>A two-part electrostatic–steric barrier, computed in under a second per path from the crystal structure and formal charges, matches the NEB-based distance-contraction descriptor on the authors' benchmark and outperforms Δd in two pre-registered independent tests on DFT-NEB barriers. What Δd discards is a squared accumulation of contractions in place of the single largest one, the second contact of each element and the charge of the atoms being approached; the balance between the steric and electrostatic parts depends on the data, but keeping both is the most robust choice. ESB is an efficient NEB-free filter for migration-barrier calculations, not a predictor of macroscopic conductivity.</p>

<h2>Data and code availability</h2>
<p>All inputs are public: figshare 10.6084/m9.figshare.32221506 and the supplementary information of Ref. [1] (CC BY 4.0); Materials Cloud 10.24435/materialscloud:vg-ya (CC BY 4.0) [2]; LiTraj nebDFT2k and BVEL13k (MIT licence) [10]; and Zenodo 10.5281/zenodo.17240095 (CC BY 4.0) [11]. The ESB specification, pre-registration protocols, scripts and result tables for every analysis are kept in the project repository (protocols under <i>experiments/</i>, code under <i>src/</i>).</p>

<h2>Appendix A. Structure-level percolation</h2>
<p>For ΔE<sub>ES,3D</sub>, all pairs of mobile-ion sites up to 7 Å apart (the Δd default) are evaluated once per symmetry-distinct pair. Sorting the hops by ΔE<sub>ES</sub>, edges are added to a periodic union-find structure that stores the lattice offset between each site and its cluster root; a hop that closes a loop with a non-zero net offset adds a lattice vector to the cluster, and the network is three-dimensional once these vectors span rank 3. ΔE<sub>ES,3D</sub> is the barrier of the hop at which this first happens; structures that never percolate within 7 Å are reported separately.</p>

<h2>Appendix B. Pre-registered tests that ΔE<sub>ES</sub> did not pass</h2>
<p>These analyses were pre-registered in the same way as those in the main text. They are collected here so that Section 4 can follow the analyses that succeeded; each is summarised at the start of Section 4.</p>
<h3>B.1 Δd at the ESB transition state and a rank combination</h3>
<p>Evaluating Δd at the ESB transition state improves on the authors' screening Δd, strongly for Li, but the pre-registered criterion (a positive interval in at least three ions) was met only for {p1_ions}, and the rank-average combination did not improve on ΔE<sub>ES</sub> alone in any ion (Table B1). On the discovery subset, where the NEB-TS Δd is available, the fully NEB-free combination exceeds it for K (ρ {f2(c18d.loc['K','rho_combo'])} versus {f2(c18d.loc['K','rho_dd_NEB'])}; difference interval {cis(c18d.loc['K','combo_minus_ddNEB_CI'])}) and Li ({f2(c18d.loc['Li','rho_combo'])} versus {f2(c18d.loc['Li','rho_dd_NEB'])}; {cis(c18d.loc['Li','combo_minus_ddNEB_CI'])}) and is level for Mg and Na (descriptive, development data). ΔE<sub>ES</sub> alone is therefore the primary descriptor.</p>
<div class="tbl"><table><thead>{tr(['Ion', 'Structures / paths', 'ρ ΔE<sub>ES</sub>', 'ρ Δd@ESB-TS', 'ρ combination', 'Combination − ΔE<sub>ES</sub>', 'ρ Δd@ESB-TS / screening Δd', 'Difference'], True)}</thead><tbody>{t_c18}</tbody></table>
<div class="cap"><b>Table B1.</b> Held-out final split. Bracketed values are 95% structure-bootstrap intervals of the Spearman-ρ differences; the last two columns use paths matched to the authors' screening code.</div></div>

<h3>B.2 Structure-level percolation barriers</h3>
<p>Against the published 3D percolation barriers (S4; n = {a['n']} structures after excluding entries marked as failed and one with a different mobile ion), the pre-registered comparison is a tie: within-ion ρ = {w['C2_3D'][0]:.2f} {ci(w['C2_3D'][1], w['C2_3D'][2])} for ΔE<sub>ES,3D</sub> and {w['dd3D_author'][0]:.2f} {ci(w['dd3D_author'][1], w['dd3D_author'][2])} for the authors' Δd<sub>3D</sub>, a difference of {sgn(prim['point'])} {ci(prim['lo95'], prim['hi95'])} (Table B2, Fig. B1). ΔE<sub>ES</sub> is better for K and Na and Δd for Li; neither ranks the Mg structures.</p>
<div class="tbl"><table><thead>{tr(['Ion', 'n', 'ρ ΔE<sub>ES,3D</sub>', 'ρ Δd<sub>3D</sub>', 'ρ hop<sub>3D</sub>', 'AUC-PR ΔE<sub>ES,3D</sub>', 'AUC-PR Δd<sub>3D</sub>'], True)}</thead><tbody>{t_struct}</tbody></table>
<div class="cap"><b>Table B2.</b> Structure level: Spearman ρ and macro AUC-PR against the UMA-NEB 3D percolation barrier of Ref. [1].</div></div>
<figure><img src="fig2_structure.png"><div class="cap"><b>Figure B1.</b> Structure-level descriptors against the published 3D percolation barriers. Top row: ΔE<sub>ES,3D</sub>; bottom row: Δd<sub>3D</sub> of Ref. [1].</div></figure>

<h3>B.3 First-principles diffusion coefficients</h3>
<p>On the Kahle structures with measurable diffusion at 1000 K (n = {k['structures_with_D1000']}), neither structure-level descriptor predicts log D (Table B3, Fig. B2); the pre-registered difference |ρ(ΔE<sub>ES,3D</sub>)| − |ρ(Δd<sub>3D</sub>)| is {sgn(kp['point'])} {ci(kp['lo95'], kp['hi95'])}, and both barrier-type descriptors have the wrong sign. Cross-validated combinations of all four descriptors, including the 36 non-diffusive structures as the slowest tier, also remain at chance level. A post hoc observation that E<sub>c,3D</sub> separates diffusive from non-diffusive structures (ROC-AUC 0.66) did not survive restoring the structures that do not percolate within the hop cutoff, and is not claimed.</p>
<div class="tbl"><table><thead>{tr(['Descriptor', 'ρ vs log D(1000 K) [95% CI]', 'AUC-PR (median split)'], True)}</thead><tbody>{t_kahle}</tbody></table>
<div class="cap"><b>Table B3.</b> External test on first-principles MD diffusion coefficients of Ref. [2].</div></div>
<figure><img src="fig_kahle.png" style="width:74%"><div class="cap"><b>Figure B2.</b> Structure-level descriptors against first-principles MD diffusion coefficients at 1000 K. Open circles: structures without a 3D network within the hop cutoff, set to the column maximum as pre-registered.</div></figure>


<h3>B.4 The squared steric sum against Δd at a common point</h3>
<p>The pre-registered hypothesis that the squared steric sum over all atoms beats Δd when both are evaluated at the NEB transition state, with the same framework and references, held on the UMA held-out split ({m(sgn(hU.point))} {ci(hU.lo95, hU.hi95)}) but not on LiTraj ({m(sgn(hL.point))} {ci(hL.lo95, hL.hi95)}), and is therefore not supported. The full ladder and the step-by-step changes are reported in Section 4.4 (Tables 9 and 10).</p>

<h2>Appendix C. Results across conditions</h2>
<p>Columns: pooled within-ion Spearman ρ of the full ESB, its electrostatic and steric parts, the full ESB on the straight path, and the Δd baseline of each data set (Δd<sub>lin</sub> on the UMA held-out split, the authors' NEB-TS Δd on the discovery subset, Δd at the DFT-NEB transition state on LiTraj and the authors' screening Δd on the literature set); the last column is the difference between the full ESB and Δd with a 95% grouped bootstrap interval (1,000 draws). Only subgroups with at least 30 paths are shown.</p>
<div class="tbl"><table><thead>{tr(['Subgroup', 'n', 'ESB', 'Electrostatic', 'Steric', 'Straight path', 'Δd', 'ESB − Δd'], True)}</thead><tbody>{tC1}</tbody></table>
<div class="cap"><b>Table C1.</b> Subgroups of the UMA held-out split and the discovery subset.</div></div>
<div class="tbl"><table><thead>{tr(['Subgroup', 'n', 'ESB', 'Electrostatic', 'Steric', 'Straight path', 'Δd', 'ESB − Δd'], True)}</thead><tbody>{tC2}</tbody></table>
<div class="cap"><b>Table C2.</b> Subgroups of LiTraj and the literature set.</div></div>


<h2>References</h2>
<div class="refs">
<p>[1] R. S. Saravanan, C. E. Schwarz, F. Adams, K. Amirian, Y. Mo, A simple descriptor for solid-state ionic conductors across chemistries, <i>Adv. Mater.</i> (2026), doi:10.1002/adma.75410.</p>
<p>[2] L. Kahle, A. Marcolongo, N. Marzari, High-throughput computational screening for solid-state Li-ion conductors, <i>Energy Environ. Sci.</i> 13 (2020) 928–948.</p>
<p>[3] G. Henkelman, B. P. Uberuaga, H. Jónsson, A climbing image nudged elastic band method for finding saddle points and minimum energy paths, <i>J. Chem. Phys.</i> 113 (2000) 9901–9904.</p>
<p>[4] A. Van der Ven, G. Ceder, M. Asta, P. D. Tepesch, First-principles theory of ionic diffusion with nondilute carriers, <i>Phys. Rev. B</i> 64 (2001) 184307.</p>
<p>[5] H. Chen, L. L. Wong, S. Adams, SoftBV – a software tool for screening the materials genome of inorganic fast ion conductors, <i>Acta Cryst. B</i> 75 (2019) 18–33.</p>
<p>[6] Y. Wang, W. D. Richards, S. P. Ong, L. J. Miara, J. C. Kim, Y. Mo, G. Ceder, Design principles for solid-state lithium superionic conductors, <i>Nat. Mater.</i> 14 (2015) 1026–1031.</p>
<p>[7] X. He, Y. Zhu, Y. Mo, Origin of fast ion diffusion in super-ionic conductors, <i>Nat. Commun.</i> 8 (2017) 15893.</p>
<p>[8] Y. Zeng, B. Ouyang, J. Liu, Y.-W. Byeon, Z. Cai, L. J. Miara, Y. Wang, G. Ceder, High-entropy mechanism to boost ionic conductivity, <i>Science</i> 378 (2022) 1320–1324.</p>
<p>[9] S. P. Ong, W. D. Richards, A. Jain, G. Hautier, M. Kocher, S. Cholia, D. Gunter, V. L. Chevrier, K. A. Persson, G. Ceder, Python Materials Genomics (pymatgen), <i>Comput. Mater. Sci.</i> 68 (2013) 314–319.</p>
<p>[10] Dembitskiy et al., Benchmarking machine learning models for predicting lithium ion migration, <i>npj Comput. Mater.</i> 11 (2025) 131, doi:10.1038/s41524-025-01571-z.</p>
<p>[11] R. Devi, A. Balasubramanian, K. T. Butler, G. Sai Gautam, A literature-derived dataset of migration barriers for quantifying ionic transport in battery materials, <i>Sci. Data</i> 12 (2025) 1922, doi:10.1038/s41597-025-06196-x.</p>
</div>
</body></html>"""


def main():
    d = load(); N = numbers(d)
    fig_schematic(); fig_auc(N); fig_struct(); fig_screen(N); fig_ladder(N); fig_independent(N); fig_kahle()
    import v4_parts as V4
    N4 = V4.numbers(); V4.fig_p1()
    import v41_parts as V41
    N41 = V41.numbers41(); ex = V41.fig_algo()
    import v42_parts as V42
    h41 = V41.patch41(V4.patch(html(N), N4), N41, ex)
    h42, rmap42, unc42 = V41.renumber_refs(V42.patch42(h41))
    print('v4.2 reference map', {k: v for k, v in rmap42.items() if k != v}, '| uncited', unc42)
    import v43_parts as V43
    h43, rmap43, unc43 = V41.renumber_refs(V43.patch43(h42))
    assert not unc43, unc43
    print('v4.3 reference map', {k: v for k, v in rmap43.items() if k != v})
    import v44_parts as V44
    h44, rmap44, unc44 = V41.renumber_refs(V44.patch44(h43))
    assert not unc44, unc44
    print('v4.4 reference map', {k: v for k, v in rmap44.items() if k != v})
    (OUT/'paper.html').write_text(h44, encoding='utf-8')
    chrome = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'
    r = subprocess.run([chrome, '--headless=new', '--disable-gpu', '--no-pdf-header-footer', '--print-to-pdf-no-header',
                        f'--print-to-pdf={OUT/"paper.pdf"}', f'file://{OUT/"paper.html"}'], capture_output=True, text=True, timeout=180)
    print('chrome rc', r.returncode, r.stderr[-400:])


if __name__ == '__main__':
    main()
