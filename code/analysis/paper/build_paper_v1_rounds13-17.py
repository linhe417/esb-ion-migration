"""Build the paper-style PDF for rounds 13-17 (C2 vs Δd). All numbers are read from the result files.

Run (project root): experiments/feature_venv/bin/python -W ignore reports/paper_c2/build_paper.py
Then: Chrome headless prints reports/paper_c2/paper.html -> paper.pdf (see main()).
"""
import json
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[2]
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
def ci(lo, hi): return f'[{lo:.2f}, {hi:.2f}]'.replace('-', '−')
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
    fig.tight_layout(); fig.savefig(OUT/'fig4_kahle.png', dpi=300); plt.close(fig)


def html(N):
    pp = N['pp'].set_index('ion'); c14 = N['c14']; a = N['a17']; ai = N['a17ion'].set_index('ion'); ts = N['ts']; k = N['kahle']; kr = N['kres'].set_index('descriptor')
    e2 = N['e2']; bv = e2[e2.descriptor == 'BVSE-cation-KRA'].set_index('ion').partial_given_dd
    rk = N['rank']; c2rank = list(rk.index).index(C2) + 1
    ddf = N['ddf']; s15 = N['s15sum']
    cn = c14[c14.level == 'NEB_free'].set_index('ion'); ct = c14[c14.level == 'NEB_TS'].set_index('ion')
    abl_n = c14[c14.level == 'ablation_nearest_charge'].set_index('ion'); abl_c = c14[c14.level == 'ablation_count_only'].set_index('ion')
    w = a['within_ion_rho']; prim = a['PRIMARY within-ion rho(C2_3D) - rho(dd3D_author)']
    tsm = ts.groupby('ion')[['err_mid', 'err_dd_lin', 'err_C2', 'ts_offaxis']].median()
    kp = k['PRIMARY |rho(C2_3D)| - |rho(dd_3D)|']
    def tr(cells, head=False):
        tag = 'th' if head else 'td'; return '<tr>' + ''.join(f'<{tag}>{c}</{tag}>' for c in cells) + '</tr>'
    t1 = ''.join(tr([i, f"{int(cn.loc[i,'structures'])} / {int(cn.loc[i,'paths'])}", f"{f2(cn.loc[i,'partial'])} {ci(cn.loc[i,'lo95'], cn.loc[i,'hi95'])}",
                     f"{f1(cn.loc[i,'AUC_dd'])} → {f1(cn.loc[i,'AUC_dd+ec'])}", f"{f2(ct.loc[i,'partial'])} {ci(ct.loc[i,'lo95'], ct.loc[i,'hi95'])}",
                     f"{f1(ct.loc[i,'AUC_dd'])} → {f1(ct.loc[i,'AUC_dd+ec'])}"]) for i in IONS)
    t2 = ''.join(tr([i, f"{int(pp.loc[i,'fin_s'])} / {int(pp.loc[i,'fin_n'])}", f"{f2(pp.loc[i,'fin_rho_c2'])} / {f2(pp.loc[i,'fin_rho_dl'])}", ci(*pp.loc[i,'fin_rho_ci']),
                     f"{f1(pp.loc[i,'fin_auc_c2'])} / {f1(pp.loc[i,'fin_auc_dl'])}", f"[{pp.loc[i,'fin_auc_ci'][0]:.1f}, {pp.loc[i,'fin_auc_ci'][1]:.1f}]".replace('-', '−'), f1(pp.loc[i,'fin_auc_hop'])]) for i in IONS)
    t3 = ''.join(tr([i, f"{int(pp.loc[i,'disc_s'])} / {int(pp.loc[i,'disc_n'])}", f"{f2(pp.loc[i,'disc_rho_c2'])} / {f2(pp.loc[i,'disc_rho_dd'])}", ci(*pp.loc[i,'disc_rho_ci']),
                     f"{f1(pp.loc[i,'disc_auc_c2'])} / {f1(pp.loc[i,'disc_auc_dd'])}", f"[{pp.loc[i,'disc_auc_ci'][0]:.1f}, {pp.loc[i,'disc_auc_ci'][1]:.1f}]".replace('-', '−')]) for i in IONS)
    t4 = ''.join(tr([i, int(ai.loc[i, 'n']), f2(ai.loc[i, 'rho_C2_3D']), f2(ai.loc[i, 'rho_dd3D_author']).replace('-', '−'), f2(ai.loc[i, 'rho_hop_3D']),
                     f1(ai.loc[i, 'AUC_C2_3D']), f1(ai.loc[i, 'AUC_dd3D_author'])]) for i in IONS)
    t5 = ''.join(tr([i, f2(tsm.loc[i, 'err_C2']), f2(tsm.loc[i, 'err_dd_lin']), f2(tsm.loc[i, 'err_mid']), f2(tsm.loc[i, 'ts_offaxis'])]) for i in IONS)
    nice = {C2: '<b>ΔE<sub>ES</sub> (this work, NEB-free)</b>', 'dd(TS_d),all': 'Δd at NEB TS (authors)', 'dd(TS_d)  - Cation': 'Δd<sub>cation</sub> at NEB TS',
            'BVSE-cation-KRA': 'BVSE cation term (KRA)', 'distance_deviation-TS': 'distance deviation (TS)', 'distance_deviation_cation-TS': 'distance deviation, cation (TS)',
            'perc_channel_expansion': 'channel expansion (NEB)', 'hop_A': 'hop length', 'bottleneck_radius-TS': 'bottleneck radius (TS)', 'BVSE-TS': 'BVSE (TS)'}
    top = rk.head(8)
    t6 = ''.join(tr([nice.get(n, n.replace('_', ' ')), *[f1(top.loc[n, i]) for i in IONS], f1(top.loc[n, 'mean'])]) for n in top.index)
    t7 = ''.join(tr([lab, f"{sgn(kr.loc[c,'rho_vs_logD'])} {ci(kr.loc[c,'lo95'], kr.loc[c,'hi95'])}", f1(kr.loc[c, 'macro_AUCPR_median_split'])])
                 for c, lab in [('C2_3D', 'ΔE<sub>ES,3D</sub>'), ('dd_3D', 'Δd<sub>3D</sub> (authors\' code)'), ('hop_3D', 'hop<sub>3D</sub>'), ('Ec_3D', 'E<sub>c,3D</sub>')])
    def names(lst): return ', '.join(lst[:-1]) + ' and ' + lst[-1] if len(lst) > 1 else (lst[0] if lst else 'no ion')
    sig_rho = names([i for i in IONS if pp.loc[i, 'fin_rho_ci'][0] > 0]); sig_auc = names([i for i in IONS if pp.loc[i, 'fin_auc_ci'][0] > 0])
    found = {ion: {kk: np.interp(f, N['curves'][ion][0], N['curves'][ion][1][kk]) for kk in ['C2', 'dd_lin', 'hop'] for f in [0.5]} for ion in IONS}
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
th, td {{ padding: 2.2pt 6pt; text-align: center; }} thead th {{ border-top: 0.9pt solid #000; border-bottom: 0.5pt solid #000; }}
tbody tr:last-child td {{ border-bottom: 0.9pt solid #000; }} td:first-child, th:first-child {{ text-align: left; }}
.cap {{ font-size: 8.8pt; text-align: justify; margin: 2pt 0 10pt; }} .cap b {{ font-weight: bold; }}
figure {{ margin: 6pt 0 4pt; text-align: center; break-inside: avoid; }} figure img {{ width: 100%; }}
.tbl {{ break-inside: avoid; }}
.eq {{ text-align: center; margin: 6pt 0; font-size: 10.6pt; }}
.refs p {{ font-size: 8.8pt; text-indent: -14pt; padding-left: 14pt; margin-bottom: 2.5pt; text-align: left; }}
</style></head><body>
<h1>ΔE<sub>ES</sub>: a NEB-free electrostatic–steric barrier that matches transition-state distance contraction for screening solid-state ion migration</h1>
<div class="authors">Linhe Zheng</div><div class="affil">UNSW Sydney, Australia</div><div class="date">12 November 2026</div>
<div class="note">Preprint draft — not peer reviewed. All analyses were pre-registered unless explicitly labelled post hoc.</div>

<div class="abstract"><b>Abstract.</b> The distance-contraction descriptor Δd of Saravanan and Mo classifies ion-migration barriers across Li<sup>+</sup>, Na<sup>+</sup>, K<sup>+</sup> and Mg<sup>2+</sup> conductors with a macro-averaged AUC-PR of about 80, but in that benchmark it is evaluated at the transition state found by a nudged-elastic-band (NEB) calculation. Using the authors' public UMA-NEB dataset (3,179 usable paths in 382 structures), we ask what Δd misses and whether a descriptor that requires no NEB can match it. A residual screen of 47 published descriptors shows that the information left after Δd is carried mainly by charge-weighted cation repulsion, not by lattice relaxation; even the true NEB channel expansion adds at most about 2 AUC points. We therefore define the electrostatic–steric barrier (ESB), ΔE<sub>ES</sub>, a two-parameter surrogate barrier combining a screened Coulomb repulsion from all cations with a multi-neighbour steric overlap, evaluated on a slice-wise minimax path between the end sites. In pre-registered tests on held-out structures, ΔE<sub>ES</sub> is clearly stronger than every NEB-free form of Δd (held-out per-path AUC-PR 70–80 versus 57–74), matches the NEB-based Δd on the authors' own benchmark (AUC-PR 76–89 versus 77–81; it ranks first of 49 descriptors by mean AUC-PR), locates the transition state more accurately (median error 0.42–0.58 Å), and lets an NEB campaign recover 78–92% of low-barrier paths while computing only half of them. At the structure level, ΔE<sub>ES</sub> and Δd are statistically tied (within-ion Spearman ρ {w['C2_3D'][0]:.2f} versus {w['dd3D_author'][0]:.2f}). In an independent test against first-principles molecular-dynamics diffusion coefficients at 1000 K (Kahle et al.), neither descriptor carries signal. ΔE<sub>ES</sub> is therefore best described as a fast, NEB-free proxy that reaches NEB-level Δd performance on single-hop barriers, not as a better predictor of macroscopic transport.
<div class="kw"><b>Keywords:</b> solid-state electrolytes; ion migration; descriptors; nudged elastic band; bond-valence; high-throughput screening</div></div>

<h2>1. Introduction</h2>
<p>Fast screening of solid-state ionic conductors relies on structural descriptors that rank migration barriers without explicit transition-state searches. Classical choices include bottleneck radii, bond-valence sums and bond-valence site energies (BVSE) [5]; design principles such as body-centred-cubic anion frameworks [6], concerted migration [7] and high-entropy site-energy overlap [8] explain specific families but are not computed per path. Saravanan and Mo recently introduced the distance-contraction descriptor Δd, the largest reduction in the mobile ion's nearest-neighbour distance at the transition state relative to the end sites, and showed that it transfers across Li, Na, K and Mg chemistries [1]. Its strength in that benchmark, however, is obtained with the transition-state (TS) position taken from UMA-based climbing-image NEB calculations [1, 3]; in screening, the TS is instead predicted by minimising Δd along a geometric path.</p>
<p>This work uses the public data of Ref. [1] to answer three questions: (i) which physical information is missing from Δd; (ii) whether a descriptor that needs no NEB can match the NEB-based Δd on the same barriers; and (iii) whether any advantage carries over to independent transport data. Throughout, parameters were frozen on development data and tested on held-out data under pre-registered decision rules; post hoc analyses are labelled as such.</p>

<h2>2. Data</h2>
<p><b>UMA-NEB barriers.</b> The figshare record of Ref. [1] provides seven CI-NEB images and energies for 3,195 paths in 383 structures (Li 176, K 101, Na 67, Mg 38 structures). After excluding paths with ambiguous ion assignment or unphysical intermediate contacts, 3,179 paths in 382 structures remain. The target is the kinetically resolved activation barrier E<sub>KRA</sub> = E<sub>TS</sub> − (E<sub>IS</sub> + E<sub>FS</sub>)/2 [4], computed from the image energies. For symmetric hops it coincides with the published values; for asymmetric hops the published E<sub>KRA</sub> differs, so comparisons with the authors' descriptor values (supplementary table S1) are restricted to the 209 structures whose barrier sets agree (the <i>discovery subset</i>, 822 paths). Supplementary table S4 provides structure-level three-dimensional (3D) percolation barriers, 113 of which overlap our structures. On 12 paths with DFT-NEB references (table S6), UMA and DFT barriers agree with Spearman ρ = 0.98.</p>
<p><b>Independent transport data.</b> From the Materials Cloud archive of Kahle, Marcolongo and Marzari [2] we extracted, by byte-range reading of the AiiDA export, 122 relaxed starting structures and the first-principles MD Li diffusion coefficients; 121 have D(1000 K), of which 36 show no measurable diffusion (D ≤ 0). The archive does not contain the ~900-material pinball screening.</p>

<h2>3. Methods</h2>
<h3>3.1 Descriptor variants</h3>
<p>We compare four forms of Δd: (a) the authors' value at the NEB TS (S1); (b) a straight-path NEB-free variant, Δd<sub>lin</sub>, with the framework fixed at the initial state and references equal to nearest-neighbour distances at the end sites; (c) the authors' screening Δd, obtained with a bitwise-exact port of their public code that is about 400 times faster [1] (structures handled with pymatgen [9]), mapped onto NEB paths by endpoint and hop-vector matching (75% of paths matched); and (d) the structural percolation Δd<sub>3D</sub>. The electrostatic term is E<sub>c</sub>(x) = Σ<sub>j∈cations</sub> q<sub>j</sub> erfc(r<sub>j</sub>/ρ)/r<sub>j</sub> with formal oxidation states q<sub>j</sub> (exact fast oxidation-state assignment), including other mobile ions.</p>
<h3>3.2 The electrostatic–steric barrier (ESB)</h3>
<p>With the mobile ion removed from the relaxed vacancy cell, the surrogate energy at position x is</p>
<div class="eq">E(x) = q<sub>m</sub> Σ<sub>j∈cations</sub> q<sub>j</sub> erfc(r<sub>j</sub>/ρ) / r<sub>j</sub> &nbsp;+&nbsp; λ Σ<sub>j</sub> max(0, d<sup>eq</sup><sub>j</sub> − r<sub>j</sub>)<sup>2</sup>,</div>
<p>where q<sub>m</sub> is the mobile-ion charge, r<sub>j</sub> the distance to atom j, and d<sup>eq</sup><sub>j</sub> the mean end-site distance to neighbours of the same element within the element-specific cutoffs of Ref. [1]. The straight hop is cut into slices perpendicular to the hop direction; on each slice E is minimised over in-plane offsets up to 1.5 Å, and ΔE<sub>ES</sub> = max<sub>slices</sub> min<sub>plane</sub> E − [E(x<sub>IS</sub>) + E(x<sub>FS</sub>)]/2. The two parameters were selected on development data from a grid of 48 combinations (ρ ∈ {{1.5, 2, 3}} Å; two reference definitions; λ ∈ {{0 … ∞}}) and frozen at ρ = {s15['frozen'].split('_')[1][1:]} Å, d<sup>eq</sup> references, λ = 0.1. A vectorised implementation agrees with the reference implementation at ρ = 0.998 over all 3,179 paths and takes well under a second per path; no NEB, MLIP or DFT calculation is involved. Structure-level ΔE<sub>ES,3D</sub> is the smallest threshold at which hops with ΔE<sub>ES</sub> below it form a 3D periodic network (periodic union-find with cycle-rank test).</p>
<h3>3.3 Splits and statistics</h3>
<p>Paths were split by structure into a discovery subset (the 209 matched structures), a development split (discovery plus a random half of the remaining structures) and a held-out final split (the other half), with parameters frozen before the final split was evaluated. We report Spearman ρ, macro-averaged AUC-PR for low-barrier classification (0.5 eV for Li/Na/K and 1.5 eV for Mg, as in Ref. [1]), rank-residual partial Spearman correlations, grouped (by structure) five-fold cross-validated logistic models, and structure-level bootstrap intervals.</p>

<h2>4. Results</h2>
<h3>4.1 What Δd misses</h3>
<p>On the discovery subset, the true NEB channel expansion, a direct measure of lattice relaxation, adds little beyond Δd: partial ρ is 0.09–0.24 and the cross-validated AUC-PR changes by −1.2 to +2.2 points. A post hoc screen of every S1 descriptor (188 tests) instead singles out the BVSE cation term, whose partial ρ given Δd is {f2(bv['Li'])} (Li), {f2(bv['Na'])} (Na), {f2(bv['K'])} (K) and {f2(bv['Mg'])} (Mg). Δd thus misses charge-weighted repulsion from framework cations rather than lattice response.</p>
<h3>4.2 Confirmation of the cation-repulsion signal</h3>
<p>The straight-path Coulomb term E<sub>c,lin</sub> was then tested on structures not used in the screen (Table 1). The pre-registered criterion (partial ρ &gt; 0 and an AUC-PR gain ≥ 2 in at least three ions) was met in all four ions, both NEB-free and at the NEB TS. Ablations show that accumulation over many cations carries most of the rank information (partial ρ {abl_c.partial.min():.2f}–{abl_c.partial.max():.2f} with unit charges), while the nearest charged cation alone is weaker ({abl_n.partial.min():.2f}–{abl_n.partial.max():.2f}); charge weighting further improves classification.</p>
<div class="tbl"><table><thead>{tr(['Ion', 'Structures / paths', 'Partial ρ (NEB-free)', 'AUC-PR Δd<sub>lin</sub> → + E<sub>c</sub>', 'Partial ρ (NEB TS)', 'AUC-PR (NEB TS)'], True)}</thead><tbody>{t1}</tbody></table>
<div class="cap"><b>Table 1.</b> Cation Coulomb repulsion beyond Δd on the confirmation structures. Partial ρ is Spearman ρ(E<sub>c</sub>, E<sub>KRA</sub> | Δd) with 95% structure-bootstrap intervals; AUC-PR from grouped cross-validated logistic models. Here Δd is our implementation, which correlates only 0.46–0.67 with the authors' values; the comparison with the authors' Δd is in Table 3.</div></div>

<h3>4.3 Per-path comparison of ΔE<sub>ES</sub> with Δd</h3>
<figure><img src="fig1_auc.png"><div class="cap"><b>Figure 1.</b> Single-descriptor macro AUC-PR for low-barrier classification. (a) Held-out final split, paths with a matched screening-code value; all descriptors NEB-free. (b) Discovery subset with the authors' NEB-TS Δd and their barriers. The dashed line marks random classification (50). The ESB parameters were selected on a development set that includes this subset, which slightly favours ΔE<sub>ES</sub>.</div></figure>
<p>Against NEB-free baselines on the held-out split, the pre-registered criterion (AUC-PR gain ≥ 5 and a positive ρ-difference interval in at least three ions) was met in all four ions with respect to the authors' screening Δd (Fig. 1a). That baseline turns out to be weak per path, however: it correlates only 0.18–0.59 with the NEB-TS Δd and 0.06–0.55 with the barrier, although its structural Δd<sub>3D</sub> agrees with the authors' published values (ρ = 0.86–0.96). The stricter comparison with Δd<sub>lin</sub> over all held-out paths is given in Table 2: ΔE<sub>ES</sub> is better in every ion; the ρ difference is significant for {sig_rho} and the AUC-PR difference for {sig_auc}. Hop length is a strong baseline on this split, but ΔE<sub>ES</sub> retains partial ρ = 0.33–0.64 beyond it.</p>
<div class="tbl"><table><thead>{tr(['Ion', 'Structures / paths', 'ρ ΔE<sub>ES</sub> / Δd<sub>lin</sub>', 'Δρ 95% CI', 'AUC-PR ΔE<sub>ES</sub> / Δd<sub>lin</sub>', 'ΔAUC 95% CI', 'AUC-PR hop'], True)}</thead><tbody>{t2}</tbody></table>
<div class="cap"><b>Table 2.</b> Held-out final split, all paths: ΔE<sub>ES</sub> versus the NEB-free straight-path Δd. Intervals are 95% structure-bootstrap intervals of the difference (ΔE<sub>ES</sub> minus Δd).</div></div>
<div class="tbl"><table><thead>{tr(['Ion', 'Structures / paths', 'ρ ΔE<sub>ES</sub> / Δd<sub>NEB</sub>', 'Δρ 95% CI', 'AUC-PR ΔE<sub>ES</sub> / Δd<sub>NEB</sub>', 'ΔAUC 95% CI'], True)}</thead><tbody>{t3}</tbody></table>
<div class="cap"><b>Table 3.</b> Discovery subset: NEB-free ΔE<sub>ES</sub> versus the authors' NEB-TS Δd on the authors' barriers (descriptive, since the subset lies in the development data).</div></div>
<p>Relative to the NEB-based Δd, ΔE<sub>ES</sub> is significantly better for K in ρ and indistinguishable for Li, Na and Mg (Table 3). When both are available, adding ΔE<sub>ES</sub> to the NEB-based Δd raises the cross-validated AUC-PR by 0.5 (Li) to 12.5 (K) points. Among all 49 single descriptors on the discovery subset, ΔE<sub>ES</sub> ranks {c2rank}{'st' if c2rank == 1 else 'th'} by mean AUC-PR (Table 4), just ahead of the NEB-TS Δd; the Δd cation component alone (77.3) nearly matches the full Δd, whereas the anion component is weak (64.2), in line with Ref. [1].</p>
<div class="tbl"><table><thead>{tr(['Descriptor', 'Li', 'Na', 'K', 'Mg', 'Mean'], True)}</thead><tbody>{t6}</tbody></table>
<div class="cap"><b>Table 4.</b> The eight best of 49 single descriptors by mean macro AUC-PR on the discovery subset. All entries except ΔE<sub>ES</sub> and hop length require NEB geometry.</div></div>

<h3>4.4 Transition-state location and screening efficiency</h3>
<p>The ΔE<sub>ES</sub> minimax point lies closer to the NEB TS than the straight-path Δd maximum or the hop midpoint in every ion (Table 5); for reference, the NEB TS itself lies 0.38–0.47 Å off the straight line. Ranking paths by ΔE<sub>ES</sub> and computing only the top half by NEB recovers {min(found[i]['C2'] for i in IONS)*100:.0f}–{max(found[i]['C2'] for i in IONS)*100:.0f}% of low-barrier paths, against {min(found[i]['dd_lin'] for i in IONS)*100:.0f}–{max(found[i]['dd_lin'] for i in IONS)*100:.0f}% when ranking by Δd<sub>lin</sub> (Fig. 2).</p>
<figure><img src="fig3_screening.png"><div class="cap"><b>Figure 2.</b> Screening efficiency on the held-out split: share of low-barrier paths recovered when NEB is run only on the top-ranked fraction of paths.</div></figure>
<div class="tbl"><table><thead>{tr(['Ion', 'ΔE<sub>ES</sub>', 'Δd<sub>lin</sub>', 'midpoint', 'NEB TS off-axis'], True)}</thead><tbody>{t5}</tbody></table>
<div class="cap"><b>Table 5.</b> Median distance (Å) between the predicted and the NEB transition-state positions of the mobile ion, over all 3,179 paths.</div></div>

<h3>4.5 Structure-level percolation barriers</h3>
<p>Against the published 3D percolation barriers (S4; n = {a['n']} structures after excluding entries marked as failed and one with a different mobile ion), the pre-registered comparison is a tie: within-ion ρ = {w['C2_3D'][0]:.2f} {ci(w['C2_3D'][1], w['C2_3D'][2])} for ΔE<sub>ES,3D</sub> and {w['dd3D_author'][0]:.2f} {ci(w['dd3D_author'][1], w['dd3D_author'][2])} for the authors' Δd<sub>3D</sub>, a difference of {sgn(prim['point'])} {ci(prim['lo95'], prim['hi95'])} (Table 6, Fig. 3). ΔE<sub>ES</sub> is better for K and Na and Δd for Li; neither ranks the Mg structures.</p>
<div class="tbl"><table><thead>{tr(['Ion', 'n', 'ρ ΔE<sub>ES,3D</sub>', 'ρ Δd<sub>3D</sub>', 'ρ hop<sub>3D</sub>', 'AUC-PR ΔE<sub>ES,3D</sub>', 'AUC-PR Δd<sub>3D</sub>'], True)}</thead><tbody>{t4}</tbody></table>
<div class="cap"><b>Table 6.</b> Structure level: Spearman ρ and macro AUC-PR against the UMA-NEB 3D percolation barrier of Ref. [1].</div></div>
<figure><img src="fig2_structure.png"><div class="cap"><b>Figure 3.</b> Structure-level descriptors against the published 3D percolation barriers. Top row: ΔE<sub>ES,3D</sub>; bottom row: Δd<sub>3D</sub> of Ref. [1].</div></figure>

<h3>4.6 Independent test: first-principles diffusion</h3>
<p>On the Kahle structures with measurable diffusion at 1000 K (n = {k['structures_with_D1000']}), neither structure-level descriptor predicts log D (Table 7, Fig. 4); the pre-registered difference |ρ(ΔE<sub>ES,3D</sub>)| − |ρ(Δd<sub>3D</sub>)| is {sgn(kp['point'])} {ci(kp['lo95'], kp['hi95'])}, and both barrier-type descriptors have the wrong sign. Cross-validated combinations of all four descriptors, including the 36 non-diffusive structures as the slowest tier, also remain at chance level. A post hoc observation that E<sub>c,3D</sub> separates diffusive from non-diffusive structures (ROC-AUC 0.66) did not survive restoring the structures that do not percolate within the hop cutoff, and is not claimed.</p>
<div class="tbl"><table><thead>{tr(['Descriptor', 'ρ vs log D(1000 K) [95% CI]', 'AUC-PR (median split)'], True)}</thead><tbody>{t7}</tbody></table>
<div class="cap"><b>Table 7.</b> External test on first-principles MD diffusion coefficients of Ref. [2].</div></div>
<figure><img src="fig4_kahle.png" style="width:74%"><div class="cap"><b>Figure 4.</b> Structure-level descriptors against first-principles MD diffusion coefficients at 1000 K. Open circles: structures without a 3D network within the hop cutoff, set to the column maximum as pre-registered.</div></figure>

<h2>5. Discussion</h2>
<p>The results locate the gain precisely. Δd measures how tightly the single nearest neighbour of each species is approached; it does not weigh who is approached or how many neighbours act together. A screened Coulomb sum over all cations supplies exactly that information, and combining it with a multi-neighbour steric overlap on a minimax path yields a descriptor that needs no NEB yet performs on par with the NEB-based Δd. Practically, ΔE<sub>ES</sub> is useful where Δd is weakest: the per-path values of the geometric screening Δd are poorly related to the NEB barriers, whereas ΔE<sub>ES</sub> ranks paths well, locates the transition state better and halves the NEB workload at a small loss of low-barrier paths.</p>
<p>The limits are equally clear. ΔE<sub>ES</sub> does not significantly outperform the NEB-based Δd on any pre-registered test; both fail for Mg structure-level barriers and both carry no signal for high-temperature first-principles diffusion. The last result is consistent with the view that diffusion at 1000 K in a pre-screened candidate set is governed by factors beyond static single-hop barriers, such as concerted motion, carrier concentration and lattice dynamics [7], and it cautions against equating benchmark accuracy on computed barriers with predictive power for transport. Further limitations: the barriers come from a machine-learning potential; the 382 structures were selected by the original authors; our barrier definition differs from the published one for asymmetric hops, which dominate the held-out split; one quarter of paths could not be matched to the screening code; the two ESB parameters were chosen on data that overlap the discovery subset; and the external set is small and range-restricted.</p>

<h2>6. Conclusion</h2>
<p>A two-parameter electrostatic–steric surrogate barrier, computed in well under a second per path from the crystal structure and formal charges, matches the transition-state distance-contraction descriptor on the published UMA-NEB benchmark without any NEB calculation, and clearly improves on all NEB-free forms of Δd. The missing ingredient in Δd is cumulative, charge-weighted cation repulsion rather than lattice relaxation. Neither descriptor predicts independent first-principles diffusion, which defines the scope of such geometric descriptors: they are efficient filters for migration-barrier calculations, not substitutes for transport simulations.</p>

<h2>Data and code availability</h2>
<p>All inputs are public: figshare 10.6084/m9.figshare.32221506 and the supplementary information of Ref. [1] (CC BY 4.0), and Materials Cloud 10.24435/materialscloud:vg-ya (CC BY 4.0) [2]. Pre-registration protocols, scripts and result tables for every analysis are kept in the project repository (protocols under <i>experiments/</i>, code under <i>src/</i>).</p>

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
</div>
</body></html>"""


def main():
    d = load(); N = numbers(d)
    fig_auc(N); fig_struct(); fig_screen(N); fig_kahle()
    (OUT/'paper.html').write_text(html(N), encoding='utf-8')
    chrome = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'
    r = subprocess.run([chrome, '--headless=new', '--disable-gpu', '--no-pdf-header-footer', '--print-to-pdf-no-header',
                        f'--print-to-pdf={OUT/"paper.pdf"}', f'file://{OUT/"paper.html"}'], capture_output=True, text=True, timeout=180)
    print('chrome rc', r.returncode, r.stderr[-400:])


if __name__ == '__main__':
    main()
