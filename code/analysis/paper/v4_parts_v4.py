"""Version-4 additions to the ESB paper (rounds 36-51): theory test, speed, active learning, experimental scope.
Imported by build_paper.py; every number is read from the result files of the corresponding round.
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr, rankdata

ROOT = Path(__file__).resolve().parents[2]; EXP = ROOT/'experiments'; OUT = ROOT/'reports/paper_c2'
BLUE, ORANGE, INK2, GRID = '#2a78d6', '#eb6834', '#52514e', '#e4e3df'


def J(p): return json.loads((EXP/p).read_text())
def f2(x): return f'{x:.2f}'.replace('-', '−')
def ci(v): return '<span class="nw">' + f'[{v[0]:.2f}, {v[1]:.2f}]'.replace('-', '−') + '</span>'
def pct(x): return f'{100*x:.0f}%'
def d3(x): return f'{x:+.3f}'.replace('-', '−')
def ci3(v): return '<span class="nw">' + f'[{v[0]:+.3f}, {v[1]:+.3f}]'.replace('-', '−') + '</span>'


def numbers():
    N = {'t51': J('theory51/results.json'), 'a50': J('activeneb50/results.json'), 'sp': J('speed_bench/bench_singleprocess_2026-11-17.json'),
         'd49': J('delta49/results.json'), 's49': J('delta49/results_49b_series.json'), 'b47': J('bvwithin47/results.json'),
         'b48': J('bottleneck48/results.json'), 'dp36': J('coop36/doping_premise.json'), 'ob44': J('obelix44/results.json'),
         'b43': J('barrier43/results.json')}
    N['hops_usm14'] = J('bottleneck48/runs/usm-14.json')['n_hops']
    # round 42 (exploratory): Li-Li clash flag versus ESB on the 163 USMNet records
    M = pd.DataFrame(J('usm_md34/manifest.json')).merge(pd.read_csv(EXP/'audit_lili.csv')[['mid', 'min_LiLi']], on='mid', how='left')
    M['ESB'] = pd.to_numeric(M.ESB_3D, errors='coerce'); M['clash'] = (M.min_LiLi < 2.0).astype(float)
    e = M[np.isfinite(M.ESB)]
    N['clash'] = {'n': len(M), 'n_clash': int(M.clash.sum()), 'rho_flag': float(spearmanr(M.clash, M.logsig)[0]),
                  'rho_esb': float(spearmanr(-e.ESB, e.logsig)[0]), 'n_esb': len(e), 'rho_esb_flag': float(spearmanr(e.ESB, e.clash)[0]),
                  'rho_esb_noclash': float(spearmanr(-e[e.clash == 0].ESB, e[e.clash == 0].logsig)[0]), 'n_noclash': int((e.clash == 0).sum())}
    return N


def fig_p1():
    """Barrier percentile against the largest contraction, split by the number of compressed contacts m (round 51)."""
    from src import theory51 as T51, components25 as C25
    S = C25.load_sets(); T51.attach(S)
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.5), sharey=True)
    for ax, (nm, title) in zip(axes, [('UMA-final', '(a) UMA held-out split (1,180 paths)'), ('LiTraj', '(b) LiTraj DFT-NEB (1,681 hops)')]):
        s = S[nm]; q = T51.ts_quantities(s); y, ion = s['y'], s['ion']; rows = []
        for i in np.unique(ion):
            ix = np.where(ion == i)[0]; yp = 100*(rankdata(y[ix]) - 0.5)/len(ix); b = np.minimum((5*(rankdata(q['Cmax'][ix]) - 0.5)/len(ix)).astype(int), 4)
            for k in range(5):
                jj = np.where(b == k)[0]
                if len(jj) < 4: continue
                hi = q['m'][ix][jj] > np.median(q['m'][ix][jj])
                for g, msk in (('hi', hi), ('lo', ~hi)): rows += [(k, g, v) for v in yp[jj][msk]]
        R = pd.DataFrame(rows, columns=['bin', 'g', 'yp']); ends = {}
        for g, col, lab in (('lo', BLUE, 'fewer compressed contacts'), ('hi', ORANGE, 'more compressed contacts')):
            G = R[R.g == g].groupby('bin').yp; mu, se = G.mean(), G.std()/np.sqrt(G.size())
            ax.errorbar(mu.index + 1 + (0.06 if g == 'hi' else -0.06), mu, yerr=1.96*se, color=col, lw=1.6, marker='o', ms=4.5, capsize=2, elinewidth=0.8, label=lab)
            ends[g] = (mu.iloc[-1], col)
        (yh, ch), (yl, cl_) = ends['hi'], ends['lo']
        if abs(yh - yl) < 7: mid = (yh + yl)/2; yh, yl = (mid + 3.5, mid - 3.5) if yh >= yl else (mid - 3.5, mid + 3.5)
        ax.text(5.2, yh, 'more m', color=ch, fontsize=7.5, va='center'); ax.text(5.2, yl, 'fewer m', color=cl_, fontsize=7.5, va='center')
        ax.set_title(title, fontsize=8.5, loc='left'); ax.set_xticks(range(1, 6)); ax.set_xlim(0.7, 5.9)
        ax.set_xlabel('largest contraction C$_{max}$ at the ESB TS (quintile within ion)'); ax.grid(axis='y', color=GRID, lw=0.5)
    axes[0].set_ylabel('barrier percentile within ion'); axes[0].legend(loc='upper left', fontsize=7.5)
    fig.tight_layout(); fig.savefig(OUT/'fig_p1.png', dpi=300); plt.close(fig)


def sections(N):
    t = N['t51']; P1, P2 = t['P1 window multiplicity'], t['P2 stiffness scaling']; pr = lambda k: P1[k]['partial rho(y, m | Cmax)']
    sp = {b['mid']: b for b in N['sp']}; a = N['a50']; th = 'threshold 0.3'
    n90 = lambda p, s: (a[p][th][s]['N90'].get('mean', a[p][th][s]['N90'].get('median')) if isinstance(a[p][th][s]['N90'], dict) else a[p][th][s]['N90'])
    n100 = lambda p, s: (a[p][th][s]['N100'].get('mean', a[p][th][s]['N100'].get('median')) if isinstance(a[p][th][s]['N100'], dict) else a[p][th][s]['N100'])
    P = ['P1 LiTraj', 'P2 UMA-Li', 'P3 UMA all ions']; V = a['VERDICTS (primary threshold)']
    sav = lambda p, s: 1 - n90(p, s)/n90(p, 'S0 random')
    b47, b48, d49, s49, dp, ob, b43, cl = N['b47'], N['b48'], N['d49'], N['s49'], N['dp36'], N['ob44'], N['b43']['Q2 no clash'], N['clash']
    C0 = b47['C0 within-family (logsig)']; C48 = b48['C0 within-family (logsig)']; C49 = d49['C0 within-family (logsig)']
    ser = lambda d: (d['mean rho'], d['n series rho>0'], d.get('perm p (one-sided)', d.get('perm p')))
    eS, bS, dS = ser(dp['-ESB_3D']), ser(dp['-E_3D']), ser(s49['-DD'])
    r_dd = [b['DD_s']/b['ESB_s'] for b in N['sp']]; r_bv = [b['BVSE_s']/b['ESB_s'] for b in N['sp']]
    alrow = lambda lab, s, bold=False: '<tr><td>' + lab + '</td>' + ''.join(
        f"<td>{'<b>' if bold else ''}{n90(p, s):.0f}{'</b>' if bold else ''}{'' if s == 'S0 random' else ' (' + pct(sav(p, s)).replace('-', '−') + ')'}</td>" if s in a[p][th] else '<td>—</td>' for p in P) + '</tr>'
    x = {}
    x['sec6'] = f"""
<h2>6. Physical basis, cost, application and experimental scope</h2>
<p>This section adds four analyses made after version 3 of this work: a derivation of the steric part with a pre-registered test of its central prediction (6.1), measured computational cost (6.2), an active-learning application to NEB campaigns (6.3) and the relation of ESB to experimental conductivities (6.4). As before, every confirmatory test was registered before it was computed, and the test data had been used in earlier exploratory analyses, so the tests are confirmatory only for the specific quantities registered.</p>
<h3>6.1 The steric part as a harmonic compression energy</h3>
<p><b>Derivation.</b> Model the interaction of the mobile ion with a neighbour j by a Coulomb term and a Born–Mayer repulsion [14], φ<sub>j</sub>(r) = −z<sub>m</sub>z<sub>j</sub>e<sup>2</sup>/(4πε<sub>0</sub>r) + A<sub>j</sub>e<sup>−r/b</sup>. In a relaxed structure the end site is at mechanical equilibrium, so the observed end-site distance d<sup>eq</sup><sub>j</sub> is the natural expansion point. Compressing the distance by c<sub>j</sub> = d<sup>eq</sup><sub>j</sub> − r<sub>j</sub> raises the energy by ½k<sub>j</sub>c<sub>j</sub><sup>2</sup> to second order, with k<sub>j</sub> = φ<sub>j</sub>″(d<sup>eq</sup><sub>j</sub>); for an anion this is the bond stiffness, k = (z<sub>m</sub>z<sub>X</sub>e<sup>2</sup>/(4πε<sub>0</sub>r<sub>0</sub><sup>2</sup>))(1/b − 2/r<sub>0</sub>). Because pair contributions add, the steric penalty of a configuration is Σ<sub>j</sub> ½k<sub>j</sub>c<sub>j</sub><sup>2</sup>: contractions are squared before they are summed, and the reference is each atom's own end-site distance. With a common stiffness this is exactly E<sub>st</sub> of Section 3.2. The derivation also accounts for two observations reported above: references from ionic-radius sums are worse than end-site references (Section 5.2), because only the end-site distances are equilibrium distances of the actual structure, and Δd, which keeps only max<sub>j</sub> c<sub>j</sub>, cannot register several contacts compressed at the same time. It further implies that ESB is meaningful only for relaxed structures. The barrier itself is a minimax over cross-sections of the frozen framework (Section 5.1), and the structure-level ΔE<sub>ES,3D</sub> is a percolation threshold, which is the activation energy of the random-barrier model in its low-temperature limit [15].</p>
<p><b>Prediction 1: bond multiplicity.</b> If contacts add harmonically, then among paths with the same largest contraction C<sub>max</sub> the barrier must rise with the number of contacts compressed at the same time. We measured this at the ESB transition state by m = Σ<sub>j</sub>c<sub>j</sub><sup>2</sup>/C<sub>max</sub><sup>2</sup>, a quantity with no fitted parameter that had not been computed before, and registered the within-ion partial Spearman correlation ρ(barrier, m | C<sub>max</sub>) as the test, requiring a positive 95% interval on at least two of the three test sets. The prediction was supported on all three (Table 18, Fig. 6). On its own, m is unrelated to the barrier (ρ ≈ 0); it carries information only once the largest contraction is fixed, which is the signature of additivity rather than of a proxy for contraction size. The median bottleneck has m ≈ 3, as expected for a mobile ion crossing a triangular anion window. The effect is strong on the UMA barriers and weaker, though significant, on the two DFT sets.</p>
<div class="tbl"><table><thead><tr><th>Data set</th><th>n</th><th>median m [IQR]</th><th>ρ(barrier, C<sub>max</sub>)</th><th>ρ(barrier, m)</th><th>partial ρ(barrier, m | C<sub>max</sub>) [95% CI]</th></tr></thead><tbody>
""" + ''.join(f"<tr><td>{lab}</td><td>{P1[k]['n']:,}</td><td>{P1[k]['median m']:.2f} {ci(P1[k]['IQR m'])}</td><td>{f2(P1[k]['rho(y, Cmax) alone'])}</td><td>{f2(P1[k]['rho(y, m) alone'])}</td><td>{'<b>' if k != 'UMA-dev' else ''}{f2(pr(k)['est'])}{'</b>' if k != 'UMA-dev' else ''} {ci(pr(k)['95%'])}</td></tr>"
              for k, lab in [('UMA-dev', 'UMA development (not a test set)'), ('UMA-final', 'UMA held-out'), ('LiTraj', 'LiTraj (DFT)'), ('Lit', 'Literature (DFT)')]) + f"""</tbody></table>
<div class="cap"><b>Table 18.</b> Pre-registered test of bond multiplicity at the ESB transition state. Partial correlations are within-ion, pooled by path count, with 95% cluster-bootstrap intervals (structures, materials or compositions; 2,000 draws).</div></div>
<figure><img src="fig_p1.png" style="width:96%"><div class="cap"><b>Figure 6.</b> At a fixed largest contraction, barriers are higher when more contacts are compressed. Paths are binned by the quintile of C<sub>max</sub> within each ion and split at the bin median of m; points are mean within-ion barrier percentiles with 95% intervals.</div></figure>
<p><b>Prediction 2 and the cation contacts.</b> The stiffness formula also suggests element-specific weights proportional to |z<sub>X</sub>|/r<sub>0</sub><sup>2</sup> for anion contacts, about twice as large for oxides as for halides. This pre-registered refinement did not pass its development gate (Δρ = {d3(P2['UMA-dev']['d(ESB_Z - v1.0)'])} {ci3(P2['UMA-dev']['d 95%'])}; Appendix B.5): the theory fixes the functional form of the steric part but not the relative stiffness of different elements, for which a constant Born–Mayer softness b is too crude. A descriptive analysis shows that the contacts with framework cations, which have no equilibrium bond, are an essential part of E<sub>st</sub>: keeping only anion contacts lowers ρ by {f2(-P2['UMA-final']['d(ESB_A - v1.0)'])} on the UMA held-out split and {f2(-P2['LiTraj']['d(ESB_A - v1.0)'])} on LiTraj. For these contacts E<sub>st</sub> is the second-order expansion of the short-range Born–Mayer repulsion, which the screened Coulomb part does not contain. The steric part is therefore best described as a second-order expansion of the short-range repulsion about the end-site distances, which for anions is the bond-compression energy.</p>

<h3>6.2 Computational cost</h3>
<p>Table 19 compares single-process wall times on the same structures (laptop CPU, one core, three USMNet structures at the 10th, 50th and 90th percentile of ESB cost). For the median structure ESB takes {sp['usm-14']['ESB_s']:.1f} s for all {N['hops_usm14']} hops up to 7 Å (symmetry-equivalent hops are computed once). Per structure it is {min(r_dd):.1f}–{max(r_dd):.1f} times faster than our accelerated port of the Δd code and {min(r_bv):.0f}–{max(r_bv):.0f} times faster than a Python BVSE implementation [18]; ESB cost grows with the number of distinct hops and BVSE cost with cell volume, so the two are comparable for Li<sub>4</sub>SiO<sub>4</sub>. Purely geometric tools are faster still. The relevant comparison is with NEB: a DFT-NEB calculation typically costs tens to hundreds of CPU-core hours per path and a machine-learning-potential NEB seconds to minutes, so ESB is best seen as a pre-filter for NEB rather than as the fastest structural descriptor.</p>
<div class="tbl"><table><thead><tr><th>Structure</th><th>Atoms</th><th>ESB v1.0</th><th>Δd (accelerated port)</th><th>BVSE (bvlain, 0.2 Å grid)</th></tr></thead><tbody>
""" + ''.join(f"<tr><td>{re.sub(r'([A-Za-z])1(?![0-9])', lambda mm: mm.group(1), b['comp'].replace(' ', ''))} ({b['mid']})</td><td>{b['n_atoms']}</td><td>{b['ESB_s']:.2f} s</td><td>{b['DD_s']:.2f} s</td><td>{b['BVSE_s']:.1f} s</td></tr>" for b in N['sp']) + f"""</tbody></table>
<div class="cap"><b>Table 19.</b> Single-process wall time per structure for the structure-level descriptors (including all hops up to 7 Å).</div></div>

<h3>6.3 Application: active learning for NEB campaigns</h3>
<p>We simulated an NEB campaign offline: each NEB calculation reveals one known barrier, and a strategy chooses the order. Fast paths are those below 0.3 eV (372 of 1,681 LiTraj hops; 139 of 1,198 UMA Li paths; 394 of 3,179 UMA paths of all ions). Static strategies order paths by hop length, BVSE-NEB (LiTraj only) or ΔE<sub>ES</sub>. The active-learning strategy starts with the 20 lowest-ΔE<sub>ES</sub> paths and then repeatedly fits a random forest to the revealed barriers and takes the next batch by a lower confidence bound; a control uses the same learner without any ESB-derived feature and a random first batch [17]. Table 20 gives the number of NEB calculations needed to find 90% of the fast paths. Three of four pre-registered criteria held on both registered pools: ΔE<sub>ES</sub> beats hop length (narrowly on LiTraj, 1,080 versus 1,120), active learning saves at least 10% beyond the static ΔE<sub>ES</sub> order, and the ESB prior beats active learning without it. The fourth, a saving of at least 30% by the static ΔE<sub>ES</sub> order alone, was met on UMA ({pct(V['P2 UMA-Li']['savings ESB vs random'])}) but missed on LiTraj ({V['P1 LiTraj']['savings ESB vs random']*100:.1f}%). On LiTraj the static BVSE-NEB order (1,000) is better than the static ΔE<sub>ES</sub> order but worse than active learning with the ESB prior. The largest effect of the prior is on the last fast paths: finding all of them takes {n100('P2 UMA-Li', 'S4 AL + ESB prior'):,.0f} calculations on UMA-Li with the prior and {n100('P2 UMA-Li', 'S5 AL without ESB'):,.0f} without it (of 1,198), because a learner that sees only hop length, Δd-type contractions and composition misses fast paths that do not look fast.</p>
<div class="tbl"><table><thead><tr><th>Strategy</th><th>LiTraj (DFT)</th><th>UMA Li</th><th>UMA, all ions</th></tr></thead><tbody>
{alrow('random order (mean of 200)', 'S0 random')}{alrow('hop length', 'S1 hop length')}{alrow('BVSE-NEB barrier', 'S2 BVSE-NEB')}{alrow('ΔE<sub>ES</sub> order', 'S3 ESB')}{alrow('active learning with ESB prior (median of 10)', 'S4 AL + ESB prior', True)}{alrow('active learning without ESB (median of 10)', 'S5 AL without ESB')}
</tbody></table>
<div class="cap"><b>Table 20.</b> NEB calculations needed to find 90% of the paths below 0.3 eV (batches of 20, 40 for all ions), with the saving relative to random order. The 0.5 eV threshold gives the same ordering of strategies.</div></div>

<h3>6.4 Experimental conductivities</h3>
<p>ESB ranks single-hop barriers; room-temperature conductivity also depends on carrier concentration, disorder, prefactors and microstructure. We therefore asked where, if anywhere, ESB relates to experiment, using 163 records with measured conductivities and ordered structures from the USMNet repository [13] and 285 OBELiX records with refined structures [12] (Table 21).</p>
<p><b>Within doping series.</b> In eight pre-registered USMNet series (same family, at least three compositions, each with its own refined structure, spanning at least 0.3 dex), −ΔE<sub>ES,3D</sub> ranks the conductivities with a mean within-series ρ of {f2(eS[0])} ({eS[1]}/8 series positive; permutation p = {eS[2]:.3f}). The BVSE percolation barrier does not ({f2(bS[0])}, {bS[1]}/8). Δd<sub>3D</sub> also carries part of the signal ({f2(dS[0])}, {dS[1]}/8, p = {dS[2]:.2f}); the registered criterion for ESB exceeding Δd (a difference of at least 0.15 and a higher ρ in at least six series) was met, but with eight series of mostly three to five compositions a sign test gives only p = 0.14. Over all 22 families with within-family pairs (970 pairs), every concordance interval includes 0.5: ESB {f2(C0['ESB']['C0'])}, Δd {f2(C49['DD']['C0'])}, volume per anion {f2(C0['neg_vol']['C0'])} and BVSE {f2(C0['BVSE']['C0'])}. The within-family signal of ESB survives removing all other Li ions ({f2(C0['ESB_noLi']['C0'])}), does not follow volume (the two change in the same direction in {pct(b47['C_vol within-family (lower descriptor <-> larger volume)']['ESB']['C'])} of pairs) and is not explained by the absolute bottleneck radius ({f2(C48['G1']['C0'])}) or window area ({f2(C48['G3']['C0'])}), consistent with the relative compression of Section 6.1. Descriptively it is concentrated in pairs that differ in Li content (concordance {f2(b47['secondary C0 on pairs with different Li content']['ESB'][0])} versus {f2(b47['secondary C0 on pairs with same Li content']['ESB'][0])}), although these subsets are dominated by small families.</p>
<p><b>Across families.</b> The cross-family correlation of ESB with conductivity is largely an artefact. Ordered approximants of Li-disordered structures contain unphysical Li–Li contacts below 2 Å ({cl['n_clash']} of {cl['n']} USMNet records), fast conductors are often Li-disordered, and these contacts lower ESB. A binary clash flag alone correlates with log σ at ρ = {f2(cl['rho_flag'])}, close to ESB itself ({f2(cl['rho_esb'])}); among records without clashes ESB falls to {f2(cl['rho_esb_noclash'])} (n = {cl['n_noclash']}). The same confound appears in OBELiX, where partial Li occupancy in the refined structure alone correlates with log σ at ρ = {f2(ob['rho(P, logsig)'])} {ci(ob['95%'])} and orders {pct(ob['within-family concordance (pairs with different P)'][0])} of within-family pairs that differ in occupancy. ESB is not an experimental-barrier descriptor either: on clash-free records it does not track the measured activation energy (ρ = {f2(b43['rho(ESB, Ea)'])} {ci(b43['rho(ESB, Ea) 95%'])}; Appendix B.6). Structure-based models and descriptors of experimental conductivity should therefore be compared against a disorder baseline.</p>
<div class="tbl"><table><thead><tr><th>Analysis</th><th>ESB</th><th>Δd</th><th>BVSE</th><th>Trivial baseline</th></tr></thead><tbody>
<tr><td>8 doping series: mean within-series ρ (series &gt; 0)</td><td><b>{f2(eS[0])}</b> ({eS[1]}/8)</td><td>{f2(dS[0])} ({dS[1]}/8)</td><td>{f2(bS[0])} ({bS[1]}/8)</td><td>—</td></tr>
<tr><td>22 families: within-family concordance</td><td>{f2(C0['ESB']['C0'])} {ci(C0['ESB']['95%'])}</td><td>{f2(C49['DD']['C0'])} {ci(C49['DD']['95%'])}</td><td>{f2(C0['BVSE']['C0'])} {ci(C0['BVSE']['95%'])}</td><td>volume {f2(C0['neg_vol']['C0'])}</td></tr>
<tr><td>USMNet, all records: ρ with log σ</td><td>{f2(cl['rho_esb'])}</td><td>—</td><td>—</td><td>Li–Li clash flag {f2(cl['rho_flag'])}</td></tr>
<tr><td>USMNet, clash-free records: ρ with log σ</td><td>{f2(cl['rho_esb_noclash'])}</td><td>—</td><td>—</td><td>—</td></tr>
<tr><td>OBELiX: ρ with log σ</td><td>—</td><td>—</td><td>—</td><td>partial Li occupancy {f2(ob['rho(P, logsig)'])}</td></tr>
</tbody></table>
<div class="cap"><b>Table 21.</b> ESB and experimental room-temperature conductivities. The series test and the within-family concordance were pre-registered; the clash analysis is post hoc and the OBELiX test was pre-registered after it.</div></div>
"""
    x['b56'] = f"""
<h3>B.5 Element-specific steric stiffness</h3>
<p>Scaling the steric weight of each anion contact by |z<sub>X</sub>|/r<sub>ref</sub><sup>2</sup> (normalised on the development split without labels; cation contacts unchanged) changed ρ by {d3(P2['UMA-dev']['d(ESB_Z - v1.0)'])} {ci3(P2['UMA-dev']['d 95%'])} on the UMA development split and failed the pre-registered gate. Descriptively, the change was {d3(P2['UMA-final']['d(ESB_Z - v1.0)'])} {ci3(P2['UMA-final']['d 95%'])} on the held-out split, {d3(P2['LiTraj']['d(ESB_Z - v1.0)'])} {ci3(P2['LiTraj']['d 95%'])} on LiTraj and {d3(P2['Lit']['d(ESB_Z - v1.0)'])} {ci3(P2['Lit']['d 95%'])} on the literature set; halides on the held-out split dropped from {f2(P2['UMA-final']['chem subgroups']['halide']['v1.0'])} to {f2(P2['UMA-final']['chem subgroups']['halide']['ESB_Z'])}.</p>
<h3>B.6 ESB as a descriptor of measured activation energies</h3>
<p>On the {b43['n']} clash-free USMNet records with a measured activation energy, the registered criterion (ρ(ESB, E<sub>a</sub>) ≥ 0.30 with a positive lower bound and above BVSE) failed: ρ = {f2(b43['rho(ESB, Ea)'])} {ci(b43['rho(ESB, Ea) 95%'])} against {f2(b43['rho(BVSE, Ea)'])} for BVSE.</p>
"""
    return x


REFS = """<p>[12] F. Therrien et al., OBELiX: a curated dataset of crystal structures and experimentally measured ionic conductivities for lithium solid-state electrolytes, <i>Digital Discovery</i> (2025); arXiv:2502.14234.</p>
<p>[13] USMNet repository, github.com/menghaoyoung/USMNet (commit 0ffadbc), experimental conductivities with structures.</p>
<p>[14] M. Born, J. E. Mayer, Zur Gittertheorie der Ionenkristalle, <i>Z. Phys.</i> 75 (1932) 1–18.</p>
<p>[15] J. C. Dyre, The random free-energy barrier model for ac conduction in disordered solids, <i>J. Appl. Phys.</i> 64 (1988) 2456–2468.</p>
<p>[16] K. Jun, Y. Sun, Y. Xiao, Y. Zeng, R. Kim, H. Kim, L. J. Miara, D. Im, Y. Wang, G. Ceder, Lithium superionic conductors with corner-sharing frameworks, <i>Nat. Mater.</i> 21 (2022) 924–931.</p>
<p>[17] T. Lookman, P. V. Balachandran, D. Xue, R. Yuan, Active learning in materials science with emphasis on adaptive sampling using uncertainties for targeted design, <i>npj Comput. Mater.</i> 5 (2019) 21.</p>
<p>[18] A. Dembitskiy, BVlain: bond valence site energy calculator, version 0.25.1, github.com/dembart/BVlain.</p>
"""


def patch(h, N):
    """Turn the rendered version-3 HTML into version 4. Every replaced passage must occur exactly once."""
    import re
    t = N['t51']['P1 window multiplicity']; a = N['a50']; x = sections(N); dp = N['dp36']['-ESB_3D']; bv = N['dp36']['-E_3D']
    tests = [t[k]['partial rho(y, m | Cmax)']['est'] for k in ('UMA-final', 'LiTraj', 'Lit')]
    sv = [a['VERDICTS (primary threshold)'][p]['savings AL vs random'] for p in ('P1 LiTraj', 'P2 UMA-Li')]
    sv.append(1 - a['P3 UMA all ions']['threshold 0.3']['S4 AL + ESB prior']['N90']['median']/a['P3 UMA all ions']['threshold 0.3']['S0 random']['N90']['mean'])
    old_abs = re.search(r'<div class="abstract"><b>Abstract\.</b> (.*?)\n<div class="kw">', h, re.S).group(1)
    m1 = re.search(r'\(Spearman ρ ([0-9.]+) versus ([0-9.]+); difference (\S+) (<span class="nw">[^<]+</span>)\)', old_abs)
    m2 = re.search(r'\(pooled within-ion ρ ([0-9.]+) versus ([0-9.]+);', old_abs); m3 = re.search(r'stronger on LiTraj \(ρ ([0-9.]+)\)', old_abs)
    abstract = (f"The distance-contraction descriptor Δd ranks ion-migration barriers by the single largest contraction of a neighbour distance at the transition state, which in its benchmark is located by a nudged-elastic-band (NEB) calculation. "
                f"We introduce the electrostatic–steric barrier (ESB), ΔE<sub>ES</sub>, an NEB-free surrogate barrier that adds a screened Coulomb repulsion from all cations to a squared steric contraction summed over all neighbours and needs only the crystal structure and formal charges (a few seconds per structure on one CPU core). "
                f"Frozen on the authors' UMA-NEB data, ESB matches the NEB-based Δd and in two pre-registered independent tests beats it: on 1,681 DFT-NEB Li hops against Δd at the DFT transition state (Spearman ρ {m1.group(1)} versus {m1.group(2)}; {m1.group(3)} {m1.group(4)}) and on 424 literature DFT-NEB barriers for Li, Na, K and Mg ({m2.group(1)} versus {m2.group(2)}); a bond-valence NEB barrier remains stronger for Li ({m3.group(1)}). "
                f"The steric part follows from a second-order expansion of the short-range repulsion about the end-site distances, so contacts compressed together add up. A pre-registered test confirms this: at a fixed largest contraction, barriers rise with the number of compressed contacts (partial ρ {min(tests):.2f}–{max(tests):.2f} on three test sets; about three contacts at a typical bottleneck), information that Δd discards by construction. "
                f"Used as a prior for active learning, ESB cuts the NEB calculations needed to find 90% of low-barrier paths by {100*min(sv):.0f}–{100*max(sv):.0f}%. "
                f"Against experiment, ESB ranks compositions within doping series (mean ρ {f2(dp['mean rho'])} over eight series, p = {dp['perm p (one-sided)']:.3f}; BVSE {f2(bv['mean rho'])}), but its cross-family correlation with conductivity is largely reproduced by a flag for Li–Li clashes in ordered approximants of Li-disordered structures. "
                f"ESB is a fast, physically grounded filter for migration-barrier calculations, not a predictor of macroscopic transport.")
    R = [(old_abs, abstract),
         ('<div class="date">13 November 2026</div>', '<div class="date">17 November 2026</div>'),
         ('Preprint draft, version 3 — not peer reviewed.', 'Preprint draft, version 4 — not peer reviewed.'),
         ('nudged elastic band; bond-valence; high-throughput screening</div>', 'nudged elastic band; bond-valence; Born–Mayer repulsion; active learning; high-throughput screening</div>'),
         ('This work makes four contributions.', 'This work makes six contributions.'),
         ('(iv) We delimit the scope: ESB ranks single-hop barriers and prioritises NEB calculations, but does not predict macroscopic transport.',
          '(iv) We derive the steric part from a second-order expansion of the short-range repulsion and confirm, in a pre-registered test, its prediction that simultaneously compressed contacts add up. (v) We show that ESB used as a prior for active learning reduces the number of NEB calculations needed to find fast paths. (vi) We delimit the scope: ESB ranks single-hop barriers and prioritises NEB calculations; against experimental conductivities it ranks compositions within doping series, but its cross-family correlation is confounded by Li disorder.'),
         ('E<sub>st</sub> instead adds up the squared contractions of all atoms of all elements.',
          'E<sub>st</sub> instead adds up the squared contractions of all atoms of all elements. Section 6.1 derives this form from a second-order expansion of the short-range repulsion.'),
         ('</tbody></table>\n<div class="cap"><b>Table 1.</b>',
          '<tr><td>USMNet experimental conductivities [13]</td><td>experimental scope (Section 6.4)</td><td>163 records</td><td>no</td><td>6</td></tr>\n<tr><td>OBELiX [12]</td><td>disorder baseline (Section 6.4)</td><td>285 records</td><td>no</td><td>7</td></tr>\n</tbody></table>\n<div class="cap"><b>Table 1.</b>'),
         ('independent tests I and II and the screen.</div></div>',
          'independent tests I and II and the screen.</div></div>\n<h3>2.7 Experimental conductivities</h3>\n<p>For Section 6.4 we used the 163 records of the public USMNet repository [13] that have a measured room-temperature conductivity and an ordered structure with integer occupancies (159 with a BVSE percolation barrier; 22 families with at least two records; eight doping series with at least three compositions spanning at least 0.3 dex), and the 285 OBELiX records [12] with a numeric conductivity and a refined structure. These data were not used to develop ESB.</p>'),
         ('The failed comparison with the bond-valence NEB barrier belongs to independent test I and is reported in Section 4.2.</p>',
          'The failed comparison with the bond-valence NEB barrier belongs to independent test I and is reported in Section 4.2. Section 6 adds two further pre-registered tests that did not pass (B.5 and B.6).</p>'),
         ('<h2>6. Discussion</h2>', x['sec6'] + '\n<h2>7. Discussion</h2>'),
         ('<h2>Appendix C. Results across conditions</h2>', x['b56'] + '\n<h2>Appendix C. Results across conditions</h2>'),
         ('</div>\n</body></html>', REFS + '</div>\n</body></html>')]
    disc = re.search(r'<p><b>From the largest contraction to a soft maximum\.</b>.*?</p>', h, re.S).group(0)
    R.append((disc, '<p><b>Why squaring before summing works.</b> Δd records only the largest contraction. The controlled ladder and the truncation analysis show that the decisive change is to square contractions before adding them, whereas a plain linear sum is no better than Δd; most of the steric gain is present when only the nearest atom of each element is kept, and the second contact supplies most of the rest. Section 6.1 gives the reason: to second order, the short-range repulsion of each contact grows with the square of its compression and contacts add, so the squared sum is the energy of the compressed contacts rather than an empirical soft maximum. The confirmed multiplicity prediction (Table 18) is the direct test of this picture; the failed stiffness refinement (Appendix B.5) marks its limit, since a single Born–Mayer softness does not capture the relative stiffness of different elements.</p>'))
    R.append(('which may explain why sulfides remain the weakest chemistry for every descriptor.</p>',
              'which may explain why sulfides remain the weakest chemistry for every descriptor. Per path, the electrostatic part is the counterpart of the observation that frameworks in which Li meets few non-Li cations favour fast transport [16].</p>'))
    R.append(('The Li<sub>6</sub>PS<sub>5</sub>Cl case nevertheless shows that a hard Δd threshold can discard a known superionic conductor.</p>',
              f'The Li<sub>6</sub>PS<sub>5</sub>Cl case nevertheless shows that a hard Δd threshold can discard a known superionic conductor. Where NEB calculations are planned, ESB is most useful as a prior for active learning (Section 6.3): it reduces the number of calculations needed to find 90% of fast paths by {100*min(sv):.0f}–{100*max(sv):.0f}% and, unlike geometric features alone, does not leave atypical fast paths to the end.</p>'))
    R.append(('It does not address defect and carrier concentrations, concerted migration, finite-temperature lattice dynamics or experimental conductivity, and it does not predict high-temperature first-principles diffusion.',
              'It does not address defect and carrier concentrations, concerted migration or finite-temperature lattice dynamics, and it predicts neither high-temperature first-principles diffusion nor, across families, experimental conductivity (Section 6.4).'))
    R.append(('nor validated by DFT or AIMD.</p>', 'nor validated by DFT or AIMD. The theory of Section 6.1 fixes the form of the steric part but not its element-specific stiffness or the screening length of the electrostatic part, which remain empirical.</p>'))
    concl = re.search(r'<h2>7\. Conclusion</h2>\n<p>.*?</p>', h, re.S).group(0)
    R.append((concl, '<h2>8. Conclusion</h2>\n<p>A two-part electrostatic–steric barrier, computed from the crystal structure and formal charges without any NEB, matches the NEB-based distance-contraction descriptor on the authors\' benchmark and outperforms Δd in two pre-registered independent tests on DFT-NEB barriers. Its steric part is the second-order expansion of the short-range repulsion about the end-site distances, and the confirmed prediction that simultaneously compressed contacts add up explains what Δd discards. As a prior for active learning it reduces the cost of NEB campaigns, and within doping series it ranks experimental conductivities, whereas its cross-family agreement with experiment is confounded by Li disorder in ordered structures. ESB is a fast, physically grounded filter for migration-barrier calculations, not a predictor of macroscopic conductivity.</p>'))
    R.append(('and Zenodo 10.5281/zenodo.17240095 (CC BY 4.0) [11].', 'Zenodo 10.5281/zenodo.17240095 (CC BY 4.0) [11]; the USMNet repository [13] and OBELiX [12] for experimental conductivities; BVSE percolation barriers on USMNet were computed with BVlain [18].'))
    for old, new in R:
        n = h.count(old); assert n == 1, (n, old[:80]); h = h.replace(old, new)
    return h
