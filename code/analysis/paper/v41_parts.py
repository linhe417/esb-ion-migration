"""Version-4.1 revisions of the ESB paper (2026-11-18), applied to the rendered version-4 HTML:
  - Section 3.2 rewritten as a complete, reproducible specification (Algorithm 1) with a worked example (fig_algo.png);
  - related frozen-host surrogates (pinball, 3D corrugation, finite-size ion, BV percolation, migration number);
  - a fairer description of the NEB-free Delta-d of Ref. [1] and of the two ESB parameters;
  - round 51b (P1 robustness to electrostatics and hop length; P1 not blind to the ladder result) and
    round 50b (active learning on held-out UMA structures only);
  - references and figures renumbered in order of first appearance.
Every replaced passage must occur exactly once. Numbers are read from the result files.
"""
import json
import re

import numpy as np
import matplotlib.pyplot as plt

from v4_parts import J, f2, ci, pct, OUT, BLUE, ORANGE, INK2, GRID

EX = {'icsd': '18004', 'path': 51, 'ion': 'Li', 'formula': 'Li<sub>6</sub>BeZrF<sub>12</sub>'}


def numbers41():
    return {'t51': J('theory51/results.json'), 't51b': J('theory51/results_51b.json'),
            'a50': J('activeneb50/results.json'), 'a50b': J('activeneb50/results_50b.json')}


# ----------------------------------------------------------------------------------------------- worked example
def example_hop():
    """Recompute ESB v1.0 for the example hop from scratch (same geometry and terms as rounds 26/51)."""
    from scipy.special import erfc
    from src.novel26 import uma_geom
    from src.c2_fast import NSLICE
    pts, cart, el, rref, q, cat, qm, ion, x0, x1 = uma_geom(EX['icsd'], EX['path'], EX['ion'])
    D = np.maximum(np.linalg.norm(pts[:, None] - cart[None], axis=-1), 1e-3); ok = np.isfinite(rref)
    Eel = qm*(q[cat][None]*erfc(D[:, cat]/1.5)/D[:, cat]).sum(1)
    Est = (np.clip(rref[ok][None] - D[:, ok], 0, None)**2).sum(1)
    E = Eel + 0.1*Est; g = E[2:].reshape(NSLICE, 81); kmin = g.argmin(1); st = int(g.min(1).argmax()); its = 2 + st*81 + int(kmin[st])
    return dict(pts=pts, cart=cart, el=el, q=q, cat=cat, x0=x0, x1=x1, Eel=Eel, Est=Est, E=E, kmin=kmin, st=st, its=its, nsl=NSLICE)


def fig_algo():
    X = example_hop(); pts, cart, el, q, cat, x0, x1, E = X['pts'], X['cart'], X['el'], X['q'], X['cat'], X['x0'], X['x1'], X['E']
    H = x1 - x0; L = np.linalg.norm(H); u = H/L; st, its, kmin, nsl = X['st'], X['its'], X['kmin'], X['nsl']
    s_pl = np.arange(1, nsl + 1)/(nsl + 1); ref = 0.5*(E[0] + E[1]); esb = E[its] - ref
    v = pts[its] - (x0 + s_pl[st]*H); b = v/np.linalg.norm(v); w = np.cross(u, b)
    A, B, W = [(cart - x0) @ ax for ax in (u, b, w)]
    imin = 2 + np.arange(nsl)*81 + kmin; ist = 2 + np.arange(nsl)*81
    fig, ax = plt.subplots(2, 2, figsize=(6.8, 5.2))
    # (a) framework projection
    a = ax[0, 0]; m = (np.abs(W) < 1.8) & (A > -2.2) & (A < L + 2.2) & (np.abs(B) < 3.2)
    an = m & ~cat; ca = m & cat
    a.scatter(A[an], B[an], s=34, facecolors='white', edgecolors=INK2, lw=0.9, zorder=2)
    a.scatter(A[ca], B[ca], s=10 + 14*q[ca], color=BLUE, edgecolors='white', lw=0.5, zorder=2)
    for s in s_pl: a.plot([s*L, s*L], [-1.5, 1.5], color='#b9b7b1', lw=0.6, zorder=1)
    a.plot([0, L], [0, 0], color=INK2, lw=0.8, ls='--', zorder=1)
    PA = np.r_[0, (pts[imin] - x0) @ u, L]; PB = np.r_[0, (pts[imin] - x0) @ b, 0]
    a.plot(PA, PB, color='black', lw=1.2, marker='o', ms=2.6, zorder=3)
    a.scatter([0, L], [0, 0], marker='s', s=30, facecolors='white', edgecolors='black', lw=1.0, zorder=4)
    a.scatter([(pts[its] - x0) @ u], [(pts[its] - x0) @ b], marker='*', s=120, color='black', edgecolors='white', lw=0.6, zorder=5)
    a.set_aspect('equal'); a.set_xlim(-2.2, L + 2.2); a.set_ylim(-3.0, 3.0)
    a.set_xlabel('distance along hop (Å)'); a.set_ylabel('transverse (Å)')
    a.set_title('(a) frozen framework, 7 cross-sections', fontsize=8.5, loc='left')
    # (b) energy along the hop
    a = ax[0, 1]; sx = np.r_[0, s_pl, 1]
    a.plot(sx, np.r_[E[0], E[ist], E[1]] - ref, color=INK2, ls='--', lw=1.0, marker='s', ms=2.8, label='straight-line point')
    a.plot(sx, np.r_[E[0], E[imin], E[1]] - ref, color='black', lw=1.4, marker='o', ms=3.2, label='lowest point of each plane')
    a.axhline(0, color=GRID, lw=0.8)
    a.annotate('', xy=(s_pl[st], esb), xytext=(s_pl[st], 0), arrowprops=dict(arrowstyle='<->', lw=0.8, color='black'))
    a.text(s_pl[st] + 0.03, 0.2*esb, f'ΔE$_{{ES}}$ = {esb:.3f}', fontsize=7.5, va='center')
    a.set_xlabel('fractional position along hop'); a.set_ylabel('E − mean of end sites')
    a.set_title('(b) max over planes of the plane minimum', fontsize=8.5, loc='left'); a.set_ylim(top=1.3*max(E[ist] - ref)); a.legend(fontsize=6.6, loc='upper left', frameon=False)
    a.grid(axis='y', color=GRID, lw=0.5)
    # (c) the bottleneck plane
    a = ax[1, 0]; P = pts[2 + st*81: 2 + (st + 1)*81]; c0 = x0 + s_pl[st]*H
    pb, pw = (P - c0) @ b, (P - c0) @ w; Ap = (cart - c0) @ u; nb = np.abs(Ap) < 1.2
    sc = a.scatter(pb, pw, c=E[2 + st*81: 2 + (st + 1)*81] - ref, cmap='Blues', s=16, edgecolors='none', zorder=2)
    Bc, Wc = (cart - c0) @ b, (cart - c0) @ w; win = nb & (np.abs(Bc) < 3.2) & (np.abs(Wc) < 3.2)
    a.scatter(Bc[win & ~cat], Wc[win & ~cat], s=34, facecolors='white', edgecolors=INK2, lw=0.9, zorder=3)
    a.scatter(Bc[win & cat], Wc[win & cat], s=10 + 14*q[win & cat], color=BLUE, edgecolors='white', lw=0.5, zorder=3)
    a.scatter([(pts[its] - c0) @ b], [(pts[its] - c0) @ w], marker='*', s=120, color='black', edgecolors='white', lw=0.6, zorder=4)
    a.set_aspect('equal'); a.set_xlim(-3.0, 3.0); a.set_ylim(-3.0, 3.0); a.set_xlabel('in-plane (Å)'); a.set_ylabel('in-plane (Å)')
    cb = fig.colorbar(sc, ax=a, fraction=0.046, pad=0.03); cb.set_label('E − mean of end sites', fontsize=7); cb.ax.tick_params(labelsize=6.5)
    a.set_title(f'(c) bottleneck plane (s = {s_pl[st]:.3f}): 81 points', fontsize=8.5, loc='left')
    # (d) the two parts at the plane minima
    a = ax[1, 1]; el_ = X['Eel']; es_ = 0.1*X['Est']
    a.plot(sx, np.r_[el_[0], el_[imin], el_[1]] - 0.5*(el_[0] + el_[1]), color=BLUE, lw=1.4, marker='o', ms=3.0, label='E$_{el}$ (cations)')
    a.plot(sx, np.r_[es_[0], es_[imin], es_[1]] - 0.5*(es_[0] + es_[1]), color=ORANGE, lw=1.4, marker='o', ms=3.0, label='λE$_{st}$ (contractions)')
    a.plot(sx, np.r_[E[0], E[imin], E[1]] - ref, color='black', lw=1.0, label='sum')
    a.axhline(0, color=GRID, lw=0.8); a.grid(axis='y', color=GRID, lw=0.5)
    a.set_xlabel('fractional position along hop'); a.set_ylabel('relative to mean of end sites')
    a.set_title('(d) the two parts along the optimised path', fontsize=8.5, loc='left'); a.set_ylim(top=1.4*esb); a.legend(fontsize=6.4, loc='upper left', ncol=3, frameon=False, columnspacing=0.8, handlelength=1.6)
    for a in ax.flat: a.tick_params(labelsize=7); a.xaxis.label.set_size(7.5); a.yaxis.label.set_size(7.5)
    fig.tight_layout(); fig.savefig(OUT/'fig_algo.png', dpi=300); plt.close(fig)
    return {'esb': float(esb), 'straight': float((E[ist] - ref).max()), 'r_ts': float(np.linalg.norm(v)), 's_ts': float(s_pl[st]), 'L': float(L)}


# ----------------------------------------------------------------------------------------------- Section 3.2
def sec32(ex):
    return f"""<h3>3.2 The electrostatic–steric barrier (ESB)</h3>
<p><b>Model.</b> ESB scores a vacancy hop of a mobile ion m from its site x<sub>IS</sub> to an empty neighbouring site x<sub>FS</sub>. A probe ion is moved through the frozen framework, and a surrogate energy E(x) is evaluated at a fixed set of points between the two sites. Frozen-host energy landscapes of this kind underlie bond-valence site-energy maps [5, 22, 23], the 3D-corrugation descriptor [20], finite-size ion models [21] and the pinball model [19]; ESB differs from them in needing neither an electronic-structure calculation nor fitted pair parameters. It rests on four approximations: (1) the framework is frozen in the end-point structure, with no relaxation around the moving ion; (2) ions are point charges with formal oxidation states; (3) only the repulsion between the mobile ion and the other cations is treated electrostatically, screened to short range; and (4) short-range repulsion is represented by the squared contraction of each neighbour distance relative to the distances seen at the end sites.</p>
<p><b>Part 1: electrostatic repulsion.</b> The first part is a screened Coulomb sum over all cations,</p>
<div class="eq">E<sub>el</sub>(x) = q<sub>m</sub> Σ<sub>j∈cations</sub> q<sub>j</sub> erfc(r<sub>j</sub>/ρ) / r<sub>j</sub>,</div>
<p>where q<sub>m</sub> is the mobile-ion charge, q<sub>j</sub> the formal oxidation state of cation j (other mobile ions included), r<sub>j</sub> its distance from x and ρ a screening length; E<sub>el</sub> = q<sub>m</sub>E<sub>c</sub> with E<sub>c</sub> from Section 3.1. The screening keeps the sum local, but it counts every nearby cation with its charge, so a hop that passes between several highly charged cations costs more than one that passes a single monovalent neighbour at the same distance.</p>
<p><b>Part 2: steric contraction.</b> The second part penalises approach closer than the equilibrium distances seen at the end sites,</p>
<div class="eq">E<sub>st</sub>(x) = Σ<sub>j</sub> max(0, d<sup>eq</sup><sub>j</sub> − r<sub>j</sub>)<sup>2</sup>,</div>
<p>where d<sup>eq</sup><sub>j</sub> is the mean end-site distance to neighbours of the same element as atom j (Algorithm 1, step 4). The term is zero while every neighbour stays at or beyond its equilibrium distance and grows quadratically with each contraction. Δd uses the same references but keeps only the largest linear contraction, taken over the nearest atom of each element; E<sub>st</sub> instead adds up the squared contractions of all atoms of all elements. Section 6.1 derives this form from a second-order expansion of the short-range repulsion.</p>
<p><b>Barrier and units.</b> The two parts are combined as E(x) = E<sub>el</sub>(x) + λE<sub>st</sub>(x), and the barrier takes the kinetically resolved form used for barriers and descriptors in Ref. [1], ΔE<sub>ES</sub> = E(x<sub>TS</sub>) − [E(x<sub>IS</sub>) + E(x<sub>FS</sub>)]/2, where x<sub>TS</sub> is the bottleneck of E on the best path between the end sites (Algorithm 1, steps 5–6). Distances are in Å and charges in units of e, so E is expressed in units of e<sup>2</sup>/(4πε<sub>0</sub>·1 Å) = 14.40 eV and λ in the same unit per Å<sup>2</sup>. Because the framework does not relax and the attraction of the anions is not included, ΔE<sub>ES</sub> is a ranking score rather than a barrier in eV, and only its order is used in this work. The structure-level ΔE<sub>ES,3D</sub> is the smallest barrier threshold at which the hops below it connect into a three-dimensional periodic network (step 8 and Appendix A).</p>
<p><b>Parameters.</b> Unlike Δd, which has no adjustable parameter [1], ESB has two: the screening length ρ and the steric weight λ. Both were selected on the UMA development split from 48 combinations (ρ ∈ {{1.5, 2, 3}} Å; end-site or ionic-radius references; λ ∈ {{0 … ∞}}) and frozen at ρ = 1.5 Å, end-site references and λ = 0.1. The parameters were fixed before any independent test, and the complete specification (version 1.0: parameters, references, path grid, charge assignment, combination rule and code hashes) was written down and hashed before the tests of Sections 4.2, 4.3 and 4.7. Performance is flat around the frozen values (Section 5.2). All other settings in Algorithm 1 were fixed a priori or taken from Ref. [1].</p>
<div class="algo"><p class="algo-h"><b>Algorithm 1.</b> ESB, specification v1.0.</p>
<p><b>Input:</b> an ordered crystal structure with integer occupancies, or the initial and final images of an NEB calculation, and the mobile species m ∈ {{Li, Na, K, Mg}}.</p>
<ol>
<li><b>Charges.</b> Assign formal oxidation states from the composition: the first (most probable) charge-balanced assignment returned by pymatgen's <i>oxi_state_guesses</i> [9], which ranks assignments by their frequency in the ICSD, computed with an exact dynamic-programming re-implementation that returns the same assignment; if no balanced assignment is found, each element takes its most common oxidation state. O, S, Se, Te, N, F, Cl, Br and I are anions; every other element, including the other mobile ions, is a cation. The mobile-ion charge q<sub>m</sub> is 1 for Li, Na and K and 2 for Mg.</li>
<li><b>Hops.</b> NEB data: x<sub>IS</sub> and x<sub>FS</sub> are the positions, in the initial and final images, of the mobile ion that moves furthest between them. Crystal structures: every pair of mobile-ion sites up to 7 Å apart, including periodic images (the default of Ref. [1]); hops whose end sites belong to the same pair of crystallographic orbits (spglib through pymatgen, tolerance 0.01 Å), whose lengths agree to 0.001 Å and whose surroundings agree (third to eighth nearest-atom distances from the hop midpoint, to 0.01 Å) are treated as equivalent and computed once.</li>
<li><b>Framework.</b> Remove the migrating ion and, in a crystal structure, also the ion on the destination site, so that both end sites are empty (vacancy mechanism); the initial NEB image already has an empty destination. All other atoms, including the other mobile ions, keep their positions; nothing is relaxed. Keep the atoms, with periodic images, within L/2 + 8 Å of the hop midpoint (L, hop length).</li>
<li><b>References.</b> For each element e, d<sup>eq</sup><sub>e</sub> is the mean of the distances from x<sub>IS</sub> and from x<sub>FS</sub> to all atoms of e within the first-neighbour cut-off r<sub>c</sub>(m, e) of Table S5 of Ref. [1] (both end sites pooled). Every atom of element e uses d<sup>eq</sup><sub>e</sub>; elements without a cut-off, or without a neighbour inside it, do not enter E<sub>st</sub>.</li>
<li><b>Path grid.</b> Let u be the hop direction and e<sub>1</sub>, e<sub>2</sub> two unit vectors orthogonal to u and to each other. Cut the straight hop by seven planes at fractions s = 1/8, 2/8, …, 7/8. On each plane evaluate E at 81 points: the straight-line point and the offsets r(cos θ e<sub>1</sub> + sin θ e<sub>2</sub>) with r = 0.15, 0.30, …, 1.50 Å and θ = 0°, 45°, …, 315°. With the two end sites this makes 569 evaluations.</li>
<li><b>Transition state.</b> On each plane k take the lowest value E<sub>k</sub><sup>min</sup>. The bottleneck is the plane with the highest E<sub>k</sub><sup>min</sup>, and its minimising point is x<sub>TS</sub>.</li>
<li><b>Barrier.</b> ΔE<sub>ES</sub> = E(x<sub>TS</sub>) − [E(x<sub>IS</sub>) + E(x<sub>FS</sub>)]/2.</li>
<li><b>Structure level.</b> Sort the hops by ΔE<sub>ES</sub> and add them one by one to a periodic union-find structure of the mobile-ion sites (Appendix A). ΔE<sub>ES,3D</sub> is the ΔE<sub>ES</sub> of the hop at which the network first percolates in three dimensions; structures that do not percolate within 7 Å are flagged.</li>
</ol>
<p><b>Output:</b> ΔE<sub>ES</sub> and x<sub>TS</sub> for every hop, and ΔE<sub>ES,3D</sub> for the structure.</p></div>
<p><b>Worked example.</b> Fig. 99 follows Algorithm 1 for a Li vacancy hop in {EX['formula']} (ICSD {EX['icsd']}, UMA held-out split; hop length {ex['L']:.2f} Å, UMA-NEB barrier 0.41 eV). The straight line passes close to a fluoride ion, and the lowest crossing of the bottleneck plane lies {ex['r_ts']:.2f} Å off the line, on the side away from that ion. The optimised path gives ΔE<sub>ES</sub> = {ex['esb']:.3f}, about half the straight-path value of {ex['straight']:.3f}; in this fluoride the steric part makes up most of the barrier, whereas the electrostatic part changes little along the path.</p>
<figure><img src="fig_algo.png" style="width:92%"><div class="cap"><b>Figure 99.</b> ESB computed step by step for one hop (Li vacancy hop in {EX['formula']}, ICSD {EX['icsd']}). (a) Framework atoms within 1.8 Å of the plane that contains the hop and x<sub>TS</sub>, projected onto that plane: anions (open circles), cations (filled, larger for higher charge), end sites (squares), the seven cross-sections (grey lines), the lowest point of each (black dots, joined) and x<sub>TS</sub> (star). (b) E relative to the mean of the two end sites at the straight-line point (dashed) and at the lowest point (solid) of each plane; ΔE<sub>ES</sub> is the highest plane minimum. (c) The 81 points of the bottleneck plane coloured by E, with the atoms within 1.2 Å of the plane. (d) The electrostatic and weighted steric parts at the plane minima. Energies in units of e<sup>2</sup>/(4πε<sub>0</sub>·1 Å).</div></figure>
<p><b>Numerical checks and cost.</b> The local cut-off of step 3 is exact for the steric part, since no first-neighbour cut-off in Table S5 of Ref. [1] exceeds 5.0 Å while every omitted atom is more than 6.5 Å from every grid point; for the electrostatic part each omitted cation contributes less than 1.4 × 10<sup>−10</sup> per unit charge. The 7 × 81 grid reproduces an earlier, finer grid of 11 planes × 181 points with Spearman ρ = 0.998 over all 3,179 UMA paths. A hop takes well under a second in vectorised NumPy, and a structure with 560 hops up to 7 Å about 4 s on one CPU core (Section 6.2). No NEB, MLIP or DFT calculation is involved; Section 4.5 removes each part in turn, and Section 5 examines the path search and the parameter values.</p>
"""


# ----------------------------------------------------------------------------------------------- Section 6.1 and 6.3
def p1_block(N):
    P1 = N['t51']['P1 window multiplicity']; B = N['t51b']; pr = lambda k: P1[k]['partial rho(y, m | Cmax)']
    m1 = lambda k: B[k]['M1 partial rho(y, m | Cmax, Ecb, hop)']
    rows = ''.join(f"<tr><td>{lab}</td><td>{P1[k]['n']:,}</td><td>{P1[k]['median m']:.2f} {ci(P1[k]['IQR m'])}</td><td>{f2(P1[k]['rho(y, Cmax) alone'])}</td><td>{f2(P1[k]['rho(y, m) alone'])}</td>"
                   f"<td>{'<b>' if k != 'UMA-dev' else ''}{f2(pr(k)['est'])}{'</b>' if k != 'UMA-dev' else ''} {ci(pr(k)['95%'])}</td><td>{f2(m1(k)['est'])} {ci(m1(k)['95%'])}</td></tr>"
                   for k, lab in [('UMA-dev', 'UMA development (not a test set)'), ('UMA-final', 'UMA held-out'), ('LiTraj', 'LiTraj (DFT)'), ('Lit', 'Literature (DFT)')])
    return f"""<p><b>Prediction 1: bond multiplicity.</b> If contacts add harmonically, then among paths with the same largest contraction C<sub>max</sub> the barrier must rise with the number of contacts compressed at the same time. We measured this at the ESB transition state by m = Σ<sub>j</sub>c<sub>j</sub><sup>2</sup>/C<sub>max</sub><sup>2</sup>, a quantity with no fitted parameter, and registered the within-ion partial Spearman correlation ρ(barrier, m | C<sub>max</sub>) as the test, requiring a positive 95% interval on at least two of the three test sets. The prediction was supported on all three (Table 18, Fig. 6). On its own, m is unrelated to the barrier (ρ ≈ 0); it carries information only once the largest contraction is fixed, which is the signature of additivity rather than of a proxy for contraction size. The median bottleneck has m ≈ 3, as expected for a mobile ion crossing a triangular anion window. The effect is strong on the UMA barriers and weaker, though significant, on the two DFT sets.</p>
<div class="tbl"><table><thead><tr><th>Data set</th><th>n</th><th>median m [IQR]</th><th>ρ(barrier, C<sub>max</sub>)</th><th>ρ(barrier, m)</th><th>partial ρ(barrier, m | C<sub>max</sub>) [95% CI]</th><th>also given E<sub>el</sub> and hop length [95% CI]</th></tr></thead><tbody>
{rows}</tbody></table>
<div class="cap"><b>Table 18.</b> Pre-registered test of bond multiplicity at the ESB transition state. Partial correlations are within-ion, pooled by path count, with 95% cluster-bootstrap intervals (structures, materials or compositions; 2,000 draws). The last column is a pre-registered follow-up that also controls for the electrostatic part of ESB at the transition state and for hop length.</div></div>
<p><b>Robustness and independence.</b> Two qualifications apply. First, the derivation was written after the controlled ladder (Section 4.4) had shown that squaring contractions before summing them is the decisive step, so the prediction is not blind to that finding; it is new in the quantity tested, m, which had not been computed before. Second, m might stand in for the electrostatic environment or the hop length. In a pre-registered follow-up that also controls for both, the effect remains on the UMA held-out split ({f2(m1('UMA-final')['est'])} {ci(m1('UMA-final')['95%'])}) and on LiTraj ({f2(m1('LiTraj')['est'])} {ci(m1('LiTraj')['95%'])}), but vanishes on the literature set ({f2(m1('Lit')['est'])} {ci(m1('Lit')['95%'])}), where m follows the electrostatic part (within-ion partial ρ {f2(B['Lit']['descriptive: rho(m, Ecb | Cmax) within-ion pooled'])} given C<sub>max</sub>). The multiplicity effect is therefore robust by the registered rule (two of three test sets), but on the heterogeneous literature barriers it cannot be separated from electrostatics.</p>
"""


def al_block(N):
    a, b = N['a50'], N['a50b']; th = 'threshold 0.3'
    def val(p, s, q='N90'):
        src = a if p.startswith('P1') else b; r = src[p][th].get(s)
        if r is None: return None
        x = r[q]; return x.get('mean', x.get('median')) if isinstance(x, dict) else x
    P = ['P1 LiTraj', 'P2f UMA-final Li', 'P3f UMA-final all ions']
    sav = lambda p, s: 1 - val(p, s)/val(p, 'S0 random')
    def row(lab, s, bold=False):
        cells = ''
        for p in P:
            v = val(p, s)
            if v is None: cells += '<td>—</td>'; continue
            t = f"{v:,.0f}"; t = f'<b>{t}</b>' if bold else t
            cells += f"<td>{t}{'' if s == 'S0 random' else ' (' + pct(sav(p, s)).replace('-', '−') + ')'}</td>"
        return f'<tr><td>{lab}</td>{cells}</tr>'
    rf = b['P2f UMA-final Li']; rfa = b['P3f UMA-final all ions']; full = a['P2 UMA-Li'][th]
    n100 = lambda d, s: (d[s]['N100'].get('median', d[s]['N100'].get('mean')) if isinstance(d[s]['N100'], dict) else d[s]['N100'])
    lt = a['VERDICTS (primary threshold)']['P1 LiTraj']['savings ESB vs random']
    return f"""<h3>6.3 Application: active learning for NEB campaigns</h3>
<p>We simulated an NEB campaign offline: each NEB calculation reveals one known barrier, and a strategy chooses the order. Fast paths are those below 0.3 eV. The registered pools were the LiTraj hops (372 fast of 1,681) and the UMA Li paths. Because the ESB parameters were selected on the UMA development split, we report UMA results on the held-out structures only, as registered in a follow-up before it was computed ({rf['n fast <0.3']} fast of {rf['n paths']} Li paths; {rfa['n fast <0.3']} of {rfa['n paths']:,} paths of all ions). Static strategies order paths by hop length, BVSE-NEB (LiTraj only) or ΔE<sub>ES</sub>. The active-learning strategy starts with the 20 lowest-ΔE<sub>ES</sub> paths and then repeatedly fits a random forest to the revealed barriers and takes the next batch by a lower confidence bound; a control uses the same learner without any ESB-derived feature and with a random first batch [17]. Table 20 gives the number of NEB calculations needed to find 90% of the fast paths.</p>
<p>Active learning with the ESB prior needed {val(P[0], 'S4 AL + ESB prior'):,.0f} calculations on LiTraj and {val(P[1], 'S4 AL + ESB prior'):,.0f} on the held-out UMA Li paths, {pct(sav(P[0], 'S4 AL + ESB prior'))} and {pct(sav(P[1], 'S4 AL + ESB prior'))} fewer than random order and fewer than the same learner without ESB features ({val(P[0], 'S5 AL without ESB'):,.0f} and {val(P[1], 'S5 AL without ESB'):,.0f}). The static ΔE<sub>ES</sub> order alone saved {lt*100:.1f}% on LiTraj, narrowly missing the registered 30%, and {pct(sav(P[1], 'S3 ESB'))} on the held-out UMA Li paths, where it tied with hop length ({val(P[1], 'S3 ESB'):,.0f} each). On LiTraj the static BVSE-NEB order ({val(P[0], 'S2 BVSE-NEB'):,.0f}) is better than the static ΔE<sub>ES</sub> order but worse than active learning with the ESB prior. On the full UMA pool, which contains the development structures, the gains were larger ({pct(1 - full['S4 AL + ESB prior']['N90']['median']/full['S0 random']['N90']['mean'])} for Li), and finding all fast Li paths took {n100(full, 'S4 AL + ESB prior'):,.0f} calculations with the prior against {n100(full, 'S5 AL without ESB'):,.0f} without it; on the held-out structures this difference shrinks to {n100(rf[th], 'S4 AL + ESB prior'):,.0f} versus {n100(rf[th], 'S5 AL without ESB'):,.0f}, so the full-pool figures overstate the benefit.</p>
<div class="tbl"><table><thead><tr><th>Strategy</th><th>LiTraj (DFT)</th><th>UMA held-out, Li</th><th>UMA held-out, all ions</th></tr></thead><tbody>
{row('random order (mean of 200)', 'S0 random')}{row('hop length', 'S1 hop length')}{row('BVSE-NEB barrier', 'S2 BVSE-NEB')}{row('ΔE<sub>ES</sub> order', 'S3 ESB')}{row('active learning with ESB prior (median of 10)', 'S4 AL + ESB prior', True)}{row('active learning without ESB (median of 10)', 'S5 AL without ESB')}
</tbody></table>
<div class="cap"><b>Table 20.</b> NEB calculations needed to find 90% of the paths below 0.3 eV (batches of 20, 40 for all ions), with the saving relative to random order. UMA pools are restricted to the held-out structures because the ESB parameters were selected on the development split. At a 0.5 eV threshold, active learning with the ESB prior again needs the fewest calculations in every pool.</div></div>

"""


REFS41 = """<p>[19] L. Kahle, A. Marcolongo, N. Marzari, Modeling lithium-ion solid-state electrolytes with a pinball model, <i>Phys. Rev. Mater.</i> 2 (2018) 065405, doi:10.1103/PhysRevMaterials.2.065405.</p>
<p>[20] A. France-Lanord, R. Asahi, B. Leblanc, J. Lee, E. Wimmer, Highly efficient evaluation of diffusion networks in Li ionic conductors using a 3D-corrugation descriptor, <i>Sci. Rep.</i> 9 (2019) 15123, doi:10.1038/s41598-019-51585-z.</p>
<p>[21] N. E. R. Zimmermann et al., Electrostatic estimation of intercalant jump-diffusion barriers using finite-size ion models, <i>J. Phys. Chem. Lett.</i> 9 (2018) 628–634, doi:10.1021/acs.jpclett.7b03199.</p>
<p>[22] M. Nakayama, M. Kimura, R. Jalem, T. Kasuga, Efficient automatic screening for Li ion conductive inorganic oxides with bond valence pathway models and percolation algorithm, <i>Jpn. J. Appl. Phys.</i> 55 (2016) 01AH05, doi:10.7567/JJAP.55.01AH05.</p>
<p>[23] R. Xiao, H. Li, L. Chen, High-throughput design and optimization of fast lithium ion conductors by the combination of bond-valence method and density functional theory, <i>Sci. Rep.</i> 5 (2015) 14227, doi:10.1038/srep14227.</p>
<p>[24] M. Sotoudeh, A. Groß, Descriptor and scaling relations for ion mobility in crystalline solids, <i>JACS Au</i> 2 (2022) 463–471, doi:10.1021/jacsau.1c00505.</p>
"""

CSS41 = """.algo { border: 0.6pt solid #444; padding: 4pt 9pt 2pt; margin: 6pt 0 8pt; font-size: 9.2pt; break-inside: avoid; }
.algo p { margin: 0 0 3pt; } .algo ol { margin: 2pt 0 3pt 0; padding-left: 16pt; } .algo li { margin-bottom: 2.5pt; text-align: justify; }
</style>"""


# ----------------------------------------------------------------------------------------------- renumbering
def renumber_figures(h):
    caps = [int(x) for x in re.findall(r'<b>Figure (\d+)\.</b>', h)]
    mp = {old: new for new, old in enumerate(caps, 1)}; assert len(mp) == len(caps), caps
    out = re.sub(r'(Figs?\.\s|Figure\s)(\d+)(?=[a-z]?\b)', lambda mm: mm.group(1) + str(mp[int(mm.group(2))]), h)
    return out, mp


def renumber_refs(h):
    i = h.index('<h2>References</h2>'); body, refs = h[:i], h[i:]
    css = re.search(r'<style>.*?</style>', body, re.S); pat = re.compile(r'\[(\d+(?:, \d+)*)\]')
    order = []
    for mm in pat.finditer(body, css.end()):
        for n in map(int, mm.group(1).split(', ')):
            if n not in order: order.append(n)
    entries = dict((int(n), t) for n, t in re.findall(r'<p>\[(\d+)\] (.*?)</p>', refs, re.S))
    missing = [n for n in order if n not in entries]; assert not missing, missing
    uncited = [n for n in sorted(entries) if n not in order]; order += uncited
    mp = {old: new for new, old in enumerate(order, 1)}
    body = body[:css.end()] + pat.sub(lambda mm: '[' + ', '.join(str(x) for x in sorted(mp[int(n)] for n in mm.group(1).split(', '))) + ']', body[css.end():])
    blk = ''.join(f'<p>[{mp[n]}] {entries[n]}</p>\n' for n in order)
    refs = re.sub(r'(<div class="refs">\n).*?(</div>\n</body></html>)', lambda mm: mm.group(1) + blk + mm.group(2), refs, flags=re.S)
    return body + refs, mp, uncited


# ----------------------------------------------------------------------------------------------- patch
def patch41(h, N, ex):
    B = N['t51b']; b = N['a50b']; a = N['a50']; th = 'threshold 0.3'
    sv_lt = a['VERDICTS (primary threshold)']['P1 LiTraj']['savings AL vs random']
    sv_um = b['P2f UMA-final Li']['verdicts (primary threshold)']['savings AL vs random']
    al = lambda d, s: d[s]['N90']['median']
    vs_no = [1 - al(a['P1 LiTraj'][th], 'S4 AL + ESB prior')/al(a['P1 LiTraj'][th], 'S5 AL without ESB'),
             1 - al(b['P2f UMA-final Li'][th], 'S4 AL + ESB prior')/al(b['P2f UMA-final Li'][th], 'S5 AL without ESB')]
    m1 = lambda k: B[k]['M1 partial rho(y, m | Cmax, Ecb, hop)']['est']
    R = []
    # front matter and abstract
    R.append(('<div class="date">17 November 2026</div>', '<div class="date">18 November 2026</div>'))
    R.append(('Preprint draft, version 4 — not peer reviewed.', 'Preprint draft, version 4.1 — not peer reviewed.'))
    R.append(('needs only the crystal structure and formal charges (a few seconds per structure on one CPU core). ',
              'needs only the crystal structure and formal charges (a few seconds per structure on one CPU core; Algorithm 1 specifies every step). '))
    R.append(('A pre-registered test confirms this: at a fixed largest contraction, barriers rise with the number of compressed contacts',
              'A pre-registered test supports this: at a fixed largest contraction, barriers rise with the number of compressed contacts'))
    R.append(('information that Δd discards by construction. ',
              f'information that Δd discards by construction; with the electrostatic part and hop length also controlled, the effect remains on two of the three sets ({min(m1("UMA-final"), m1("LiTraj")):.2f}–{max(m1("UMA-final"), m1("LiTraj")):.2f}). '))
    R.append((re.search(r'Used as a prior for active learning, ESB cuts the NEB calculations needed to find 90% of low-barrier paths by \d+–\d+%\. ', h).group(0),
              f'Used as a prior for active learning, ESB cuts the NEB calculations needed to find 90% of low-barrier paths by {100*sv_lt:.0f}% on LiTraj and {100*sv_um:.0f}% on held-out UMA structures relative to random order. '))
    # introduction
    R.append(('Its benchmark accuracy, however, is obtained with the transition-state (TS) position taken from UMA-based climbing-image NEB calculations [1, 3].</p>',
              'Its benchmark accuracy, however, is obtained with the transition-state (TS) position taken from UMA-based climbing-image NEB calculations [1, 3]. Ref. [1] also defines an NEB-free variant that predicts the path by minimising Δd in the host framework and reports a similar classification score (macro AUC-PR of about 80) on its own data; Sections 4.1–4.3 test this variant on held-out and independent barriers.</p>\n'
              '<p>Frozen-host energy landscapes offer a second route to NEB-free barriers. Bond-valence site-energy maps combine a Morse-type bond term with a screened Coulomb repulsion between the mobile ion and the other cations and take the barrier as the percolation threshold of the landscape [5, 22, 23]. The 3D-corrugation descriptor adds a Born–Mayer repulsion with anion-specific fitted parameters to the electrostatic potential from a single DFT calculation and analyses its percolation on a grid [20]; finite-size ion models evaluate the DFT electrostatic potential along an elastic band [21]; and the pinball model runs molecular dynamics of Li in the frozen charge density of the host with four fitted scaling factors [19]. At the other extreme, composition-level descriptors built from ionic radii, oxidation states and electronegativities follow scaling relations within material classes [24]. ESB, introduced here, sits between Δd and these landscapes. Like the landscapes it adds a screened electrostatic repulsion to a short-range term, but it needs neither an electronic-structure calculation nor fitted pair parameters, because the short-range term is referenced to distances in the structure itself, as in Δd; and it scores each hop separately on a fixed set of cross-sections, so that the transition state of every hop is located explicitly.</p>'))
    R.append(('Saravanan and Mo recently introduced', 'Saravanan et al. recently introduced'))
    R.append(('(i) We construct ESB, a two-part surrogate barrier that needs no NEB, and show',
              '(i) We construct ESB, a two-part surrogate barrier that needs no NEB and has two adjustable parameters (Δd has none), fixed on development data before any test, specify its computation completely (Algorithm 1), and show'))
    R.append(('(iv) We derive the steric part from a second-order expansion of the short-range repulsion and confirm, in a pre-registered test, its prediction that simultaneously compressed contacts add up.',
              '(iv) We derive the steric part from a second-order expansion of the short-range repulsion and test, with a pre-registered criterion, its prediction that simultaneously compressed contacts add up; the prediction holds on all three test sets and, with the electrostatic part and hop length also controlled, on two of them.'))
    # methods
    R.append(('uses formal oxidation states q<sub>j</sub> (exact fast oxidation-state assignment), including other mobile ions.',
              'uses formal oxidation states q<sub>j</sub> (Algorithm 1, step 1), including other mobile ions.'))
    s32 = re.search(r'<h3>3\.2 The electrostatic–steric barrier \(ESB\)</h3>.*?(?=<h3>3\.3 )', h, re.S).group(0)
    R.append((s32, sec32(ex)))
    R.append(('Because ESB predicts a TS location (x<sub>TS</sub>, Section 5.1)', 'Because ESB predicts a TS location (x<sub>TS</sub>, Algorithm 1, step 6)'))
    meth = re.search(r'<p><b>Method\.</b> The framework atoms within 0\.5L \+ 8 Å.*?</p>', h, re.S).group(0)
    R.append((meth, '<p><b>Method.</b> The path search (Algorithm 1, steps 5–6; Fig. 99) cuts the straight hop by seven planes and takes, on each plane, the lowest of 81 points; the plane whose lowest crossing is highest is the bottleneck, and its minimising point is the predicted transition state x<sub>TS</sub>. Any continuous path between the end sites must cross every plane, so with exact minimisation over whole planes this max–min value would be a lower bound on the saddle energy of the best path; on the finite grid it is an approximation obtained without an elastic band. As a control, the straight-path variant takes only the straight-line point of each plane.</p>'))
    # section 6
    R.append(('The barrier itself is a minimax over cross-sections of the frozen framework (Section 5.1)', 'The barrier itself is a minimax over cross-sections of the frozen framework (Algorithm 1)'))
    p1 = re.search(r'<p><b>Prediction 1: bond multiplicity\.</b>.*?<b>Table 18\.</b>.*?</div></div>\n', h, re.S).group(0)
    R.append((p1, p1_block(N)))
    s63 = re.search(r'<h3>6\.3 Application: active learning for NEB campaigns</h3>.*?(?=<h3>6\.4 )', h, re.S).group(0)
    R.append((s63, al_block(N)))
    # discussion and conclusion
    R.append(('The confirmed multiplicity prediction (Table 18) is the direct test of this picture;',
              'The multiplicity test (Table 18) supports this picture on the two test sets where it survives control for electrostatics;'))
    disc_al = re.search(r'it reduces the number of calculations needed to find 90% of fast paths by \d+–\d+% and, unlike geometric features alone, does not leave atypical fast paths to the end\.</p>', h).group(0)
    R.append((disc_al, f'it reduces the number of calculations needed to find 90% of fast paths by {100*sv_lt:.0f}–{100*sv_um:.0f}% relative to random order and by {100*min(vs_no):.0f}–{100*max(vs_no):.0f}% relative to the same learner without ESB features (Table 20).</p>'))
    R.append(('and the confirmed prediction that simultaneously compressed contacts add up explains what Δd discards.',
              'and the prediction that simultaneously compressed contacts add up, supported on two of three test sets after control for electrostatics, explains what Δd discards.'))
    # data and code availability, styles, references
    R.append(('The ESB specification, pre-registration protocols, scripts and result tables for every analysis are kept in the project repository (protocols under <i>experiments/</i>, code under <i>src/</i>).</p>',
              'The reference implementation of ESB v1.0 (Algorithm 1), with a command-line tool that computes ΔE<sub>ES</sub> for every hop and ΔE<sub>ES,3D</sub> from a CIF file, the specification with its hashes, the pre-registration protocols and the scripts and result tables for every analysis will be deposited in a public repository with a DOI before submission [DOI to be added].</p>'))
    R.append(('</style>', CSS41))
    R.append(('</div>\n</body></html>', REFS41 + '</div>\n</body></html>'))
    for old, new in R:
        n = h.count(old); assert n == 1, (n, old[:90]); h = h.replace(old, new)
    h, fmap = renumber_figures(h)
    h, rmap, uncited = renumber_refs(h)
    assert 'Figure 99' not in h and 'Fig. 99' not in h
    print('figure map', fmap, '| reference map', rmap, '| uncited', uncited)
    return h
