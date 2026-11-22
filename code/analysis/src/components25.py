"""Round 25 (descriptive; experiments/components25/protocol.md): ESB parts x path, subgroups and parameter optimisation on four data sets.
  experiments/feature_venv/bin/python -W ignore -m src.components25 features   # grid energies per path (cached .npz)
  experiments/feature_venv/bin/python -W ignore -m src.components25 analyse
"""
import json
import sys
import zipfile
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.special import erfc
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score

from .common import ROOT, composition_key
from .c2_fast import NSLICE
from .uma_neb_inventory import read_poscar
from .surrogate_round15 import ANION_R, CUT, OXI, Q_ION
from .neighbour23 import SH, refs, grid, UMA_ZIP
from . import litraj20 as L20
from . import em22 as E22

OUT = ROOT/'experiments/components25'
RHOS = [1.0, 1.5, 2.0, 3.0]
LAMS = [0, 0.01, 0.03, 0.1, 0.3, 1, 3, 10, np.inf]
THR = {'Li': 0.5, 'Na': 0.5, 'K': 0.5, 'Mg': 1.5}
NO = 81


def energies(pts, cart, el, rref, q, cat, qm):
    D = np.maximum(np.linalg.norm(pts[:, None] - cart[None], axis=-1), 1e-3); ok = np.isfinite(rref)
    Ec = np.array([qm*(q[cat][None]*erfc(D[:, cat]/r)/D[:, cat]).sum(1) for r in RHOS], dtype=np.float32)
    Es = ((np.clip(rref[ok][None] - D[:, ok], 0, None)**2).sum(1)).astype(np.float32)
    return Ec, Es


def uma_job(a):
    icsd, path, ion = a
    try:
        z = zipfile.ZipFile(UMA_ZIP)
        lat, f0, sp, _ = read_poscar(z.read(f'S1_data/{icsd}_{path}_0_relax').decode())
        f6 = read_poscar(z.read(f'S1_data/{icsd}_{path}_6_relax').decode())[1]
        sp = np.array(sp); cand = np.where(sp == ion)[0]
        df = f6 - f0; df -= np.round(df); k = int(cand[np.argmax(np.linalg.norm(df[cand] @ lat, axis=1))])
        x0 = f0[k] @ lat; x1 = (f0[k] + df[k]) @ lat; H = x1 - x0; L = np.linalg.norm(H)
        keep = np.arange(len(sp)) != k
        cart = ((f0[keep][None] + SH[:, None]).reshape(-1, 3)) @ lat; el = np.tile(sp[keep], len(SH))
        near = np.linalg.norm(cart - 0.5*(x0 + x1), axis=1) <= 0.5*L + 1.5 + 6.5; cart, el = cart[near], el[near]
        ox = OXI[icsd]; q = np.array([ox.get(e, 0.0) for e in el]); cat = np.array([e not in ANION_R for e in el])
        pts, _ = grid(x0, H)
        return (f'{icsd}|{path}|{ion}', *energies(pts, cart, el, refs(cart, el, x0, x1, CUT[ion]), q, cat, Q_ION[ion]))
    except Exception as ex:
        return (f'{icsd}|{path}|{ion}', None, repr(ex))


def litraj_job(edge):
    try:
        z = zipfile.ZipFile(L20.ZIP)
        init = L20.read_frames(z.read(f'nebDFT2k/{edge}_init.xyz').decode())
        lat, sp, p0, _ = init[0]; k, x0, x1 = L20.mover(init)
        H = x1 - x0; L = float(np.linalg.norm(H)); mid = 0.5*(x0 + x1); keep = np.arange(len(sp)) != k
        cart, nimg = L20.cloud(lat, p0[keep], 0.5*L + 1.5 + 6.5 + 1.0); el = np.tile(sp[keep], nimg)
        near = np.linalg.norm(cart - mid, axis=1) <= 0.5*L + 1.5 + 6.5; cart, el = cart[near], el[near]
        ox = L20.OXI[edge]; q = np.array([ox.get(e, 0.0) for e in el]); cat = np.array([e not in L20.ANIONS for e in el])
        pts, _ = grid(x0, H)
        return (edge, *energies(pts, cart, el, refs(cart, el, x0, x1, L20.CUT), q, cat, 1.0))
    except Exception as ex:
        return (edge, None, repr(ex))


def lit_job(a):
    jid, ion, ox = a
    try:
        e = E22.entry(jid); L, f0, el = E22.frac_of(e['structure_ini']); f1 = E22.frac_of(e['structure_fin'])[1]
        df = f1 - f0; df -= np.round(df); k = int(np.argmax(np.linalg.norm(df @ L, axis=1)))
        x0 = f0[k] @ L; H = df[k] @ L; x1 = x0 + H; Lh = float(np.linalg.norm(H)); mid = 0.5*(x0 + x1)
        keep = np.arange(len(el)) != k
        cart, nimg = E22.cloud(L, f0[keep] @ L, 0.5*Lh + 1.5 + 6.5 + 1.0); els = np.tile(el[keep], nimg)
        near = np.linalg.norm(cart - mid, axis=1) <= 0.5*Lh + 1.5 + 6.5; cart, els = cart[near], els[near]
        q = np.array([ox.get(x, 0.0) for x in els]); cat = np.array([x not in E22.ANIONS for x in els])
        pts, _ = grid(x0, H)
        return (str(jid), *energies(pts, cart, els, refs(cart, els, x0, x1, E22.CUT[ion]), q, cat, E22.QM[ion]))
    except Exception as ex:
        return (str(jid), None, repr(ex))


def features():
    OUT.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(ROOT/'experiments/surrogate15/analysis_table.csv', dtype={'icsd': str})
    lt = pd.read_csv(ROOT/'experiments/litraj20/analysis_table.csv')
    lit = pd.read_csv(ROOT/'experiments/em22/analysis_table.csv'); ox = json.loads((ROOT/'experiments/em22/oxidation.json').read_text())
    jobs = {'uma': (uma_job, [(r.icsd, int(r.path), r.ion) for r in d.itertuples()]), 'litraj': (litraj_job, lt.edge_id.tolist()),
            'lit': (lit_job, [(int(j), i, ox[str(int(j))]) for j, i in zip(lit.jid, lit.ion)])}
    for name, (fn, args) in jobs.items():
        if (OUT/f'grid_{name}.npz').exists(): continue
        with Pool(5) as p: res = p.map(fn, args, chunksize=8)
        ok = [r for r in res if r[1] is not None]; bad = [r for r in res if r[1] is None]
        np.savez_compressed(OUT/f'grid_{name}.npz', ids=np.array([r[0] for r in ok]), Ec=np.stack([r[1] for r in ok]), Es=np.stack([r[2] for r in ok]))
        print(name, 'ok', len(ok), 'errors', len(bad), bad[:2])


# ---------------- analysis ----------------
def esb(Ec, Es, rho_i, lam, mode):
    E = Es.astype(float) if np.isinf(lam) else Ec[:, rho_i].astype(float) + lam*Es
    g = E[:, 2:].reshape(len(E), NSLICE, NO); top = g.min(2) if mode == 'opt' else g[:, :, 0]
    return top.max(1) - 0.5*(E[:, 0] + E[:, 1])


def sp(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(rankdata(a[m]), rankdata(b[m]))[0, 1]) if m.sum() >= 5 and np.ptp(a[m]) > 0 else np.nan


def pooled(v, y, ion, idx=None):
    if idx is not None: v, y, ion = v[idx], y[idx], ion[idx]
    r = [(sp(v[ion == i], y[ion == i]), int((np.isfinite(v) & (ion == i)).sum())) for i in np.unique(ion)]
    r = [(a, n) for a, n in r if np.isfinite(a)]
    return sum(a*n for a, n in r)/sum(n for _, n in r) if r else np.nan


def macro_auc(v, y, ion):
    out = []
    for i in np.unique(ion):
        m = (ion == i) & np.isfinite(v); low = (y[m] < THR[i]).astype(int)
        if 0 < low.sum() < m.sum(): out.append((50*(average_precision_score(low, -v[m]) + average_precision_score(1 - low, v[m])), m.sum()))
    return sum(a*n for a, n in out)/sum(n for _, n in out) if out else np.nan


def chem(formula):
    import re
    e = set(re.findall(r'[A-Z][a-z]?', str(formula)))
    if 'O' in e and e & {'S', 'Se', 'Te'}: return 'mixed O/S'
    if 'O' in e: return 'oxide'
    if e & {'S', 'Se', 'Te'}: return 'sulfide'
    if e & {'F', 'Cl', 'Br', 'I'}: return 'halide'
    if 'N' in e: return 'nitride'
    return 'other'


def load_sets():
    S = {}
    # UMA
    g = np.load(OUT/'grid_uma.npz'); key = pd.Series(range(len(g['ids'])), index=g['ids'])
    d = pd.read_csv(ROOT/'experiments/surrogate15/analysis_table.csv', dtype={'icsd': str})
    Vp = pd.read_csv(ROOT/'experiments/coulomb14/validation_pairs.csv', dtype={'icsd': str})[['icsd', 'path', 'ion', 'S1_dd']]
    pb = pd.read_csv(ROOT/'experiments/uma_neb/path_barriers.csv', dtype={'icsd': str})[['icsd', 'path', 'ion', 'dE_end_eV']]
    st = pd.read_csv(ROOT/'experiments/uma_neb/structures.csv', dtype={'icsd': str})[['icsd', 'formula']]
    d = d.merge(Vp, on=['icsd', 'path', 'ion'], how='left').merge(pb, on=['icsd', 'path', 'ion'], how='left').merge(st, on='icsd', how='left')
    d['gi'] = (d.icsd + '|' + d.path.astype(str) + '|' + d.ion).map(key); d = d[d.gi.notna()].reset_index(drop=True); gi = d.gi.astype(int).to_numpy()
    base = dict(Ec=g['Ec'][gi], Es=g['Es'][gi])
    d['chem'] = d.formula.map(chem); d['sym'] = np.where(d.dE_end_eV.abs() < 0.05, 'symmetric (|ΔE_end| < 0.05 eV)', 'asymmetric (|ΔE_end| ≥ 0.05 eV)')
    for nm, m in [('UMA-final', d.split == 'final'), ('UMA-dev', d.split != 'final'), ('UMA-disc', d.S1_dd.notna())]:
        mm = m.to_numpy(); t = d[mm].reset_index(drop=True)
        S[nm] = dict(t=t, Ec=base['Ec'][mm], Es=base['Es'][mm], y=t.E_KRA.to_numpy(float), ion=t.ion.to_numpy(), grp=t.icsd.to_numpy(),
                     base={'Δd_lin': t.dd_lin.to_numpy(float), "Δd screening (authors' code)": t.dd_free.to_numpy(float)} if nm != 'UMA-disc'
                     else {'Δd at NEB TS (authors)': t.S1_dd.to_numpy(float)},
                     extra=['sym'])
    # LiTraj
    g = np.load(OUT/'grid_litraj.npz'); key = pd.Series(range(len(g['ids'])), index=g['ids'])
    t = pd.read_csv(ROOT/'experiments/litraj20/analysis_table.csv'); t['gi'] = t.edge_id.map(key); t = t[t.gi.notna()].reset_index(drop=True)
    gi = t.gi.astype(int).to_numpy(); t['ion'] = 'Li'; t['chem'] = t.chemsys.str.replace('-', ' ').map(lambda s: chem(''.join(s.split())))
    t['tsloc'] = np.where((t.ts_image > 0) & (t.ts_image < t.n_images - 1), 'TS at interior image', 'TS at end image')
    S['LiTraj'] = dict(t=t, Ec=g['Ec'][gi], Es=g['Es'][gi], y=t.em_dft.to_numpy(float), ion=t.ion.to_numpy(), grp=t.material_id.to_numpy(),
                       base={'Δd at DFT-NEB TS': t.dd_NEB.to_numpy(float), 'BVSE-NEB barrier': t.em_bvse.to_numpy(float)}, extra=['tsloc'])
    # literature
    g = np.load(OUT/'grid_lit.npz'); key = pd.Series(range(len(g['ids'])), index=g['ids'])
    t = pd.read_csv(ROOT/'experiments/em22/analysis_table.csv'); t['gi'] = t.jid.astype(str).map(key); t = t[t.gi.notna()].reset_index(drop=True)
    gi = t.gi.astype(int).to_numpy(); t['chem'] = t.pristine_formula.map(chem)
    t['xc'] = np.where(t.XC == 'GGA', 'GGA', 'GGA+U / SCAN / LDA'); t['tm'] = np.where(t.redox_TM, 'redox transition metal', 'no redox transition metal')
    S['Lit'] = dict(t=t, Ec=g['Ec'][gi], Es=g['Es'][gi], y=t.target.to_numpy(float), ion=t.ion.to_numpy(), grp=t.pristine_formula.map(composition_key).to_numpy(),
                    base={"Δd screening (authors' code)": t.dd_author.to_numpy(float), 'Δd_lin': t.dd_lin.to_numpy(float)}, extra=['xc', 'tm'])
    for s in S.values():
        s['t']['hopbin'] = pd.cut(s['t'].hop_A, [0, 3, 4, 99], right=False, labels=['hop < 3 Å', '3 ≤ hop < 4 Å', 'hop ≥ 4 Å']).astype(str)
    return S


PARTS = [('Full ESB', 1, 0.1), ('Electrostatic only', 1, 0.0), ('Steric only', 1, np.inf)]


def boot_ci(fn, grp, nb, seed):
    ug = np.unique(grp); ix = {u: np.where(grp == u)[0] for u in ug}; rng = np.random.default_rng(seed); out = []
    for _ in range(nb):
        out.append(fn(np.concatenate([ix[u] for u in rng.choice(ug, len(ug))])))
    out = np.array(out); out = out[np.isfinite(out)]; return (float(np.quantile(out, .025)), float(np.quantile(out, .975))) if len(out) else (np.nan, np.nan)


def analyse():
    S = load_sets(); summ = {k: len(v['y']) for k, v in S.items()}
    # consistency checks against earlier rounds
    chk = {}
    v = esb(S['LiTraj']['Ec'], S['LiTraj']['Es'], 1, 0.1, 'opt'); chk['LiTraj vs round 20 ESB'] = sp(v, S['LiTraj']['t'].ESB.to_numpy(float))
    v = esb(S['Lit']['Ec'], S['Lit']['Es'], 1, 0.1, 'opt'); chk['Lit vs round 22 ESB'] = sp(v, S['Lit']['t'].ESB.to_numpy(float))
    v = esb(S['UMA-final']['Ec'], S['UMA-final']['Es'], 1, 0.1, 'opt'); chk['UMA-final vs round 15 C2'] = sp(v, S['UMA-final']['t']['C2_r1.5_deq_l0.1'].to_numpy(float))
    summ['checks'] = chk
    # 1. parts x path
    rows = []
    for nm in ['UMA-final', 'UMA-disc', 'LiTraj', 'Lit']:
        s = S[nm]
        for part, ri, lam in PARTS:
            for mode in ['opt', 'straight']:
                v = esb(s['Ec'], s['Es'], ri, lam, mode)
                lo, hi = boot_ci(lambda t: pooled(v, s['y'], s['ion'], t), s['grp'], 1000, 61200)
                rows.append({'set': nm, 'variant': f'{part}, {"optimised path" if mode == "opt" else "straight path"}', 'rho': pooled(v, s['y'], s['ion']),
                             'lo95': lo, 'hi95': hi, 'AUC': macro_auc(v, s['y'], s['ion']), 'n': int(np.isfinite(v).sum())})
        for bn, bv in s['base'].items():
            lo, hi = boot_ci(lambda t: pooled(bv, s['y'], s['ion'], t), s['grp'], 1000, 61200)
            rows.append({'set': nm, 'variant': f'baseline: {bn}', 'rho': pooled(bv, s['y'], s['ion']), 'lo95': lo, 'hi95': hi,
                         'AUC': macro_auc(bv, s['y'], s['ion']), 'n': int(np.isfinite(bv).sum())})
    P = pd.DataFrame(rows); P.to_csv(OUT/'parts_by_path.csv', index=False)
    # 2. subgroups
    sub = []
    for nm in ['UMA-final', 'UMA-disc', 'LiTraj', 'Lit']:
        s = S[nm]; t = s['t']; bname = list(s['base'])[0]; bv = s['base'][bname]
        full = esb(s['Ec'], s['Es'], 1, 0.1, 'opt'); el = esb(s['Ec'], s['Es'], 1, 0.0, 'opt'); st = esb(s['Ec'], s['Es'], 1, np.inf, 'opt')
        straight = esb(s['Ec'], s['Es'], 1, 0.1, 'straight')
        for col in ['ion', 'chem', 'hopbin'] + s['extra']:
            if col == 'ion' and nm == 'LiTraj': continue
            for lvl in sorted(t[col].dropna().unique()):
                m = (t[col] == lvl).to_numpy()
                if m.sum() < 30: continue
                idx = np.where(m)[0]; y, io, g = s['y'][idx], s['ion'][idx], s['grp'][idx]
                dd = lambda tt, a=full[idx], b=bv[idx]: pooled(a, y, io, tt) - pooled(b, y, io, tt)
                lo, hi = boot_ci(dd, g, 1000, 61200)
                sub.append({'set': nm, 'by': col, 'level': lvl, 'n': int(m.sum()), 'full ESB': pooled(full[idx], y, io), 'electrostatic only': pooled(el[idx], y, io),
                            'steric only': pooled(st[idx], y, io), 'full ESB, straight path': pooled(straight[idx], y, io), 'baseline': bname,
                            'baseline rho': pooled(bv[idx], y, io), 'ESB − baseline': pooled(full[idx], y, io) - pooled(bv[idx], y, io), 'lo95': lo, 'hi95': hi})
    G = pd.DataFrame(sub); G.to_csv(OUT/'subgroups.csv', index=False)
    # 3. optimisation
    combos = [(ri, lam, mode) for mode in ['opt', 'straight'] for lam in LAMS for ri in (range(len(RHOS)) if np.isfinite(lam) else [1])]
    def score(s, c, idx=None): return pooled(esb(s['Ec'], s['Es'], *c), s['y'], s['ion'], idx)
    def best(s, idx=None):
        sc = [score(s, c, idx) for c in combos]; i = int(np.nanargmax(sc)); return combos[i], sc[i]
    def cname(c): return f"ρ={RHOS[c[0]]} Å, λ={'∞' if np.isinf(c[1]) else c[1]}, {'optimised' if c[2] == 'opt' else 'straight'} path"
    V1 = (1, 0.1, 'opt'); opt = []; tuned = {}
    # UMA: dev -> final
    c_dev, _ = best(S['UMA-dev']); tuned['UMA'] = c_dev
    c_in, sc_in = best(S['UMA-final'])
    opt.append({'set': 'UMA-final', 'v1.0': score(S['UMA-final'], V1), 'in-sample best': sc_in, 'in-sample best params': cname(c_in),
                'fair estimate': score(S['UMA-final'], c_dev), 'fair estimate params': f'tuned on UMA dev: {cname(c_dev)}'})
    for nm in ['LiTraj', 'Lit']:
        s = S[nm]; ug = np.unique(s['grp']); rng = np.random.default_rng(61201); fold = dict(zip(rng.permutation(ug), np.arange(len(ug)) % 5))
        f = np.array([fold[x] for x in s['grp']]); cv, cvv1, chosen = [], [], []
        for k in range(5):
            tr, te = np.where(f != k)[0], np.where(f == k)[0]; c, _ = best(s, tr); chosen.append(cname(c))
            cv.append((score(s, c, te), len(te))); cvv1.append((score(s, V1, te), len(te)))
        c_in, sc_in = best(s); tuned[nm] = c_in
        w = lambda L: sum(a*n for a, n in L)/sum(n for _, n in L)
        opt.append({'set': nm, 'v1.0': score(s, V1), 'in-sample best': sc_in, 'in-sample best params': cname(c_in),
                    'fair estimate': w(cv), 'fair estimate params': '5-fold CV; chosen: ' + '; '.join(sorted(set(chosen))), 'v1.0 on the same folds': w(cvv1)})
    O = pd.DataFrame(opt); O.to_csv(OUT/'optimisation.csv', index=False)
    tgt = {'UMA-final': S['UMA-final'], 'LiTraj': S['LiTraj'], 'Lit': S['Lit']}
    T = pd.DataFrame([{'tuned on': src, 'params': cname(c), **{tn: score(ts, c) for tn, ts in tgt.items()}} for src, c in tuned.items()]
                     + [{'tuned on': 'v1.0 (frozen)', 'params': cname(V1), **{tn: score(ts, V1) for tn, ts in tgt.items()}}])
    T.to_csv(OUT/'transfer.csv', index=False)
    # full landscape for reference
    land = pd.DataFrame([{'params': cname(c), 'rho_A': RHOS[c[0]], 'lambda': c[1], 'path': c[2], **{tn: score(ts, c) for tn, ts in tgt.items()}} for c in combos])
    land.to_csv(OUT/'landscape.csv', index=False)
    (OUT/'summary.json').write_text(json.dumps(summ, indent=1, default=float))
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30); pd.set_option('display.max_colwidth', 90)
    print(json.dumps(summ, indent=1, default=float))
    print(P.round(3).to_string(index=False)); print(G.round(3).to_string(index=False)); print(O.round(3).to_string(index=False)); print(T.round(3).to_string(index=False))


if __name__ == '__main__':
    features() if sys.argv[1] == 'features' else analyse()
