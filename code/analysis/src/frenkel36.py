"""Round 36 (pre-registered: experiments/coop36/protocol_frenkel.md): defect-corrected BVSE barrier E_eff = E_3D + E_F/2,
E_F = cheapest Li Frenkel excitation on the framework BVSE grid with screened Li-Li repulsion.
  experiments/bvse_venv/bin/python -W ignore -m src.frenkel36 devA
  experiments/bvse_venv/bin/python -W ignore -m src.frenkel36 gridsB | devB
  experiments/bvse_venv/bin/python -W ignore -m src.frenkel36 gridsU | confirm
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]; OUT = ROOT/'experiments/coop36'
CAP, MERGE, EXCL, RCUT, WIDTH, A_LL, RHO = 2.0, 0.5, 1.5, 5.0, 10.0, 7.2, 0.74*2*1.28
SEED_B, SEED_U, B = 64960, 64961, 2000


def make_grid(s, f):
    """bvlain framework grid (formal oxidation states) -> npz; returns E_3D or raises."""
    from bvlain import Lain
    from .usmmd34 import formal_oxi
    ox, why = formal_oxi(s)
    if ox is None: raise ValueError(why)
    s = s.copy(); s.add_oxidation_state_by_element(ox); c = Lain(verbose=False); c.read_structure(s, oxi_check=False)
    data = np.array(c.bvse_distribution(mobile_ion='Li1+', r_cut=10, resolution=0.2, k=100), dtype=np.float64)
    e = c.percolation_barriers(encut=10.0); E3 = e.get('E_3D'); E3 = float(E3) if E3 is not None and np.isfinite(E3) else np.nan
    li = np.array([x.frac_coords for x in s if x.specie.symbol == 'Li'])
    np.savez(f, data=data, cell=s.lattice.matrix, li_frac=li, E_3D=E3, rc_li=float(c.rc_mi), oxi=json.dumps(ox)); return E3


def interp(data, f):
    m = np.array(data.shape) - 1; x = (np.asarray(f) % 1.0)*m; i = np.minimum(x.astype(int), m - 1); t = x - i; v = 0.0
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                w = (t[0] if dx else 1 - t[0])*(t[1] if dy else 1 - t[1])*(t[2] if dz else 1 - t[2]); v += w*data[i[0] + dx, i[1] + dy, i[2] + dz]
    return float(v)


def V(r):
    r = np.maximum(r, 0.05); from scipy.special import erfc
    return np.where(r < RCUT, A_LL*erfc(r/RHO)/r, 0.0)


def pdist_frac(cell, A, Bm):
    """Periodic distances between fractional points A (n,3) and B (m,3) in a cell (nearest image, exact for any shape)."""
    d = A[:, None] - Bm[None]; d -= np.round(d); sh = np.array([(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)])
    return np.min(np.linalg.norm((d[:, :, None] + sh[None, None]) @ cell, axis=-1), axis=-1)


def frenkel(path):
    from scipy.ndimage import minimum_filter
    z = np.load(path); data = z['data']; cell0 = z['cell']; li = z['li_frac'] % 1.0; E3 = float(z['E_3D'])
    g = data[:-1, :-1, :-1]; n = np.array(g.shape)
    idx = np.argwhere((g == minimum_filter(g, size=3, mode='wrap')) & (g <= g.min() + CAP)); e = g[tuple(idx.T)]; fr = idx/n
    o = np.argsort(e); keep = []
    for k in o:
        if not keep or pdist_frac(cell0, fr[k][None], fr[keep]).min() > MERGE: keep.append(k)
    fr, e = fr[keep], e[keep]
    if len(fr): far = pdist_frac(cell0, fr, li).min(1) > EXCL; fr, e = fr[far], e[far]
    out = {'E_3D': E3, 'n_li_cell': len(li), 'n_vac_candidates': int(len(fr))}
    if len(fr) == 0: out.update({'E_F_raw': None, 'E_F': CAP}); return out
    V0 = abs(np.linalg.det(cell0)); w = [V0/np.linalg.norm(np.cross(cell0[(k + 1) % 3], cell0[(k + 2) % 3])) for k in range(3)]
    mult = np.array([max(1, math.ceil(WIDTH/x)) for x in w]); cell = cell0*mult[:, None]; inv = np.linalg.inv(cell)
    sh = np.array([(a, b, c) for a in range(mult[0]) for b in range(mult[1]) for c in range(mult[2])], float)
    Lsc = ((li[None] + sh[:, None]).reshape(-1, 3)/mult) @ cell                     # supercell Li; first len(li) are the central images
    def dist_sc(P, Q):
        d = (P[:, None] - Q[None]) @ inv; d -= np.round(d); return np.linalg.norm(d @ cell, axis=-1)
    EB_li = np.array([interp(data, f) for f in li]); best = (np.inf, None)
    for i in range(len(li)):
        others = np.delete(np.arange(len(Lsc)), i); Si = V(dist_sc(Lsc[i][None], Lsc[others])).sum()
        d = fr - li[i]; d -= np.round(d); vpos = Lsc[i] + d @ cell0                    # nearest image of each candidate to Li i
        Sv = V(dist_sc(vpos, Lsc[others])).sum(1); dE = e + Sv - EB_li[i] - Si; k = int(np.argmin(dE))
        if dE[k] < best[0]: best = (float(dE[k]), {'li': i, 'site_frac': fr[k].tolist(), 'dE_B': float(e[k] - EB_li[i]), 'dS': float(Sv[k] - Si)})
    out.update({'E_F_raw': best[0], 'E_F': float(min(max(best[0], 0.0), CAP)), 'best': best[1], 'mult': mult.tolist()}); return out


def score_table(rows):
    import pandas as pd
    D = pd.DataFrame(rows)
    D['E_eff'] = D.E_3D + D.E_F/2
    worst = lambda v: -v.fillna(np.nanmax(v) + 1)
    D['s_bv'], D['s_eff'], D['s_ef'] = worst(D.E_3D), worst(D.E_eff), worst(D.E_F.where(D.E_3D.notna()))
    return D


sp = lambda a, b: float(__import__('pandas').Series(np.asarray(a)).rank().corr(__import__('pandas').Series(np.asarray(b)).rank()))


def boot(D, seed, group=None):
    rng = np.random.default_rng(seed); g = (D[group] if group else D.index).to_numpy(); u = np.unique(g); idx = {x: np.where(g == x)[0] for x in u}; v = []
    for _ in range(B):
        x = D.iloc[np.concatenate([idx[k] for k in rng.choice(u, len(u))])]
        if x.logsig.nunique() > 2: v.append(sp(x.s_eff, x.logsig) - sp(x.s_bv, x.logsig))
    return list(np.percentile(v, [2.5, 97.5]))


def summary(D, label, seed, group=None, extra=None):
    o = {'set': label, 'n': len(D), 'E_3D missing': int(D.E_3D.isna().sum()), 'no vacancy candidate': int((D.n_vac == 0).sum()),
         'rho -E_3D': sp(D.s_bv, D.logsig), 'rho -E_eff': sp(D.s_eff, D.logsig), 'rho -E_F': sp(D.s_ef, D.logsig)}
    o['Delta'] = o['rho -E_eff'] - o['rho -E_3D']; o['Delta 95%'] = boot(D, seed, group)
    if extra: o.update(extra(D))
    return o


def devA():
    from .coop36 import compounds
    rows = []
    for r in compounds():
        f = frenkel(OUT/'grids'/f"{r['mid']}.npz"); rows.append({**r, 'E_3D': f['E_3D'], 'E_F': f['E_F'], 'E_F_raw': f['E_F_raw'], 'n_vac': f['n_vac_candidates']})
    D = score_table(rows)
    o = summary(D, 'dev A (30 pilot)', SEED_B, extra=lambda d: {'rho MD': sp(d.md, d.logsig), 'rho -E_3D vs MD': sp(d.s_bv, d.md), 'rho -E_eff vs MD': sp(d.s_eff, d.md)})
    o['PROCEED (Delta >= 0.05)'] = bool(o['Delta'] >= 0.05)
    (OUT/'frenkel_devA.json').write_text(json.dumps(o, indent=1)); D.to_csv(OUT/'frenkel_devA.csv', index=False)
    print(json.dumps(o, indent=1)); print(D[['name', 'chem', 'logsig', 'md', 'E_3D', 'E_F_raw', 'E_F', 'E_eff', 'n_vac']].sort_values('logsig', ascending=False).round(3).to_string(index=False))


def gridsB():
    import pandas as pd
    from pymatgen.core import Structure
    G = OUT/'gridsB'; G.mkdir(exist_ok=True); sv = pd.read_csv(ROOT/'experiments/discover33/static_validation.csv'); bad = {}
    for r in sv.itertuples():
        mid = str(r.mids).split(';')[0].split(',')[0].strip(); f = G/f'{mid}.npz'
        if f.exists(): continue
        t = time.time()
        try: E3 = make_grid(Structure.from_file(ROOT/f'experiments/screen21/cif/{mid}.cif'), f); print(r.red, mid, f'E_3D {E3:.3f} | {time.time() - t:.0f} s', flush=True)
        except Exception as ex: bad[mid] = repr(ex); print(r.red, mid, 'FAILED', repr(ex), flush=True)
    (G/'failed.json').write_text(json.dumps(bad, indent=1))


def devB():
    import pandas as pd
    sv = pd.read_csv(ROOT/'experiments/discover33/static_validation.csv'); rows = []
    for r in sv.itertuples():
        mid = str(r.mids).split(';')[0].split(',')[0].strip(); g = OUT/'gridsB'/f'{mid}.npz'
        if g.exists(): f = frenkel(g); rows.append({'name': r.red, 'mid': mid, 'chem': r.chem, 'logsig': r.logsig, 'E_3D': f['E_3D'], 'E_F': f['E_F'], 'E_F_raw': f['E_F_raw'], 'n_vac': f['n_vac_candidates']})
        else: rows.append({'name': r.red, 'mid': mid, 'chem': r.chem, 'logsig': r.logsig, 'E_3D': np.nan, 'E_F': np.nan, 'E_F_raw': np.nan, 'n_vac': -1})
    D = score_table(rows); o = summary(D, 'dev B (118 formulas)', SEED_B)
    o['per class'] = {c: {'n': len(d), 'rho -E_3D': sp(d.s_bv, d.logsig), 'rho -E_eff': sp(d.s_eff, d.logsig)} for c, d in D.groupby('chem') if len(d) >= 8}
    o['PROCEED (Delta >= 0.05)'] = bool(o['Delta'] >= 0.05)
    (OUT/'frenkel_devB.json').write_text(json.dumps(o, indent=1)); D.to_csv(OUT/'frenkel_devB.csv', index=False); print(json.dumps(o, indent=1))


def gridsU(only=None):
    import ase.io
    from pymatgen.io.ase import AseAtomsAdaptor
    from .usmmd34 import MAN, STRUCT
    G = OUT/'gridsU'; G.mkdir(exist_ok=True); bad = {}
    R = json.loads(MAN.read_text()); bf = json.loads((ROOT/'experiments/usm_md34/bvse_formal.json').read_text())
    R = sorted(R, key=lambda r: r['mid'] in bf)                       # structures still lacking a formal-BVSE value first
    for r in R:
        f = G/f"{r['mid']}.npz"
        if f.exists() or (only is not None and r['mid'] not in only): continue
        t = time.time()
        try: E3 = make_grid(AseAtomsAdaptor.get_structure(ase.io.read(STRUCT/f"{r['name']}_s42.extxyz")), f); print(r['mid'], r['name'], f'E_3D {E3:.3f} | {time.time() - t:.0f} s', flush=True)
        except Exception as ex: bad[r['mid']] = repr(ex); print(r['mid'], r['name'], 'FAILED', repr(ex), flush=True)
    (G/('failed_doping.json' if only else 'failed.json')).write_text(json.dumps(bad, indent=1))


def confirm():
    from .usmmd34 import MAN
    rows = []
    for r in json.loads(MAN.read_text()):
        g = OUT/'gridsU'/f"{r['mid']}.npz"; base = {k: r[k] for k in ('mid', 'name', 'chem', 'logsig', 'group', 'perovskite_family')}
        if g.exists(): f = frenkel(g); rows.append({**base, 'E_3D': f['E_3D'], 'E_F': f['E_F'], 'E_F_raw': f['E_F_raw'], 'n_vac': f['n_vac_candidates']})
        else: rows.append({**base, 'E_3D': np.nan, 'E_F': np.nan, 'E_F_raw': np.nan, 'n_vac': -1})
    D = score_table(rows); o = summary(D, 'confirm (USMNet 163)', SEED_U, group='group'); o['PASS (Delta lo > 0)'] = bool(o['Delta 95%'][0] > 0)
    o['per class'] = {c: {'n': len(d), 'rho -E_3D': sp(d.s_bv, d.logsig), 'rho -E_eff': sp(d.s_eff, d.logsig)} for c, d in D.groupby('chem') if len(d) >= 10}
    (OUT/'frenkel_confirm.json').write_text(json.dumps(o, indent=1)); D.to_csv(OUT/'frenkel_confirm.csv', index=False); print(json.dumps(o, indent=1))


def doping():
    import pandas as pd
    from .usmmd34 import MAN
    S = json.loads((OUT/'doping_sets.json').read_text()); man = {r['mid']: r for r in json.loads(MAN.read_text())}
    bf = json.loads((ROOT/'experiments/usm_md34/bvse_formal.json').read_text()); rows = []
    for mid in S['mids']:
        r = man[mid]; g = OUT/'gridsU'/f'{mid}.npz'; f = frenkel(g) if g.exists() else None
        E3 = bf[mid]['E_3D'] if mid in bf else (f['E_3D'] if f else None)
        E3 = np.nan if E3 is None or not np.isfinite(E3) else float(E3); EF = f['E_F'] if f else np.nan
        rows.append({'mid': mid, 'name': r['name'], 'composition': r['composition'], 'group': r['group'], 'logsig': r['logsig'], 'E_3D': E3, 'E_F': EF,
                     'E_eff': E3 + EF/2, 'ESB_3D': np.nan if r['ESB_3D'] is None else r['ESB_3D'], 'has_grid': f is not None})
    D = pd.DataFrame(rows); desc = {'-E_3D': 'E_3D', '-E_eff': 'E_eff', '-ESB_3D': 'ESB_3D'}
    for k, c in desc.items(): D[k] = -D.groupby('group')[c].transform(lambda v: v.fillna(np.nanmax(v) + 1 if v.notna().any() else 0))
    ser = D[D.group.isin(S['series'])]; prs = D[D.group.isin(S['pairs'])]; rng = np.random.default_rng(64970); out = {'n series': len(S['series']), 'n pairs': len(S['pairs'])}
    for k in desc:
        per = {int(g): sp(d[k], d.logsig) for g, d in ser.groupby('group')}; per = {g: (0.0 if not np.isfinite(v) else v) for g, v in per.items()}
        obs = float(np.mean(list(per.values()))); null = []
        groups = [d for _, d in ser.groupby('group')]
        for _ in range(10000): null.append(np.mean([sp(rng.permutation(d[k].to_numpy()), d.logsig) if d[k].nunique() > 1 else 0.0 for d in groups]))
        acc = []
        for g, d in prs.groupby('group'):
            a, b = d.iloc[0], d.iloc[1]; ds, dy = a[k] - b[k], a.logsig - b.logsig; acc.append(0.5 if ds == 0 else float(np.sign(ds) == np.sign(dy)))
        out[k] = {'per series rho': per, 'mean rho': obs, 'n series rho>0': int(sum(v > 0 for v in per.values())), 'perm p (one-sided)': float(np.mean(np.array(null) >= obs)),
                  'pairs correct': float(np.mean(acc)) if acc else None, 'PREMISE HOLDS': bool(obs >= 0.30 and sum(v > 0 for v in per.values()) >= 6)}
    out['ANY descriptor passes'] = any(out[k]['PREMISE HOLDS'] for k in desc)
    (OUT/'doping_premise.json').write_text(json.dumps(out, indent=1)); D.to_csv(OUT/'doping_premise.csv', index=False); print(json.dumps(out, indent=1))
    print(D.sort_values(['group', 'logsig'])[['group', 'name', 'composition', 'logsig', 'E_3D', 'E_F', 'E_eff', 'ESB_3D']].round(3).to_string(index=False))


if __name__ == '__main__':
    if sys.argv[1] == 'gridsD': gridsU(set(json.loads((OUT/'doping_sets.json').read_text())['mids']))
    else: {'devA': devA, 'gridsB': gridsB, 'devB': devB, 'gridsU': gridsU, 'confirm': confirm, 'doping': doping}[sys.argv[1]]()
