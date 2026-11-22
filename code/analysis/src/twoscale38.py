"""Round 38: two-scale law (pre-registered: experiments/twoscale38/protocol.md).
  experiments/dd_venv/bin/python -I -W ignore src/twoscale38.py run [workers]
  experiments/dd_venv/bin/python -I -W ignore src/twoscale38.py report
"""
import json, os, sys, time
from multiprocessing import Pool
from pathlib import Path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from scipy.spatial.transform import Rotation
from pymatgen.core import Structure, Lattice, Composition
import dope37 as D7
from dope37b import c2_structure2
from s4_struct_run import ANIONS

ROOT = D7.ROOT; OUT = ROOT/'experiments/twoscale38'; RUNS = OUT/'runs'
MAN = ROOT/'experiments/usm_md34/manifest.json'; BVF = ROOT/'experiments/usm_md34/bvse_formal.json'
SEED_B, SEED_ROT, B, NROT = 65100, 65101, 2000, 4
ROTS = Rotation.random(NROT, random_state=SEED_ROT).as_matrix()


def one(r):
    f = RUNS/f"{r['mid']}.json"
    if f.exists(): return
    t0 = time.time(); rec = {'mid': r['mid'], 'name': r['name']}
    try:
        s = D7.load(r['name']); rec['vol_per_anion'] = s.volume/sum(1 for x in s if x.specie.symbol in ANIONS)
        for k, R in enumerate([np.eye(3)] + list(ROTS)):
            v = Structure(Lattice(s.lattice.matrix @ R.T), s.species, s.frac_coords) if k else s
            o = c2_structure2(v, 'Li', D7.CUT); rec[f'C2_{k}'], rec[f'SH_{k}'] = o['C2_3D'], o['SH_3D']
        rec['status'] = 'ok'
    except Exception as ex: rec['status'] = 'error: ' + repr(ex)
    rec['seconds'] = time.time() - t0; tmp = f.with_suffix('.tmp'); tmp.write_text(json.dumps(rec, default=float)); tmp.replace(f)


def run(w):
    RUNS.mkdir(parents=True, exist_ok=True); M = json.loads(MAN.read_text())
    with Pool(w, maxtasksperchild=10) as p:
        for k, _ in enumerate(p.imap_unordered(one, M), 1):
            if k % 20 == 0: print(k, '/', len(M), time.strftime('%H:%M:%S'), flush=True)


def fin(x): return np.where(np.isfinite(np.asarray(x, float)), np.asarray(x, float), np.inf)


def data():
    M = pd.DataFrame(json.loads(MAN.read_text())); bf = json.loads(BVF.read_text())
    M['BVSE'] = [bf[m].get('E_3D') if m in bf else None for m in M.mid]; M['BVSE'] = pd.to_numeric(M.BVSE, errors='coerce')
    R = pd.DataFrame([json.loads(p.read_text()) for p in RUNS.glob('*.json')]); D = M.merge(R.drop(columns='name'), on='mid', how='left')
    D = D[D.BVSE.notna()].reset_index(drop=True)                       # 4 not-applicable records removed everywhere
    for v in ('C2', 'SH'):
        X = np.column_stack([fin(D[f'{v}_{k}']) for k in range(NROT + 1)]); D[v] = X[:, 0]; D[v + '_avg'] = X.mean(1)   # inf if any orientation inf
    D['ESB'] = D.C2; D['ESB_v11'] = D.C2_avg; D['SH_v11'] = D.SH_avg
    D['neg_vol'] = -D.vol_per_anion; D['neg_lipa'] = [-(lambda c: c['Li']/sum(x for e, x in c.items() if e.symbol in ANIONS))(Composition(c)) for c in D.composition]
    D['cls'] = D.chem.str.split(' ').str[0]
    return D


def conc(a, b, ya, yb):
    """fraction concordant: lower descriptor <-> higher logsig; descriptor ties 0.5. Returns (K, valid)."""
    dy = ya - yb; valid = dy != 0
    with np.errstate(invalid='ignore'): dx = a - b
    K = np.where((a == b) | (~np.isfinite(dx) & ~np.isfinite(a) & ~np.isfinite(b)), 0.5, (np.sign(-dx) == np.sign(dy)).astype(float))
    return K, valid


class Levels:
    def __init__(self, D, cols):
        self.g = D.group.to_numpy(); self.gs = np.unique(self.g); gi = {g: i for i, g in enumerate(self.gs)}; self.cols = cols
        y = D.logsig.to_numpy(); self.C0 = {c: np.full(len(self.gs), np.nan) for c in cols}
        for g in self.gs:                                                 # per-family within concordance
            idx = np.where(self.g == g)[0]
            if len(idx) < 2: continue
            i, j = np.triu_indices(len(idx), 1); a, b = idx[i], idx[j]
            for c in cols:
                x = D[c].to_numpy(float); K, v = conc(x[a], x[b], y[a], y[b])
                if v.any(): self.C0[c][gi[g]] = K[v].mean()
        G = D.groupby('group'); self.yg = G.logsig.mean().reindex(self.gs).to_numpy()
        self.cls = G.cls.agg(lambda s: s.value_counts().index[0]).reindex(self.gs).to_numpy()
        i, j = np.triu_indices(len(self.gs), 1); self.pi, self.pj = i, j; self.same = self.cls[i] == self.cls[j]; self.Kb = {}
        for c in cols:
            xg = G[c].median().reindex(self.gs).to_numpy(float)              # median with inf kept (pandas median ignores nothing for inf)
            K, v = conc(xg[i], xg[j], self.yg[i], self.yg[j]); self.Kb[c] = (K, v)

    def stats(self, w=None):
        w = np.ones(len(self.gs)) if w is None else w; out = {}
        ww = w[self.pi]*w[self.pj]
        for c in self.cols:
            m = np.isfinite(self.C0[c]) & (w > 0); c0 = float((w[m]*self.C0[c][m]).sum()/w[m].sum())
            K, v = self.Kb[c]; r = {}
            for nm, sel in (('Lb', v), ('L1', v & self.same), ('L2', v & ~self.same)):
                r[nm] = float((ww[sel]*K[sel]).sum()/ww[sel].sum()) if ww[sel].sum() > 0 else np.nan
            out[c] = {'L0': c0, **r}
        return out


def report():
    D = data(); n_err = int((~D.status.eq('ok')).sum())
    chk = float(np.nanmax(np.abs(np.where(D.ESB_3D.notna(), D.ESB_3D.astype(float), np.inf) - D.ESB) * np.isfinite(D.ESB)))
    stored = np.where(D.ESB_3D.notna(), pd.to_numeric(D.ESB_3D, errors='coerce'), np.inf); n_fm = int((np.isfinite(stored) != np.isfinite(D.ESB)).sum())
    cols = ['ESB', 'BVSE', 'SH', 'ESB_v11', 'SH_v11', 'neg_vol', 'neg_lipa']; L = Levels(D, cols); obs = L.stats()
    rng = np.random.default_rng(SEED_B); bs = []
    for _ in range(B): bs.append(L.stats(np.bincount(rng.integers(0, len(L.gs), len(L.gs)), minlength=len(L.gs)).astype(float)))
    def ci(f): v = np.array([f(s) for s in bs]); v = v[np.isfinite(v)]; return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    def tests(e):
        P1 = lambda s: s[e]['L0'] - s['BVSE']['L0']; P2 = lambda s: s['BVSE']['Lb'] - s[e]['Lb']; P3 = lambda s: P1(s) + P2(s)
        r = {k: {'est': f(obs), '95%': ci(f)} for k, f in (('P1 C0(E)-C0(BV)', P1), ('P2 Cb(BV)-Cb(E)', P2), ('P3 interaction', P3))}
        p1, p2, p3 = (r[k] for k in r); r['law holds'] = bool(p3['95%'][0] > 0 and p1['est'] > 0 and p2['est'] > 0)
        r['strong'] = bool(r['law holds'] and p1['95%'][0] > 0 and p2['95%'][0] > 0); return r
    out = {'n records': len(D), 'n families': len(L.gs), 'n families with within pairs': int(np.isfinite(L.C0['ESB']).sum()),
           'n between pairs (L1, L2)': [int((L.Kb['ESB'][1] & L.same).sum()), int((L.Kb['ESB'][1] & ~L.same).sum())],
           'errors': n_err, 'check: n finiteness mismatch vs stored': n_fm, 'check: max |ESB recomputed - stored| (finite)': chk, 'C by level': obs,
           'primary (ESB v1.0)': tests('ESB'), 'M2 robustness (ESB v1.1, orientation-averaged)': tests('ESB_v11')}
    out['M1 Shannon'] = {'Cb(SH)-Cb(ESB)': {'est': obs['SH']['Lb'] - obs['ESB']['Lb'], '95%': ci(lambda s: s['SH']['Lb'] - s['ESB']['Lb'])},
                         'C0(SH)-C0(ESB)': {'est': obs['SH']['L0'] - obs['ESB']['L0'], '95%': ci(lambda s: s['SH']['L0'] - s['ESB']['L0'])},
                         'v1.1 Cb(SH)-Cb(ESB)': obs['SH_v11']['Lb'] - obs['ESB_v11']['Lb'], 'v1.1 C0(SH)-C0(ESB)': obs['SH_v11']['L0'] - obs['ESB_v11']['L0']}
    out['M1 prediction (between up, within down) point estimates'] = bool(out['M1 Shannon']['Cb(SH)-Cb(ESB)']['est'] > 0 and out['M1 Shannon']['C0(SH)-C0(ESB)']['est'] < 0)
    out['secondary: L1 vs L2 BVSE-ESB'] = {'L1': {'est': obs['BVSE']['L1'] - obs['ESB']['L1'], '95%': ci(lambda s: s['BVSE']['L1'] - s['ESB']['L1'])},
                                           'L2': {'est': obs['BVSE']['L2'] - obs['ESB']['L2'], '95%': ci(lambda s: s['BVSE']['L2'] - s['ESB']['L2'])}}
    out['orientation spread of ESB (median over records of max-min across 5 orientations, finite only)'] = float(np.nanmedian(
        [np.ptp(v[np.isfinite(v)]) if np.isfinite(v).sum() > 1 else np.nan for v in D[[f'C2_{k}' for k in range(NROT + 1)]].to_numpy(float)]))
    (OUT/'results.json').write_text(json.dumps(out, indent=1, default=float)); D.to_csv(OUT/'table.csv', index=False); print(json.dumps(out, indent=1, default=float))


if __name__ == '__main__':
    {'run': lambda: run(int(sys.argv[2]) if len(sys.argv) > 2 else 3), 'report': report}[sys.argv[1]]()
