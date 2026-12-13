"""Round 52 (pre-registered; experiments/bvsepath52/protocol.md): ESB v1.0 versus the NEB-free bond-valence path barrier.
  experiments/feature_venv/bin/python -W ignore -m src.bvsepath52 features   # BVSE-path per hop (cached csv per set)
  experiments/feature_venv/bin/python -W ignore -m src.bvsepath52 analyse
"""
import json
import sys
import time
import zipfile
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score

from .common import ROOT, composition_key
from .c2_fast import NSLICE
from .uma_neb_inventory import read_poscar
from .surrogate_round15 import OXI
from .neighbour23 import grid, UMA_ZIP
from . import components25 as C25
from . import litraj20 as L20
from . import em22 as E22
from . import bvse_point as BP

OUT = ROOT/'experiments/bvsepath52'
NO = 81
SEED = 52052
NB = {'LiTraj': 5000, 'Lit': 5000, 'UMA-final': 2000}
THR = {'Li': 0.5, 'Na': 0.5, 'K': 0.5, 'Mg': 1.5}


def barrier(E, mode='opt'):
    g = E[2:].reshape(NSLICE, NO); top = g.min(1) if mode == 'opt' else g[:, 0]
    return float(top.max() - 0.5*(E[0] + E[1]))


def hop_values(x0, H, cart_all, el_all, q_all, ion):
    """cart_all/el_all/q_all: every atom except the migrating one, with complete periodic images."""
    t0 = time.perf_counter(); L = float(np.linalg.norm(H)); mid = x0 + 0.5*H
    near = np.linalg.norm(cart_all - mid, axis=1) <= 0.5*L + 1.5 + 10.0 + 0.5
    c, el, q = cart_all[near], el_all[near], q_all[near]
    pts, no = grid(x0, H); assert no == NO
    fw = el != ion                                   # BVlain convention: all atoms of the mobile species removed
    ap = BP.atom_params(ion, el[fw], q[fw])
    if ap is None: return dict(bv=np.nan, bv_straight=np.nan, bv_keep=np.nan, status='missing BV parameter', sec=np.nan)
    E = BP.energy(pts, c[fw], ap, ion); sec = time.perf_counter() - t0
    # S2: other mobile ions kept as Coulomb repulsors (framework of ESB)
    apk = BP.atom_params(ion, el, q); Ek = BP.energy(pts, c, apk, ion)
    return dict(bv=barrier(E), bv_straight=barrier(E, 'straight'), bv_keep=barrier(Ek), status='ok', sec=sec)


def uma_job(a):
    icsd, path, ion = a
    try:
        z = zipfile.ZipFile(UMA_ZIP)
        lat, f0, sp, _ = read_poscar(z.read(f'S1_data/{icsd}_{path}_0_relax').decode())
        f6 = read_poscar(z.read(f'S1_data/{icsd}_{path}_6_relax').decode())[1]
        sp = np.array(sp); cand = np.where(sp == ion)[0]
        df = f6 - f0; df -= np.round(df); k = int(cand[np.argmax(np.linalg.norm(df[cand] @ lat, axis=1))])
        x0 = f0[k] @ lat; H = df[k] @ lat; keep = np.arange(len(sp)) != k
        cart, nimg = L20.cloud(lat, f0[keep] @ lat, 0.5*float(np.linalg.norm(H)) + 13.0); el = np.tile(sp[keep], nimg)
        ox = OXI[icsd]; q = np.array([float(ox.get(e, 0.0)) for e in el])
        return dict(id=f'{icsd}|{path}|{ion}', **hop_values(x0, H, cart, el, q, ion))
    except Exception as ex:
        return dict(id=f'{icsd}|{path}|{ion}', bv=np.nan, status=repr(ex))


def litraj_job(edge):
    try:
        z = zipfile.ZipFile(L20.ZIP)
        init = L20.read_frames(z.read(f'nebDFT2k/{edge}_init.xyz').decode())
        lat, sp, p0, _ = init[0]; k, x0, x1 = L20.mover(init); H = x1 - x0; keep = np.arange(len(sp)) != k
        cart, nimg = L20.cloud(lat, p0[keep], 0.5*float(np.linalg.norm(H)) + 13.0); el = np.tile(sp[keep], nimg)
        ox = L20.OXI[edge]; q = np.array([float(ox.get(e, 0.0)) for e in el])
        return dict(id=edge, **hop_values(x0, H, cart, el, q, 'Li'))
    except Exception as ex:
        return dict(id=edge, bv=np.nan, status=repr(ex))


def lit_job(a):
    jid, ion, ox = a
    try:
        e = E22.entry(jid); L, f0, el = E22.frac_of(e['structure_ini']); f1 = E22.frac_of(e['structure_fin'])[1]
        df = f1 - f0; df -= np.round(df); k = int(np.argmax(np.linalg.norm(df @ L, axis=1)))
        x0 = f0[k] @ L; H = df[k] @ L; keep = np.arange(len(el)) != k
        cart, nimg = E22.cloud(L, f0[keep] @ L, 0.5*float(np.linalg.norm(H)) + 13.0); els = np.tile(el[keep], nimg)
        q = np.array([float(ox.get(x, 0.0)) for x in els])
        return dict(id=str(jid), **hop_values(x0, H, cart, els, q, ion))
    except Exception as ex:
        return dict(id=str(jid), bv=np.nan, status=repr(ex))


def features():
    OUT.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(ROOT/'experiments/surrogate15/analysis_table.csv', dtype={'icsd': str}); d = d[d.split == 'final']
    lit = pd.read_csv(ROOT/'experiments/em22/analysis_table.csv'); ox = json.loads((ROOT/'experiments/em22/oxidation.json').read_text())
    jobs = {'uma': (uma_job, [(r.icsd, int(r.path), r.ion) for r in d.itertuples()]),
            'lit': (lit_job, [(int(j), i, ox[str(int(j))]) for j, i in zip(lit.jid, lit.ion)])}
    if L20.ZIP.exists():
        jobs['litraj'] = (litraj_job, pd.read_csv(ROOT/'experiments/litraj20/analysis_table.csv').edge_id.tolist())
    else:
        print('LiTraj skipped: nebDFT2k.zip missing (re-download needs the user\'s OK)')
    for name, (fn, args) in jobs.items():
        f = OUT/f'bvpath_{name}.csv'
        if f.exists(): continue
        t0 = time.time()
        with Pool(6) as p: res = p.map(fn, args, chunksize=4)
        r = pd.DataFrame(res); r.to_csv(f, index=False)
        print(name, len(r), 'ok', int((r.status == 'ok').sum()), r.status.value_counts().to_dict(), f'{time.time() - t0:.0f} s')


# ---------------- analysis ----------------
def sp(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(rankdata(a[m]), rankdata(b[m]))[0, 1]) if m.sum() >= 5 and np.ptp(a[m]) > 0 else np.nan


def pooled(v, y, ion):
    r = [(sp(v[ion == i], y[ion == i]), int((ion == i).sum())) for i in np.unique(ion)]
    r = [(a, n) for a, n in r if np.isfinite(a)]
    return sum(a*n for a, n in r)/sum(n for _, n in r)


def partial(x, y, z, ion):
    """within-ion partial Spearman rho(x, y | z), pooled by count"""
    out = []
    for i in np.unique(ion):
        m = ion == i; R = [rankdata(a[m]) for a in (x, y, z)]; Z = np.c_[np.ones(m.sum()), R[2]]
        e = [R[j] - Z @ np.linalg.lstsq(Z, R[j], rcond=None)[0] for j in (0, 1)]
        out.append((float(np.corrcoef(e[0], e[1])[0, 1]), m.sum()))
    return sum(a*n for a, n in out)/sum(n for _, n in out)


def macro_auc(v, y, ion):
    out = []
    for i in np.unique(ion):
        m = ion == i; low = (y[m] < THR[i]).astype(int)
        if 0 < low.sum() < m.sum(): out.append((50*(average_precision_score(low, -v[m]) + average_precision_score(1 - low, v[m])), m.sum()))
    return sum(a*n for a, n in out)/sum(n for _, n in out)


def boot(fn, grp, nb, seed=SEED):
    ug = np.unique(grp); ix = {u: np.where(grp == u)[0] for u in ug}; rng = np.random.default_rng(seed); out = []
    for _ in range(nb):
        out.append(fn(np.concatenate([ix[u] for u in rng.choice(ug, len(ug))])))
    out = np.array(out); out = out[np.isfinite(out)]
    return [float(np.quantile(out, .025)), float(np.quantile(out, .975))]


def load(only=None):
    S = {}
    if only == 'LiTraj': return _load_litraj(S)
    g = np.load(C25.OUT/'grid_uma.npz'); key = pd.Series(range(len(g['ids'])), index=g['ids'])
    d = pd.read_csv(ROOT/'experiments/surrogate15/analysis_table.csv', dtype={'icsd': str}); d = d[d.split == 'final'].copy()
    d['id'] = d.icsd + '|' + d.path.astype(str) + '|' + d.ion; gi = d.id.map(key)
    assert gi.notna().all(); gi = gi.astype(int).to_numpy()
    d['ESB'] = C25.esb(g['Ec'][gi], g['Es'][gi], 1, 0.1, 'opt')
    b = pd.read_csv(OUT/'bvpath_uma.csv', dtype={'id': str}); d = d.merge(b, on='id', how='left')
    S['UMA-final'] = dict(t=d, y=d.E_KRA.to_numpy(float), ion=d.ion.to_numpy(), grp=d.icsd.to_numpy(), extra={'Δd_lin': d.dd_lin.to_numpy(float)})
    t = pd.read_csv(ROOT/'experiments/em22/analysis_table.csv'); t['id'] = t.jid.astype(str)
    t = t.merge(pd.read_csv(OUT/'bvpath_lit.csv', dtype={'id': str}), on='id', how='left')
    S['Lit'] = dict(t=t, y=t.target.to_numpy(float), ion=t.ion.to_numpy(), grp=t.pristine_formula.map(composition_key).to_numpy(),
                    extra={"Δd screening": t.dd_author.to_numpy(float)})
    return _load_litraj(S)


def _load_litraj(S):
    f = OUT/'bvpath_litraj.csv'
    if f.exists():
        t = pd.read_csv(ROOT/'experiments/litraj20/analysis_table.csv'); t['id'] = t.edge_id.astype(str)
        t = t.merge(pd.read_csv(f, dtype={'id': str}), on='id', how='left'); t['ion'] = 'Li'
        S['LiTraj'] = dict(t=t, y=t.em_dft.to_numpy(float), ion=t.ion.to_numpy(), grp=t.material_id.to_numpy(),
                           extra={'Δd at DFT-NEB TS': t.dd_NEB.to_numpy(float), 'BVSE-NEB': t.em_bvse.to_numpy(float)})
    return S


def verdict(ci):
    return 'ESB better' if ci[0] > 0 else ('BVSE-path better' if ci[1] < 0 else 'tie')


def analyse(only=None):
    # only='LiTraj': run T1 alone and merge it into the existing results.json (T2/T3 unchanged; their grid cache is not shipped)
    S = load(only); res = {'protocol': 'experiments/bvsepath52/protocol.md', 'sets': {}}
    if only: res = json.loads((OUT/'results.json').read_text())
    for nm, s in S.items():
        t = s['t']; esb = t.ESB.to_numpy(float); bv = t.bv.to_numpy(float); m = np.isfinite(esb) & np.isfinite(bv)
        y, ion, grp = s['y'][m], s['ion'][m], s['grp'][m]
        V = {'ESB': esb[m], 'BVSE-path': bv[m], 'BVSE-path straight (S1)': t.bv_straight.to_numpy(float)[m],
             'BVSE-path, mobile ions kept (S2)': t.bv_keep.to_numpy(float)[m], 'hop length': t.hop_A.to_numpy(float)[m]}
        for k, v in s['extra'].items(): V[k] = v[m]
        r = {'n_total': int(len(t)), 'n_paired': int(m.sum()), 'excluded': t.status[~m].fillna('no ESB').value_counts().to_dict(),
             'n_by_ion': pd.Series(ion).value_counts().to_dict()}
        r['rho'] = {}
        for k, v in V.items():
            mm = np.isfinite(v)
            r['rho'][k] = {'pooled': pooled(v[mm], y[mm], ion[mm]), 'n': int(mm.sum()),
                           'per_ion': {i: sp(v[mm][ion[mm] == i], y[mm][ion[mm] == i]) for i in np.unique(ion)},
                           'macro_auc': macro_auc(v[mm], y[mm], ion[mm])}
        dfn = lambda ix: pooled(V['ESB'][ix], y[ix], ion[ix]) - pooled(V['BVSE-path'][ix], y[ix], ion[ix])
        ci = boot(dfn, grp, NB[nm]); r['delta_rho'] = {'value': dfn(np.arange(len(y))), 'ci95': ci, 'draws': NB[nm], 'verdict': verdict(ci)}
        r['partial'] = {'ESB | BVSE-path': partial(V['ESB'], y, V['BVSE-path'], ion), 'BVSE-path | ESB': partial(V['BVSE-path'], y, V['ESB'], ion)}
        if 'BVSE-NEB' in V:
            mm = np.isfinite(V['BVSE-NEB'])
            f2 = lambda ix: sp(V['BVSE-NEB'][mm][ix], y[mm][ix]) - sp(V['BVSE-path'][mm][ix], y[mm][ix])
            r['BVSE-NEB minus BVSE-path'] = {'value': f2(np.arange(mm.sum())), 'ci95': boot(f2, grp[mm], NB[nm])}
        r['sec_per_hop_median'] = float(np.nanmedian(t.sec.to_numpy(float)))
        res['sets'][nm] = r
        print(nm, json.dumps({k: r[k] for k in ['n_paired', 'delta_rho', 'partial']}, ensure_ascii=False))
        for k, v in r['rho'].items(): print(f'   {k:36s} rho {v["pooled"]:.3f}  AUC {v["macro_auc"]:.1f}  ', {i: round(x, 2) for i, x in v['per_ion'].items()})
    ver = [r['delta_rho']['verdict'] for r in res['sets'].values()]
    res['claims'] = {'sets_run': list(res['sets']), 'matches_or_exceeds': 'BVSE-path better' not in ver,
                     'outperforms': ver.count('ESB better') >= 2 and 'BVSE-path better' not in ver,
                     'LiTraj_pending': 'LiTraj' not in res['sets']}
    print(res['claims'])
    (OUT/'results.json').write_text(json.dumps(res, indent=1, ensure_ascii=False, default=float))


if __name__ == '__main__':
    {'features': features, 'analyse': analyse, 'analyse_litraj': lambda: analyse('LiTraj')}[sys.argv[1]]()
