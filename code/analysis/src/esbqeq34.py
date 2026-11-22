"""Round 34 (pre-registered: experiments/qeq34/protocol.md): ESB-I1 with bounded-QEq effective charges.
  experiments/feature_venv/bin/python -W ignore -m src.esbqeq34 features [nproc]
  experiments/feature_venv/bin/python -W ignore -m src.esbqeq34 analyse
Geometry, masks and grids are copied from src/novel30.py (*_both, interp_terms); only the charges change.
"""
import json
import sys
import zipfile
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.special import erfc

from .common import ROOT
from .c2_fast import NSLICE
from .uma_neb_inventory import read_poscar
from .surrogate_round15 import ANION_R, CUT, OXI, Q_ION
from .neighbour23 import SH, grid, UMA_ZIP
from . import litraj20 as L20
from . import em22 as E22
from . import components25 as C25
from . import novel26 as N26
from . import novel30 as N30
from . import qeq34 as Q

OUT = ROOT/'experiments/qeq34'
NO = 81; SEED, B = 64100, 2000


def split_terms(P, cart, rref, q, cat, qm):
    D = np.maximum(np.linalg.norm(P[:, None] - cart[None], axis=-1), 1e-3); ok = np.isfinite(rref)
    Ec = qm*(q[cat][None]*erfc(D[:, cat]/1.5)/D[:, cat]).sum(1)
    Es = (np.clip(rref[ok][None] - D[:, ok], 0, None)**2).sum(1)
    return Ec, Es


def interp_split(cI, cF, el, cat, x0, x1, cut, charges, rref=None):
    """I1 grid (as novel30.interp_terms): Es once, Ec for each (q, qm) in charges."""
    pts, _ = grid(x0, x1 - x0); sl = np.arange(1, NSLICE + 1)/(NSLICE + 1); rI = N30.refs2(cI, cF, el, x0, x1, cut) if rref is None else rref
    frames = [(slice(0, 1), cI), (slice(1, 2), cF)] + [(slice(2 + j*NO, 2 + (j + 1)*NO), cI + s*(cF - cI)) for j, s in enumerate(sl)]
    Es = np.empty(len(pts)); Ecs = [np.empty(len(pts)) for _ in charges]
    for sel, fr in frames:
        for i, (q, qm) in enumerate(charges):
            ec, es = split_terms(pts[sel], fr, rI, q, cat, qm); Ecs[i][sel] = ec
        Es[sel] = es
    return Ecs, Es


def uma_case(icsd, path, ion, do_qeq=True):
    z = zipfile.ZipFile(UMA_ZIP)
    lat, f0, sp, _ = read_poscar(z.read(f'S1_data/{icsd}_{path}_0_relax').decode())
    f6 = read_poscar(z.read(f'S1_data/{icsd}_{path}_6_relax').decode())[1]
    sp = np.array(sp); cand = np.where(sp == ion)[0]
    df = f6 - f0; df -= np.round(df); k = int(cand[np.argmax(np.linalg.norm(df[cand] @ lat, axis=1))])
    x0 = f0[k] @ lat; x1 = (f0[k] + df[k]) @ lat; L = np.linalg.norm(x1 - x0); keep = np.arange(len(sp)) != k
    cI = ((f0[keep][None] + SH[:, None]).reshape(-1, 3)) @ lat; cF = (((f0[keep] + df[keep])[None] + SH[:, None]).reshape(-1, 3)) @ lat
    el = np.tile(sp[keep], len(SH)); near = np.linalg.norm(cI - 0.5*(x0 + x1), axis=1) <= 0.5*L + 1.5 + 6.5
    ox = OXI[icsd]; formal = np.array([ox.get(e, 0.0) for e in sp])
    qc = Q.qeq_bounded(lat, f0 @ lat, sp, formal) if do_qeq else formal
    tile = lambda v: np.tile(v[keep], len(SH))[near]
    return cI[near], cF[near], el[near], tile(formal), tile(qc), np.array([e not in ANION_R for e in el[near]]), Q_ION[ion], float(qc[k]), x0, x1, CUT[ion]


def litraj_case(edge, do_qeq=True):
    z = zipfile.ZipFile(L20.ZIP)
    init = L20.read_frames(z.read(f'nebDFT2k/{edge}_init.xyz').decode()); rel = L20.read_frames(z.read(f'nebDFT2k/{edge}_relaxed.xyz').decode())
    lat = init[0][0]; k, _, _ = L20.mover(init); sp = rel[0][1]; assert (sp == init[0][1]).all()
    p0 = rel[0][2]; d = (rel[-1][2] - p0) @ np.linalg.inv(lat); d -= np.round(d); p1 = p0 + d @ lat
    x0, x1 = p0[k], p1[k]; L = float(np.linalg.norm(x1 - x0)); mid = 0.5*(x0 + x1); keep = np.arange(len(sp)) != k
    cI, nimg = L20.cloud(lat, p0[keep], 0.5*L + 1.5 + 6.5 + 1.0); cF, _ = L20.cloud(lat, p1[keep], 0.5*L + 1.5 + 6.5 + 1.0)
    el = np.tile(sp[keep], nimg); near = np.linalg.norm(cI - mid, axis=1) <= 0.5*L + 1.5 + 6.5
    ox = L20.OXI[edge]; formal = np.array([ox.get(e, 0.0) for e in sp])
    qc = Q.qeq_bounded(lat, p0, sp, formal) if do_qeq else formal
    tile = lambda v: np.tile(v[keep], nimg)[near]
    return cI[near], cF[near], el[near], tile(formal), tile(qc), np.array([e not in L20.ANIONS for e in el[near]]), 1.0, float(qc[k]), x0, x1, L20.CUT


def lit_case(jid, ion, ox, do_qeq=True):
    e = E22.entry(jid); L, f0, el = E22.frac_of(e['structure_ini']); f1 = E22.frac_of(e['structure_fin'])[1]
    df = f1 - f0; df -= np.round(df); k = int(np.argmax(np.linalg.norm(df @ L, axis=1)))
    x0 = f0[k] @ L; x1 = x0 + df[k] @ L; Lh = float(np.linalg.norm(x1 - x0)); mid = 0.5*(x0 + x1); keep = np.arange(len(el)) != k
    cI, nimg = E22.cloud(L, f0[keep] @ L, 0.5*Lh + 1.5 + 6.5 + 1.0); cF, _ = E22.cloud(L, (f0[keep] + df[keep]) @ L, 0.5*Lh + 1.5 + 6.5 + 1.0)
    els = np.tile(el[keep], nimg); near = np.linalg.norm(cI - mid, axis=1) <= 0.5*Lh + 1.5 + 6.5
    formal = np.array([ox.get(x, 0.0) for x in el]); qc = Q.qeq_bounded(L, f0 @ L, el, formal) if do_qeq else formal
    tile = lambda v: np.tile(v[keep], nimg)[near]
    return cI[near], cF[near], els[near], tile(formal), tile(qc), np.array([x not in E22.ANIONS for x in els[near]]), E22.QM[ion], float(qc[k]), x0, x1, E22.CUT[ion]


def job(a):
    kind, key, args = a
    try:
        cI, cF, el, qf, qq, cat, qmf, qmq, x0, x1, cut = {'uma': uma_case, 'litraj': litraj_case, 'lit': lit_case}[kind](*args)
        (Ecf, Ecq), Es = interp_split(cI, cF, el, cat, x0, x1, cut, [(qf, qmf), (qq, qmq)])
        catq = qq[cat]; catf = qf[cat]
        return (key, [Ecf.astype(np.float32), Ecq.astype(np.float32), Es.astype(np.float32)],
                {'qm_formal': qmf, 'qm_qeq': qmq, 'cation_ratio': float(np.abs(catq).sum()/max(np.abs(catf).sum(), 1e-9))})
    except Exception as ex:
        return (key, repr(ex), None)


def jobs():
    d = pd.read_csv(ROOT/'experiments/surrogate15/analysis_table.csv', dtype={'icsd': str})
    lt = pd.read_csv(ROOT/'experiments/litraj20/analysis_table.csv')
    lit = pd.read_csv(ROOT/'experiments/em22/analysis_table.csv'); ox = json.loads((ROOT/'experiments/em22/oxidation.json').read_text())
    return {'uma': [('uma', f'{r.icsd}|{int(r.path)}|{r.ion}', (r.icsd, int(r.path), r.ion)) for r in d.itertuples()],
            'litraj': [('litraj', e, (e,)) for e in lt.edge_id],
            'lit': [('lit', str(int(j)), (int(j), i, ox[str(int(j))])) for j, i in zip(lit.jid, lit.ion)]}


def features(nproc=2, limit=None):
    OUT.mkdir(parents=True, exist_ok=True)
    for name, args in jobs().items():
        f = OUT/(f'terms_{name}.npz' if limit is None else f'test_{name}.npz')
        if f.exists(): continue
        args = args[:limit] if limit else args
        with Pool(nproc) as p: res = p.map(job, args, chunksize=4)
        ok = [r for r in res if not isinstance(r[1], str)]; bad = [r[:2] for r in res if isinstance(r[1], str)]
        np.savez_compressed(f, ids=np.array([r[0] for r in ok]), Ecf=np.stack([r[1][0] for r in ok]), Ecq=np.stack([r[1][1] for r in ok]),
                            Es=np.stack([r[1][2] for r in ok]), meta=np.array([json.dumps(r[2]) for r in ok]))
        print(name, 'ok', len(ok), 'errors', len(bad), bad[:5], flush=True)


def _fallback_init():
    Q.FALLBACK_ONLY = True


def retry(nproc=3):
    """Re-run paths on which SLSQP failed, with the pre-registered fallback solvers; merge into terms_*.npz."""
    rep = {}
    for name, args in jobs().items():
        f = OUT/f'terms_{name}.npz'; z = dict(np.load(f)); have = set(z['ids'].tolist()); todo = [a for a in args if a[1] not in have]
        if not todo: rep[name] = {'retried': 0, 'still_failed': []}; continue
        with Pool(nproc, initializer=_fallback_init) as p: res = p.map(job, todo, chunksize=1)
        ok = [r for r in res if not isinstance(r[1], str)]; bad = [r[:2] for r in res if isinstance(r[1], str)]
        if ok:
            z['ids'] = np.concatenate([z['ids'], np.array([r[0] for r in ok])])
            for j, k in enumerate(['Ecf', 'Ecq', 'Es']): z[k] = np.concatenate([z[k], np.stack([r[1][j] for r in ok])])
            z['meta'] = np.concatenate([z['meta'], np.array([json.dumps(r[2]) for r in ok])])
            np.savez_compressed(f, **z)
        rep[name] = {'retried': len(todo), 'recovered': len(ok), 'still_failed': bad}; print(name, rep[name], flush=True)
    (OUT/'retry_report.json').write_text(json.dumps(rep, indent=1, default=str))


# ---------------- second test: Shannon absolute anion size ----------------
import csv as _csv
_ROM = {'I': 1, 'II': 2, 'III': 3, 'IV': 4, 'V': 5, 'VI': 6, 'VII': 7, 'VIII': 8, 'IX': 9, 'X': 10, 'XI': 11, 'XII': 12, 'XIV': 14}
_SH = {}
for _r in _csv.DictReader(open(ROOT/'data/external/shannon_radii.csv')):
    _cn = next((v for k, v in sorted(_ROM.items(), key=lambda kv: -len(kv[0])) if _r['CN'].startswith(k)), None)
    if _cn: _SH.setdefault((_r['element'], int(_r['oxidation'])), []).append((_cn, float(_r['ionic_A'])))
SEED2 = 64200


def shannon(el, ox):
    """Ionic radius at CN VI, else at the CN closest to 6 (mean over spin states / variants at that CN)."""
    v = _SH.get((el, int(round(ox))))
    if not v: return None
    best = min(abs(c - 6) for c, _ in v); return float(np.mean([r for c, r in v if abs(c - 6) == best]))


def ion_of(kind, args): return args[2] if kind == 'uma' else ('Li' if kind == 'litraj' else args[1])


def shannon_refs(kind, args):
    cI, cF, el, qf, _, cat, qmf, _, x0, x1, cut = {'uma': uma_case, 'litraj': litraj_case, 'lit': lit_case}[kind](*args, do_qeq=False)
    rI = N30.refs2(cI, cF, el, x0, x1, cut); rm = shannon(ion_of(kind, args), qmf)
    rsh = rI.copy(); diffs, miss = {}, set()
    for e in set(el[~cat]):
        m = (el == e) & ~cat & np.isfinite(rI)
        if not m.any(): continue
        ra = shannon(e, qf[m][0])
        if ra is None or rm is None: miss.add(e); continue
        rsh[m] = rm + ra; diffs[e] = float(rm + ra - rI[m][0])
    return cI, cF, el, qf, cat, qmf, x0, x1, rI, rsh, diffs, sorted(miss)


def delta_job(a):
    kind, key, args = a
    try: return shannon_refs(kind, args)[10]
    except Exception as ex: return repr(ex)


def es_grid(cI, cF, rref, x0, x1):
    pts, _ = grid(x0, x1 - x0); sl = np.arange(1, NSLICE + 1)/(NSLICE + 1); ok = np.isfinite(rref)
    frames = [(slice(0, 1), cI), (slice(1, 2), cF)] + [(slice(2 + j*NO, 2 + (j + 1)*NO), cI + s*(cF - cI)) for j, s in enumerate(sl)]
    Es = np.empty(len(pts))
    for sel, fr in frames:
        D = np.maximum(np.linalg.norm(pts[sel][:, None] - fr[ok][None], axis=-1), 1e-3)
        Es[sel] = (np.clip(rref[ok][None] - D, 0, None)**2).sum(1)
    return Es


def shannon_job(a):
    kind, key, args, delta = a
    try:
        cI, cF, el, qf, cat, qmf, x0, x1, rI, rsh, diffs, miss = shannon_refs(kind, args)
        rshift = rI.copy(); m = ~cat & np.isfinite(rI); rshift[m] = rI[m] + delta
        (Ecf,), Es0 = interp_split(cI, cF, el, cat, x0, x1, None, [(qf, qmf)], rref=rI)
        return (key, [Ecf.astype(np.float32), Es0.astype(np.float32), es_grid(cI, cF, rsh, x0, x1).astype(np.float32),
                      es_grid(cI, cF, rshift, x0, x1).astype(np.float32)], {'missing_shannon': miss})
    except Exception as ex:
        return (key, repr(ex), None)


def shannon_features(nproc=2):
    OUT.mkdir(parents=True, exist_ok=True); J = jobs(); deltas = {}
    dpath = OUT/'shannon_delta.json'
    if dpath.exists(): deltas = json.loads(dpath.read_text())
    for name, args in J.items():
        if name not in deltas:
            with Pool(nproc) as p: res = p.map(delta_job, args, chunksize=8)
            v = [d for r in res if isinstance(r, dict) for d in r.values()]
            deltas[name] = {'delta': float(np.mean(v)), 'n_path_elements': len(v), 'errors': sum(isinstance(r, str) for r in res)}
            dpath.write_text(json.dumps(deltas, indent=1)); print(name, deltas[name], flush=True)
        f = OUT/f'shannon_{name}.npz'
        if f.exists(): continue
        with Pool(nproc) as p: res = p.map(shannon_job, [a + (deltas[name]['delta'],) for a in args], chunksize=4)
        ok = [r for r in res if not isinstance(r[1], str)]; bad = [r[:2] for r in res if isinstance(r[1], str)]
        np.savez_compressed(f, ids=np.array([r[0] for r in ok]), Ecf=np.stack([r[1][0] for r in ok]), Es0=np.stack([r[1][1] for r in ok]),
                            Es_sh=np.stack([r[1][2] for r in ok]), Es_shift=np.stack([r[1][3] for r in ok]), meta=np.array([json.dumps(r[2]) for r in ok]))
        print(name, 'ok', len(ok), 'errors', len(bad), bad[:5], flush=True)


SETS = {'UMA-dev': 'uma', 'UMA-final': 'uma', 'LiTraj': 'litraj', 'Lit': 'lit'}


def attach(S):
    for nm, f in SETS.items():
        z = np.load(OUT/f'terms_{f}.npz'); key = pd.Series(range(len(z['ids'])), index=z['ids']); t = S[nm]['t']
        ids = (t.icsd + '|' + t.path.astype(str) + '|' + t.ion) if f == 'uma' else (t.edge_id if f == 'litraj' else t.jid.astype(str))
        gi = key.reindex(ids.astype(str).to_numpy()).to_numpy(); ok = np.isfinite(gi); g2 = np.where(ok, gi, 0).astype(int)
        Ecf, Ecq, Es = [np.where(ok[:, None], z[k][g2].astype(float), np.nan) for k in ('Ecf', 'Ecq', 'Es')]
        c = np.nansum(np.abs(Ecq))/np.nansum(np.abs(Ecf))
        s = S[nm]; s['QEQ'] = N26.minimax(Ecq + 0.1*Es); s['CTRL'] = N26.minimax(c*Ecf + 0.1*Es); s['I1'] = N26.minimax(s['EI1'])
        s['c_scale'] = float(c); s['missing34'] = int((~ok).sum())
        s['ratio'] = np.array([json.loads(m)['cation_ratio'] for m in z['meta']])[g2]; s['ratio'][~ok] = np.nan


def analyse():
    S = C25.load_sets(); N30.attach(S); attach(S); rng = np.random.default_rng(SEED)
    sub = {'all': lambda ch: np.ones(len(ch), bool), 'sulfide': lambda ch: ch == 'sulfide', 'oxide': lambda ch: ch == 'oxide',
           'mixed O/S': lambda ch: ch == 'mixed O/S', 'halide': lambda ch: ch == 'halide'}
    P = {}
    for nm in SETS:
        s = S[nm]; ch = s['t'].chem.to_numpy(); fin = np.isfinite(s['I1']) & np.isfinite(s['QEQ']) & np.isfinite(s['CTRL']) & np.isfinite(s['y'])
        P[nm] = {k: np.where(fin & f(ch))[0] for k, f in sub.items()}
    rho = lambda s, v, idx: C25.pooled(s[v], s['y'], s['ion'], idx)
    out = {'c_scale': {nm: S[nm]['c_scale'] for nm in SETS}, 'missing': {nm: S[nm]['missing34'] for nm in SETS}, 'per_set': {}}
    for nm in SETS:
        s = S[nm]; ch = s['t'].chem.to_numpy(); o = {}
        for k, idx in P[nm].items():
            o[k] = {'n': len(idx), 'I1': rho(s, 'I1', idx), 'QEq': rho(s, 'QEQ', idx), 'scaled': rho(s, 'CTRL', idx),
                    'mean cation |q| ratio': float(np.nanmean(s['ratio'][idx]))}
            if nm == 'LiTraj': o[k]['BVSE'] = C25.pooled(s['t'].em_bvse.to_numpy(float), s['y'], s['ion'], idx)
        out['per_set'][nm] = o
    def wmean(fn, k, boot):
        tot, w = 0.0, 0
        for nm in SETS:
            s = S[nm]; idx = P[nm][k]
            if len(idx) < 3: continue
            if boot:
                g = s['grp'][idx]; u = np.unique(g); pos = {x: idx[g == x] for x in u}; idx = np.concatenate([pos[x] for x in rng.choice(u, len(u))])
            d = fn(s, idx)
            if not np.isfinite(d): continue
            tot += d*len(P[nm][k]); w += len(P[nm][k])
        return tot/w if w else np.nan
    dq = lambda s, i: C25.pooled(s['QEQ'], s['y'], s['ion'], i) - C25.pooled(s['I1'], s['y'], s['ion'], i)
    dc = lambda s, i: C25.pooled(s['QEQ'], s['y'], s['ion'], i) - C25.pooled(s['CTRL'], s['y'], s['ion'], i)
    for k in ['sulfide', 'all', 'oxide', 'mixed O/S']:
        a = [wmean(dq, k, True) for _ in range(B)]; b = [wmean(dc, k, True) for _ in range(B)]
        out[f'weighted {k}'] = {'QEq - I1': wmean(dq, k, False), 'QEq - I1 95%': list(np.nanpercentile(a, [2.5, 97.5])),
                                'QEq - scaled': wmean(dc, k, False), 'QEq - scaled 95%': list(np.nanpercentile(b, [2.5, 97.5]))}
    out['PRIMARY passed (sulfide QEq - I1 lo > 0)'] = bool(out['weighted sulfide']['QEq - I1 95%'][0] > 0)
    (OUT/'summary.json').write_text(json.dumps(out, indent=1, default=float)); print(json.dumps(out, indent=1, default=float))


def analyse_shannon():
    S = C25.load_sets(); N30.attach(S); rng = np.random.default_rng(SEED2); have_q = all((OUT/f'terms_{f}.npz').exists() for f in set(SETS.values()))
    if have_q: attach(S)
    for nm, f in SETS.items():
        z = np.load(OUT/f'shannon_{f}.npz'); key = pd.Series(range(len(z['ids'])), index=z['ids']); t = S[nm]['t']
        ids = (t.icsd + '|' + t.path.astype(str) + '|' + t.ion) if f == 'uma' else (t.edge_id if f == 'litraj' else t.jid.astype(str))
        gi = key.reindex(ids.astype(str).to_numpy()).to_numpy(); ok = np.isfinite(gi); g2 = np.where(ok, gi, 0).astype(int)
        A = {k: np.where(ok[:, None], z[k][g2].astype(float), np.nan) for k in ('Ecf', 'Es0', 'Es_sh', 'Es_shift')}
        s = S[nm]; s['I1'] = N26.minimax(s['EI1']); s['SH'] = N26.minimax(A['Ecf'] + 0.1*A['Es_sh']); s['SHIFT'] = N26.minimax(A['Ecf'] + 0.1*A['Es_shift'])
        if have_q:
            zq = np.load(OUT/f'terms_{f}.npz'); kq = pd.Series(range(len(zq['ids'])), index=zq['ids']); gq = kq.reindex(ids.astype(str).to_numpy()).to_numpy()
            okq = np.isfinite(gq); Ecq = np.where(okq[:, None], zq['Ecq'][np.where(okq, gq, 0).astype(int)].astype(float), np.nan)
            s['QSH'] = N26.minimax(Ecq + 0.1*A['Es_sh'])
        s['missing_sh'] = int((~ok).sum())
    soft = lambda ch: np.isin(ch, ['sulfide', 'halide'])
    sub = {'soft (sulfide+halide)': soft, 'sulfide': lambda ch: ch == 'sulfide', 'halide': lambda ch: ch == 'halide',
           'all': lambda ch: np.ones(len(ch), bool), 'oxide': lambda ch: ch == 'oxide'}
    V = ['I1', 'SH', 'SHIFT'] + (['QEQ', 'QSH'] if have_q else [])
    P = {}
    for nm in SETS:
        s = S[nm]; ch = s['t'].chem.to_numpy(); fin = np.isfinite(s['y']) & np.all([np.isfinite(s[v]) for v in V], axis=0)
        P[nm] = {k: np.where(fin & f(ch))[0] for k, f in sub.items()}
    out = {'delta_shift': json.loads((OUT/'shannon_delta.json').read_text()), 'missing': {nm: S[nm]['missing_sh'] for nm in SETS}, 'per_set': {}}
    for nm in SETS:
        s = S[nm]; o = {}
        for k, idx in P[nm].items():
            o[k] = {'n': len(idx), **{v: C25.pooled(s[v], s['y'], s['ion'], idx) for v in V}}
            if nm == 'LiTraj': o[k]['BVSE'] = C25.pooled(s['t'].em_bvse.to_numpy(float), s['y'], s['ion'], idx)
        out['per_set'][nm] = o
    def wmean(a, b, k, boot):
        tot, w = 0.0, 0
        for nm in SETS:
            s = S[nm]; idx = P[nm][k]
            if len(idx) < 3: continue
            if boot:
                g = s['grp'][idx]; u = np.unique(g); pos = {x: idx[g == x] for x in u}; idx = np.concatenate([pos[x] for x in rng.choice(u, len(u))])
            d = C25.pooled(s[a], s['y'], s['ion'], idx) - C25.pooled(s[b], s['y'], s['ion'], idx)
            if not np.isfinite(d): continue
            tot += d*len(P[nm][k]); w += len(P[nm][k])
        return tot/w if w else np.nan
    for k in sub:
        for a, b in [('SH', 'I1'), ('SH', 'SHIFT')]:
            bs = [wmean(a, b, k, True) for _ in range(B)]
            out[f'weighted {k}: {a} - {b}'] = [wmean(a, b, k, False), list(np.nanpercentile(bs, [2.5, 97.5]))]
    out['PRIMARY passed (soft SH - I1 lo > 0)'] = bool(out['weighted soft (sulfide+halide): SH - I1'][1][0] > 0)
    (OUT/'summary_shannon.json').write_text(json.dumps(out, indent=1, default=float)); print(json.dumps(out, indent=1, default=float))


if __name__ == '__main__':
    if sys.argv[1] == 'features': features(int(sys.argv[2]) if len(sys.argv) > 2 else 2)
    elif sys.argv[1] == 'test': features(2, limit=int(sys.argv[2]))
    elif sys.argv[1] == 'analyse': analyse()
    elif sys.argv[1] == 'retry': retry(int(sys.argv[2]) if len(sys.argv) > 2 else 3)
    elif sys.argv[1] == 'analyse_shannon': analyse_shannon()
    elif sys.argv[1] == 'shannon': shannon_features(int(sys.argv[2]) if len(sys.argv) > 2 else 2)
