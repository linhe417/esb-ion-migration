"""Round 50: active learning -- fewest NEB calls to find fast paths (pre-registered: experiments/activeneb50/protocol.md).
  experiments/dd_venv/bin/python -I -W ignore src/activeneb50.py
"""
import json, os, sys, time
from multiprocessing import Pool
from pathlib import Path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestRegressor
import conformal45 as K

ROOT = Path(__file__).resolve().parents[1]; OUT = ROOT/'experiments/activeneb50'
SEEDS = list(range(65501, 65511)); NRAND = 200; SEED_RAND = 65500


def pools():
    L, _, _ = K.load()
    Lr = pd.read_csv(ROOT/'experiments/litraj20/analysis_table.csv')
    Lr = Lr[np.isfinite(Lr.ESB) & np.isfinite(Lr.em_dft) & np.isfinite(Lr.hop_A)].reset_index(drop=True); assert len(Lr) == len(L)
    for c in ('ESB_steric_only', 'ESB_elec_only', 'combo', 'dd_at_ESB_TS'): L[c] = Lr[c].to_numpy()
    L['TM'] = Lr.has_specific_TM.astype(int).to_numpy()
    for c in sorted(Lr.chem.unique()): L[f'chem_{c}'] = (Lr.chem == c).astype(int).to_numpy()
    el = Lr.chemsys.str.split('-'); cnt = pd.Series([e for s in el for e in s]).value_counts()
    for e in [e for e, n in cnt.items() if n >= 10 and e != 'Li']: L[f'el_{e}'] = [int(e in s) for s in el]
    cat = [c for c in L if c.startswith('chem_') or c.startswith('el_')]
    P1 = {'name': 'P1 LiTraj', 'd': L, 'B': 20, 'F_esb': ['x', 'ESB_steric_only', 'ESB_elec_only', 'combo', 'dd_at_ESB_TS', 'hop', 'TM'] + cat,
          'F_no': ['hop', 'TM'] + cat, 'bvse': True}
    a = pd.read_csv(ROOT/'experiments/surrogate15/analysis_table.csv', dtype={'icsd': str}); f = pd.read_csv(ROOT/'experiments/esb_ablation/features.csv', dtype={'icsd': str})
    D = a[['icsd', 'path', 'ion', 'E_KRA', 'hop_A', 'dd_free', 'dd_lin', 'Ec_lin_r2_withmob']].merge(f, on=['icsd', 'path', 'ion'])
    D = D.rename(columns={'icsd': 'grp', 'E_KRA': 'y', 'full': 'x', 'hop_A': 'hop'})
    D = D[np.isfinite(D.x) & np.isfinite(D.y) & np.isfinite(D.hop)].reset_index(drop=True)
    for i in ('Li', 'Na', 'K', 'Mg'): D[f'ion_{i}'] = (D.ion == i).astype(int)
    FU = ['x', 'elec_only', 'steric_only', 'straight_path', 'nearest_cation', 'unit_charge', 'no_mobile_in_elec', 'hop', 'dd_lin', 'Ec_lin_r2_withmob', 'dd_free',
          'ion_Li', 'ion_Na', 'ion_K', 'ion_Mg']
    FN = ['hop', 'dd_lin', 'dd_free', 'ion_Li', 'ion_Na', 'ion_K', 'ion_Mg']
    P2 = {'name': 'P2 UMA-Li', 'd': D[D.ion == 'Li'].reset_index(drop=True), 'B': 20, 'F_esb': FU, 'F_no': FN, 'bvse': False}
    P3 = {'name': 'P3 UMA all ions', 'd': D, 'B': 40, 'F_esb': FU, 'F_no': FN, 'bvse': False}
    return [P1, P2, P3]


def counts(order, fast, grp, B):
    """NEB calls (counted to the end of the batch) needed to reach 50/90/100% of fast paths, and 90% of fast materials."""
    order = np.asarray(order); hit = fast[order]; nf = int(fast.sum()); cum = np.cumsum(hit)
    batch_end = lambda k: int(min(np.ceil((k + 1)/B)*B, len(order)))
    out = {}
    for q in (0.5, 0.9, 1.0):
        need = int(np.ceil(q*nf)); k = int(np.argmax(cum >= need)); out[f'N{int(q*100)}'] = batch_end(k)
    fm = set(grp[fast]); seen = set(); need = int(np.ceil(0.9*len(fm))); kk = None
    for k, i in enumerate(order):
        if fast[i]: seen.add(grp[i])
        if len(seen) >= need: kk = k; break
    out['N90 materials'] = batch_end(kk); return out


def al(args):
    P, F, init, seed, kappa, thr = args
    d = P['d']; X = d[F].to_numpy(float); y = d.y.to_numpy(float); fast = y < thr; B = P['B']; n = len(d)
    rng = np.random.default_rng(seed)
    first = list(np.argsort(d.x.to_numpy(), kind='stable')[:B]) if init == 'esb' else list(rng.choice(n, B, replace=False))
    order = list(first); left = np.setdiff1d(np.arange(n), order)
    while fast[order].sum() < fast.sum() and len(left):
        rf = RandomForestRegressor(n_estimators=200, min_samples_leaf=3, max_features=0.5, random_state=seed, n_jobs=1).fit(X[order], y[order])
        T = np.stack([t.predict(X[left]) for t in rf.estimators_]); s = T.mean(0) - kappa*T.std(0)
        pick = left[np.argsort(s, kind='stable')[:B]]; order += list(pick); left = np.setdiff1d(left, pick)
    order += list(left)
    return counts(order, fast, d.grp.to_numpy(), B)


def main():
    OUT.mkdir(parents=True, exist_ok=True); res = {}; t0 = time.time()
    for P in pools():
        d = P['d']; y = d.y.to_numpy(float); g = d.grp.to_numpy(); B = P['B']
        n03 = int((y < 0.3).sum()); thr_main = 0.3 if n03 >= 30 else 0.5
        r = {'n paths': len(d), 'n groups': int(d.grp.nunique()), 'n fast <0.3': n03, 'n fast <0.5': int((y < 0.5).sum()), 'primary threshold': thr_main}
        for thr in sorted({thr_main, 0.5}):
            fast = y < thr; rr = {}
            rng = np.random.default_rng(SEED_RAND); R = [counts(rng.permutation(len(d)), fast, g, B) for _ in range(NRAND)]
            rr['S0 random'] = {k: {'mean': float(np.mean([x[k] for x in R])), '5-95%': [float(np.percentile([x[k] for x in R], 5)), float(np.percentile([x[k] for x in R], 95))]} for k in R[0]}
            rr['S1 hop length'] = counts(np.argsort(d.hop.to_numpy(), kind='stable'), fast, g, B)
            if P['bvse']: rr['S2 BVSE-NEB'] = counts(np.argsort(d.bvse.to_numpy(), kind='stable'), fast, g, B)
            rr['S3 ESB'] = counts(np.argsort(d.x.to_numpy(), kind='stable'), fast, g, B)
            jobs = [(P, P['F_esb'], 'esb', s, 1.0, thr) for s in SEEDS] + [(P, P['F_no'], 'random', s, 1.0, thr) for s in SEEDS] + [(P, P['F_esb'], 'esb', s, 0.0, thr) for s in SEEDS]
            with Pool(6) as pool: out = pool.map(al, jobs)
            for tag, part in (('S4 AL + ESB prior', out[:10]), ('S5 AL without ESB', out[10:20]), ('secondary S4 greedy (kappa 0)', out[20:])):
                rr[tag] = {k: {'median': float(np.median([x[k] for x in part])), 'min-max': [float(min(x[k] for x in part)), float(max(x[k] for x in part))]} for k in part[0]}
            r[f'threshold {thr}'] = rr; print(P['name'], thr, f'{time.time() - t0:.0f} s', flush=True)
        res[P['name']] = r
    V = {}
    for p in ('P1 LiTraj', 'P2 UMA-Li'):
        rr = res[p][f"threshold {res[p]['primary threshold']}"]; rnd = rr['S0 random']['N90']['mean']; e = rr['S3 ESB']['N90']
        V[p] = {'D1 ESB N90 <= 0.7 x random': bool(e <= 0.7*rnd), 'D2 ESB < hop length': bool(e < rr['S1 hop length']['N90']),
                'D3 AL median <= 0.9 x ESB': bool(rr['S4 AL + ESB prior']['N90']['median'] <= 0.9*e),
                'D4 AL+ESB < AL without ESB': bool(rr['S4 AL + ESB prior']['N90']['median'] < rr['S5 AL without ESB']['N90']['median']),
                'savings ESB vs random': 1 - e/rnd, 'savings AL vs random': 1 - rr['S4 AL + ESB prior']['N90']['median']/rnd}
    res['VERDICTS (primary threshold)'] = V
    res['VERDICTS both pools'] = {k: bool(V['P1 LiTraj'][k] and V['P2 UMA-Li'][k]) for k in V['P1 LiTraj'] if k.startswith('D')}
    (OUT/'results.json').write_text(json.dumps(res, indent=1, default=float)); print(json.dumps(res, indent=1, default=float))


if __name__ == '__main__':
    main()
