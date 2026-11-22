"""Round 50b (pre-registered addendum in experiments/activeneb50/protocol.md): UMA pools restricted to the held-out final split.
  experiments/dd_venv/bin/python -I -W ignore src/activeneb50b.py
"""
import json, os, sys, time
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import activeneb50 as A


def main():
    keys = set(pd.read_csv(A.OUT/'uma_final_keys.csv').key)
    _, P2, P3 = A.pools(); res = {}; t0 = time.time()
    for P, nm in ((P2, 'P2f UMA-final Li'), (P3, 'P3f UMA-final all ions')):
        d = P['d']; k = d.grp.astype(str) + '|' + d.path.astype(int).astype(str) + '|' + d.ion
        P = dict(P, name=nm, d=d[k.isin(keys).to_numpy()].reset_index(drop=True)); d = P['d']
        y = d.y.to_numpy(float); g = d.grp.to_numpy(); B = P['B']; n03 = int((y < 0.3).sum()); thr_main = 0.3 if n03 >= 30 else 0.5
        r = {'n paths': len(d), 'n groups': int(d.grp.nunique()), 'n fast <0.3': n03, 'n fast <0.5': int((y < 0.5).sum()), 'primary threshold': thr_main}
        for thr in sorted({thr_main, 0.5}):
            fast = y < thr; rr = {}
            rng = np.random.default_rng(A.SEED_RAND); R = [A.counts(rng.permutation(len(d)), fast, g, B) for _ in range(A.NRAND)]
            rr['S0 random'] = {q: {'mean': float(np.mean([x[q] for x in R])), '5-95%': [float(np.percentile([x[q] for x in R], 5)), float(np.percentile([x[q] for x in R], 95))]} for q in R[0]}
            rr['S1 hop length'] = A.counts(np.argsort(d.hop.to_numpy(), kind='stable'), fast, g, B)
            rr['S3 ESB'] = A.counts(np.argsort(d.x.to_numpy(), kind='stable'), fast, g, B)
            jobs = [(P, P['F_esb'], 'esb', s, 1.0, thr) for s in A.SEEDS] + [(P, P['F_no'], 'random', s, 1.0, thr) for s in A.SEEDS]
            with Pool(6) as pool: out = pool.map(A.al, jobs)
            for tag, part in (('S4 AL + ESB prior', out[:10]), ('S5 AL without ESB', out[10:])):
                rr[tag] = {q: {'median': float(np.median([x[q] for x in part])), 'min-max': [float(min(x[q] for x in part)), float(max(x[q] for x in part))]} for q in part[0]}
            r[f'threshold {thr}'] = rr; print(nm, thr, f'{time.time() - t0:.0f} s', flush=True)
        rr = r[f'threshold {thr_main}']; rnd = rr['S0 random']['N90']['mean']; e = rr['S3 ESB']['N90']
        r['verdicts (primary threshold)'] = {'D1 ESB N90 <= 0.7 x random': bool(e <= 0.7*rnd), 'D2 ESB < hop length': bool(e < rr['S1 hop length']['N90']),
            'D3 AL median <= 0.9 x ESB': bool(rr['S4 AL + ESB prior']['N90']['median'] <= 0.9*e),
            'D4 AL+ESB < AL without ESB': bool(rr['S4 AL + ESB prior']['N90']['median'] < rr['S5 AL without ESB']['N90']['median']),
            'savings ESB vs random': 1 - e/rnd, 'savings AL vs random': 1 - rr['S4 AL + ESB prior']['N90']['median']/rnd}
        res[nm] = r
    (A.OUT/'results_50b.json').write_text(json.dumps(res, indent=1, default=float))
    for nm, r in res.items():
        rr = r[f"threshold {r['primary threshold']}"]
        print(nm, {q: r[q] for q in ('n paths', 'n fast <0.3', 'primary threshold')})
        for s in ('S0 random', 'S1 hop length', 'S3 ESB', 'S4 AL + ESB prior', 'S5 AL without ESB'):
            v = rr[s]; print(f'  {s:20s}', {q: (v[q] if not isinstance(v[q], dict) else v[q].get('mean', v[q].get('median'))) for q in ('N50', 'N90', 'N100', 'N90 materials')})
        print('  verdicts', r['verdicts (primary threshold)'])


if __name__ == '__main__':
    main()
