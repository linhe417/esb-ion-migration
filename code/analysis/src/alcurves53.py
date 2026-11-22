"""Round 53 (display only, no new decision): discovery curves of the round-50/50b active-learning simulation.
Replays exactly the pre-registered strategies of src/activeneb50.py (same pools, seeds and learner) at the primary 0.3 eV threshold,
records the fraction of fast paths found after every batch, and checks that N50/N90/N100 equal results.json / results_50b.json.
  experiments/dd_venv/bin/python -I -W ignore src/alcurves53.py
"""
import json, os, sys
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestRegressor
import activeneb50 as A

OUT = A.ROOT/'experiments/alcurves53'


def al_order(args):
    P, F, init, seed, kappa, thr = args                      # identical to activeneb50.al, but returns the order
    d = P['d']; X = d[F].to_numpy(float); y = d.y.to_numpy(float); fast = y < thr; B = P['B']; n = len(d)
    rng = np.random.default_rng(seed)
    first = list(np.argsort(d.x.to_numpy(), kind='stable')[:B]) if init == 'esb' else list(rng.choice(n, B, replace=False))
    order = list(first); left = np.setdiff1d(np.arange(n), order)
    while fast[order].sum() < fast.sum() and len(left):
        rf = RandomForestRegressor(n_estimators=200, min_samples_leaf=3, max_features=0.5, random_state=seed, n_jobs=1).fit(X[order], y[order])
        T = np.stack([t.predict(X[left]) for t in rf.estimators_]); s = T.mean(0) - kappa*T.std(0)
        pick = left[np.argsort(s, kind='stable')[:B]]; order += list(pick); left = np.setdiff1d(left, pick)
    order += list(left)
    return np.array(order)


def curve(order, fast, B):
    ends = np.unique(np.r_[np.arange(B, len(order), B), len(order)])
    cum = np.cumsum(fast[order]); return ends, cum[ends - 1]/fast.sum()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    P1, P2, _ = A.pools(); keys = set(pd.read_csv(A.OUT/'uma_final_keys.csv').key)
    d = P2['d']; k = d.grp.astype(str) + '|' + d.path.astype(int).astype(str) + '|' + d.ion
    P2f = dict(P2, name='P2f UMA-final Li', d=d[k.isin(keys).to_numpy()].reset_index(drop=True))
    ref = json.loads((A.OUT/'results.json').read_text()); ref.update(json.loads((A.OUT/'results_50b.json').read_text()))
    rows, checks = [], {}
    for P in (P1, P2f):
        d = P['d']; y = d.y.to_numpy(float); fast = y < 0.3; g = d.grp.to_numpy(); B = P['B']; R = ref[P['name']]['threshold 0.3']
        rng = np.random.default_rng(A.SEED_RAND); perms = [rng.permutation(len(d)) for _ in range(A.NRAND)]
        C = np.mean([curve(p, fast, B)[1] for p in perms], axis=0); ends = curve(perms[0], fast, B)[0]
        rows += [dict(pool=P['name'], strategy='random order (mean of 200)', n=int(e), found=float(c), seed=-1) for e, c in zip(ends, C)]
        static = [('hop length', 'hop', 'S1 hop length'), ('ESB order', 'x', 'S3 ESB')] + ([('BVSE-NEB order', 'bvse', 'S2 BVSE-NEB')] if P['bvse'] else [])
        for lab, col, key in static:
            o = np.argsort(d[col].to_numpy(), kind='stable'); e, c = curve(o, fast, B)
            rows += [dict(pool=P['name'], strategy=lab, n=int(a), found=float(b), seed=-1) for a, b in zip(e, c)]
            checks[f"{P['name']} {lab}"] = A.counts(o, fast, g, B)['N90'] == R[key]['N90']
        jobs = [(P, P['F_esb'], 'esb', s, 1.0, 0.3) for s in A.SEEDS] + [(P, P['F_no'], 'random', s, 1.0, 0.3) for s in A.SEEDS]
        with Pool(6) as pool: orders = pool.map(al_order, jobs)
        for tag, key, part in (('active learning with ESB prior', 'S4 AL + ESB prior', orders[:10]), ('active learning without ESB', 'S5 AL without ESB', orders[10:])):
            n90 = [A.counts(o, fast, g, B)['N90'] for o in part]
            checks[f"{P['name']} {tag} median N90"] = float(np.median(n90)) == R[key]['N90']['median']
            for s, o in zip(A.SEEDS, part):
                e, c = curve(o, fast, B); rows += [dict(pool=P['name'], strategy=tag, n=int(a), found=float(b), seed=s) for a, b in zip(e, c)]
        print(P['name'], 'done', flush=True)
    pd.DataFrame(rows).to_csv(OUT/'curves.csv', index=False)
    (OUT/'checks.json').write_text(json.dumps(checks, indent=1)); print(json.dumps(checks, indent=1))
    assert all(checks.values()), 'replay does not reproduce round 50/50b'


if __name__ == '__main__':
    main()
