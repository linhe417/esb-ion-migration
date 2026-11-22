"""Round 44: does a single 'Li partially occupied in CIF' indicator predict OBELiX log sigma? (experiments/obelix44/protocol.md)"""
import json, warnings
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr
warnings.filterwarnings('ignore')
ROOT = Path(__file__).resolve().parents[1]; OUT = ROOT/'experiments/obelix44'


def occ(f):
    from pymatgen.io.cif import CifParser
    s = CifParser(str(ROOT/f), occupancy_tolerance=1.05).parse_structures(primitive=False)[0]
    li = [x for x in s if 'Li' in [e.symbol for e in x.species]]; p = [x.species.num_atoms < 0.99 or len(x.species) > 1 for x in li]
    return int(any(p)), float(np.mean(p)) if p else np.nan


def main():
    S = pd.read_csv(ROOT/'data/processed/unified/structure_manifest.csv')
    U = pd.read_csv(ROOT/'data/processed/unified/measurement_records.csv', low_memory=False)
    U = U[(U.sigma_relation == '=') & U.log10_sigma_S_cm.notna()][['record_id', 'log10_sigma_S_cm', 'leakage_group_id']]
    D = S[['record_id', 'cif_path']].merge(U, on='record_id'); r = [occ(f) for f in D.cif_path]
    D['P'] = [a for a, _ in r]; D['f'] = [b for _, b in r]; D = D.rename(columns={'log10_sigma_S_cm': 'y', 'leakage_group_id': 'g'})
    sp = lambda d, c: float(spearmanr(d[c], d.y)[0])
    u = D.g.unique(); idx = {k: np.where(D.g.to_numpy() == k)[0] for k in u}; rng = np.random.default_rng(65440); bs = []
    for _ in range(2000): bs.append(sp(D.iloc[np.concatenate([idx[k] for k in rng.choice(u, len(u))])], 'P'))
    out = {'n': len(D), 'n families': int(D.g.nunique()), 'n P=1': int(D.P.sum()), 'median logsig P=1 / P=0': [float(D[D.P == 1].y.median()), float(D[D.P == 0].y.median())],
           'rho(P, logsig)': sp(D, 'P'), '95%': [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], 'rho(f, logsig)': sp(D.dropna(subset=['f']), 'f')}
    out['CONFOUND HOLDS ON OBELiX'] = bool(out['rho(P, logsig)'] >= 0.30 and out['95%'][0] > 0)
    fold = {k: i % 5 for i, k in enumerate(np.random.default_rng(65441).permutation(u))}; D['fold'] = D.g.map(fold); err = []
    for k in range(5):
        tr, te = D[D.fold != k], D[D.fold == k]; m = tr.groupby('P').y.mean(); err += list(np.abs(te.y - te.P.map(m).fillna(tr.y.mean())))
    out['grouped 5-fold MAE, two-level P predictor'] = float(np.mean(err)); out['grouped 5-fold MAE, global mean'] = float(np.mean(np.abs(D.y - D.y.mean())))
    c = []
    for _, d in D.groupby('g'):
        a, b = d[d.P == 1].y.to_numpy(), d[d.P == 0].y.to_numpy()
        if len(a) and len(b): c += [float(x > z) + 0.5*(x == z) for x in a for z in b]
    out['within-family concordance (pairs with different P)'] = (float(np.mean(c)) if c else None, len(c))
    OUT.mkdir(parents=True, exist_ok=True); D.to_csv(OUT/'table.csv', index=False); (OUT/'results.json').write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
