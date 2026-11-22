"""Paper v4.3 check (descriptive, no new labels): Section 4.1 of the paper was computed with the round-15 grid
(11 planes x 181 points), the registered held-out evaluation made before specification v1.0 was frozen.
This script recomputes the same statistics with ESB v1.0 (7 x 81, cached round-25 grid energies) so the paper can
state both. Same bootstrap code and seed as reports/paper_c2/build_paper.py.

Run (project root): experiments/feature_venv/bin/python -W ignore src/paper_checks43.py
Output: experiments/paper_checks43/section41_v10.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'reports/paper_c2')); sys.argv = sys.argv[:1]
import build_paper as B  # noqa: E402

OUT = ROOT/'experiments/paper_checks43'


def v10_values():
    z = np.load(ROOT/'experiments/components25/grid_uma.npz', allow_pickle=True)
    E = z['Ec'][:, 1].astype(float) + 0.1*z['Es'].astype(float)            # rho = 1.5 A (index 1), lambda = 0.1
    g = E[:, 2:].reshape(len(E), 7, 81)
    ids = pd.Series(z['ids']).str.split('|', expand=True); ids.columns = ['icsd', 'path', 'ion']
    ids['path'] = ids.path.astype(int); ids['C2v10'] = g.min(2).max(1) - (E[:, 0] + E[:, 1])/2
    return ids


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d = B.load(); d['path'] = d.path.astype(int)
    d = d.merge(v10_values(), on=['icsd', 'path', 'ion'], how='left')
    assert d.C2v10.notna().all()
    res = {'n paths': int(len(d)), 'rho(round-15 grid, v1.0) all paths': float(spearmanr(d[B.C2], d.C2v10).statistic)}
    fin, disc = d[d.split == 'final'], d[d.S1_dd.notna()]
    for nm, col in [('round15_11x181', B.C2), ('v1.0_7x81', 'C2v10')]:
        B.rng = np.random.default_rng(61130)
        rows = {}
        for ion in B.IONS:
            g = fin[fin.ion == ion].dropna(subset=[B.C2, 'dd_lin']).reset_index(drop=True); y = g.E_KRA.to_numpy(); low = (y < B.THR[ion]).astype(int)
            (rl, rh), (al, ah) = B.boot_diff(g, col, 'dd_lin', y, low, g.icsd.to_numpy())
            h = disc[disc.ion == ion].dropna(subset=[B.C2, 'S1_dd']).reset_index(drop=True); yh = h.E_KRA.to_numpy(); lowh = (yh < B.THR[ion]).astype(int)
            (rl2, rh2), (al2, ah2) = B.boot_diff(h, col, 'S1_dd', yh, lowh, h.icsd.to_numpy())
            o = np.argsort(g[col].to_numpy())
            rows[ion] = {'fin_n': len(g), 'fin_rho': float(spearmanr(g[col], y).statistic), 'fin_rho_dl': float(spearmanr(g.dd_lin, y).statistic),
                         'fin_rho_ci': [float(rl), float(rh)], 'fin_auc': float(B.auc(low, -g[col])), 'fin_auc_dl': float(B.auc(low, -g.dd_lin)),
                         'fin_auc_ci': [float(al), float(ah)], 'top_half_recovery': float(low[o][:len(g)//2].sum()/low.sum()),
                         'disc_n': len(h), 'disc_rho': float(spearmanr(h[col], yh).statistic), 'disc_rho_ci': [float(rl2), float(rh2)],
                         'disc_auc': float(B.auc(lowh, -h[col])), 'disc_auc_ci': [float(al2), float(ah2)]}
        rows['disc_mean_auc'] = float(np.mean([rows[i]['disc_auc'] for i in B.IONS]))
        res[nm] = rows
    (OUT/'section41_v10.json').write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
