"""Round 33: does ESB add information beyond BVSE? Equal-weight z-sum, pre-registered in experiments/discover33/protocol.md.
  experiments/feature_venv/bin/python -W ignore -m src.complement33
"""
import json
import numpy as np
import pandas as pd
from .common import ROOT
from . import components25 as C25
from . import novel26 as N26
from . import novel30 as N30
from . import dx29 as D29

OUT = ROOT/'experiments/discover33'; SEED = 63600; B = 2000
sp = lambda a, b: float(pd.Series(a).rank().corr(pd.Series(b).rank()))
z = lambda v: (v - np.nanmean(v))/np.nanstd(v)


def partial_sp(a, y, c):
    ra, ry, rc = [pd.Series(v).rank().to_numpy() for v in (a, y, c)]
    res = lambda u: u - np.polyval(np.polyfit(rc, u, 1), rc)
    return float(np.corrcoef(res(ra), res(ry))[0, 1])


def gboot(fn, grp):
    rng = np.random.default_rng(SEED); g = pd.Series(grp); u = g.unique(); idx = {k: np.where(g.values == k)[0] for k in u}; v = []
    for _ in range(B):
        i = np.concatenate([idx[k] for k in rng.choice(u, len(u))]); v.append(fn(i))
    return [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]


def litraj():
    S = C25.load_sets(); N30.attach(S); s = S['LiTraj']
    y, grp, t = s['y'], s['grp'], s['t']
    Bv = t.em_bvse.to_numpy(float); I = N26.minimax(s['EI1']); V = s['ESB']
    ok = np.isfinite(Bv) & np.isfinite(I) & np.isfinite(V) & np.isfinite(y); y, grp, Bv, I, V = y[ok], grp[ok], Bv[ok], I[ok], V[ok]
    out = {'n_paths': int(ok.sum()), 'n_materials': int(pd.Series(grp).nunique())}
    for nm, E in [('I1', I), ('ESB v1.0', V)]:
        f = lambda i: sp(z(Bv[i]) + z(E[i]), y[i]) - sp(Bv[i], y[i])
        within = lambda i: D29.within(z(Bv[i]) + z(E[i]), y[i], grp[i]) - D29.within(Bv[i], y[i], grp[i])
        out[nm] = {'rho BVSE': sp(Bv, y), f'rho {nm}': sp(E, y), 'rho BVSE+' + nm: sp(z(Bv) + z(E), y),
                   'delta': f(np.arange(len(y))), 'delta 95%': gboot(f, grp),
                   f'partial rho({nm}, y | BVSE)': partial_sp(E, y, Bv), 'partial 95%': gboot(lambda i: partial_sp(E[i], y[i], Bv[i]), grp),
                   'within-structure delta': within(np.arange(len(y))), 'within 95%': gboot(within, grp)}
        out[nm]['supported (delta lo > 0)'] = bool(out[nm]['delta 95%'][0] > 0)
    return out


def experimental():
    T = pd.read_csv(OUT/'tune_table.csv'); y = T.logsig.to_numpy(); fast = (y >= -4).astype(int)
    Bv = T.E_3D.to_numpy(float); V = T.ESB_3D.to_numpy(float)          # NaNs already filled with worst values in tune_table
    comb = lambda i: -(z(Bv[i]) + z(V[i]))
    f = lambda i: sp(comb(i), y[i]) - sp(-Bv[i], y[i]); grp = T.red.to_numpy(); a = np.arange(len(y))
    from sklearn.metrics import roc_auc_score, average_precision_score
    out = {'n': len(y), 'n_fast': int(fast.sum()), 'rho -BVSE': sp(-Bv, y), 'rho -ESB': sp(-V, y), 'rho combined': sp(comb(a), y),
           'delta': f(a), 'delta 95%': gboot(f, grp), 'partial rho(-ESB, logsig | BVSE)': partial_sp(-V, y, Bv),
           'partial 95%': gboot(lambda i: partial_sp(-V[i], y[i], Bv[i]), grp),
           'AUC -BVSE': roc_auc_score(fast, -Bv), 'AUC combined': roc_auc_score(fast, comb(a)),
           'AP -BVSE': average_precision_score(fast, -Bv), 'AP combined': average_precision_score(fast, comb(a))}
    out['supported (delta lo > 0)'] = bool(out['delta 95%'][0] > 0)
    return out


def main():
    out = {'test 1 LiTraj DFT-NEB': litraj(), 'test 2 experimental sigma (118)': experimental()}
    (OUT/'complement_summary.json').write_text(json.dumps(out, indent=1, default=float)); print(json.dumps(out, indent=1, default=float))


if __name__ == '__main__':
    main()
