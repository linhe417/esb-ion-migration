"""Round 55: does an ESB-guided initial path speed up CI-NEB? (protocols/nebinit55/protocol.md)

Potential: CHGNet (pretrained, CPU). Arms: IDPP, and IDPP with the migrating atom placed on the ESB polyline.
Input : data/external/uma_neb_figshare/umaneb_data.zip; code/results/uma_neb/path_barriers.csv; code/results/escc_round18/analysis_table.csv
Output: code/results/nebinit55/{sample.csv, runs.jsonl, results.json}
Run   : <venv>/bin/python code/analysis/src/nebinit55.py sample | run [n_workers] | evaluate
"""
import json
import os
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO/'code')); sys.path.insert(0, str(Path(__file__).resolve().parent))
OUT = REPO/'code/results/nebinit55'
ZIP = REPO/'data/external/uma_neb_figshare/umaneb_data.zip'
SEED, NBOOT, PER_ION, MAX_ATOMS = 55055, 2000, 15, 160
NEB_FMAX, NEB_STEPS, RELAX_FMAX, RELAX_STEPS = 0.05, 400, 0.02, 500


def sample():
    import tsgeom54 as t
    OUT.mkdir(parents=True, exist_ok=True)
    pb = pd.read_csv(REPO/'code/results/uma_neb/path_barriers.csv', dtype={'icsd': str})
    sp = pd.read_csv(REPO/'code/results/escc_round18/analysis_table.csv', dtype={'icsd': str})[['icsd', 'path', 'ion', 'split']]
    d = sp.merge(pb.drop(columns='ion'), on=['icsd', 'path'])
    d = d[(d.split == 'final') & d.ts_image.between(1, 5)].copy()
    with zipfile.ZipFile(ZIP) as z:
        d['natoms'] = [len(t.read_poscar(z.read(f'S1_data/{r.icsd}_{r.path}_0_relax').decode())) for r in d.itertuples()]
    d = d[d.natoms <= MAX_ATOMS]
    d['icsd_int'] = d.icsd.astype(int)
    rng = np.random.default_rng(SEED); picks = []
    for ion in ['Li', 'Na', 'K', 'Mg']:
        c = d[d.ion == ion].sort_values(['icsd_int', 'path']).reset_index(drop=True)
        picks.append(c.iloc[np.sort(rng.choice(len(c), PER_ION, replace=False))])
        print(ion, 'candidates', len(c))
    s = pd.concat(picks)[['icsd', 'path', 'ion', 'natoms', 'hop_A', 'E_kra_eV', 'ts_image']]
    s.to_csv(OUT/'sample.csv', index=False); print(s.groupby('ion').size().to_dict(), 'atoms', s.natoms.describe().to_dict())


def run_path(args):
    icsd, path, ion = args
    import torch
    torch.set_num_threads(1)
    from ase.mep import NEB
    from ase.optimize import FIRE
    from pymatgen.io.ase import AseAtomsAdaptor
    from chgnet.model import CHGNet
    from chgnet.model.dynamics import CHGNetCalculator
    import tsgeom54 as t
    from esb.cutoffs import cutoffs
    from esb.oxidation import ANIONS, Q_ION, oxidation_dict
    from esb.structure import _cloud
    model = CHGNet.load(verbose=False)
    calc = lambda: CHGNetCalculator(model=model, use_device='cpu')  # noqa: E731
    rec = dict(icsd=icsd, path=int(path), ion=ion)
    t0 = time.time()
    with zipfile.ZipFile(ZIP) as z:
        s0 = t.read_poscar(z.read(f'S1_data/{icsd}_{path}_0_relax').decode())
        s6 = t.read_poscar(z.read(f'S1_data/{icsd}_{path}_6_relax').decode())
    k = t.path_geometry([s0]*6 + [s6], ion)[0]   # furthest-moving atom of the mobile species

    def mic(v, cell):
        return v - cell.T @ np.round(np.linalg.solve(cell.T, v))

    ends = []
    for s in (s0, s6):
        a = AseAtomsAdaptor.get_atoms(s); a.calc = calc(); p0 = a.positions[k].copy()
        opt = FIRE(a, logfile=None); conv = opt.run(fmax=RELAX_FMAX, steps=RELAX_STEPS)
        disp = float(np.linalg.norm(mic(a.positions[k] - p0, a.cell.array)))
        ends.append((a, bool(conv), disp, opt.nsteps))
    rec.update(relax_converged=[e[1] for e in ends], relax_mover_disp=[e[2] for e in ends], relax_steps=[e[3] for e in ends])
    if not all(e[1] for e in ends) or max(e[2] for e in ends) > 0.5:
        rec['excluded'] = True; rec['wall_s'] = time.time() - t0
        return rec
    rec['excluded'] = False
    ai, af = ends[0][0], ends[1][0]
    E_ends = [ai.get_potential_energy(), af.get_potential_energy()]
    # unwrap the final end point of the mover relative to the initial one (minimum image)
    M = ai.cell.array
    dv = mic(af.positions[k] - ai.positions[k], M)
    x0 = ai.positions[k].copy(); x1 = x0 + dv
    # ESB polyline on the relaxed initial end point (v1.0, frozen)
    si = AseAtomsAdaptor.get_structure(ai)
    ox = oxidation_dict(si.composition + {ion: 1})
    fw = si.copy(); fw.remove_sites([k])
    el = np.array([x.specie.symbol for x in fw]); q = np.array([ox.get(e, 0.0) for e in el]); cat = np.array([e not in ANIONS for e in el])
    L = float(np.linalg.norm(dv))
    cloud, _, _, elc, qc, catc = _cloud(fw, el, q, cat, 0.5*L + 1.5 + 6.5 + 1.0)
    esb, mins, kstar, sl = t.esb_path_points(cloud, elc, qc, catc, x0, x1, Q_ION[ion], cutoffs(ion))
    poly_s = np.concatenate([[0.0], sl, [1.0]]); poly = np.vstack([x0, mins, x1])
    rec.update(esb=esb, hop_A=L)
    arms = {}
    for arm in ['IDPP', 'ESB']:
        imgs = [ai.copy()] + [ai.copy() for _ in range(5)] + [af.copy()]
        neb = NEB(imgs, k=0.1, climb=True, method='improvedtangent')
        neb.interpolate(method='idpp', mic=True)
        if arm == 'ESB':
            for i in range(1, 6):
                s = i/6
                imgs[i].positions[k] = np.array([np.interp(s, poly_s, poly[:, c]) for c in range(3)])
        for im in imgs: im.calc = calc()
        e_init = [im.get_potential_energy() for im in imgs[1:-1]]
        ta = time.time()
        opt = FIRE(neb, logfile=None); conv = opt.run(fmax=NEB_FMAX, steps=NEB_STEPS)
        e_fin = [im.get_potential_energy() for im in imgs[1:-1]]
        ref = 0.5*(E_ends[0] + E_ends[1])
        ci = int(np.argmax(e_fin)) + 1
        arms[arm] = dict(converged=bool(conv), steps=int(opt.nsteps), force_calls=5*int(opt.nsteps),
                         init_barrier=float(max(e_init) - ref), final_barrier=float(max(e_fin) - ref), climbing_image=ci,
                         ts_pos=imgs[ci].positions[k].tolist(), wall_s=time.time() - ta)
    rec['arms'] = arms; rec['wall_s'] = time.time() - t0
    return rec


def run(nw, limit=None):
    s = pd.read_csv(OUT/'sample.csv', dtype={'icsd': str})
    done = set()
    fn = OUT/'runs.jsonl'
    if fn.exists():
        for ln in fn.read_text().splitlines():
            r = json.loads(ln); done.add((r['icsd'], r['path']))
    todo = [(r.icsd, int(r.path), r.ion) for r in s.itertuples() if (r.icsd, int(r.path)) not in done]
    if limit: todo = todo[:limit]  # execution batching only (wall-clock limit); does not change the sample
    print('to do', len(todo), flush=True)
    import multiprocessing as mp
    with mp.get_context('spawn').Pool(nw) as pool, open(fn, 'a') as f:
        for rec in pool.imap_unordered(run_path, todo):
            f.write(json.dumps(rec) + '\n'); f.flush()
            print(rec['icsd'], rec['path'], rec['ion'], 'excluded' if rec['excluded'] else
                  {a: (v['converged'], v['steps']) for a, v in rec['arms'].items()}, round(rec['wall_s']), flush=True)


def evaluate():
    from scipy.stats import wilcoxon
    import chgnet
    R = [json.loads(ln) for ln in (OUT/'runs.jsonl').read_text().splitlines()]
    ok = [r for r in R if not r['excluded']]
    rows = [dict(icsd=r['icsd'], path=r['path'], ion=r['ion'], esb=r['esb'],
                 **{f'{a}_{k}': v for a in ('IDPP', 'ESB') for k, v in r['arms'][a].items() if k != 'ts_pos'}) for r in ok]
    t = pd.DataFrame(rows); t.to_csv(OUT/'paths.csv', index=False)
    sI = np.where(t.IDPP_converged, t.IDPP_steps, NEB_STEPS); sE = np.where(t.ESB_converged, t.ESB_steps, NEB_STEPS)
    D = sI - sE
    rng = np.random.default_rng(SEED)
    meds = [np.median(D[rng.integers(0, len(D), len(D))]) for _ in range(NBOOT)]
    ci = [float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))]
    verdict = 'ESB faster' if ci[0] > 0 else ('ESB slower' if ci[1] < 0 else 'no difference')
    dB = (t.IDPP_final_barrier - t.ESB_final_barrier).abs()
    both = t.IDPP_converged & t.ESB_converged
    res = dict(chgnet_package=chgnet.__version__, sampled=len(R), excluded=len(R) - len(ok), analysed=len(ok),
               N1=dict(median_D=float(np.median(D)), ci=ci, wilcoxon_p_one_sided=float(wilcoxon(D, alternative='greater').pvalue) if np.any(D) else 1.0,
                       verdict=verdict, median_steps_IDPP=float(np.median(sI)), median_steps_ESB=float(np.median(sE)),
                       mean_steps_IDPP=float(sI.mean()), mean_steps_ESB=float(sE.mean())),
               desc=dict(converged_IDPP=float(t.IDPP_converged.mean()), converged_ESB=float(t.ESB_converged.mean()),
                         median_step_ratio_ESB_over_IDPP=float(np.median(sE/np.maximum(sI, 1))),
                         frac_ESB_fewer=float((sE < sI).mean()), frac_equal=float((sE == sI).mean()),
                         same_saddle_frac_both_converged=float((dB[both] <= 0.02).mean()) if both.any() else None,
                         n_both_converged=int(both.sum()),
                         lower_barrier_when_different={'ESB': int(((t.ESB_final_barrier < t.IDPP_final_barrier - 0.02) & both).sum()),
                                                       'IDPP': int(((t.IDPP_final_barrier < t.ESB_final_barrier - 0.02) & both).sum())},
                         median_init_minus_final_IDPP=float(np.median(t.IDPP_init_barrier - t.IDPP_final_barrier)),
                         median_init_minus_final_ESB=float(np.median(t.ESB_init_barrier - t.ESB_final_barrier)),
                         per_ion={ion: dict(n=int(len(g)), median_steps_IDPP=float(np.median(np.where(g.IDPP_converged, g.IDPP_steps, NEB_STEPS))),
                                            median_steps_ESB=float(np.median(np.where(g.ESB_converged, g.ESB_steps, NEB_STEPS))))
                                  for ion, g in t.groupby('ion')},
                         wall_hours=float(sum(r['wall_s'] for r in R)/3600)))
    (OUT/'results.json').write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'sample': sample()
    elif cmd == 'run': run(int(sys.argv[2]) if len(sys.argv) > 2 else 4, int(sys.argv[3]) if len(sys.argv) > 3 else None)
    elif cmd == 'evaluate': evaluate()
