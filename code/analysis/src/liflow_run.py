"""Run LiFlow (Nam et al., Nat. Mach. Intell. 2025; github.com/learningmatter-mit/liflow @ e6fc475) universal
propagator + corrector on project structures. Standalone: run with experiments/liflow_venv/bin/python.

Safety: checkpoints are read with torch.load(weights_only=True) and an allowlist of the omegaconf/builtin types that
a static pickletools scan showed they reference; the model is built from the stored cfg and the state_dict loaded
with strict=True. Lightning's load_from_checkpoint (full unpickling) is not used.
Positions and lattice are passed as float32: current vesin rejects mixed float32/float64 inputs.

Element index: the universal-set element_index.npy is inside the 153 GB data archive. The LGPS dataset's
element_index.npy (streamed from the same archive) has the same 77 elements sorted by Z as the universal
model's 77 embeddings, so it is used here.

  python src/liflow_run.py --names 255749 92200 --temps 800 --prior-li 0 1 --seeds 1 --out experiments/liflow/smoke.csv
"""
import argparse
import collections
import time
import typing
from pathlib import Path

import ase.io
import numpy as np
import pandas as pd
import torch
from omegaconf import DictConfig, ListConfig
from omegaconf.base import ContainerMetadata, Metadata
from omegaconf.nodes import AnyNode

from liflow.model.modules import FlowModule
from liflow.utils.inference import FlowSimulator
from liflow.utils.prior import get_prior

ROOT = Path(__file__).resolve().parents[1]
VEND = ROOT/'experiments/liflow_vendor'
STRUCT = ROOT/'data/processed/physical_integer_v1/structures'
torch.serialization.add_safe_globals([DictConfig, ListConfig, ContainerMetadata, Metadata, AnyNode, typing.Any,
                                      collections.defaultdict, collections.OrderedDict, dict, list, int])
torch.set_num_threads(1)
MIN_LEN = 10.0      # supercell: every lattice vector >= 10 Å (2 x the 5 Å cutoff)
STEPS, FLOW_STEPS, SOLVER, RETRIES = 25, 10, 'euler', 0     # repo liflow/config/test.yaml
PS_PER_STEP = 1.0   # universal set: 25 ps trajectories, 25 steps


def load(name):
    ck = torch.load(VEND/f'repo/ckpt/{name}.ckpt', map_location='cpu', weights_only=True)
    m = FlowModule(ck['hyper_parameters']['cfg'])
    m.load_state_dict(ck['state_dict'], strict=True)
    return m.eval()


def supercell(atoms):
    reps = [max(1, int(np.ceil(MIN_LEN/np.linalg.norm(v)))) for v in atoms.cell.array]
    return atoms.repeat(reps), reps


def simulate(P, C, elem_idx, atoms, temp, prior_li, prior_frame, seed):
    pp = P.cfg.propagate_prior; cp = C.cfg.correct_prior
    sim = FlowSimulator(propagate_model=P, propagate_prior=get_prior(pp.class_name, **pp.params, seed=seed),
                        atomic_numbers=atoms.numbers, element_idx=elem_idx, lattice=atoms.cell.array.astype(np.float32), temp=temp,
                        correct_model=C, correct_prior=get_prior(cp.class_name, **cp.params, seed=seed),
                        scale_Li_index=prior_li, scale_frame_index=prior_frame)
    torch.manual_seed(seed)
    traj = np.array(sim.run(atoms.positions.astype(np.float32), steps=STEPS, flow_steps=FLOW_STEPS, solver=SOLVER,
                            num_retries=RETRIES))
    li = atoms.numbers == 3
    sd = np.sum((traj - traj[0])**2, axis=-1)
    msd_li = sd[-1, li].mean(); msd_fr = sd[-1, ~li].mean()
    t = (len(traj)-1)*PS_PER_STEP
    return {'steps_done': len(traj)-1, 'msd_Li_A2': float(msd_li), 'msd_frame_A2': float(msd_fr),
            'msd_t_Li_A2_per_ps': float(msd_li/t) if t else np.nan, 'msd_t_frame_A2_per_ps': float(msd_fr/t) if t else np.nan}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--names', nargs='+', required=True)
    ap.add_argument('--struct-seed', default='17')
    ap.add_argument('--temps', nargs='+', type=float, default=[800])
    ap.add_argument('--prior-li', nargs='+', type=int, default=[0, 1])
    ap.add_argument('--prior-frame', type=int, default=0)
    ap.add_argument('--seeds', nargs='+', type=int, default=[1])
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    P, C = load('P_universal'), load('C_universal')
    elem_idx = np.load(VEND/'element_index/data__LGPS__element_index.npy', allow_pickle=False)
    rows = []
    for n in a.names:
        at0 = ase.io.read(STRUCT/f'{n}_s{a.struct_seed}.extxyz')
        at, reps = supercell(at0)
        bad = [int(z) for z in set(at.numbers) if z >= len(elem_idx) or elem_idx[z] < 0]
        for T in a.temps:
            for pl in a.prior_li:
                for s in a.seeds:
                    t0 = time.time()
                    r = {'name': n, 'struct_seed': a.struct_seed, 'atoms': len(at), 'reps': 'x'.join(map(str, reps)),
                         'temp_K': T, 'prior_Li': pl, 'prior_frame': a.prior_frame, 'seed': s}
                    if bad:
                        r['error'] = f'elements outside model: {bad}'
                    else:
                        r.update(simulate(P, C, elem_idx, at, T, pl, a.prior_frame, s))
                    r['seconds'] = time.time()-t0
                    rows.append(r); print(r, flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(a.out, index=False)


if __name__ == '__main__':
    main()
