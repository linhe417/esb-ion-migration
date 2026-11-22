"""Optional ASE/DeePMD fixed-cell smoke/MD runner. No pretrained weights bundled.

Smoke mode benchmarks a supplied model; it never estimates conductivity. Production
requires separately validated model/configurations, time/size/seed convergence.
"""
from pathlib import Path
import argparse, hashlib, json, os, sys, time
for _key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','DP_INTRA_OP_PARALLELISM_THREADS','DP_INTER_OP_PARALLELISM_THREADS']:
    os.environ.setdefault(_key,'1')
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'experiments/vendor'))

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--structure', type=Path, required=True)
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--temperature-K', type=float, default=600)
    p.add_argument('--mode', choices=['smoke', 'production'], default='smoke')
    p.add_argument('--equilibration-steps', type=int, default=100)
    p.add_argument('--steps', type=int, default=200)
    p.add_argument('--sample-every', type=int, default=10)
    p.add_argument('--timestep-fs', type=float, default=1)
    p.add_argument('--seed', type=int, default=17)
    args = p.parse_args()
    if args.output.exists(): raise ValueError('Choose a new output directory to preserve prior runs')
    if not args.model.is_file(): raise ValueError('A downloaded, compatible pretrained model file is required')
    if min(args.steps, args.sample_every, args.timestep_fs, args.temperature_K) <= 0 or args.equilibration_steps < 0:
        raise ValueError('Positive production parameters and nonnegative equilibration required')
    if args.equilibration_steps % args.sample_every:
        raise ValueError('Equilibration steps must be divisible by sample interval for uniform frame times')
    if args.mode == 'smoke' and args.steps > 1000: raise ValueError('Smoke mode capped at 1000 steps')
    if args.mode == 'production' and args.steps < 100000:
        raise ValueError('Production starts at >=100000 steps; this minimum does not establish convergence')
    from ase.io import read
    from ase.optimize import FIRE
    from ase.md.langevin import Langevin
    from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary
    from ase import units
    from ase.constraints import FixCom
    from src.crystal_pilot import site_species
    try:
        from deepmd.calculator import DP
    except ImportError as e:
        raise SystemExit('DeePMD runtime is absent. Install a model-compatible runtime in a separate environment; no MD was run.') from e
    a = read(args.structure)
    if any(len(s) != 1 or abs(sum(s.values())-1) > 1e-8 for s in site_species(a)):
        raise ValueError('Fractional/mixed occupancy is not an MD configuration; supply explicit integer occupations')
    if not a.pbc.all(): raise ValueError('Periodic structure required')
    # No rounding of fractional occupancy or automatic removal of split sites.
    dist = a.get_all_distances(mic=True); np.fill_diagonal(dist, np.inf)
    if dist.min() < 1.2: raise ValueError('Overlapping/too-close starting sites; inspect structure')
    args.output.mkdir(parents=True)
    a.calc = DP(model=str(args.model.resolve()))
    start = time.perf_counter()
    FIRE(a, logfile=str(args.output/'relax.log')).run(fmax=.05, steps=200)
    if np.linalg.norm(a.get_forces(), axis=1).max() > .05:
        raise RuntimeError('Starting configuration did not relax within 200 steps; inspect model and disorder')
    rng = np.random.default_rng(args.seed)
    MaxwellBoltzmannDistribution(a, temperature_K=args.temperature_K, rng=rng)
    Stationary(a)
    a.set_constraint(FixCom())
    dyn = Langevin(a, args.timestep_fs*units.fs, temperature_K=args.temperature_K,
                   friction=.01/units.fs, rng=rng, fixcm=False)
    dyn.run(args.equilibration_steps)
    li = np.flatnonzero(a.numbers == 3); framework = np.flatnonzero(a.numbers != 3)
    if not len(li) or not len(framework): raise ValueError('Li and framework both required')
    li_frames = []; sample_steps = []
    def sample():
        if sample_steps and sample_steps[-1] == dyn.nsteps: return
        # ASE stores unwrapped Cartesian coordinates; do not call atoms.wrap().
        pos = a.get_positions()
        drift = np.average(pos[framework], axis=0, weights=a.get_masses()[framework])
        li_frames.append(pos[li] - drift)
        sample_steps.append(dyn.nsteps)
    sample(); dyn.attach(sample, interval=args.sample_every); dyn.run(args.steps)
    np.savez_compressed(args.output/'Li_unwrapped.npz', Li_positions_A=np.array(li_frames),
                        frame_dt_ps=args.sample_every*args.timestep_fs/1000,
                        volume_A3=a.get_volume(), temperature_K=args.temperature_K,
                        positions_are_unwrapped=True, framework_drift_removed=True)
    report = {'mode': args.mode, 'steps': args.steps, 'n_atoms': len(a),
              'wall_seconds_including_relaxation': time.perf_counter()-start,
              'model_sha256': hashlib.sha256(args.model.read_bytes()).hexdigest(),
              'structure_sha256': hashlib.sha256(args.structure.read_bytes()).hexdigest(),
              'conductivity_calculated': False,
              'note': 'smoke is timing/stability only; production needs separate transport analysis and convergence checks'}
    (args.output/'run_metadata.json').write_text(json.dumps(report, indent=2)); print(json.dumps(report, indent=2))

if __name__ == '__main__': main()
