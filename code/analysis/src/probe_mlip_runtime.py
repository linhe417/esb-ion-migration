"""Bounded CPU-only checkpoint/inference probe; never disable safe weight loading."""
from pathlib import Path
import argparse, contextlib, importlib.metadata, json, os, resource, time, traceback

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'experiments/crystal_pilot/mlip_runtime_probe.json'
for key in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'DP_INTRA_OP_PARALLELISM_THREADS', 'DP_INTER_OP_PARALLELISM_THREADS']:
    os.environ[key] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = ''

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--md-smoke-steps',type=int,default=0)
    parser.add_argument('--md-output',type=Path,default=OUT.parent/'lgps_legacy_smoke')
    args = parser.parse_args()
    if not 0 <= args.md_smoke_steps <= 20: raise ValueError('This diagnostic is capped at 20 MD steps')
    result = {'model': 'data/raw/mlip_pilot/SSE-VASP-dpa2.pt', 'model_loaded': False,
              'energy_forces_evaluated': False, 'MD_run': False, 'conductivity_calculated': False}
    start = time.perf_counter()
    try:
        import numpy as np
        import torch
        from ase.io import read
        from deepmd.calculator import DP
        # DeePMD sets inter-op threads itself on import; don't set them twice.
        torch.set_num_threads(1)
        result['versions'] = {k: importlib.metadata.version(k) for k in ['deepmd-kit','torch','numpy','ase']}
        derived = ROOT/'data/raw/mlip_pilot/SSE-VASP-dpa2.weights_only.pt'
        if derived.exists(): result['model'] = str(derived.relative_to(ROOT))
        model = ROOT/result['model']
        # Narrow compatibility allowlist for this public checkpoint's NumPy scalars.
        if hasattr(torch.serialization,'safe_globals'):
            core = getattr(np,'_core',np.core)
            allowed = [(core.multiarray.scalar, 'numpy.core.multiarray.scalar'),
                       np.dtype, np.dtypes.Float64DType, np.dtypes.Float32DType, np.dtypes.Int64DType]
            context = torch.serialization.safe_globals(allowed)
        else:
            if not derived.exists(): raise RuntimeError('This runtime needs the locally sanitized weights-only checkpoint')
            context = contextlib.nullcontext()
        with context:
            checkpoint = torch.load(model, map_location='cpu', weights_only=True)
            result['checkpoint_top_level_keys'] = list(checkpoint)[:12]
            del checkpoint
            a = read(ROOT/'data/processed/crystal_pilot/md_starting_guesses/LGPS_seed17.extxyz')
            a.calc = DP(model=str(model))
            result['model_loaded'] = True
            tick = time.perf_counter()
            energy = float(a.get_potential_energy()); force = a.get_forces()
            result['first_energy_force_seconds'] = time.perf_counter()-tick
            result.update({'energy_eV': energy, 'max_force_eV_A': float(np.linalg.norm(force,axis=1).max()),
                           'energy_forces_finite': bool(np.isfinite(energy) and np.isfinite(force).all()),
                           'energy_forces_evaluated': True})
            base = a.positions.copy(); eps = 1e-4
            a.positions[0,0] += eps; plus = float(a.get_potential_energy())
            a.positions[:] = base; a.positions[0,0] -= eps; minus = float(a.get_potential_energy())
            a.positions[:] = base
            fd = -(plus-minus)/(2*eps)
            result['one_force_finite_difference_eV_A'] = fd
            result['one_force_analytic_eV_A'] = float(force[0,0])
            result['one_force_absolute_difference_eV_A'] = abs(fd-float(force[0,0]))
            result['note'] = 'Finite forces and one derivative check do not establish DFT or transport accuracy'
            if args.md_smoke_steps:
                from ase.md.langevin import Langevin
                from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary
                from ase.io import write
                from ase import units
                if not result['energy_forces_finite'] or result['one_force_absolute_difference_eV_A'] > 1e-3:
                    raise RuntimeError('Energy/force consistency gate failed')
                folder = args.md_output
                folder.mkdir(exist_ok=False)
                rng = np.random.default_rng(17)
                MaxwellBoltzmannDistribution(a,temperature_K=600,rng=rng); Stationary(a)
                dyn = Langevin(a,units.fs,temperature_K=600,friction=.01/units.fs,rng=rng)
                series = []; frames = []
                def sample():
                    energy = float(a.get_potential_energy()); forces = a.get_forces()
                    distances = a.get_all_distances(mic=True); np.fill_diagonal(distances,np.inf)
                    stat = {'step':dyn.nsteps,'temperature_K':float(a.get_temperature()),
                            'potential_energy_eV':energy,'max_force_eV_A':float(np.linalg.norm(forces,axis=1).max()),
                            'min_distance_A':float(distances.min())}
                    if not np.isfinite(energy) or not np.isfinite(forces).all() or distances.min() < 1.0:
                        raise RuntimeError('Short-MD finite-value/overlap check failed')
                    series.append(stat); frames.append(a.positions[a.numbers==3].copy())
                    if dyn.nsteps % 5 == 0: print(json.dumps(stat),flush=True)
                tick = time.perf_counter()
                dyn.attach(sample,interval=1); dyn.run(args.md_smoke_steps)
                elapsed = time.perf_counter()-tick
                write(folder/'final_unrelaxed_smoke.extxyz',a)
                np.savez_compressed(folder/'Li_positions_smoke_only.npz',Li_positions_A=np.array(frames),
                                    frame_dt_ps=.001,temperature_K=600,volume_A3=a.get_volume(),
                                    positions_are_unwrapped=True,framework_drift_removed=False,
                                    production_trajectory=False)
                result.update({'MD_run':True,'MD_smoke_steps':args.md_smoke_steps,'MD_time_ps':args.md_smoke_steps*.001,
                               'MD_wall_seconds':elapsed,'MD_seconds_per_step':elapsed/args.md_smoke_steps,
                               'MD_starting_configuration_relaxed':False,'MD_equilibrated':False,
                               'MD_numerically_finite_over_this_short_run':True,
                               'MD_minimum_distance_A':min(s['min_distance_A'] for s in series),
                               'MD_results_are_transport_measurements':False})
                (folder/'step_diagnostics.json').write_text(json.dumps(series,indent=2))
    except Exception as exc:
        result.update({'error_type':type(exc).__name__, 'error':str(exc)[-5000:],
                       'traceback_tail':traceback.format_exc()[-6000:]})
    result['wall_seconds'] = time.perf_counter()-start
    result['peak_resident_memory_MiB_macos'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2
    if OUT.exists():
        count = len(list(OUT.parent.glob('mlip_runtime_probe_previous_*.json'))) + 1
        (OUT.parent/f'mlip_runtime_probe_previous_{count}.json').write_bytes(OUT.read_bytes())
    OUT.write_text(json.dumps(result,indent=2)); print(json.dumps(result,indent=2),flush=True)

if __name__ == '__main__': main()
