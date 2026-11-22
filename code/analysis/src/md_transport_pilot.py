"""Transport analysis for unwrapped, fixed-cell Li trajectories; no MD generated here."""
from pathlib import Path
import argparse, json
import numpy as np

E_CHARGE = 1.602176634e-19
KB = 1.380649e-23

def conductivity_S_cm(diffusion_A2_ps, n_li, volume_A3, temperature_K):
    if min(n_li, volume_A3, temperature_K) <= 0: raise ValueError('positive N, V, T required')
    return n_li * E_CHARGE**2 * diffusion_A2_ps * 1e-8 / (volume_A3 * 1e-30 * KB * temperature_K) / 100

def analyse_unwrapped(positions_A, frame_dt_ps, volume_A3, temperature_K):
    """Input must contain unwrapped Li positions, framework COM drift removed.

    Returns exploratory fits, not a converged conductivity certification. The
    collective result assumes Li+ is the only mobile charge carrier. Constant
    volume production is required. Never infer unwrapping from wrapped XYZ.
    """
    x = np.asarray(positions_A, dtype=float)
    if x.ndim != 3 or x.shape[2] != 3 or x.shape[0] < 100 or x.shape[1] < 1:
        raise ValueError('need >=100 frames with shape [frames, Li atoms, 3]')
    if not np.isfinite(x).all() or min(frame_dt_ps, volume_A3, temperature_K) <= 0:
        raise ValueError('finite positions and positive time, V, T required')
    lags = np.unique(np.linspace(1, len(x)//4, min(160, len(x)//4)).astype(int))
    self_msd, charge_msd = [], []
    for lag in lags:
        dr = x[lag:] - x[:-lag]
        self_msd.append(np.mean(np.sum(dr**2, axis=2)))
        charge_msd.append(np.mean(np.sum(np.sum(dr, axis=1)**2, axis=1)))
    t = lags * frame_dt_ps; msd = np.array(self_msd); collective = np.array(charge_msd)
    keep = (t >= .3*t.max()) & (t <= .9*t.max())
    def slope(v): return float(np.polyfit(t[keep], v[keep], 1)[0])
    ds = slope(msd)/6
    dc = slope(collective)/6/x.shape[1]
    positive = keep & (msd > 0)
    exponent = float(np.polyfit(np.log(t[positive]), np.log(msd[positive]), 1)[0]) if positive.sum() >= 3 else None
    flags = []
    if ds <= 0 or dc <= 0: flags.append('nonpositive_fitted_diffusion')
    if exponent is None or not .8 <= exponent <= 1.2: flags.append('MSD_not_approximately_linear_in_time')
    flags.extend(['independent_seed_and_block_convergence_not_established',
                  'diffusive_window_must_be_inspected', 'finite_size_convergence_not_established'])
    result = {'n_frames': len(x), 'n_Li': x.shape[1], 'frame_dt_ps': frame_dt_ps,
              'temperature_K': temperature_K, 'volume_A3': volume_A3,
              'fit_lag_window_ps': [float(t[keep].min()), float(t[keep].max())],
              'MSD_log_log_slope': exponent, 'D_tracer_candidate_A2_ps': ds,
              'D_charge_candidate_A2_ps': dc,
              'sigma_NE_candidate_S_cm': conductivity_S_cm(ds, x.shape[1], volume_A3, temperature_K) if ds > 0 else None,
              'sigma_collective_candidate_S_cm': conductivity_S_cm(dc, x.shape[1], volume_A3, temperature_K) if dc > 0 else None,
              'sigma_collective_over_NE': dc/ds if ds > 0 and dc > 0 else None,
              'converged_theoretical_conductivity_established': False, 'quality_flags': flags,
              'assumptions': 'fixed cell, unwrapped positions, framework drift removed, only Li+ mobile'}
    return result, np.column_stack([t, msd, collective])

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('trajectory_npz', type=Path)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    with np.load(a.trajectory_npz, allow_pickle=False) as z:
        if not bool(z['positions_are_unwrapped']) or not bool(z['framework_drift_removed']):
            raise ValueError('Explicit unwrapping and framework drift metadata required')
        result, curve = analyse_unwrapped(z['Li_positions_A'], float(z['frame_dt_ps']),
                                          float(z['volume_A3']), float(z['temperature_K']))
    a.output.mkdir(parents=True, exist_ok=True)
    (a.output/'transport_candidates.json').write_text(json.dumps(result, indent=2))
    np.savetxt(a.output/'MSD.csv', curve, delimiter=',', header='lag_ps,self_MSD_A2,Li_charge_MSD_A2', comments='')
    print(json.dumps(result, indent=2))

if __name__ == '__main__': main()
