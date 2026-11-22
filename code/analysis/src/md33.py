"""Round 33 stage 3 (pre-registered: experiments/discover33/protocol.md): CHGNet NVT MD on controls + candidates.
  experiments/sim_venv/bin/python -W ignore -m src.md33 timing mp-985592
  nohup experiments/sim_venv/bin/python -W ignore -m src.md33 worker > experiments/discover33/md/worker_k.log 2>&1 &
  experiments/sim_venv/bin/python -W ignore -m src.md33 analyse
"""
import json
import math
import os
import sys
import time

import numpy as np

from .common import ROOT

OUT = ROOT/'experiments/discover33/md'
CIF = ROOT/'experiments/screen21/cif'
TEMPS = [600, 800, 1000]
DT_FS, EQ_PS, SAVE_EVERY = 2.0, 5.0, 5            # 2 fs step, 5 ps equilibration, save every 10 fs
PROD_PS = float(os.environ.get('MD_PROD_PS', 20))
MIN_WIDTH = 8.0
NODIFF_A2, MELT_A2 = 1.0, 1.0

CONTROLS_FAST = {'mp-985592': 'Li6PS5Cl', 'mp-985585': 'Li3OCl', 'mp-1211324': 'Li7PS6'}
CONTROLS_SLOW = {'mp-7535': 'Li5AlO4', 'mp-14495': 'Li6ZnO4', 'mp-4556': 'Li2SO4', 'mp-570935': 'LiI'}
# one polymorph per composition (lowest ESB_3D); binaries, Li4CO4 polymorphs and unusual-valence fluorides excluded
CANDIDATES = {'mp-1029592': 'Li3YN2', 'mp-9059': 'KLi6TaO6', 'mp-23582': 'KLi6BiO6', 'mp-1176851': 'Li7NbS6',
              'mp-753546': 'Li8TiS6', 'mp-756811': 'Li4TiS4', 'mp-753520': 'Li3BiS3', 'mp-4586': 'LiAlTe2',
              'mp-20782': 'LiInTe2', 'mp-28122': 'LiGdCl4', 'mp-768197': 'Li5SbS4', 'mp-768747': 'Li7BiB2O8',
              'mp-1198930': 'LiGa(SeO3)2'}
ORDER = list(CONTROLS_FAST) + list(CONTROLS_SLOW) + list(CANDIDATES)
NAME = {**CONTROLS_FAST, **CONTROLS_SLOW, **CANDIDATES}


def setup_torch():
    import torch
    torch.set_num_threads(int(os.environ.get('MD_THREADS', 2)))


def supercell_mult(lat, width=None):
    m = lat.matrix; V = abs(np.linalg.det(m))
    w = [V/np.linalg.norm(np.cross(m[(i + 1) % 3], m[(i + 2) % 3])) for i in range(3)]
    return [max(1, math.ceil((width or MIN_WIDTH)/x)) for x in w]


def relaxed(mid, model):
    from pymatgen.core import Structure
    p = OUT/'relaxed'/f'{mid}.json'
    if p.exists(): d = json.loads(p.read_text()); return Structure.from_dict(d['structure']), d
    from chgnet.model import StructOptimizer
    s0 = Structure.from_file(CIF/f'{mid}.cif'); t = time.time()
    r = StructOptimizer(model=model, use_device="cpu").relax(s0, fmax=0.05, steps=1000, relax_cell=True, verbose=False)
    s = r['final_structure']
    d = {'mid': mid, 'name': NAME.get(mid), 'V0': s0.volume, 'V_relaxed': s.volume, 'dV_rel': s.volume/s0.volume - 1,
         'relax_steps': len(r['trajectory'].energies), 'seconds': time.time() - t, 'structure': s.as_dict(),
         'e_per_atom': float(r['trajectory'].energies[-1])/len(s)}
    p.parent.mkdir(parents=True, exist_ok=True); p.write_text(json.dumps(d)); return s, d


def run_md(mid, T, model, prod_ps=PROD_PS, eq_ps=EQ_PS, save=True, prefix='', width=None):
    from ase import units
    from ase.md.nose_hoover_chain import NoseHooverChainNVT
    from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary
    from pymatgen.io.ase import AseAtomsAdaptor
    from chgnet.model.dynamics import CHGNetCalculator
    s, _ = relaxed(mid, model); mult = supercell_mult(s.lattice, width); sc = s*mult
    atoms = AseAtomsAdaptor.get_atoms(sc); atoms.calc = CHGNetCalculator(model=model, use_device='cpu')
    seed = (int(mid.split('-')[1])*7 + T) % (2**31)
    MaxwellBoltzmannDistribution(atoms, temperature_K=T, rng=np.random.default_rng(seed)); Stationary(atoms)
    dyn = NoseHooverChainNVT(atoms, timestep=DT_FS*units.fs, temperature_K=T, tdamp=100*units.fs)
    n_eq, n_prod = int(eq_ps*1000/DT_FS), int(prod_ps*1000/DT_FS)
    t0 = time.time(); dyn.run(n_eq); t_eq = time.time() - t0
    pos, temp, epot = [], [], []
    def rec():
        pos.append(atoms.get_positions().astype(np.float32)); temp.append(atoms.get_temperature()); epot.append(atoms.get_potential_energy())
    rec(); t1 = time.time()
    for _ in range(n_prod//SAVE_EVERY): dyn.run(SAVE_EVERY); rec()
    t_prod = time.time() - t1
    pos = np.stack(pos); cell = atoms.cell.array; li = np.array(atoms.get_chemical_symbols()) == 'Li'
    res = {'mid': mid, 'name': NAME.get(mid), 'T': T, 'mult': mult, 'n_atoms': len(atoms), 'n_Li': int(li.sum()), 'volume_A3': float(atoms.get_volume()),
           'prod_ps': prod_ps, 'eq_ps': eq_ps, 'sec_per_step': (t_eq + t_prod)/(n_eq + n_prod), 'T_mean': float(np.mean(temp)), 'T_std': float(np.std(temp)),
           'epot_drift_eV_per_atom': float((np.mean(epot[-50:]) - np.mean(epot[:50]))/len(atoms))}
    res.update(msd_analysis(pos, cell, li, SAVE_EVERY*DT_FS/1000))
    if save:
        OUT.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(OUT/f'{prefix}{mid}_{T}.npz', pos=pos, cell=cell, li=li, temp=np.array(temp), epot=np.array(epot), symbols=np.array(atoms.get_chemical_symbols()))
        (OUT/f'{prefix}{mid}_{T}.json').write_text(json.dumps(res, indent=1))
    return res


def unwrap(pos, cell):
    inv = np.linalg.inv(cell); d = np.diff(pos, axis=0) @ inv; d -= np.round(d)
    return np.concatenate([pos[:1], pos[:1] + np.cumsum(d @ cell, axis=0)])


def msd_curve(x, lags, origins):
    return np.array([np.mean([np.mean(np.sum((x[o + L] - x[o])**2, -1)) for o in origins if o + L < len(x)]) for L in lags])


def msd_analysis(pos, cell, li, dt_ps):
    x = unwrap(pos.astype(np.float64), cell); n = len(x); maxlag = n//2
    lags = np.unique(np.linspace(1, maxlag, 60).astype(int)); origins = np.arange(0, n - maxlag, max(1, int(1/dt_ps)))
    mli, mfw = msd_curve(x[:, li], lags, origins), msd_curve(x[:, ~li], lags, origins)
    t = lags*dt_ps; sel = t >= min(2.0, t[-1]*0.2)
    slope = np.polyfit(t[sel], mli[sel], 1)[0]; slope_fw = np.polyfit(t[sel], mfw[sel], 1)[0]
    melted = bool(mfw[-1] >= MELT_A2); nodiff = bool(mli[-1] < NODIFF_A2)
    D = 0.0 if nodiff else max(slope, 0)/6*1e-4          # Å²/ps → cm²/s
    return {'msd_Li_end_A2': float(mli[-1]), 'msd_fw_end_A2': float(mfw[-1]), 'slope_Li_A2ps': float(slope), 'slope_fw_A2ps': float(slope_fw),
            'D_cm2_s': D, 'melted': melted, 'no_diffusion': nodiff, 'max_lag_ps': float(t[-1]),
            'msd_t_ps': t.tolist(), 'msd_Li': mli.tolist(), 'msd_fw': mfw.tolist()}


def timing(mid):
    setup_torch(); from chgnet.model import CHGNet
    model = CHGNet.load(use_device="cpu", verbose=False); t = time.time(); s, d = relaxed(mid, model)
    print(f'relax {mid} {NAME.get(mid)}: {time.time() - t:.1f} s, dV {d["dV_rel"]:+.3f}, mult {supercell_mult(s.lattice)}, atoms {len(s)*np.prod(supercell_mult(s.lattice))}', flush=True)
    r = run_md(mid, 600, model, prod_ps=0.2, eq_ps=0.2, save=False)
    print(f'{r["n_atoms"]} atoms, {r["sec_per_step"]:.3f} s/step with {os.environ.get("MD_THREADS", 2)} threads, T_mean {r["T_mean"]:.0f}', flush=True)


def worker():
    setup_torch(); from chgnet.model import CHGNet
    model = CHGNet.load(use_device="cpu", verbose=False); lock = OUT/'locks'; lock.mkdir(parents=True, exist_ok=True)
    for mid in ORDER:
        if all((OUT/f'{mid}_{T}.json').exists() for T in TEMPS): continue
        try: fd = os.open(lock/f'{mid}.lock', os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.write(fd, str(os.getpid()).encode()); os.close(fd)
        except FileExistsError: continue
        for T in TEMPS:
            if (OUT/f'{mid}_{T}.json').exists(): continue
            t = time.time()
            try:
                r = run_md(mid, T, model)
                print(f'{time.strftime("%H:%M")} {mid} {NAME[mid]} {T} K: D {r["D_cm2_s"]:.2e} msdLi {r["msd_Li_end_A2"]:.2f} msdFW {r["msd_fw_end_A2"]:.2f} '
                      f'melted {r["melted"]} nodiff {r["no_diffusion"]} | {r["n_atoms"]} atoms {(time.time() - t)/60:.1f} min', flush=True)
            except Exception as ex:
                (OUT/f'{mid}_{T}.error').write_text(repr(ex)); print(mid, T, 'ERROR', repr(ex), flush=True)


QUICK_T, QUICK_EQ, QUICK_PROD = 700, 2.0, 10.0
QUICK_FAST = ['mp-985592', 'mp-1211324']                       # Li6PS5Cl, Li7PS6
QUICK_SLOW = ['mp-7535', 'mp-4556']                            # Li5AlO4, Li2SO4
QUICK_CAND = [m for m in CANDIDATES if m not in ('mp-1029592', 'mp-768747', 'mp-1198930')]   # drop the 3 largest cells
QUICK_ORDER = QUICK_FAST + QUICK_SLOW + QUICK_CAND


def take_lock(path):
    """Atomic lock; a lock whose owner process is gone is taken over."""
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.write(fd, str(os.getpid()).encode()); os.close(fd); return True
    except FileExistsError:
        try: os.kill(int(path.read_text() or 0), 0); return False
        except (ProcessLookupError, ValueError): path.write_text(str(os.getpid())); return True


def quick_worker():
    setup_torch(); from chgnet.model import CHGNet
    model = CHGNet.load(use_device="cpu", verbose=False); lock = OUT/'locks_quick'; lock.mkdir(parents=True, exist_ok=True)
    for mid in QUICK_ORDER:
        if (OUT/f'quick_{mid}_{QUICK_T}.json').exists() or not take_lock(lock/f'{mid}.lock'): continue
        t = time.time()
        try:
            r = run_md(mid, QUICK_T, model, prod_ps=QUICK_PROD, eq_ps=QUICK_EQ, prefix='quick_')
            print(f'{time.strftime("%H:%M")} {mid} {NAME[mid]} {QUICK_T} K: D {r["D_cm2_s"]:.2e} msdLi {r["msd_Li_end_A2"]:.2f} msdFW {r["msd_fw_end_A2"]:.2f} '
                  f'melted {r["melted"]} nodiff {r["no_diffusion"]} | {r["n_atoms"]} atoms {(time.time() - t)/60:.1f} min', flush=True)
        except Exception as ex:
            (OUT/f'quick_{mid}_{QUICK_T}.error').write_text(repr(ex)); print(mid, 'ERROR', repr(ex), flush=True)


def quick_report():
    rows = [json.loads((OUT/f'quick_{m}_{QUICK_T}.json').read_text()) for m in QUICK_ORDER if (OUT/f'quick_{m}_{QUICK_T}.json').exists()]
    R = {r['mid']: r for r in rows}
    role = {**{m: 'fast control' for m in QUICK_FAST}, **{m: 'slow control' for m in QUICK_SLOW}, **{m: 'candidate' for m in QUICK_CAND}}
    for r in rows: print(f"{role[r['mid']]:13s} {r['name']:12s} D700 {r['D_cm2_s']:.2e} cm2/s  msdLi {r['msd_Li_end_A2']:6.2f}  msdFW {r['msd_fw_end_A2']:5.2f}  "
                         f"melted {r['melted']!s:5s} nodiff {r['no_diffusion']!s:5s}  T {r['T_mean']:.0f}±{r['T_std']:.0f}  atoms {r['n_atoms']}")
    if all(m in R for m in QUICK_FAST + QUICK_SLOW):
        D = lambda m: -1.0 if R[m]['melted'] else R[m]['D_cm2_s']
        gate = min(D(m) for m in QUICK_FAST) > max(D(m) for m in QUICK_SLOW); thr = min(D(m) for m in QUICK_FAST)/3
        hits = [R[m]['name'] for m in QUICK_CAND if m in R and not R[m]['melted'] and R[m]['D_cm2_s'] >= thr and thr > 0]
        out = {'gate_fast_above_slow': bool(gate), 'threshold_D700': thr, 'quick_hits': hits}
        (OUT/'quick_summary.json').write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))


MINI_EQ, MINI_PROD, MINI_WIDTH = 1.0, 3.0, 6.0
MINI_A = ['mp-985592', 'mp-1211324', 'mp-7535', 'mp-4556', 'mp-9059', 'mp-753546']
MINI_B = ['mp-985585', 'mp-2251', 'mp-557964', 'mp-570935', 'mp-27453', 'mp-14495']
MINI_C = ['mp-1029592', 'mp-768747', 'mp-1198930']
NAME.update({'mp-2251': 'Li3N', 'mp-557964': 'Li9S3N', 'mp-27453': 'Li7SbO6'})


def mini_worker():
    setup_torch(); from chgnet.model import CHGNet
    model = CHGNet.load(use_device="cpu", verbose=False); lock = OUT/'locks_mini'; lock.mkdir(parents=True, exist_ok=True)
    for mid in MINI_A + MINI_B + MINI_C:
        if (OUT/f'mini_{mid}_{QUICK_T}.json').exists() or not take_lock(lock/f'{mid}.lock'): continue
        t = time.time()
        try:
            r = run_md(mid, QUICK_T, model, prod_ps=MINI_PROD, eq_ps=MINI_EQ, prefix='mini_', width=MINI_WIDTH)
            print(f'{time.strftime("%H:%M")} {mid} {NAME[mid]}: D {r["D_cm2_s"]:.2e} msdLi {r["msd_Li_end_A2"]:.2f} msdFW {r["msd_fw_end_A2"]:.2f} '
                  f'nodiff {r["no_diffusion"]} | {r["n_atoms"]} atoms {(time.time() - t)/60:.1f} min', flush=True)
        except Exception as ex:
            (OUT/f'mini_{mid}_{QUICK_T}.error').write_text(repr(ex)); print(mid, 'ERROR', repr(ex), flush=True)


# ---- multi-temperature mini MD (pre-registered in protocol.md, "多温度迷你 MD") ----
ARR_T = [700, 850, 1000]
ARR_VAL = MINI_A[:4] + MINI_B + ['mp-1198930']          # 10 static-selected known compounds + LiGa(SeO3)2
LIT_LOGSIG = {'mp-1198930': math.log10(1.1e-4)}          # Jun et al. 2022 Nat Mater, bulk 0.11 mS/cm
ARR_SEED, ARR_B = 63800, 2000


def symbols(mid, mult):
    """Element order of s*mult, rebuilt exactly as in run_md (old npz files did not store symbols)."""
    from pymatgen.core import Structure
    s = Structure.from_dict(json.loads((OUT/'relaxed'/f'{mid}.json').read_text())['structure'])
    return np.array([sp.symbol for sp in (s*mult).species])


def elem_melt(prefix, mid, T):
    """New melting rule: any non-Li element with MSD(L) >= 1 A^2 and MSD(L)/MSD(L/2) >= 1.5."""
    r = json.loads((OUT/f'{prefix}{mid}_{T}.json').read_text()); z = np.load(OUT/f'{prefix}{mid}_{T}.npz')
    sym = z['symbols'] if 'symbols' in z.files else symbols(mid, r['mult'])
    assert np.array_equal(sym == 'Li', z['li']), f'symbol order mismatch {mid}'
    x = unwrap(z['pos'].astype(np.float64), z['cell']); n = len(x); L = n//2; dt = SAVE_EVERY*DT_FS/1000
    origins = np.arange(0, n - L, max(1, int(1/dt))); out = {}
    for e in sorted(set(sym) - {'Li'}):
        m_full, m_half = msd_curve(x[:, sym == e], [L, L//2], origins)
        out[e] = {'msd_L': float(m_full), 'ratio': float(m_full/m_half) if m_half > 0 else float('nan')}
    melted = any(v['msd_L'] >= MELT_A2 and v['ratio'] >= 1.5 for v in out.values())
    return melted, out, r


def arr_select():
    """Exploratory candidates: quick-screen candidates not melted under the new rule and with Li diffusing (10 ps, 700 K)."""
    rows, sel = {}, ['mp-753546']
    for mid in QUICK_CAND:
        if not (OUT/f'quick_{mid}_700.npz').exists(): continue
        melted, el, r = elem_melt('quick_', mid, 700)
        rows[mid] = {'name': NAME[mid], 'melted_new_rule': melted, 'no_diffusion': r['no_diffusion'], 'elements': el}
        if not melted and not r['no_diffusion'] and mid not in sel: sel.append(mid)
    (OUT/'arr_candidates.json').write_text(json.dumps({'candidates': sel, 'quick_check': rows}, indent=1))
    for m, v in rows.items():
        print(f"{v['name']:12s} melted(new) {v['melted_new_rule']!s:5s} nodiff {v['no_diffusion']!s:5s} " +
              ' '.join(f"{e}:{d['msd_L']:.2f}/{d['ratio']:.2f}" for e, d in v['elements'].items()))
    print('candidates:', [NAME[m] for m in sel])


def arr_jobs():
    cand = json.loads((OUT/'arr_candidates.json').read_text())['candidates']
    return [(m, T) for T in (850, 1000) for m in ARR_VAL] + [(m, T) for m in cand for T in ARR_T if m not in ARR_VAL]


def arr_worker():
    setup_torch(); from chgnet.model import CHGNet
    model = CHGNet.load(use_device="cpu", verbose=False); lock = OUT/'locks_arr'; lock.mkdir(parents=True, exist_ok=True)
    for mid, T in arr_jobs():
        if (OUT/f'mini_{mid}_{T}.json').exists() or not take_lock(lock/f'{mid}_{T}.lock'): continue
        t = time.time()
        try:
            r = run_md(mid, T, model, prod_ps=MINI_PROD, eq_ps=MINI_EQ, prefix='mini_', width=MINI_WIDTH)
            print(f'{time.strftime("%H:%M")} {mid} {NAME[mid]} {T} K: D {r["D_cm2_s"]:.2e} msdLi {r["msd_Li_end_A2"]:.2f} msdFW {r["msd_fw_end_A2"]:.2f} '
                  f'nodiff {r["no_diffusion"]} | {r["n_atoms"]} atoms {(time.time() - t)/60:.1f} min', flush=True)
        except Exception as ex:
            (OUT/f'mini_{mid}_{T}.error').write_text(repr(ex)); print(mid, T, 'ERROR', repr(ex), flush=True)


def arr_fit(mid, temps=None):
    KB, Q = 8.617333e-5, 1.602177e-19
    pts, per_T = [], {}
    for T in (temps or ARR_T):
        if not (OUT/f'mini_{mid}_{T}.json').exists(): per_T[T] = None; continue
        melted, el, r = elem_melt('mini_', mid, T)
        ok = (not melted) and (not r['no_diffusion']) and r['D_cm2_s'] > 0
        per_T[T] = {'D': r['D_cm2_s'], 'msd_Li': r['msd_Li_end_A2'], 'melted_new': melted, 'valid': ok}
        if ok: pts.append((T, r['D_cm2_s'], r['n_Li']/r['volume_A3']*1e24))
    out = {'mid': mid, 'name': NAME[mid], 'per_T': per_T, 'n_valid': len(pts), 'fitted': False}
    if len(pts) >= 2:
        T, D, n = map(np.array, zip(*pts)); b, a = np.polyfit(1/(KB*T), np.log(D), 1); Ea = -b
        out.update({'Ea_eV': float(Ea), 'lnD0': float(a)})
        if Ea > 0:
            D300 = math.exp(a - Ea/(KB*300)); sig = n.mean()*Q**2*D300/(1.380649e-23*300)
            out.update({'fitted': True, 'D300': D300, 'log_sigma_RT': math.log10(sig)})
    Dmax = max([pts[i][1] for i in range(len(pts))], default=0.0)
    out['score'] = out['log_sigma_RT'] if out['fitted'] else -100 + 10*len(pts) + (math.log10(Dmax) if Dmax > 0 else -50)
    return out


def arr_report():
    import pandas as pd
    sv = pd.read_csv(ROOT/'experiments/discover33/static_validation.csv')
    def exp_logsig(m):
        if m in LIT_LOGSIG: return LIT_LOGSIG[m]
        return float(sv[sv.mids.astype(str).str.contains(m)].iloc[0].logsig)
    F = {m: arr_fit(m) for m in ARR_VAL}
    y = np.array([exp_logsig(m) for m in ARR_VAL]); s = np.array([F[m]['score'] for m in ARR_VAL])
    d700 = np.array([json.loads((OUT/f'mini_{m}_700.json').read_text())['D_cm2_s'] for m in ARR_VAL])
    sp = lambda a, b: float(pd.Series(a).rank().corr(pd.Series(b).rank()))
    rng = np.random.default_rng(ARR_SEED); bs = []
    for _ in range(ARR_B):
        i = rng.integers(0, len(y), len(y))
        if np.ptp(y[i]) > 0 and np.ptp(s[i]) > 0: bs.append(sp(s[i], y[i]))
    lo, hi = np.percentile(bs, [2.5, 97.5]); fast = y >= -4
    top4 = np.argsort(-s)[:4]
    fitted_fast = [F[m]['log_sigma_RT'] for m, f in zip(ARR_VAL, fast) if f and F[m]['fitted']]
    floor = min(fitted_fast) if fitted_fast else None; passed = bool(lo > 0)
    cand = [m for m in json.loads((OUT/'arr_candidates.json').read_text())['candidates'] if m not in ARR_VAL]
    C = {m: arr_fit(m) for m in cand}
    for m, c in C.items():
        c['recommend'] = bool(passed and c['fitted'] and floor is not None and c['log_sigma_RT'] >= floor)
    out = {'validation': {'n': len(y), 'n_fast': int(fast.sum()), 'rho': sp(s, y), 'rho 95%': [float(lo), float(hi)],
                          'passed (lo > 0)': passed, 'rho D700 (single T)': sp(d700, y), 'P@4 fast': int(fast[top4].sum()),
                          'fast floor log_sigma_RT': floor},
           'compounds': {F[m]['name']: {**F[m], 'exp_log_sigma': float(yy)} for m, yy in zip(ARR_VAL, y)},
           'candidates': {c['name']: c for c in C.values()}}
    (OUT.parent/'arr_summary.json').write_text(json.dumps(out, indent=1, default=float))
    print(f"{'compound':12s} {'exp':>6s} {'pred':>6s} {'Ea':>5s}  valid T")
    for m, yy in sorted(zip(ARR_VAL, y), key=lambda t: -t[1]) + [(m, None) for m in cand]:
        f = F.get(m) or C[m]; vt = [T for T in ARR_T if f['per_T'].get(T) and f['per_T'][T]['valid']]
        print(f"{f['name']:12s} {'' if yy is None else f'{yy:6.2f}':>6s} {f.get('log_sigma_RT', float('nan')):6.2f} {f.get('Ea_eV', float('nan')):5.2f}  {vt}"
              + (f"  recommend {f['recommend']}" if yy is None else ''))
    print(json.dumps(out['validation'], indent=1, default=float))


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'arr_select': arr_select()
    elif cmd == 'arr': arr_worker()
    elif cmd == 'arr_report': arr_report()
    if cmd == 'timing': timing(sys.argv[2])
    elif cmd == 'worker': worker()
    elif cmd == 'quick': quick_worker()
    elif cmd == 'quick_report': quick_report()
    elif cmd == 'mini': mini_worker()
