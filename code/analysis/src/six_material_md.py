"""Argyrodite MLIP-MD for the six-material study (DPA-SSE, in its sulfide training domain).

Design (fixed before any run):
  materials  Li6PS5Cl / Li6PS5Br / Li6PS5I from one paper (Kraft et al., JACS 2017, 10.1021/jacs.7b06327),
             same-lab conductivities 2.05e-3 / 1.15e-3 / 1.3e-6 S/cm (OBELiX 122 / 6jf / ywe)
  configs    'experimental' = integer S/X assignment sampled from the refined 4a/4c occupancies;
             'ordered' = all X on its majority site set, all free S on the other
  cell       one conventional F-43m cell, 52 atoms (finite-size caveat recorded)
  MD         FIRE relax (fixed cell) -> Langevin NVT, 2 fs, 5 ps equilibration + 50 ps production,
             T = 500 / 650 / 800 K; Li unwrapped positions every 20 fs, framework drift removed
Screening length, not a converged production protocol; transport analysis is separate.
Usage:
  python -m src.six_material_md prepare
  python -m src.six_material_md run <material> <config> <T_K> [--steps N] [--equil N]
"""
import argparse,collections,hashlib,json,os,sys,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'experiments/vendor'))
OUT=ROOT/'data/processed/six_material_study/md'
MODEL=ROOT/'data/raw/mlip_pilot/SSE-VASP-dpa2.weights_only.pt'
CIF={'Li6PS5Cl':('122',{'Li':6,'P':1,'S':5,'Cl':1}),'Li6PS5Br':('6jf',{'Li':6,'P':1,'S':5,'Br':1}),
     'Li6PS5I':('ywe',{'Li':6,'P':1,'S':5,'I':1})}


def site_class(frac):
    """4a: all fractional coords in {0, 1/2}; 4c: all in {1/4, 3/4} (conventional F-43m cell)."""
    f=np.mod(frac*4,2.)
    if np.all(np.minimum(f,2-f)<.05):return '4a'
    if np.all(np.abs(f-1)<.05):return '4c'
    return None


def with_minority(base,free,cls,x,xsite,n_minority,seed=17):
    """Place exactly n_minority of the X atoms on the minority site set (deterministic count, seeded choice)."""
    rng=np.random.default_rng(seed)
    major=[i for i in free if cls[i]==xsite];minor=[i for i in free if cls[i]!=xsite]
    nx=len(major)  # 4a and 4c have equal multiplicity; X count equals one site set
    on_minor=set(rng.choice(minor,size=n_minority,replace=False).tolist()) if n_minority else set()
    on_major=set(rng.choice(major,size=nx-n_minority,replace=False).tolist())
    a=base.copy();sym=a.get_chemical_symbols()
    for i in free:sym[i]=x if i in on_minor|on_major else 'S'
    a.set_chemical_symbols(sym);return a


def prepare():
    from ase.io import write
    from src.pilot_integer_structures import read_structural_cif,integer_guesses
    from src.crystal_pilot import site_species
    (OUT/'structures').mkdir(parents=True,exist_ok=True);manifest={}
    for name,(cid,nominal) in CIF.items():
        path=ROOT/'data/processed/unified/structures'/(cid+'.cif')
        atoms,warn=read_structural_cif(path)
        x=[e for e in nominal if e in ('Cl','Br','I')][0]
        # Refined X occupancy on each free-anion site set, read from the CIF itself.
        occ=collections.defaultdict(list)
        for s,fr in zip(site_species(atoms),atoms.get_scaled_positions()):
            c=site_class(fr)
            if c and (x in s or 'S' in s):occ[c].append(s.get(x,0.))
        xocc={c:float(np.mean(v)) for c,v in occ.items()}
        xsite=max(xocc,key=xocc.get);f_minor=float(min(xocc.values()))
        base=integer_guesses(atoms,nominal,seeds=(17,))[0][1]
        free=[i for i,s in enumerate(base.get_chemical_symbols()) if s in (x,'S') and site_class(base.get_scaled_positions()[i])]
        cls={i:site_class(base.get_scaled_positions()[i]) for i in free}
        nx=sum(1 for i in free if cls[i]==xsite)
        n_exp=int(round(f_minor*nx))
        configs=[('ordered',0),('experimental',n_exp)] if n_exp else [('ordered',0),('disordered_counterfactual',1)]
        for label,n in configs:
            a=with_minority(base,free,cls,x,xsite,n)
            mis=sum(1 for i in free if a[i].symbol==x and cls[i]!=xsite)/nx
            f=OUT/'structures'/f'{name}_{label}.extxyz';write(f,a)
            manifest[f'{name}_{label}']={'cif':str(path.relative_to(ROOT)),'cif_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                'atoms':len(a),'formula':a.get_chemical_formula(),'refined_X_minority_occupancy':f_minor,
                'X_on_minority_site_fraction':mis,'X_majority_site':xsite,'reader_warnings':warn}
            print(name,label,len(a),a.get_chemical_formula(),'CIF minority %.3f -> cell %.2f'%(f_minor,mis))
    (OUT/'structures'/'manifest.json').write_text(json.dumps(manifest,indent=2))


def run(material,config,T,steps,equil,dt=2.,every=10,seed=17,tag='',ckpt_every=1000):
    """Resumable: a full-state checkpoint (src.md_resume) is written every ckpt_every steps; rerunning the
    same job continues from it on the same trajectory. One observer handles thermo / sampling / checkpoint."""
    from ase.io import read
    from ase.optimize import FIRE
    from ase.md.langevin import Langevin
    from ase.md.velocitydistribution import MaxwellBoltzmannDistribution,Stationary
    from ase.constraints import FixCom
    from ase import units
    import torch;torch.set_num_threads(int(os.environ.get('MD_THREADS','3')))
    from deepmd.calculator import DP
    from src.md_resume import save_state,load_state,restore,STATE
    out=OUT/('tests' if tag else 'runs')/f'{material}_{config}_{int(T)}K{tag}';out.mkdir(parents=True,exist_ok=True)
    if (out/'done.json').exists():print('already done',out);return
    a=read(OUT/'structures'/f'{material}_{config}.extxyz');a.calc=DP(model=str(MODEL))
    t0=time.perf_counter();rng=np.random.default_rng(seed);st=load_state(out)
    if st is None:
        FIRE(a,logfile=str(out/'relax.log')).run(fmax=.05,steps=300)
        fmax=float(np.linalg.norm(a.get_forces(),axis=1).max())
        try:
            from ase.io import write;write(out/'relaxed.extxyz',a)   # 0 K relaxed cell, for static descriptors
        except Exception as e:print('relaxed.extxyz not written:',e,flush=True)
        MaxwellBoltzmannDistribution(a,temperature_K=T,rng=rng);Stationary(a)
        frames,stamps,n0,t_prev=[],[],0,0.
    else:
        restore(a,rng,st);fmax=st['fmax'];frames,stamps,n0,t_prev=st['frames'],st['stamps'],st['nsteps'],st['elapsed_h']
        print(f'resuming {out.name} at step {n0} ({len(frames)} frames)',flush=True)
    elapsed=lambda:t_prev+(time.perf_counter()-t0)/3600
    a.set_constraint(FixCom())
    dyn=Langevin(a,dt*units.fs,temperature_K=T,friction=.01/units.fs,rng=rng,fixcm=False);dyn.nsteps=n0
    li=np.flatnonzero(a.numbers==3);fw=np.flatnonzero(a.numbers!=3);m=a.get_masses()[fw]
    log=open(out/'thermo.csv','a' if st else 'w')
    if st is None:log.write('step,T_K,Epot_eV\n')
    def tick():
        n=dyn.nsteps
        if n%100==0:log.write(f'{n},{a.get_temperature():.1f},{a.get_potential_energy():.5f}\n');log.flush()
        if n>=equil and (n-equil)%every==0 and (not stamps or stamps[-1]<n):
            p=a.get_positions();frames.append(p[li]-np.average(p[fw],axis=0,weights=m));stamps.append(n)
            if len(frames)%250==0:
                np.savez_compressed(out/'Li_unwrapped_partial.npz',Li_positions_A=np.array(frames),steps=np.array(stamps))
                (out/'progress.json').write_text(json.dumps({'production_steps_done':n-equil,'of':steps,'elapsed_h':elapsed()}))
        if n>n0 and n%ckpt_every==0:save_state(out,a,n,rng,frames,stamps,fmax,elapsed())
    dyn.attach(tick,interval=1)
    dyn.run(equil+steps-n0)
    np.savez_compressed(out/'Li_unwrapped.npz',Li_positions_A=np.array(frames),steps=np.array(stamps),
        frame_dt_ps=every*dt/1000,volume_A3=a.get_volume(),temperature_K=T,n_Li=len(li))
    meta={'material':material,'config':config,'T_K':T,'timestep_fs':dt,'equilibration_steps':equil,'production_steps':steps,
        'atoms':len(a),'relaxed_fmax_eV_A':fmax,'wall_hours':elapsed(),
        'model_sha256':hashlib.sha256(MODEL.read_bytes()).hexdigest(),'seed':seed,'resumed':bool(st),
        'caveat':'52-atom cell, single seed, 50 ps screening length; not a converged production protocol'}
    (out/'done.json').write_text(json.dumps(meta,indent=2));print(json.dumps(meta,indent=2))
    (out/STATE).unlink(missing_ok=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('cmd');ap.add_argument('args',nargs='*')
    ap.add_argument('--steps',type=int,default=25000);ap.add_argument('--equil',type=int,default=2500)
    ap.add_argument('--tag',default='');ap.add_argument('--ckpt-every',type=int,default=1000)
    a=ap.parse_args()
    if a.cmd=='prepare':prepare()
    elif a.cmd=='run':run(a.args[0],a.args[1],float(a.args[2]),a.steps,a.equil,tag=a.tag,ckpt_every=a.ckpt_every)
    else:raise SystemExit('unknown command')
