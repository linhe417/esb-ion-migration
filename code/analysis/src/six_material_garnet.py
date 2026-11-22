"""Garnet MLIP-MD for the six-material study with the universal CHGNet potential (CPU).

DPA-SSE was trained on sulfides only (DPA-SSE paper, Sec. 2.3), so garnets use CHGNet v0.3.0.
Known caveat: universal MLIPs tend to underestimate Li migration barriers, i.e. overestimate diffusion.
Design (fixed before runs): body-centred primitive cell (4 f.u., 94 atoms) from the CIF, integer occupancy
sampled with the project's integer_guesses; FIRE relax (fixed cell); Langevin NVT, 2 fs,
5 ps equilibration + 100 ps production, T = 800 / 950 / 1100 K; Li unwrapped every 20 fs.
Nominal compositions are charge balanced; the Ta-LLZO record's refined Li5.74 is replaced by nominal Li6.5.
Usage: python -m src.six_material_garnet prepare | worker <name> | status
"""
import json,os,subprocess,sys,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'experiments/vendor'))
OUT=ROOT/'data/processed/six_material_study/md_garnet'
GARNETS={'MoLLZO':('9o6',{'Li':6.5,'La':3,'Zr':1.75,'Mo':0.25,'O':12}),
         'TaLLZO':('ueu',{'Li':6.5,'La':3,'Zr':1.5,'Ta':0.5,'O':12}),
         'NdGarnet':('z2s',{'Li':5.5,'Nd':3,'Zr':2,'Al':0.5,'O':12})}
TEMPS=(1100,950,800)
JOBS=[(g,T) for T in TEMPS for g in GARNETS]


def primitive(a):
    """Body-centred cubic -> primitive cell; keep one copy of every symmetry-generated site."""
    P=np.array([[-.5,.5,.5],[.5,-.5,.5],[.5,.5,-.5]])@a.cell.array
    frac=np.linalg.solve(P.T,a.positions.T).T%1.;key=np.round(frac,3)%1.
    seen={};keep=[]
    for i,k in enumerate(map(tuple,key)):
        k=tuple(round(x,3)%1. for x in k)
        if (k,a.numbers[i],int(a.arrays['spacegroup_kinds'][i])) in seen:continue
        seen[(k,a.numbers[i],int(a.arrays['spacegroup_kinds'][i]))]=i;keep.append(i)
    p=a[keep];p.set_cell(P);p.set_scaled_positions(frac[keep]);return p


def normalize_for_sampling(p,nominal,fu=4,seed=17):
    """(1) renormalize framework mixed sites whose refined occupancy sums slightly below 1;
    (2) for Li/M mixed sites, place exactly nominal M count on randomly chosen sites, the rest Li-only.
    Returns atoms and a log of the edits (recorded in the manifest)."""
    from src.crystal_pilot import site_species
    p=p.copy();occ={k:dict(v) for k,v in p.info['occupancy'].items()};kinds=p.arrays['spacegroup_kinds'].copy()
    sp=site_species(p);log=[];rng=np.random.default_rng(seed);nxt=max(int(k) for k in occ)+1
    for k,v in list(occ.items()):
        if 'Li' not in v and len(v)>1 and abs(sum(v.values())-1)>1e-6:
            tot=sum(v.values());occ[k]={e:x/tot for e,x in v.items()};log.append(f'kind {k}: framework occupancy {tot:.3f} renormalized to 1')
    for k,v in list(occ.items()):
        other=[e for e in v if e!='Li']
        if 'Li' in v and other:
            sites=[i for i in range(len(p)) if str(int(kinds[i]))==k]
            if not sites:continue  # duplicate CIF label describing a site that maps onto another kind
            for e in other:
                n=int(round(nominal[e]*fu));pick=rng.choice(sites,size=n,replace=False)
                kx=str(nxt);nxt+=1;occ[kx]={e:1.};kinds[pick]=int(kx);p.numbers[pick]=__import__('ase').data.atomic_numbers[e]
                sites=[i for i in sites if i not in set(pick.tolist())]
                log.append(f'kind {k}: {n} {e} placed on Li/{e} mixed sites (seed {seed}); remaining sites Li-only')
            occ[k]={'Li':v['Li']}
    p.info['occupancy']=occ;p.arrays['spacegroup_kinds']=kinds;return p,log


def prepare():
    from ase.io import write
    from src.pilot_integer_structures import read_structural_cif,integer_guesses
    (OUT/'structures').mkdir(parents=True,exist_ok=True);man={}
    for g,(cid,nominal) in GARNETS.items():
        path=ROOT/'data/processed/unified/structures'/(cid+'.cif')
        conv,warn=read_structural_cif(path);prim,edits=normalize_for_sampling(primitive(conv),nominal)
        a=integer_guesses(prim,nominal,seeds=(17,),max_atoms=200)[0][1]
        d=a.get_all_distances(mic=True);np.fill_diagonal(d,9)
        write(OUT/'structures'/f'{g}.extxyz',a)
        man[g]={'cif':str(path.relative_to(ROOT)),'atoms':len(a),'formula':a.get_chemical_formula(),
            'cell_lengths_A':a.cell.lengths().round(3).tolist(),'min_distance_A':float(d.min()),'nominal':nominal,
            'sampling_edits':edits,'reader_warnings':warn}
        print(g,len(a),a.get_chemical_formula(),'min d %.2f'%d.min())
    (OUT/'structures'/'manifest.json').write_text(json.dumps(man,indent=2))


def run(g,T,steps=50000,equil=2500,dt=2.,every=10,seed=17,tag='',ckpt_every=1000):
    """Resumable (see src.md_resume); same protocol as before, one observer for thermo / sampling / checkpoint."""
    import torch;torch.set_num_threads(int(os.environ.get('MD_THREADS','2')))
    from ase.io import read
    from ase.optimize import FIRE
    from ase.md.langevin import Langevin
    from ase.md.velocitydistribution import MaxwellBoltzmannDistribution,Stationary
    from ase.constraints import FixCom
    from ase import units
    from chgnet.model import CHGNet
    from chgnet.model.dynamics import CHGNetCalculator
    from src.md_resume import save_state,load_state,restore,STATE
    out=OUT/('tests' if tag else 'runs')/f'{g}_{int(T)}K{tag}';out.mkdir(parents=True,exist_ok=True)
    if (out/'done.json').exists():return
    a=read(OUT/'structures'/f'{g}.extxyz');a.calc=CHGNetCalculator(model=CHGNet.load(),use_device='cpu')
    t0=time.perf_counter();rng=np.random.default_rng(seed);st=load_state(out)
    if st is None:
        FIRE(a,logfile=str(out/'relax.log')).run(fmax=.05,steps=400)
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
    (out/'done.json').write_text(json.dumps({'garnet':g,'T_K':T,'potential':'CHGNet v0.3.0 (universal)','atoms':len(a),
        'timestep_fs':dt,'equilibration_steps':equil,'production_steps':steps,'relaxed_fmax_eV_A':fmax,
        'wall_hours':elapsed(),'seed':seed,'resumed':bool(st),'caveat':'94-atom primitive cell, single seed, universal potential'},indent=2))
    (out/STATE).unlink(missing_ok=True)


def worker(w):
    (OUT/'claims').mkdir(parents=True,exist_ok=True);(OUT/'logs').mkdir(exist_ok=True)
    py=str(ROOT/'experiments/sim_venv/bin/python')
    for g,T in JOBS:
        mk=OUT/'claims'/f'{g}_{T}K.claim'
        try:fd=os.open(mk,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
        except FileExistsError:continue
        os.write(fd,json.dumps({'worker':w,'start':time.strftime('%Y-%m-%d %H:%M:%S')}).encode());os.close(fd)
        with open(OUT/'logs'/f'{g}_{T}K.log','w') as lf:
            rc=subprocess.call([py,'-W','ignore','-m','src.six_material_garnet','run',g,str(T)],cwd=ROOT,stdout=lf,stderr=subprocess.STDOUT)
        (OUT/'claims'/f'{g}_{T}K.exit').write_text(str(rc))


def status():
    from src.md_resume import workers_alive
    alive=workers_alive('src.six_material_garnet')
    for g,T in JOBS:
        r=OUT/'runs'/f'{g}_{T}K';s='queued'
        c=OUT/'claims'/f'{g}_{T}K.claim'
        if c.exists():s='skipped (design)' if 'skipped_by_design' in c.read_text() else 'running'
        if (r/'progress.json').exists():p=json.loads((r/'progress.json').read_text());s=f"running {p['production_steps_done']}/{p['of']} ({p['elapsed_h']:.1f} h)"
        if s.startswith('running') and not alive:s+='  [STALLED: no live worker -> requeue + relaunch]'
        if (r/'done.json').exists():s='done'
        e=OUT/'claims'/f'{g}_{T}K.exit'
        if e.exists() and e.read_text().strip()!='0':s='FAILED exit '+e.read_text().strip()
        print(f'{g}_{T}K'.ljust(20),s)


if __name__=='__main__':
    c=sys.argv[1]
    if c=='prepare':prepare()
    elif c=='run':run(sys.argv[2],float(sys.argv[3]))
    elif c=='worker':worker(sys.argv[2])
    elif c=='requeue':
        from src.md_resume import requeue
        requeue(OUT/'claims',[(f'{g}_{T}K',OUT/'runs'/f'{g}_{T}K') for g,T in JOBS],'src.six_material_garnet')
    else:status()
