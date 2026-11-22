"""Minimal repair of the USMNet 'ordered' cohort CIFs: remove physically impossible Li-Li contacts.

Problem (found 2026-11-07, reports/six_material_study_step3_structure_ml.md): USMNet's P1 supercells keep the
nominal stoichiometry but fill mutually exclusive partial Li sites, giving Li-Li distances down to 0.35 A in
~40% of the cohort. The candidate sites that were not selected are not in the files.

Method (no conductivity value is used anywhere):
 1. Parent symmetry from the framework with two classes (anion: N O F S Cl Se Br Te I; cation: all other
    non-Li, H separate), so random S/X or Ge/P decoration does not hide the parent group (spglib).
 2. Apply every operation to every Li -> all images; merge images closer than 0.3 A (periodic) into sites.
    A Li 'orbit' = the sites generated from one Li (connected components). Images whose class-resolved framework
    environment differs from their generating Li by >0.3 A are dropped (guards against spurious operations).
 3. Min-conflicts repair: start from the USMNet selection; while some Li has a Li-Li or Li-framework contact
    < 1.5 A (the integer_guesses threshold), move one such Li to the free site of its own orbit with the fewest
    contacts. Per-orbit Li counts and every non-conflicting Li are kept exactly. Three seeds = three repairs.
    If no conflict-free repair exists within the orbits, the record is flagged (status) and not repaired.
 4. symprec is tried in increasing order (0.05, 0.1, 0.2, 0.3); the first that yields a conflict-free repair wins.
Records that already have no contact < 1.5 A are copied unchanged.
Run with the sim venv (spglib): experiments/sim_venv/bin/python -m src.physical_integer_repair [names...]
"""
import collections,hashlib,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'experiments/vendor'))
import spglib
from scipy.spatial import cKDTree
import re
from ase import Atoms
from ase.cell import Cell
from ase.io import write
from ase.io.cif import parse_cif


def read_ordered(path):
    """Same as src.origin_invariance_round4.read_ordered (copied: that module needs sklearn, absent in this venv)."""
    b=next(parse_cif(str(path)))
    if not np.allclose(b['_atom_site_occupancy'],1,rtol=0,atol=1e-8):raise ValueError('Not fully ordered')
    if not np.allclose(b['_atom_site_symmetry_multiplicity'],1):raise ValueError('Expected explicit P1 supercell')
    symbols=[re.match('[A-Z][a-z]?',str(x)).group() for x in b['_atom_site_type_symbol']]
    scaled=np.column_stack([b['_atom_site_fract_'+x] for x in 'xyz']).astype(float)
    cell=Cell.fromcellpar([float(b['_cell_length_'+x]) for x in 'abc']+[float(b['_cell_angle_'+x]) for x in ['alpha','beta','gamma']])
    return Atoms(symbols,scaled_positions=scaled,cell=cell,pbc=True)

CIFS=ROOT/'data/raw/usmnet_2026/origin_cifs'
OUT=ROOT/'data/processed/physical_integer_v1'
ANION={'N','O','F','S','Cl','Se','Br','Te','I'}
DMIN=1.5;MERGE=.3;ENV_TOL=.3;SYMPRECS=(.05,.1,.2,.3);SEEDS=(17,42,2026)


def classes(symbols):return np.array([1 if s in ANION else 3 if s=='H' else 2 for s in symbols])


def periodic_pairs(cart,cell,r):
    """All index pairs (i<j) within r under periodic boundary conditions (any cell shape)."""
    n=len(cart);shifts=np.array(np.meshgrid(*[[-1,0,1]]*3,indexing='ij')).reshape(3,-1).T@cell
    ext=(cart[None,:,:]+shifts[:,None,:]).reshape(-1,3);tree=cKDTree(ext)
    pairs=set()
    for i,nb in enumerate(tree.query_ball_point(cart,r)):
        for k in nb:
            j=k%n
            if j!=i:pairs.add((min(i,j),max(i,j)))
    return pairs


def mic_dist(a,b,cell,inv):
    d=b-a;f=d@inv;f-=np.round(f);return np.linalg.norm(f@cell,axis=-1)


def env(pos,fw_cart,fw_cls,cell,inv,k=(4,2)):
    """Sorted distances to the nearest k[0] anions and k[1] cations (class-resolved fingerprint).
    pos: (3,) or (m,3); returns (len(k_total),) or (m,k_total)."""
    p=np.atleast_2d(pos);out=[]
    for start in range(0,len(p),2048):
        q=p[start:start+2048];dd=q[:,None,:]-fw_cart[None];f=dd@inv;f-=np.round(f);d=np.linalg.norm(f@cell,axis=-1)
        blocks=[]
        for c,n in zip((1,2),k):
            x=np.sort(d[:,fw_cls==c],axis=1)[:,:n]
            if x.shape[1]<n:x=np.hstack([x,np.full((len(q),n-x.shape[1]),9.)])
            blocks.append(x)
        out.append(np.hstack(blocks))
    out=np.vstack(out);return out[0] if np.ndim(pos)==1 else out


def candidate_sites(a,symprec):
    cell=a.cell.array;inv=np.linalg.inv(cell);li=np.flatnonzero(a.numbers==3);fw=np.flatnonzero(a.numbers!=3)
    sym=np.array(a.get_chemical_symbols());fcls=classes(sym[fw]);frac=a.get_scaled_positions()
    s=spglib.get_symmetry((cell,frac[fw],fcls),symprec=symprec)
    if s is None:return None
    R,T=s['rotations'],s['translations']
    img=(np.einsum('kij,nj->nki',R,frac[li])+T[None]).reshape(-1,3)%1.;gen=np.repeat(np.arange(len(li)),len(R))
    cart=img@cell;fw_cart=a.positions[fw]
    # environment check against the generating Li
    env_li=env(a.positions[li],fw_cart,fcls,cell,inv)
    ok=np.abs(env(cart,fw_cart,fcls,cell,inv)-env_li[gen]).max(axis=1)<=ENV_TOL
    cart,gen=cart[ok],gen[ok]
    # merge images into sites (union-find over periodic close pairs)
    parent=list(range(len(cart)))
    def find(x):
        while parent[x]!=x:parent[x]=parent[parent[x]];x=parent[x]
        return x
    for i,j in periodic_pairs(cart,cell,MERGE):parent[find(i)]=find(j)
    root=np.array([find(i) for i in range(len(cart))]);sites,site_of=np.unique(root,return_inverse=True)
    pos=np.array([cart[root==r][0] for r in sites])
    # orbit = connected components of generating-Li <-> site relation
    op=list(range(len(li)))
    def f2(x):
        while op[x]!=x:op[x]=op[op[x]];x=op[x]
        return x
    first={}
    for g,sidx in zip(gen,site_of):
        if sidx in first:op[f2(g)]=f2(first[sidx])
        else:first[sidx]=g
    orbit=np.array([f2(first[k]) for k in range(len(sites))])
    # site of each original Li = site containing its identity image (nearest site)
    li_site=np.array([int(np.argmin(mic_dist(a.positions[i][None],pos,cell,inv))) for i in li])
    return {'pos':pos,'orbit':orbit,'li_site':li_site,'n_ops':len(R),'dropped_images':int((~ok).sum()),
            'spacegroup':spglib.get_spacegroup((cell,frac[fw],fcls),symprec=symprec)}


def pdist_mic(x,y,cell,inv):
    d=x[:,None,:]-y[None];f=d@inv;f-=np.round(f);return np.linalg.norm(f@cell,axis=-1)


def repair(a,c,seed,max_iter=6000,patience=1500):
    """Min-conflicts within orbits. Returns (new Li positions, n moved, iterations) or None.
    Moved Li take the merged site centre; unmoved Li keep their exact USMNet coordinates."""
    rng=np.random.default_rng(seed);cell=a.cell.array;inv=np.linalg.inv(cell)
    li=np.flatnonzero(a.numbers==3);fwp=a.positions[a.numbers!=3]
    cur=a.positions[li].copy();site=c['li_site'].copy();pos=c['pos'];orbit=c['orbit']
    members={o:np.flatnonzero(orbit==o) for o in set(orbit)}
    dfw_site=pdist_mic(pos,fwp,cell,inv).min(1);fw_cur=pdist_mic(cur,fwp,cell,inv).min(1)
    moved=set();best_total=None;since=0
    for it in range(max_iter):
        D=pdist_mic(cur,cur,cell,inv);np.fill_diagonal(D,9.)
        cnt=(D<DMIN).sum(1)+(fw_cur<DMIN);total=int(cnt.sum())
        if total==0:return cur,len(moved),it
        if best_total is None or total<best_total:best_total,since=total,0
        else:
            since+=1
            if since>patience:return None
        k=int(rng.choice(np.flatnonzero(cnt>0)));occ=set(site.tolist())
        free=np.array([s for s in members[orbit[site[k]]] if s not in occ and dfw_site[s]>=DMIN])
        if not len(free):continue
        others=np.delete(cur,k,axis=0)
        score=(pdist_mic(pos[free],others,cell,inv)<DMIN).sum(1)
        if score.min()>=cnt[k] and rng.random()<.7:continue   # mostly refuse non-improving moves
        s=int(free[rng.choice(np.flatnonzero(score==score.min()))])
        site[k]=s;cur[k]=pos[s];fw_cur[k]=dfw_site[s];moved.add(k)
    return None


def min_contacts(a):
    d=a.get_all_distances(mic=True);np.fill_diagonal(d,9.);li=a.numbers==3
    return float(d[np.ix_(li,li)].min()) if li.sum()>1 else 9.,float(d[np.ix_(li,~li)].min()),float(d.min())


def process(name):
    a=read_ordered(CIFS/f'{name}.cif');lili,lifw,_=min_contacts(a)
    rec={'name':name,'atoms':len(a),'n_Li':int((a.numbers==3).sum()),'LiLi_min_before':lili,'LiFw_min_before':lifw}
    if lili>=DMIN and lifw>=DMIN:
        rec.update(status='unchanged');return rec,[a.copy() for _ in SEEDS]
    seen=set();tried=[]
    for sp in SYMPRECS:
        c=candidate_sites(a,sp)
        if c is None:continue
        sig=(c['n_ops'],len(c['pos']));tried.append({'symprec':sp,'spacegroup':c['spacegroup'],'n_ops':c['n_ops'],'n_sites':len(c['pos'])})
        if sig in seen:continue
        seen.add(sig)
        outs=[];info=[]
        for seed in SEEDS:
            r=repair(a,c,seed)
            if r is None:break
            b=a.copy();b.positions[a.numbers==3]=r[0];outs.append(b);info.append({'seed':seed,'moved_Li':r[1],'iterations':r[2]})
        if len(outs)==len(SEEDS):
            after=[min_contacts(b) for b in outs]
            rec.update(status='repaired',symprec=sp,spacegroup=c['spacegroup'],n_ops=c['n_ops'],n_sites=len(c['pos']),
                n_orbits=int(len(set(c['orbit']))),dropped_images=c['dropped_images'],repairs=info,
                LiLi_min_after=min(x[0] for x in after),LiFw_min_after=min(x[1] for x in after),all_min_after=min(x[2] for x in after))
            return rec,outs
    rec.update(status='not_repairable',tried=tried);return rec,None


def main(names):
    import pandas as pd
    if not names:names=pd.read_csv(ROOT/'experiments/paper_factors_round6/cohort_features.csv').name.astype(str).tolist()
    (OUT/'structures').mkdir(parents=True,exist_ok=True);recs=[]
    for k,n in enumerate(names):
        rec,outs=process(n)
        if outs:
            for seed,b in zip(SEEDS,outs):write(OUT/'structures'/f'{n}_s{seed}.extxyz',b)
        recs.append(rec)
        print(k,n,rec['status'],'LiLi %.2f -> %s'%(rec['LiLi_min_before'],'%.2f'%rec['LiLi_min_after'] if 'LiLi_min_after' in rec else '-'),
              rec.get('spacegroup',''),'ops',rec.get('n_ops',''),'moved',[r['moved_Li'] for r in rec.get('repairs',[])],flush=True)
    if len(names)>20:
        (OUT/'manifest.json').write_text(json.dumps({'method':__doc__,'DMIN_A':DMIN,'merge_A':MERGE,'env_tol_A':ENV_TOL,
            'symprecs':SYMPRECS,'seeds':SEEDS,'records':recs},indent=1,default=float))
    return recs


if __name__=='__main__':main(sys.argv[1:])
