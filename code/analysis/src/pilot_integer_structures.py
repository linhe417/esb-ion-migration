"""Integer occupancy guesses for SOAP, constrained by nominal stoichiometry and split-site exclusion.

These are representation candidates, not relaxed/equilibrated MD structures.
No conductivity value is passed to the sampler.
"""
from pathlib import Path
from fractions import Fraction
import collections, hashlib, io, json, re, sys, warnings
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'experiments/vendor'))
from ase import Atoms
from ase.io import read, write
from src.crystal_pilot import site_species

def read_structural_cif(path):
    text=path.read_text()
    # ASE's CIF reader otherwise ignores tags following loop_ on the same line.
    def expand(match):
        return 'loop_\n'+'\n'.join(match.group(1).split())
    text=re.sub(r'(?m)^loop_[ \t]+([^\n]+)$',expand,text)
    with warnings.catch_warnings(record=True) as caught:
        atoms=read(io.StringIO(text),format='cif',index=0)
    return atoms,[str(w.message) for w in caught]

def integer_guesses(atoms, nominal, seeds=(17,42,2026), max_atoms=400):
    species = site_species(atoms)
    counts = collections.Counter()
    for s in species: counts.update(s)
    anchor = next(e for e in ['S','O','Cl','I','Br','P'] if e in nominal and e in counts)
    units = Fraction(str(round(counts[anchor],8))) / Fraction(str(nominal[anchor]))
    multiplier = next(k for k in range(1,21) if all((units*k*Fraction(str(v))).denominator == 1 for v in nominal.values()))
    target = {e:int(units*multiplier*Fraction(str(v))) for e,v in nominal.items()}
    if sum(target.values()) > max_atoms: raise ValueError('Integer occupation exceeds atom budget')
    a = atoms.repeat((multiplier,1,1))
    sp = site_species(a)
    li = [i for i,s in enumerate(sp) if 'Li' in s]
    if any(set(sp[i]) != {'Li'} for i in li): raise ValueError('Mixed Li/framework positions require another sampler')
    framework = [i for i in range(len(a)) if i not in li]
    mandatory = [i for i in li if abs(sp[i]['Li']-1)<1e-8]
    optional = [i for i in li if i not in mandatory]
    if len(mandatory) > target['Li']: raise ValueError('Mandatory Li exceeds nominal total')
    distance = a.get_all_distances(mic=True)
    if len(mandatory)>1:
        q=distance[np.ix_(mandatory,mandatory)].copy();np.fill_diagonal(q,np.inf)
        if q.min()<1.5: raise ValueError('Fully occupied Li sites overlap')
    if mandatory and distance[np.ix_(mandatory,framework)].min()<1.5: raise ValueError('Mandatory Li/framework overlap')
    fixed = {i:next(iter(sp[i])) for i in framework if len(sp[i])==1 and abs(sum(sp[i].values())-1)<1e-8}
    mixed = [i for i in framework if i not in fixed]
    if any(abs(sum(sp[i].values())-1)>1e-6 for i in mixed): raise ValueError('Framework vacancies not supported')
    if mixed and len({tuple(sorted(sp[i])) for i in mixed}) != 1: raise ValueError('Multiple mixed-site supports need explicit constraints')
    output=[]
    for seed in seeds:
        rng=np.random.default_rng(seed)
        chosen=None
        for trial in range(2000):
            selected=mandatory.copy()
            order=sorted(optional,key=lambda i:-np.log(rng.random())/sp[i]['Li'])
            for i in order:
                if len(selected)==target['Li']: break
                if (not selected or distance[i,selected].min()>=1.5) and distance[i,framework].min()>=1.5:
                    selected.append(i)
            if len(selected)==target['Li']: chosen=selected;break
        if chosen is None: raise ValueError('No nonoverlapping integer Li assignment')
        assigned=fixed.copy(); remaining=collections.Counter(target)
        remaining.subtract(collections.Counter(fixed.values())); remaining['Li']-=len(chosen)
        if mixed:
            support=set(sp[mixed[0]])
            if sum(remaining[e] for e in support)!=len(mixed): raise ValueError('Mixed-site stoichiometry cannot be satisfied')
            pool=list(mixed)
            for element in sorted(support):
                n=remaining[element]
                if n<0 or n>len(pool): raise ValueError('Invalid mixed-site count')
                if n:
                    weights=np.array([sp[i].get(element,0) for i in pool]);weights/=weights.sum()
                    take=rng.choice(pool,size=n,replace=False,p=weights).tolist()
                    for i in take: assigned[i]=element
                    pool=[i for i in pool if i not in take]
                remaining[element]=0
        if any(v for v in remaining.values()): raise ValueError('Unassigned nominal species')
        indices=chosen+framework
        b=Atoms(['Li']*len(chosen)+[assigned[i] for i in framework],positions=a.positions[indices],cell=a.cell,pbc=True)
        if collections.Counter(b.get_chemical_symbols()) != collections.Counter(target): raise RuntimeError('Wrong integer composition')
        d=b.get_all_distances(mic=True);np.fill_diagonal(d,np.inf)
        if d.min()<1.5: raise ValueError('Integer configuration has close contacts')
        output.append((seed,b,{'repeat':[multiplier,1,1],'nominal_formula_units':float(units*multiplier),
                    'minimum_distance_A':float(d.min()),'trial':trial,'target_counts':target}))
    return output

def main():
    catalog=pd.read_csv(ROOT/'data/processed/crystal_pilot/material_catalog.csv')
    master=pd.read_csv(ROOT/'data/processed/unified/measurement_records.csv').set_index('record_id')
    out=ROOT/'data/processed/feature_study_v1/integer_structures';out.mkdir(parents=True,exist_ok=True)
    records=[]
    for r in catalog[catalog.in_pilot_ml.eq(True)].itertuples():
        atoms,parser_warnings=read_structural_cif(ROOT/r.cif_path);nominal=json.loads(master.loc[r.record_id,'stoichiometry_json'])
        for seed,b,detail in integer_guesses(atoms,nominal):
            name=r.record_id.replace(':','_')+f'_seed{seed}.extxyz';dest=out/name
            b.info['status']='SOAP_integer_occupation_guess_not_equilibrated'
            write(dest,b)
            records.append({'record_id':r.record_id,'seed':seed,'path':str(dest.relative_to(ROOT)),
                'sha256':hashlib.sha256(dest.read_bytes()).hexdigest(),'source_cif_sha256':r.cif_sha256,
                'n_atoms':len(b),'formula':b.get_chemical_formula(),**detail,
                'parser_warnings':parser_warnings,'inline_loop_headers_normalized_for_parser':True,
                'relaxed':False,'equilibrium_disorder_reproduced':False})
        print(r.record_id,'integer occupation candidates created',flush=True)
    (out/'manifest.json').write_text(json.dumps(records,indent=2))

if __name__=='__main__':main()
