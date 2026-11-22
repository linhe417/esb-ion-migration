"""Q3 follow-up: can a species-resolved descriptor (Li-centred SOAP, DScribe) see the S/X site disorder
that the species-blind round-6 descriptors cannot? Argyrodite MD start cells only; no targets used.
Distances are relative L2 between structure-averaged Li-centred SOAP vectors (species: Li P S Cl Br I).
Run with experiments/feature_venv/bin/python -m src.six_material_soap_check
"""
import itertools,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'experiments/vendor'))
from ase.io import read
from dscribe.descriptors import SOAP
S=ROOT/'data/processed/six_material_study/md/structures'
CELLS=['Li6PS5Cl_experimental','Li6PS5Cl_ordered','Li6PS5Br_experimental','Li6PS5Br_ordered','Li6PS5I_ordered','Li6PS5I_disordered_counterfactual']


def main():
    soap=SOAP(species=['Li','P','S','Cl','Br','I'],periodic=True,r_cut=5.,n_max=3,l_max=3,sigma=.5,average='outer',dtype='float64')
    def vec(a):return np.asarray(soap.create(a,centers=np.flatnonzero(a.numbers==3)),float).ravel()
    v={c:vec(read(S/f'{c}.extxyz')) for c in CELLS}
    # species-blind control: relabel every non-Li atom as S, which is what the round-6 descriptors see
    def blind(c):
        a=read(S/f'{c}.extxyz');a.numbers[a.numbers!=3]=16;return vec(a)
    rel=lambda x,y:float(np.linalg.norm(x-y)/np.linalg.norm((x+y)/2))
    out={'species_resolved':{f'{a} vs {b}':rel(v[a],v[b]) for a,b in itertools.combinations(CELLS,2)},
         'species_blind':{f'{a} vs {b}':rel(blind(a),blind(b)) for a,b in [(CELLS[0],CELLS[1]),(CELLS[2],CELLS[3]),(CELLS[4],CELLS[5])]}}
    p=ROOT/'data/processed/six_material_study/structure_ml/soap_disorder_check.json';p.write_text(json.dumps(out,indent=2))
    for k,d in out.items():
        print(k);[print(f'  {n:62s} {x:.4f}') for n,x in d.items()]


if __name__=='__main__':main()
