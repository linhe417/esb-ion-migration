"""Li-centred periodic SOAP on explicit integer occupations, pooled once per material."""
from pathlib import Path
import hashlib, importlib.metadata, json, os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ.setdefault(key,'1')
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'data/processed/feature_study_v1'

def calculate(atoms,descriptor):
    centres=np.flatnonzero(atoms.numbers==3)
    if not len(centres):raise ValueError('Li-centred SOAP requires Li atoms')
    return np.asarray(descriptor.create(atoms,centers=centres,n_jobs=1),dtype=float).reshape(-1)

def main():
    from ase.io import read
    from dscribe.descriptors import SOAP
    manifest_path=OUT/'integer_structures/manifest.json'
    records=json.loads(manifest_path.read_text())
    structures=[read(ROOT/r['path']) for r in records]
    species=sorted({e for a in structures for e in a.get_chemical_symbols()})
    params=dict(species=species,periodic=True,r_cut=5.,n_max=3,l_max=3,sigma=.5,average='outer',
                compression={'mode':'off'},dtype='float64')
    descriptor=SOAP(**params)
    vectors=[]
    for r,a in zip(records,structures):
        if hashlib.sha256((ROOT/r['path']).read_bytes()).hexdigest()!=r['sha256']:raise RuntimeError('Structure changed')
        value=calculate(a,descriptor)
        if not np.isfinite(value).all():raise ValueError('Nonfinite SOAP')
        vectors.append(value)
    vectors=np.array(vectors)
    ids=sorted({r['record_id'] for r in records})
    means=[];stds=[];summary=[]
    for rid in ids:
        inds=[i for i,r in enumerate(records) if r['record_id']==rid]
        means.append(vectors[inds].mean(axis=0));stds.append(vectors[inds].std(axis=0))
        norm=float(np.linalg.norm(means[-1]))
        summary.append({'record_id':rid,'n_configurations':len(inds),
             'unique_structure_files':len({records[i]['sha256'] for i in inds}),
             'relative_configuration_SOAP_std_norm':float(np.linalg.norm(stds[-1])/max(norm,1e-12)),
             'maximum_atoms_per_configuration':max(len(structures[i]) for i in inds)})
    np.savez_compressed(OUT/'SOAP_features.npz',record_ids=np.array(ids),mean=np.array(means),std=np.array(stds),
                        per_configuration=vectors,configuration_record_ids=np.array([r['record_id'] for r in records]))
    pd.DataFrame(summary).to_csv(OUT/'SOAP_configuration_summary.csv',index=False)
    # Actual rotation, periodic translation and supercell tests against DScribe.
    a=structures[next(i for i,r in enumerate(records) if r['record_id']=='obelix:cfy')]
    reference=calculate(a,descriptor)
    b=a.copy();b.translate([4.2,-7.3,8.9]);b.wrap()
    c=a.copy();c.rotate(37,[1,2,3],rotate_cell=True)
    tests={}
    for name,q in [('translation',b),('rotation',c),('supercell_2x2x2',a.repeat((2,2,2)))]:
        relative=float(np.linalg.norm(calculate(q,descriptor)-reference)/max(np.linalg.norm(reference),1e-12))
        tests[name]={'relative_L2_difference':relative,'passed':relative<1e-6}
    if not all(t['passed'] for t in tests.values()):raise RuntimeError('SOAP invariance test failed')
    report={'materials':len(ids),'configurations':len(records),'features':int(descriptor.get_number_of_features()),
        'species':species,'parameters':params,'dscribe_version':importlib.metadata.version('dscribe'),
        'integer_manifest_sha256':hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        'SOAP_npz_sha256':hashlib.sha256((OUT/'SOAP_features.npz').read_bytes()).hexdigest(),
        'invariance_tests':tests,'target_values_used':False,
        'limitations':'nominal-stoichiometry occupation guesses, no energy weighting or equilibrium disorder validation; six development materials only'}
    (ROOT/'experiments/feature_study_v1/SOAP_extraction.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
