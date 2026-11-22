"""Origin shifts preserve a periodic crystal. Audit center-referenced RDFs and our baselines.

These are our newly trained baselines, NOT predictions of the published USMNet network.
"""
import hashlib
import json
import os
import re
import sys
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ.setdefault(k,'1')
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits
from .common import ROOT,composition
sys.path.insert(0,str(ROOT/'experiments/vendor'))
from ase import Atoms
from ase.cell import Cell
from ase.io.cif import parse_cif
from .run_feature_benchmarks import estimator,preprocess
from .unify_datasets import ELEMENTS

OUT=ROOT/'experiments/origin_invariance_round4'
SHIFTS=np.array([[0,0,0],[.25,0,0],[0,.25,0],[0,0,.25],[.25,.25,.25],[.5,.5,.5],
                 [.123,.271,.389],[.731,.417,.159]],float)


def read_ordered(path):
    b=next(parse_cif(str(path)))
    if not np.allclose(b['_atom_site_occupancy'],1,rtol=0,atol=1e-8):raise ValueError('Not fully ordered')
    if not np.allclose(b['_atom_site_symmetry_multiplicity'],1):raise ValueError('Expected explicit P1 supercell')
    symbols=[re.match('[A-Z][a-z]?',str(x)).group() for x in b['_atom_site_type_symbol']]
    scaled=np.column_stack([b['_atom_site_fract_'+x] for x in 'xyz']).astype(float)
    cell=Cell.fromcellpar([float(b['_cell_length_'+x]) for x in 'abc']+[float(b['_cell_angle_'+x]) for x in ['alpha','beta','gamma']])
    return Atoms(symbols,scaled_positions=scaled,cell=cell,pbc=True)


def normalize_histogram(distances,n=400,rmax=20.,sigma=.2):
    bins=np.linspace(0,rmax,n+1)
    h,_=np.histogram(distances,bins=bins)
    centers=(bins[:-1]+bins[1:])/2
    # Source normalizes by density then min/max; multiplicative density cancels.
    h=gaussian_filter1d(h/(4*np.pi*centers**2*(rmax/n)),sigma/(rmax/n))
    if np.ptp(h)<=0:raise ValueError('Empty radial descriptor')
    return (h-h.min())/np.ptp(h)


def center_rdf(atoms):
    lengths=atoms.cell.lengths()
    repeats=[int((40+length-1)//length) for length in lengths]
    expanded=atoms.repeat(repeats)
    ref=np.array([.5,.5,.5])@expanded.cell.array
    li=expanded.numbers==3
    distances=np.linalg.norm(expanded.positions[li]-ref,axis=1)
    return normalize_histogram(distances)


def li_pair_histogram(atoms):
    # A fixed-cell, minimum-image translation-invariant control; not claimed to
    # be supercell invariant or a complete physical transport descriptor.
    li=atoms[atoms.numbers==3]
    if len(li)<2:raise ValueError('Need at least two Li sites')
    d=li.get_all_distances(mic=True)
    return normalize_histogram(d[np.triu_indices(len(li),1)])


def translated(atoms,shift):
    other=atoms.copy()
    other.set_scaled_positions(np.mod(atoms.get_scaled_positions(wrap=False)+shift,1))
    return other


def common_error_certificate(predictions):
    """Rows are equivalent origins, columns are models.

    If min_m f_m(B)-max_m f_m(A)=D>0, one of A/B necessarily has common
    signed error >=D/2 for every possible shared true target. No label used.
    """
    p=np.asarray(predictions,float)
    low=p.max(axis=1);high=p.min(axis=1)
    gaps=high[:,None]-low[None,:]
    b,a=np.unravel_index(np.argmax(gaps),gaps.shape)
    return max(0.,float(gaps[b,a])/2),int(a),int(b)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    protocol={'status':'exploratory fourth-round symmetry audit; no claim of new transport physics',
        'source_code':'USMNet data_processing.py mrdf; native reference vectors independently checked',
        'source_commit':'0ffadbcddbd66728a696c03e047f0de71af2de51',
        'shifts_fractional':SHIFTS.tolist(),'models':['Ridge','RF','XGBoost'],'seeds':[17,42,2026],
        'training':'released train split, exclude 17 primary-verified censored rows and purge test composition overlaps',
        'test':'released test split, exclude 8 primary-verified censored rows; source independence not established',
        'representations':['composition','composition_center_RDF','composition_Li_pair_histogram'],
        'parameters':'unchanged feature_study_v1 large models, no tuning; all scalers train-only',
        'model_scope':'our new baselines; not the published USMNet model or its reported performance',
        'primary_certificate_threshold_dex':1.,
        'caveats':'authors CIFs are ordered representations, not newly verified experimental structures; remaining directness unknown; no representative external test cohort'}
    pp=OUT/'protocol.json'
    if pp.exists() and json.loads(pp.read_text())!=protocol:raise ValueError('Protocol mismatch')
    if not pp.exists():pp.write_text(json.dumps(protocol,indent=2))
    raw=ROOT/'data/raw/usmnet_2026'
    refs=[]
    for name in ['92200','Li6PS5I','258921']:
        atoms=read_ordered(raw/'origin_cifs'/(name+'.cif'))
        line=(raw/('RDF_reference_'+name+'.txt')).read_text().splitlines()[1]
        reference=np.array([float(v) for v in line.split()[1:]])
        ours=center_rdf(atoms)
        refs.append({'name':name,'relative_L2':float(np.linalg.norm(ours-reference)/np.linalg.norm(reference)),
                     'max_absolute_difference':float(np.max(abs(ours-reference)))})
    pd.DataFrame(refs).to_csv(OUT/'native_descriptor_reproduction.csv',index=False)
    print('Native descriptor reproduction',refs,flush=True)
    if max(r['relative_L2'] for r in refs)>.02:
        raise ValueError('Source descriptor not reproduced sufficiently; inspect before inference')
    labels=pd.read_csv(ROOT/'experiments/usmnet_source_audit/derived_labels_with_censor_status.csv')
    all_features=[];objects={};audit=[]
    elements=sorted(ELEMENTS)
    for _,r in labels.iterrows():
        name=r['structure files'].removesuffix('.cif')
        note={'name':name,'split':r.released_split}
        try:
            atoms=read_ordered(raw/'origin_cifs'/(name+'.cif'))
            c=composition(r.composition);actual={s:int(sum(atoms.numbers==z)) for s,z in zip(atoms.get_chemical_symbols(),atoms.numbers)}
            gap=max(abs(c.get(e,0)/sum(c.values())-actual.get(e,0)/len(atoms)) for e in set(c)|set(actual))
            if gap>.005:raise ValueError('CIF/nominal composition mismatch >0.005')
            if not (atoms.numbers==3).any():raise ValueError('No Li coordinates')
            fractions={f'fraction_{e}':c.get(e,0)/sum(c.values()) for e in elements}
            row={'name':name,'split':r.released_split,'composition_key':r.composition_key,'observed':r.log_target,
                 'censored':bool(r.primary_verified_left_censored),**fractions}
            row.update({f'center_{i}':v for i,v in enumerate(center_rdf(atoms))})
            row.update({f'pair_{i}':v for i,v in enumerate(li_pair_histogram(atoms))})
            all_features.append(row);objects[name]=atoms
            note.update(status='ok',formula_gap=gap,atoms=len(atoms))
        except Exception as e:note.update(status='excluded',reason=type(e).__name__+': '+str(e))
        audit.append(note)
    pd.DataFrame(audit).to_csv(OUT/'CIF_eligibility.csv',index=False)
    data=pd.DataFrame(all_features)
    te=data[(data.split=='test') & ~data.censored].reset_index(drop=True)
    tr=data[(data.split=='train') & ~data.censored & ~data.composition_key.isin(te.composition_key)].reset_index(drop=True)
    tr[['name','composition_key','observed']].to_csv(OUT/'training_membership.csv',index=False)
    te[['name','composition_key','observed']].to_csv(OUT/'test_membership.csv',index=False)
    print('Eligible structures',len(data),'train',len(tr),'test',len(te),flush=True)
    shifts=[];geometry=[];feature_drifts=[]
    for _,r in te.iterrows():
        atoms=objects[r['name']]
        native_dist=atoms.get_all_distances(mic=True)
        native_pair=li_pair_histogram(atoms)
        native_center=center_rdf(atoms)
        for shift_id,shift in enumerate(SHIFTS):
            other=translated(atoms,shift)
            p=li_pair_histogram(other);c=center_rdf(other)
            maximum=float(np.max(abs(other.get_all_distances(mic=True)-native_dist)))
            if maximum>1e-7:raise ValueError('Periodic geometry changed under origin shift')
            row=r.to_dict();row['shift']=shift_id
            row.update({f'center_{i}':v for i,v in enumerate(c)})
            row.update({f'pair_{i}':v for i,v in enumerate(p)})
            shifts.append(row)
            geometry.append({'name':r['name'],'shift':shift_id,'max_pair_distance_change_A':maximum})
            feature_drifts.append({'name':r['name'],'shift':shift_id,
                'center_relative_L2':float(np.linalg.norm(c-native_center)/np.linalg.norm(native_center)),
                'pair_relative_L2':float(np.linalg.norm(p-native_pair)/np.linalg.norm(native_pair))})
    q=pd.DataFrame(shifts)
    pd.DataFrame(geometry).to_csv(OUT/'geometry_invariance.csv',index=False)
    pd.DataFrame(feature_drifts).to_csv(OUT/'descriptor_origin_sensitivity.csv',index=False)
    base=json.loads((ROOT/'experiments/feature_study_v1/protocol.json').read_text())
    comp=[c for c in data if c.startswith('fraction_')]
    reps={'composition':comp,'composition_center_RDF':comp+[f'center_{i}' for i in range(400)],
          'composition_Li_pair_histogram':comp+[f'pair_{i}' for i in range(400)]}
    results=[]
    with threadpool_limits(limits=1):
      for seed in protocol['seeds']:
       for rep,columns in reps.items():
        for name in protocol['models']:
            model=Pipeline([('transform',preprocess(columns,[],[])),('regressor',estimator(name,seed,False,base))])
            model.fit(tr,tr.observed.to_numpy(float))
            pred=model.predict(q)
            results.extend({'seed':seed,'representation':rep,'model':name,'name':r['name'],'shift':int(r['shift']),
                'observed':float(r.observed),'prediction':float(v)} for (_,r),v in zip(q.iterrows(),pred))
        print(seed,rep,'completed',flush=True)
    p=pd.DataFrame(results);p.to_csv(OUT/'origin_predictions.csv',index=False)
    spans=p.groupby(['seed','representation','model','name']).prediction.agg(['min','max']).reset_index()
    spans['range_dex']=spans['max']-spans['min'];spans['worst_case_error_lower_bound_dex']=spans.range_dex/2
    spans.to_csv(OUT/'origin_error_bounds.csv',index=False)
    certificates=[]
    for (seed,rep,name),g in p.groupby(['seed','representation','name']):
        matrix=g.pivot(index='shift',columns='model',values='prediction').loc[:,protocol['models']]
        bound,a,b=common_error_certificate(matrix.to_numpy())
        certificates.append({'seed':seed,'representation':rep,'name':name,
            'shared_signed_error_lower_bound_dex':bound,'origin_A':a,'origin_B':b})
    cert=pd.DataFrame(certificates);cert.to_csv(OUT/'common_error_certificates.csv',index=False)
    metrics=spans.groupby(['representation','model']).agg(median_range_dex=('range_dex','median'),
        maximum_range_dex=('range_dex','max'),record_seed_cases_certified_over_1dex=('worst_case_error_lower_bound_dex',lambda x:int((x>1).sum())))
    metrics.to_csv(OUT/'sensitivity_metrics.csv')
    summary={'completed':True,'training_records':len(tr),'test_records':len(te),'fits':27,
        'symmetry_equivalent_origins':len(SHIFTS),'published_USMNet_predictions_evaluated':False,
        'max_geometry_difference_A':max(x['max_pair_distance_change_A'] for x in geometry),
        'cross_model_certificates_over_1dex':int(cert.shared_signed_error_lower_bound_dex.gt(1).sum()),
        'max_cross_model_certificate_dex':float(cert.shared_signed_error_lower_bound_dex.max()),
        'prediction_sha256':hashlib.sha256((OUT/'origin_predictions.csv').read_bytes()).hexdigest(),
        'new_transport_law_confirmed':False}
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2))
    print(metrics.to_string());print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
