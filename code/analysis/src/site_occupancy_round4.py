"""Screen site-resolved vacancy/blocking proxies after known provenance exclusions.

Fractional site occupancy is not mobile-carrier concentration. No transport law claimed.
"""
import collections
import hashlib
import json
import os
import re
import sys
from pathlib import Path
for key in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ.setdefault(key, '1')
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits
from .common import ROOT
sys.path.insert(0, str(ROOT/'experiments/vendor'))
from ase.io.cif import parse_cif
from .run_feature_benchmarks import assert_split, enrich, estimator, preprocess

OUT = ROOT/'experiments/site_occupancy_round4'
ANIONS = {'O','S','Se','Te','F','Cl','Br','I','N','H'}
CANDIDATES = ['Li_empty_pair_proxy', 'Li_nonLi_shared_site_proxy', 'Li_occupancy_variance',
              'nonLi_cation_mixing_entropy', 'anion_mixing_entropy']
DISORDER_CONTROLS = ['any_partial_site', 'Li_any_partial_site', 'framework_any_mixed_site', 'coordinate_perturbed']


def sites_from_block(block):
    symbols = block['_atom_site_type_symbol']
    n = len(symbols)
    mult = block['_atom_site_symmetry_multiplicity']
    occ = block['_atom_site_occupancy']
    pos = np.column_stack([block['_atom_site_fract_'+x] for x in 'xyz']).astype(float)
    if not (len(mult) == len(occ) == len(pos) == n): raise ValueError('CIF loop length mismatch')
    sites = {}
    for symbol, m, p, xyz in zip(symbols, mult, occ, pos):
        element = re.match(r'^[A-Z][a-z]?', str(symbol))
        if element is None: raise ValueError('Unparsed species')
        m, p = float(m), float(p)
        if not np.isfinite([m,p,*xyz]).all() or m<=0 or p<0 or p>1.001:
            raise ValueError('Invalid multiplicity/occupancy')
        # Equal reported coordinates identify mixed-species rows. No distances or
        # inferred diffusion connectivity are extracted from perturbed coordinates.
        key = tuple(np.round(np.mod(xyz, 1), 8))
        if key not in sites: sites[key] = {'multiplicity': m, 'species': collections.defaultdict(float)}
        if abs(sites[key]['multiplicity']-m)>1e-6: raise ValueError('Conflicting shared-site multiplicities')
        sites[key]['species'][element.group()] += p
    for s in sites.values():
        if sum(s['species'].values())>1.02: raise ValueError('Shared-site occupancy exceeds 1.02')
        if sum(s['species'].values())>1:
            # Only a recorded rounding tolerance, never a correction to source atoms.
            total=sum(s['species'].values())
            s['species']={e:p/total for e,p in s['species'].items()}
    return list(sites.values())


def descriptors(sites):
    total = collections.Counter()
    li_capacity=0.; li_n=0.; empty_pair=0.; blocking=0.; cation_ent=0.; anion_ent=0.
    cation_n=0.; anion_n=0.; partial=False; li_partial=False; mixed=False
    li_ps=[]; li_ms=[]
    for s in sites:
        m=s['multiplicity'];species=s['species'];p=species.get('Li',0.)
        vacancy=max(0.,1-sum(species.values()))
        for e,v in species.items():total[e]+=m*v
        partial |= vacancy>1e-6 or len([v for v in species.values() if v>1e-6])>1
        if p>0:
            li_n+=m*p;li_capacity+=m;li_ps.append(p);li_ms.append(m)
            empty_pair+=m*p*vacancy
            blocking+=m*p*sum(v for e,v in species.items() if e!='Li')
            li_partial |= p<1-1e-6
        for anion in [False,True]:
            vals=[v for e,v in species.items() if e!='Li' and ((e in ANIONS)==anion) and v>0]
            mass=sum(vals)
            h=-sum((v/mass)*np.log(v/mass) for v in vals) if mass>0 else 0.
            if anion: anion_ent+=m*mass*h;anion_n+=m*mass
            else: cation_ent+=m*mass*h;cation_n+=m*mass
        mixed |= len([e for e,v in species.items() if e!='Li' and v>1e-6])>1
    if li_n<=0: raise ValueError('No occupancy-weighted lithium')
    mean=np.average(li_ps,weights=li_ms)
    f={'Li_empty_pair_proxy':empty_pair/li_n, 'Li_nonLi_shared_site_proxy':blocking/li_n,
       'Li_occupancy_variance':float(np.average((np.array(li_ps)-mean)**2,weights=li_ms)),
       'nonLi_cation_mixing_entropy':cation_ent/cation_n if cation_n else 0.,
       'anion_mixing_entropy':anion_ent/anion_n if anion_n else 0.,
       'any_partial_site':float(partial), 'Li_any_partial_site':float(li_partial),
       'framework_any_mixed_site':float(mixed), 'candidate_Li_site_capacity_per_Li':li_capacity/li_n,
       'occupancy_weighted_composition_json':json.dumps(total,sort_keys=True), 'reported_distinct_sites':len(sites)}
    return f


def extract():
    master=pd.read_csv(ROOT/'data/processed/unified/measurement_records.csv',keep_default_na=False)
    rows=[]
    for r in master[master.cif_path.ne('')].itertuples():
        row={'record_id':r.record_id,'cif_path':r.cif_path,'coordinate_status':r.cif_coordinates_status,
             'match_status':r.cif_match_status, 'cif_sha256':hashlib.sha256((ROOT/r.cif_path).read_bytes()).hexdigest()}
        try:
            block=next(parse_cif(str(ROOT/r.cif_path)))
            f=descriptors(sites_from_block(block));actual=json.loads(f['occupancy_weighted_composition_json'])
            expected=json.loads(r.stoichiometry_json)
            gap=max(abs(actual.get(e,0)/sum(actual.values())-expected.get(e,0)/sum(expected.values())) for e in set(actual)|set(expected))
            row.update(f,formula_fraction_max_gap=gap,parse_status='ok')
        except Exception as e:row.update(parse_status='failed',error=type(e).__name__+': '+str(e))
        rows.append(row)
    f=pd.DataFrame(rows)
    f.to_csv(OUT/'CIF_site_features.csv',index=False)
    return f


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    protocol={'status':'exploratory fourth round, after prior negative results; not preregistered confirmation',
        'candidates':CANDIDATES,'disorder_controls':DISORDER_CONTROLS,
        'controls':'element fractions + cell volume/Li density + SG category + binary site disorder + coordinate provenance',
        'selection':'qualityscreened RT; no close-composition CIF matches; CIF/nominal fractions max gap <=0.005; exclude all 47 linked high-T records',
        'representation':'CIF multiplicity and occupancy, same-coordinate mixed-row grouping; no geometric transport descriptors',
        'limitations':'split sites are not independent vacancies, occupancy is not mobile carrier concentration; structural correspondence not specimen-verified',
        'seeds':[17,42,2026],'folds':5,'models':['Ridge','RF','XGBoost'],
        'modes':['controls']+CANDIDATES+['all_candidates','noise5'],
        'model_parameters':'unchanged large model parameters from feature_study_v1, no tuning',
        'multiplicity':'report 95% conditional intervals and Bonferroni 7-comparison widened intervals; not adjusted across historical rounds',
        'external_confirmation':False}
    path=OUT/'protocol.json'
    if path.exists() and json.loads(path.read_text())!=protocol:raise ValueError('Protocol mismatch')
    if not path.exists():path.write_text(json.dumps(protocol,indent=2))
    feature=extract()
    raw=pd.read_csv(ROOT/'data/processed/feature_study_v1/qualityscreened_rt_development.csv',keep_default_na=False)
    evidence=pd.read_csv(ROOT/'experiments/failure_round3/source_evidence_links.csv')
    blocked=set(evidence.loc[evidence.same_comp_DOI_highT_source_evidence.eq(1),'record_id'])
    f=feature[feature.parse_status.eq('ok') & feature.formula_fraction_max_gap.le(.005) & ~feature.match_status.eq('close_composition_match')]
    d=enrich(raw.merge(f[['record_id']+CANDIDATES+DISORDER_CONTROLS[:-1]],on='record_id',validate='one_to_one'))
    d=d[~d.record_id.isin(blocked) & d.valid_cell].reset_index(drop=True)
    d['coordinate_perturbed']=d.cif_coordinates_status.eq('perturbed_per_upstream_script').astype(float)
    for j in range(5):d[f'noise_{j}']=np.random.default_rng(44000+j).normal(size=len(d))
    d.to_csv(OUT/'screen_cohort.csv',index=False)
    numeric=[c for c in d if c.startswith('fraction_')]+['volume_per_nominal_atom_A3','nominal_Li_number_density_A3_inv']+DISORDER_CONTROLS
    cats=['SG_category']
    modes={'controls':numeric,**{c:numeric+[c] for c in CANDIDATES},
           'all_candidates':numeric+CANDIDATES,'noise5':numeric+[f'noise_{j}' for j in range(5)]}
    prior=json.loads((ROOT/'experiments/feature_study_v1/protocol.json').read_text())
    rows=[];membership=[]
    print('Screen records',len(d),'groups',d.leakage_group_id.nunique(),flush=True)
    with threadpool_limits(limits=1):
      for seed in protocol['seeds']:
       for fold,(tr,te) in enumerate(GroupKFold(n_splits=5,shuffle=True,random_state=seed).split(d,groups=d.leakage_group_id)):
        assert_split(d,tr,te)
        for role,indices in [('train',tr),('test',te)]:
            membership.extend({'seed':seed,'fold':fold,'role':role,'record_id':d.iloc[i].record_id,
                'composition_id':d.iloc[i].composition_id,'doi_normalized':d.iloc[i].doi_normalized,
                'leakage_group_id':d.iloc[i].leakage_group_id} for i in indices)
        for name in protocol['models']:
         for mode,cols in modes.items():
            model=Pipeline([('transform',preprocess(cols,cats,[])),('regressor',estimator(name,seed+fold,False,prior))])
            model.fit(d.iloc[tr],d.iloc[tr].log10_sigma_S_cm.to_numpy(float))
            pred=model.predict(d.iloc[te])
            rows.extend({'seed':seed,'fold':fold,'model':name,'mode':mode,'record_id':d.iloc[i].record_id,
                'leakage_group_id':d.iloc[i].leakage_group_id,'observed':float(d.iloc[i].log10_sigma_S_cm),
                'prediction':float(v)} for i,v in zip(te,pred))
        print('seed',seed,'fold',fold,'complete',flush=True)
    p=pd.DataFrame(rows);p.to_csv(OUT/'OOF_predictions.csv',index=False)
    pd.DataFrame(membership).to_csv(OUT/'fold_membership.csv',index=False)
    metrics=[]
    for name,q in p.groupby('model'):
        z=q.pivot(index=['seed','record_id','leakage_group_id','observed'],columns='mode',values='prediction').reset_index()
        for mode in [m for m in modes if m!='controls']:
            gain=abs(z.observed-z.controls)-abs(z.observed-z[mode])
            grouped=z.assign(gain=gain).groupby('leakage_group_id').gain.mean().to_numpy()
            rng=np.random.default_rng(41106);bs=grouped[rng.integers(0,len(grouped),size=(10000,len(grouped)))].mean(1)
            metrics.append({'model':name,'mode':mode,'group_gain_dex':grouped.mean(),
                'conditional_lo95':np.quantile(bs,.025),'conditional_hi95':np.quantile(bs,.975),
                'widened_lo':np.quantile(bs,.025/7),'widened_hi':np.quantile(bs,1-.025/7),
                'control_group_MAE_dex':z.assign(e=abs(z.observed-z.controls)).groupby('leakage_group_id').e.mean().mean()})
    met=pd.DataFrame(metrics);met.to_csv(OUT/'metrics.csv',index=False)
    summary={'completed':True,'parsed_CIFs':int(feature.parse_status.eq('ok').sum()),'CIFs':len(feature),
        'screen_records':len(d),'screen_compositions':d.composition_id.nunique(),'screen_groups':d.leakage_group_id.nunique(),
        'fits':3*5*3*len(modes),'external_confirmation':False,
        'positive_widened_comparisons':int(met.widened_lo.gt(0).sum()),
        'predictions_sha256':hashlib.sha256((OUT/'OOF_predictions.csv').read_bytes()).hexdigest()}
    (OUT/'run_summary.json').write_text(json.dumps(summary,indent=2))
    print(met.to_string(index=False));print(summary)


if __name__=='__main__':main()
