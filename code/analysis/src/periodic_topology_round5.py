"""Exploratory framework-clearance topology; geometric proxies, not energy barriers."""
import collections
import hashlib
import json
import os
import re
import sys
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ.setdefault(k,'1')
import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.spatial import cKDTree
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits
from .common import ROOT,composition,composition_key,chemistry,connected_groups
from .origin_invariance_round4 import read_ordered
from .run_feature_benchmarks import preprocess,estimator
from .unify_datasets import ELEMENTS
sys.path.insert(0,str(ROOT/'experiments/vendor'))
from ase.geometry import minkowski_reduce

OUT=ROOT/'experiments/periodic_topology_round5'
CANDIDATES=['clearance_dimensionality_gap','Li_outside_3D_component_fraction','Li_lower_clearance_relative_to_channel']


def add(a,b):return tuple(x+y for x,y in zip(a,b))
def subtract(a,b):return tuple(x-y for x,y in zip(a,b))
def cross(a,b):return (a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0])
def add_basis(basis,vector):
    if vector==(0,0,0) or len(basis)==3:return
    if not basis:basis.append(vector)
    elif len(basis)==1:
        if cross(basis[0],vector)!=(0,0,0):basis.append(vector)
    elif sum(x*y for x,y in zip(cross(*basis),vector))!=0:basis.append(vector)


def periodic_components(mask,need_all=False):
    """Track integer winding vectors, so diagonal winding is rank 1, not rank 2."""
    labels,n=ndimage.label(mask,structure=ndimage.generate_binary_structure(3,1))
    parent=list(range(n+1));size=[1]*(n+1);offset=[(0,0,0)]*(n+1);basis=[[] for _ in range(n+1)]
    def find(x):
        if parent[x]!=x:
            root,delta=find(parent[x]);offset[x]=add(offset[x],delta);parent[x]=root
        return parent[x],offset[x]
    for axis in range(3):
        a=np.take(labels,-1,axis=axis).ravel();b=np.take(labels,0,axis=axis).ravel()
        ok=(a>0)&(b>0)
        pairs=np.unique(np.column_stack([a[ok],b[ok]]),axis=0)
        shift=tuple(1 if i==axis else 0 for i in range(3))
        for u,v in pairs:
            ru,du=find(int(u));rv,dv=find(int(v));delta=subtract(add(du,shift),dv)
            if ru==rv:add_basis(basis[ru],delta)
            elif size[ru]>=size[rv]:
                parent[rv]=ru;offset[rv]=delta;size[ru]+=size[rv]
                for vec in basis[rv]:add_basis(basis[ru],vec)
            else:
                parent[ru]=rv;offset[ru]=tuple(-x for x in delta);size[rv]+=size[ru]
                for vec in basis[ru]:add_basis(basis[rv],vec)
    ranks=np.zeros(n+1,int)
    for i in range(1,n+1):ranks[i]=len(basis[find(i)[0]])
    return int(ranks.max(initial=0)),labels,ranks


def geometry_features(atoms,grid=24):
    a=atoms.copy()
    reduced,_=minkowski_reduce(a.cell.array)
    a.set_cell(reduced,scale_atoms=False);a.wrap()
    host=a[a.numbers!=3]
    if not len(host):raise ValueError('No nonLi framework')
    image_shifts=np.array(np.meshgrid(*[[-1,0,1]]*3,indexing='ij')).reshape(3,-1).T@a.cell.array
    cloud=(host.positions[None,:,:]+image_shifts[:,None,:]).reshape(-1,3)
    tree=cKDTree(cloud)
    axis=(np.arange(grid)+.5)/grid
    points=np.array(np.meshgrid(axis,axis,axis,indexing='ij')).reshape(3,-1).T@a.cell.array
    clearance=tree.query(points,workers=1)[0].reshape((grid,)*3)
    radii=[]
    for desired in [1,2,3]:
        lo,hi=0.,float(clearance.max()+1e-6)
        for _ in range(11):
            mid=(lo+hi)/2
            rank,_,_=periodic_components(clearance>=mid)
            if rank>=desired:lo=mid
            else:hi=mid
        radii.append((lo+hi)/2)
    _,labels,ranks=periodic_components(clearance>=.95*radii[2],need_all=True)
    li=a[a.numbers==3]
    indices=np.rint(li.get_scaled_positions()*grid-.5).astype(int)%grid
    assigned=labels[tuple(indices.T)]
    local=tree.query(li.positions,workers=1)[0]
    return {'grid':grid,'r_1D_A':radii[0],'r_2D_A':radii[1],'r_3D_A':radii[2],
        'clearance_dimensionality_gap':float(np.log(max(radii[0],1e-9)/max(radii[2],1e-9))),
        'Li_outside_3D_component_fraction':float(np.mean(ranks[assigned]<3)),
        'Li_lower_clearance_relative_to_channel':float(np.quantile(local,.1)/radii[2]),
        'Li_framework_clearance_mean_A':float(local.mean()),'volume_per_atom_A3':float(a.get_volume()/len(a)),
        'Li_density_A3_inv':float(len(li)/a.get_volume()),'atoms':len(a)}


def parent_doi(value):
    hit=re.search(r'10\.\d{4,9}/[^\s;]+',str(value).lower())
    return re.sub(r'\.s\d+$','',hit.group().rstrip('.,;)')) if hit else ''


def recover_publication(row,pages,lookup):
    name=row['structure files'].removesuffix('.cif')
    if not re.match(r'^\d+[A-Z]?$',name):return None
    icsd=re.match(r'\d+',name).group();key=row.composition_key
    matches=[]
    for page in pages:
        lines=page['text'].splitlines()
        for i,line in enumerate(lines):
            if not re.search(r'(?<!\d)'+icsd+r'(?!\d)',line):continue
            ref=re.search(r'\b'+icsd+r'\s+(\d+)\s*$',line)
            if ref is None:continue
            for j in range(i,max(-1,i-8),-1):
                m=re.match(r'^\s*(\S+)\s+(<?\d+(?:\.\d+)?[Ee][+-]?\d+)\b',lines[j])
                if m is None:continue
                try:same=composition_key(m[1])==key
                except (ValueError,IndexError):same=False
                if not same:continue
                raw=m[2];value=float(raw.lstrip('<'))
                if not raw.startswith('<') and abs(np.log10(value)-float(row.log_target))<=.02:
                    doi=parent_doi(lookup.get(ref[1],''))
                    if doi:matches.append({'doi':doi,'page':page['page'],'ref':ref[1],
                        'context':'\n'.join(lines[j:i+1]),'primary_compilation_sigma':raw})
                break
    distinct={r['doi'] for r in matches}
    if len(distinct)==1:return matches[0]
    return None


def build_cohort():
    raw=ROOT/'data/raw/usmnet_2026'
    d=pd.read_csv(ROOT/'experiments/usmnet_source_audit/derived_labels_with_censor_status.csv')
    d=d[~d.primary_verified_left_censored].copy()
    valid=pd.read_csv(ROOT/'experiments/origin_invariance_round4/CIF_eligibility.csv')
    d['name']=d['structure files'].str.removesuffix('.cif')
    d=d[d.name.isin(valid.loc[valid.status.eq('ok'),'name'])].copy()
    pages=json.loads((raw/'laskowski2023_tableI_text.json').read_text())
    table=pd.read_csv(ROOT/'data/raw/upstream/OBELiX-4eaac889809dd489e3bae468c45d5c0e02b9147a/data/misc/doi_lookup_table.csv',dtype=str)
    lookup=table.set_index('ref. number').DOI.to_dict()
    recovered=[];rows=[]
    for _,r in d.iterrows():
        cited=parent_doi(r['Link to reference'])
        evidence=None
        if cited=='10.1039/d2ee03499a':
            evidence=recover_publication(r,pages,lookup)
            cited=evidence['doi'] if evidence else ''
        recovered.append({'name':r['name'],'original_reference':r['Link to reference'],'resolved_DOI':cited,
            'mapping_status':'compilation_formula_ICSD_numeric_and_reference_matched' if evidence else 'directly_cited_DOI' if cited else 'unresolved_excluded',
            'evidence_json':json.dumps(evidence) if evidence else ''})
        if cited:
            row=r.to_dict();row['doi_normalized']=cited;row['doi_key']=cited
            row['chemistry_class']=chemistry(r.composition)
            rows.append(row)
    pd.DataFrame(recovered).to_csv(OUT/'publication_mapping.csv',index=False)
    d=pd.DataFrame(rows).reset_index(drop=True)
    # Remove cross-source high-temperature evidence consistently, before splitting.
    m=pd.read_csv(ROOT/'data/processed/unified/measurement_records.csv',keep_default_na=False)
    high=set()
    for r in m.itertuples():
        try:t=float(r.lowest_extrapolation_temperature_K)
        except (ValueError,TypeError):continue
        if t>308.15:
            for doi in str(r.doi_normalized).split(';'):high.add((r.composition_key,parent_doi(doi)))
    d['linked_highT_evidence']=[(r.composition_key,r.doi_normalized) in high for r in d.itertuples()]
    d=d[~d.linked_highT_evidence].reset_index(drop=True)
    d['leakage_group_id']=connected_groups(d)
    d['composition_id']=d.composition_key
    return d


def main():
    global OUT
    fine='--fine-grid40' in sys.argv
    grid=40 if fine else 24
    if fine:OUT=OUT/'fine_grid40'
    OUT.mkdir(parents=True,exist_ok=True)
    protocol={'status':'exploratory fifth round; familiar topology concepts, no descriptor originality claimed',
        'geometry':'nearest nonLi nuclear center distance, no ionic radii, energies, Li-Li interactions or mobile carrier estimates',
        'grid':grid,'threshold':'0.95 times global rank3 clearance','winding':'integer independent loop rank, not number of axes touched',
        'controls':'composition + volume/atom + Li density + mean Li/framework distance + known 3D bottleneck clearance + chemistry',
        'candidates':CANDIDATES,'models':['Ridge','RF','XGBoost'],'seeds':[17,42,2026],'folds':5,
        'eligibility':'valid ordered CIF, no 31 known bounds, recover cited publication from exact formula/ICSD/numeric/source ref where possible; exclude unresolved refs and linked highT evidence',
        'split':'transitive composition + resolved cited publication groups; each preprocessing fit uses training fold only',
        'metadata_limit':'compilation-linked citations not all independently verified primary articles; directness/process remain unknown',
        'claim_threshold':'increment across three algorithms plus grid/origin stability and unseen family; no discovery from exploratory nominal confidence intervals',
        'external_validation':False}
    if fine:
        protocol['status']='posthoc grid refinement after coarse numerical diagnosis; fixed models and candidates; not independent confirmation'
        protocol['parent_cohort_sha256']=hashlib.sha256((OUT.parent/'cohort_features.csv').read_bytes()).hexdigest()
    pp=OUT/'protocol.json'
    if pp.exists() and json.loads(pp.read_text())!=protocol:raise ValueError('Protocol differs')
    if not pp.exists():pp.write_text(json.dumps(protocol,indent=2))
    d=build_cohort()
    feats=[]
    for j,r in enumerate(d.itertuples()):
        path=OUT/'features'/(r.name+'.json');path.parent.mkdir(exist_ok=True)
        if path.exists():f=json.loads(path.read_text())
        else:
            a=read_ordered(ROOT/'data/raw/usmnet_2026/origin_cifs'/(r.name+'.cif'))
            f=geometry_features(a,grid=grid);path.write_text(json.dumps(f,indent=2))
        feats.append({'name':r.name,**f})
        if j%25==0:print('geometry',j,'/',len(d),flush=True)
    d=d.merge(pd.DataFrame(feats),on='name',validate='one_to_one')
    elements=sorted(ELEMENTS)
    fractions=[]
    for r in d.itertuples():
        c=composition(r.composition)
        fractions.append({'fraction_'+e:c.get(e,0)/sum(c.values()) for e in elements})
    d=pd.concat([d.reset_index(drop=True),pd.DataFrame(fractions)],axis=1)
    for j in range(3):d['noise_'+str(j)]=np.random.default_rng(55000+j).normal(size=len(d))
    d.to_csv(OUT/'cohort_features.csv',index=False)
    controls=['fraction_'+e for e in elements]+['volume_per_atom_A3','Li_density_A3_inv','Li_framework_clearance_mean_A','r_3D_A']
    modes={'controls':controls,**{c:controls+[c] for c in CANDIDATES},'all_candidates':controls+CANDIDATES,
        'noise3':controls+['noise_'+str(j) for j in range(3)]}
    prior=json.loads((ROOT/'experiments/feature_study_v1/protocol.json').read_text())
    rows=[];members=[]
    with threadpool_limits(limits=1):
      for seed in protocol['seeds']:
       for fold,(tr,te) in enumerate(GroupKFold(n_splits=5,shuffle=True,random_state=seed).split(d,groups=d.leakage_group_id)):
        if set(d.iloc[tr].composition_key)&set(d.iloc[te].composition_key):raise ValueError('Composition leakage')
        if set(d.iloc[tr].doi_normalized)&set(d.iloc[te].doi_normalized):raise ValueError('Publication leakage')
        for role,inds in [('train',tr),('test',te)]:
            members.extend({'seed':seed,'fold':fold,'role':role,'name':d.iloc[i]['name'],
                'composition_key':d.iloc[i].composition_key,'doi':d.iloc[i].doi_normalized,'group':int(d.iloc[i].leakage_group_id)} for i in inds)
        for modelname in protocol['models']:
         for mode,columns in modes.items():
            model=Pipeline([('transform',preprocess(columns,['chemistry_class'],[])),
                ('regressor',estimator(modelname,seed+fold,False,prior))])
            model.fit(d.iloc[tr],d.iloc[tr].log_target.to_numpy(float));pred=model.predict(d.iloc[te])
            rows.extend({'seed':seed,'fold':fold,'model':modelname,'mode':mode,'name':d.iloc[i]['name'],
                'group':int(d.iloc[i].leakage_group_id),'observed':float(d.iloc[i].log_target),'prediction':float(v)} for i,v in zip(te,pred))
        print('fits',seed,fold,'complete',flush=True)
    p=pd.DataFrame(rows);p.to_csv(OUT/'predictions.csv',index=False)
    pd.DataFrame(members).to_csv(OUT/'fold_membership.csv',index=False)
    metrics=[]
    for model,g in p.groupby('model'):
        z=g.pivot(index=['seed','name','group','observed'],columns='mode',values='prediction').reset_index()
        for mode in [m for m in modes if m!='controls']:
            gain=abs(z.observed-z.controls)-abs(z.observed-z[mode])
            values=z.assign(gain=gain).groupby('group').gain.mean().to_numpy()
            rng=np.random.default_rng(51106);bs=values[rng.integers(0,len(values),size=(5000,len(values)))].mean(1)
            metrics.append({'model':model,'mode':mode,'group_gain_dex':values.mean(),
                'conditional_lo95':np.quantile(bs,.025),'conditional_hi95':np.quantile(bs,.975),
                'widened_lo':np.quantile(bs,.025/15),'widened_hi':np.quantile(bs,1-.025/15)})
    met=pd.DataFrame(metrics);met.to_csv(OUT/'metrics.csv',index=False)
    summary={'completed':True,'records':len(d),'compositions':d.composition_key.nunique(),'groups':d.leakage_group_id.nunique(),
        'fits':3*5*3*len(modes),'positive_widened_comparisons':int(met.widened_lo.gt(0).sum()),
        'no_universal_law_confirmed':True,'predictions_sha256':hashlib.sha256((OUT/'predictions.csv').read_bytes()).hexdigest()}
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2))
    print(met.to_string(index=False));print(summary)


if __name__=='__main__':main()
