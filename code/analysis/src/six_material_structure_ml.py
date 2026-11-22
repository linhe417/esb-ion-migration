"""Six-material study, step 3: crystal structure -> descriptors -> ML (the assignment's descriptor/ML step).

Questions (fixed before any fit; written to protocol.json on first run):
  Q1  Do origin-invariant structure descriptors change the held-out predictions for the six materials
      relative to a composition-only model trained on the same records?
  Q2  Within one composition (e.g. the Li6PS5Br site-disorder series), do the descriptors rank the measured
      conductivities? A composition-only model cannot: it gives identical predictions.
  Q3  Do the descriptors separate the ordered vs S/X-disordered argyrodite cells used in the MD, and in which
      direction? (Compared with the MD result once it finishes.)
Training data: round-7 cleaned structure cohort (210 records, USMNet ordered CIFs, label-audit exclusions).
Feature sets: composition (element fractions + chemistry class) | + 4 geometry controls | + round-6 descriptors
  (7 Li-environment scalars + 96 Li-centred RSF values, in-fold PCA<=16). Models: RF and Ridge as in rounds 6-7.
Hold-out per target material:
  'material' removes every record of the same composition and every record from any paper reporting it;
  'family'   additionally removes the leakage groups of those records (for argyrodites: all argyrodites).
Prediction inputs: the cohort's own USMNet structure of the material (in-domain), and the integer-occupancy
  cells used in our MD (out-of-domain; nearest-neighbour distance to the training set is reported).
Usage: python3 -m src.six_material_structure_ml
"""
import hashlib,json,os,sys
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ.setdefault(k,'1')
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from .common import ROOT
from .paper_factors_round6 import paper_features,SCALARS,RSF
from .periodic_topology_round5 import geometry_features
from .run_feature_benchmarks import preprocess,estimator
from ase.io import read

COHORT=ROOT/'experiments/paper_factors_round7_clean/cohort_features.csv'
STUDY=ROOT/'data/processed/six_material_study'
OUT=STUDY/'structure_ml'
GEOM=['volume_per_atom_A3','Li_density_A3_inv','Li_framework_clearance_mean_A','r_3D_A']
MODELS=['RF','Ridge'];SEEDS=[17,42,2026]
ARG={'Li6PS5Cl':'Cl','Li6PS5Br':'Br','Li6PS5I':'I'}
TARGETS={
 'Li6PS5Cl':{'nominal':{'Li':6,'P':1,'S':5,'Cl':1},'cohort':'Li6PS5Cl_n','cells':['experimental','ordered']},
 'Li6PS5Br':{'nominal':{'Li':6,'P':1,'S':5,'Br':1},'cohort':'Li6PS5Br_n','cells':['experimental','ordered']},
 'Li6PS5I':{'nominal':{'Li':6,'P':1,'S':5,'I':1},'cohort':'Li6PS5I_n','cells':['ordered','disordered_counterfactual']},
 'Li6.5La3Zr1.75Mo0.25O12':{'nominal':{'Li':6.5,'La':3,'Zr':1.75,'Mo':.25,'O':12},'cohort':None,'cells':['MoLLZO']},
 'Li5.74La3Zr1.5Ta0.5O12':{'nominal':{'Li':6.5,'La':3,'Zr':1.5,'Ta':.5,'O':12},'cohort':None,'cells':['TaLLZO']},
 'Nd3Zr2Al0.5Li5.5O12':{'nominal':{'Li':5.5,'Nd':3,'Zr':2,'Al':.5,'O':12},'cohort':None,'cells':['NdGarnet']}}


def comp_key(nominal):
    t=sum(nominal.values());return '|'.join(f'{e}:{nominal[e]/t:.10f}' for e in sorted(nominal))


def cell_path(material,cell):
    if material in ARG:return STUDY/'md/structures'/f'{material}_{cell}.extxyz'
    return STUDY/'md_garnet/structures'/f'{cell}.extxyz'


def cell_features(path):
    cache=OUT/'cell_features'/(path.stem+'.json')
    if cache.exists():return json.loads(cache.read_text())
    a=read(path);f={**paper_features(a),**geometry_features(a,grid=40)}
    cache.parent.mkdir(parents=True,exist_ok=True);cache.write_text(json.dumps(f));return f


def holdout(d,nominal,ref_dois,mode):
    """Boolean mask of training records for one target material."""
    same=d.composition_key.eq(comp_key(nominal))
    dois=set(d.loc[same,'doi_normalized'].astype(str))|set(ref_dois)
    drop=same|d.doi_normalized.astype(str).isin(dois)
    if mode=='family':drop|=d.leakage_group_id.isin(set(d.loc[drop,'leakage_group_id']))
    return ~drop


def modes(frac):
    return {'composition':(frac,['chemistry_class'],[]),
            'comp+geometry':(frac+GEOM,['chemistry_class'],[]),
            'comp+geometry+descriptors':(frac+GEOM+SCALARS,['chemistry_class'],RSF)}


def fit_predict(train,x,mode_cols,model,seed,prior):
    cols,cat,soap=mode_cols
    p=Pipeline([('transform',preprocess(cols,cat,soap)),('regressor',estimator(model,seed,False,prior))])
    p.fit(train,train.log_target.to_numpy(float));return p.predict(x)


def nn_ratio(train,x):
    """Nearest-neighbour distance of x to the training set in standardized (GEOM+SCALARS) space,
    divided by the 95th percentile of training leave-one-out NN distances (>1 = sparse/out of domain)."""
    s=StandardScaler().fit(train[GEOM+SCALARS]);t=s.transform(train[GEOM+SCALARS]);q=s.transform(x[GEOM+SCALARS])
    dt=np.sqrt(((t[:,None]-t[None])**2).sum(-1));np.fill_diagonal(dt,np.inf)
    return np.sqrt(((q[:,None]-t[None])**2).sum(-1)).min(1)/np.quantile(dt.min(1),.95)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    d=pd.read_csv(COHORT).drop(columns=['noise_0','noise_1','noise_2'],errors='ignore')
    frac=[c for c in d if c.startswith('fraction_')]
    cards=pd.read_csv(STUDY/'reference_cards.csv').set_index('material')
    prior=json.loads((ROOT/'experiments/feature_study_v1/protocol.json').read_text())
    protocol={'questions':['Q1 held-out prediction change from descriptors','Q2 within-composition ranking','Q3 ordered vs disordered MD cells'],
        'cohort':str(COHORT.relative_to(ROOT)),'cohort_sha256':hashlib.sha256(COHORT.read_bytes()).hexdigest(),
        'feature_sets':{k:{'numeric':len(v[0]),'categorical':v[1],'rsf':len(v[2])} for k,v in modes(frac).items()},
        'models':MODELS,'seeds':SEEDS,'holdouts':['material','family'],
        'reference':'argyrodites: RT clean median over independent papers; garnets: primary bulk value (reference_cards.csv)',
        'within_composition':'material hold-out of that composition, predict all its cohort records, Spearman vs observed',
        'no_claim':'six materials and n<=9 within-composition records: descriptive only, no significance claim'}
    pp=OUT/'protocol.json'
    if pp.exists() and json.loads(pp.read_text())!=protocol:raise ValueError('Protocol differs from the frozen one')
    pp.write_text(json.dumps(protocol,indent=2))
    rows=[];within=[];shift=[]
    with threadpool_limits(limits=1):
     for mat,t in TARGETS.items():
        ref=cards.loc[mat,'RT_clean_median_S_cm'] if mat in ARG else cards.loc[mat,'primary_value_S_cm']
        ref_dois=[] if mat in ARG else [cards.loc[mat,'primary_doi']]
        inputs=[]
        base={c:0. for c in frac};tot=sum(t['nominal'].values())
        for e,v in t['nominal'].items():base['fraction_'+e]=v/tot
        cls='sulfide / thioanion' if mat in ARG else 'oxide / oxyanion'
        if t['cohort']:
            r=d.loc[d.name.eq(t['cohort'])].iloc[0];inputs.append(('cohort USMNet structure',{**r.to_dict(),**base,'chemistry_class':cls}))
        for c in t['cells']:
            inputs.append(('MD cell: '+c,{**base,**cell_features(cell_path(mat,c)),'chemistry_class':cls}))
        x=pd.DataFrame([v for _,v in inputs])
        for hold in ['material','family']:
            tr=d[holdout(d,t['nominal'],ref_dois,hold)]
            ratio=nn_ratio(tr,x)
            for mname,mc in modes(frac).items():
                for model in MODELS:
                    pred=np.mean([fit_predict(tr,x,mc,model,s,prior) for s in (SEEDS if model=='RF' else SEEDS[:1])],axis=0)
                    for (label,_),p,nr in zip(inputs,pred,ratio):
                        rows.append({'material':mat,'input':label,'holdout':hold,'n_train':len(tr),'features':mname,'model':model,
                            'pred_log10':p,'ref_log10':np.log10(ref),'error_dex':p-np.log10(ref),'nn_distance_ratio':nr})
            if hold=='material':
                for label,v in inputs:shift.append({'material':mat,'input':label,**{k:v.get(k) for k in GEOM+SCALARS+['LiLi_min_A']}})
        if mat in ARG:   # Q2: same-composition cohort records under the material hold-out
            same=d[d.composition_key.eq(comp_key(t['nominal']))]
            tr=d[holdout(d,t['nominal'],[],'material')]
            for model in MODELS:
                p=np.mean([fit_predict(tr,same,modes(frac)['comp+geometry+descriptors'],model,s,prior) for s in (SEEDS if model=='RF' else SEEDS[:1])],axis=0)
                rho=spearmanr(same.log_target,p).statistic if len(same)>2 else np.nan
                for (_,r),q in zip(same.iterrows(),p):
                    within.append({'composition':mat,'model':model,'record':r['name'],'doi':r.doi_normalized,'observed_log10':r.log_target,
                        'pred_log10':q,'spearman_in_composition':rho,'n':len(same)})
        print('done',mat,flush=True)
    p=pd.DataFrame(rows);p.to_csv(OUT/'predictions.csv',index=False)
    w=pd.DataFrame(within);w.to_csv(OUT/'within_composition.csv',index=False)
    s=pd.DataFrame(shift);s.to_csv(OUT/'descriptor_shift.csv',index=False)
    pd.set_option('display.width',250);f=lambda v:f'{v:.2f}'
    print(p[p.holdout.eq('material')].pivot_table(index=['material','input'],columns=['features','model'],values='pred_log10').to_string(float_format=f))
    print(p[p.holdout.eq('family')].pivot_table(index=['material','input'],columns=['features','model'],values='pred_log10').to_string(float_format=f))
    print(w.groupby(['composition','model']).agg(n=('n','first'),rho=('spearman_in_composition','first'),
        obs_sd=('observed_log10','std'),pred_sd=('pred_log10','std')).to_string(float_format=f))
    print(s.to_string(float_format=lambda v:f'{v:.3f}'))


if __name__=='__main__':main()
