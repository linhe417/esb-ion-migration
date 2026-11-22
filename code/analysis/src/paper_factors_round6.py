"""Round 6: static, origin-invariant factors adapted from five 2020-2026 papers.

Sources of the ideas (none claimed as our invention):
  softness / Li-centred radial structure functions and Steinhardt q6 (Chen et al., Nat Commun 2025);
  path entropy (Guan et al., Nat Commun 2026) -> only static proxies here, no MD or Markov model;
  Li coordination descriptors (Wu et al., STAM 2020);
  feature generation + Lasso selection with consistency counts (Flores et al., Digital Discovery 2022);
  structure clustering with HDBSCAN (Park et al., npj Comput Mater 2024).
Every quantity depends only on interatomic vectors, so it is invariant to origin, rotation,
atom order and supercell choice (checked in tests/test_paper_factors_round6.py).
"""
import hashlib
import json
import os
import sys
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ.setdefault(k,'1')
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster,linkage
try:  # SciPy >= 1.15: sph_harm_y(l, m, polar, azimuth); older: sph_harm(m, l, azimuth, polar)
    from scipy.special import sph_harm_y
    def ylm(m,l,azimuth,polar):return sph_harm_y(l,m,polar,azimuth)
except ImportError:
    from scipy.special import sph_harm
    def ylm(m,l,azimuth,polar):return sph_harm(m,l,azimuth,polar)
from sklearn.cluster import HDBSCAN
from sklearn.linear_model import LassoCV,Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from .common import ROOT
from .origin_invariance_round4 import read_ordered
from .run_feature_benchmarks import preprocess,estimator
sys.path.insert(0,str(ROOT/'experiments/vendor'))
from ase.neighborlist import neighbor_list

OUT=ROOT/'experiments/paper_factors_round6'
COHORT=ROOT/'experiments/periodic_topology_round5/fine_grid40/cohort_features.csv'
PARAMS={'shell_factor':1.25,'rsf_rmin':.5,'rsf_rmax':10.,'rsf_dr':.2,'rsf_sigma':.2,
    'hop_cutoff_A':4.,'hop_lambda_A':.3,'environment_tolerance':.05}
SCALARS=['Li_q6_mean','Li_q6_std','Li_first_shell_distortion','Li_CN_mean','Li_X_first_shell_mean_A',
    'Li_environment_entropy','Li_hop_graph_entropy_rate']
GRID=np.arange(PARAMS['rsf_rmin'],PARAMS['rsf_rmax']-1e-9,PARAMS['rsf_dr'])
RSF=[f'rsf_{c}_{k}' for c in ['nonLi','Li'] for k in range(len(GRID))]


def q_l(vectors,l=6):
    """Steinhardt bond-orientational order of one neighbour shell (rotation invariant)."""
    v=np.asarray(vectors,float);r=np.linalg.norm(v,axis=1)
    polar=np.arccos(np.clip(v[:,2]/r,-1,1));azimuth=np.arctan2(v[:,1],v[:,0])
    total=sum(abs(ylm(m,l,azimuth,polar).mean())**2 for m in range(-l,l+1))
    return float(np.sqrt(4*np.pi/(2*l+1)*total))


def environment_entropy(fingerprints,tolerance):
    """Shannon entropy of Li environment types; types merge below a relative L2 tolerance."""
    f=np.asarray(fingerprints,float)
    if len(f)<2:return 0.,1
    scale=np.linalg.norm(f,axis=1).mean()
    labels=fcluster(linkage(f/scale,method='complete'),t=tolerance,criterion='distance')
    p=np.bincount(labels)[1:]/len(labels);p=p[p>0]
    return float(-(p*np.log(p)).sum()),int(len(p))


def hop_entropy_rate(atoms,cutoff,lam):
    """Entropy rate of a random walk on the periodic Li-Li graph, P_ij ~ exp(-d_ij/lam)."""
    li=atoms[atoms.numbers==3]
    i,j,d=neighbor_list('ijd',li,cutoff)
    if not len(i):return 0.,1.
    w=np.exp(-d/lam);s=np.bincount(i,weights=w,minlength=len(li))
    p=w/s[i];h=-np.bincount(i,weights=p*np.log(p),minlength=len(li))
    return float((s*h).sum()/s.sum()),float(np.mean(s==0))


def paper_features(atoms,params=PARAMS):
    li=np.flatnonzero(atoms.numbers==3)
    if not len(li):raise ValueError('No Li')
    i,j,d,D=neighbor_list('ijdD',atoms,params['rsf_rmax'])
    q6=[];distortion=[];cn=[];lix=[];fingerprints=[]
    for a in li:
        m=i==a;nonli=m&(atoms.numbers[j]!=3);lili=m&(atoms.numbers[j]==3)
        dn=d[nonli]
        if not len(dn):raise ValueError('Li without nonLi neighbour within cutoff')
        shell=dn<=params['shell_factor']*dn.min()
        q6.append(q_l(D[nonli][shell]));ds=dn[shell]
        distortion.append(float(ds.std()/ds.mean()));cn.append(int(shell.sum()));lix.append(float(ds.mean()))
        g=lambda x:np.exp(-(GRID[:,None]-x[None,:])**2/(2*params['rsf_sigma']**2)).sum(1)
        fingerprints.append(np.concatenate([g(dn),g(d[lili])]))
    entropy,types=environment_entropy(fingerprints,params['environment_tolerance'])
    rate,isolated=hop_entropy_rate(atoms,params['hop_cutoff_A'],params['hop_lambda_A'])
    lili=(atoms.numbers[i]==3)&(atoms.numbers[j]==3)
    out={'Li_q6_mean':float(np.mean(q6)),'Li_q6_std':float(np.std(q6)),
        'Li_first_shell_distortion':float(np.mean(distortion)),'Li_CN_mean':float(np.mean(cn)),
        'Li_X_first_shell_mean_A':float(np.mean(lix)),'Li_environment_entropy':entropy,'Li_environment_types':types,
        'Li_hop_graph_entropy_rate':rate,'Li_isolated_fraction':isolated,
        'LiLi_min_A':float(d[lili].min()) if lili.any() else params['rsf_rmax'],'n_Li_cell':int(len(li))}
    out.update(dict(zip(RSF,np.mean(fingerprints,axis=0).tolist())))
    return out


def primitives(d):
    """Dimensionless primitives for the Flores-style generated feature pool."""
    p=pd.DataFrame(index=d.index)
    for c in ['Li_q6_mean','Li_q6_std','Li_first_shell_distortion','Li_environment_entropy','Li_hop_graph_entropy_rate','Li_CN_mean']:p[c]=d[c]
    p['LiLi_min_over_LiX']=d.LiLi_min_A/d.Li_X_first_shell_mean_A
    p['r3D_over_LiX']=d.r_3D_A/d.Li_X_first_shell_mean_A
    p['clearance_over_LiX']=d.Li_framework_clearance_mean_A/d.Li_X_first_shell_mean_A
    p['Li_per_atom']=d.Li_density_A3_inv*d.volume_per_atom_A3
    return p


POSITIVE=['LiLi_min_over_LiX','r3D_over_LiX','clearance_over_LiX','Li_per_atom','Li_CN_mean','Li_q6_mean']


def generated_pool(d):
    p=primitives(d);cols=list(p);pool={}
    for a in cols:pool[a]=p[a];pool[a+'^2']=p[a]**2
    for x in range(len(cols)):
        for y in range(x+1,len(cols)):pool[cols[x]+'*'+cols[y]]=p[cols[x]]*p[cols[y]]
    for a in POSITIVE:
        pool['log('+a+')']=np.log(p[a])
        for b in POSITIVE:
            if a!=b:pool[a+'/'+b]=p[a]/p[b]
    return pd.DataFrame(pool,index=d.index)


def residual_lasso_selection(d,tr,controls,seed):
    """Inside the training fold only: OOF residual of the controls Ridge, then LassoCV."""
    train=d.iloc[tr];groups=train.leakage_group_id.to_numpy()
    inner=list(GroupKFold(n_splits=3,shuffle=True,random_state=seed).split(train,groups=groups))
    resid=np.zeros(len(train))
    for a,b in inner:
        m=Pipeline([('t',preprocess(controls,['chemistry_class'],[])),('r',Ridge(alpha=10.))])
        m.fit(train.iloc[a],train.iloc[a].log_target);resid[b]=train.iloc[b].log_target-m.predict(train.iloc[b])
    pool=generated_pool(train);x=StandardScaler().fit_transform(pool)
    lasso=LassoCV(cv=inner,alphas=50,max_iter=50000,random_state=seed).fit(x,resid)
    return [c for c,w in zip(pool.columns,lasso.coef_) if abs(w)>1e-10]


def hdbscan_labels(d,tr,te,columns):
    scaler=StandardScaler().fit(d.iloc[tr][columns])
    xt=scaler.transform(d.iloc[tr][columns]);xe=scaler.transform(d.iloc[te][columns])
    lab=HDBSCAN(min_cluster_size=8).fit(xt).labels_
    nearest=((xe[:,None,:]-xt[None,:,:])**2).sum(2).argmin(1)
    out=pd.Series('none',index=d.index,dtype=object)
    out.iloc[tr]=[str(v) for v in lab];out.iloc[te]=[str(lab[k]) for k in nearest]
    return out


FEATURES=ROOT/'experiments/paper_factors_round6/features'
AUDIT=ROOT/'data/processed/label_audit_v2'
PHYS=ROOT/'data/processed/physical_integer_v1'   # src/physical_integer_repair.py (2026-11-07)
PHYS_FEATURES=ROOT/'experiments/paper_factors_physical/features'
PHYS_SEEDS=(17,42,2026)


def physical_features(name):
    """Round-6 features + Li-framework clearance on the three repaired integer configurations, averaged.
    Unchanged records are three identical copies of the USMNet cell, so their values equal the originals."""
    from ase.io import read
    from .periodic_topology_round5 import geometry_features
    rows=[];done={}
    for s in PHYS_SEEDS:
        p=PHYS/'structures'/f'{name}_s{s}.extxyz';h=hashlib.sha256(p.read_bytes()).hexdigest()
        if h not in done:
            a=read(p);done[h]={**paper_features(a),'Li_framework_clearance_mean_A':geometry_features(a,grid=8)['Li_framework_clearance_mean_A']}
        rows.append(done[h])
    f=pd.DataFrame(rows);out=f.mean().to_dict()
    out['config_sd_hop_entropy']=float(f.Li_hop_graph_entropy_rate.std());out['config_sd_LiLi_min']=float(f.LiLi_min_A.std())
    return out


def physical_exclusions():
    m=json.loads((PHYS/'manifest.json').read_text())
    return {r['name']:'physical_integer_v1: no conflict-free Li assignment within the CIF site set' for r in m['records'] if r['status']=='not_repairable'}


def clean_exclusions():
    """Records removed for the cleaned rerun: verified/suspected label problems + audit 'suspect' tier."""
    v=pd.read_csv(AUDIT/'primary_source_verification.csv',dtype=str)
    v=v[(v.set=='cohort_low')&v.status.isin(['confirmed_problem','suspected_problem'])]
    f=pd.read_csv(AUDIT/'round6_cohort_flags.csv',dtype=str)
    out={r.record:'primary_source:'+r.problem_type for r in v.itertuples()}
    for r in f[f.tier=='suspect'].itertuples():out.setdefault(r.name,'label_audit_v2 suspect tier')
    return dict(sorted(out.items()))


def main():
    global OUT
    clean='--clean' in sys.argv;target_ea='--target-ea' in sys.argv
    if clean:OUT=ROOT/'experiments/paper_factors_round7_clean'
    if target_ea:
        if not clean:raise ValueError('--target-ea is only defined on the cleaned cohort')
        OUT=ROOT/'experiments/paper_factors_round8_ea_clean'
    physical='--physical' in sys.argv;subset='--subset' in sys.argv
    if physical and subset:raise ValueError('choose --physical or --subset')
    if physical or subset:OUT=OUT.with_name(OUT.name+('_physical' if physical else '_subset'))
    OUT.mkdir(parents=True,exist_ok=True)
    controls_struct=['volume_per_atom_A3','Li_density_A3_inv','Li_framework_clearance_mean_A','r_3D_A']
    protocol={'status':'exploratory sixth round; ideas adapted from five cited papers, no descriptor originality claimed',
        'cohort':'frozen round5 fine-grid cohort (219 records, ordered USMNet CIFs, resolved citations, linked highT evidence removed)',
        'cohort_sha256':hashlib.sha256(COHORT.read_bytes()).hexdigest(),'parameters':PARAMS,
        'controls':'composition fractions + '+', '.join(controls_struct)+' + chemistry class (identical to round5)',
        'candidates':{'q6_mean':'Li_q6_mean','q6_spread':'Li_q6_std','shell_distortion':'Li_first_shell_distortion',
            'environment_entropy':'Li_environment_entropy','hop_entropy':'Li_hop_graph_entropy_rate',
            'stam_pair':'Li_CN_mean + Li_X_first_shell_mean_A','rsf_block':'96 Li-centred RSF values, in-fold PCA<=16',
            'sr_selected':'in-fold LassoCV on controls residual over generated pool, inner group folds',
            'hdbscan_cluster':'in-fold HDBSCAN(min_cluster_size=8) on scaled structural scalars, test by nearest training point',
            'all_scalars':'all seven scalar candidates','noise3':'three Gaussian noise columns (negative control)'},
        'models':['Ridge','RF','XGBoost'],'seeds':[17,42,2026],'folds':5,
        'split':'GroupKFold on transitive composition + resolved publication groups; leakage asserted per fold',
        'metric':'per-group mean of |err_controls|-|err_mode|, group bootstrap 5000, Bonferroni-widened over 33 comparisons',
        'claim_threshold':'widened lower bound >0 in all three models, then parameter-sensitivity rerun before any upgrade',
        'external_validation':False}
    excluded={}
    if clean:
        excluded=clean_exclusions()
        protocol.update({'status':'round7 cleaned rerun of the identical round6 candidate set; reanalysis, not a fresh discovery screen',
            'excluded_records':excluded,
            'reanalysis_caveat':'round6 results and residual correlations were seen before cleaning; exclusion rules were fixed from label evidence only, not from model errors'})
    if target_ea:
        protocol.update({'status':'round8 option 2: same candidates, controls, models and bar, target = compiled experimental activation energy (eV)',
            'target':'Arrhenius Barrier (eV) from the USMNet/Laskowski compilation; records without it are dropped; bulk/total origin of Ea unverified',
            'metric':'per-group mean of |err_controls|-|err_mode| in eV, group bootstrap 5000, Bonferroni-widened over 33 comparisons'})
    if physical or subset:
        pex=physical_exclusions()
        for k,v in pex.items():excluded.setdefault(k,v)
        protocol.update({'structure_variant':('physical: Li re-assigned by minimal repair (src/physical_integer_repair.py), '
                'features and Li-framework clearance averaged over 3 repairs' if physical else
                'subset: original USMNet features on exactly the records of the physical run (matched comparison)'),
            'physical_manifest_sha256':hashlib.sha256((PHYS/'manifest.json').read_bytes()).hexdigest(),
            'excluded_records':excluded,'variant_caveat':'all round 6-8 results were seen before this rerun; the repair rule '
                'uses geometry only (no labels, no model errors)'})
    pp=OUT/'protocol.json'
    if pp.exists() and json.loads(pp.read_text())!=protocol:raise ValueError('Protocol differs from the frozen one')
    if not pp.exists():pp.write_text(json.dumps(protocol,indent=2))
    d=pd.read_csv(COHORT).drop(columns=['Unnamed: 0','noise_0','noise_1','noise_2'],errors='ignore')
    d=d[~d.name.astype(str).isin(excluded)].reset_index(drop=True)
    if target_ea:
        d=d[d['Arrhenius Barrier (eV)'].notna()].reset_index(drop=True)
        d['log10_sigma_original']=d.log_target;d['log_target']=d['Arrhenius Barrier (eV)'].astype(float)
    feats=[]
    for k,r in enumerate(d.itertuples()):
        path=(PHYS_FEATURES if physical else FEATURES)/(r.name+'.json');path.parent.mkdir(parents=True,exist_ok=True)
        if path.exists():f=json.loads(path.read_text())
        else:
            f=physical_features(r.name) if physical else paper_features(read_ordered(ROOT/'data/raw/usmnet_2026/origin_cifs'/(r.name+'.cif')))
            path.write_text(json.dumps(f))
        feats.append({'name':r.name,**f})
        if k%25==0:print('features',k,'/',len(d),flush=True)
    if physical:d=d.drop(columns=['Li_framework_clearance_mean_A'])   # Li-dependent control, recomputed on repaired cells
    d=d.merge(pd.DataFrame(feats),on='name',validate='one_to_one')
    for k in range(3):d['noise_'+str(k)]=np.random.default_rng(66000+k).normal(size=len(d))
    d.to_csv(OUT/'cohort_features.csv',index=False)
    controls=[c for c in d if c.startswith('fraction_')]+controls_struct
    fixed={'controls':controls,'q6_mean':controls+['Li_q6_mean'],'q6_spread':controls+['Li_q6_std'],
        'shell_distortion':controls+['Li_first_shell_distortion'],'environment_entropy':controls+['Li_environment_entropy'],
        'hop_entropy':controls+['Li_hop_graph_entropy_rate'],'stam_pair':controls+['Li_CN_mean','Li_X_first_shell_mean_A'],
        'all_scalars':controls+SCALARS,'noise3':controls+['noise_0','noise_1','noise_2']}
    modes=list(fixed)+['rsf_block','sr_selected','hdbscan_cluster']
    prior=json.loads((ROOT/'experiments/feature_study_v1/protocol.json').read_text())
    rows=[];selections=[];clusters=[]
    with threadpool_limits(limits=1):
     for seed in protocol['seeds']:
      for fold,(tr,te) in enumerate(GroupKFold(n_splits=5,shuffle=True,random_state=seed).split(d,groups=d.leakage_group_id)):
        if set(d.iloc[tr].composition_key)&set(d.iloc[te].composition_key):raise ValueError('Composition leakage')
        if set(d.iloc[tr].doi_normalized)&set(d.iloc[te].doi_normalized):raise ValueError('Publication leakage')
        chosen=residual_lasso_selection(d,tr,controls,seed+fold)
        selections.extend({'seed':seed,'fold':fold,'feature':c} for c in chosen)
        dd=d.copy();pool=generated_pool(d)
        for c in chosen:dd['sr__'+c]=pool[c]
        dd['hdbscan_cluster']=hdbscan_labels(d,tr,te,controls_struct+SCALARS)
        clusters.append({'seed':seed,'fold':fold,'train_clusters':int(dd.iloc[tr].hdbscan_cluster.nunique()),
            'train_noise_fraction':float(dd.iloc[tr].hdbscan_cluster.eq('-1').mean())})
        for name in protocol['models']:
         for mode in modes:
            cat=['chemistry_class'];soap=[]
            if mode in fixed:cols=fixed[mode]
            elif mode=='rsf_block':cols=controls;soap=RSF
            elif mode=='sr_selected':cols=controls+['sr__'+c for c in chosen]
            else:cols=controls;cat=cat+['hdbscan_cluster']
            model=Pipeline([('transform',preprocess(cols,cat,soap)),('regressor',estimator(name,seed+fold,False,prior))])
            model.fit(dd.iloc[tr],dd.iloc[tr].log_target.to_numpy(float));pred=model.predict(dd.iloc[te])
            rows.extend({'seed':seed,'fold':fold,'model':name,'mode':mode,'name':dd.iloc[k]['name'],
                'group':int(dd.iloc[k].leakage_group_id),'chemistry_class':dd.iloc[k].chemistry_class,
                'observed':float(dd.iloc[k].log_target),'prediction':float(v)} for k,v in zip(te,pred))
        print('fits',seed,fold,'complete; SR selected',len(chosen),flush=True)
    p=pd.DataFrame(rows);p.to_csv(OUT/'predictions.csv',index=False)
    sel=pd.DataFrame(selections,columns=['seed','fold','feature']);sel.to_csv(OUT/'sr_selections.csv',index=False)
    pd.DataFrame(clusters).to_csv(OUT/'hdbscan_folds.csv',index=False)
    n_comp=3*(len(modes)-1);metrics=[]
    for name,g in p.groupby('model'):
        z=g.pivot(index=['seed','name','group','observed'],columns='mode',values='prediction').reset_index()
        for mode in [m for m in modes if m!='controls']:
            gain=abs(z.observed-z.controls)-abs(z.observed-z[mode])
            v=z.assign(gain=gain).groupby('group').gain.mean().to_numpy()
            bs=v[np.random.default_rng(61106).integers(0,len(v),size=(5000,len(v)))].mean(1)
            metrics.append({'model':name,'mode':mode,'group_gain_dex':v.mean(),
                'lo95':np.quantile(bs,.025),'hi95':np.quantile(bs,.975),
                'widened_lo':np.quantile(bs,.025/n_comp),'widened_hi':np.quantile(bs,1-.025/n_comp),
                'controls_group_MAE':z.assign(e=abs(z.observed-z.controls)).groupby('group').e.mean().mean()})
    met=pd.DataFrame(metrics);met.to_csv(OUT/'metrics.csv',index=False)
    freq=sel.groupby('feature').size().sort_values(ascending=False) if len(sel) else pd.Series(dtype=int)
    summary={'completed':True,'records':len(d),'groups':int(d.leakage_group_id.nunique()),
        'fits':len(protocol['seeds'])*5*len(protocol['models'])*len(modes),'comparisons':n_comp,
        'positive_widened':met.loc[met.widened_lo.gt(0),['model','mode']].to_dict('records'),
        'modes_positive_in_all_three_models':[m for m,g in met.groupby('mode') if (g.widened_lo>0).all()],
        'sr_selected_top':freq.head(10).to_dict(),'sr_folds_with_any_selection':int(sel.groupby(['seed','fold']).ngroups) if len(sel) else 0,
        'predictions_sha256':hashlib.sha256((OUT/'predictions.csv').read_bytes()).hexdigest()}
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2,default=str))
    print(met.round(4).to_string(index=False));print(json.dumps(summary,indent=2,default=str))


if __name__=='__main__':main()
