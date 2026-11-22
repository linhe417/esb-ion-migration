"""Nested exploratory error forecasts: charge/carrier proxies versus measurement-provenance evidence.

No new transport law is claimed. All external labels remain unused/unlocked.
"""
from pathlib import Path
import hashlib,json,os,sys,time
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ.setdefault(key,'1')
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits
from .common import ROOT
from .run_feature_benchmarks import enrich,estimator,preprocess,assert_split

OUT=ROOT/'experiments/failure_round3'
from .fold_archive import restore as _restore_folds
for _d in (OUT, OUT/'noise3_followup', OUT/'verification_v1'): _restore_folds(_d)  # zipped intermediates (src/fold_archive.py)
BASEMODELS=['Ridge','RF','XGBoost']
CHARGE=['formal_framework_charge_variance','formal_charge_gap','formal_charge_assignment_usable','tetraoxide_heterovalent_product']
REGIME=['same_comp_DOI_highT_source_evidence','max_matched_lowest_T_K','inverse_T_extrapolation_gap']
VALENCES={'Li':1,'Na':1,'K':1,'Rb':1,'Cs':1,'Mg':2,'Ca':2,'Sr':2,'Ba':2,'Zn':2,'Cd':2,
          'B':3,'Al':3,'Ga':3,'In':3,'Sc':3,'Y':3,'La':3,'Er':3,'Lu':3,'Yb':3,'Tb':3,'Dy':3,'Ho':3,'Tm':3,
          'Si':4,'Ge':4,'Sn':4,'Ti':4,'Zr':4,'Hf':4,'P':5,'As':5,'Sb':5,'Nb':5,'Ta':5,'V':5,'Mo':6,'W':6}

def charge_features(composition):
    c=dict(composition);v=VALENCES.copy()
    for e in ['F','Cl','Br','I']:v[e]=-1
    for e in ['O','S','Se','Te']:v[e]=-2
    # Mixed O/S and H/N systems need explicit local oxidation/anion models; don't invent one.
    usable=not(set(c)-set(v)) and 'H' not in c and 'N' not in c and not ('O' in c and any(e in c for e in ['S','Se','Te']))
    gap=np.nan;variance=np.nan
    if usable:
        negative=sum(-v[e]*n for e,n in c.items() if v[e]<0)
        gap=abs(sum(v[e]*n for e,n in c.items()))/max(negative,1e-12)
        framework={e:n for e,n in c.items() if v[e]>0 and e!='Li'}
        if gap<=.05 and framework:
            z=np.array([v[e] for e in framework]);w=np.array(list(framework.values()));w=w/w.sum()
            variance=float(np.sum(w*(z-w@z)**2))
    usable=bool(usable and gap<=.05)
    # Known LISICON heterovalent-intermediate idea, not a novel descriptor/causal variable.
    allowed={'Li','O','P','V','Ge','Si'};t=sum(c.get(e,0) for e in ['P','V','Ge','Si'])
    mixing=0.
    if set(c)<=allowed and t>0 and abs(c.get('O',0)/t-4)<.02:
        x=(c.get('Ge',0)+c.get('Si',0))/t
        mixing=float(x*(1-x))
    return dict(zip(CHARGE,[variance,gap,float(usable),mixing]))

def provenance_features(queries,source_metadata):
    """Accept only identifiers, composition/DOI and lowest-T metadata; no conductivity inputs."""
    lookup={}
    for r in source_metadata.itertuples():
        try:t=float(r.lowest_extrapolation_temperature_K)
        except (ValueError,TypeError):continue
        if not np.isfinite(t) or t<=308.15:continue
        for doi in str(r.doi_normalized).split(';'):
            if doi:lookup.setdefault((r.composition_id,doi),[]).append((r.record_id,t))
    rows=[]
    for r in queries.itertuples():
        matches=[x for doi in str(r.doi_normalized).split(';') for x in lookup.get((r.composition_id,doi),[])]
        t=max((v for _,v in matches),default=np.nan)
        rows.append({'record_id':r.record_id,'same_comp_DOI_highT_source_evidence':float(bool(matches)),
                     'max_matched_lowest_T_K':t,'inverse_T_extrapolation_gap':max(0,1/298.15-1/t) if matches else 0.,
                     'matched_reference_records':';'.join(sorted({rid for rid,_ in matches})),
                     'matched_exact_physical_sample_verified':False})
    return pd.DataFrame(rows)

def control_features(data,train,query,pred,elements):
    features=data.iloc[query].copy().reset_index(drop=True)
    for j,name in enumerate(BASEMODELS):features['p_'+name]=pred[:,j]
    features['p_median']=np.median(pred,axis=1);features['p_std']=np.std(pred,axis=1)
    a=data.iloc[train][elements].to_numpy(float);b=data.iloc[query][elements].to_numpy(float)
    features['nearest_L1']=NearestNeighbors(n_neighbors=1,metric='manhattan',n_jobs=1).fit(a).kneighbors(b)[0][:,0]
    features['unseen_element_fraction']=b[:,~np.any(a>0,axis=0)].sum(axis=1)
    features['pred_minus_train_median']=features.p_median-float(data.iloc[train].log10_sigma_S_cm.median())
    return features

def run():
    global OUT
    followup='--noise3-followup' in sys.argv
    if followup:OUT=OUT/'noise3_followup'
    OUT.mkdir(parents=True,exist_ok=True)
    source=ROOT/'data/processed/feature_study_v1/qualityscreened_rt_development.csv'
    raw=pd.read_csv(source,keep_default_na=False)
    master=pd.read_csv(ROOT/'data/processed/unified/measurement_records.csv',keep_default_na=False)
    d=enrich(raw)
    cf=pd.DataFrame([charge_features(json.loads(r.stoichiometry_json)) for r in d.itertuples()])
    d=pd.concat([d.reset_index(drop=True),cf],axis=1)
    evidence=provenance_features(d[['record_id','composition_id','doi_normalized']],master[['record_id','composition_id','doi_normalized','lowest_extrapolation_temperature_K']])
    evidence.to_csv(OUT/'source_evidence_links.csv',index=False)
    d=d.merge(evidence,on='record_id',validate='one_to_one')
    d['T_known']=pd.to_numeric(d.measurement_temperature_K,errors='coerce').notna().astype(float)
    d['T_offset']=pd.to_numeric(d.measurement_temperature_K,errors='coerce').fillna(298.15)-298.15
    elements=[c for c in d if c.startswith('fraction_')]
    for j in range(7):d[f'noise_{j}']=np.random.default_rng(19000+j).normal(size=len(d))
    numeric=elements+['p_Ridge','p_RF','p_XGBoost','p_median','p_std','nearest_L1','unseen_element_fraction','pred_minus_train_median','T_known','T_offset']
    categories=['dataset','chemistry_class']
    protocol={'status':'exploratory_candidates_chosen_after_examining_severe_errors; not preregistered_confirmation',
       'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
       'seeds':[17,42,2026],'outer_folds':5,'inner_folds':3,'threshold_dex':1,
       'charge_candidates':CHARGE,'provenance_candidates':REGIME,'charge_assignments':VALENCES,
       'controls':numeric+categories,'models':'fixed prior RF/Ridge/XGBoost; inner group-OOF error targets',
       'regressor':'HistGB absolute_error, 80 iterations, depth3, leaves7, leaf25, l2=10, no tuning',
       'classifier':'scaled LogisticRegression C=1 balanced, 2000 max iterations; scores not calibrated probabilities',
       'modes':['controls','charge','provenance','both','noise7'],
       'provenance_scope':'additional cross-source measurement evidence available at forecast time, not structure-only prediction',
       'interpretation':'formal charge assignment/heterovalent mixing and extrapolation leverage are established concepts; no originality claim'}
    if followup:
        protocol['status']='posthoc followup to selected provenance signal; same-dimension noise3 control; not new independent data'
        protocol['modes'].append('noise3')
    pp=OUT/'protocol.json'
    if pp.exists() and json.loads(pp.read_text())!=protocol:raise ValueError('Protocol differs')
    if not pp.exists():pp.write_text(json.dumps(protocol,indent=2))
    d[['record_id','composition_id','leakage_group_id']+CHARGE+REGIME].to_csv(OUT/'candidate_features.csv',index=False)
    prior=ROOT/'experiments/feature_study_v1'
    memberships=pd.read_csv(prior/'fold_membership.csv')
    outerp=pd.read_csv(prior/'OOF_predictions.csv')
    memberships=memberships[memberships.panel.eq('qualityscreened_RT_composition')]
    outerp=outerp[outerp.panel.eq('qualityscreened_RT_composition') & outerp.model.isin(BASEMODELS)]
    base_protocol=json.loads((prior/'protocol.json').read_text())
    modes={'controls':numeric,'charge':numeric+CHARGE,'provenance':numeric+REGIME,
           'both':numeric+CHARGE+REGIME,'noise7':numeric+[f'noise_{j}' for j in range(7)]}
    if followup:modes['noise3']=numeric+[f'noise_{j}' for j in range(3)]
    outputs=[];inner_records=[];start=time.monotonic()
    with threadpool_limits(limits=1):
      for seed in protocol['seeds']:
       for fold in range(5):
        stem=f'seed{seed}_fold{fold}'
        complete=OUT/(stem+'_complete.json')
        if complete.exists():
            outputs.extend(pd.read_csv(OUT/(stem+'_outer_predictions.csv')).to_dict('records'));continue
        member=memberships[memberships.seed.eq(seed)&memberships.fold.eq(fold)]
        tr=np.flatnonzero(d.record_id.isin(member.loc[member.role.eq('train'),'record_id']))
        te=np.flatnonzero(d.record_id.isin(member.loc[member.role.eq('test'),'record_id']))
        assert_split(d,tr,te)
        training=d.iloc[tr].reset_index(drop=True);y=training.log10_sigma_S_cm.to_numpy(float)
        splitter=GroupKFold(n_splits=3,shuffle=True,random_state=seed+100+fold)
        parts=[];audit=[]
        for inner,(it,iv) in enumerate(splitter.split(training,groups=training.leakage_group_id)):
            assert_split(training,it,iv);pred=[]
            for name in BASEMODELS:
                model=Pipeline([('transform',preprocess(elements,[],[])),('regressor',estimator(name,seed+1000+fold*3+inner,False,base_protocol))])
                model.fit(training.iloc[it],y[it]);pred.append(model.predict(training.iloc[iv]))
            pred=np.column_stack(pred)
            f=control_features(training,it,iv,pred,elements)
            errors=pred-y[iv,None]
            f['inner_residual_target']=y[iv]-np.median(pred,axis=1)
            f['inner_shared_failure_target']=((errors.min(axis=1)>1)|(errors.max(axis=1)<-1)).astype(int)
            f['inner_fold']=inner
            parts.append(f)
            for role,inds in [('inner_train',it),('inner_validation',iv)]:
                audit.extend({'record_id':training.iloc[i].record_id,'inner_fold':inner,'role':role} for i in inds)
        trainf=pd.concat(parts,ignore_index=True)
        if followup:
            cachecols=['record_id','composition_id','doi_normalized','leakage_group_id','inner_fold',
                       'inner_residual_target','inner_shared_failure_target']+numeric+categories+CHARGE+REGIME+[f'noise_{j}' for j in range(7)]
            trainf[list(dict.fromkeys(cachecols))].to_csv(OUT/(stem+'_meta_training_features.csv'),index=False)
        cache=trainf[['record_id','composition_id','doi_normalized','leakage_group_id','inner_fold','inner_residual_target','inner_shared_failure_target','p_median','p_std']]
        cache.to_csv(OUT/(stem+'_inner_targets.csv'),index=False)
        pd.DataFrame(audit).to_csv(OUT/(stem+'_inner_membership.csv'),index=False)
        q=outerp[outerp.seed.eq(seed)&outerp.fold.eq(fold)].pivot(index='record_id',columns='model',values='predicted')
        pred=q.loc[d.iloc[te].record_id,BASEMODELS].to_numpy()
        testf=control_features(d,tr,te,pred,elements)
        if followup:
            cachecols=['record_id','composition_id','doi_normalized','leakage_group_id']+numeric+categories+CHARGE+REGIME+[f'noise_{j}' for j in range(7)]
            testf[list(dict.fromkeys(cachecols))].to_csv(OUT/(stem+'_meta_test_features.csv'),index=False)
        true=d.iloc[te].log10_sigma_S_cm.to_numpy(float)
        errors=pred-true[:,None];bad=((errors.min(axis=1)>1)|(errors.max(axis=1)<-1)).astype(int)
        local=[]
        for mode,cols in modes.items():
            reg=Pipeline([('transform',preprocess(cols,categories,[])),('regressor',HistGradientBoostingRegressor(
                 loss='absolute_error',max_iter=80,max_depth=3,max_leaf_nodes=7,min_samples_leaf=25,l2_regularization=10,
                 learning_rate=.05,early_stopping=False,random_state=seed+fold))])
            reg.fit(trainf,trainf.inner_residual_target);corr=reg.predict(testf)
            clf=Pipeline([('transform',preprocess(cols,categories,[])),('classifier',LogisticRegression(C=1,class_weight='balanced',max_iter=2000))])
            clf.fit(trainf,trainf.inner_shared_failure_target);scores=clf.predict_proba(testf)[:,1]
            for j,i in enumerate(te):
                local.append({'seed':seed,'fold':fold,'mode':mode,'record_id':d.iloc[i].record_id,
                    'leakage_group_id':d.iloc[i].leakage_group_id,'observed':true[j],'ensemble_prediction':np.median(pred[j]),
                    'corrected_prediction':np.median(pred[j])+corr[j],'predicted_residual':corr[j],
                    'true_shared_failure':int(bad[j]),'failure_score':scores[j]})
        pd.DataFrame(local).to_csv(OUT/(stem+'_outer_predictions.csv'),index=False)
        complete.write_text(json.dumps({'train_records':len(tr),'test_records':len(te),'inner_OOF_records':len(trainf)}))
        outputs.extend(local);print(stem,'completed',flush=True)
    o=pd.DataFrame(outputs);o.to_csv(OUT/'outer_predictions.csv',index=False)
    pivot=o.pivot(index=['seed','record_id','leakage_group_id','observed'],columns='mode',values='corrected_prediction').reset_index()
    rows=[]
    for mode in [k for k in modes if k!='controls']:
        gain=abs(pivot.observed-pivot.controls)-abs(pivot.observed-pivot[mode])
        grouped=pivot.assign(gain=gain).groupby('leakage_group_id').gain.mean().to_numpy()
        rng=np.random.default_rng(301106);boot=grouped[rng.integers(0,len(grouped),size=(5000,len(grouped)))].mean(axis=1)
        q=o[o['mode'].eq(mode)];base=o[o['mode'].eq('controls')]
        auc=float(np.mean([roc_auc_score(x.true_shared_failure,x.failure_score) for _,x in q.groupby('seed')]))
        baseauc=float(np.mean([roc_auc_score(x.true_shared_failure,x.failure_score) for _,x in base.groupby('seed')]))
        rows.append({'mode':mode,'group_gain_dex':grouped.mean(),'row_gain_dex':gain.mean(),
             'conditional_lo95':float(np.quantile(boot,.025)),'conditional_hi95':float(np.quantile(boot,.975)),
             'failure_AUROC':auc,'control_AUROC':baseauc,'AUROC_gain':auc-baseauc})
    pd.DataFrame(rows).to_csv(OUT/'metrics.csv',index=False)
    (OUT/'run_summary.json').write_text(json.dumps({'completed':True,'wall_seconds':time.monotonic()-start,
         'records':len(d),'groups':d.leakage_group_id.nunique(),'nested_base_fits':135,'meta_fits':15*len(modes)*2,
         'external_confirmation':False,'no_new_law_confirmed':True},indent=2))
    print(pd.DataFrame(rows).to_string(index=False))

if __name__=='__main__':run()
