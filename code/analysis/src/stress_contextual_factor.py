"""Post-screen falsification of the selected shape-deviation candidate.

Not independent confirmation: primary discovery outcomes were already inspected.
"""
import json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from . import shared_failures as sf
from .contextual_failure_factors import OUT,FACTORS,contextual_features
from .unify_datasets import ELEMENTS

def run():
    factor='chemical_reference_log_shape_shift'
    destination=OUT/'selected_factor_chemistry_stress';destination.mkdir(exist_ok=True)
    d,_=sf.prepare_data();d=d[d.has_valid_cell].reset_index(drop=True)
    tests=[];desc=[]
    for family,slug in [('oxide / oxyanion','oxide'),('sulfide / thioanion','sulfide')]:
        te=np.flatnonzero(d.chemistry_class.eq(family));groups=set(d.iloc[te].leakage_group_id)
        tr=np.flatnonzero(~d.leakage_group_id.isin(groups))
        tests.append((slug,tr,te));desc.append({'family':family,'train':len(tr),'test':len(te),'test_groups':int(d.iloc[te].leakage_group_id.nunique())})
    protocol={'date':'2026-11-06','candidate':factor,'reason':'Only weak positive single-factor screen; multiplicity-widened interval includes0',
              'timing':'Fixed after inspecting primary screen and before family stress outcomes; exploratory falsification only',
              'seed':17,'minimum_family_records':40,'families':desc,'models':'Same fixed four composition-only models and nested residual forecaster',
              'negative_control':'One Gaussian factor to match one selected factor','source_group_purge':True}
    p=destination/'protocol.json'
    if p.exists():
        if json.loads(p.read_text())!=protocol:raise RuntimeError('Protocol changed')
    else:p.write_text(json.dumps(protocol,indent=2))
    previous=sf.OUT;sf.OUT=destination/'base_experiment';sf.OUT.mkdir(exist_ok=True)
    try:
        with threadpool_limits(limits=1):
            for slug,tr,te in tests:sf.run_panel(d,'selected_shape_leave_'+slug+'_out',17,['fraction_'+e for e in sorted(ELEMENTS)],custom_splits=[(tr,te)])
    finally:sf.OUT=previous
    data=d.set_index('record_id')
    geometry=pd.read_csv(OUT/'lattice_geometry_audit.csv',index_col='record_id')
    noise=pd.Series(np.random.default_rng(61617).normal(size=len(data)),index=data.index,name='stress_noise')
    outputs=[];traces=[]
    with threadpool_limits(limits=1):
        for slug,_,_ in tests:
            stem=f'selected_shape_leave_{slug}_out_seed17_fold0';base=destination/'base_experiment/folds'
            s=pd.read_csv(base/f'{stem}_membership.csv')
            train=pd.read_csv(base/f'{stem}_inner_targets.csv').set_index('record_id')
            test=pd.read_csv(base/f'{stem}_meta.csv');test=test[test['mode'].eq('controls_physical')].set_index('record_id')
            train_ids=s[s.role.eq('outer_train')].record_id.tolist();test_ids=test.index.tolist()
            parts=[]
            for inner in range(3):
                ref=s[s.role.eq('outer_train')&s.inner_validation_fold.ne(inner)].record_id.tolist()
                query=s[s.role.eq('outer_train')&s.inner_validation_fold.eq(inner)].record_id.tolist()
                parts.append(contextual_features(data,geometry,ref,query))
            nt=pd.concat(parts).loc[train.index]
            nx=contextual_features(data,geometry,train_ids,test_ids)
            mt=data.loc[test.index].copy()
            predictions=pd.read_csv(base/f'{stem}_predictions.csv').pivot(index='record_id',columns='model',values='predicted').loc[test.index]
            for model in predictions:mt['p_'+model]=predictions[model]
            mt['p_median']=predictions.median(axis=1);mt['p_std']=predictions.std(axis=1,ddof=0)
            mt['nearest_composition_L1']=test.nearest_composition_L1
            columns=['fraction_'+e for e in sorted(ELEMENTS)]
            unseen=~np.any(data.loc[train_ids,columns].to_numpy(float)>0,axis=0)
            mt['unseen_element_atomic_fraction']=data.loc[test_ids,columns].to_numpy(float)[:,unseen].sum(axis=1)
            mt['pred_relative_to_train_median']=mt.p_median-np.median(data.loc[train_ids].log10_sigma_S_cm.to_numpy(float))
            tr=train.join(nt[[factor,'has_new_lattice_shape']]).join(noise)
            te=mt.join(nx[[factor,'has_new_lattice_shape']]).join(noise)
            for stage,t in [('inner',nt),('outer',nx)]:
                z=t.reset_index();z['family']=slug;z['stage']=stage;traces.append(z)
            baseline=sf.META_NUM+sf.PHYSICAL+['has_new_lattice_shape']
            for mode,c in [('baseline',baseline),('selected_shape',baseline+[factor]),('random',baseline+['stress_noise'])]:
                model=sf.meta_regressor(c,17);model.fit(tr,train.inner_OOF_residual_target)
                correction=model.predict(te)
                for j,rid in enumerate(test.index):outputs.append({'family':slug,'record_id':rid,'leakage_group_id':test.at[rid,'leakage_group_id'],
                    'mode':mode,'observed':test.at[rid,'observed'],'prediction':test.at[rid,'base_ensemble_prediction']+correction[j]})
    o=pd.DataFrame(outputs);o.to_csv(destination/'outer_predictions.csv',index=False)
    pd.concat(traces,ignore_index=True).to_csv(destination/'factor_values.csv',index=False)
    p=o.pivot(index=['family','record_id','leakage_group_id','observed'],columns='mode',values='prediction').reset_index();results=[]
    for family,g in p.groupby('family'):
        for mode in ['selected_shape','random']:
            gain=abs(g.observed-g.baseline)-abs(g.observed-g[mode]);a=g.assign(gain=gain).groupby('leakage_group_id').gain.mean().to_numpy()
            rng=np.random.default_rng(61106);b=a[rng.integers(0,len(a),size=(10000,len(a)))].mean(axis=1)
            results.append({'family':family,'mode':mode,'records':len(g),'groups':len(a),'row_gain_dex':gain.mean(),
                            'group_gain_dex':a.mean(),'lo95':np.quantile(b,.025),'hi95':np.quantile(b,.975)})
    r=pd.DataFrame(results);r.to_csv(destination/'metrics.csv',index=False);print(r.to_string(index=False))

if __name__=='__main__':run()
