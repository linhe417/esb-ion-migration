"""Robustness of the one nominal positive from the cleaned composition screen (halogen atomic fraction).

Post hoc check, decided after seeing the clean rerun: three shuffled group splits, RF and XGBoost,
same cleaned 1306-record panel and controls as factor_mining v2. Also a leave-halides-out view
and a representation control (the four halogen fractions are already model inputs).
"""
import json
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ.setdefault(k,'1')
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.ensemble import RandomForestRegressor
from .common import ROOT
from .factor_mining import build_factors,CAT,CONTROLS
from .unify_datasets import ELEMENTS
from .run_feature_benchmarks import load_xgboost

OUT=ROOT/'experiments/factor_mining_v2_clean/halogen_robustness'
SEEDS=[17,42,2026]


def model(kind,numeric,seed):
    t=ColumnTransformer([('n',make_pipeline(SimpleImputer(strategy='median'),StandardScaler()),numeric),
        ('c',OneHotEncoder(handle_unknown='ignore',sparse_output=False),CAT)],sparse_threshold=0)
    if kind=='RF':r=RandomForestRegressor(n_estimators=64,min_samples_leaf=5,max_features=1.,random_state=seed,n_jobs=1)
    else:r=load_xgboost()(n_estimators=300,max_depth=4,learning_rate=.05,subsample=.8,colsample_bytree=.8,
        random_state=seed,n_jobs=1,verbosity=0)
    return make_pipeline(t,r)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    d=pd.read_csv(ROOT/'data/processed/unified/reported_rt_candidates.csv',keep_default_na=False)
    flags=pd.read_csv(ROOT/'data/processed/label_audit_v2/record_flags.csv',keep_default_na=False)
    d=d[~d.record_id.isin(set(flags.record_id[flags.tier.eq('suspect')]))].reset_index(drop=True)
    d=d.merge(build_factors(d),on='record_id',validate='one_to_one',suffixes=('','_f'))
    d['T_is_known']=d.measurement_temperature_K.ne('').astype(float)
    d['T_offset_K']=pd.to_numeric(d.measurement_temperature_K,errors='coerce').fillna(298.15)-298.15
    y=d.log10_sigma_S_cm.astype(float).to_numpy();groups=d.leakage_group_id.to_numpy()
    elements=['fraction_'+e for e in sorted(ELEMENTS)]
    base=CONTROLS+elements
    rows=[]
    for seed in SEEDS:
        for fold,(tr,te) in enumerate(GroupKFold(n_splits=5,shuffle=True,random_state=seed).split(d,groups=groups)):
            assert not set(d.composition_key[tr])&set(d.composition_key[te])
            for kind in ['RF','XGBoost']:
                pred={}
                for mode,cols in [('base',base),('halogen',base+['halogen_atomic_fraction']),('noise',base+['negative_control_noise'])]:
                    m=model(kind,cols,seed+fold);m.fit(d.iloc[tr],y[tr]);pred[mode]=m.predict(d.iloc[te])
                for k,i in enumerate(te):
                    rows.append({'seed':seed,'fold':fold,'model':kind,'record_id':d.record_id[i],'group':groups[i],
                        'chemistry_class':d.chemistry_class[i],'observed':y[i],**{'pred_'+m:pred[m][k] for m in pred}})
        print('seed',seed,'done',flush=True)
    p=pd.DataFrame(rows);p.to_csv(OUT/'predictions.csv',index=False)
    out=[]
    for (kind,seed),g in p.groupby(['model','seed']):
        for mode in ['halogen','noise']:
            gain=abs(g.observed-g.pred_base)-abs(g.observed-g['pred_'+mode])
            v=gain.groupby(g.group).mean().to_numpy()
            bs=v[np.random.default_rng(seed).integers(0,len(v),size=(5000,len(v)))].mean(1)
            nonhal=g.chemistry_class.ne('halide (no O/S)')
            out.append({'model':kind,'seed':seed,'mode':mode,'group_gain':v.mean(),'lo95':np.quantile(bs,.025),
                'widened_lo_10':np.quantile(bs,.0025),'gain_halides_mean':gain[~nonhal].mean(),'gain_non_halides_mean':gain[nonhal].mean()})
    r=pd.DataFrame(out);r.to_csv(OUT/'metrics.csv',index=False)
    print(r.round(4).to_string(index=False))
    (OUT/'summary.json').write_text(json.dumps({'records':len(d),'groups':int(pd.Series(groups).nunique()),
        'halogen_positive_widened_all_6':bool((r[r['mode'].eq('halogen')].widened_lo_10>0).all()),
        'note':'post hoc robustness; halogen fraction is a deterministic sum of four input fractions'},indent=2))


if __name__=='__main__':main()
