"""Explicitly logged extensions: paired cell ablation and chemistry holdouts."""
import json
import numpy as np
from threadpoolctl import threadpool_limits
from .shared_failures import prepare_data,run_panel,OUT,SEEDS,MODELS
from .unify_datasets import ELEMENTS

def save_protocol(path,config):
    if path.exists():
        if json.loads(path.read_text())!=config:raise RuntimeError('Extension protocol changed: use a new version')
    else:path.write_text(json.dumps(config,indent=2))

def run_extensions():
    d,_=prepare_data();d=d.reset_index(drop=True)
    q=d[d.has_valid_cell].reset_index(drop=True)
    config={'purpose':'Complete planned SF4 matched-input comparison; this is not comparison of full1393 to501 training sets','panel':'composition_matched_cell','same_records_as':'composition_cell','models':MODELS,'seeds':SEEDS,'same_outer_and_inner_folds':True,'input_record_count':501,'hyperparameter_search':'none','timing':'saved before fitting matched ablation; initial main/cell metrics already inspected'}
    save_protocol(OUT/'matched_cell_ablation_protocol.json',config)
    items=[('oxide / oxyanion','oxide'),('sulfide / thioanion','sulfide'),('halide (no O/S)','halide')]
    splits=[];details=[]
    for family,slug in items:
        te=np.flatnonzero(d.chemistry_class.eq(family));groups=set(d.iloc[te].leakage_group_id)
        tr=np.flatnonzero(~d.leakage_group_id.isin(groups))
        if len(tr)<=50 or d.iloc[tr].leakage_group_id.nunique()<3:raise RuntimeError('Insufficient training support')
        splits.append((slug,tr,te));details.append({'family':family,'train_records':len(tr),'test_records':len(te),'train_groups':d.iloc[tr].leakage_group_id.nunique()})
    config={'purpose':'Secondary leave-chemistry-out stress test; not pristine external confirmation','seed':17,'families':details,'selection':'Three coarse chemistry classes with at least50 records; no outcome-based family selection','models':MODELS,'residual_training':'same nested inner grouped cross-fitting as primary study','timing':'saved before stress-test fitting; primary grouped-CV results already inspected'}
    save_protocol(OUT/'leave_chemistry_out_protocol.json',config)
    elements=['fraction_'+e for e in sorted(ELEMENTS)]
    with threadpool_limits(limits=1):
        for seed in SEEDS:run_panel(q,'composition_matched_cell',seed,elements)
        for slug,tr,te in splits:run_panel(d,'composition_leave_'+slug+'_out',17,elements,custom_splits=[(tr,te)])

if __name__=='__main__':run_extensions()
