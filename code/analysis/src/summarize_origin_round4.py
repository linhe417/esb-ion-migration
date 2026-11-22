"""Independent source-vector checks and all-seed shared-error certificates."""
import hashlib
import json
import numpy as np
import pandas as pd
from .common import ROOT
from .origin_invariance_round4 import read_ordered,center_rdf,common_error_certificate


def main():
    out=ROOT/'experiments/origin_invariance_round4'
    raw=ROOT/'data/raw/usmnet_2026'
    reproductions=[]
    for path in sorted((raw/'RDF_references').glob('*.txt')):
        name=path.stem
        ref=np.array([float(x) for x in path.read_text().splitlines()[1].split()[1:]])
        computed=center_rdf(read_ordered(raw/'origin_cifs'/(name+'.cif')))
        reproductions.append({'name':name,'relative_L2':float(np.linalg.norm(computed-ref)/np.linalg.norm(ref)),
            'max_absolute_difference':float(np.max(abs(computed-ref)))})
    rep=pd.DataFrame(reproductions);rep.to_csv(out/'all_test_native_reproduction.csv',index=False)
    p=pd.read_csv(out/'origin_predictions.csv')
    accuracy=p.assign(absolute_error=abs(p.prediction-p.observed))
    native=accuracy[accuracy['shift'].eq(0)].groupby(['representation','model']).absolute_error.mean().rename('native_origin_MAE_dex')
    all_origins=accuracy.groupby(['representation','model']).absolute_error.mean().rename('mean_origin_MAE_dex')
    pd.concat([native,all_origins],axis=1).to_csv(out/'label_conditional_accuracy.csv')
    certificates=[]
    for (representation,name),g in p.groupby(['representation','name']):
        for subset,shifts in [('all8',list(range(8))),('exclude_native',list(range(1,8))),('two_generic_shifts',[6,7])]:
            q=g[g['shift'].isin(shifts)].pivot(index='shift',columns=['model','seed'],values='prediction')
            bound,a,b=common_error_certificate(q.to_numpy())
            certificates.append({'representation':representation,'name':name,'origin_subset':subset,
                'nine_fit_shared_signed_error_lower_bound_dex':bound,'origin_A':int(q.index[a]),'origin_B':int(q.index[b])})
    cert=pd.DataFrame(certificates);cert.to_csv(out/'all_seed_common_error_certificates.csv',index=False)
    x=cert[(cert.representation=='composition_center_RDF') & (cert.origin_subset=='all8')].copy()
    x=x.sort_values('nine_fit_shared_signed_error_lower_bound_dex',ascending=False)
    x.to_csv(out/'nine_model_certificates.csv',index=False)
    summary={'status':'strong internal methodological candidate; novelty and full published-model transfer unconfirmed',
        'test_structures':len(x),'equivalent_origins':8,'algorithms':3,'training_seeds':3,
        'seeds_are_not_independent_experiments':True,
        'all_nine_fits_certified_common_signed_error_over_1dex':int(x.nine_fit_shared_signed_error_lower_bound_dex.gt(1).sum()),
        'maximum_nine_fit_certificate_dex':float(x.nine_fit_shared_signed_error_lower_bound_dex.max()),
        'certificate_scope':'for positive bounds and any invariant true scalar target, at least one of the two certified origins has all fits wrong in the same direction by at least the bound; zero denotes no certificate; does not identify which origin without a label',
        'native_reference_vectors':len(rep),'maximum_relative_reference_difference':float(rep.relative_L2.max()),
        'reference_numerical_note':'three initial references agree to ~1e-16; other small differences compatible with histogram bin-boundary rounding; all relative differences <0.01',
        'labels_used_to_compute_certificate':False,'published_USMNet_model_evaluated':False,
        'independent_external_confirmation':False,'new_ion_transport_law':False,
        'source_of_noninvariant_component':'USMNet public mrdf implementation at pinned commit',
        'available_native_model_limit':'original model inference not run; required encoder stored as a 286948040-byte Git LFS object and TensorFlow2.13 runtime unavailable',
        'canonicalization_limit':'public extracted-feature script does not canonicalize origin; full unpublished/preparatory conventions not established',
        'predictions_sha256':hashlib.sha256((out/'origin_predictions.csv').read_bytes()).hexdigest()}
    (out/'all_seed_summary.json').write_text(json.dumps(summary,indent=2))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    name='Li6PS5Br0.5Cl0.5_n'
    example=p[(p['name']==name)&p.representation.eq('composition_center_RDF')]
    fig,axes=plt.subplots(1,3,figsize=(14,4),constrained_layout=True)
    colors={'RF':'#007F86','Ridge':'#AA3974','XGBoost':'#D1801C'}
    for model,q in example.groupby('model'):
        group=q.groupby('shift').prediction
        mean=group.mean();low=group.min();high=group.max()
        axes[0].plot(mean.index,mean.values,'o-',label=model,color=colors[model])
        axes[0].fill_between(mean.index,low.values,high.values,alpha=.15,color=colors[model])
    axes[0].set(xlabel='Equivalent coordinate origin',ylabel='Predicted log10 conductivity [S/cm]',
        title='Same Li6PS5Br0.5Cl0.5 crystal')
    axes[0].legend(frameon=False,fontsize=8)
    axes[1].hist(x.nine_fit_shared_signed_error_lower_bound_dex,bins=np.linspace(0,2,17),color='#007F86',edgecolor='white')
    axes[1].axvline(1,color='#AA3974',ls='--',lw=1.5)
    axes[1].set(xlabel='Certified shared-error lower bound [dex]',ylabel='Test structures',title='All three algorithms and three seeds')
    axes[1].text(.98,.95,f'{int(x.nine_fit_shared_signed_error_lower_bound_dex.gt(1).sum())} / {len(x)} exceed 1 dex',ha='right',va='top',transform=axes[1].transAxes,fontsize=10)
    spans=pd.read_csv(out/'origin_error_bounds.csv')
    native=spans[spans.representation.eq('composition_center_RDF')]
    arrays=[native.loc[native.model.eq(m),'range_dex'] for m in ['RF','Ridge','XGBoost']]
    axes[2].boxplot(arrays,tick_labels=['RF','Ridge','XGBoost'],showfliers=False)
    axes[2].axhline(0,color='#007F86',lw=2,label='Invariant controls: zero spread')
    axes[2].set(ylabel='Prediction range across origins [dex]',title='Origin sensitivity')
    axes[2].legend(frameon=False,fontsize=8)
    fig.suptitle('Newly trained baselines; original USMNet network not evaluated',fontsize=12)
    for ax in axes:ax.spines[['top','right']].set_visible(False)
    fig.savefig(out/'origin_invariance_diagnostics.png',dpi=180)
    plt.close(fig)
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
