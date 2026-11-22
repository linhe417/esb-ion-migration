"""Exploratory first test; specifications fixed before reading its results."""
import json
from itertools import combinations
import numpy as np
import pandas as pd
from common import ROOT, OUT

SEED=20261105

def bootstrap(values, statistic=np.median, n=5000):
    values=np.asarray(values,dtype=float)
    if len(values)<2: return [None,None]
    rng=np.random.default_rng(SEED)
    return np.quantile(statistic(rng.choice(values,(n,len(values)),replace=True),axis=1),[.025,.975]).tolist()

def main():
    df=pd.read_csv(OUT/'cleaned_dataset.csv')
    df=df[df.eligible_exact_label].copy()
    pairs=[]; groups=[]
    for (comp,sg),g in df.groupby(['composition_key','Space group #']):
        if len(g)<2: continue
        gid=f'{comp}/sg{sg}'; y=g.log10_sigma.to_numpy()
        loo=[abs(y[i]-np.median(np.delete(y,i))) for i in range(len(y))]
        groups.append({'group':gid,'n':len(g),'formula':g['Reduced Composition'].iloc[0],
            'range_dex':np.ptp(y),'resub_mad':np.abs(y-np.median(y)).mean(),'loo_mad':np.mean(loo)})
        for (_,a),(_,b) in combinations(g.iterrows(),2):
            lattice_cols=['a','b','c','alpha','beta','gamma']
            x=a[lattice_cols].to_numpy(float); z=b[lattice_cols].to_numpy(float)
            rel=np.max(np.abs(x-z)/((np.abs(x)+np.abs(z))/2))
            da=set(str(a.doi_key).split(';')); db=set(str(b.doi_key).split(';'))
            cross=bool(a.doi_key and b.doi_key and str(a.doi_key)!='nan' and str(b.doi_key)!='nan' and not da&db)
            sameicsd=pd.notna(a['ICSD ID']) and a['ICSD ID']==b['ICSD ID']
            pairs.append({'group':gid,'formula':a['Reduced Composition'],'id_a':a.ID,'id_b':b.ID,
                'doi_a':a.doi_key,'doi_b':b.doi_key,'chemical_family':a.chemical_family,
                'abs_delta_dex':abs(a.log10_sigma-b.log10_sigma),'max_relative_lattice_delta':rel,
                'abs_delta_total_dex':abs(np.log10(a['IC (Total)'])-np.log10(b['IC (Total)'])) if pd.notna(a['IC (Total)']) and pd.notna(b['IC (Total)']) else np.nan,
                'abs_delta_bulk_dex':abs(np.log10(a['IC (Bulk)'])-np.log10(b['IC (Bulk)'])) if pd.notna(a['IC (Bulk)']) and pd.notna(b['IC (Bulk)']) else np.nan,
                'cross_publication':cross,'same_icsd':sameicsd,
                'strict_quality':not (a.close_match_flag or b.close_match_flag or a.curation_warning or b.curation_warning),
                'both_explicit_total':pd.notna(a['IC (Total)']) and pd.notna(b['IC (Total)']),
                'both_explicit_bulk':pd.notna(a['IC (Bulk)']) and pd.notna(b['IC (Bulk)'])})
    p=pd.DataFrame(pairs); g=pd.DataFrame(groups)
    p.to_csv(OUT/'matched_pairs.csv',index=False); g.to_csv(OUT/'dispersion_estimators.csv',index=False)
    results={}
    selectors={'all_comp_sg':np.ones(len(p),dtype=bool),
        'cross_doi_lattice_1pct':p.cross_publication & p.max_relative_lattice_delta.le(.01),
        'cross_doi_lattice_1pct_strict':p.cross_publication & p.max_relative_lattice_delta.le(.01) & p.strict_quality,
        'same_icsd_cross_doi':p.cross_publication & p.same_icsd,
        'explicit_total_cross_doi':p.cross_publication & p.both_explicit_total,
        'explicit_bulk_cross_doi':p.cross_publication & p.both_explicit_bulk}
    for name,mask in selectors.items():
        s=p[mask]
        measure={'explicit_total_cross_doi':'abs_delta_total_dex','explicit_bulk_cross_doi':'abs_delta_bulk_dex'}.get(name,'abs_delta_dex')
        means=s.groupby('group')[measure].median()
        results[name]={'n_pairs':len(s),'n_groups':len(means),
            'median_group_median_abs_delta_dex':float(means.median()) if len(means) else None,
            'group_bootstrap_95ci':bootstrap(means),
            'fraction_groups_median_delta_gt_1dex':float(means.gt(1).mean()) if len(means) else None}
    results['dispersion_estimators']={'n_groups':len(g),'n_records':int(g.n.sum()),
        'record_weighted_resub_mad':float(np.average(g.resub_mad,weights=g.n)),
        'record_weighted_loo_mad':float(np.average(g.loo_mad,weights=g.n)),
        'equal_group_resub_mad':float(g.resub_mad.mean()),'equal_group_loo_mad':float(g.loo_mad.mean()),
        'group_mean_loo_minus_resub':float((g.loo_mad-g.resub_mad).mean()),
        'bootstrap_mean_difference_95ci':bootstrap(g.loo_mad-g.resub_mad,np.mean)}
    # Sensitivity: remove the group with largest observed range, no hypothesis switching.
    # Remove the largest statistic within the strict subset, ensuring the sensitivity
    # actually changes the tested data rather than removing an already-excluded group.
    strict_stats=p[selectors['cross_doi_lattice_1pct_strict']].groupby('group').abs_delta_dex.median()
    largest=strict_stats.idxmax()
    sub=p[selectors['cross_doi_lattice_1pct_strict'] & p.group.ne(largest)]
    results['remove_largest_strict_group']={'removed_group':largest,'remaining_groups':sub.group.nunique(),
        'median_group_delta':float(sub.groupby('group').abs_delta_dex.median().median())}
    config={'seed':SEED,'bootstrap_replicates':5000,'lattice_threshold':.01,'scale':'log10(S/cm)',
        'pair_grouping':'normalized exact composition + space group','status':'exploratory; no preregistration; descriptive CIs',
        'limitations':['No per-record temperature, synthesis or microstructure controls.',
                      'Same composition/space group/lattice does not establish same atomic structure.',
                      'Groups may share publications; composition-group bootstrap is conditional and may understate uncertainty.',
                      'Resubstitution and LOO are different estimands; neither establishes a universal Bayes-error floor.']}
    (ROOT/'experiments/first_test.json').write_text(json.dumps({'config':config,'results':results},indent=2))
    print(json.dumps(results,indent=2))
if __name__=='__main__': main()
