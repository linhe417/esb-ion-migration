"""Second-stage source audit, frozen case follow-up, and exploratory discrepancy test.

Original labels are never corrected automatically. A public-source annotation registry
separates observed facts from proposed explanations and unresolved sample identities.
"""
import json,re,shlex,sys,zipfile,logging
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact
from common import ROOT,RAW,OUT,composition_key
from audit_data import doi_key

SEED=20261105
PRIMARY=RAW/'primary_sources'
CASE_IDS=[('Li4SnSe4',['2uv','mn3']),('LiTi2(PO4)3',['qea','yp3']),
 ('Li1.2Cr0.2Ti1.8(PO4)3',['f4x','pwy']),('Li1.3In0.3Hf1.7(PO4)3',['ppz','9l3']),
 ('Li5La3Ta2O12',['gz8','8k7'])]

def safe_key(s):
    try:return composition_key(s)
    except (ValueError,IndexError):return None

def extract_pdfs():
    vendor=ROOT/'experiments/vendor'
    if vendor.exists():sys.path.insert(0,str(vendor))
    try:from pypdf import PdfReader
    except ImportError:
        return {'status':'PDF text extraction unavailable: install requirements-review.txt','files':[]}
    logging.getLogger('pypdf').setLevel(logging.ERROR)
    target=OUT/'primary_sources';target.mkdir(exist_ok=True)
    rows=[]
    for p in sorted(PRIMARY.glob('*.pdf')):
        reader=PdfReader(p);text='\n'.join(f'\n=== PDF PAGE {i+1} ===\n'+(page.extract_text() or '') for i,page in enumerate(reader.pages))
        output=target/(p.stem+'.txt');output.write_text(text)
        rows.append({'input':str(p.relative_to(ROOT)),'output':str(output.relative_to(ROOT)),'pages':len(reader.pages),'characters':len(text)})
    return {'status':'extracted; tables and figures still require visual/manual verification','files':rows}

def numeric(value):
    return float(re.sub(r'\([^)]*\)','',value))

def cif_atom_rows(text):
    """Restricted atom-loop reader for the two public original source CIF formats."""
    lines=text.splitlines(); i=0
    while i<len(lines):
        if lines[i].strip()!='loop_':i+=1;continue
        i+=1;headers=[]
        while i<len(lines) and lines[i].strip().startswith('_'):
            headers.append(lines[i].strip());i+=1
        if '_atom_site_occupancy' not in headers:continue
        vals=[]
        while i<len(lines) and lines[i].strip() and not lines[i].strip().startswith(('loop_','_','data_',';')):
            vals.extend(shlex.split(lines[i],comments=True));i+=1
        if len(vals)%len(headers):raise ValueError('Unrecognized source atom loop')
        return [dict(zip(headers,vals[k:k+len(headers)])) for k in range(0,len(vals),len(headers))]
    raise ValueError('No atom loop')

def cell_lengths(text):
    return [numeric(re.search(r'^_cell_length_'+axis+r'\s+(\S+)',text,re.M).group(1)) for axis in 'abc']

def bootstrap_doi_difference(data,n=5000):
    # Resample publications, keeping all matched composition/source rows of each.
    # The partition is fixed by metadata, not label discrepancy.
    pieces=[g for _,g in data.groupby('doi_key')]
    rng=np.random.default_rng(SEED);stats=[]
    for _ in range(n):
        sample=pd.concat([pieces[i] for i in rng.integers(0,len(pieces),len(pieces))],ignore_index=True)
        rates=sample.groupby('has_highT_marker').large_discrepancy.mean()
        if True in rates.index and False in rates.index:stats.append(float(rates.loc[True]-rates.loc[False]))
    return np.quantile(stats,[.025,.975]).tolist()

def build_source_annotations(d):
    # Paraphrases and numeric facts only. Unknown fields deliberately stay unknown.
    rows=[]
    facts={
     '2uv':('20','explicit 20 C in abstract','impedance conductivity; bulk/total unresolved','Single-crystalline structure reported; EIS sample processing not yet read',
         '2013 abstract reports 2e-5 S/cm at 20 C; original CIF Li4Se4Sn has full occupancy for all three Li rows.',
         'https://pubs.acs.org/doi/10.1021/cm400541n','abstract + original public CIF','different structure model; sample conditions unresolved'),
     'mn3':('unknown','room-temperature context only; exact EIS temperature unresolved','impedance conductivity; bulk/total unresolved','SI identifies 2.5 wt% Li2Se and 2.3 wt% SnSe2; primary-phase Li model includes a half-occupied row',
         'Published SI Table S2 and Li4SnSe4.cif; cell lengths differ by less than 1% from the 2013 original CIF.',
         'https://doi.org/10.1021/acs.chemmater.0c04150.s001','published SI + original public CIF; main text access tracked separately','not proof of same atomic structure or sample'),
     'qea':('unknown','exact point not primary-verified','unknown','unknown',
         '1990 DOI and table label verified bibliographically; exact plotted value/measurement definition not inspected.',
         'https://doi.org/10.1149/1.2086597','bibliographic metadata; primary full text unavailable','unresolved'),
     'yp3':('unknown','exact point not primary-verified','article distinguishes bulk and grain boundary; row assignment unresolved','unknown',
         'Raw note explicitly requests composition correction; publisher abstract distinguishes conductivity components.',
         'https://www.sciencedirect.com/science/article/abs/pii/S0167273814003336','raw note + publisher abstract','exclude from strict identity comparison pending composition verification'),
     'f4x':('unknown','exact point not primary-verified','unknown','unknown',
         '1990 DOI verified; no independently verified sample and impedance definition.',
         'https://doi.org/10.1149/1.2086597','bibliographic metadata; primary full text unavailable','unresolved'),
     'pwy':('unknown','exact point not primary-verified','article distinguishes bulk and grain boundary; row assignment unresolved','unknown',
         'Raw note explicitly requests composition correction; chemistry-wide abstract is not a row-level measurement verification.',
         'https://www.sciencedirect.com/science/article/abs/pii/S0167273814003336','raw note + publisher abstract','exclude from strict identity comparison pending composition verification'),
     'ppz':('unknown','not primary-verified','unknown','unknown',
         '1986 original paper title and DOI verified; exact sample conditions unavailable.',
         'https://doi.org/10.1016/0167-2738(86)90179-7','bibliographic metadata only','unresolved'),
     '9l3':('unknown','298 K stated for a different maximum-conductivity Fe sample; not assigned to this In row','bulk discussed in abstract; exact In-row label unresolved','1993 paper reports phase/synthesis dependence, not a matched processing protocol',
         'Original abstract discusses phase conversion and bulk migration; cannot transfer another composition’s conditions to this record.',
         'https://www.sciencedirect.com/science/article/abs/pii/016727389390387I','publisher abstract only','unresolved'),
     'gz8':('unknown','SI includes 25–300 C but exact conductivity point unresolved','unknown','unknown',
         '2017 public SI is primarily dielectric/thermal analysis; it does not verify the tabulated x=0 conductivity definition.',
         'https://doi.org/10.1021/acs.inorgchem.7b00816.s001','published SI + metadata; main full text unavailable','unresolved'),
     '8k7':('unknown','room temperature explicitly stated; exact number of degrees not given','total, explicitly stated in abstract','Sol-gel powder; pellet sintered at 1173 K for 5 h',
         '2010 abstract reports total room-temperature conductivity 1.54e-6 S/cm and activation energy about 0.57 eV.',
         'https://www.sciencedirect.com/science/article/pii/S0167273809004068','publisher abstract','row value and total definition verified; counterpart remains unresolved')}
    for formula,ids in CASE_IDS:
        for id in ids:
            r=d[d.ID.eq(id)].iloc[0];t,temp_status,kind,processing,evidence,url,access,decision=facts[id]
            rows.append({'ID':id,'case_formula':formula,'database_formula':r['Reduced Composition'],'database_sigma_S_cm':r.conductivity_value_or_upper_bound,
                'doi':r.DOI,'database_note':r.note,'curation_warning_v1':r.curation_warning_v1,'curation_warning_v2':r.curation_warning,
                'temperature_C':t,'temperature_evidence_status':temp_status,'conductivity_definition':kind,'sample_processing_or_phase':processing,
                'primary_evidence_paraphrase':evidence,'source_url':url,'access_status':access,'decision':decision})
    out=pd.DataFrame(rows);out.to_csv(OUT/'primary_source_annotations.csv',index=False)
    return out

def main():
    d=pd.read_csv(OUT/'cleaned_dataset.csv');m=pd.read_csv(RAW/'mchaffie_conductivity.csv')
    pdf_info=extract_pdfs();annotations=build_source_annotations(d)
    p=pd.read_csv(OUT/'matched_pairs.csv')
    strict=p[p.cross_publication & p.strict_quality & p.max_relative_lattice_delta.le(.01)]
    group_stats=strict.groupby('group').abs_delta_dex.median()
    cases=[]
    for formula,ids in CASE_IDS:
        records=d.set_index('ID').loc[ids];pair=p[(p.id_a.isin(ids))&(p.id_b.isin(ids))].iloc[0]
        cases.append({'formula':formula,'ids':';'.join(ids),'difference_dex':float(pair.abs_delta_dex),
            'ratio':float(10**pair.abs_delta_dex),'survives_v2_quality':bool(pair.strict_quality),
            'same_conditions_established':False})
    pd.DataFrame(cases).to_csv(OUT/'focused_case_decisions.csv',index=False)
    m['composition_key']=m.compound.map(safe_key);m['doi_key']=m.conductivity_doi.map(doi_key)
    m['lowest_T']=pd.to_numeric(m.lowest_extrapolation_temperature_K,errors='coerce')
    temperatures=m.groupby(['composition_key','doi_key']).agg(min_reported_T=('lowest_T','min'),max_reported_T=('lowest_T','max'),
            n_temperature_markers=('lowest_T','count'),n_external_records=('compound','size')).reset_index()
    cross=pd.read_csv(OUT/'cross_dataset_shared_sources.csv').merge(temperatures,on=['composition_key','doi_key'],validate='one_to_one')
    cross['has_highT_marker']=cross.min_reported_T.gt(308.15)
    cross['large_discrepancy']=cross.delta_dex.abs().gt(1)
    cross['unique_external_sample']=cross.n_external_records.eq(1)&cross.obelix_n.eq(1)
    cross.to_csv(OUT/'cross_dataset_temperature_audit.csv',index=False)
    contingency=pd.crosstab(cross.has_highT_marker,cross.large_discrepancy).reindex(index=[False,True],columns=[False,True],fill_value=0)
    odds,pvalue=fisher_exact(contingency.to_numpy())
    # Separate publication-level sensitivity, excluding mixed-marker publications.
    pub=cross.groupby('doi_key').agg(any_highT=('has_highT_marker','any'),all_highT=('has_highT_marker','all'),any_large=('large_discrepancy','any'),n=('composition_key','size')).reset_index()
    pure=pub[pub.any_highT.eq(pub.all_highT)]
    pub_table=pd.crosstab(pure.any_highT,pure.any_large).reindex(index=[False,True],columns=[False,True],fill_value=0)
    # Annotations are metadata indicators, not automatic judgments of database correctness.
    summary={'n_shared_groups':len(cross),'n_large_discrepancy':int(cross.large_discrepancy.sum()),
        'highT_marker_n':int(cross.has_highT_marker.sum()),'highT_large_n':int((cross.has_highT_marker&cross.large_discrepancy).sum()),
        'no_marker_n':int((~cross.has_highT_marker).sum()),'no_marker_large_n':int((~cross.has_highT_marker&cross.large_discrepancy).sum()),
        'contingency_order':'rows: no numeric high-T marker, high-T marker; columns: <=1 dex, >1 dex',
        'contingency':contingency.to_numpy().tolist(),'exploratory_fisher_odds_ratio':float(odds),'exploratory_fisher_p':float(pvalue),
        'doi_cluster_bootstrap_rate_difference_95ci':bootstrap_doi_difference(cross),'n_publications':int(cross.doi_key.nunique()),
        'pure_publication_sensitivity_table':pub_table.to_numpy().tolist(),'mixed_marker_publications_excluded':len(pub)-len(pure),
        'highT_large_obelix_higher_n':int((cross.has_highT_marker&cross.large_discrepancy&cross.delta_dex.gt(0)).sum()),
        'seed':SEED,'bootstrap_replicates':5000,'status':'exploratory, selected after inspecting discrepancies; no causal or confirmation claim',
        'limitations':['Missing marker does not establish a direct room-temperature measurement.',
                      'Same composition and paper can contain multiple phases or differently prepared samples.',
                      'Fisher test treats composition/source rows as independent and is descriptive only; publication-cluster sensitivity also reported.',
                      'High-temperature labels, extrapolation assumptions, and sample selection remain competing explanations.']}
    # Negative/sensitivity controls: marker is strongly associated with conductivity.
    # Restrict to observed overlap rather than extrapolating a multivariable regression
    # into a region with no unmarked comparisons.
    ranges=cross.groupby('has_highT_marker').mchaffie_log10.agg(['min','max'])
    lo=float(ranges['min'].max());hi=float(ranges['max'].min())
    overlap=cross[cross.mchaffie_log10.between(lo,hi)].copy()
    overlap_table=pd.crosstab(overlap.has_highT_marker,overlap.large_discrepancy).reindex(index=[False,True],columns=[False,True],fill_value=0)
    overlap_odds,overlap_p=fisher_exact(overlap_table.to_numpy())
    summary['common_conductivity_support_sensitivity']={'caltech_log10_interval':[lo,hi],
        'contingency':overlap_table.to_numpy().tolist(),'odds_ratio':float(overlap_odds),'descriptive_fisher_p':float(overlap_p),
        'doi_cluster_bootstrap_rate_difference_95ci':bootstrap_doi_difference(overlap),
        'interpretation':'Only four large discrepancies remain; no adequate evidence for an independent temperature-marker effect.'}
    cross[cross.mchaffie_log10.between(lo,hi)].to_csv(OUT/'cross_dataset_common_support.csv',index=False)
    unique=cross[cross.unique_external_sample]
    summary['one_record_per_dataset_sensitivity']={'n':len(unique),
        'contingency':pd.crosstab(unique.has_highT_marker,unique.large_discrepancy).reindex(index=[False,True],columns=[False,True],fill_value=0).to_numpy().tolist()}
    summary['marker_conductivity_distribution']={str(flag):{'n':len(g),'median_log10_sigma':float(g.mchaffie_log10.median()),
            'min':float(g.mchaffie_log10.min()),'max':float(g.mchaffie_log10.max())} for flag,g in cross.groupby('has_highT_marker')}
    original=(PRIMARY/'kaib2013_cm400541n_si_002.cif').read_text(encoding='latin-1')
    with zipfile.ZipFile(PRIMARY/'minafra2021_cm0c04150_si_002.zip') as z:
        newer=z.read('CIFs/Li4SnSe4.cif').decode()
    cif=[]
    for year,text in [(2013,original),(2021,newer)]:
        atoms=cif_atom_rows(text);li=[r for r in atoms if r['_atom_site_type_symbol']=='Li']
        cif.append({'year':year,'lengths_A':cell_lengths(text),'Li_atom_rows':len(li),
            'Li_occupancies':[numeric(r['_atom_site_occupancy']) for r in li],
            'interpretation':'Reported refinement model only; X-ray vs neutron methodology and samples are not controlled.'})
    max_diff=float(np.max(np.abs(np.array(cif[0]['lengths_A'])-np.array(cif[1]['lengths_A']))/np.mean([cif[0]['lengths_A'],cif[1]['lengths_A']],axis=0)))
    summary['Li4SnSe4_original_CIF_comparison']={'models':cif,'max_relative_length_difference':max_diff,
        'conclusion':'Coarse cell matching does not imply identical Li site occupation; no mechanism inferred.'}
    (ROOT/'experiments/focused_review_summary.json').write_text(json.dumps(summary,indent=2))
    (ROOT/'experiments/pdf_extraction.json').write_text(json.dumps(pdf_info,indent=2))
    # Flag a reciprocal-label mismatch candidate without editing either dataset.
    swap=d[d.ID.isin(['ar1','cz2'])][['ID','Reduced Composition','conductivity_value_or_upper_bound','ICSD ID']].copy()
    swap['candidate_status']='Reciprocal label/sample assignment suspected from cross-dataset values; primary conductivity figure not verified; do not correct labels yet.'
    swap.to_csv(OUT/'candidate_label_assignment_review.csv',index=False)
    import os
    os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'experiments/mplconfig'))
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(1,3,figsize=(15,4.5))
    for flag,color,label in [(False,'#477ab3','No numeric high-T marker'),(True,'#d17930','High-T marker (>308.15 K)')]:
        q=cross[cross.has_highT_marker.eq(flag)]
        axs[0].scatter(q.mchaffie_log10,q.obelix_log10,s=22,c=color,alpha=.65,label=label)
    axs[0].plot([-18,0],[-18,0],'k--',lw=1);axs[0].set(xlabel='Caltech log10 conductivity (S/cm)',ylabel='OBELiX log10 conductivity (S/cm)');axs[0].legend(fontsize=8)
    counts=[summary['no_marker_n'],summary['highT_marker_n']];large=[summary['no_marker_large_n'],summary['highT_large_n']]
    axs[1].bar([0,1],[v/n for v,n in zip(large,counts)],color=['#477ab3','#d17930'])
    axs[1].set(xticks=[0,1],xticklabels=['No numeric marker','High-T marker'],ylabel='Fraction with |cross-dataset difference| >1 dex',ylim=(0,1))
    for i,(k,n) in enumerate(zip(large,counts)):axs[1].text(i,k/n+.03,f'{k}/{n}',ha='center')
    axs[1].set_title('All shared composition/source groups')
    table=np.array(summary['common_conductivity_support_sensitivity']['contingency'])
    support_n=table.sum(axis=1);support_large=table[:,1]
    axs[2].bar([0,1],support_large/support_n,color=['#477ab3','#d17930'])
    axs[2].set(xticks=[0,1],xticklabels=['No numeric marker','High-T marker'],ylim=(0,1),
        ylabel='Fraction with |difference| >1 dex',title='Common conductivity range only')
    for i,(k,n) in enumerate(zip(support_large,support_n)):axs[2].text(i,k/n+.03,f'{k}/{n}',ha='center')
    axs[2].text(.5,.85,'Exploratory sensitivity; few events\nNo independent marker effect established',ha='center',transform=axs[2].transAxes,fontsize=9)
    fig.tight_layout();fig.savefig(ROOT/'figures/source_discrepancy_audit.png',dpi=160);plt.close(fig)
    print(json.dumps({k:v for k,v in summary.items() if k not in ['limitations','Li4SnSe4_original_CIF_comparison']},indent=2))
    print('Focused case follow-up:',[(c['formula'],c['survives_v2_quality']) for c in cases])

if __name__=='__main__':main()
