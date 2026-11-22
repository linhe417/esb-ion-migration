"""Preserve every record, explicitly separate left-censored labels, audit CIF metadata."""
import json, re, shlex, zipfile
from itertools import combinations
import numpy as np
import pandas as pd
from common import ROOT, RAW, OUT, composition_key, chemistry
from quality_rules import warning_reasons, QUALITY_RULE_VERSION, QUALITY_RULES

def cif_metadata(text):
    # Restricted reader for these pymatgen-generated CIF loops; no symmetry expansion.
    lines = text.splitlines(); atoms = []; volume = np.nan
    for line in lines:
        if line.startswith('_cell_volume'): volume = float(line.split()[1])
    i = 0
    while i < len(lines):
        if lines[i].strip() != 'loop_': i += 1; continue
        i += 1; headers = []
        while i < len(lines) and lines[i].strip().startswith('_'):
            headers.append(lines[i].strip()); i += 1
        values = []
        while i < len(lines) and lines[i].strip() and not lines[i].strip().startswith(('loop_','_','data_')):
            values.extend(shlex.split(lines[i],comments=True)); i += 1
        if '_atom_site_occupancy' not in headers: continue
        if len(values) % len(headers): raise ValueError('Unexpected CIF loop length')
        for start in range(0,len(values),len(headers)):
            a = dict(zip(headers,values[start:start+len(headers)]))
            atoms.append(a)
    if not atoms: raise ValueError('No atom occupancy loop')
    occ = [float(a['_atom_site_occupancy']) for a in atoms]
    return {'cif_volume':volume,'cif_atom_rows':len(atoms),'partial_occupancy':any(abs(o-1)>1e-6 for o in occ),
            'partial_row_fraction':float(np.mean([abs(o-1)>1e-6 for o in occ])),
            'invalid_occupancy':any(o<0 or o>1+1e-6 for o in occ)}

def doi_key(s):
    ds = re.findall(r'10\.\d{4,9}/[^\s;,]+',str(s).lower())
    return ';'.join(sorted(set(d.rstrip('.') for d in ds)))

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(RAW/'obelix/all.csv')
    df['source_row'] = np.arange(len(df))+2
    label = df['Ionic conductivity (S cm-1)'].astype(str).str.strip()
    df['label_censored'] = label.str.startswith('<')
    df['conductivity_value_or_upper_bound'] = pd.to_numeric(label.str.lstrip('<'),errors='coerce')
    df['log10_sigma'] = np.log10(df.conductivity_value_or_upper_bound.where(~df.label_censored))
    df['composition_key'] = df['Reduced Composition'].map(composition_key)
    df['chemical_family'] = df['Reduced Composition'].map(chemistry)
    df['doi_key'] = df.DOI.map(doi_key)
    df['close_match_flag'] = df['close match'].fillna('').str.lower().eq('yes')
    df['curation_warning_v1'] = df.note.fillna('').str.contains('incorrect|not correct|should be deleted|high T',case=False,regex=True)
    df['quality_warning_reasons'] = df.note.map(warning_reasons)
    df['curation_warning'] = df.quality_warning_reasons.ne('')
    family = df.Family.fillna('unknown').str.lower().str.strip()
    df['structural_family'] = family.replace({'argyrodite':'argyrodites','halide':'halides','cholorides':'chlorides','nitride':'nitrides'})
    with zipfile.ZipFile(RAW/'obelix/all_cifs.zip') as z:
        names = {p.rsplit('/',1)[-1].removesuffix('.cif'):p for p in z.namelist() if p.endswith('.cif')}
        rows = [{'ID':id,**cif_metadata(z.read(p).decode())} for id,p in names.items()]
    df = df.merge(pd.DataFrame(rows),on='ID',how='left',validate='one_to_one')
    df['has_cif'] = df.ID.isin(names)
    df['eligible_exact_label'] = df.log10_sigma.notna() & np.isfinite(df.log10_sigma)
    df['official_split'] = 'unassigned'
    for split in ['train','test']:
        ids = set(pd.read_csv(RAW/f'obelix/{split}.csv').ID)
        df.loc[df.ID.isin(ids),'official_split'] = split
    df.to_csv(OUT/'cleaned_dataset.csv',index=False)
    manifest = json.loads((RAW/'download_manifest.json').read_text())
    prov = df[['ID','source_row','DOI','doi_key','close match DOI','ICSD ID','has_cif','close_match_flag']].copy()
    prov['dataset_commit'] = manifest['files'][0]['commit']; prov['dataset_license'] = 'CC-BY-4.0'
    prov['raw_sha256'] = next(x['sha256'] for x in manifest['files'] if x['path'].endswith('/all.csv'))
    prov.to_csv(OUT/'dataset_provenance.csv',index=False)
    log = df[['ID','source_row','label_censored','curation_warning_v1','curation_warning','quality_warning_reasons','eligible_exact_label']].copy()
    log['action'] = np.where(df.label_censored,'retain as upper bound; exclude from exact-label analyses','retain; parse conductivity and derive log10')
    log.to_csv(OUT/'cleaning_log.csv',index=False)
    exact = df[df.eligible_exact_label]
    groups=[]
    for (comp,sg), g in exact.groupby(['composition_key','Space group #']):
        if len(g)<2: continue
        groups.append({'composition_key':comp,'space_group':int(sg),'formula':g['Reduced Composition'].iloc[0],
                       'n':len(g),'n_doi':g.doi_key.nunique(),'range_dex':float(g.log10_sigma.max()-g.log10_sigma.min()),
                       'mad_median_dex':float(np.abs(g.log10_sigma-g.log10_sigma.median()).mean()),
                       'ids':';'.join(g.ID),'families':';'.join(sorted(g.chemical_family.unique()))})
    pd.DataFrame(groups).sort_values('range_dex',ascending=False).to_csv(OUT/'duplicate_groups.csv',index=False)
    exact.groupby('chemical_family').agg(n=('ID','size'),median_log10_sigma=('log10_sigma','median'),
        min_log10_sigma=('log10_sigma','min'),max_log10_sigma=('log10_sigma','max')).to_csv(OUT/'family_summary.csv')
    stats = {'n_records':len(df),'unique_ids':df.ID.nunique(),'exact_labels':int(df.eligible_exact_label.sum()),
             'left_censored':int(df.label_censored.sum()),'has_cif':int(df.has_cif.sum()),
             'partial_cif':int(df.partial_occupancy.fillna(False).sum()),'close_match':int(df.close_match_flag.sum()),
             'curation_warning':int(df.curation_warning.sum()),'missing_original_family':int(df.Family.isna().sum()),
             'missing_doi':int(df.doi_key.eq('').sum()),'invalid_cif_occupancy_rows':int(df.invalid_occupancy.fillna(False).sum()),
             'repeated_comp_sg_groups':len(groups),'missing_by_column':df.iloc[:,:28].isna().sum().to_dict()}
    (ROOT/'experiments/audit_summary.json').write_text(json.dumps(stats,indent=2))
    (ROOT/'experiments/quality_rules.json').write_text(json.dumps({'version':QUALITY_RULE_VERSION,'rules':QUALITY_RULES,
        'rationale':'Expanded after reading unresolved notes; flags depend on text, not target labels. Applies to the full dataset. Resolved notes such as partial occupancy corrected are not flagged.',
        'warning_v1_count':int(df.curation_warning_v1.sum()),'warning_v2_count':int(df.curation_warning.sum())},indent=2))
    import os
    os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'experiments/mplconfig'))
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axs = plt.subplots(2,2,figsize=(12,8))
    axs[0,0].hist(exact.log10_sigma,bins=30); axs[0,0].set(xlabel='log10 conductivity (S/cm)',ylabel='Exact-label records')
    order=exact.chemical_family.value_counts().index
    axs[0,1].boxplot([exact.loc[exact.chemical_family.eq(k),'log10_sigma'] for k in order],orientation='horizontal',tick_labels=order)
    axs[0,1].set(xlabel='log10 conductivity (S/cm)')
    axs[1,0].hist([g['range_dex'] for g in groups],bins=20); axs[1,0].set(xlabel='Within composition + space-group range (dex)',ylabel='Repeated groups')
    axs[1,1].bar(['CIF','no CIF','partial CIF','close match','censored'],[stats[k] for k in ['has_cif']]+[len(df)-stats['has_cif']]+[stats[k] for k in ['partial_cif','close_match','left_censored']])
    axs[1,1].set(ylabel='Records (categories overlap)')
    fig.tight_layout(); fig.savefig(ROOT/'figures/data_overview.png',dpi=160); plt.close(fig)
    print(json.dumps({k:v for k,v in stats.items() if k!='missing_by_column'},indent=2))
if __name__ == '__main__': main()
