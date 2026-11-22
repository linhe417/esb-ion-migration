"""Link newly retrieved primary measurements, source tables and spectra by sample ID.

No remote author code is executed; no labels in existing datasets are overwritten.
"""
import ast,csv,hashlib,json,logging,re,sys,zipfile,sqlite3
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.ndimage import label,find_objects
from scipy.stats import spearmanr
from common import ROOT,RAW,OUT,composition_key

NEW=RAW/'new_sources';DEST=OUT/'new_sources';FIG=DEST/'source_figures'
DOI26='10.1002/anie.5778118';DOI25='10.1021/acs.chemmater.5c00358'

def number(s):
    if s in ['-','–']:return np.nan
    return float(re.sub(r'\([^)]*\)','',s))

def pdf_reader(path):
    sys.path.insert(0,str(ROOT/'experiments/vendor'))
    from pypdf import PdfReader
    logging.getLogger('pypdf').setLevel(logging.ERROR)
    if not path.read_bytes().startswith(b'%PDF-'):raise ValueError(f'Not a PDF: {path}')
    return PdfReader(path)

def prepare_sources():
    DEST.mkdir(exist_ok=True);FIG.mkdir(exist_ok=True)
    package=NEW/'balzat2026_europepmc_supplements.zip'
    with zipfile.ZipFile(package) as z:
        for item in z.infolist():
            if item.filename.endswith('-s001.pdf'):
                dest=NEW/('balzat2026_'+Path(item.filename).name)
                payload=z.read(item)
                if dest.exists() and dest.read_bytes()!=payload:raise RuntimeError('Raw source changed')
                if not dest.exists():dest.write_bytes(payload)
    for path in NEW.glob('*.pdf'):
        if not path.read_bytes().startswith(b'%PDF-'):continue
        if (DEST/(path.stem+'.txt')).exists():continue
        reader=pdf_reader(path)
        (DEST/(path.stem+'.txt')).write_text('\n'.join(f'\n=== PDF PAGE {i+1} ===\n'+(p.extract_text() or '') for i,p in enumerate(reader.pages)))
    # Preserve stable attribution and hashes for the additional official OA package.
    paths=[(package,'https://www.ebi.ac.uk/europepmc/webservices/rest/PMC13383069/supplementaryFiles','Published SI from official Europe PMC open-access package'),
        (NEW/'balzat2026_ANIE-65-e5778118-s001.pdf','ZIP member ANIE-65-e5778118-s001.pdf','Published SI; CC-BY-4.0 article attribution; repository data separately CC-BY-SA-4.0')]
    (NEW/'additional_source_manifest.json').write_text(json.dumps({'files':[{'path':str(p.relative_to(ROOT)),'url':url,
        'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'license_note':license} for p,url,license in paths]},indent=2))

def parse_2026():
    path=NEW/'balzat2026_ANIE-65-e5778118-s001.pdf';reader=pdf_reader(path)
    rows=[]
    for line in reader.pages[1].extract_text().splitlines():
        match=re.fullmatch(r'\s*(\d+)\s+(\d+)\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s*',line)
        if match:
            i,t,h,sigma,density=match.groups()
            rows.append({'sample_index':int(i),'synthesis_T_K_table_S1':int(t),'synthesis_time_h':int(h),
                'sigma_mS_cm':float(sigma),'relative_pellet_density_percent':float(density),
                'measurement_T_K':298.15,'conductivity_definition':'total (SI S-4)',
                'formula':'Li7SiPS8','doi':DOI26,'source_table':'S1','source_pdf_page':2})
    data=pd.DataFrame(rows)
    if len(data)!=32 or set(data.sample_index)!=set(range(1,33)):raise ValueError('Incomplete 2026 sample overview')
    crystal=[]
    for page_number,page in enumerate(reader.pages,1):
        text=page.extract_text() or ''
        if not re.search(r'Table S(?:[2-9]|1[0-2]):',text):continue
        table=re.search(r'Table (S\d+):',text).group(1)
        ids=[int(x) for x in re.search(r'Samples index\s+([^\n]+)',text).group(1).split()]
        n=len(ids)
        temps=re.findall(r'(\d+)\s*h,\s*(\d+)\s*K',re.search(r'Temperature program([^\n]+)',text).group(1))
        def vals(pattern):
            match=re.search(pattern,text,re.M)
            if not match:raise ValueError((table,pattern))
            tokens=match.group(1).split()
            if len(tokens)!=n:raise ValueError((table,tokens))
            return tokens
        tphase=vals(r'^Phase / wt%t-Li\s*7SiPS8\s+([^\n]+)')
        ophase=vals(r'^Phase / wt%o-Li\s*7SiPS8\s+([^\n]+)')
        amorphous=vals(r'^Phase / wt% amorphous\s+([^\n]+)')
        a=vals(r'^Lattice parameters[^\n]*?a\s*([^\n]+)')
        # First c and V belong to tetragonal phase; missing values stay missing.
        c=vals(r'^c\s*((?:\d|\-)[^\n]*)');vol=vals(r'^Volume /[^\n]*?3\s+([^\n]+)')
        for j,id in enumerate(ids):
            crystal.append({'sample_index':id,'phase_table':table,'phase_pdf_page':page_number,
                'synthesis_T_K_phase_table':int(temps[j][1]),'synthesis_time_h_phase_table':int(temps[j][0]),
                'tetragonal_wt_percent':number(tphase[j]),'orthorhombic_wt_percent':number(ophase[j]),
                'amorphous_wt_percent':number(amorphous[j]),'tetragonal_a_A':number(a[j]),'tetragonal_c_A':number(c[j]),
                'tetragonal_volume_A3':number(vol[j]),'reported_crystal_values':'|'.join([a[j],c[j],vol[j]])})
    data=data.merge(pd.DataFrame(crystal),on='sample_index',validate='one_to_one')
    data['synthesis_temperature_conflict']=data.synthesis_T_K_table_S1.ne(data.synthesis_T_K_phase_table)
    data['synthesis_time_conflict']=data.synthesis_time_h.ne(data.synthesis_time_h_phase_table)
    data['eligible_consistent_synthesis_metadata']=~(data.synthesis_temperature_conflict|data.synthesis_time_conflict)
    data['phase_sum_percent']=data[['tetragonal_wt_percent','orthorhombic_wt_percent','amorphous_wt_percent']].sum(axis=1)
    data['sigma_S_cm']=data.sigma_mS_cm/1000
    data['log10_sigma']=np.log10(data.sigma_S_cm)
    data['composition_key']=data.formula.map(composition_key)
    data['measurement_id']=data.sample_index.map(lambda i:f'balzat2026_index{i:02d}')
    data['source_pdf_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
    data['table_data_license']='CC-BY-4.0 (published article/SI); repository spectra CC-BY-SA-4.0'
    rawdir=NEW/'edmond_members/Repository folder/raw data/EIS'
    rawlinks={}
    for file in rawdir.glob('*index*.txt'):
        for ri,line in enumerate(file.read_text(encoding='latin-1').splitlines()[:12],1):
            for ci,cell in enumerate(line.split('\t'),1):
                for match in re.finditer(r'index\s*(\d+)',cell,re.I):
                    rawlinks.setdefault(int(match.group(1)),[]).append({'file':str(file.relative_to(ROOT)),'header_line':ri,'column':ci,'header':cell})
    data['raw_EIS_header_links']=data.sample_index.map(lambda i:json.dumps(rawlinks.get(i,[])))
    data['raw_EIS_id_found']=data.sample_index.isin(rawlinks)
    data.to_csv(DEST/'balzat2026_linked_experiments.csv',index=False)
    # Keep the author's demonstrator data quarantined; parse literals, never execute it.
    code=NEW/'edmond_members/Repository folder/code/bayesian_optimization_paper.py'
    tree=ast.parse(code.read_text());example=None
    for node in ast.walk(tree):
        if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='data' for t in node.targets):example=ast.literal_eval(node.value)
    demo=pd.DataFrame(example);demo['status']='Author EXAMPLE code, not validated as the 32 experimental samples; not merged'
    demo.to_csv(DEST/'author_code_example_quarantined.csv',index=False)
    return data

def parse_2025():
    reader=pdf_reader(NEW/'balzat2025_cm5c00358_si_001.pdf');rows=[]
    for j in range(11):
        page_no=22+2*j;text=reader.pages[page_no-1].extract_text();x=j/10
        lines=text.splitlines()
        def first_values(prefix):
            line=next(l for l in lines if re.match(prefix,l))
            return re.sub(prefix,'',line).split()
        a=first_values(r'^Lattice parameters / Å\s+a\s+')
        b=first_values(r'^\s*b\s+');c=first_values(r'^\s*c\s+')
        vol=first_values(r'^Volume / Å3\s+')
        phase=first_values(r'^Phase / wt% Li4\S+\s+')
        impurity_lines=[l for l in lines if l.startswith('Phase / wt% Li2S')]
        imp=impurity_lines[0].split('Li2S',1)[1].split() if impurity_lines else ['0','0','0']
        if not all(len(v)==3 for v in [a,b,c,vol,phase,imp]):raise ValueError(('2025 source table parse',j,a,b,c,vol,phase,imp))
        eis_page=67+j
        for k in range(3):
            existing=list(FIG.glob(f'balzat2025_x{j:02d}_sample{k+1}_*'))
            if existing:image_path=existing[0]
            else:
                im=reader.pages[eis_page-1].images[k];image_path=FIG/f'balzat2025_x{j:02d}_sample{k+1}_{im.name}'
                image_path.write_bytes(im.data)
            vals=[number(z[k]) for z in [a,b,c,vol,phase,imp]]
            rows.append({'sample_id':f'balzat2025_x{j:02d}_sample{k+1}','nominal_x_Sn':x,'sample_index_within_composition':k+1,
                'a_A':vals[0],'b_A':vals[1],'c_A':vals[2],'volume_A3':vals[3],
                'main_phase_wt_percent':vals[4],'Li2S_wt_percent':vals[5],'phase_sum_percent':vals[4]+vals[5],
                'space_group_number':31 if j<10 else 62,'doi':DOI25,'structure_table':f'S{9+j}',
                'structure_pdf_page':page_no,'EIS_figure':f'S{32+j}','EIS_pdf_page':eis_page,
                'EIS_source_image':str(image_path.relative_to(ROOT)),'sigma_individual_S_cm':np.nan,
                'conductivity_definition':'total (published methods)','measurement_T_K':298.15,
                'link_status':'same nominal composition and author sample label; same pellet ID unavailable',
                'numeric_label_status':'individual conductivity not tabulated in extracted SI text; do not substitute mean',
                'SI_license':'CC-BY-NC-4.0 per Figshare metadata (article itself CC-BY-4.0)',
                'source_values_with_uncertainty':'|'.join(z[k] for z in [a,b,c,vol,phase,imp])})
    result=pd.DataFrame(rows);result.to_csv(DEST/'balzat2025_structure_EIS_links.csv',index=False)
    return result

def review_figure_mapping():
    reader=pdf_reader(NEW/'minafra2020_cambridge_preprint.pdf')
    im=reader.pages[17].images[0];path=FIG/'minafra2020_figure7_original.png'
    if not path.exists():path.write_bytes(im.data)
    from PIL import Image
    pix=np.array(Image.open(path).convert('RGB'))
    mask=(pix[:,:,0]<90)&(pix[:,:,1]>85)&(pix[:,:,1]<180)&(pix[:,:,2]>70)
    components,n=label(mask);points=[]
    for sl in find_objects(components):
        if sl is None:continue
        y,x=sl;h=y.stop-y.start;w=x.stop-x.start
        if w>12 and h>12 and 1400<y.start<1940:
            points.append(((x.start+x.stop)/2,(y.start+y.stop)/2))
    points=sorted(points)
    # Manual axis anchors were read from the original image: -3 at y=1401.5,
    # -8 at y=1930.5. Digitized values are approximate, never replacement labels.
    anchors={'y_log10_minus3':1401.5,'y_log10_minus8':1930.5,'estimated_reading_error_dex':.05,
        'first_segment_y_Se_order_left_to_right':[4,3,2,1,0],'source':'preprint Figure 7c, PDF page 18'}
    series=[]
    for (x,y),se in zip(points[:5],[4,3,2,1,0]):
        value=10**(-3-(y-1401.5)*5/(1930.5-1401.5))
        series.append({'nominal_Se_count':se,'nominal_S_count':4-se,'pixel_x':x,'pixel_y':y,'digitized_sigma_S_cm':value,
            'reading_uncertainty_dex':.05,'source_version':'2020 public preprint v1; final main figure not directly checked'})
    figure=pd.DataFrame(series);figure.to_csv(DEST/'minafra2020_figure7_digitization.csv',index=False)
    (ROOT/'experiments/figure7_digitization_config.json').write_text(json.dumps(anchors,indent=2))
    old=pd.read_csv(OUT/'cleaned_dataset.csv').set_index('ID')
    external=pd.read_csv(RAW/'mchaffie_conductivity.csv')
    review=[]
    for id,se,external_formula in [('ar1',1,'Li4SnS3Se'),('cz2',3,'Li4SnS0.9Se3.1')]:
        sigma=float(figure.loc[figure.nominal_Se_count.eq(se),'digitized_sigma_S_cm'].iloc[0])
        other=external[external.compound.eq(external_formula)&external.conductivity_doi.str.contains('0c04150')].iloc[0]
        review.append({'obelix_ID':id,'obelix_formula':old.loc[id,'Reduced Composition'],
            'obelix_sigma_S_cm':old.loc[id,'conductivity_value_or_upper_bound'],'caltech_formula':other.compound,
            'caltech_sigma_S_cm':other.conductivity_siemens_per_cm,'preprint_digitized_sigma_S_cm':sigma,
            'obelix_abs_difference_dex':abs(np.log10(old.loc[id,'conductivity_value_or_upper_bound']/sigma)),
            'caltech_abs_difference_dex':abs(np.log10(other.conductivity_siemens_per_cm/sigma)),
            'conclusion':'OBELiX agrees with public preprint; Caltech assignments appear reversed. Final publication Figure 7 still requires direct check.'})
    pd.DataFrame(review).to_csv(DEST/'resolved_mapping_review.csv',index=False)
    return pd.DataFrame(review)

def main():
    prepare_sources();data=parse_2026();struct=parse_2025();mapping=review_figure_mapping()
    repeats=[]
    for (temp,h),g in data.groupby(['synthesis_T_K_table_S1','synthesis_time_h']):
        if len(g)<2:continue
        repeats.append({'T_K':int(temp),'time_h':int(h),'n':len(g),'indices':';'.join(map(str,g.sample_index)),
            'min_sigma_mS_cm':float(g.sigma_mS_cm.min()),'max_sigma_mS_cm':float(g.sigma_mS_cm.max()),
            'mean_sigma_mS_cm':float(g.sigma_mS_cm.mean()),'median_sigma_mS_cm':float(g.sigma_mS_cm.median()),
            'any_synthesis_metadata_conflict':bool((~g.eligible_consistent_synthesis_metadata).any()),
            'range_dex':float(np.ptp(g.log10_sigma)),'ratio':float(g.sigma_mS_cm.max()/g.sigma_mS_cm.min()),
            'density_range_percent':float(np.ptp(g.relative_pellet_density_percent))})
    pd.DataFrame(repeats).to_csv(DEST/'balzat2026_repeated_protocols.csv',index=False)
    data[data.synthesis_temperature_conflict].to_csv(DEST/'balzat2026_table_conflicts.csv',index=False)
    d0=pd.read_csv(OUT/'cleaned_dataset.csv');old_dois=set(d0.doi_key.str.lower());old_comps=set(d0.composition_key)
    q=data[data.synthesis_T_K_table_S1.eq(698)&data.synthesis_time_h.eq(24)]
    q.to_csv(DEST/'balzat2026_698K_24h_repeats.csv',index=False)
    other=data[data.synthesis_T_K_table_S1.eq(723)&data.synthesis_time_h.eq(24)]
    # Exact nonparametric bootstrap enumeration for n=4 and n=3; descriptive only.
    from itertools import product
    qm=np.array([np.mean(v) for v in product(q.sigma_mS_cm,repeat=len(q))])
    om=np.array([np.mean(v) for v in product(other.sigma_mS_cm,repeat=len(other))])
    difference_ci=np.quantile((qm[:,None]-om[None,:]).ravel(),[.025,.975]).tolist()
    summary={'new_2026_samples':len(data),'unique_2026_compositions':data.composition_key.nunique(),
        'new_publication_not_in_obelix':DOI26.lower() not in old_dois,
        'composition_already_in_obelix':bool(set(data.composition_key)&old_comps),
        'EIS_header_links_found':int(data.raw_EIS_id_found.sum()),'synthesis_temperature_conflict_indices':data.loc[data.synthesis_temperature_conflict,'sample_index'].tolist(),
        'synthesis_time_conflict_indices':data.loc[data.synthesis_time_conflict,'sample_index'].tolist(),
        'new_2025_structure_sample_records':len(struct),'individual_2025_numeric_labels_extracted':int(struct.sigma_individual_S_cm.notna().sum()),
        '2025_phase_sum_flags_gt_0p1_percent':int((struct.phase_sum_percent-100).abs().gt(.100001).sum()),
        'same_698K_24h_sigma_mS_cm':q.sigma_mS_cm.tolist(),'same_698K_24h_ratio':float(q.sigma_mS_cm.max()/q.sigma_mS_cm.min()),
        'same_698K_24h_density_spearman':float(spearmanr(q.relative_pellet_density_percent,q.log10_sigma).statistic),
        'same_698K_24h_tetragonal_volume_range_A3':float(np.ptp(q.tetragonal_volume_A3)),
        'same_698K_24h_amorphous_fractions':q.amorphous_wt_percent.tolist(),
        'protocol_ranking_sensitivity':{'698K_24h_n':len(q),'723K_24h_n':len(other),
            '698K_24h_max':float(q.sigma_mS_cm.max()),'723K_24h_max':float(other.sigma_mS_cm.max()),
            '698K_24h_mean':float(q.sigma_mS_cm.mean()),'723K_24h_mean':float(other.sigma_mS_cm.mean()),
            'mean_difference_exact_bootstrap_95ci_mS_cm':difference_ci,
            'interpretation':'Best observed value and average of available repeats rank the protocols differently; n=4/3 is too small to establish superiority.'},
        'novelty':'New-to-project measurements, not a new scientific finding; original paper already discusses unresolved structure-property correlations.',
        'mapping_status':'Preprint figure supports OBELiX rather than Caltech on the two suspect assignments; no source labels overwritten.',
        'caltech_license_verified':'CC0-1.0 from official API metadata; supersedes earlier unconfirmed-license note',
        'limitations':['Four nominal-condition repeats do not identify a transport mechanism or a population error floor.',
            'Protocol means nominal temperature/time; furnace, powder handling, compaction and phase distribution may differ.',
            'Do not mix the 30-row author code EXAMPLE with the 32-row experimental table.',
            'Table S1 and phase tables disagree on four synthesis temperatures and one synthesis time; retain both and flag.',
            '2025 structure/EIS sample links lack individual numeric conductivity labels.']}
    # The lightweight Materials Cloud package holds structure nodes only; keep them
    # separate from measured labels and do not interpret node count as material count.
    with zipfile.ZipFile(NEW/'materialscloud_fpmd_structures.aiida') as z:
        dbpath=DEST/'materialscloud_structure_db.sqlite3'
        if not dbpath.exists():dbpath.write_bytes(z.read('db.sqlite3'))
    db=sqlite3.connect(f'file:{dbpath}?mode=ro',uri=True);inventory=[];structures=[]
    for uuid,label_text,attributes in db.execute('SELECT uuid,label,attributes FROM db_dbnode'):
        a=json.loads(attributes)
        from collections import defaultdict
        counts=defaultdict(float);kinds={k['name']:k for k in a['kinds']}
        for site in a['sites']:
            kind=kinds[site['kind_name']]
            for symbol,weight in zip(kind['symbols'],kind['weights']):counts[symbol]+=weight
        formula=''.join(f'{el}{n:g}' for el,n in sorted(counts.items()));key=composition_key(formula)
        inventory.append({'node_uuid':uuid,'label':label_text,'formula_from_sites':formula,'composition_key':key,'n_sites':len(a['sites']),
            'cell_volume_A3':float(abs(np.linalg.det(a['cell']))),'source':'Materials Cloud 5zenj-34e64',
            'license':'CC-BY-4.0 per archive metadata','experimental_conductivity_available':False})
        structures.append({'uuid':uuid,'label':label_text,'attributes':a})
    db.close();inv=pd.DataFrame(inventory);inv.to_csv(DEST/'materialscloud_structure_inventory.csv',index=False)
    (DEST/'materialscloud_structures.json').write_text(json.dumps(structures))
    summary['materialscloud_structure_nodes']=len(inv);summary['materialscloud_unique_compositions']=inv.composition_key.nunique()
    (ROOT/'experiments/new_data_linkage_summary.json').write_text(json.dumps(summary,indent=2))
    import os
    os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'experiments/mplconfig'))
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(1,2,figsize=(11,4.5))
    sc=axs[0].scatter(data.synthesis_T_K_table_S1,data.sigma_mS_cm,c=data.synthesis_time_h,cmap='viridis',s=55)
    bad=data[~data.eligible_consistent_synthesis_metadata]
    axs[0].scatter(bad.synthesis_T_K_table_S1,bad.sigma_mS_cm,marker='x',c='black',s=95,
        label='Synthesis metadata conflict')
    axs[0].legend(fontsize=8)
    axs[0].set(yscale='log',xlabel='Synthesis T from Table S1 (K)',ylabel='Total conductivity at 25 C (mS/cm)')
    fig.colorbar(sc,ax=axs[0],label='Synthesis time (h)')
    axs[1].bar(q.sample_index.astype(str),q.sigma_mS_cm,color='#407ca3')
    axs[1].set(xlabel='Published sample index',ylabel='Total conductivity at 25 C (mS/cm)',title='Same nominal synthesis: 698 K, 24 h')
    axs[1].text(.02,.96,'Descriptive only; n=4',transform=axs[1].transAxes,va='top')
    fig.tight_layout();fig.savefig(ROOT/'figures/new_2026_experimental_data.png',dpi=170);plt.close(fig)
    print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
