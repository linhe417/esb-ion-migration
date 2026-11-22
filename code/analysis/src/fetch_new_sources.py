"""Third-stage retrieval of public primary sources and dataset metadata.

Limits downloads to 25 MiB each. No authentication and no bulk MD archives.
"""
import hashlib,json,re,subprocess
from datetime import datetime,timezone
from pathlib import Path
from urllib.parse import urlparse, urlsplit, urlunsplit
from common import ROOT,RAW

TARGET=RAW/'new_sources'

def main():
    TARGET.mkdir(exist_ok=True)
    manifest_path=TARGET/'manifest.json'
    manifest=json.loads(manifest_path.read_text()) if manifest_path.exists() else {'retrieved_utc':datetime.now(timezone.utc).isoformat(),'files':[],'failures':[]}
    def fetch(url,name,license_note='Verify license in original source metadata; local research copy',max_bytes=26214400):
        dest=TARGET/name
        if not dest.exists():
            if any(r['url']==url for r in manifest['failures']):return None
            temp=dest.with_suffix(dest.suffix+'.part')
            result=subprocess.run(['curl','-sSL','--fail','--max-time','120','--max-filesize',str(max_bytes),url,'-o',str(temp),'-w','%{url_effective}'],capture_output=True,text=True)
            if result.returncode:
                manifest['failures'].append({'url':url,'error':result.stderr[-500:]});manifest_path.write_text(json.dumps(manifest,indent=2));return None
            if dest.suffix=='.pdf' and not temp.read_bytes().startswith(b'%PDF-'):
                temp.rename(dest.with_suffix('.access_response.html'))
                manifest['failures'].append({'url':url,'error':'Expected PDF but received non-PDF access response'})
                manifest_path.write_text(json.dumps(manifest,indent=2));return None
            temp.rename(dest);final_url=result.stdout
        else:final_url=next((r.get('final_url',url) for r in manifest['files'] if r['path']==str(dest.relative_to(ROOT))),url)
        # Stable source URL is sufficient; do not preserve transient signed redirect queries.
        parsed=urlsplit(final_url);final_url=urlunsplit((parsed.scheme,parsed.netloc,parsed.path,'',''))
        record={'path':str(dest.relative_to(ROOT)),'url':url,'final_url':final_url,'sha256':hashlib.sha256(dest.read_bytes()).hexdigest(),'license_note':license_note}
        if not any(r['path']==record['path'] for r in manifest['files']):manifest['files'].append(record)
        manifest_path.write_text(json.dumps(manifest,indent=2));return dest
    # Published, independently authored experimental series not present in pinned OBELiX.
    meta=fetch('https://api.figshare.com/v2/articles/29920619','balzat2025_supplement_metadata.json')
    if meta:
        details=json.loads(meta.read_text())
        for f in details.get('files',[]):
            if f['name'].lower().endswith(('.pdf','.zip','.csv','.xlsx','.cif')):
                fetch(f['download_url'],'balzat2025_'+Path(f['name']).name,json.dumps(details.get('license',{})))
    fetch('https://api.crossref.org/works/10.1021%2Facs.chemmater.5c00358','balzat2025_crossref.json','Crossref metadata; paper CC-BY-4.0 per publisher')
    page=fetch('https://www.cambridge.org/engage/chemrxiv/article-details/60c7513ebdbb892d55a3a06c','minafra2020_cambridge_page.html','ChemRxiv v1 CC-BY-NC-ND-4.0')
    asset='https://www.cambridge.org/engage/api-gateway/chemrxiv/assets/orp/resource/item/60c7513ebdbb892d55a3a06c/original/two-dimensional-substitution-towards-a-better-understanding-of-the-structure-transport-correlations-in-the-li-superionic-thio-lisico-ns.pdf'
    fetch(asset,'minafra2020_cambridge_preprint.pdf','ChemRxiv v1 CC-BY-NC-ND-4.0; not the final publication')
    fetch('https://www.digbat.org/','digbat_landing.html')
    fetch('https://api.crossref.org/works/10.1016%2Fj.nanoms.2026.07.001','digbat2026_crossref.json','Bibliographic metadata; platform data license separately unverified')
    fetch('https://www.tohoku.ac.jp/en/press/digbat_an_ai_ready_digital_platform_for_solid_state_battery_research.html','digbat2026_university_announcement.html')
    cloud=fetch('https://doi.org/10.24435/materialscloud:xm-46','materialscloud2026_record.html')
    if cloud:
        record=next(r for r in manifest['files'] if r['path']==str(cloud.relative_to(ROOT)))
        final=record['final_url'];parts=urlparse(final).path.rstrip('/').split('/')
        if len(parts)>1 and parts[-2] in ['records','record']:
            fetch('https://archive.materialscloud.org/api/records/'+parts[-1],'materialscloud2026_metadata.json','License and file sizes recorded; no large trajectories downloaded')
    cloud_meta=TARGET/'materialscloud2026_metadata.json'
    if cloud_meta.exists():
        for name,f in json.loads(cloud_meta.read_text()).get('files',{}).get('entries',{}).items():
            if name in ['README.txt','fpmd_structures.aiida'] and f['size']<1000000:
                fetch(f['links']['content'],'materialscloud_'+name,'CC-BY-4.0 per record metadata; computational structures, not new experimental transport labels')
    fetch('https://publikationen.bibliothek.kit.edu/1000193723/182304670','balzat2026_synthesis_paper.pdf','Published open-access manuscript CC-BY-4.0')
    edmond=fetch('https://edmond.mpg.de/api/datasets/:persistentId/?persistentId=doi:10.17617/3.PA07LU','balzat2026_edmond_metadata.json','Inspect dataset-level license and individual file provenance')
    if edmond:
        metadata=json.loads(edmond.read_text())
        version=metadata.get('data',{}).get('latestVersion',{})
        for item in version.get('files',[]):
            f=item.get('dataFile',{});name=f.get('filename','')
            if f.get('filesize',10**12)<5000000 and name.lower().endswith(('.csv','.xlsx','.json','.py','.txt','.zip')):
                fetch('https://edmond.mpg.de/api/access/datafile/'+str(f['id']),'balzat2026_'+Path(name).name,str(version.get('license',version.get('termsOfUse','License requires checking'))))
    fetch('https://pmc.ncbi.nlm.nih.gov/articles/PMC13383069/','balzat2026_pmc_article.html','CC-BY-4.0 published article; supplementary data license separately checked')
    fetch('https://www.ebi.ac.uk/europepmc/webservices/rest/PMC13383069/supplementaryFiles','balzat2026_europepmc_supplements.zip','Official OA package; source of exact Table S1 and sample-linked phase tables',max_bytes=75000000)
    fetch('https://www.ncbi.nlm.nih.gov/pmc/utils/oa/oa.fcgi?id=PMC13383069','balzat2026_oa_package_metadata.xml','NCBI official open-access distribution metadata')
    fetch('https://onlinelibrary.wiley.com/doi/suppl/10.1002/anie.5778118/supinfo/anie72629-sup-0001-suppmat.pdf','balzat2026_publisher_supplement.pdf','Published open supplementary information; file signature must be checked')
    fetch('https://edmond.mpg.de/api/search?q=5c00358&type=dataset','balzat2025_edmond_search.json','Public catalogue search metadata only')
    fetch('https://data.caltech.edu/api/records/23mvv-6gk43','caltech_record_metadata.json','Inspect explicit rights field; do not infer data license from article license')
    # Normalize existing redirect metadata too; retain source payload hashes.
    for r in manifest['files']:
        parsed=urlsplit(r.get('final_url',r['url']));r['final_url']=urlunsplit((parsed.scheme,parsed.netloc,parsed.path,'',''))
    manifest_path.write_text(json.dumps(manifest,indent=2))
    print(f'New-source archive: {len(manifest["files"])} files, {len(manifest["failures"])} recorded access failures.')

if __name__=='__main__':main()
