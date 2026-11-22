"""Archive public publisher supplements/metadata for the focused source audit.

No authentication, paywall bypass, or paid services. Existing raw files are immutable.
"""
import hashlib,json,subprocess
from pathlib import Path
from datetime import datetime,timezone
from urllib.parse import quote
from common import ROOT,RAW

TARGET=RAW/'primary_sources'
DOIS={
 'kaib2013':'10.1021/cm400541n',
 'minafra2021':'10.1021/acs.chemmater.0c04150',
 'garnet2017':'10.1021/acs.inorgchem.7b00816',
 'nasicon2014':'10.1016/j.ssi.2014.07.018',
 'aono1990':'10.1149/1.2086597',
 'hf1986':'10.1016/0167-2738(86)90179-7',
 'hf1993':'10.1016/0167-2738(93)90387-I',
 'garnet2010':'10.1016/j.ssi.2009.11.015',
}

def main():
    TARGET.mkdir(parents=True,exist_ok=True)
    manifest_path=TARGET/'manifest.json'
    manifest=json.loads(manifest_path.read_text()) if manifest_path.exists() else {'accessed_utc':datetime.now(timezone.utc).isoformat(),'files':[],'failures':[]}
    def fetch(url,name,license_note='Metadata or local research copy; inspect source license before redistribution'):
        dest=TARGET/name
        if not dest.exists() and any(r['url']==url for r in manifest['failures']): return None
        if not dest.exists():
            temp=dest.with_suffix(dest.suffix+'.part')
            result=subprocess.run(['curl','-sSL','--fail','--max-time','45','--retry','1',url,'-o',str(temp)],capture_output=True,text=True)
            if result.returncode:
                manifest['failures'].append({'url':url,'error':result.stderr[-500:]}); return None
            temp.rename(dest)
        record={'path':str(dest.relative_to(ROOT)),'url':url,'sha256':hashlib.sha256(dest.read_bytes()).hexdigest(),'license_note':license_note}
        if not any(r['path']==record['path'] for r in manifest['files']): manifest['files'].append(record)
        manifest_path.write_text(json.dumps(manifest,indent=2))
        return dest
    for key,doi in DOIS.items():
        fetch('https://api.crossref.org/works/'+quote(doi,safe=''),key+'_crossref.json','Crossref bibliographic metadata; abstracts may have separate rights')
        if key not in ['kaib2013','minafra2021','garnet2017']: continue
        listing=fetch('https://api.figshare.com/v2/articles?resource_doi='+quote(doi,safe=''),key+'_supplements_index.json')
        if not listing: continue
        for article in json.loads(listing.read_text()):
            meta=fetch(article['url'],f'{key}_supplement_{article["id"]}.json')
            if not meta: continue
            details=json.loads(meta.read_text()); license=details.get('license',{})
            for file in details.get('files',[]):
                if file['name'].lower().endswith(('.pdf','.zip','.cif')):
                    fetch(file['download_url'],key+'_'+Path(file['name']).name,json.dumps(license))
    fetch('https://hdl.handle.net/20.500.14352/94094','nasicon2014_repository.html')
    fetch('https://docta.ucm.es/server/api/pid/find?id=20.500.14352/94094','nasicon2014_dspace_metadata.json')
    fetch('https://repository.ias.ac.in/12928/1/447.pdf','molybdate2003_paper.pdf')
    fetch('https://api.openalex.org/works/https://doi.org/10.1016/j.ssi.2014.07.018','nasicon2014_oa_locations.json')
    fetch('https://api.openalex.org/works/https://doi.org/10.1021/acs.chemmater.0c04150','minafra2021_oa_locations.json')
    fetch('https://chemrxiv.org/engage/api-gateway/chemrxiv/assets/orp/resource/item/60c7513ebdbb892d55a3a06c/original/two-dimensional-substitution-towards-a-better-understanding-of-the-structure-transport-correlations-in-the-li-superionic-thio-lisico-ns.pdf','minafra2020_preprint.pdf','ChemRxiv preprint v1; CC-BY-NC-ND, distinguish from final publication')
    legacy=fetch('https://api.figshare.com/v2/articles/13140251','minafra_preprint_legacy_metadata.json')
    if legacy:
        for file in json.loads(legacy.read_text()).get('files',[]):
            if file['name'].lower().endswith('.pdf'):
                fetch(file['download_url'],'minafra2020_legacy_'+Path(file['name']).name,'Public ChemRxiv legacy preprint, license in archived API metadata')
    fetch('https://pypi.org/pypi/pypdf/json','pypdf_package_metadata.json','Package metadata; BSD-3-Clause package')
    manifest_path.write_text(json.dumps(manifest,indent=2))
    print(f'Archived {len(manifest["files"])} public resources; {len(manifest["failures"])} access failures recorded.')

if __name__=='__main__':main()
