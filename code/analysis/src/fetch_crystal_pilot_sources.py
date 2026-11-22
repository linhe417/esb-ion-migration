"""Archive public publisher supplements for the small crystal pilot (local use)."""
from pathlib import Path
import concurrent.futures, hashlib, json, subprocess, sys
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'data/raw/crystal_pilot_sources'
DOIS = ['10.1021/acs.inorgchem.7b00751', '10.1021/cm3011315',
        '10.1021/acs.chemmater.8b00266', '10.1021/acs.chemmater.8b03175',
        '10.1021/acsaem.0c00147']

def fetch(url, name):
    path = OUT / name
    if not path.exists():
        tmp = path.with_suffix(path.suffix + '.part')
        p = subprocess.run(['curl', '-sSL', '--fail', '--max-time', '40',
                            '--max-filesize', '20000000', url, '-o', str(tmp)],
                           capture_output=True, text=True)
        if p.returncode:
            tmp.unlink(missing_ok=True)
            return {'url': url, 'error': p.stderr[-200:]}
        tmp.rename(path)
    return {'url': url, 'path': str(path.relative_to(ROOT)),
            'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}

def one(doi):
    key = doi.split('/')[-1]
    recs = []
    listing = fetch('https://api.figshare.com/v2/articles?resource_doi=' + quote(doi, safe=''), key + '_index.json')
    recs.append(listing)
    if 'path' not in listing: return recs
    for item in json.loads((ROOT / listing['path']).read_text()):
        meta = fetch(item['url'], key + '_' + str(item['id']) + '.json')
        recs.append(meta)
        if 'path' not in meta: continue
        data = json.loads((ROOT / meta['path']).read_text())
        for f in data.get('files', []):
            if Path(f['name']).suffix.lower() in ('.pdf', '.cif', '.zip'):
                r = fetch(f['download_url'], key + '_' + Path(f['name']).name)
                r['license'] = data.get('license')
                r['article_doi'] = doi
                recs.append(r)
    return recs

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if '--metadata-only' in sys.argv:
        targets = [('cfy','10.1021/acs.inorgchem.7b00751'),
                   ('wyu','10.1016/j.jssc.2009.05.020'),
                   ('mtn','10.1021/acs.chemmater.8b00266')]
        def metadata(item):
            key, doi = item
            return fetch('https://api.crossref.org/works/' + quote(doi,safe=''), key+'_crossref_primary_metadata.json')
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            records = list(pool.map(metadata, targets))
        (OUT/'primary_metadata_manifest.json').write_text(json.dumps(records,indent=2))
        for item in records:
            print(item.get('path',item.get('error')))
        return
    records = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        for doi, result in zip(DOIS, pool.map(one, DOIS)):
            records.extend(result)
            print(doi, 'files', sum('path' in r for r in result), 'errors', sum('error' in r for r in result), flush=True)
    (OUT / 'manifest.json').write_text(json.dumps(records, ensure_ascii=False, indent=2))

if __name__ == '__main__': main()
