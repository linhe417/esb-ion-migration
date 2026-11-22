"""Download pinned public data; never overwrite an existing raw file."""
import hashlib, json, subprocess, zipfile
from datetime import datetime, timezone
from common import ROOT, RAW, SHA

def fetch(url, path):
    if not path.exists():
        subprocess.run(['curl','-sSL','--fail','--max-time','120',url,'-o',str(path)], check=True)

def main():
    RAW.mkdir(parents=True, exist_ok=True)
    archive = RAW/'obelix_4eaac889.zip'
    url = f'https://codeload.github.com/NRC-Mila/OBELiX/zip/{SHA}'
    fetch(url, archive)
    target = RAW/'obelix'; target.mkdir(exist_ok=True)
    paths = ['data/downloads/all.csv','data/downloads/train.csv','data/downloads/test.csv',
             'data/downloads/all_cifs.zip','LICENSE.txt','README.md']
    records = []
    with zipfile.ZipFile(archive) as z:
        for p in paths:
            dest = target/PathName(p)
            payload = z.read(f'OBELiX-{SHA}/{p}')
            if dest.exists():
                if dest.read_bytes() != payload: raise RuntimeError(f'Raw file changed: {dest}')
            else: dest.write_bytes(payload)
            records.append({'path':str(dest.relative_to(ROOT)), 'source_url':f'https://raw.githubusercontent.com/NRC-Mila/OBELiX/{SHA}/{p}',
                            'sha256':hashlib.sha256(payload).hexdigest(), 'license':'CC-BY-4.0 (repository)', 'commit':SHA})
    manifest = RAW/'download_manifest.json'
    if not manifest.exists(): manifest.write_text(json.dumps({'retrieved_utc':datetime.now(timezone.utc).isoformat(),'files':records},indent=2))
    fetch('https://data.caltech.edu/records/23mvv-6gk43/files/ionic_conductivity_database.csv',RAW/'mchaffie_conductivity.csv')
    print(f'Pinned OBELiX {SHA}; {len(records)} source files ready.')

def PathName(p): return p.rsplit('/',1)[-1]
if __name__ == '__main__': main()
