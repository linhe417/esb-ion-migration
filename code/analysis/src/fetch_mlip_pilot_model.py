"""Download the public AI Square checkpoint; inspect ZIP metadata without unpickling."""
from pathlib import Path
import hashlib, json, subprocess, zipfile

ROOT = Path(__file__).resolve().parents[1]

def main():
    source = ROOT/'data/raw/source_access_20261106/aissquare_model_metadata.json'
    data = json.loads(source.read_text())[0]['body']['data']
    f = data['files'][0]
    output = ROOT/'data/raw/mlip_pilot'; output.mkdir(exist_ok=True)
    target = output/f['fileName']
    if not target.exists():
        temp = target.with_suffix('.pt.part')
        subprocess.run(['curl','-sSL','--fail','--max-time','180','--max-filesize','150000000',
                        f['downloadLink'],'-o',str(temp)],check=True)
        if temp.stat().st_size != f['size']: raise ValueError('Downloaded model size mismatch')
        temp.rename(target)
    record = {'path':str(target.relative_to(ROOT)), 'name':f['fileName'], 'bytes':target.stat().st_size,
              'sha256':hashlib.sha256(target.read_bytes()).hexdigest(), 'license':data['license'],
              'url':f['downloadLink'], 'page':'https://www.aissquare.com/models/detail?pageType=models&name=SSE-VASP-dpa2&id=266',
              'runtime_available':False, 'model_executed':False,
              'notes':'Downloaded related public checkpoint; compatibility and exact equivalence to paper results not established'}
    if zipfile.is_zipfile(target):
        with zipfile.ZipFile(target) as z:
            record['archive_members']=[{'name':a.filename,'bytes':a.file_size} for a in z.infolist()]
            record['archive_has_torchscript_code'] = any('/code/' in a.filename for a in z.infolist())
            record['format_note'] = 'PyTorch training checkpoint archive; direct ASE loading/version compatibility unverified; may require freezing to .pth'
            # JSON extra files are safe text; never unpickle or execute archive code.
            for a in z.infolist():
                if a.filename.endswith('.json') and a.file_size < 1000000:
                    (output/Path(a.filename).name).write_bytes(z.read(a))
    (output/'model_manifest.json').write_text(json.dumps(record,ensure_ascii=False,indent=2))
    print(json.dumps({k:v for k,v in record.items() if k!='archive_members'},indent=2))

if __name__=='__main__': main()
