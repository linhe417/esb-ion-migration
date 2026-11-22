"""Inspect the public ZIP directory with exact HTTP ranges, not a full download."""
from pathlib import Path
import io,json,zipfile,subprocess,hashlib,collections
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'data/raw/source_access_20261106'

class RangeFile(io.RawIOBase):
    def __init__(self,url,size):self.url=url;self.size=size;self.pos=0;self.total=0
    def readable(self):return True
    def seekable(self):return True
    def tell(self):return self.pos
    def seek(self,n,whence=0):
        self.pos=n if whence==0 else self.pos+n if whence==1 else self.size+n
        return self.pos
    def read(self,n=-1):
        if n<0:n=self.size-self.pos
        n=min(n,self.size-self.pos)
        if not n:return b''
        if n>3000000:raise ValueError('large range refused')
        start=self.pos;end=start+n-1
        dest=BASE/f'aissquare_range_{start}_{end}.bin';header=dest.with_suffix('.headers')
        if not dest.exists():
            r=subprocess.run(['curl','-sSL','--fail','--range',f'{start}-{end}','--max-filesize','3000000','--max-time','45','-D',str(header),self.url,'-o',str(dest)],capture_output=True,text=True)
            if r.returncode:raise RuntimeError(r.stderr[-150:])
            if dest.stat().st_size!=n or f'bytes {start}-{end}/{self.size}' not in header.read_text().lower():
                dest.unlink(missing_ok=True);raise RuntimeError('range response mismatch')
        data=dest.read_bytes();self.pos+=len(data);self.total+=len(data);return data

def main():
    records=json.loads((BASE/'aissquare_metadata.json').read_text())
    data=records[0]['body']['data'];file=data['files'][0]
    remote=RangeFile(file['downloadLink'],file['size'])
    with zipfile.ZipFile(remote) as z:
        members=[{'name':x.filename,'bytes':x.file_size,'compressed_bytes':x.compress_size} for x in z.infolist()]
        counts=collections.Counter(Path(x['name']).name for x in members if not x['name'].endswith('/'))
        preview=[]
        for x in z.infolist():
            if x.file_size<100000 and Path(x.filename).name.lower() in ['readme.md','readme','readme.txt','type_map.raw']:
                if len(preview)>=5:break
                payload=z.read(x);preview.append({'name':x.filename,'text':payload.decode(errors='replace')[:5000]})
    report={'archive_name':file['fileName'],'archive_bytes':file['size'],'license':data['license'],
            'public_file_url_without_query':file['downloadLink'].split('?')[0],
            'range_bytes_downloaded':remote.total,'member_count':len(members),
            'basename_counts':dict(counts),'members':members,'small_text_previews':preview,
            'full_archive_downloaded':False}
    (BASE/'aissquare_archive_directory.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k!='members'},ensure_ascii=False,indent=2)[:10000])
    print('first members:',json.dumps(members[:18],ensure_ascii=False))
if __name__=='__main__':main()
