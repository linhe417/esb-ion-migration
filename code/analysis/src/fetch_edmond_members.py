"""Read only small tabular/code members of a public 299 MB ZIP using HTTP ranges."""
import io,json,subprocess,hashlib,zipfile
from pathlib import Path
from common import ROOT,RAW

BASE=RAW/'new_sources';CACHE=BASE/'edmond_ranges';MEMBERS=BASE/'edmond_members'

class RemoteFile(io.RawIOBase):
    def __init__(self,url,size):self.url=url;self.size=size;self.pos=0;self.ranges=[]
    def seekable(self):return True
    def readable(self):return True
    def tell(self):return self.pos
    def seek(self,offset,whence=0):
        self.pos=offset if whence==0 else self.pos+offset if whence==1 else self.size+offset
        return self.pos
    def read(self,n=-1):
        if n<0:n=self.size-self.pos
        n=min(n,self.size-self.pos)
        if n==0:return b''
        if n>5000000:raise ValueError('Refusing large range read')
        start=self.pos;end=start+n-1;dest=CACHE/f'{start}-{end}.bin';header=dest.with_suffix('.headers')
        if not dest.exists():
            temp=dest.with_suffix('.part')
            result=subprocess.run(['curl','-sSL','--fail','--range',f'{start}-{end}','--max-filesize','5000000','--max-time','45',
                '-D',str(header),self.url,'-o',str(temp)],capture_output=True,text=True)
            if result.returncode:raise RuntimeError(result.stderr[-300:])
            data=temp.read_bytes()
            if len(data)!=n or f'bytes {start}-{end}/{self.size}' not in header.read_text(errors='replace').lower():
                raise RuntimeError('Server did not return exact requested byte range; no partial data accepted')
            temp.rename(dest)
        data=dest.read_bytes()
        self.ranges.append({'range':[start,end],'path':str(dest.relative_to(ROOT)),'sha256':hashlib.sha256(data).hexdigest()})
        self.pos+=len(data);return data

def main():
    CACHE.mkdir(exist_ok=True);MEMBERS.mkdir(exist_ok=True)
    meta=json.loads((BASE/'balzat2026_edmond_metadata.json').read_text())
    version=meta['data']['latestVersion'];file=version['files'][0]['dataFile']
    remote=RemoteFile('https://edmond.mpg.de/api/access/datafile/'+str(file['id']),file['filesize'])
    rows=[]
    with zipfile.ZipFile(remote) as z:
        for item in z.infolist():
            name=item.filename.lower()
            selected=(not item.is_dir() and item.file_size<3000000 and
                (name.endswith('.py') or name.endswith('readme.md') or '/raw data/eis/' in name))
            # The archive contains many individual measurement traces. Only enumerate
            # everything on the first pass; download chosen tables explicitly later.
            if '--list-only' in __import__('sys').argv:selected=False
            row={'name':item.filename,'uncompressed_bytes':item.file_size,'compressed_bytes':item.compress_size,'crc32':item.CRC,'selected':selected}
            if selected:
                dest=MEMBERS/item.filename
                if not dest.resolve().is_relative_to(MEMBERS.resolve()):raise ValueError('Unsafe ZIP path')
                dest.parent.mkdir(parents=True,exist_ok=True)
                if not dest.exists():dest.write_bytes(z.read(item))
                row['local_path']=str(dest.relative_to(ROOT));row['sha256']=hashlib.sha256(dest.read_bytes()).hexdigest()
            rows.append(row)
    out={'source_doi':'10.17617/3.PA07LU','source_archive_bytes':remote.size,'license':version.get('license'),
        'range_reads':remote.ranges,'members':rows,'note':'Original payloads retained. ZIP CRC verified on read; byte ranges checked against Content-Range.'}
    (BASE/'edmond_member_manifest.json').write_text(json.dumps(out,indent=2))
    print(json.dumps({'archive_bytes':remote.size,'selected_members':sum(r['selected'] for r in rows),'members':len(rows),
        'range_bytes_read':sum(r['range'][1]-r['range'][0]+1 for r in remote.ranges),'selected_names':[r['name'] for r in rows if r['selected']]},indent=2))

if __name__=='__main__':main()
