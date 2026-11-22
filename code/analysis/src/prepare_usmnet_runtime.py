"""Inspect/extract official TensorFlow runtime wheel with bounded HTTP-range caching.

Headers are unnecessary for inference. Existing feature/MLIP environments stay untouched.
"""
import io
import json
import shutil
import sys
import subprocess
import zipfile
from pathlib import Path
from collections import OrderedDict
from .common import ROOT


class RangeReader(io.RawIOBase):
    def __init__(self,url,size):
        self.url=url;self.size=size;self.pos=0;self.cache=OrderedDict();self.bytes=0;self.chunk=4*1024**2
    def readable(self):return True
    def seekable(self):return True
    def tell(self):return self.pos
    def seek(self,offset,whence=0):
        self.pos=offset if whence==0 else self.pos+offset if whence==1 else self.size+offset
        return self.pos
    def read(self,n=-1):
        if n<0:n=self.size-self.pos
        n=min(n,self.size-self.pos)
        parts=[]
        while n>0:
            block=self.pos//self.chunk
            if block not in self.cache:
                start=block*self.chunk;end=min(self.size,start+self.chunk)-1
                response=subprocess.run(['curl','-sSL','--fail','--max-time','35','--range',f'{start}-{end}',
                    '--max-filesize',str(self.chunk+1024),self.url],capture_output=True)
                if response.returncode:raise RuntimeError(response.stderr.decode(errors='replace')[-200:])
                body=response.stdout
                if len(body)!=end-start+1:raise ValueError('Range length mismatch')
                self.bytes+=len(body);self.cache[block]=body
                while len(self.cache)>2:self.cache.popitem(last=False)
            data=self.cache[block];offset=self.pos-block*self.chunk
            count=min(n,len(data)-offset)
            parts.append(data[offset:offset+count]);self.pos+=count;n-=count
        return b''.join(parts)
    def readinto(self,buffer):
        data=self.read(len(buffer));buffer[:len(data)]=data;return len(data)


def main():
    metadata=ROOT/'experiments/usmnet_runtime_wheel_metadata.json'
    if not metadata.exists():metadata=Path('/private/tmp/tensorflow216_wheel.json')
    meta=json.loads(metadata.read_text())
    remote=RangeReader(meta['url'],meta['size'])
    out=ROOT/'experiments/usmnet_runtime_vendor'
    out.mkdir(parents=True,exist_ok=True)
    (out/'.gitignore').write_text('*\n')
    with zipfile.ZipFile(remote) as archive:
        files=[x for x in archive.infolist() if not x.is_dir()]
        runtime=[x for x in files if not x.filename.startswith('tensorflow/include/')]
        size=sum(x.file_size for x in runtime)
        report={'wheel':meta['filename'],'official_url':meta['url'],'official_full_wheel_sha256':meta['digests']['sha256'],
            'runtime_bytes':size,'all_uncompressed_bytes':sum(x.file_size for x in files),
            'largest_files':[{'name':x.filename,'bytes':x.file_size} for x in sorted(files,key=lambda x:x.file_size,reverse=True)[:8]],
            'inference_exclusion':'tensorflow/include/ only','extracted':False}
        print(json.dumps(report,indent=2),flush=True)
        if '--extract' in sys.argv:
            free=shutil.disk_usage(out).free
            if free<size+150*1024**2:raise RuntimeError(f'Insufficient space: need {size+150*1024**2}, available {free}')
            for i,member in enumerate(runtime):
                path=out/member.filename
                if not path.resolve().is_relative_to(out.resolve()):raise ValueError('Unsafe member path')
                path.parent.mkdir(parents=True,exist_ok=True)
                with archive.open(member) as src,path.open('wb') as dst:shutil.copyfileobj(src,dst,length=1024**2)
                if i%1000==0:print('runtime files',i,'/',len(runtime),flush=True)
            report['extracted']=True
        report['downloaded_range_bytes']=remote.bytes
    dest=ROOT/'experiments/usmnet_runtime_wheel_receipt.json'
    dest.write_text(json.dumps(report,indent=2))


if __name__=='__main__':main()
