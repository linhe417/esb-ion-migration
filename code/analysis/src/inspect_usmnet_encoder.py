"""Read original HDF5 encoder metadata with bounded HTTP ranges, without executing model code."""
import hashlib,json
import h5py
from .common import ROOT
from .prepare_usmnet_runtime import RangeReader


def main():
    commit='0ffadbcddbd66728a696c03e047f0de71af2de51'
    url=f'https://media.githubusercontent.com/media/menghaoyoung/USMNet/{commit}/pretrained_models/sine_encoder.h5'
    stream=RangeReader(url,286948040)
    with h5py.File(stream,'r') as f:
        config=json.loads(f.attrs['model_config'])
        layers=config['config']['layers']
        report={'source':url,'LFS_expected_sha256':'cd44de9ae4f687a4af753afa2ccb9582e510c0f21dd7853aee609b3eb3d56128',
            'full_file_downloaded':False,'metadata_config':config,
            'layers':[{'name':x['config'].get('name'),'class':x['class_name']} for x in layers],
            'weights':[]}
        for layername in f['model_weights'].attrs.get('layer_names',[]):
            group=f['model_weights'][layername]
            for name in group.attrs.get('weight_names',[]):
                dataset=group[name]
                report['weights'].append({'name':str(name),'shape':list(dataset.shape),'dtype':str(dataset.dtype)})
        report['range_bytes_downloaded']=stream.bytes
    out=ROOT/'experiments/usmnet_encoder_metadata.json'
    out.write_text(json.dumps(report,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k!='metadata_config'},indent=2))


if __name__=='__main__':main()
