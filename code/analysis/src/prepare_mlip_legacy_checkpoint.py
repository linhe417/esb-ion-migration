"""Remove optimizer and normalize NumPy scalar metadata, preserving every model tensor."""
from pathlib import Path
import collections, hashlib, json
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]

def normalize(x):
    if torch.is_tensor(x): return x
    if isinstance(x,np.generic): return x.item()
    if isinstance(x,np.ndarray): return x.tolist()
    if isinstance(x,dict):
        out = type(x)((k,normalize(v)) for k,v in x.items())
        if hasattr(x,'_metadata'): out._metadata = normalize(x._metadata)
        return out
    if isinstance(x,list): return [normalize(v) for v in x]
    if isinstance(x,tuple): return tuple(normalize(v) for v in x)
    if x is None or isinstance(x,(str,bool,int,float)): return x
    raise TypeError(f'Unexpected metadata object: {type(x)}')

def fingerprint(d):
    h = hashlib.sha256(); n = 0
    for name,tensor in sorted(d.items()):
        if not torch.is_tensor(tensor): continue
        h.update(name.encode()); h.update(str(tensor.dtype).encode()); h.update(str(tuple(tensor.shape)).encode())
        h.update(tensor.detach().contiguous().view(torch.uint8).numpy().tobytes()); n += 1
    return h.hexdigest(),n

def main():
    folder = ROOT/'data/raw/mlip_pilot'
    source = folder/'SSE-VASP-dpa2.pt'; target = folder/'SSE-VASP-dpa2.weights_only.pt'
    allowed = [(np._core.multiarray.scalar,'numpy.core.multiarray.scalar'),np.dtype,
               np.dtypes.Float64DType,np.dtypes.Float32DType,np.dtypes.Int64DType]
    with torch.serialization.safe_globals(allowed):
        loaded = torch.load(source,map_location='cpu',weights_only=True)
    state = loaded['model']; before,n = fingerprint(state)
    torch.save({'model':normalize(state)},target)
    check = torch.load(target,map_location='cpu',weights_only=True)['model']
    after,n2 = fingerprint(check)
    if before != after or n != n2: raise RuntimeError('Model tensors changed')
    extra = normalize(state.get('_extra_state',{}))
    (folder/'checkpoint_extra_state.json').write_text(json.dumps(extra,indent=2))
    record = {'source_path':str(source.relative_to(ROOT)),
              'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
              'derived_path':str(target.relative_to(ROOT)),
              'derived_sha256':hashlib.sha256(target.read_bytes()).hexdigest(),
              'model_tensor_sha256_before':before,'model_tensor_sha256_after':after,
              'model_tensor_count':n,'all_model_tensors_bitwise_preserved':True,
              'operation':'drop optimizer; normalize NumPy scalar/array metadata to Python scalars/lists; no model tensor changes',
              'inference_validated':False}
    (folder/'weights_only_conversion.json').write_text(json.dumps(record,indent=2))
    print(json.dumps(record,indent=2))

if __name__ == '__main__': main()
