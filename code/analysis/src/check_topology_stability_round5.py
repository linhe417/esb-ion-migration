"""Posthoc numerical checks on deterministic chemistry-stratified cases, no label selection."""
import json
import numpy as np
import pandas as pd
from .common import ROOT
from .origin_invariance_round4 import read_ordered,translated
from .periodic_topology_round5 import geometry_features,CANDIDATES


def main():
    out=ROOT/'experiments/periodic_topology_round5'
    data=pd.read_csv(out/'cohort_features.csv')
    selection=data.sort_values('name').groupby('chemistry_class',sort=True).head(3)
    protocol={'status':'posthoc numerical diagnosis, not new scientific confirmation',
        'selection':'first three names alphabetically per chemistry class, no conductivity-based selection',
        'names':selection.name.tolist(),'grids':[24,32],'origin_shift':[.123,.271,.389]}
    (out/'numerical_check_protocol.json').write_text(json.dumps(protocol,indent=2))
    rows=[]
    for r in selection.itertuples():
        a=read_ordered(ROOT/'data/raw/usmnet_2026/origin_cifs'/(r.name+'.cif'))
        variants=[('native_grid32',a,32),('shifted_grid24',translated(a,np.array(protocol['origin_shift'])),24)]
        for label,b,grid in variants:
            f=geometry_features(b,grid)
            rows.append({'name':r.name,'chemistry_class':r.chemistry_class,'variant':label,
                'r3_relative_change':abs(f['r_3D_A']-r.r_3D_A)/r.r_3D_A,
                **{c+'_change':f[c]-float(getattr(r,c)) for c in CANDIDATES}})
        print(r.name,'numerical check complete',flush=True)
    d=pd.DataFrame(rows);d.to_csv(out/'numerical_stability.csv',index=False)
    print(d.groupby('variant').agg(cases=('name','size'),median_r3_change=('r3_relative_change','median'),
        max_r3_change=('r3_relative_change','max')).to_string())


if __name__=='__main__':main()
