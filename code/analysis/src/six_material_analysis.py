"""Transport analysis for the six-material MD: MSD -> D -> sigma (Nernst-Einstein) -> Arrhenius.

MSD: averaged over Li atoms and all time origins (lags up to half the trajectory).
D: slope/6 of MSD over lags in [20%, 50%] of the trajectory (diffusive window); uncertainty from
   3 equal time blocks (each block analysed the same way), reported as the block standard error.
sigma = n e^2 D / (kB T), n = N_Li / V  (tracer, Haven ratio = 1 assumed; ignores ion correlation).
Arrhenius: ln(sigma T) vs 1/T, weighted least squares, extrapolated to 300 K. Runs whose final MSD
is below 5 A^2 are flagged 'insufficient hopping' and excluded from fits.
Works on finished runs (Li_unwrapped.npz) and on partial ones (Li_unwrapped_partial.npz, flagged).
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
DIRS=[ROOT/'data/processed/six_material_study/md/runs',ROOT/'data/processed/six_material_study/md_garnet/runs']
OUT=ROOT/'data/processed/six_material_study/analysis'
KB=8.617333e-5;E=1.602176634e-19;KBJ=1.380649e-23
FRAME_PS=0.02


def msd(x):
    """x: frames x atoms x 3 (unwrapped). Window-averaged MSD for lags 1..n/2."""
    n=len(x);lags=np.arange(1,max(2,n//2));out=np.empty(len(lags))
    for k,l in enumerate(lags):out[k]=np.mean(np.sum((x[l:]-x[:-l])**2,axis=2))
    return lags*FRAME_PS,out


def diffusion(x):
    t,m=msd(x);lo,hi=int(.4*len(t)),len(t)   # lags 20-50% of the trajectory
    if hi-lo<5:return np.nan,t,m
    slope=np.polyfit(t[lo:hi],m[lo:hi],1)[0];return slope/6.,t,m   # A^2/ps


def cell_volume(run):
    """Volume from the starting extxyz header (Lattice=\"...\"); the MD is fixed-cell."""
    import re
    base=run.name.rsplit('_',1)[0];f=run.parent.parent/'structures'/(base+'.extxyz')
    lat=np.array(re.search(r'Lattice="([^"]+)"',f.read_text().splitlines()[1]).group(1).split(),float).reshape(3,3)
    return float(abs(np.linalg.det(lat)))


def analyse_run(path):
    done=(path/'Li_unwrapped.npz').exists()
    z=np.load(path/('Li_unwrapped.npz' if done else 'Li_unwrapped_partial.npz'))
    x=z['Li_positions_A'];name=path.name;T=float(name.rsplit('_',1)[1][:-1])
    meta=json.loads((path/'done.json').read_text()) if done else {}
    D,t,m=diffusion(x)
    blocks=[diffusion(b)[0] for b in np.array_split(x,3)] if len(x)>=300 else []
    blocks=[b for b in blocks if np.isfinite(b)]
    dD=float(np.std(blocks,ddof=1)/np.sqrt(len(blocks))) if len(blocks)>=2 else np.nan
    if done:V=float(z['volume_A3']);nli=int(z['n_Li'])
    else:V=cell_volume(path);nli=x.shape[1]   # NVT: volume equals the starting cell
    sigma=lambda d:nli/(V*1e-30)*E**2*(d*1e-8)/(KBJ*T) if np.isfinite(V) else np.nan   # A^2/ps -> m^2/s is 1e-8
    return {'run':name,'material_config':name.rsplit('_',1)[0],'T_K':T,'complete':done,'production_ps':round(len(x)*FRAME_PS,2),
        'final_MSD_A2':float(m[-1]) if len(m) else np.nan,'D_A2_per_ps':D,'D_stderr':dD,'D_cm2_s':D*1e-4,
        'sigma_S_cm':sigma(D)/100 if np.isfinite(D) else np.nan,'hopping_sufficient':bool(len(m) and m[-1]>=5.)}


def arrhenius(df):
    rows=[]
    for mc,g in df[df.complete&df.hopping_sufficient&df.sigma_S_cm.gt(0)].groupby('material_config'):
        if len(g)<2:continue
        x=1/g.T_K.to_numpy();y=np.log(g.sigma_S_cm.to_numpy()*g.T_K.to_numpy())
        b,a=np.polyfit(x,y,1);Ea=-b*KB;s300=np.exp(a+b/300.)/300.
        rows.append({'material_config':mc,'n_T':len(g),'Ea_eV':Ea,'sigma_300K_S_cm':s300,'T_range':f'{g.T_K.min():.0f}-{g.T_K.max():.0f} K'})
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    runs=[p for d in DIRS if d.exists() for p in sorted(d.iterdir()) if (p/'Li_unwrapped.npz').exists() or (p/'Li_unwrapped_partial.npz').exists()]
    df=pd.DataFrame([analyse_run(p) for p in runs]);df.to_csv(OUT/'run_transport.csv',index=False)
    ar=arrhenius(df) if len(df) else pd.DataFrame();ar.to_csv(OUT/'arrhenius.csv',index=False)
    pd.set_option('display.width',220)
    print(df.to_string(index=False,float_format=lambda v:f'{v:.3g}'));print();print(ar.to_string(index=False,float_format=lambda v:f'{v:.3g}'))


if __name__=='__main__':main()
