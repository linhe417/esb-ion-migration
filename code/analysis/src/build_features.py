"""Cheap composition fractions and measured cell metadata; no target-derived features."""
import numpy as np
import pandas as pd
from common import OUT, composition

def build(df, mode='composition_cell'):
    parsed=[composition(f) for f in df['Reduced Composition']]
    # Vocabulary has no label information; use a fixed periodic-table symbol list.
    elements='H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U'.split()
    features=pd.DataFrame([{f'fraction_{e}':c.get(e,0)/sum(c.values()) for e in elements} for c in parsed],index=df.index)
    if mode!='composition':
        for col in ['a','b','c','alpha','beta','gamma','Space group #']:
            features[col]=pd.to_numeric(df[col],errors='coerce')
    return features

if __name__=='__main__':
    d=pd.read_csv(OUT/'cleaned_dataset.csv'); build(d).to_csv(OUT/'features.csv',index=False)
