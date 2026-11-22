"""Extract Kahle, Marcolongo & Marzari (EES 2020) first-principles MD results from the AiiDA export data.json
(78 MB slice of screening.aiida, Materials Cloud 10.24435/materialscloud:vg-ya, CC BY 4.0).

Output: experiments/kahle_c2/{structures/*.cif, diffusion.csv, structures.csv}
Run: experiments/feature_venv/bin/python -W ignore -m src.kahle_extract
Mapping: diffusion ArrayData <-create- msd calcfunction <-input- concatenated trajectory (temperature) ;
         walk provenance upward from the trajectory until a node of group 'starting_structures' is reached.
"""
import collections
import json
import re

import ase.io
import numpy as np
import pandas as pd
from ase import Atoms

from .common import ROOT

SRC = ROOT/'data/external/kahle2020/data.json'
OUT = ROOT/'experiments/kahle_c2'


def main():
    (OUT/'structures').mkdir(parents=True, exist_ok=True)
    s = SRC.read_text(); dec = json.JSONDecoder()

    def value_at(key):
        i = s.index(f'"{key}"'); j = s.index(':', i) + 1
        while s[j] in ' \n': j += 1
        return dec.raw_decode(s, j)[0]
    groups, exp, links, extras = value_at('groups_uuid'), value_at('export_data'), value_at('links_uuid'), value_at('node_extras')
    N = exp['Node']; uuid2pk = {v['uuid']: pk for pk, v in N.items()}
    G = {g['label']: g['uuid'] for g in exp['Group'].values()}
    start = set(groups[G['starting_structures']]); diff = groups[G['diffusion_coefficients']]
    parents = collections.defaultdict(list)
    for l in links: parents[l['output']].append((l['input'], l['type'], l['label']))
    # which node attributes are needed
    def ancestors_until_start(u, maxdepth=14):
        seen, frontier = {u}, [u]
        for _ in range(maxdepth):
            nxt = []
            for x in frontier:
                for p, _, _ in parents.get(x, []):
                    if p in start: return p
                    if p not in seen: seen.add(p); nxt.append(p)
            frontier = nxt
        return None
    rows = []
    for du in diff:
        creators = [p for p, t, _ in parents[du] if t == 'create']
        traj = [p for c in creators for p, t, _ in parents.get(c, []) if N.get(uuid2pk.get(p), {}).get('node_type', '').startswith('data.array.trajectory')]
        rows.append({'diff_uuid': du, 'diff_pk': uuid2pk[du], 'label': N[uuid2pk[du]].get('label'),
                     'traj_uuid': traj[0] if traj else None, 'start_uuid': ancestors_until_start(traj[0] if traj else du)})
    need = {r['diff_pk'] for r in rows} | {uuid2pk[r['traj_uuid']] for r in rows if r['traj_uuid']} | {uuid2pk[u] for u in start}
    i = s.index('"node_attributes"'); j = s.index('{', i) + 1; attrs = {}
    pat = re.compile(r'\s*"(\d+)"\s*:\s*')
    while len(attrs) < len(need):
        m = pat.match(s, j)
        if not m: break
        pk = m.group(1); obj, j = dec.raw_decode(s, m.end())
        if pk in need:
            if pk in {uuid2pk[r['traj_uuid']] for r in rows if r['traj_uuid']}:
                obj = {k: v for k, v in obj.items() if not isinstance(v, (list, dict)) or k in ('symbols',)}
            attrs[pk] = obj
        while s[j] in ' ,\n': j += 1
        if s[j] == '}': break
    for r in rows:
        a = attrs.get(r['diff_pk'], {}); li = a.get('Li', {})
        r.update(D_cm2_s=li.get('diffusion_mean_cm2_s'), D_sem=li.get('diffusion_sem_cm2_s'), D_std=li.get('diffusion_std_cm2_s'),
                 n_traj=a.get('nr_of_trajectories'), fit_window_dt=(a.get('t_start_fit_dt'), a.get('t_end_fit_dt')),
                 timestep_fs=a.get('timestep_fs'))
        if r['traj_uuid']:
            t = attrs.get(uuid2pk[r['traj_uuid']], {})
            r.update(T_K=t.get('temperature_thermostat'), sim_time_ps=(t.get('sim_time_fs') or np.nan)/1000)
    D = pd.DataFrame(rows)
    srows = []
    for u in start:
        a = attrs[uuid2pk[u]]; kinds = {k['name']: k['symbols'][0] for k in a['kinds']}
        sym = [kinds[x['kind_name']] for x in a['sites']]; pos = [x['position'] for x in a['sites']]
        at = Atoms(symbols=sym, positions=pos, cell=a['cell'], pbc=True)
        name = uuid2pk[u]; ase.io.write(OUT/'structures'/f'k{name}.cif', at, format='cif')
        src = (extras.get(uuid2pk[u]) or {}).get('source', {})
        srows.append({'start_uuid': u, 'name': f'k{name}', 'formula': at.get_chemical_formula(mode='hill', empirical=True),
                      'n_atoms': len(at), 'n_Li': sym.count('Li'), 'source_db': src.get('db_name'), 'source_id': src.get('id')})
    S = pd.DataFrame(srows)
    D = D.merge(S[['start_uuid', 'name', 'formula']], on='start_uuid', how='left')
    D.to_csv(OUT/'diffusion.csv', index=False); S.to_csv(OUT/'structures.csv', index=False)
    print('diffusion rows', len(D), '| mapped to a starting structure', int(D.name.notna().sum()), '| with T', int(D.T_K.notna().sum()))
    print('temperatures', D.T_K.value_counts().sort_index().to_dict())
    print('structures', len(S), '| with >=1 diffusion', D.name.nunique(), '| sources', S.source_db.value_counts().to_dict())
    print(D.groupby('name').T_K.apply(lambda x: tuple(sorted(x.dropna()))).value_counts().head(8).to_dict())


if __name__ == '__main__':
    main()
