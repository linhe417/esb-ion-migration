"""Small, source-audited crystal-to-experimental-conductivity demonstration.

Run: python3 -m src.crystal_pilot. No target or primary master table is edited.
Dependencies: numpy, pandas, sklearn, matplotlib and ASE (experiments/vendor).
"""
from pathlib import Path
import collections, hashlib, json, os, re, sys, warnings
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'experiments/vendor'))
from ase.io import read
from ase.data import atomic_masses, atomic_numbers

RAW = ROOT / 'data/raw/crystal_pilot_sources'
OUT = ROOT / 'data/processed/crystal_pilot'
STRUCT = OUT / 'structures'
EXP = ROOT / 'experiments/crystal_pilot'
KEYS = ['cfy', 'kmv', 'mtn', 'deu', 'usu', 'wyu', 'opo', '9wf']
CORE = KEYS[:6]
FEATURES = ['volume_per_atom_A3', 'Li_number_density_A3', 'density_g_cm3',
            'Li_site_mean_occupancy', 'Li_anion_nearest_mean_A',
            'Li_anion_nearest_std_A', 'Li_Li_candidate_nearest_mean_A']

def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def extract_phase(source, dest, gsas=False):
    """Preserve a single structural data block; exclude GSAS profile syntax.

    The publisher originals remain intact. ASE parses all blocks before choosing
    an index, so unrelated impurity/profile blocks must be omitted explicitly.
    """
    blocks = re.split(r'(?m)(?=^data_)', source.read_text())
    block = next(b for b in blocks if '_atom_site_fract_x' in b and '_cell_length_a' in b)
    if gsas: block = block.split('# MOLECULAR GEOMETRY')[0]
    dest.write_text('# Structural block extracted verbatim from ' + source.name + '\n' + block)
    return {'source_path': str(source.relative_to(ROOT)), 'source_sha256': digest(source),
            'operation': 'first atomic structural data block; GSAS geometry/profile omitted' if gsas
                         else 'first atomic structural data block; other compounds omitted'}

def prepare_structures():
    STRUCT.mkdir(parents=True, exist_ok=True)
    origins = {}
    # Manual transcription of Table S1, ic7b00751_si_001.pdf, page S2.
    cfy = '''data_Li2P2S6_table_S1
_cell_length_a 11.1156
_cell_length_b 7.0070
_cell_length_c 6.5251
_cell_angle_alpha 90
_cell_angle_beta 125.5717
_cell_angle_gamma 90
_symmetry_Int_Tables_number 12
_symmetry_space_group_name_H-M 'C 2/m'
loop_
_atom_site_type_symbol
_atom_site_label
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
Li Li1 0 0.2407 0 1
P P1 0.6539 0.5 0.5806 1
S S1 0.5 0.2788 0.5 1
S S2 0.6978 0.5 0.3261 1
S S3 0.3192 0 0.9385 1
'''
    (STRUCT / 'cfy.cif').write_text('# Manual primary Table S1 transcription; uncertainties omitted.\n' + cfy)
    p = RAW / 'acs.inorgchem.7b00751_ic7b00751_si_001.pdf'
    origins['cfy'] = {'source_path': str(p.relative_to(ROOT)), 'source_sha256': digest(p),
                      'operation': 'Table S1 page S2 manual transcription; reported space group 12'}
    for k, f, gsas in [
        ('kmv', 'cm3011315_cm3011315_si_002.cif', False),
        ('deu', 'acs.chemmater.8b03175_cm8b03175_si_003.cif', True),
        ('usu', 'acs.chemmater.8b03175_cm8b03175_si_005.cif', True),
        ('mtn', 'acs.chemmater.8b00266_cm8b00266_si_002_extracted/Li10GeP2S12.cif', False),
    ]:
        origins[k] = extract_phase(RAW / f, STRUCT / (k + '.cif'), gsas)
    for k in ['wyu', 'opo', '9wf']:
        p = ROOT / 'data/processed/unified/structures' / (k + '.cif')
        (STRUCT / (k + '.cif')).write_bytes(p.read_bytes())
        origins[k] = {'source_path': str(p.relative_to(ROOT)), 'source_sha256': digest(p),
                      'operation': 'unchanged OBELiX release; upstream unperturbed/non-close, primary pair unverified'}
    return origins

def site_species(atoms):
    occ = atoms.info.get('occupancy', {})
    kinds = atoms.arrays.get('spacegroup_kinds', np.arange(len(atoms)))
    return [occ.get(str(int(kind)), {symbol: 1.0}) for symbol, kind in
            zip(atoms.get_chemical_symbols(), kinds)]

def descriptors(atoms):
    species = site_species(atoms)
    n = collections.Counter()
    for s in species: n.update(s)
    total = sum(n.values())
    li = np.array([s.get('Li', 0.0) for s in species])
    anion = np.array([sum(s.get(e, 0.0) for e in ['O', 'S', 'Se', 'F', 'Cl', 'Br', 'I']) for s in species])
    idx = np.flatnonzero(li > 0)
    # Average crystallographic candidate sites, not simultaneously occupied atoms.
    distances = atoms.get_all_distances(mic=True)
    np.fill_diagonal(distances, np.inf)
    li_nn = distances[np.ix_(idx, idx)].min(axis=1)
    an_nn = distances[np.ix_(idx, np.flatnonzero(anion > 0))].min(axis=1)
    w = li[idx]
    mean = np.average(an_nn, weights=w)
    volume = atoms.get_volume()
    mass = sum(atomic_masses[atomic_numbers[e]] * v for e, v in n.items())
    f = {'volume_per_atom_A3': volume / total, 'Li_number_density_A3': n['Li'] / volume,
         'density_g_cm3': mass * 1.66053906660 / volume,
         'Li_site_mean_occupancy': float(w.mean()),
         'Li_anion_nearest_mean_A': float(mean),
         'Li_anion_nearest_std_A': float(np.sqrt(np.average((an_nn - mean)**2, weights=w))),
         'Li_Li_candidate_nearest_mean_A': float(np.average(li_nn, weights=w))}
    audit = {'cell_volume_A3': volume, 'expanded_candidate_sites': len(atoms),
             'occupancy_weighted_atoms': total, 'occupancy_weighted_composition_json': json.dumps(n, sort_keys=True),
             'contains_partial_or_mixed_occupancy': any(len(s) != 1 or abs(sum(s.values()) - 1) > 1e-8 for s in species),
             'minimum_candidate_site_distance_A': float(distances.min())}
    return f, audit

def main():
    from sklearn.base import clone
    from sklearn.dummy import DummyRegressor
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import LeaveOneGroupOut
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    OUT.mkdir(parents=True, exist_ok=True); EXP.mkdir(parents=True, exist_ok=True)
    origins = prepare_structures()
    master = pd.read_csv(ROOT / 'data/processed/unified/measurement_records.csv').fillna('').set_index('record_id')
    rows, warning_rows = [], []
    for k in KEYS:
        row = master.loc['obelix:' + k]
        p = STRUCT / (k + '.cif')
        with warnings.catch_warnings(record=True) as caught:
            atoms = read(p, index=0)
        for w in caught: warning_rows.append({'record_id': 'obelix:' + k, 'warning': str(w.message)})
        feature, audit = descriptors(atoms)
        comp = json.loads(row.stoichiometry_json)
        actual = json.loads(audit['occupancy_weighted_composition_json'])
        tv = sum(abs(actual.get(e, 0)/sum(actual.values()) - comp.get(e, 0)/sum(comp.values()))
                 for e in set(actual) | set(comp)) / 2
        sigma = float(row.sigma_value_S_cm)
        label = 'OBELiX table; primary numeric value not yet independently confirmed'
        temp = None; struct_temp = None; notes = ''; pair_verified = False
        if k == 'mtn':
            sigma = 7.6e-3
            label = 'Primary cm8b00266 SI Table S8: 7.6(3) mS/cm; Table S5 rounded to 8 mS/cm'
            notes = 'Master 24.6 mS/cm conflicts with primary SI; pilot-only override, master preserved'
            pair_verified = True
        if k in ['deu', 'usu']:
            label = 'Primary cm8b03175 SI Table S15; measurement at 303 K (Figure S14)'
            temp = 303.0; pair_verified = True
            notes = 'Nominal vs refined stoichiometry differ slightly; selected RT CIF, not 10 K CIF'
        if k == 'kmv':
            temp = 293.15; pair_verified = True
            label = 'Primary ACS article abstract: 7e-5 S/cm at 20 C; impedance spectroscopy'
            struct_temp = 193.0
            notes = 'Primary compound1 CIF at 193 K; transport at 293.15 K, not normalized to 298 K'
        if k == 'cfy': notes = 'Primary SI Table S1 structure at room temperature; label still from OBELiX'
        if k == 'wyu': notes = 'Tetragonal LLZO; retain bulk conductivity label, not grain-boundary value; primary CIF pair unverified'
        if k == 'opo':
            temp = 298.0
            label = 'Primary RSC abstract: DC reversible-cell conductivity 1.2e-4 S/cm'
            notes = 'Separate case: EIS 1.5e-2, PFG-NMR NE estimate 9.3e-3 S/cm; contact resistance matters'
        if k == '9wf':
            label = 'Primary article abstract: ball-milled 0.65 mS/cm, annealed 0.39 mS/cm'
            notes = 'Separate case: crystal refinement and 0.65 mS/cm specimen processing match unverified'
        rows.append({'record_id': 'obelix:' + k, 'formula': row.formula_raw,
                     'composition_id': row.composition_id, 'doi': row.doi_normalized,
                     'leakage_group_id': row.leakage_group_id,
                     'sigma_master_S_cm': float(row.sigma_value_S_cm), 'sigma_pilot_S_cm': sigma,
                     'log10_sigma_pilot': np.log10(sigma), 'measurement_temperature_K_confirmed': temp,
                     'structure_temperature_K_confirmed': struct_temp,
                     'temperature_scope': 'reported RT/near-RT; no common-temperature normalization',
                     'label_evidence': label, 'same_physical_specimen_verified': False,
                     'primary_structure_and_transport_same_publication_verified': pair_verified,
                     'in_pilot_ml': k in CORE, 'notes': notes,
                     'cif_path': str(p.relative_to(ROOT)), 'cif_sha256': digest(p),
                     'nominal_refined_composition_total_variation': tv,
                     **audit, **feature})
        origins[k]['derived_path'] = str(p.relative_to(ROOT)); origins[k]['derived_sha256'] = digest(p)
    d = pd.DataFrame(rows)
    d.to_csv(OUT / 'material_catalog.csv', index=False)
    (OUT / 'structure_provenance.json').write_text(json.dumps(origins, indent=2))
    pd.DataFrame(warning_rows, columns=['record_id', 'warning']).to_csv(OUT / 'parser_warnings.csv', index=False)
    # Fixed models/feature set, no tuning after inspecting held-out labels.
    core = d[d.in_pilot_ml].copy().reset_index(drop=True)
    core[['record_id'] + FEATURES].to_csv(OUT / 'structure_descriptors.csv', index=False)
    x = core[FEATURES].to_numpy(); y = core.log10_sigma_pilot.to_numpy()
    models = {'median_baseline': DummyRegressor(strategy='median'),
              'ridge_structure': make_pipeline(StandardScaler(), Ridge(alpha=10)),
              'random_forest_structure': RandomForestRegressor(n_estimators=128, min_samples_leaf=2,
                                                               max_features=1.0, random_state=2026, n_jobs=1)}
    splits = list(LeaveOneGroupOut().split(x, y, core.leakage_group_id))
    predictions, memberships = [], []
    for fold, (train, test) in enumerate(splits):
        assert not set(core.iloc[train].composition_id) & set(core.iloc[test].composition_id)
        assert not set(core.iloc[train].doi) & set(core.iloc[test].doi)
        for role, inds in [('train', train), ('test', test)]:
            memberships.extend({'fold': fold, 'role': role, 'record_id': core.iloc[i].record_id} for i in inds)
        for name, model in models.items():
            fitted = clone(model).fit(x[train], y[train])
            pred = fitted.predict(x[test])
            for i, value in zip(test, pred):
                predictions.append({'fold': fold, 'model': name, 'record_id': core.iloc[i].record_id,
                                    'true_log10_sigma': y[i], 'predicted_log10_sigma': value,
                                    'predicted_sigma_S_cm': 10**value, 'error_dex': value - y[i]})
    p = pd.DataFrame(predictions)
    p.to_csv(OUT / 'held_out_predictions.csv', index=False)
    pd.DataFrame(memberships).to_csv(OUT / 'fold_membership.csv', index=False)
    metrics = []
    for name, part in p.groupby('model'):
        per_group = part.merge(core[['record_id', 'leakage_group_id']], on='record_id')
        group_mae = per_group.assign(abs_error=per_group.error_dex.abs()).groupby('leakage_group_id').abs_error.mean().mean()
        metrics.append({'model': name, 'MAE_dex': float(part.error_dex.abs().mean()),
                        'group_macro_MAE_dex': float(group_mae),
                        'RMSE_dex': float(np.sqrt(np.mean(part.error_dex**2))),
                        'median_absolute_error_dex': float(part.error_dex.abs().median())})
    pd.DataFrame(metrics).to_csv(OUT / 'metrics.csv', index=False)
    summary = {'materials_catalog': len(d), 'ml_materials': len(core), 'validation_groups': len(splits),
               'feature_count': len(FEATURES), 'features': FEATURES, 'metrics': metrics,
               'model_parameters': {'ridge_alpha': 10, 'rf_trees': 128, 'rf_min_samples_leaf': 2,
                                    'rf_seed': 2026, 'rf_jobs': 1, 'hyperparameter_tuning': False},
               'selection': 'primary-structure availability, chemistry coverage, specimen/method ambiguity cases excluded; not a blind test',
               'validation': 'leave one pre-existing composition/DOI-connected group out; scaling fitted only on training rows',
               'limitations': ['6 materials / 5 papers is a workflow demonstration, not an accuracy or factor-discovery claim',
                   'mixed near-RT temperatures and transport definitions; incomplete label verification',
                   'average crystallographic occupancy is not an atomistic MD configuration',
                   'Li-Li distances refer to candidate sites, not migration distances or barriers',
                   'no MD trajectory, MLIP inference, or theoretical conductivity was calculated'],
               'source_master_sha256': digest(ROOT / 'data/processed/unified/measurement_records.csv'),
               'ase_version': __import__('ase').__version__}
    (EXP / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    os.environ.setdefault('MPLCONFIGDIR', str(EXP/'matplotlib_cache'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 5))
    for name, part in p.groupby('model'):
        ax.scatter(part.true_log10_sigma, part.predicted_log10_sigma, label=name, s=48, alpha=.8)
    lim = [min(p.true_log10_sigma.min(), p.predicted_log10_sigma.min())-.5,
           max(p.true_log10_sigma.max(), p.predicted_log10_sigma.max())+.5]
    ax.plot(lim, lim, color='gray', linestyle='--'); ax.set(xlim=lim, ylim=lim,
        xlabel='Reported experimental log10 conductivity (S/cm)', ylabel='Group-held-out prediction',
        title='Six-crystal pilot: five composition/DOI groups')
    ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(EXP / 'held_out_predictions.png', dpi=180); plt.close(fig)
    print(json.dumps({k: v for k, v in summary.items() if k in ['materials_catalog', 'ml_materials', 'validation_groups', 'metrics']}, indent=2))

if __name__ == '__main__': main()
