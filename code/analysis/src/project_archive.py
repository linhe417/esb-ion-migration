"""Move everything except the final dataset, the code and the live round-10 work into archive/*.zip.

Kept in place:
  * the final dataset: data/processed/unified/ and releases/
  * code and documents: src/, tests/, reports/, README.md, run_*.py, requirements*.txt
  * Python environments: experiments/{dd_venv,feature_venv,mlip_venv,sim_venv,vendor}
  * round 10 (running) and its inputs: experiments/dd_round10, experiments/dd_vendor,
    data/processed/physical_integer_v1, experiments/paper_factors_round7_clean/cohort_features.csv,
    experiments/feature_study_v1/protocol.json (read by src.round9_checks at import)
Every packed file is SHA-256 checked inside the zip before its original is removed; restore puts files back at
their original paths, so earlier rounds reproduce after `python3 -m src.project_archive restore [path-prefix]`.

  python3 -m src.project_archive pack [archive.zip] | restore [prefix] | status
"""
import hashlib
import json
import os
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ADIR = ROOT/'archive'
MANIFEST = 'MANIFEST.json'
STORED = {'.zip', '.png', '.jpg', '.gz', '.xz', '.bz2', '.npz', '.pt', '.pdf', '.xlsx'}
SPEC = {
    'experiments_old_rounds.zip': (['experiments'], [
        'experiments/dd_round10', 'experiments/dd_vendor', 'experiments/dd_venv', 'experiments/feature_venv',
        'experiments/mlip_venv', 'experiments/sim_venv', 'experiments/vendor',
        'experiments/paper_factors_round7_clean/cohort_features.csv', 'experiments/feature_study_v1/protocol.json']),
    'data_raw.zip': (['data/raw'], []),
    'data_processed_intermediate.zip': (['data/processed'], ['data/processed/unified',
                                                             'data/processed/physical_integer_v1']),
    'github_dataset_upload.zip': (['github_dataset_upload'], []),
    'figures_and_outline.zip': (['figures', 'paper'], []),
    # audit / provenance tables of the final dataset; the dataset itself stays (see 数据集说明.md)
    # entry scripts and requirement lists of rounds 1-9
    'old_entry_scripts_and_requirements.zip': ([
        'run_analysis.py', 'run_contextual_factors.py', 'run_factor_mining.py', 'run_feature_study.py',
        'run_new_data.py', 'run_shared_failure_study.py', 'run_unified_dataset.py',
        'requirements.txt', 'requirements-crystal-pilot.txt', 'requirements-feature-study.txt',
        'requirements-mlip-legacy.txt', 'requirements-review.txt', 'requirements-unified.txt'], []),
    'dataset_audit_tables.zip': (['data/processed/unified'], [
        'data/processed/unified/数据集说明.md', 'data/processed/unified/unified_electrolytes.xlsx',
        'data/processed/unified/measurement_records.csv', 'data/processed/unified/clean_numeric_records.csv',
        'data/processed/unified/reported_rt_candidates.csv', 'data/processed/unified/data_dictionary.csv',
        'data/processed/unified/structure_manifest.csv', 'data/processed/unified/structures']),
}


def _excluded(rel, excl):
    return any(rel == e or rel.startswith(e + '/') for e in excl)


def _walk(roots, excl):
    files, dirs, junk = [], [], []
    for r in roots:
        if (ROOT/r).is_file():
            files.append(r); continue
        for dp, dn, fn in os.walk(ROOT/r):
            rel_dp = Path(dp).relative_to(ROOT).as_posix()
            dn[:] = sorted(d for d in dn if not _excluded(f'{rel_dp}/{d}', excl))
            dirs.append(rel_dp)
            for f in sorted(fn):
                rel = f'{rel_dp}/{f}'
                if _excluded(rel, excl):
                    continue
                (junk if f == '.DS_Store' else files).append(rel)
    return files, dirs, junk


def _sha_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as fh:
        for b in iter(lambda: fh.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def _sha_member(zf, name):
    h = hashlib.sha256()
    with zf.open(name) as fh:
        for b in iter(lambda: fh.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def restore(prefix='', only=None):
    out = {}
    for name in SPEC:
        if only is not None and name != only:
            continue
        z = ADIR/name
        if not z.exists():
            continue
        n = 0
        with zipfile.ZipFile(z) as zf:
            man = json.loads(zf.read(MANIFEST))
            for d in man['dirs']:
                if d.startswith(prefix):
                    (ROOT/d).mkdir(parents=True, exist_ok=True)
            for rel, meta in man['files'].items():
                if not rel.startswith(prefix) or (ROOT/rel).exists():
                    continue
                dest = ROOT/rel; dest.parent.mkdir(parents=True, exist_ok=True)
                tmp = dest.with_name(dest.name + '.restore_tmp')
                with zf.open(rel) as src, open(tmp, 'wb') as dst:
                    for b in iter(lambda: src.read(1 << 20), b''):
                        dst.write(b)
                if _sha_file(tmp) != meta['sha256']:
                    tmp.unlink(); raise RuntimeError(f'{name}: checksum mismatch for {rel}')
                os.utime(tmp, (meta['mtime'], meta['mtime'])); tmp.replace(dest); n += 1
        out[name] = n
    return out


def pack(only=None):
    ADIR.mkdir(exist_ok=True)
    res = {}
    for name, (roots, excl) in SPEC.items():
        if only is not None and name != only:
            continue
        z = ADIR/name
        if z.exists():
            restore(only=name)                                # merge with an earlier archive
        files, dirs, junk = _walk([r for r in roots if (ROOT/r).exists()], excl)
        if not files:
            res[name] = 0; continue
        man = {'note': 'restore with: python3 -m src.project_archive restore [path-prefix]', 'dirs': dirs, 'files': {}}
        tmp = z.with_name(z.name + '.tmp')
        with zipfile.ZipFile(tmp, 'w', allowZip64=True) as zf:
            for rel in files:
                p = ROOT/rel; st = p.stat()
                man['files'][rel] = {'sha256': _sha_file(p), 'bytes': st.st_size, 'mtime': st.st_mtime}
                ct = zipfile.ZIP_STORED if p.suffix.lower() in STORED else zipfile.ZIP_DEFLATED
                zf.write(p, arcname=rel, compress_type=ct, compresslevel=6 if ct == zipfile.ZIP_DEFLATED else None)
            zf.writestr(MANIFEST, json.dumps(man, indent=1))
        with zipfile.ZipFile(tmp) as zf:                     # verify every member before deleting anything
            names = set(zf.namelist())
            if names != set(files) | {MANIFEST}:
                raise RuntimeError(f'{tmp}: member list differs')
            for rel in files:
                if _sha_member(zf, rel) != man['files'][rel]['sha256']:
                    raise RuntimeError(f'{tmp}: checksum mismatch for {rel}')
        tmp.replace(z)
        for rel in files + junk:
            (ROOT/rel).unlink()
        for d in sorted(dirs, key=lambda s: -s.count('/')):  # remove directories left empty
            try:
                (ROOT/d).rmdir()
            except OSError:
                pass
        res[name] = len(files)
    return res


def status():
    out = {}
    for name in SPEC:
        z = ADIR/name
        if z.exists():
            with zipfile.ZipFile(z) as zf:
                m = json.loads(zf.read(MANIFEST))['files']
            out[name] = {'files': len(m), 'csv': sum(k.endswith('.csv') for k in m),
                         'original_MB': round(sum(v['bytes'] for v in m.values())/1e6, 1),
                         'zip_MB': round(z.stat().st_size/1e6, 1),
                         'missing_on_disk': sum(not (ROOT/k).exists() for k in m)}
    return out


if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) > 1 else 'status'
    if cmd == 'pack':
        print(pack(sys.argv[2] if len(sys.argv) > 2 else None))
    elif cmd == 'restore':
        print(restore(sys.argv[2] if len(sys.argv) > 2 else ''))
    print(json.dumps(status(), indent=1))
