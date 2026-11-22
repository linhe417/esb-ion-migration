"""Pack the per-fold / per-task intermediate files of finished experiments into one zip per folder.

The packed files are only inputs to resumable caches, audits and tests of earlier rounds; each folder's main
results (metrics, protocol, pooled predictions, ...) stay in place. Scripts that read the intermediates call
restore() first, which extracts any missing member and checks it against the SHA-256 manifest, so earlier
rounds still reproduce unchanged.

  python3 -m src.fold_archive pack      # (re)pack all groups; originals are removed only after verification
  python3 -m src.fold_archive restore   # extract everything back
  python3 -m src.fold_archive status
"""
import hashlib
import json
import re
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = 'per_fold_files.zip'
MANIFEST = 'MANIFEST.json'
GROUPS = {  # folder: regex for the intermediate files it holds
    'experiments/shared_failure_v1/folds': r'.*',
    'experiments/failure_round3': r'seed\d+_fold\d+_.*',
    'experiments/failure_round3/noise3_followup': r'seed\d+_fold\d+_.*',
    'experiments/failure_round3/verification_v1': r'task\d+_.*',
}


def _sha(b):
    return hashlib.sha256(b).hexdigest()


def _targets(folder, pattern):
    rx = re.compile(pattern)
    return sorted(p for p in folder.iterdir() if p.is_file() and p.name != ARCHIVE and not p.name.startswith('.')
                  and rx.fullmatch(p.name))


def restore(folder):
    """Extract members of folder/per_fold_files.zip that are missing on disk (no-op without an archive)."""
    folder = Path(folder); z = folder/ARCHIVE
    if not z.exists():
        return 0
    n = 0
    with zipfile.ZipFile(z) as zf:
        man = json.loads(zf.read(MANIFEST))
        for name, meta in man['files'].items():
            dest = folder/name
            if dest.exists():
                continue
            data = zf.read(name)
            if _sha(data) != meta['sha256']:
                raise RuntimeError(f'{z}: checksum mismatch for {name}')
            tmp = dest.with_name(dest.name + '.restore_tmp')
            tmp.write_bytes(data); tmp.replace(dest); n += 1
    return n


def restore_all():
    return {g: restore(ROOT/g) for g in GROUPS}


def pack(folder, pattern):
    folder = Path(folder); z = folder/ARCHIVE
    restore(folder)                                  # merge with an existing archive
    files = _targets(folder, pattern)
    if not files:
        return 0
    man = {'note': 'Per-fold/per-task intermediates; restore with python3 -m src.fold_archive restore',
           'files': {}}
    blobs = {}
    for p in files:
        b = p.read_bytes(); blobs[p.name] = b
        man['files'][p.name] = {'sha256': _sha(b), 'bytes': len(b)}
    tmp = z.with_name(z.name + '.tmp')
    with zipfile.ZipFile(tmp, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        zf.writestr(MANIFEST, json.dumps(man, indent=1))
        for name, b in blobs.items():
            zf.writestr(name, b)
    with zipfile.ZipFile(tmp) as zf:                 # verify every member before deleting anything
        if zf.testzip() is not None:
            raise RuntimeError(f'{tmp}: corrupt member')
        if set(zf.namelist()) != set(blobs) | {MANIFEST}:
            raise RuntimeError(f'{tmp}: member list differs')
        for name, b in blobs.items():
            if _sha(zf.read(name)) != man['files'][name]['sha256']:
                raise RuntimeError(f'{tmp}: checksum mismatch for {name}')
    tmp.replace(z)
    for p in files:
        p.unlink()
    return len(files)


def status():
    out = {}
    for g in GROUPS:
        z = ROOT/g/ARCHIVE
        loose = len(_targets(ROOT/g, GROUPS[g])) if (ROOT/g).exists() else 0
        packed = len(json.loads(zipfile.ZipFile(z).read(MANIFEST))['files']) if z.exists() else 0
        out[g] = {'packed': packed, 'loose_on_disk': loose,
                  'zip_MB': round(z.stat().st_size/1e6, 1) if z.exists() else 0}
    return out


if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) > 1 else 'status'
    if cmd == 'pack':
        print({g: pack(ROOT/g, pat) for g, pat in GROUPS.items()})
    elif cmd == 'restore':
        print(restore_all())
    print(json.dumps(status(), indent=1))
