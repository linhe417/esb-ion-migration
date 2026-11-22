"""Round 10: run the authors' distance-contraction (Δd) code on one structure.

Usage: dd_venv/bin/python -I src/dd_run.py <cif_path> <mobile_ion> <out_json>

The vendor module (experiments/dd_vendor/repo/dc_core.py, commit 4df540b) is imported by
path. It reads its reference tables from the CWD, so each run executes in a fresh
work dir that holds only copies of those data files plus the CIF. Nothing is downloaded.
"""
import contextlib, importlib.util, io, json, os, shutil, sys, tempfile, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VENDOR = os.path.join(ROOT, "experiments", "dd_vendor", "repo")
REF_FILES = ["periodic_table.json"] + [f"{e}_bond_stddev.csv" for e in
                                         ("Na", "Li", "K", "Mg", "Al", "Ca", "Zn")]


def load_dc():
    spec = importlib.util.spec_from_file_location("dc_core", os.path.join(VENDOR, "dc_core.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main(cif, ion, out_json, max_path=7.0, nimages=5):
    cif = os.path.abspath(cif); out_json = os.path.abspath(out_json)
    dc = load_dc()
    work = tempfile.mkdtemp(prefix="dd_", dir=os.path.join(ROOT, "experiments", "dd_round10"))
    for f in REF_FILES:
        shutil.copy(os.path.join(VENDOR, f), work)
    name = "S" + os.path.splitext(os.path.basename(cif))[0].replace("_ord_rama", "")
    shutil.copy(cif, os.path.join(work, f"{name}.cif"))
    cwd = os.getcwd(); os.chdir(work)
    log = io.StringIO(); t0 = time.time(); res = {"cif": cif, "ion": ion}
    try:
        with contextlib.redirect_stdout(log):
            dc.load_reference_data()
            df_out, pairs, uniq, _, dim_path, _, _, structure = dc.run_pipeline(
                element_symbol=ion, element_oxi=dc.OXI_STATE[ion], st_name=name,
                max_path_length=max_path, nimages=nimages, create_folder="No")
        res.update(status="ok", formula=structure.composition.reduced_formula,
                   dim_path={int(k): float(v) for k, v in dim_path.items()},
                   n_unique_paths=int(len(uniq)),
                   path_dd=[float(x) for x in uniq["Max_contraction_path"]],
                   path_dd_cation=[float(x) for x in uniq["Max_contraction_path-cation"]],
                   path_dd_anion=[float(x) for x in uniq["Max_contraction_path-anion"]])
    except Exception as e:
        res.update(status="error", error=f"{type(e).__name__}: {e}")
    finally:
        os.chdir(cwd)
        res["seconds"] = round(time.time() - t0, 1)
        res["log_tail"] = log.getvalue()[-3000:]
        shutil.rmtree(work, ignore_errors=True)
    tmp = out_json + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(res, fh, indent=1)
    os.replace(tmp, out_json)  # atomic: an interrupted run never leaves a half-written result
    print(res["status"], res.get("formula"), res.get("dim_path"), res["seconds"], "s", res.get("error", ""))


def _job(args):
    cif, ion, out_json = args
    if os.path.exists(out_json):
        return out_json, "skip"
    import subprocess  # one fresh interpreter per structure: the vendor module keeps global state and chdirs
    r = subprocess.run([sys.executable, "-I", os.path.abspath(__file__), cif, ion, out_json],
                       capture_output=True, text=True)
    return out_json, (r.stdout.strip() or r.stderr.strip()[-300:])


def batch(jobs_json, out_dir, ion="Li", workers=3):
    """Resumable batch over experiments/dd_round10/jobs.json (or the 'repro' keyword)."""
    from multiprocessing import Pool
    os.makedirs(out_dir, exist_ok=True)
    if jobs_json == "repro":
        cdir = os.path.join(VENDOR, "cif_files")
        spec = [("942733", "Li"), ("29962_ord_rama", "Li"), ("18640", "Li"),
                ("230141", "Na"), ("1529809", "Na"), ("39248_ord_rama", "Na")]
        tasks = [(os.path.join(cdir, f + ".cif"), i, os.path.join(out_dir, f + ".json")) for f, i in spec]
    else:
        jobs = json.load(open(jobs_json))["jobs"]
        tasks = [(j["cif"], ion, os.path.join(out_dir, f"{j['name']}_s{j['seed']}.json")) for j in jobs]
    with Pool(workers) as pool:
        for k, (o, msg) in enumerate(pool.imap_unordered(_job, tasks), 1):
            print(f"[{k}/{len(tasks)}] {os.path.basename(o)}: {msg}", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "--batch":
        batch(sys.argv[2], sys.argv[3], workers=int(sys.argv[4]) if len(sys.argv) > 4 else 3)
    else:
        main(sys.argv[1], sys.argv[2], sys.argv[3])
