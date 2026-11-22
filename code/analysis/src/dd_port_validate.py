"""Round 10: check src/dd_fast.py against outputs of the authors' code (dc_core, run via src/dd_run.py).

Reference outputs already on disk (computed with the unmodified vendor code):
  experiments/dd_round10/repro/*.json   T0 sample structures
  experiments/dd_round10/dd/*.json      cohort structures run with the vendor code
Writes experiments/dd_round10/port_validation/{<name>.json, report.json}.
Run: experiments/dd_venv/bin/python -I src/dd_port_validate.py [names...]
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dd_fast

ROOT = dd_fast.ROOT
OUT = os.path.join(ROOT, "experiments", "dd_round10", "port_validation")
CIFV = os.path.join(dd_fast.VENDOR, "cif_files")
CASES = {  # name: (cif, ion, vendor json)
    "942733": (f"{CIFV}/942733.cif", "Li", "repro/942733.json"),
    "29962_ord_rama": (f"{CIFV}/29962_ord_rama.cif", "Li", "repro/29962_ord_rama.json"),
    "18640": (f"{CIFV}/18640.cif", "Li", "repro/18640.json"),
    "230141": (f"{CIFV}/230141.cif", "Na", "repro/230141.json"),
    "39248_ord_rama": (f"{CIFV}/39248_ord_rama.cif", "Na", "repro/39248_ord_rama.json"),
    "1529809": (f"{CIFV}/1529809.cif", "Na", "repro/1529809.json"),
}


def add_cohort_cases():
    d = os.path.join(ROOT, "experiments", "dd_round10", "dd")
    for f in sorted(os.listdir(d)) if os.path.isdir(d) else []:
        if f.endswith(".json"):
            r = json.load(open(os.path.join(d, f)))
            CASES[f[:-5]] = (r["cif"], r["ion"], "dd/" + f)


def compare(name):
    cif, ion, ref = CASES[name]
    v = json.load(open(os.path.join(ROOT, "experiments", "dd_round10", ref)))
    out = os.path.join(OUT, f"{name}.json")
    p = dd_fast.main(cif, ion, out)
    row = {"name": name, "vendor_status": v["status"], "port_status": p["status"],
           "vendor_seconds": v.get("seconds"), "port_seconds": p["seconds"]}
    if v["status"] != "ok" or p["status"] != "ok":
        row["same_status"] = v["status"] == p["status"]
        row["vendor_error"], row["port_error"] = v.get("error"), p.get("error")
        return row
    row["n_paths_vendor"], row["n_paths_port"] = v["n_unique_paths"], p["n_unique_paths"]
    for col in ("path_dd", "path_dd_cation", "path_dd_anion"):
        a, b = np.array(v[col]), np.array(p[col])
        if a.shape != b.shape:
            row[col] = "length differs"; continue
        diff = np.abs(a - b)
        row[col] = {"identical": int((a == b).sum()), "n": int(a.size),
                    "max_abs_diff": float(diff.max()) if a.size else 0.0,
                    "n_diff_gt_1e-9": int((diff > 1e-9).sum()),
                    "worst_paths": [int(i) for i in np.argsort(-diff)[:5] if diff[i] > 0]}
    dv = {int(k): x for k, x in v["dim_path"].items()}; dp = {int(k): x for k, x in p["dim_path"].items()}
    row["dim_path_vendor"], row["dim_path_port"] = dv, dp
    row["dim_path_identical"] = dv == dp
    return row


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    add_cohort_cases()
    names = sys.argv[1:] or list(CASES)
    rows = []
    for nm in names:
        r = compare(nm); rows.append(r)
        print(json.dumps(r), flush=True)
    rp = os.path.join(OUT, "report.json")
    old = json.load(open(rp)) if os.path.exists(rp) else {}
    old.update({r["name"]: r for r in rows})
    json.dump(old, open(rp, "w"), indent=1)
