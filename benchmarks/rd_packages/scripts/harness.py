"""Shared specifications. Each run_*.py defines fit(name, df, spec) and calls run(). Read with exec, so that every
script runs under `python -I`."""
import json, os, sys, traceback, warnings
import pandas as pd

DATA = sys.argv[1]
COVS = ["class", "termshouse", "termssenate"]
# Unless a spec says otherwise: cutoff 0, triangular kernel, p = 1, q = 2, MSE-optimal common bandwidth (mserd),
# nearest-neighbour variance with 3 neighbours, mass-point adjustment on.
SPECS = {
    "senate": dict(file="senate.csv"),
    "senate_covs": dict(file="senate_covs.csv", covs=COVS),
    "senate_cluster": dict(file="senate_covs.csv", cluster="state_id"),
    "senate_kink": dict(file="senate.csv", deriv=1, p=2),
    "senate_hc1": dict(file="senate.csv", vce="hc1"),
    "senate_uniform_h": dict(file="senate.csv", kernel="uniform", h=17.75, b=17.75, vce="hc1"),
    "rcp_fuzzy": dict(file="rcp.csv", fuzzy="d"),
    "rcp_fuzzy_covs": dict(file="rcp.csv", fuzzy="d", covs=["family_size"]),
    "mortgages_fuzzy": dict(file="mortgages.csv", fuzzy="d"),
    "mortgages_fuzzy_h12": dict(file="mortgages.csv", fuzzy="d", h=12.0, b=12.0),
}

class NotOffered(Exception):
    pass

def run(package, version, fit, only=None):
    print("package", package, version, "python", sys.version.split()[0])
    for name, spec in SPECS.items():
        if only and name not in only:
            continue
        df = pd.read_csv(os.path.join(DATA, spec["file"]))
        rec = {"package": package, "version": version, "spec": name}
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            try:
                rec.update({k: ([float(a) for a in v] if isinstance(v, (list, tuple)) else float(v))
                            for k, v in fit(name, df, spec).items()})
            except NotOffered as e:
                rec["not_offered"] = str(e)
            except Exception as e:
                rec["error"] = f"{type(e).__name__}: {e}"
                traceback.print_exc()
        rec["warnings"] = sorted({f"{x.category.__name__}: {str(x.message)[:200]}" for x in w})
        print("JSON " + json.dumps(rec))
