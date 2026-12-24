"""Inputs of ``_generate_side_s1_did.do``: matrices and resamples as CSV.

``side_s1_did_honest.csv``: the coefficients, covariances and grids of
``sensitivity_rr_inputs.json`` / ``sensitivity_rr_R.json``, one row each.
``side_s1_did_resamples.csv``: the cluster resamples
``sp.cluster_staggered_rollout`` draws (``cluster_staggered_resamples.json``),
as cluster-period means are looked up by position (1 = first cluster).
"""

import csv
import json
from pathlib import Path

FIX = Path(__file__).parent


def read(name):
    return json.loads((FIX / name).read_text(encoding="utf-8"))


inp, ref = read("sensitivity_rr_inputs.json"), read("sensitivity_rr_R.json")
with open(FIX / "side_s1_did_honest.csv", "w", newline="", encoding="utf-8") as fh:
    out = csv.writer(fh)
    out.writerow(["case", "what"] + [f"v{j}" for j in range(1, 8)])
    for case, v in inp.items():
        if case.startswith("_"):
            continue
        rows = [("b", v["betahat"])] + [("V", r) for r in v["sigma"]]
        rows += [("l", v["l_vec"]), ("n", [v["npre"], len(v["l_vec"])])]
        rows += [("rm", ref[f"{case}|relative_magnitude|Conditional"]["M"])]
        rows += [("sd", ref[f"{case}|smoothness|Conditional"]["M"])]
        for what, r in rows:
            r = [repr(float(x)) for x in r]
            out.writerow([case, what] + r + [""] * (7 - len(r)))

idx = read("cluster_staggered_resamples.json")["index"]
with open(FIX / "side_s1_did_resamples.csv", "w", newline="", encoding="utf-8") as fh:
    out = csv.writer(fh)
    out.writerow(["draw", "new", "pos"])
    for b, row in enumerate(idx, 1):
        out.writerows([b, j, i + 1] for j, i in enumerate(row, 1))
