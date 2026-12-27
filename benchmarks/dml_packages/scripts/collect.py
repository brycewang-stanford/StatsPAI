"""Read out/*.txt and print the shared-fold results side by side, with the gap to Python DoubleML. Usage: collect.py <out>"""
import re, sys
from pathlib import Path
O = Path(sys.argv[1])
def read(name):
    d = {}
    for line in (O / f"{name}.txt").read_text(encoding="utf-8").splitlines():
        m = re.match(r"RESULT\s+(\S+)\s+(\S+)\s+(\S+)(?:\s+(\S+))?", line)
        if m: d[m[1], m[2]] = (float(m[3]), float(m[4]) if m[4] else None)
    return d
P = {n: read(f) for n, f in {"DoubleML": "doubleml", "StatsPAI": "statspai", "EconML": "econml", "CausalML": "causalml", "Causalis": "causalis", "paneldml": "paneldml", "R DoubleML": "r", "Stata ddml": "stata"}.items()}
P["R ddml"] = {(c, k[5:]): v for (c, k), v in P["R DoubleML"].items() if k.startswith("ddml_")}
for c in ("pension", "sim"): P["Stata ddml"][c, "plr_linear"] = P["Stata ddml"][c, "plr_regress"]
print("Shared folds and shared learners. Estimate (standard error).\n")
print("| data, model, learners | " + " | ".join(P) + " |\n" + "|---" * (len(P) + 1) + "|")
f = lambda v: f"{v[0]:.6g} ({v[1]:.6g})"
for key in P["DoubleML"]:
    if key[1].startswith("sens"): continue
    print(f"| {key[0]}, {key[1]} | " + " | ".join(f(P[p][key]) if key in P[p] else "" for p in P) + " |")
print("\nRelative gap to Python DoubleML, estimate / standard error, largest over the rows a package has:\n")
ref = P["DoubleML"]
for p in list(P)[1:]:
    g = [(abs(P[p][k][0] / ref[k][0] - 1), abs(P[p][k][1] / ref[k][1] - 1), k) for k in ref if k in P[p] and not k[1].startswith("sens")]
    a, b = max(g), max(g, key=lambda t: t[1])
    print(f"- {p}: {len(g)} rows; estimate {a[0]:.1e} ({' '.join(a[2])}), SE {b[1]:.1e} ({' '.join(b[2])}); rows with both gaps below 1e-8: {sum(x < 1e-8 and y < 1e-8 for x, y, _ in g)}")
print("\nSensitivity, 401(k), cf_y = cf_d = 0.03, one-sided 95% limits\n")
for k in sorted({k for p in P for k in P[p] if k[1].startswith("sens")}): print(f"- {k[1]}: " + "; ".join(f"{p} {P[p][k][0]:.6g}, {P[p][k][1]:.6g}" for p in P if k in P[p]))
print("\nEach package's defaults over ten seeds (`run_defaults.py`)\n\n| data | setting | n | mean | min | max | mean SE | range / SE |\n|---|---|---|---|---|---|---|---|")
for fn in sorted(O.glob("defaults_*.txt")):
    for line in fn.read_text(encoding="utf-8").splitlines():
        if line.startswith("SUMMARY"):
            _, c, k, *r = line.split(); print(f"| {c} | {k} | " + " | ".join(x.split("=")[1] for x in r) + " |")
