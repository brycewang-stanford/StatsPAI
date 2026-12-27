"""Compare every package with R fixest. Usage: python -I collect.py OUTDIR"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cases import CASES  # noqa: E402

rows, skips = {}, {}
for log in sorted(Path(sys.argv[1]).glob("run_*.txt")):
    for line in log.read_text(encoding="utf-8").splitlines():
        p = line.split("|")
        if p[0] == "RESULT":
            rows.setdefault(p[1], {})[p[2]] = (float(p[3]), float(p[4]), p[5])
        elif p[0] == "SKIP":
            skips.setdefault(p[1], {})[p[2]] = p[3]

ref = rows["fixest"]
order = ["fixest", "fixest_default", "statspai", "statspai_hdfe_ols", "pyfixest", "pyfixest_tight",
         "fereg", "fereg_tight", "hdfe_stream", "hdfe_stream_pf", "fasthdfe", "PanelOLS",
         "AbsorbingLS", "AbsorbingLS_debiased", "statsmodels"]
print("# Same specification, every package\n")
print("Reference: R fixest with tight tolerances. 'rel' is |x / fixest - 1|.\n")
for case in CASES:
    print(f"\n## {case}\n")
    print("| run | coefficient | SE | N | rel coef | rel SE |\n|---|---|---|---|---|---|")
    c0, s0, n0 = ref[case]
    for pkg in order:
        if case in rows.get(pkg, {}):
            c, s, n = rows[pkg][case]
            print(f"| {pkg} | {c:.10f} | {s:.10f} | {n} | {abs(c / c0 - 1):.1e} | {abs(s / s0 - 1):.1e} |")
        else:
            why = re.sub(r"\s+", " ", skips.get(pkg, {}).get(case, "missing"))
            print(f"| {pkg} | - | - | - | {why} | |")
print("\n## Largest relative difference from fixest, over the cases a run covers\n")
print("| run | cases | max rel coef | max rel SE | cases with SE beyond 1e-6 | N differs |\n|---|---|---|---|---|---|")
for pkg in order[1:]:
    r = rows.get(pkg, {})
    if not r:
        continue
    dc = {k: abs(v[0] / ref[k][0] - 1) for k, v in r.items()}
    ds = {k: abs(v[1] / ref[k][1] - 1) for k, v in r.items()}
    bad = [k for k in CASES if ds.get(k, 0) > 1e-6]
    nn = [k for k in CASES if k in r and r[k][2] and r[k][2] != ref[k][2]]
    print(f"| {pkg} | {len(r)} | {max(dc.values()):.1e} | {max(ds.values()):.1e} | {', '.join(bad) or 'none'} | {', '.join(nn) or 'none'} |")
