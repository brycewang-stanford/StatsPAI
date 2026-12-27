"""Turn out/timing.txt into the Markdown table of RESULTS.md. Usage: python timing_table.py TIMING.txt"""
import sys

TASKS = {"castle": "castle, 550 rows, 2 effects", "jobs": "jobs, 7,184 rows, 3 effects",
         "big": "big, 1M rows, 2 effects", "big_pois": "big, Poisson", "akm": "akm, 1M rows, 3 effects",
         "akmhard": "akmhard, 1M rows, 3 effects"}
NAMES = {"fixest": "R fixest", "statspai": "StatsPAI (own engine)", "statspai_pf": 'StatsPAI, `backend="pyfixest"`',
         "pyfixest": "pyfixest", "pyfixest_map": "pyfixest, `MapDemeaner`", "fereg": "fereg",
         "hdfe_stream": "hdfe-stream", "fasthdfe": "fasthdfe", "PanelOLS": "linearmodels `PanelOLS`",
         "AbsorbingLS": "linearmodels `AbsorbingLS`",
         "AbsorbingLS_lsmr": 'linearmodels `AbsorbingLS`, `method="lsmr"`', "statsmodels": "statsmodels, dummies"}
cell = {}
for line in open(sys.argv[1], encoding="utf-8"):
    p = line.rstrip("\n").split("|")
    if p[0] == "TIME":
        s = float(p[3])
        cell[p[2], p[1]] = f"{s:.4f}" if s < 0.1 else f"{s:.2f}" if s < 10 else f"{s:.0f}"
    elif p[0] == "FAIL":
        cell[p[2], p[1]] = "no convergence" if "converge" in line else "over 150"
print("| Seconds | " + " | ".join(TASKS.values()) + " |\n|" + "---|" * (len(TASKS) + 1))
for k, n in NAMES.items():
    print(f"| {n} | " + " | ".join(cell.get((k, t), "—") for t in TASKS) + " |")
