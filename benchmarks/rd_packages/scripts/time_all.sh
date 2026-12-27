#!/bin/sh
# Timings only. Run it alone, on an idle machine: sh scripts/time_all.sh [work dir]
# Writes out/timing.txt (raw) and prints a table. Two threads per process.
set -e
HERE="$(cd "$(dirname "$0")/.." && pwd)"; WORK="${1:-${RDCMP_WORK:-${TMPDIR:-/tmp}/rd_packages}}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMBA_NUM_THREADS=2 RAYON_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2
O="$HERE/out/timing.txt"
{ date; uptime; } > "$O"
for i in 1 2; do
  echo "run $i" >> "$O"
  for p in rdrobust statspai statspai-no-density diff-diff; do "$WORK/venv/bin/python" -I "$HERE/scripts/time_py.py" "$WORK/data" $p >> "$O"; done
  # rdrobust as `pip install rdrobust` gives it, without the numba extra; the mortgages fit is left out (minutes per fit)
  "$WORK/venv_plain/bin/python" -I "$HERE/scripts/time_py.py" "$WORK/data" rdrobust-no-numba >> "$O"
  "$WORK/venv_rust/bin/python" -I "$HERE/scripts/time_py.py" "$WORK/data" rdrobust-rust >> "$O"
  "$WORK/venv_other/bin/python" -I "$HERE/scripts/time_py.py" "$WORK/data" stataflow >> "$O"
  "${RSCRIPT:-Rscript}" "$HERE/scripts/time_r.R" "$WORK/data" "$WORK/rlib" >> "$O"
done
uptime >> "$O"
"$WORK/venv/bin/python" -I - "$O" <<'PY' | tee "$HERE/out/timing.md"
import json, sys
T, P = {}, []
for l in open(sys.argv[1], encoding="utf-8"):
    if l.startswith("TIME "):
        d = json.loads(l[5:]); T.setdefault(d["task"], {}).setdefault(d["package"], []).append((d["median_ms"], d["first_ms"]))
        if d["package"] not in P: P.append(d["package"])
print("Median ms, run 1 / run 2 (first call, run 1)\n")
print("| Task | " + " | ".join(P) + " |"); print("|---" * (len(P) + 1) + "|")
for t, r in T.items():
    print(f"| {t} | " + " | ".join((" / ".join(f"{m:.3g}" for m, _ in r[p]) + f" ({r[p][0][1]:.3g})") if p in r else "n/a" for p in P) + " |")
PY
