#!/bin/sh
# Re-run every comparison except the timings. Usage: IVCMP=/path/to/work sh run_all.sh
set -e
D="$(cd "$(dirname "$0")" && pwd)"
IVCMP="${IVCMP:?set IVCMP to the folder used by setup.sh}"
RS="${RSCRIPT:-Rscript}"
export OMP_NUM_THREADS=2 POLARS_MAX_THREADS=2 NUMBA_NUM_THREADS=2 RAYON_NUM_THREADS=2
PY="$IVCMP/.venv/bin/python"
mkdir -p "$D/out"
( cd "$IVCMP/data" && shasum -a 256 card.csv adh.csv ) > "$D/out/data_sha256.txt"
"$RS" "$D/scripts/run_r.R" "$IVCMP/data" "$IVCMP/rlib" 2>/dev/null > "$D/out/r.txt"
"$RS" "$D/scripts/run_r_ivdiag_old.R" "$IVCMP/data" 2>/dev/null > "$D/out/r_ivdiag_old.txt"
for p in statspai linearmodels pyfixest hdfe_stream statsmodels ivmodels spreg crabbymetrics dml_scope; do
  "$PY" -I "$D/scripts/run_$p.py" "$IVCMP/data" > "$D/out/$p.txt" 2>&1 || echo "run_$p.py exited non-zero"
done
"$IVCMP/.venv_ivm/bin/python" -I "$D/scripts/run_ivmodels.py" "$IVCMP/data" > "$D/out/ivmodels_numpy235.txt" 2>&1
"$PY" -I "$D/scripts/probe_features.py" "$IVCMP/data" 2>/dev/null | grep -E "^(OK|NO|     )" > "$D/out/features.txt"
"$PY" -I "$D/scripts/collect.py" "$D/out" > "$D/out/summary.md"
cat "$D/out/summary.md"
