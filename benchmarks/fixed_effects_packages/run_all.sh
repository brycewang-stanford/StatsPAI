#!/bin/sh
# Re-run every comparison except the timings. Usage: sh run_all.sh WORKDIR
# Timings: sh scripts/time_all.sh WORKDIR   (on an idle machine)
D="$(cd "$(dirname "$0")" && pwd)"
W="${1:?give a work folder outside the repository}"
PY="$W/.venv/bin/python"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 MKL_NUM_THREADS=2
export RAYON_NUM_THREADS=2 POLARS_MAX_THREADS=2 NUMBA_NUM_THREADS=2
mkdir -p "$D/out"
Rscript "$D/scripts/run_fixest.R" "$W/data" > "$D/out/run_fixest.txt" 2>&1 || echo "run_fixest.R failed"
Rscript "$D/scripts/run_fixest_ssc.R" "$W/data" > "$D/out/fixest_ssc.txt" 2>&1 || echo "run_fixest_ssc.R failed"
for p in statspai pyfixest fereg hdfe_stream fasthdfe linearmodels statsmodels; do
  "$PY" -I "$D/scripts/run_$p.py" "$W/data" > "$D/out/run_$p.txt" 2>&1 || echo "run_$p.py exited non-zero"
done
"$PY" -I "$D/scripts/defaults.py" "$W/data" > "$D/out/defaults.txt" 2>&1
"$PY" -I "$D/scripts/features.py" "$W/data" > "$D/out/features.txt" 2>&1
"$PY" -I "$D/scripts/collect.py" "$D/out" > "$D/out/summary.md"
# keep local paths out of the logs
for f in "$D"/out/*.txt; do sed -i.bak -e "s|$D/||g" -e "s|$W|WORKDIR|g" "$f" && rm -f "$f.bak"; done
sed -n '/^## Largest/,$p' "$D/out/summary.md"
