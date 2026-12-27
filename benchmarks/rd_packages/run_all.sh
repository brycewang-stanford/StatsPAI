#!/bin/sh
# Re-run every comparison except the timings (those are in scripts/time_all.sh). Usage: sh run_all.sh [work dir]
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"; WORK="${1:-${RDCMP_WORK:-${TMPDIR:-/tmp}/rd_packages}}"; WORK="$(cd "$WORK" && pwd)"
R="${RSCRIPT:-Rscript}"; S="$HERE/scripts"; O="$HERE/out"; D="$WORK/data"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMBA_NUM_THREADS=2 RAYON_NUM_THREADS=2 MPLBACKEND=Agg
# The C linker flag PyTensor passes is not accepted by recent Apple tools, so PyMC runs through numba.
export PYTENSOR_FLAGS="cxx=,mode=NUMBA,base_compiledir=$WORK/pytensor"
py() { "$WORK/$1/bin/python" -I "$S/$2.py" "$D" > "$O/$3" 2>&1; echo "done $2"; }
"$R" "$S/run_r.R" "$D" "$WORK/rlib" 0 > "$O/r_new.txt" 2>&1
"$R" "$S/run_r.R" "$D" "$WORK/rlib400" 1 > "$O/r_400.txt" 2>&1
"$R" "$S/run_r_extra.R" "$D" "$WORK/rlib" > "$O/r_extra.txt" 2>&1
py venv run_statspai statspai.txt; py venv run_rdrobust rdrobust.txt; py venv run_diffdiff diffdiff.txt
py venv_rust run_rdrobust_rust rdrobust_rust.txt; py venv_other run_stataflow stataflow.txt; py venv_other run_lddtest lddtest.txt; py venv_dowhy run_dowhy dowhy.txt
py venv run_honest honest.txt; py venv run_locrand_power locrand_power.txt; py venv run_rdd rdd.txt
py venv run_rdflex rdflex.txt; py venv run_causalpy causalpy.txt; py venv run_defaults defaults.txt
"$WORK/venv_rust/bin/python" -I "$S/run_defaults.py" "$D" rust >> "$O/defaults.txt" 2>&1
"$WORK/venv/bin/python" -I "$S/collect_core.py" "$O" | tee "$O/summary.md"
for f in "$O"/*; do sed -e "s|$WORK|WORK|g" -e "s|$HERE|HERE|g" "$f" > "$f.t" && mv "$f.t" "$f"; done      # no local paths in the logs
