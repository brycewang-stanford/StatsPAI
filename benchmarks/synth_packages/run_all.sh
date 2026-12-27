#!/bin/sh
# Re-run every comparison, in about 15 minutes on two threads. Usage: sh run_all.sh [work dir]      (run setup.sh first)
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"; WORK="${1:-${SCCMP_WORK:-${TMPDIR:-/tmp}/synth_packages}}"; WORK="$(cd "$WORK" && pwd)"
R="${RSCRIPT:-Rscript}"; S="$HERE/scripts"; O="$HERE/out"; D="$WORK/data"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 NUMBA_NUM_THREADS=2 MPLBACKEND=Agg
# The C linker flag PyTensor passes is not accepted by recent Apple tools, so PyMC runs through numba.
export PYTENSOR_FLAGS="cxx=,mode=NUMBA,base_compiledir=$WORK/pytensor"
py() { e="$1"; s="$2"; o="$3"; shift 3; "$WORK/$e/bin/python" -I "$S/$s.py" "$D" "$@" >> "$O/$o" 2>&1; echo "done $s $*"; }
r() { "$R" "$S/$1.R" "$D" "$WORK/rlib" > "$O/$2" 2>&1; echo "done $1"; }
(cd "$O" && rm -f statspai.txt pysyncon.txt pysyncon_refenv.txt pysyncon_order.txt diffdiff.txt mlsynth.txt other_sc.txt causalpy.txt \
    scm.txt sdid.txt sdid_optimum.txt mlsynth_placebo.txt extra.txt causalpy_sdid.txt)
# classic synthetic control
r run_r_synth r_synth.txt
py venv_sp run_statspai statspai.txt; py venv run_diffdiff diffdiff.txt; py venv run_mlsynth mlsynth.txt; py venv run_other_sc other_sc.txt
py venv run_pysyncon pysyncon.txt; py venv_psc run_pysyncon pysyncon_refenv.txt; py venv run_pysyncon_order pysyncon_order.txt
py venv_cp run_causalpy causalpy.txt
py venv_scm run_scm scm.txt; grep -E "^(package|JSON|Traceback|[A-Za-z]*Error)" "$O/scm.txt" > "$O/t"; mv "$O/t" "$O/scm.txt"      # drop the optimiser trace
# synthetic difference-in-differences
r run_sdid_R r_sdid.txt
for p in synthdid-py azcausal sdid diff-diff causaltensor mlsynth; do py venv run_sdid sdid.txt $p; done
py venv_sd run_sdid sdid.txt synthdid; py venv_sp run_sdid sdid.txt statspai; py venv_cp run_causalpy_sdid causalpy_sdid.txt
py venv sdid_optimum sdid_optimum.txt; py venv mlsynth_placebo mlsynth_placebo.txt
# placebo tests, ridge augmentation, prediction intervals, factor model
r run_extra_R r_extra.txt
for p in check diff-diff mlsynth augsynth-py pysyncon scpi_pkg causaltensor; do py venv run_extra extra.txt $p; done
py venv_sp run_extra extra.txt statspai; py venv_ssc run_extra extra.txt SparseSC
# package facts and the summary tables
"$WORK/venv/bin/python" -I "$S/package_facts.py" > "$O/package_facts.txt"
"$WORK/venv/bin/python" -I "$S/collect_sc.py" "$D" "$O" 2>/dev/null > "$O/summary.md"
for f in "$O"/*; do sed -e "s|/[^ \"']*/site-packages/|site-packages/|g" -e "s|/[^ \"']*/lib/python3|lib/python3|g" -e "s|$WORK|WORK|g" -e "s|$HERE|HERE|g" \
    -e "s| took [0-9]* seconds||" "$f" > "$f.t" && mv "$f.t" "$f"; done      # no local paths or timings in the logs
