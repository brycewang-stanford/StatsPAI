#!/bin/sh
# Timing only. Usage: sh time_all.sh WORKDIR [TASK ...]
# WORKDIR holds .venv and data/ (made by setup.sh). Run it on an idle machine.
# Every run is its own process with 2 threads and a 150-second limit; output: out/timing.txt
S="$(cd "$(dirname "$0")" && pwd)"
W="$1"; shift
[ $# -gt 0 ] && TASKS="$*" || TASKS="castle jobs big big_pois akm akmhard"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 MKL_NUM_THREADS=2
export RAYON_NUM_THREADS=2 POLARS_MAX_THREADS=2 NUMBA_NUM_THREADS=2
limit() { perl -e 'alarm shift; exec @ARGV or die' 150 "$@"; }
OUT="${TIMING_OUT:-$S/../out/timing.txt}"
{
  echo "# $(date '+%Y-%m-%d %H:%M'); load at start:$(uptime | sed 's/.*averages*://')"
  echo "# TIME|task|package|median s|min s|max s|repeats|coef|SE|N|peak GB of the process (data included)"
  for t in $TASKS; do
    case $t in akmhard) R=1 ;; *) R=3 ;; esac
    Rscript "$S/time_fixest.R" $t "$W/data" $R 2>&1 | grep -E '^TIME|Error' || echo "FAIL|$t|fixest"
    for p in ${TIMING_PACKAGES:-statspai statspai_pf pyfixest pyfixest_map fereg hdfe_stream fasthdfe PanelOLS AbsorbingLS AbsorbingLS_lsmr statsmodels}; do
      case "$t:$p" in
        jobs:PanelOLS|akm*:PanelOLS|big_pois:PanelOLS|big_pois:AbsorbingLS*) continue ;;
        big:statsmodels|akm*:statsmodels|big_pois:statsmodels) continue ;;
      esac
      N=$R; [ "$p" = AbsorbingLS ] && [ "$t" = akm ] && N=1
      limit "$W/.venv/bin/python" -I "$S/time_one.py" $p $t "$W/data" $N 2>"$W/err.txt" | grep '^TIME' \
        || echo "FAIL|$t|$p|$(grep -E '^[A-Za-z.]*(Error|Exception)' "$W/err.txt" | tail -1 | cut -c1-200 | grep . || echo 'no result within 150 seconds (loading, warm-up and all repeats)')"
    done
  done
  echo "# load at end:$(uptime | sed 's/.*averages*://')"
} | tee "$OUT"
