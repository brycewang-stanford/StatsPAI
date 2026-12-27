#!/bin/sh
# Timings only. Run alone on an idle machine. Usage: IVCMP=/path/to/work sh scripts/time_all.sh   (THREADS=2 by default)
set -e
D="$(cd "$(dirname "$0")/.." && pwd)"
IVCMP="${IVCMP:?set IVCMP to the folder used by setup.sh}"
T="${THREADS:-2}"
export OMP_NUM_THREADS=$T OPENBLAS_NUM_THREADS=$T VECLIB_MAXIMUM_THREADS=$T NUMBA_NUM_THREADS=$T RAYON_NUM_THREADS=$T POLARS_MAX_THREADS=$T
[ -f "$IVCMP/data/sim.parquet" ] || "$IVCMP/.venv/bin/python" -I "$D/scripts/time_data.py" "$IVCMP/data"
{
  echo "date $(date +%Y-%m-%d) threads $T  load average before: $(uptime | sed 's/.*load average[s]*: //')"
  for p in statspai linearmodels pyfixest hdfe-stream spreg statsmodels crabbymetrics ivmodels; do
    "$IVCMP/.venv/bin/python" -I "$D/scripts/time_one.py" "$IVCMP/data" "$p" 2>&1 | grep -E "^TIME|Error" || true
  done
  "${RSCRIPT:-Rscript}" "$D/scripts/time_r.R" "$IVCMP/data" 2>/dev/null
  echo "load average after: $(uptime | sed 's/.*load average[s]*: //')"
} | tee "$D/out/timing.txt"
