#!/bin/sh
# Re-run every comparison. Usage: DMLCMP=/path/to/work [STATA=/path/to/stata-mp] sh run_all.sh
# The shared-fold runs take minutes. The ten-seed runs of the defaults take much longer: SKIP_DEFAULTS=1 leaves them out.
D="$(cd "$(dirname "$0")" && pwd)"
DMLCMP="${DMLCMP:?set DMLCMP to the folder used by setup.sh}"
RS="${RSCRIPT:-Rscript}"; S="$D/scripts"; O="$D/out"; T="$DMLCMP/data"
SP="${STATSPAI_PYTHON:-$DMLCMP/venv_sp/bin/python}"   # point STATSPAI_PYTHON at a development install to test that one
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 LOKY_MAX_CPU_COUNT=2
mkdir -p "$O"
py() { p=$1; s=$2; shift 2; "$p" "$S/$s.py" "$T" "$@" 2>/dev/null; }
A="$DMLCMP/venv/bin/python"; C="$DMLCMP/venv_cml/bin/python"; X="$DMLCMP/venv_oth/bin/python"
py "$SP" run_statspai > "$O/statspai.txt"
py "$A" run_doubleml > "$O/doubleml.txt"
py "$A" run_econml > "$O/econml.txt"
py "$C" run_causalml > "$O/causalml.txt"
py "$X" run_causalis > "$O/causalis.txt"
py "$X" run_paneldml > "$O/paneldml.txt"
py "$A" run_by_hand > "$O/by_hand.txt"
"$RS" "$S/run_r.R" "$T" "$DMLCMP/rlib" 2>/dev/null > "$O/r.txt"
if [ -n "$STATA" ]; then   # keep only the version, result and error lines of the Stata log
  mkdir -p "$DMLCMP/stata" && cp "$S/run_stata.do" "$DMLCMP/stata/" && ( cd "$DMLCMP/stata" && DMLCMP_DATA="$T" "$STATA" -b do run_stata.do && grep -E "^(VERSION|RESULT|r\(|\*! ddml v)" run_stata.log > "$O/stata.txt" )
fi
{ py "$A" probe_features doubleml; py "$A" probe_features econml; py "$X" probe_features causalis; py "$C" probe_features causalml; py "$SP" probe_features statspai; } | grep -E "^(OK|NO)" > "$O/features.txt"
{ py "$SP" run_hte statspai; py "$A" run_hte others; "$RS" "$S/run_grf.R" "$T" 2>/dev/null; } > "$O/hte.txt"
if [ -z "$SKIP_DEFAULTS" ]; then
  py "$A" run_econml_auto > "$O/econml_auto.txt"
  py "$A" run_defaults econml > "$O/defaults_econml.txt"
  py "$A" run_defaults econml_repeats > "$O/defaults_econml_repeats.txt"
  py "$X" run_defaults causalis > "$O/defaults_causalis.txt"
  py "$C" run_defaults causalml | grep -E "^(SEED|SUMMARY|ERROR)" > "$O/defaults_causalml.txt"
  py "$A" run_defaults doubleml > "$O/defaults_doubleml.txt"
  py "$SP" run_defaults statspai > "$O/defaults_statspai.txt"
fi
"$A" -I "$S/release_facts.py" > "$O/pypi.txt"
"$A" -I "$S/collect.py" "$O" > "$O/summary.md"
cat "$O/summary.md"
