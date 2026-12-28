#!/bin/sh
# Environment used for RESULTS.md (run 2026-12-27, StatsPAI 2026-12-29). Everything goes to $IVCMP, outside the repository.
# Usage: IVCMP=/path/to/work sh setup.sh
set -e
D="$(cd "$(dirname "$0")" && pwd)"
IVCMP="${IVCMP:?set IVCMP to an empty working folder}"
UV="${UV:-uv}"
mkdir -p "$IVCMP/data" "$IVCMP/rlib"
"$UV" venv --python 3.12 "$IVCMP/.venv"
"$UV" pip install --python "$IVCMP/.venv/bin/python" \
  statspai==1.67.0 linearmodels==7.1 pyfixest==0.70.1 statsmodels==0.15.0 ivmodels==0.10.0 \
  hdfe-stream==0.13.4 spreg==1.9.2 crabbymetrics==0.9.1 doubleml==0.11.5 econml==0.17.1 numpy==2.5.5
# ivmodels again under an older NumPy: its CLR interval raises under NumPy 2.5.5 (RESULTS.md, section 5)
"$UV" venv --python 3.12 "$IVCMP/.venv_ivm"
"$UV" pip install --python "$IVCMP/.venv_ivm/bin/python" ivmodels==0.10.0 numpy==2.3.5 scipy==1.16.3 pandas==3.1.2
# Current ivDiag in a private library, so the user's own R library is left alone
"${RSCRIPT:-Rscript}" -e "install.packages('ivDiag', lib = '$IVCMP/rlib', repos = 'https://cloud.r-project.org', dependencies = FALSE, quiet = TRUE)"
# Data, exported with the StatsPAI just installed (china_shock is downloaded on first use)
"$IVCMP/.venv/bin/python" -I -W ignore "$D/scripts/prep_data.py" "$IVCMP/data"
