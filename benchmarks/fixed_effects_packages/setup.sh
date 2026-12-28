#!/bin/sh
# Environment and data for RESULTS.md (run 2026-12-27, StatsPAI 2026-12-29). Usage: sh setup.sh WORKDIR
# WORKDIR (about 1.5 GB, an absolute path outside the repository) gets the virtual environment and the generated data.
set -e
D="$(cd "$(dirname "$0")" && pwd)"
W="${1:?give a work folder outside the repository}"
mkdir -p "$W/data"
uv venv --python 3.12 "$W/.venv"
uv pip install --python "$W/.venv/bin/python" statspai==1.67.0 pyfixest==0.70.1 linearmodels==7.1 \
  statsmodels==0.15.0 fereg==0.5.1 hdfe-stream==0.13.4 fasthdfe==0.2.2 wildboottest
"$W/.venv/bin/python" -I "$D/scripts/make_data.py" "$W/data"
"$W/.venv/bin/python" -I "$D/scripts/make_big.py" "$W/data"
# R side: fixest and data.table must be installed (we used fixest 0.14.0 on R 4.5.2).
