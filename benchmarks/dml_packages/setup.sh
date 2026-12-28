#!/bin/sh
# Environments used for RESULTS.md (run 2026-12-27, StatsPAI 2026-12-28). Everything goes to $DMLCMP, outside the repository. Needs about 3 GB.
# Usage: DMLCMP=/path/to/work sh setup.sh
set -e
D="$(cd "$(dirname "$0")" && pwd)"
DMLCMP="${DMLCMP:?set DMLCMP to an empty working folder}"
UV="${UV:-uv}"; export UV_CACHE_DIR="${UV_CACHE_DIR:-$DMLCMP/uv_cache}"
mkdir -p "$DMLCMP/data" "$DMLCMP/rlib" "$D/out"
env_() { "$UV" venv --python 3.12 "$DMLCMP/$1"; n=$1; shift; "$UV" pip install --python "$DMLCMP/$n/bin/python" "$@"; }
env_ venv doubleml==0.11.5 econml==0.17.1 dowhy==0.14 numpy==2.4.6 scipy==1.15.3 pandas==3.1.2 scikit-learn==1.9.1
# CausalML 0.18.0 cannot be imported with scikit-learn 1.10.0, which pip picks by itself (RESULTS.md, section 6)
env_ venv_cml causalml==0.18.0 scikit-learn==1.9.1
env_ venv_oth causalis==1.2.0 paneldml==0.1.2 scikit-learn==1.10.0
env_ venv_sp statspai==1.67.0 numpy==2.4.6 scikit-learn==1.9.1
for v in venv venv_cml venv_oth venv_sp; do echo "## $v"; "$UV" pip freeze --python "$DMLCMP/$v/bin/python"; done > "$D/out/versions.txt"
# R references in a private library. mlr3 and mlr3learners must be installed already, and grf for the causal forest.
"${RSCRIPT:-Rscript}" -e "install.packages(c('DoubleML', 'ddml'), lib = '$DMLCMP/rlib', repos = 'https://cloud.r-project.org', quiet = TRUE)"
# Data: two public files through DoubleML's own loaders, two simulated designs, fixed folds
"$DMLCMP/venv/bin/python" -I "$D/scripts/prep_data.py" "$DMLCMP/data" > "$D/out/data.txt"
# Optional: Stata 18 with ddml from SSC (ssc install ddml). See run_all.sh.
