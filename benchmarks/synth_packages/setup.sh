#!/bin/sh
# Build the environments, a private R library and the data files. Nothing is written to your own R library.
# Usage: sh setup.sh [work dir]      Needs uv, git and R on the path (or UV=, RSCRIPT=). About 3 GB.
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"; WORK="${1:-${SCCMP_WORK:-${TMPDIR:-/tmp}/synth_packages}}"
UV="${UV:-uv}"; R="${RSCRIPT:-Rscript}"
mkdir -p "$WORK/data" "$WORK/rlib"; WORK="$(cd "$WORK" && pwd)"
new() { "$UV" venv -q --clear --python "$2" "$WORK/$1"; n="$1"; shift 2; VIRTUAL_ENV="$WORK/$n" "$UV" pip install -q "$@"; }
new venv_sp 3.12 statspai==1.65.1
new venv 3.12 pysyncon==1.7.1 scpi-pkg==4.0.0 mlsynth==1.0.0 synthdid-py==0.1.0 azcausal==0.2.5 sdid==0.5.1 diff-diff==4.3.0 \
    causaltensor==0.2.0 augsynth-py==0.6.0 numpy==1.26.4 scipy==1.17.1 pandas==2.3.3 cvxpy==1.7.5 clarabel==0.11.1
new venv_cp 3.12 causalpy==0.9.0
new venv_psc 3.11 pysyncon==1.7.1 numpy==2.0.2 scipy==1.13.1 pandas==2.3.3 matplotlib==3.9.4      # the versions its README names
new venv_scm 3.11 SyntheticControlMethods==1.1.17 numpy==1.26.4 scipy==1.10.1 pandas==2.2.3       # stops with an error on scipy >= 1.11
new venv_sd 3.11 synthdid==0.10.1 black==19.3b0                                                   # pins numpy 1.23, no Python 3.12
new venv_ssc 3.10 "git+https://github.com/microsoft/SparseSC@3b4d2ebd87b41fc8e0ec3e97fcb2be1b689275c0" \
    numpy==1.23.5 scipy==1.10.1 "pandas<2.3" scikit-learn==1.1.3 statsmodels matplotlib           # needs scikit-learn < 1.2
"$R" "$HERE/scripts/install_r.R" "$WORK/rlib"
"$R" "$HERE/scripts/export_r_data.R" "$WORK/data" "$WORK/rlib"
"$WORK/venv_sp/bin/python" -I "$HERE/scripts/make_data.py" "$WORK/data" > "$HERE/out/data.txt"; cat "$HERE/out/data.txt"
for v in venv_sp venv venv_cp venv_psc venv_scm venv_sd venv_ssc; do echo "== $v"; VIRTUAL_ENV="$WORK/$v" "$UV" pip freeze; done > "$HERE/out/versions.txt"
