#!/bin/sh
# Build the environments, a private R library and the data files. Nothing is written to your own R library.
# Usage: sh setup.sh [work dir]      Needs uv and R on the path (or UV=, RSCRIPT=).
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"; WORK="${1:-${RDCMP_WORK:-${TMPDIR:-/tmp}/rd_packages}}"
UV="${UV:-uv}"; R="${RSCRIPT:-Rscript}"
mkdir -p "$WORK/data" "$WORK/rlib" "$WORK/rlib400"; WORK="$(cd "$WORK" && pwd)"
new() { "$UV" venv -q --clear --python 3.12 "$WORK/$1"; n="$1"; shift; VIRTUAL_ENV="$WORK/$n" "$UV" pip install -q "$@"; }
new venv statspai==1.67.0 "rdrobust[speed]==2.1.4" rddensity==3.0.1 rdlocrand==3.0.1 rdpower==2.0.1 rdmulti==2.0.1 \
    rd2d==1.0.0 rdhte==0.1.0 rdhonest==0.0.1 rdd==0.0.3 doubleml==0.11.5 causalpy==0.9.0 diff-diff==4.3.0 causaldata==0.1.5 \
    numpy==2.5.5 pandas==3.1.2 scipy==1.18.1
new venv_plain rdrobust==2.1.4 rddensity==3.0.1 numpy==2.5.5 pandas==3.1.2 scipy==1.18.1      # no numba
new venv_rust rdrobust-rust==0.1.1 numpy==2.5.5 pandas==3.1.2
new venv_dowhy dowhy==0.14                                                                     # resolves an older scipy
new venv_other stataflow==1.4.0 insurance-rdd==0.1.1 lddtest==0.1.2 plotly                     # these pin pandas < 3
"$R" "$HERE/scripts/install_r.R" "$WORK/rlib" "$WORK/rlib400"
"$WORK/venv/bin/python" -I "$HERE/scripts/make_data.py" "$WORK/data" | tee "$HERE/out/data.txt"
for v in venv venv_plain venv_rust venv_other venv_dowhy; do echo "== $v"; VIRTUAL_ENV="$WORK/$v" "$UV" pip freeze; done > "$HERE/out/versions.txt"
