#!/bin/sh
# Re-run every comparison. Usage: sh run_all.sh   (from this folder)
set -e
D="$(cd "$(dirname "$0")" && pwd)"
cd "$D"
for p in statspai diffdiff csdid differences moderndid diffstream pyfixest; do
  .venv/bin/python -I scripts/run_$p.py "$D" > out/$p.log 2>&1 || echo "run_$p.py exited non-zero"
done
Rscript scripts/run_r_did.R "$D" 2>/dev/null > out/r_did.txt
Rscript scripts/run_r_other.R "$D" 2>/dev/null | grep -E "RESULT|versions" > out/r_other.txt
.venv/bin/python -I scripts/collect.py "$D" > out/summary.md
cat out/summary.md
