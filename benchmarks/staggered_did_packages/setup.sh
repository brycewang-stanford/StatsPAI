#!/bin/sh
# Environment used for RESULTS.md (run 2026-12-18). Re-run from this folder.
set -e
cd "$(dirname "$0")"
# Python 3.12, not 3.11: moderndid 0.4.1 requires Python >= 3.12. On 3.11 uv silently
# resolves moderndid 0.2.0 instead, so the first (3.11) attempt was discarded.
uv venv --python 3.12 .venv
# StatsPAI: non-editable install from a `git archive` copy of the repo HEAD, so the
# build never writes into the repository.
mkdir -p spsrc
git -C ../.. archive HEAD | tar -x -C spsrc
uv pip install --python .venv/bin/python diff-diff csdid differences "moderndid[didhonest,plots]" pyfixest diff-stream ./spsrc
# Data, exported with the StatsPAI just installed
.venv/bin/python -c "import statspai as sp; sp.datasets.castle_doctrine(event_time=True).to_csv('castle.csv', index=False); sp.datasets.mpdta(simulated=False).to_csv('mpdta.csv', index=False)"
