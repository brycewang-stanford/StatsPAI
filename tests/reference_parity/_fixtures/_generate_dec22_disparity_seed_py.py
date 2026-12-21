"""StatsPAI side of the seed-replication study of
``sp.disparity_decompose(method="smi")`` against R ``causal.decomp::smi``
(2026-12-22). Writes dec22_disparity_py.json.

The design (K seeds spaced 1e5 apart, the margins) is fixed in
_generate_dec22_disparity_R.R and read from dec22_disparity_R.json here,
so both sides use the same seeds:
    PYTHONPATH=src python \
        tests/reference_parity/_fixtures/_generate_dec22_disparity_seed_py.py
"""

import json
from pathlib import Path

import pandas as pd

import statspai as sp

HERE = Path(__file__).parent
ref = json.loads((HERE / "dec22_disparity_R.json").read_text(encoding="utf-8"))
K = int(ref["meta"]["t3"]["K"])
seeds = [1000 + 100000 * k for k in range(K)]
df = pd.read_csv(HERE / "dec22_disparity.csv")
specs = {"A": None, "B": ["s"]}

out = {"meta": {"statspai": sp.__version__, "K": K}}
for spec, inter in specs.items():
    rem = []
    for s in seeds:
        r = sp.disparity_decompose(
            df,
            y="y",
            group="g",
            mediator="m",
            covariates=["c1", "c2"],
            intermediates=inter,
            method="smi",
            seed=s,
        )
        rem.append(r.disparity_remaining)
    out[spec] = {"smi_initial": r.total_disparity, "smi_remaining_by_seed": rem}

(HERE / "dec22_disparity_py.json").write_text(
    json.dumps(out, indent=1) + "\n", encoding="utf-8"
)
