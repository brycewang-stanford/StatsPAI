"""Python side of the SECOND, powered seed study of four GRF-family forests.

The first study (``_generate_grf_family_seed_mc_py.py``, 50 seeds) did not
establish equivalence with ``grf`` for ``sp.lm_forest``,
``sp.multi_regression_forest``, ``sp.probability_forest`` and
``sp.quantile_forest``: the seed means were close, but a test-point
prediction is too noisy for 50 seeds. This study was specified before any of
its fits was run and is not pooled with the first:

* same data, same statistics (the five test points), same margin of 0.1
  sampling SD, both engines at their defaults;
* 300 NEW seeds per engine, ``900000001 + 100000 k``, k = 1..300 (disjoint
  from the first study's ``1000 + 100000 k``);
* the sampling SD is the one frozen by the first study
  (``grf_family_seed_mc_R.json``, ``*_sampling_sd``);
* reported whichever way it comes out; no further seeds afterwards.

Run from the repository root, one or several kinds per process (each run
merges its kinds into ``grf_family_seed_mc2_py.json``)::

    python tests/reference_parity/_fixtures/_generate_grf_family_seed_mc2_py.py \\
        lm multi_regression probability quantile
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "grf_family_seed_mc2_py.json"
K_SEEDS = 300
KINDS = ("lm", "multi_regression", "probability", "quantile")

_spec = importlib.util.spec_from_file_location(
    "_first_study", HERE / "_generate_grf_family_seed_mc_py.py"
)
first = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(first)


def main() -> None:
    import statspai as sp

    kinds = sys.argv[1:] or list(KINDS)
    assert set(kinds) <= set(KINDS), kinds
    done: dict = {}
    for kind in kinds:
        rows = []
        for k in range(1, K_SEEDS + 1):
            rows.append(first.fit_once((kind, 900000001 + 100000 * k))[1])
            if k % 50 == 0:
                print(f"{kind}: {k}/{K_SEEDS}", flush=True)
        done[kind] = rows
    out = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    out.update(done)
    out["meta"] = {
        "statspai": sp.__version__,
        "python": sys.version.split()[0],
        "n": first.N_ROWS,
        "seeds": "900000001 + 100000 k, k = 1..300",
        "points": first.POINTS.tolist(),
        "quantiles": list(first.QUANTILES),
    }
    OUT.write_text(json.dumps(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
