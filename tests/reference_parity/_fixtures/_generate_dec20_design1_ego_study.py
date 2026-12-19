"""Python side of the seed-replication study of ``sp.sequential_design``.

    python tests/reference_parity/_fixtures/_generate_dec20_design1_ego_study.py

Protocol, fixed before either side was run:

* The Branin function on the unit square (``DiceKriging::branin``), global
  minimum 0.397887. Ten initial runs and fifteen added by expected
  improvement, Gaussian (squared-exponential) kernel, no noise.
* ``sp.sequential_design(..., n_init=10, n_new=15, seed=s)`` against
  ``DiceOptim::EGO.nsteps`` on a ``DiceKriging::km`` model fitted to a
  10-run maximin Latin hypercube (``_generate_dec20_design1_ego_study_R.R``).
* 20 runs a side, seeds 1 to 20. Outcome of a run: the smallest value found
  minus the global minimum. Equivalence margin: 0.05 (the function ranges
  over about 300). Test: two one-sided Welch t-tests at the 5% level.

The two sides differ in the initial design, in how the kernel parameters
are estimated and in how the acquisition function is maximised (a finite
candidate set here, a genetic optimiser there), so single runs differ by
construction.

Writes ``dec20_design1_ego_study_py.json``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import statspai as sp

HERE = Path(__file__).parent
MINIMUM = 0.397887357729739


def branin(d):
    x1 = 15 * d["a"] - 5
    x2 = 15 * d["b"]
    return (
        (x2 - 5.1 / (4 * np.pi**2) * x1**2 + 5 / np.pi * x1 - 6) ** 2
        + 10 * (1 - 1 / (8 * np.pi)) * np.cos(x1)
        + 10
    )


def main() -> None:
    regret = []
    for s in range(1, 21):
        res = sp.sequential_design(
            branin, {"a": (0, 1), "b": (0, 1)}, n_init=10, n_new=15, seed=s
        )
        regret.append(float(res.best["y"]) - MINIMUM)
    out = {
        "seeds": list(range(1, 21)),
        "regret": regret,
        "versions": {"statspai": sp.__version__, "numpy": np.__version__},
    }
    (HERE / "dec20_design1_ego_study_py.json").write_text(
        json.dumps(out, indent=1), encoding="utf-8"
    )
    print("wrote dec20_design1_ego_study_py.json")


if __name__ == "__main__":
    main()
