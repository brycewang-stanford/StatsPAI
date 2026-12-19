"""Python side of the seed-replication study of two stochastic searches.

    python tests/reference_parity/_fixtures/_generate_dec20_design1_seed_study.py

Protocol, fixed before either side was run:

* ``sp.space_filling(20, 3)`` (maximum projection, the default) against
  ``SFDesign::maxpro.optim(maxproLHD(20, 3)$design)``; the outcome of a run
  is the maximum projection criterion of the design it returns.
* ``sp.support_points(sample, 25)`` against ``support::sp(25, 2, dist.samp =
  sample)`` on the 500 x 2 sample ``dec20_design1_support_sample.csv``; the
  outcome is the energy distance between the points and the sample.
* 40 runs a side, seeds 1 to 40. Equivalence margin: 2% of the mean outcome
  of the R runs. Test: two one-sided Welch t-tests at the 5% level.

The criterion functions of the two sides are the same function (compared at
rounding error in ``test_joseph_doe_parity.py``), so a difference between
the sides is a difference between the searches.

Writes ``dec20_design1_support_sample.csv`` and
``dec20_design1_seed_study_py.json``.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import statspai as sp
from statspai.doe.criteria import energy_to_sample

HERE = Path(__file__).parent
SEEDS = range(1, 41)


def sample() -> pd.DataFrame:
    rng = np.random.default_rng(20261226)
    z = rng.normal(size=(500, 2))
    return pd.DataFrame({"a": z[:, 0], "b": 0.6 * z[:, 0] + np.exp(0.5 * z[:, 1])})


def main() -> None:
    frame = sample()
    path = HERE / "dec20_design1_support_sample.csv"
    if not path.exists():
        frame.to_csv(path, index=False, float_format="%.17g")
    frame = pd.read_csv(path, float_precision="round_trip")
    maxpro = [float(sp.space_filling(20, 3, seed=s).criteria["maxpro"]) for s in SEEDS]
    energy = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for s in SEEDS:
            pts = sp.support_points(frame, 25, seed=s).points.to_numpy()
            energy.append(float(energy_to_sample(frame.to_numpy(), pts)))
    out = {
        "seeds": list(SEEDS),
        "space_filling_maxpro_20_3": maxpro,
        "support_points_energy_25": energy,
        "versions": {"statspai": sp.__version__, "numpy": np.__version__},
    }
    (HERE / "dec20_design1_seed_study_py.json").write_text(
        json.dumps(out, indent=1), encoding="utf-8"
    )
    print("wrote dec20_design1_seed_study_py.json")


if __name__ == "__main__":
    main()
