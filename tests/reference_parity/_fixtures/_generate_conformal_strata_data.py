"""Data and splits for ``test_conformal_strata_parity.py``.

Writes ``conformal_strata_fair.csv`` and ``conformal_strata_multidp.csv``
and ``conformal_strata_spec.json`` (the train / calibration rows of every
split, 1-based for R). ``_generate_conformal_strata_R.R`` runs ``cfcausal``
on exactly these rows.

The splits are the ones StatsPAI draws for the seeds the test uses,
reproduced here from the documented rules:

* ``sp.conformal_fair_ite``: ``np.random.default_rng(seed).permutation(n)``,
  the first ``n // 2`` rows fit the two outcome regressions, the rest
  calibrate; calibration is by protected group and arm.
* ``sp.conformal_ite_multidp``: one generator
  ``np.random.default_rng(seed)``; stage ``k`` takes the ``k``-th
  ``permutation(n)`` from it, the first ``n // 2`` rows fit, the rest
  calibrate by arm.

If either rule changes the test fails, as it should: the fixture would no
longer describe the same computation.

Run from the repository root::

    python tests/reference_parity/_fixtures/_generate_conformal_strata_data.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent

FAIR_CASES = ((1, 0.1), (5, 0.2))
MULTIDP_CASES = ((0, 0.1), (3, 0.2))


def main() -> None:
    rng = np.random.default_rng(2026122001)

    # ---- fair: three protected groups, the third too small to calibrate ---
    n = 420
    grp = rng.choice([0, 1, 2], size=n, p=[0.55, 0.42, 0.03])
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    d = rng.integers(0, 2, size=n)
    noise = np.where(grp == 1, 1.2, 0.5) * rng.normal(size=n)
    y = 1.0 + 0.6 * x1 - 0.4 * x2 + d * (1.5 + 0.5 * x1) + 0.3 * grp + noise
    fair = pd.DataFrame({"y": y, "d": d, "x1": x1, "x2": x2, "grp": grp})
    fair.to_csv(HERE / "conformal_strata_fair.csv", index=False, float_format="%.17g")

    # ---- multidp: two decision points --------------------------------------
    n = 400
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    d1 = rng.integers(0, 2, size=n)
    y1 = 0.5 * x1 + d1 * (1.0 + 0.3 * x2) + rng.normal(scale=0.6, size=n)
    d2 = rng.integers(0, 2, size=n)
    y2 = 0.4 * y1 - 0.3 * x2 + d2 * (0.8 - 0.2 * x1) + rng.normal(scale=0.7, size=n)
    multi = pd.DataFrame({"x1": x1, "x2": x2, "d1": d1, "y1": y1, "d2": d2, "y2": y2})
    multi.to_csv(
        HERE / "conformal_strata_multidp.csv", index=False, float_format="%.17g"
    )

    spec: dict = {"fair": {}, "multidp": {}}
    fair = pd.read_csv(HERE / "conformal_strata_fair.csv")
    dd = fair["d"].to_numpy(dtype=int)
    gg = fair["grp"].to_numpy(dtype=int)
    for seed, alpha in FAIR_CASES:
        n = len(fair)
        perm = np.random.default_rng(seed).permutation(n)
        train, cal = perm[: n // 2], perm[n // 2 :]
        case: dict = {"alpha": alpha, "train": {}, "calib": {}}
        for arm in (1, 0):
            case["train"][str(arm)] = (train[dd[train] == arm] + 1).tolist()
        for g in (0, 1, 2):
            case["calib"][str(g)] = {
                str(arm): (cal[(dd[cal] == arm) & (gg[cal] == g)] + 1).tolist()
                for arm in (1, 0)
            }
        spec["fair"][f"{seed}_{alpha}"] = case

    multi = pd.read_csv(HERE / "conformal_strata_multidp.csv")
    for seed, alpha in MULTIDP_CASES:
        n = len(multi)
        r = np.random.default_rng(seed)
        stages = []
        for treat in ("d1", "d2"):
            dk = multi[treat].to_numpy(dtype=int)
            perm = r.permutation(n)
            train, cal = perm[: n // 2], perm[n // 2 :]
            stages.append(
                {
                    str(arm): {
                        "train": (train[dk[train] == arm] + 1).tolist(),
                        "calib": (cal[dk[cal] == arm] + 1).tolist(),
                    }
                    for arm in (1, 0)
                }
            )
        spec["multidp"][f"{seed}_{alpha}"] = {"alpha": alpha, "stages": stages}

    (HERE / "conformal_strata_spec.json").write_text(
        json.dumps(spec, indent=1), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
