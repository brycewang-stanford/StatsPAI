"""``sp.xttobit_fe`` against R ``plm::pldv(model = "fd", objfun = "lsq")``.

plm 2.6.7, ``_fixtures/xttobit_fe_R.json`` (``_generate_xttobit_fe_R.R``),
same CSV bytes. ``pldv`` uses successive observations and an intercept in
differences, which is a regressor rising by one per observation here. The
tolerance for the truncated sample is that of its optimiser.

Its standard errors are far below the sampling spread and are not compared
for equality; the last test pins the fact on this panel.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
R = json.loads((FIX / "xttobit_fe_R.json").read_text(encoding="utf-8"))
DATA = pd.read_csv(FIX / "xttobit_fe_data.csv")
OPTIONS = dict(id="id", time="t", ll=0, pairs="adjacent")


def test_censored_least_squares():
    fit = sp.xttobit_fe(DATA, y="y", x=["t", "x1", "x2"], **OPTIONS)
    np.testing.assert_allclose(fit.params, R["cens"]["coef"], rtol=1e-8)


def test_truncated_least_squares():
    seen = DATA[DATA["y"] > 0].copy()
    seen["k"] = seen.groupby("id").cumcount()
    fit = sp.xttobit_fe(
        seen, y="y", x=["k", "x1", "x2"], sample="truncated", reps=2, seed=0, **OPTIONS
    )
    np.testing.assert_allclose(fit.params, R["trunc"]["coef"], rtol=1e-6)


def test_pldv_standard_errors_are_too_small():
    """Spread of the censored estimates over samples of the same design."""
    rng = np.random.default_rng(5)
    draws = []
    i, t = DATA["id"].to_numpy(), DATA["t"].to_numpy()
    for _ in range(60):
        a = rng.normal(size=i.max() + 1)[i]
        x1, x2 = 0.6 * a + rng.normal(size=len(i)), rng.normal(size=len(i))
        y = np.maximum(a + x1 - 0.7 * x2 + rng.normal(size=len(i)), 0)
        df = pd.DataFrame({"id": i, "t": t, "x1": x1, "x2": x2, "y": y})
        draws.append(sp.xttobit_fe(df, y="y", x=["t", "x1", "x2"], **OPTIONS).params)
    spread = np.std(np.array(draws), axis=0, ddof=1)
    ours = sp.xttobit_fe(DATA, y="y", x=["t", "x1", "x2"], **OPTIONS).std_errors
    # the standard deviation of 60 draws is within 25% of its expectation
    assert np.all(np.array(R["cens"]["se"])[1:] < 0.75 * spread[1:])
    assert np.all(np.abs(ours.to_numpy()[1:] / spread[1:] - 1) < 0.4)
