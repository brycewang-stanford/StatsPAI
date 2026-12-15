"""``sp.bayes_gam`` against 40,000 NUTS draws of the same model in Stan."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"


@pytest.mark.parametrize("family, y", [("poisson", "y"), ("binomial", "b")])
def test_posterior_matches_stan(family, y):
    raw = json.loads((FIX / "bayes_gam_data.json").read_text(encoding="utf-8"))
    ref = json.loads((FIX / "bayes_gam_Stan.json").read_text(encoding="utf-8"))
    d = pd.DataFrame({k: raw[k] for k in ("x", "z", "y", "b")})
    r = ref[family]
    fit = sp.bayes_gam(
        f"{y} ~ z + s(x, k=8)", d, family=family, draws=3000, burnin=400, seed=7
    )
    draws = np.column_stack(
        [
            fit.draws[["Intercept", "z", "sd:s(x)"]].to_numpy(),
            fit.posterior_linpred()[:, :5],
        ]
    )
    ess = np.append(fit.table["ess"].to_numpy(), np.full(5, fit.table["ess"].min()))
    se = np.hypot(draws.std(axis=0, ddof=1) / np.sqrt(ess), r["se"])
    # eight comparisons per family: four combined Monte Carlo errors
    assert (np.abs(draws.mean(axis=0) - r["mean"]) < 4 * se).all()
    assert draws.std(axis=0, ddof=1) == pytest.approx(np.array(r["sd"]), rel=0.15)
