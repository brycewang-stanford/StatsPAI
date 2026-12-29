"""``sp.frontier`` against Stata 18 with a covariate 8 standard deviations from 0.

Fixture: ``_fixtures/_generate_frontier_origin_Stata.do``. The covariate enters
the variance of ``u`` (``uhet``), the variance of ``v`` (``vhet``) or the mean of
``u`` (``cm``). The search bounds the constants of these equations, and while
the covariate was not centred the bound was binding: ``usigma=`` gave the slope
-0.728 for -0.808 without a warning.

Coefficients and log-likelihoods are compared with Stata's ``frontier``.
Standard errors are compared with ``frontier`` for ``cm``. For ``uhet`` and
``vhet`` they are compared with Stata's ``ml`` on the same likelihood: at the
same maximum ``frontier`` reports others, 10 percent larger for ``uhet``, that
neither ``ml`` nor the analytic Hessian of R ``sfaR::sfacross`` reproduces.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
STATA = pd.read_csv(FIX / "frontier_origin_Stata.csv", na_values=".").set_index(
    ["fit", "term"]
)
# Stata's name -> ours; Stata models log variances, we log standard deviations
HET = {"y:z": "z", "y:_cons": "Intercept"}
FITS = {
    "uhet": (
        dict(y="y", usigma=["x"]),
        "uhet_ml",
        {
            **HET,
            "lnsig2u:x": "u_x",
            "lnsig2u:_cons": "u__cons",
            "lnsig2v:_cons": "ln_sigma_v",
        },
    ),
    "vhet": (
        dict(y="y", vsigma=["x"]),
        "vhet_ml",
        {
            **HET,
            "lnsig2v:x": "v_x",
            "lnsig2v:_cons": "v__cons",
            "lnsig2u:_cons": "ln_sigma_u",
        },
    ),
    "cm": (
        dict(y="mean", dist="truncated-normal", emean=["x"]),
        "cm",
        {
            "mean:z": "z",
            "mean:_cons": "Intercept",
            "mu:x": "mu_x",
            "mu:_cons": "mu__cons",
        },
    ),
}


@pytest.mark.parametrize("name", list(FITS))
def test_frontier_with_a_covariate_far_from_zero(name):
    data = pd.read_csv(FIX / "frontier_origin_data.csv")
    assert data["x"].mean() / data["x"].std() > 7.5
    kw, se_from, terms = FITS[name]
    fit = sp.frontier(data, x=["z"], **kw)
    size = np.array([0.5 if t.startswith("lnsig2") else 1.0 for t in terms])
    ours = list(terms.values())
    b = STATA.loc[name].loc[list(terms), "b"].to_numpy()
    se = STATA.loc[se_from].loc[list(terms), "se"].to_numpy()
    np.testing.assert_allclose(fit.params[ours], b * size, rtol=1e-6)
    np.testing.assert_allclose(fit.std_errors[ours], se * size, rtol=1e-6)
    assert fit.diagnostics["log_likelihood"] == pytest.approx(
        STATA.loc[(name, "ll"), "b"], rel=1e-10
    )
