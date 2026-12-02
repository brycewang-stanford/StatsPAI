"""``sp.hdfe_ols`` refuses a weighted robust variance and says where to go.

The alternative it names, ``sp.feols(vcov="HC1", weights=...)``, is checked
against the weighted least-squares dummy-variable sandwich computed by hand.
"""

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import MethodIncompatibility


@pytest.fixture(scope="module")
def panel():
    df = sp.dgp_panel(seed=3)
    rng = np.random.default_rng(0)
    df["w"] = rng.uniform(0.5, 2.0, size=len(df))
    return df


def test_weighted_hc_variance_is_refused_with_a_feols_hint(panel):
    with pytest.raises(MethodIncompatibility) as err:
        sp.hdfe_ols("y ~ x | unit + time", panel, vce="hc1", weights="w")
    assert "sp.feols" in err.value.recovery_hint
    assert "weights" in err.value.recovery_hint


def test_weighted_bias_reduced_variance_is_refused_with_a_cluster_hint(panel):
    with pytest.raises(MethodIncompatibility) as err:
        sp.hdfe_ols(
            "y ~ x | unit + time", panel, vce="CR2", cluster="unit", weights="w"
        )
    assert "cluster=" in err.value.recovery_hint


def test_the_hinted_feols_call_equals_the_weighted_lsdv_hc1_sandwich(panel):
    fit = sp.feols("y ~ x | unit + time", panel, vcov="HC1", weights="w")

    y = panel["y"].to_numpy()
    w = panel["w"].to_numpy()
    dummies = pd.concat(
        [
            pd.get_dummies(panel["unit"], prefix="u", dtype=float),
            pd.get_dummies(panel["time"], prefix="t", drop_first=True, dtype=float),
        ],
        axis=1,
    )
    X = np.column_stack([panel["x"].to_numpy(), dummies.to_numpy()])
    n, k = X.shape
    bread = np.linalg.inv(X.T @ (w[:, None] * X))
    beta = bread @ X.T @ (w * y)
    resid = y - X @ beta
    score = X * (w * resid)[:, None]
    vcov = n / (n - k) * bread @ (score.T @ score) @ bread

    # Same estimator written two ways; the gap is solver round-off.
    assert float(fit.params["x"]) == pytest.approx(beta[0], rel=1e-9)
    assert float(fit.std_errors["x"]) == pytest.approx(np.sqrt(vcov[0, 0]), rel=1e-8)
