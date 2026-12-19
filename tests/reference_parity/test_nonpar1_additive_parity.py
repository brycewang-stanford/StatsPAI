"""``sp.npadditive`` against R ``RBF::backf.cl`` and ``rmargint::margint.cl``.

Frozen reference: ``_fixtures/nonpar1_additive_R.json`` from
``_generate_nonpar1_additive_R.R`` (RBF 2.1.1, rmargint 2.0.3) on
``_fixtures/np_kernel_data.csv`` (150 rows, the data of the np fixture).

Conventions the numbers depend on
---------------------------------
* Both packages use the Epanechnikov kernel on [-1, 1]: ``kernel=
  "epanechnikov"`` here (the default is the Gaussian kernel).
* ``backf.cl`` and ``method="backfitting"`` centre every component at its
  sample mean and take the mean of ``y`` as the intercept. Compared as
  returned.
* ``margint.cl`` does not centre its components (it subtracts its own
  intercept ``mu``, the mean of the full regression over the product of
  the marginals); ``method="integration"`` centres them at the sample
  mean. The components differ by one constant each; the reference is
  centred before the comparison.
* Out-of-sample curves are located differently again (``backf.cl`` does
  not re-centre predictions at new points), so ``curve()`` is compared up
  to a constant: differences between points.
* Neither package reports standard errors; ``method="two-step"`` has no
  reference. Both are covered by the known-truth test below.

Tolerance: the backfitting iterations stop at 1e-11 relative here and at
1e-14 in R, so components agree to about 1e-11 (observed 6e-12);
marginal integration is a closed form (observed 1e-15).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
R = json.loads((FIX / "nonpar1_additive_R.json").read_text(encoding="utf-8"))
XS = ["a", "b"]


@pytest.fixture(scope="module")
def data() -> pd.DataFrame:
    return pd.read_csv(FIX / "np_kernel_data.csv", float_precision="round_trip")


def _shape(values) -> np.ndarray:
    """A curve up to its location: differences from the first point."""
    values = np.asarray(values, dtype=float)
    return values[1:] - values[0]


@pytest.mark.parametrize("case", ["backfit_d0", "backfit_d1", "backfit_d2"])
def test_npadditive_backfitting_matches_rbf(data, case):
    ref = R[case]
    res = sp.npadditive(
        data,
        "y",
        XS,
        method="backfitting",
        bandwidth=ref["windows"],
        degree=ref["degree"],
        kernel="epanechnikov",
    )
    assert res.converged
    assert res.intercept == pytest.approx(ref["alpha"], rel=1e-14)
    for v in XS:
        np.testing.assert_allclose(
            res.components[v].to_numpy(), ref[v], rtol=0, atol=1e-9, err_msg=v
        )
        curve = res.curve(v, np.asarray(R["point"][v], dtype=float))
        np.testing.assert_allclose(
            _shape(curve["f"]), _shape(ref[f"point_{v}"]), rtol=0, atol=1e-9
        )
    np.testing.assert_allclose(
        res.fitted, res.intercept + res.components.sum(axis=1), atol=1e-13
    )


@pytest.mark.parametrize("case,degree", [("integration_d0", 0), ("integration_d1", 1)])
def test_npadditive_integration_matches_rmargint(data, case, degree):
    ref = R[case]
    res = sp.npadditive(
        data,
        "y",
        XS,
        method="integration",
        bandwidth=ref["windows"],
        bandwidth_first=ref["windows"],
        degree=degree,
        kernel="epanechnikov",
    )
    for v in XS:
        g = np.asarray(ref[v], dtype=float)
        np.testing.assert_allclose(
            res.components[v].to_numpy(), g - g.mean(), rtol=0, atol=1e-12, err_msg=v
        )
        curve = res.curve(v, np.asarray(R["point"][v], dtype=float))
        np.testing.assert_allclose(
            _shape(curve["f"]), _shape(ref[f"point_{v}"]), rtol=0, atol=1e-12
        )
    # the two components are shifted by the same constant in rmargint
    shifts = [float(np.mean(ref[v])) for v in XS]
    assert shifts[0] == pytest.approx(shifts[1], abs=1e-12)


@pytest.mark.parametrize("method", ["backfitting", "integration", "two-step"])
def test_npadditive_recovers_known_components(method):
    """y = 1 + sin(a) + b^2 + noise (sd 0.2), n = 600: each centred
    component is recovered with root mean squared error below 0.08 (the
    seeded draws give 0.025 and 0.05), and the reported standard errors
    have the size of the error they describe."""
    rng = np.random.default_rng(5)
    n = 600
    df = pd.DataFrame(rng.uniform(-2, 2, (n, 2)), columns=XS)
    df["y"] = 1 + np.sin(df["a"]) + df["b"] ** 2 + 0.2 * rng.normal(size=n)
    res = sp.npadditive(df, "y", XS, method=method, bandwidth=0.3)
    truth = {"a": np.sin(df["a"]), "b": df["b"] ** 2}
    assert res.intercept == pytest.approx(df["y"].mean(), rel=1e-13)
    for v in XS:
        centred = truth[v] - truth[v].mean()
        rmse = float(np.sqrt(np.mean((res.components[v] - centred) ** 2)))
        assert rmse < 0.08, (method, v, rmse)
        assert abs(float(res.components[v].mean())) < 1e-12
        se = float(np.sqrt(np.mean(res.component_se[v] ** 2)))
        assert 0.25 * rmse < se < 4 * rmse, (method, v, se, rmse)
