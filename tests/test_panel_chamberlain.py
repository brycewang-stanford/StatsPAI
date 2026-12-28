"""``sp.panel(method='chamberlain')``: input handling, identities, refusals.

The numbers are compared with Stata and R in
``tests/reference_parity/test_chamberlain_parity.py``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import DataInsufficient, MethodIncompatibility

HOW = dict(entity="id", time="t", method="chamberlain")
BOTH = pytest.mark.parametrize("how", [HOW], ids=["gls"])


@pytest.fixture(scope="module")
def d():
    rng = np.random.default_rng(1982)
    n, t = 120, 4
    unit = np.repeat(np.arange(n), t)
    a = rng.normal(size=n)[unit]
    out = pd.DataFrame({"id": unit, "t": np.tile(np.arange(1, t + 1), n)})
    out["z"] = rng.normal(size=n)[unit]
    out["x1"] = 0.6 * a + rng.normal(size=n * t)
    out["x2"] = rng.normal(size=n * t) - 0.3 * out["x1"]
    out["y"] = 1 + 0.5 * out["x1"] - 0.3 * out["x2"] + 0.2 * out["z"] + a
    out["y"] += rng.normal(size=n * t) + 0.1 * out["t"]
    return out


@BOTH
def test_row_order_labels_and_units_of_measurement(d, how):
    base = sp.panel(d, "y ~ x1 + x2", **how)
    other = d.sample(frac=1, random_state=3)
    other.index = [f"row{i}" for i in range(len(other))]
    other["id"] = "unit " + other["id"].astype(str)
    fit = sp.panel(other, "y ~ x1 + x2", **how)
    np.testing.assert_allclose(fit.params[base.params.index], base.params, rtol=1e-10)
    np.testing.assert_allclose(
        fit.std_errors[base.params.index], base.std_errors, rtol=1e-10
    )
    # fitted values sit on their own rows
    order = d.sample(frac=1, random_state=3).index
    np.testing.assert_allclose(
        fit.predict(as_series=True)[other.index],
        base.predict(as_series=True)[order],
        rtol=1e-9,
    )
    scaled = sp.panel(d.assign(x1=d.x1 * 1e6, y=d.y * 1e-4), "y ~ x1 + x2", **how)
    for name in ("x1", "_lambda_x1_t3"):
        assert scaled.params[name] * 1e10 == pytest.approx(base.params[name], rel=1e-8)
        assert scaled.std_errors[name] * 1e10 == pytest.approx(
            base.std_errors[name], rel=1e-8
        )


def test_mundlak_is_the_projection_with_equal_coefficients(d):
    """x_i1 ... x_iT with one common coefficient is T times the unit mean:
    both slopes are the within estimate."""
    chamberlain = sp.panel(d, "y ~ x1 + x2 + z", **HOW)
    mundlak = sp.panel(d, "y ~ x1 + x2 + z", entity="id", time="t", method="mundlak")
    within = sp.panel(d, "y ~ x1 + x2", entity="id", time="t", method="fe")
    for fit in (chamberlain, mundlak):
        np.testing.assert_allclose(
            fit.params[["x1", "x2"]], within.params[["x1", "x2"]], rtol=1e-10
        )
    # z does not vary over time: its copies are not in the projection
    assert "z" in chamberlain.params and "_lambda_z_t1" not in chamberlain.params
    assert "_lambda_z_t1" in chamberlain.model_info["projection_omitted"]


@BOTH
def test_predict(d, how):
    fit = sp.panel(d, "y ~ x1 + x2 + z", **how)
    np.testing.assert_allclose(fit.predict(d), fit.predict(), rtol=1e-10)
    some = d[d["id"].isin([3, 50])].iloc[::-1]
    np.testing.assert_allclose(
        fit.predict(newdata=some, as_series=True),
        fit.predict(as_series=True)[some.index],
        rtol=1e-10,
    )
    with pytest.raises(MethodIncompatibility, match="no value of 'x1' in period 4"):
        fit.predict(d[d["t"] < 4])
    with pytest.raises(MethodIncompatibility, match="missing column"):
        fit.predict(d.drop(columns="x2"))
    with pytest.raises(MethodIncompatibility, match="not available"):
        fit.predict(d, what="confidence")
    with pytest.raises(MethodIncompatibility, match="more than one row"):
        fit.predict(pd.concat([d, d.iloc[:1]]))
    later = pd.concat([d, d[d["t"] == 4].assign(t=5)])
    assert np.isfinite(fit.predict(later)).all()


@BOTH
def test_refusals(d, how):
    with pytest.raises(MethodIncompatibility, match="1 of 120 units"):
        sp.panel(d.iloc[1:], "y ~ x1", **how)
    with pytest.raises(MethodIncompatibility, match="only once"):
        sp.panel(pd.concat([d, d.iloc[:1]]), "y ~ x1", **how)
    with pytest.raises(DataInsufficient, match="too few"):
        sp.panel(d[d["id"] < 9], "y ~ x1 + x2", **how)
    with pytest.raises(DataInsufficient, match="two periods"):
        sp.panel(d[d["t"] == 1], "y ~ x1", **how)
    with pytest.raises(DataInsufficient, match="no unit has complete rows"):
        sp.panel(d[(d["id"] + d["t"]) % 4 > 0], "y ~ x1", balance=True, **how)
    with pytest.raises(MethodIncompatibility, match="not numeric"):
        sp.panel(d.assign(g=np.where(d.x2 > 0, "a", "b")), "y ~ x1 + g", **how)


def test_balance_uses_the_units_left_after_missing_values(d):
    gap = d.copy()
    gap.loc[[0, 401], "x1"] = np.nan
    whole = d[~d["id"].isin([0, 100])]
    for how in (HOW,):
        fit = sp.panel(gap, "y ~ x1", balance=True, **how)
        ref = sp.panel(whole, "y ~ x1", **how)
        np.testing.assert_allclose(fit.params, ref.params, rtol=1e-12)
        assert fit.diagnostics["N entities"] == 118


def test_joint_test_needs_enough_clusters(d):
    """Two clusters, eight terms (method='mundlak': test_panel_cre_theta)."""
    with pytest.warns(RuntimeWarning, match="could not be computed"):
        fit = sp.panel(d.assign(st=d["id"] % 2), "y ~ x1 + x2", cluster="st", **HOW)
    assert "rank 1" in fit.diagnostics["CRE Wald error"]
    assert "CRE Wald chi2" not in fit.diagnostics
