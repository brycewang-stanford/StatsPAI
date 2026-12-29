"""Data that three functions used to refuse although nothing is wrong with it.

The answers are known without a reference program: a change of units or of a
column name changes nothing, and an instrument with a shock of zero has weight
zero, so the rest of the table is that of the data without it.
"""

import numpy as np
import pandas as pd
import pytest

import statspai as sp


@pytest.mark.parametrize("method", ["mm", "s"])
@pytest.mark.parametrize("unit", [1e12, 1e-9])
def test_robreg_takes_regressors_in_any_unit(method, unit):
    rng = np.random.default_rng(1)
    x, z = rng.normal(size=(2, 400))
    y = 1 + 2 * x - z + rng.standard_t(3, size=400)
    d = pd.DataFrame({"x": x, "z": z, "y": y})
    ref = sp.robreg("y ~ x + z", data=d, method=method)
    got = sp.robreg("y ~ x + z", data=d.assign(x=d.x * unit), method=method)
    back = np.where(ref.params.index == "x", unit, 1.0)
    # the iterations stop at a relative change of 1e-10
    np.testing.assert_allclose(got.params * back, ref.params, rtol=1e-7)
    np.testing.assert_allclose(got.std_errors * back, ref.std_errors, rtol=1e-7)


@pytest.mark.parametrize("method", ["mm", "s"])
@pytest.mark.parametrize("mean", [1e4, 1e6])
def test_robreg_takes_a_regressor_far_from_zero(method, mean):
    rng = np.random.default_rng(1)
    x, z = rng.normal(size=(2, 400))
    y = 1 + 2 * x - z + rng.standard_t(3, size=400)
    d = pd.DataFrame({"x": x, "z": z, "y": y})
    ref = sp.robreg("y ~ x + z", data=d, method=method).params
    got = sp.robreg("y ~ x + z", data=d.assign(x=d.x + mean), method=method).params
    np.testing.assert_allclose(got[["x", "z"]], ref[["x", "z"]], rtol=1e-6)


def test_robreg_still_refuses_a_collinear_design():
    rng = np.random.default_rng(1)
    x = rng.normal(size=200)
    d = pd.DataFrame({"x": x, "z": 1e12 * x, "y": x + rng.normal(size=200)})
    with pytest.raises(sp.exceptions.MethodIncompatibility, match="collinear"):
        sp.robreg("y ~ x + z", data=d, method="s")


@pytest.mark.parametrize("group, by", [("pop", "k"), ("g", "pop"), ("rate", "pop")])
def test_kitagawa_decompose_takes_any_column_name(group, by):
    rng = np.random.default_rng(2)
    d = pd.DataFrame(
        {
            "g": np.repeat([0, 1], 200),
            "k": rng.integers(0, 4, 400),
            "v": rng.normal(size=400),
        }
    )
    ref = sp.kitagawa_decompose(d, "v", "g", "k")
    named = d.rename(columns={"g": group, "k": by})
    got = sp.kitagawa_decompose(named, "v", group, by)
    cells = named.groupby([group, by])["v"].agg(["mean", "size"]).reset_index()
    again = sp.kitagawa_decompose(cells, "mean", group, by, weights="size")
    for res in (got, again):
        assert res.gap == pytest.approx(ref.gap, rel=1e-12)
        assert res.rate_effect == pytest.approx(ref.rate_effect, rel=1e-12)


def test_rotemberg_summary_with_a_shock_of_zero():
    rng = np.random.default_rng(0)
    names = [f"s{k}" for k in range(6)]
    shares = rng.dirichlet(np.ones(6), size=200) * 0.5
    g = rng.normal(1, 1, 6)
    g[2] = 0.0
    d = pd.DataFrame(shares, columns=names)
    d["x"] = shares @ (g * rng.normal(1, 0.5, 6)) + rng.normal(scale=0.2, size=200)
    d["y"] = -0.5 * d["x"] + rng.normal(size=200)
    shocks = pd.DataFrame({"industry": names, "g": g})
    out = sp.rotemberg_summary(d, y="y", x="x", shares=names, shocks=shocks)
    rest = [k for k in names if k != "s2"]
    ref = sp.rotemberg_summary(
        d, y="y", x="x", shares=rest, shocks=shocks[shocks.industry != "s2"]
    )
    assert out["industries"].loc["s2", "alpha"] == 0
    assert np.isnan(out["industries"].loc["s2", "F"])
    assert out["beta"] == pytest.approx(ref["beta"], rel=1e-12)
    pd.testing.assert_frame_equal(
        out["industries"].loc[rest], ref["industries"].loc[rest], rtol=1e-12
    )
