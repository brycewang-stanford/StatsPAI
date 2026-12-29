"""Regressors in the billions, or far from zero, give the same answer.

``tests/test_units_contract.py`` multiplies the data by 2^10. Total assets in
yuan are 2^40, and a Unix timestamp is 2^31 seconds away from zero with a
spread of a day. There the information matrix loses all its digits, a floor
on a variance is above the variance, and a stopping rule on the coefficient is
met at the first step. Every estimator below reported wrong numbers without a
word on such data.

The reference is the same fit on the regressor in ordinary units: slopes and
their standard errors must agree, and only the constant may move with the
origin.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import statspai as sp

BIG = 2.0**40
FAR = 2.0**31


def _grid(x):
    """``x`` on a grid of 2^-17, so that adding 2^31 after times 2^17 is exact."""
    return np.round(np.asarray(x, dtype=float) * 2.0**17) / 2.0**17


def _slopes(result, names):
    return np.array(
        [[float(result.params[v]), float(result.std_errors[v])] for v in names]
    )


def _invariant(fit, data, x, names, own, rtol=1e-6, far=True):
    """``fit(data)`` against fits with ``x`` in other units and origins.

    ``names`` are the coefficients compared; those in ``own`` belong to ``x``
    and are multiplied back.
    """
    data = data.assign(**{x: _grid(data[x])})
    base = _slopes(fit(data), names)
    mine = np.array([v in own for v in names])
    versions = [(BIG, 0.0)] + ([(2.0**17, FAR)] if far else [])
    for unit, origin in versions:
        got = _slopes(fit(data.assign(**{x: data[x] * unit + origin})), names)
        got[mine] *= unit
        np.testing.assert_allclose(got, base, rtol=rtol)


@pytest.fixture(scope="module")
def cross():
    rng = np.random.default_rng(0)
    n = 400
    x, z = rng.normal(8.0, 1.0, n), rng.normal(size=n)
    u = 0.7 * (x - 8.0) - 0.5 * z
    d = pd.DataFrame({"x": x, "z": z, "g": rng.integers(0, 40, n)})
    d["ord"] = np.digitize(u + rng.logistic(size=n), [-1.0, 0.8])
    util = np.column_stack([np.zeros(n), u, -0.5 * u]) + rng.gumbel(size=(n, 3))
    d["cat"] = util.argmax(axis=1)
    return d


# --------------------------------------------------------------------
# Categorical outcomes: variances were floored at 1e-20
# --------------------------------------------------------------------


@pytest.mark.parametrize("vce", ["nonrobust", "robust", "cluster"])
@pytest.mark.parametrize("name", ["ologit", "oprobit", "mlogit"])
def test_categorical_outcomes(cross, name, vce):
    how = {"cluster": "g"} if vce == "cluster" else {"robust": vce}
    outcome = "cat" if name == "mlogit" else "ord"
    names = ["[1]x", "[2]x", "[1]z", "[2]z"] if name == "mlogit" else ["x", "z"]
    _invariant(
        lambda d: getattr(sp, name)(f"{outcome} ~ x + z", data=d, **how),
        cross,
        "x",
        names,
        [v for v in names if v.endswith("x")],
    )


def test_mlogit_constraint_and_cutpoints(cross):
    big = cross.assign(x=cross.x * BIG)
    one = sp.mlogit("cat ~ x + z", data=cross, constraints="[1]x = [2]x")
    two = sp.mlogit("cat ~ x + z", data=big, constraints="[1]x = [2]x")
    np.testing.assert_allclose(two.params["[1]x"] * BIG, one.params["[1]x"], rtol=1e-6)
    np.testing.assert_allclose(two.params["[1]x"], two.params["[2]x"], rtol=1e-12)
    np.testing.assert_allclose(
        two.std_errors["[2]_cons"], one.std_errors["[2]_cons"], rtol=1e-6
    )
    # the cut-points take up a shift: cut + shift * slope
    d = cross.assign(x=_grid(cross.x))
    a = sp.ologit("ord ~ x + z", data=d)
    b = sp.ologit("ord ~ x + z", data=d.assign(x=d.x + 2.0**20))
    np.testing.assert_allclose(
        b.params["/cut1"], a.params["/cut1"] + 2.0**20 * a.params["x"], rtol=1e-9
    )
    np.testing.assert_allclose(b.predicted_probs, a.predicted_probs, rtol=1e-7)
    # the fit keeps the regressors of the user for sp.ordinal_gof
    np.testing.assert_array_equal(b._ordinal_state["X"][:, 0], d.x + 2.0**20)


def test_clogit():
    rng = np.random.default_rng(1)
    n = 250
    x, z = rng.normal(8.0, 1.0, (n, 3)), rng.normal(size=(n, 3))
    pick = (0.8 * x - 0.5 * z + rng.gumbel(size=(n, 3))).argmax(axis=1)
    d = pd.DataFrame({"case": np.repeat(np.arange(n), 3), "x": x.ravel()})
    d["z"] = z.ravel()
    d["y"] = (np.arange(3)[None, :] == pick[:, None]).ravel().astype(int)
    _invariant(
        lambda f: sp.clogit("y ~ x + z", data=f, group="case"),
        d,
        "x",
        ["x", "z"],
        ["x"],
    )


# --------------------------------------------------------------------
# Spatial maximum likelihood: variances were floored at 1e-12
# --------------------------------------------------------------------


@pytest.fixture(scope="module")
def ring():
    rng = np.random.default_rng(2)
    n = 80
    W = np.zeros((n, n))
    for i in range(n):
        W[i, (i - 1) % n] = W[i, (i + 1) % n] = 1.0
    x, z = rng.normal(8.0, 1.0, n), rng.normal(size=n)
    e = np.linalg.solve(np.eye(n) - 0.2 * W, x + z + rng.normal(size=n))
    return W, pd.DataFrame({"y": e, "x": x, "z": z})


@pytest.mark.parametrize("vce", ["eim", "oim"])
@pytest.mark.parametrize("name", ["sar", "sdm", "sem", "sac", "sdem", "gns"])
def test_spatial_ml(ring, name, vce):
    W, d = ring
    names = ["x", "z"]
    names += [] if name in ("sem", "sdem") else ["rho"]
    names += [] if name in ("sar", "sdm") else ["lambda"]
    own = ["x"]
    if name in ("sdm", "sdem", "gns"):
        names, own = names + ["W_x"], ["x", "W_x"]
    _invariant(
        lambda f: getattr(sp, name)(W, data=f, formula="y ~ x + z", vce=vce),
        d,
        "x",
        names,
        own,
    )


def test_slx(ring):
    W, d = ring
    _invariant(
        lambda f: sp.slx(W, data=f, formula="y ~ x + z"),
        d,
        "x",
        ["x", "z", "W_x"],
        ["x", "W_x"],
    )


# --------------------------------------------------------------------
# Survival and panel
# --------------------------------------------------------------------


def _values(fit, data, x, rtol=1e-6, far=True, back=None):
    """``fit(data)`` returns numbers that do not depend on the units of ``x``."""
    data = data.assign(**{x: _grid(data[x])})
    base = np.asarray(fit(data), dtype=float)
    versions = [(BIG, 0.0)] + ([(2.0**17, FAR)] if far else [])
    for unit, origin in versions:
        got = np.array(fit(data.assign(**{x: data[x] * unit + origin})), dtype=float)
        if back is not None:
            got[back] *= unit
        np.testing.assert_allclose(got, base, rtol=rtol)


@pytest.mark.parametrize("vce", ["robust", "model"])
def test_finegray(vce):
    rng = np.random.default_rng(3)
    n = 250
    d = pd.DataFrame({"x": rng.normal(8.0, 1.0, n), "z": rng.normal(size=n)})
    t1 = rng.exponential(np.exp(-0.5 * (d.x - 8.0) + 0.3 * d.z))
    t2, c = rng.exponential(1.5, n), rng.exponential(2.0, n)
    d["t"] = np.minimum(np.minimum(t1, t2), c)
    d["e"] = np.where(d.t == t1, 1, np.where(d.t == t2, 2, 0))

    def fit(f):
        r = sp.finegray(f, duration="t", event="e", x=["x", "z"], vce=vce)
        return [r.params[0], r.bse[0], r.params[1], r.bse[1], r.loglik]

    _values(fit, d, "x", back=[0, 1])


@pytest.fixture(scope="module")
def panel():
    rng = np.random.default_rng(4)
    N, T = 30, 12
    f, lam = rng.normal(size=T), rng.normal(size=N)
    x = rng.normal(8.0, 1.0, (N, T)) + 0.8 * lam[:, None] * f
    z = rng.normal(size=(N, T))
    y = 0.5 * x - z + lam[:, None] * f + 0.3 * rng.normal(size=(N, T))
    i, t = np.meshgrid(np.arange(N), np.arange(T), indexing="ij")
    return pd.DataFrame(
        {"i": i.ravel(), "t": t.ravel(), "y": y.ravel(), "x": x.ravel()}
    ).assign(z=z.ravel())


@pytest.mark.parametrize("robust", [True, False])
def test_interactive_fe(panel, robust):
    # the model has no constant, so only the units are free
    _invariant(
        lambda d: sp.interactive_fe(
            d, y="y", x=["x", "z"], id="i", time="t", n_factors=1, robust=robust
        ),
        panel,
        "x",
        ["x", "z"],
        ["x"],
        far=False,
    )


def test_panel_specification_tests(panel):
    def lm(d):
        return sp.panel_lm_test(d, "y ~ x + z", id="i", time="t").table["statistic"]

    def cd(d):
        return [sp.pcdtest(d, formula="y ~ x + z", id="i", time="t").statistic]

    _values(lm, panel, "x")
    _values(cd, panel, "x")
