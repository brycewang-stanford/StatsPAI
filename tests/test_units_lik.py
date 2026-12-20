"""Estimates of the likelihood models do not depend on the units of the data.

Every test states an exact property of the model: with the outcome times
``c`` the coefficients and standard errors are ``c`` times as large, with a
covariate times ``c`` its coefficient is divided by ``c`` and nothing else
moves. ``c`` is a power of two, so the data themselves carry no rounding and
the tolerances only cover the stopping rule of each optimiser: 1e-6, the
parity standard, unless a test says otherwise (most cases agree to 1e-9).
"""

import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp

SCALES = [2.0**10, 2.0**-10, 2.0**17, 2.0**-17]
RTOL = 1e-6


@pytest.fixture(autouse=True)
def _quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


def _scaled(df, columns, c):
    out = df.copy()
    out[columns] = out[columns] * c
    return out


def _by(index, columns, c):
    """1/c for the coefficients of ``columns``, one for the others."""
    last = [str(k).split(":")[-1].replace("phi_", "") for k in index]
    return np.array([1.0 / c if k in columns else 1.0 for k in last])


def _same(a, b, rtol=RTOL):
    np.testing.assert_allclose(
        np.asarray(a, float), np.asarray(b, float), rtol=rtol, atol=0.0
    )


# ------------------------------------------------------------- frontier
@pytest.fixture(scope="module")
def front():
    rng = np.random.default_rng(0)
    n = 240
    ids, t = np.repeat(np.arange(40), 6), np.tile(np.arange(6), 40)
    k, lab, w = rng.normal(size=(3, n))
    ui = np.abs(rng.normal(0, 0.4, 40))[ids]
    a = rng.normal(0, 0.5, 40)[ids]
    u = np.abs(rng.normal(0, 0.45 * np.exp(0.3 * w)))
    v = rng.normal(0, 0.2, n)
    some = rng.uniform(size=n) < 0.5
    mean = 1 + 0.3 * k + 0.6 * lab + v
    return pd.DataFrame(
        {
            "id": ids, "t": t, "k": k, "l": lab, "w": w, "w2": k * lab,
            "cs": mean - u, "ti": mean - ui, "tre": mean + a - u,
            "zi": mean - np.where(some, 0.0, 2.2 * u),
        }
    )  # fmt: skip


X = ["k", "l"]
FRONTIER = {
    "frontier": ("cs", lambda d: sp.frontier(d, y="cs", x=X)),
    "frontier_het": (
        "cs",
        lambda d: sp.frontier(d, y="cs", x=X, usigma=["w"], vsigma=["w2"]),
    ),
    "xt_ti": (
        "ti",
        lambda d: sp.xtfrontier(d, y="ti", x=X, id="id", time="t", model="ti"),
    ),
    "xt_tre": (
        "tre",
        lambda d: sp.xtfrontier(d, y="tre", x=X, id="id", time="t", model="tre"),
    ),
    "zisf": ("zi", lambda d: sp.zisf(d, y="zi", x=X)),
}


@pytest.mark.parametrize("name", list(FRONTIER))
def test_frontier_family(front, name):
    """Coefficients scale with the outcome; log sigmas shift by log c."""
    y, fit = FRONTIER[name]
    base = fit(front)
    level = np.array(
        [k in X or "ntercept" in k or k == "_cons" for k in base.params.index]
    )
    shift = np.array(
        [
            k.startswith("ln_sigma") or k in ("u__cons", "v__cons")
            for k in base.params.index
        ]
    )
    assert level.sum() == 3 and shift.sum() >= 2
    for c in (2.0, *SCALES):
        res = fit(_scaled(front, [y], c))
        factor = np.where(level, c, 1.0)
        _same(res.params / factor - shift * np.log(c) + 10, base.params + 10)
        _same(res.std_errors / factor, base.std_errors)
        assert res.model_info.get("converged", True)
    for c in SCALES:
        res = fit(_scaled(front, ["k", "l", "w", "w2"], c))
        own = np.array([k in X or k.endswith(("_w", "_w2")) for k in base.params.index])
        _same(res.params * np.where(own, c, 1.0), base.params)
        _same(res.std_errors * np.where(own, c, 1.0), base.std_errors)


def test_frontier_heteroskedastic_matches_stata(front):
    """Stata 18 ``frontier yy k l, uhet(w) vhet(w2)`` on the outcome times
    two, at ``tolerance(1e-12) nrtolerance(1e-12)``, started at the scaled
    estimates (from its own start Stata stops with r(1400)). Before 1.61 this
    call returned its starting values with zero standard errors."""
    res = sp.frontier(
        _scaled(front, ["cs"], 2.0), y="cs", x=X, usigma=["w"], vsigma=["w2"]
    )
    want = {
        "k": 0.526734459550, "l": 1.219826614711, "Intercept": 2.061178761161,
        # Stata models log variances, this function log standard deviations
        "v_w2": 0.067448407723 / 2, "v__cons": -1.784317334250 / 2,
        "u_w": 0.573864639290 / 2, "u__cons": -0.345199544215 / 2,
    }  # fmt: skip
    _same([res.params[k] for k in want], list(want.values()))
    assert res.diagnostics["log_likelihood"] == pytest.approx(-237.430019857627)


def test_latent_class_frontier():
    """Two well separated classes; the old search ended at another maximum."""
    rng = np.random.default_rng(1)
    n = 600
    k, lab = rng.normal(size=(2, n))
    one = rng.uniform(size=n) < 0.5
    u = np.abs(rng.normal(size=n))
    y = np.where(one, 1 + 0.3 * k + 0.6 * lab - 0.5 * u, 5 + 1.2 * k - 0.4 * lab - u)
    df = pd.DataFrame({"k": k, "l": lab, "y": y + rng.normal(0, 0.3, n)})
    base = sp.lcsf(df, y="y", x=X)
    slopes = [k for k in base.params.index if k.endswith(("_k", "_l", ":k", ":l"))]
    assert len(slopes) == 4
    for c in SCALES[:2]:
        res = sp.lcsf(_scaled(df, ["y"], c), y="y", x=X)
        _same(res.params[slopes] / c, base.params[slopes])
        _same(res.std_errors[slopes] / c, base.std_errors[slopes])


def test_metafrontier(front):
    d = front.assign(grp=front["id"] % 2)
    base = sp.metafrontier(d, y="cs", x=X, group="grp")
    for c in SCALES:
        res = sp.metafrontier(_scaled(d, ["cs"], c), y="cs", x=X, group="grp")
        _same(res.beta_meta / c, base.beta_meta)


@pytest.mark.parametrize(
    "kw",
    [
        {"usigma": ["k"]},
        {"usigma": ["w"], "vsigma": ["w"]},
        {"usigma": ["w"], "emean": ["w"], "dist": "truncated-normal"},
    ],
)
def test_frontier_one_column_in_two_equations(front, kw):
    """The same numbers as with a copy of the column; this used to crash."""
    copies = front.assign(**{f"{c}_2": front[c] for c in ("k", "w")})
    first, *rest = [k for k in kw if k != "dist"]
    renamed = dict(kw, **{k: [f"{kw[k][0]}_2"] for k in (rest or [first])})
    a = sp.frontier(front, y="cs", x=X, **kw)
    b = sp.frontier(copies, y="cs", x=X, **renamed)
    _same(a.params, b.params, 1e-12)
    _same(a.std_errors, b.std_errors, 1e-12)
    _same(a.predict(front), b.predict(copies), 1e-12)


@pytest.fixture(scope="module")
def decay():
    rng = np.random.default_rng(5)
    n, periods = 60, 10
    ids = np.repeat(np.arange(n), periods)
    t = np.tile(np.arange(periods), n).astype(float)
    k, lab = rng.normal(size=(2, n * periods))
    u = np.abs(rng.normal(0.5, 0.4, n))[ids]
    y = 1 + 0.4 * k + 0.5 * lab - np.exp(-0.12 * (t - periods + 1)) * u
    y = y + rng.normal(0, 0.2, n * periods)
    return pd.DataFrame({"id": ids, "t": t + 1, "k": k, "l": lab, "y": y})


@pytest.mark.parametrize("unit", [1.0, 12.0, 365.25, 0.01])
def test_time_varying_decay_in_any_unit_of_time(decay, unit):
    """Stata 18 ``xtfrontier y k l, tvd``, which gives the same fit with time
    in years and in months. ``eta`` used to be kept within (-2, 2): with time
    in units of a century it stopped at 2 and moved the whole frontier."""
    d = decay.assign(t=decay["t"] * unit)
    res = sp.xtfrontier(
        d, y="y", x=X, id="id", time="t", model="tvd", dist="truncated-normal"
    )
    assert res.diagnostics["log_likelihood"] == pytest.approx(-8.871998826650, abs=1e-8)
    names = ["k", "l", "Intercept", "mu"]
    _same(
        res.params[names],
        [0.40944165634091, 0.49328707840564, 0.98304192695953, 0.42531837756667],
    )
    _same(
        res.std_errors[names],
        [0.00886783311827, 0.00862842627604, 0.03779586288026, 0.07947087111109],
        2e-6,
    )
    _same(res.params["eta"] * unit, 12 * 0.01016755459446)
    _same(res.std_errors["eta"] * unit, 12 * 0.00040096700288, 2e-6)


@pytest.mark.parametrize("c", [1.0, 2.0**10])
@pytest.mark.parametrize("dist", ["half-normal", "exponential", "truncated-normal"])
def test_no_inefficiency_is_reported_as_a_boundary(dist, c):
    """Residuals skewed the wrong way: the maximum is least squares, with
    ``sigma_u`` at zero, and ``sigma_u`` has no standard error."""
    rng = np.random.default_rng(1)
    n = 300
    k = rng.normal(size=n)
    y = c * (1 + 0.5 * k + rng.normal(0, 0.3, n) + np.abs(rng.normal(0, 0.5, n)))
    with pytest.warns(sp.exceptions.ConvergenceWarning, match="ln_sigma_u"):
        res = sp.frontier(pd.DataFrame({"k": k, "y": y}), y="y", x=["k"], dist=dist)
    assert res.diagnostics["on_boundary"] == ["ln_sigma_u"]
    assert np.isnan(res.std_errors["ln_sigma_u"])
    D = np.column_stack([np.ones(n), k])
    b, rss = np.linalg.lstsq(D, y, rcond=None)[:2]
    ols = np.sqrt(np.diag(np.linalg.inv(D.T @ D)) * rss[0] / n)
    assert abs(res.params["k"] - b[1]) < 0.02 * ols[1]
    _same(res.std_errors["k"], ols[1], 5e-3)
    assert res.diagnostics["log_likelihood"] == pytest.approx(
        res.diagnostics["ll_ols"], abs=1e-3
    )


def test_interior_fit_has_no_boundary(front):
    for name, (_, fit) in FRONTIER.items():
        res = fit(front)
        assert res.diagnostics["on_boundary"] == [], name
        assert (res.std_errors > 0).all()


# ------------------------------------------ counts, durations, choices
@pytest.fixture(scope="module")
def panel():
    rng = np.random.default_rng(3)
    n = 400
    g = np.repeat(np.arange(40), 10)
    x, z = rng.normal(size=(2, n))
    x = x + 1
    u = rng.normal(0, 0.5, 40)[g]
    s = rng.normal(0, 0.6, 40)[g]
    d = pd.DataFrame({"g": g, "x": x, "z": z})
    eta = 0.3 * x - 0.2 * z + u
    d["nb"] = rng.negative_binomial(2, 1 / (1 + 0.5 * np.exp(eta)))
    d["pois"] = rng.poisson(np.exp(0.2 + eta))
    t = (rng.exponential(size=n) / np.exp(-1 + (0.5 + s) * x + u)) ** (1 / 1.5)
    d["t"], d["e"] = np.minimum(t, 4), (t < 4) * 1
    d["tr"] = (rng.uniform(size=n) < 1 / (1 + np.exp(0.5 - 0.5 * x))) * 1
    mu = 1 / (1 + np.exp(-(0.3 + 0.4 * x - 0.3 * z)))
    d["share"] = np.clip(rng.beta(mu * 20, (1 - mu) * 20), 1e-4, 1 - 1e-4)
    life = np.exp(1 + 0.5 * d["tr"] + 0.3 * x) * rng.weibull(1.5, n)
    cens = rng.uniform(0, 20, n)
    d["t2"], d["e2"] = np.minimum(life, cens), (life <= cens) * 1
    e = rng.normal(size=n)
    d["un"] = ((-0.3 + 0.6 * z + e) > 0) * 1
    d["wage"] = 8 + 0.3 * x + 2 * d["un"] + 1.5 * e + rng.normal(0, 2, n)
    lat = (0.5 + s) * x - 0.4 * z + u + rng.logistic(size=n)
    d["ord"] = (lat > -1) * 1 + (lat > 1) * 1
    d["cost"] = np.exp(1 + 0.3 * x - 0.2 * z) * rng.gamma(2.0, 0.5, n)
    slope = np.exp(0.2 + (0.3 + s) * x + u)
    d["pois_s"] = rng.poisson(slope)
    d["nb_s"] = rng.poisson(slope * rng.gamma(4.0, 0.25, n))
    return d


COVARIATE = {
    "xtnbreg_fe": lambda d: sp.xtnbreg(data=d, y="nb", x=["x", "z"], entity="g"),
    "xtnbreg_re": lambda d: sp.xtnbreg(
        data=d, y="nb", x=["x", "z"], entity="g", model="re"
    ),
    "xtpoisson": lambda d: sp.xtpoisson(data=d, y="pois", x=["x", "z"], id="g"),
    "mestreg": lambda d: sp.mestreg("t ~ x + z", data=d, event="e", group="g"),
    "betareg": lambda d: sp.betareg(d, y="share", x=["x", "z"], z=["x"]),
    "etregress": lambda d: sp.etregress(d, y="wage", x=["x"], treatment="un", z=["z"]),
    "qcount": lambda d: sp.qcount("nb ~ x + z", data=d, reps=20),
    "cox": lambda d: sp.cox(data=d, duration="t", event="e", x=["x", "z"]),
    "survreg_shared": lambda d: sp.survreg(
        data=d, duration="t2", event="e2", x=["x", "z"], dist="lognormal", shared="g"
    ),
    "pglm": lambda d: sp.pglm("cost ~ x + z", d, link_lambda=0.0),
}


@pytest.mark.parametrize("name", list(COVARIATE))
def test_covariates_in_other_units(panel, name):
    fit = COVARIATE[name]
    base = fit(panel)
    for c in SCALES:
        res = fit(_scaled(panel, ["x", "z"], c))
        by = _by(base.params.index, ("x", "z"), c)
        assert (by != 1.0).sum() >= 2
        _same(res.params / by, base.params)
        _same(res.std_errors / by, base.std_errors)


def test_xtnbreg_random_effects_matches_stata(panel):
    """Stata 18 ``xtnbreg nb x z, re tolerance(1e-12) nrtolerance(1e-12)``.

    On ordinary data the old search could run out of iterations or stop at a
    singular Hessian, depending on the units."""
    fit = COVARIATE["xtnbreg_re"]
    base = fit(panel)
    _same(
        base.params,
        [
            0.322695007110,
            -0.238978278410,
            0.527628527207,
            2.231635878945,
            1.762537957655,
        ],
        1e-8,
    )
    _same(
        base.std_errors,
        [
            0.050419929659,
            0.052401076628,
            0.217393625188,
            0.315163556919,
            0.324441798724,
        ],
    )
    for c in (1.0, 0.5, 0.7, 3.0, 10.0):
        res = fit(_scaled(panel, ["x", "z"], c))
        assert res.model_info["converged"]
        assert res.model_info["ll"] == pytest.approx(-682.541589858172, abs=1e-8)


def test_stteffects(panel):
    def fit(d):
        return sp.stteffects(
            d, "t2", "e2", "tr", covariates=["x", "z"], censor_covariates=["x"],
            method="ipwra",
        )  # fmt: skip

    base = fit(panel)
    for c in SCALES:
        res = fit(_scaled(panel, ["x", "z"], c))
        _same([res.estimate, res.se], [base.estimate, base.se])


@pytest.mark.parametrize("method", ["mle", "twostep"])
def test_etregress_outcome(panel, method):
    def fit(frame):
        return sp.etregress(
            frame, y="wage", x=["x"], treatment="un", z=["z"], method=method
        )

    base = fit(panel)
    for c in SCALES:
        res = fit(_scaled(panel, ["wage"], c))
        for k in ("un", "x"):
            _same(res.params[k] / c, base.params[k])
            _same(res.std_errors[k] / c, base.std_errors[k])


@pytest.mark.parametrize("command", ["mepoisson", "menbreg", "meologit"])
def test_random_slopes(panel, command):
    """The slope variance goes by 1/c^2. The likelihood differences behind the
    standard errors took fixed steps: those of a slope were off by up to 20
    percent for a column far from unit size. Those differences leave a few
    1e-6 of error at any units, hence the wider tolerance."""
    y = {"mepoisson": "pois_s", "menbreg": "nb_s", "meologit": "ord"}[command]
    d = panel[panel["g"] < 12]

    def fit(frame):
        return getattr(sp, command)(
            frame, y, ["x"], "g", x_random=["x"], cov_type="diagonal"
        )

    base = fit(d)
    for c in SCALES[: 1 if command == "meologit" else 2]:
        res = fit(_scaled(d, ["x"], c))
        _same(res.fixed_effects["x"] * c, base.fixed_effects["x"], 1e-5)
        _same(res._se_fixed["x"] * c, base._se_fixed["x"], 1e-5)
        var, was = res.variance_components["var(x)"], base.variance_components["var(x)"]
        _same(var * c * c, was, 1e-5)


def test_mestreg_random_slope(panel):
    d = panel[panel["g"] < 12]

    def fit(frame):
        return sp.mestreg("t ~ x", data=frame, event="e", group="g", x_random=["x"])

    base = fit(d)
    for c in SCALES[:2]:
        res = fit(_scaled(d, ["x"], c))
        _same(res.params["x"] * c, base.params["x"])
        _same(res.std_errors["x"] * c, base.std_errors["x"])


def test_mprobit():
    rng = np.random.default_rng(3)
    m = 250
    inc = rng.normal(size=m)
    d = pd.DataFrame(
        {
            "id": np.repeat(np.arange(m), 3),
            "alt": np.tile(["a", "b", "c"], m),
            "cost": rng.normal(2, 1, 3 * m),
            "inc": np.repeat(inc, 3),
        }
    )
    u = -0.6 * d["cost"] + np.tile([0, 0.3, -0.2], m)
    u = u + np.tile([0, 0.5, 0.2], m) * d["inc"] + rng.normal(size=3 * m)
    d["y"] = (u == u.groupby(d["id"]).transform("max")) * 1

    def fit(frame):
        return sp.mprobit(
            data=frame, y="y", x=["cost"], case_vars=["inc"], alt="alt", chid="id",
            correlation="independent",
        )  # fmt: skip

    base = fit(d)
    for c in SCALES:
        res = fit(_scaled(d, ["cost", "inc"], c))
        by = np.array(
            [1 / c if "cost" in k or "inc" in k else 1 for k in base.params.index]
        )
        assert (by != 1).sum() == 3
        _same(res.params / by, base.params)
        _same(res.std_errors / by, base.std_errors)


def test_mtreatreg():
    """Simulated or quadrature likelihood: the same local maximum at every
    scale. With covariates divided by 1024 the old search stopped 0.23 below
    the maximum on this design."""
    rng = np.random.default_rng(0)
    x, z, common = rng.normal(size=(3, 800))
    v = np.column_stack([0 * x, 0.5 * x + z + common, 0.3 - 0.5 * x])
    d = (v + rng.gumbel(size=v.shape)).argmax(axis=1)
    y = rng.poisson(np.exp(0.5 + 0.2 * x + 0.5 * (d == 1) + 0.4 * common))
    df = pd.DataFrame({"y": y, "d": d, "x": x, "z": z})

    def fit(frame):
        return sp.mtreatreg(
            "y ~ x", frame, mtreat="d ~ x + z", family="poisson", intpoints=5
        )

    base = fit(df)
    for c in SCALES[:2]:
        res = fit(_scaled(df, ["x", "z"], c))
        by = _by(base.params.index, ("x", "z"), c)
        _same(res.params / by, base.params)
        _same(res.std_errors / by, base.std_errors)


@pytest.mark.parametrize("command", ["pglm", "gengam"])
def test_margins_delta_method(panel, command):
    """The delta-method step was 1e-4 whatever the size of the coefficient:
    with covariates times 2^17 the standard errors were NaN or 1e20 times
    too large."""
    fit = getattr(sp, command)
    kw = {"link_lambda": 0.0} if command == "pglm" else {}
    base = fit("cost ~ x + z", panel, **kw).margins()
    for c in SCALES:
        res = fit("cost ~ x + z", _scaled(panel, ["x", "z"], c), **kw).margins()
        _same(res.iloc[:, 1:3].to_numpy(float) * c, base.iloc[:, 1:3].to_numpy(float))


# ------------------------------------------------- series and systems
def _series():
    rng = np.random.default_rng(3)
    n = 120
    level = np.cumsum(0.3 * rng.normal(size=n))
    x = rng.normal(size=n)
    y = 10 + level + 0.3 * rng.normal(size=n)
    return y + 0.4 * x, x


def test_ucm():
    y, x = _series()

    def fit(c, s):
        return sp.ucm(y * c, model="llevel", exog=x * s)

    base = fit(1.0, 1.0)
    for c, s in ((2.0**10, 1.0), (2.0**-10, 2.0**10), (2.0**-17, 2.0**17)):
        res = fit(c, s)
        by = np.array(
            [c * c if k.startswith("sigma2") else c / s for k in base.params.index]
        )
        _same(res.params / by, base.params)
        _same(res.se / by, base.se, 1e-5)  # statsmodels' forward differences
        _same(res.components() / c, base.components())
        _same(res.predict() / c, base.predict())
        ahead = np.ones((3, 1))
        _same(res.forecast(3, exog=ahead * s) / c, base.forecast(3, exog=ahead))
        # 120 observations less the diffuse first one
        shift = 119 * np.log(c)
        assert res.log_likelihood + shift == pytest.approx(base.log_likelihood)
        assert res.aic - 2 * shift == pytest.approx(base.aic)
        assert res.bic - 2 * shift == pytest.approx(base.bic)


def test_ucm_small_variance_matches_stata():
    """Stata 18 ``ucm y, model(lltrend)``. The slope variance is 5e-6, below
    the step statsmodels takes for its second differences (SE off by 1e-4)."""
    rng = np.random.default_rng(3)
    n = 300
    slope = np.cumsum(rng.normal(0, 0.002, n))
    y = np.cumsum(slope + rng.normal(0, 0.3, n)) + rng.normal(0, 0.5, n)
    res = sp.ucm(y, model="lltrend")
    names = ["sigma2.level", "sigma2.slope", "sigma2.irregular"]
    _same(res.params[names], [0.086050926124, 4.696194e-06, 0.239251286363])
    _same(res.se[names], [0.018979844391, 1.6698645e-05, 0.027339585312])


@pytest.mark.parametrize("weights", ["nealmon", "nbeta", "umidas"])
def test_midas(weights):
    rng = np.random.default_rng(3)
    lags = sp.midas_lags(rng.normal(size=630) + 0.5, m=3, lags=9)
    lags.columns = [f"h{i}" for i in range(9)]
    w = np.exp(-0.4 * np.arange(9))
    d = lags.copy()
    d["z"] = rng.normal(size=len(d))
    d["y"] = 1 + lags.to_numpy() @ (2 * w / w.sum()) + 0.5 * d["z"]
    d["y"] += 0.5 * rng.normal(size=len(d))
    d = d.dropna()
    hf = list(lags.columns)

    def fit(frame):
        return sp.midas(frame, "y", hf, weights=weights, exog=["z"])

    base = fit(d)
    for cy, cx, cz in ((2.0**10, 1.0, 1.0), (2.0**17, 2.0**-17, 2.0**17)):
        e = d.copy()
        e["y"], e["z"], e[hf] = e["y"] * cy, e["z"] * cz, e[hf] * cx
        res = fit(e)
        by = [
            (
                1.0
                if "theta" in k
                else cy if k == "(Intercept)" else cy / cz if k == "z" else cy / cx
            )
            for k in base.params.index
        ]
        _same(res.params / by, base.params)
        _same(res.std_errors / by, base.std_errors)
        _same(res.residuals / cy, base.residuals)


SEM = "F =~ t0 + t1 + t2\nF ~ x\nm ~ x\ny ~ b*F + x + m\nshare := b / (1 + b)"


@pytest.mark.parametrize(
    "option", [{}, {"missing": "fiml"}, {"se": "oim"}, {"se": "robust"}]
)
def test_path_analysis(option):
    """Variables of very different sizes: refused as not identified before."""
    rng = np.random.default_rng(3)
    n = 300
    x = rng.normal(size=n) + 1
    f = 0.5 * x + rng.normal(size=n)
    d = pd.DataFrame({"x": x, "m": 0.5 * x + rng.normal(size=n)})
    for j, load in enumerate((1, 0.8, 1.2)):
        d[f"t{j}"] = 3 + load * f + rng.normal(0, 0.6, n)
    d["y"] = 1 + 0.3 * x + 0.6 * d["m"] + 0.4 * f + rng.normal(size=n)
    if option.get("missing"):
        d.loc[rng.uniform(size=n) < 0.2, "m"] = np.nan

    def row(res, lhs, op, rhs):
        p = res.params
        p = p[(p["lhs"] == lhs) & (p["op"] == op) & (p["rhs"] == rhs)].iloc[0]
        return np.array([p["est"], p["se"]], dtype=float)

    base = sp.path_analysis(SEM, d, **option)
    sizes = {"y": 2.0**17, "x": 2.0**-17, "m": 2.0**10}
    e = d.copy()
    for k, c in sizes.items():
        e[k] = e[k] * c
    res = sp.path_analysis(SEM, e, **option)
    for lhs, op, rhs, by in (
        ("y", "~", "x", 2.0**34),
        ("y", "~", "m", 2.0**7),
        ("y", "~", "F", 2.0**17),
        ("m", "~", "x", 2.0**27),
        ("F", "=~", "t2", 1.0),
        ("y", "~~", "y", 2.0**34),
        ("F", "~~", "F", 1.0),
    ):
        _same(row(res, lhs, op, rhs) / by, row(base, lhs, op, rhs))
    assert res.fit["chisq"] == pytest.approx(base.fit["chisq"], abs=1e-6)


def test_path_analysis_groups():
    rng = np.random.default_rng(4)
    n = 400
    d = pd.DataFrame({"x": rng.normal(size=n), "g": np.repeat(["a", "b"], n // 2)})
    d["m"] = 0.5 * d["x"] + rng.normal(size=n)
    d["y"] = 0.4 * d["m"] + 0.2 * d["x"] + rng.normal(size=n)
    model = "m ~ a*x\ny ~ b*m + x\nind := a*b"

    def fit(frame):
        p = sp.path_analysis(model, frame, group="g").params
        p = p[p["op"] == ":="].iloc[0]
        return np.array([p["est"], p["se"]], dtype=float)

    e = d.assign(x=d["x"] * 2.0**-17, y=d["y"] * 2.0**17, m=d["m"] * 2.0**10)
    _same(fit(e) / 2.0**34, fit(d))


@pytest.mark.parametrize("powers", [3, 4])
def test_reset_test(powers):
    """F does not depend on units. At 1024 times the outcome it was wrong by
    a factor of seven with ``powers=4``. The reference is the same F from a
    QR factorisation of the demeaned, standardised auxiliary design."""
    rng = np.random.default_rng(3)
    n = 200
    d = pd.DataFrame({"z": rng.normal(size=n), "x": rng.normal(size=n)})
    d["y"] = 12 + 0.5 * d["z"] - 0.4 * d["x"] + 0.15 * d["z"] ** 2
    d["y"] += rng.normal(size=n)

    y = d["y"].to_numpy()
    X0 = np.column_stack([np.ones(n), d["z"], d["x"]])
    q = np.linalg.qr(X0)[0]
    fitted = q @ (q.T @ y)
    f = (fitted - fitted.mean()) / fitted.std()
    q1 = np.linalg.qr(np.column_stack([X0] + [f**p for p in range(2, powers + 1)]))[0]
    r0, r1 = y - fitted, y - q1 @ (q1.T @ y)
    df1, df2 = powers - 1, n - 3 - (powers - 1)
    want = ((r0 @ r0 - r1 @ r1) / df1) / (r1 @ r1 / df2)

    for cy, cx in ((1, 1), (2.0**10, 1), (2.0**-10, 1), (2.0**17, 2.0**-17)):
        e = d.assign(y=d["y"] * cy, z=d["z"] * cx, x=d["x"] * cx)
        got = sp.reset_test(e, y="y", x=["z", "x"], powers=powers)
        _same(got["statistic"], want)


def test_mswitch():
    rng = np.random.default_rng(1)
    n = 300
    s = np.zeros(n, dtype=int)
    for t in range(1, n):
        stay = 0.95 if s[t - 1] == 0 else 0.9
        s[t] = s[t - 1] if rng.uniform() < stay else 1 - s[t - 1]
    x = rng.normal(size=n)
    d = pd.DataFrame({"x": x, "y": np.where(s == 0, -1.0, 2.0) + 0.5 * x})
    d["y"] += rng.normal(size=n)

    def fit(frame):
        r = sp.mswitch("y", ["x"], data=frame, seed=0, starts=2)
        se = pd.Series(np.sqrt(np.diag(r.vcov)), r.theta.index)
        return r.theta, se

    b, se = fit(d)
    level = ["state1:const", "state2:const", "x"]
    for cy, cx in ((2.0**-17, 1.0), (2.0**10, 2.0**17), (1.0, 2.0**-17)):
        b2, se2 = fit(d.assign(y=d["y"] * cy, x=d["x"] * cx))
        by = pd.Series(1.0, b.index)
        by[level] = [cy, cy, cy / cx]
        _same(b2[level] / by[level], b[level])
        _same(se2 / by, se)


def test_statespace_survives_overflow():
    """A trial step at which exp() overflows is rejected; the call raised."""
    rng = np.random.default_rng(2)
    n = 120
    x = rng.normal(size=n)
    y = (1 + np.cumsum(0.1 * rng.normal(size=n))) * x + 0.5 * rng.normal(size=n)

    def build(th):
        return {"F": 1.0, "G": x[:, None], "Q": np.exp(th[0]), "R": np.exp(th[1])}

    base = sp.statespace(y, build, [0.0, 0.0], init="exact")
    res = sp.statespace(y * 1024, build, [0.0, 0.0], init="exact")
    _same(res.params - 2 * np.log(1024), base.params, 1e-5)  # tol=1e-5 gradient
    _same(res.se, base.se, 1e-5)


def test_ordinary_units_are_left_alone():
    """Scales are one inside the band, so ordinary data are fitted as given."""
    from statspai.core._units import column_scales, unit_scale

    rng = np.random.default_rng(0)
    Z = rng.normal(size=(50, 3)) * [0.1, 1.0, 10.0]
    assert (column_scales(Z) == 1.0).all()
    assert (column_scales(np.column_stack([np.full(50, 1e9), Z * 1e6]))[0]) == 1.0
    assert unit_scale(3000.0, 2.0**-4, 2.0**4) == 4096.0
    assert unit_scale(float("nan"), 0.1, 10.0) == unit_scale(0.0, 0.1, 10.0) == 1.0


LATENT = {
    "gsem": (
        ["x", "z"],
        lambda d: sp.gsem(
            ["a ~ x + L", "b ~ z + L", "c ~ x + z + L"],
            d,
            family={"a": "gaussian", "b": "gaussian", "c": "probit"},
            latent="L",
        ),
    ),
    "xtheckman": (
        ["x", "z"],
        lambda d: sp.xtheckman("ys ~ x", d, select="s ~ x + z", id="id"),
    ),
    "cme": (
        ["z"],
        lambda d: sp.cme(
            "c ~ v + z", d, measurements={"v": ["w1", "w2"]}, family="logit"
        ),
    ),
}


@pytest.mark.parametrize("name", list(LATENT))
def test_latent_variable_models(name):
    """The Hessian step follows the standard errors; between fixed limits it
    left them off by up to 9e-5 at 2^17."""
    rng = np.random.default_rng(1)
    n = 800
    ids = np.repeat(np.arange(n // 4), 4)
    x, z, u, e, f = rng.normal(size=(5, n))
    r, q = rng.normal(size=(2, n // 4))[:, ids]
    d = pd.DataFrame({"id": ids, "x": x, "z": z})
    d["a"] = 1 + 0.5 * x + u + e
    d["b"] = 2 + 0.8 * u + 0.3 * z + f
    d["c"] = (-0.2 + 0.7 * u + 0.4 * x + 0.3 * z + rng.normal(size=n) > 0) * 1
    d["w1"], d["w2"] = u + rng.normal(size=(2, n))
    d["s"] = (0.5 + 0.5 * x + z + 0.7 * r + e > 0) * 1
    d["ys"] = np.where(d["s"] == 1, 1 + x + q + 0.3 * r + 0.6 * e + 0.8 * f, np.nan)
    columns, fit = LATENT[name]
    base = fit(d)
    for c in SCALES:
        res = fit(_scaled(d, columns, c))
        by = _by(base.params.index, columns, c)
        assert (by != 1.0).any()
        _same(res.params / by, base.params, 1e-7)
        _same(res.std_errors / by, base.std_errors, 1e-7)
