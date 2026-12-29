"""One rule for a missing offset or exposure: the row goes, with a warning.

Each fit on data with holes in the offset has to equal the fit on the data
without those rows. A zero, negative or infinite value is still refused, as
in Stata, and a series with a hole is not closed up.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import AssumptionWarning, DataInsufficient, StatsPAIError

N = 300
BAD = [4, 5, 77, 210, 299]


@pytest.fixture(scope="module")
def full():
    rng = np.random.default_rng(3)
    d = pd.DataFrame(
        {
            "x": rng.normal(size=N),
            "z": rng.normal(size=N),
            "g": np.repeat(np.arange(30), 10),
            "e": rng.uniform(0.5, 2, N),
        }
    )
    mu = np.exp(0.2 + 0.3 * d.x) * d.e
    shock = rng.poisson(0.4, N)
    d["y"] = rng.poisson(mu) + shock
    d["y2"] = rng.poisson(mu) + shock
    d["nb"] = rng.poisson(mu * rng.gamma(1.5, 1 / 1.5, N))
    d["pos"] = mu * rng.gamma(3, 1 / 3, N)
    d["c"] = np.minimum(d.y, 3)
    d["o"] = np.log(d.e)
    return d


@pytest.fixture(scope="module")
def holed(full):
    d = full.copy()
    d.loc[BAD, ["o", "e"]] = np.nan
    return d


MC = dict(draws=60, burnin=20, seed=1)
F = "nb ~ x"
BOTH = {
    "nbreg": lambda d, kw: sp.nbreg(F, d, **kw),
    "ppmlhdfe": lambda d, kw: sp.ppmlhdfe("nb ~ x | g", d, **kw),
    "gee": lambda d, kw: sp.gee(F, d, id="g", family="poisson", **kw),
    "xtnbreg": lambda d, kw: sp.xtnbreg(F, d, entity="g", **kw),
    "xtpoisson": lambda d, kw: sp.xtpoisson(d, "y", ["x"], "g", **kw),
    "count_reg": lambda d, kw: sp.count_reg(F, d, **kw),
    "gnbreg": lambda d, kw: sp.gnbreg(F, d, **kw),
    "gpoisson": lambda d, kw: sp.gpoisson(F, d, **kw),
    "cpoisson": lambda d, kw: sp.cpoisson(F, d, ul=6, **kw),
    "qcount": lambda d, kw: sp.qcount(F, d, quantile=0.5, reps=3, seed=1, **kw),
    "bayes_regress": lambda d, kw: sp.bayes_regress(
        "y ~ x", d, model="poisson", **MC, **kw
    ),
    "inla": lambda d, kw: sp.inla("y ~ x", d, family="poisson", **kw),
}
ONE = {
    "bipoisson": lambda d: sp.bipoisson("y ~ x", "y2 ~ x", d, exposure2="e"),
    "meglm": lambda d: sp.mepoisson(d, "y", ["x"], "g", offset="o"),
    "meologit": lambda d: sp.meologit(d, "c", ["x"], "g", offset="o"),
    "gamma_lasso": lambda d: sp.gamma_lasso(
        d, "y", ["x", "z"], family="poisson", offset="o"
    ),
    "dmr": lambda d: sp.dmr(d, ["y", "y2"], ["x", "z"], offset="o"),
}
CASES = [
    pytest.param(name, lambda d, f=fit, k=k, c=c: f(d, {k: c}), id=f"{name}-{k}")
    for name, fit in BOTH.items()
    for k, c in (("offset", "o"), ("exposure", "e"))
] + [pytest.param(name, fit, id=name) for name, fit in ONE.items()]


def _said(call):
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        out = call()
    return out, [
        str(w.message)
        for w in seen
        if issubclass(w.category, AssumptionWarning)
        and "with a missing value in" in str(w.message)
    ]


@pytest.mark.parametrize("name, fit", CASES)
def test_row_goes_with_one_warning(full, holed, name, fit):
    got, said = _said(lambda: fit(holed))
    want, quiet = _said(lambda: fit(full.drop(index=BAD)))
    assert len(said) == 1 and said[0].startswith(f"{name}: 5 row(s)")
    assert quiet == []
    np.testing.assert_allclose(
        np.asarray(got.params, float), np.asarray(want.params, float), rtol=1e-9
    )


def test_warnings_point_at_the_call(holed):
    # ours, and one with a fixed stacklevel inside the function
    d = holed.assign(x2=lambda q: 2 * q.x)
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        sp.xtpoisson(d, "y", ["x", "x2"], "g", offset="o")
    for text in ("with a missing value in", "omitted because of"):
        notes = [w for w in seen if text in str(w.message)]
        assert [w.filename for w in notes] == [__file__]


def test_dmr_coefficients_are_not_zero(holed):
    # a missing offset used to end in a path of zeros
    fit, _ = _said(lambda: sp.dmr(holed, ["y", "y2"], ["x", "z"], offset="o"))
    assert fit.n_obs == N - len(BAD)
    assert fit.params["x"].abs().min() > 0.05


@pytest.mark.parametrize("fn", ["bayes_regress", "gamma_lasso", "dmr"])
def test_offset_given_as_an_array(full, holed, fn):
    def call(d):
        o = d.o.to_numpy()
        if fn == "bayes_regress":
            return sp.bayes_regress("y ~ x", d, model="poisson", offset=o, **MC)
        if fn == "gamma_lasso":
            X, y = d[["x", "z"]].to_numpy(), d.y.to_numpy()
            return sp.gamma_lasso(X, y, family="poisson", offset=o)
        return sp.dmr(d[["x", "z"]].to_numpy(), d[["y", "y2"]].to_numpy(), offset=o)

    got, said = _said(lambda: call(holed))
    want, _ = _said(lambda: call(full.drop(index=BAD)))
    assert len(said) == 1
    np.testing.assert_allclose(
        np.asarray(got.params, float), np.asarray(want.params, float), rtol=1e-9
    )


@pytest.mark.parametrize("fn", ["nbreg", "ppmlhdfe", "count_reg", "bayes_regress"])
@pytest.mark.parametrize("value", [0.0, -1.0])
def test_non_positive_exposure_is_refused(full, fn, value):
    d = full.copy()
    d.loc[3, "e"] = value
    with pytest.raises(StatsPAIError, match="positive"):
        BOTH[fn](d, {"exposure": "e"})


@pytest.mark.parametrize("fn", ["nbreg", "bayes_regress"])
def test_infinite_offset_is_refused(full, fn):
    d = full.copy()
    d.loc[3, "o"] = -np.inf
    with pytest.raises(StatsPAIError, match="infinite"):
        BOTH[fn](d, {"offset": "o"})


def test_no_row_with_an_offset(full):
    with pytest.raises(DataInsufficient, match="every row has a missing value"):
        sp.nbreg(F, full.assign(o=np.nan), offset="o")


def test_a_series_with_a_hole_is_refused(holed):
    with pytest.raises(StatsPAIError):
        sp.glarma("y", ["x"], data=holed, offset="o", ma=1)
    with pytest.raises(StatsPAIError, match="missing"):
        sp.bayes_changepoint("y", holed, exposure="e")


def test_inla_without_latent_effects_equals_quadrature(full):
    # no hyperparameters: the posterior is that of a Poisson regression
    d = full
    fit = sp.inla("y ~ x", d, family="poisson", exposure="e")
    g = np.linspace(-0.6, 0.6, 121)
    a, b = np.meshgrid(fit.params["Intercept"] + g, fit.params["x"] + g, indexing="ij")
    eta = a[..., None] + b[..., None] * d.x.to_numpy() + np.log(d.e.to_numpy())
    logp = (d.y.to_numpy() * eta - np.exp(eta)).sum(-1) - b**2 / 2000
    w = np.exp(logp - logp.max())
    w /= w.sum()
    # the marginals are Laplace approximations: 1e-5 of a posterior sd or so
    # for the mean, a fraction of a percent for the sd
    assert fit.params["x"] == pytest.approx((w * b).sum(), rel=1e-4)
    sd = np.sqrt((w * (b - (w * b).sum()) ** 2).sum())
    assert fit.std_errors["x"] == pytest.approx(sd, rel=0.01)
