"""``sp.count_reg`` and its Stata-named entries: known truths and edge cases.

The comparison with Stata is in ``reference_parity/test_count_models_b7_parity``.
"""

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import ColumnNotFound, MethodIncompatibility
from statspai.regression._count_observe import Observation
from statspai.regression._count_pmf import DISTS

ANC = {
    "poisson": [],
    "nb2": [-0.4],
    "nb1": [0.2],
    "nbp": [1.6, -0.3],
    "gpoisson": [0.25],
    "famoye": [-0.8, 0.6],
    "waring": [1.2, 0.5],
    "pig": [-0.3],
}


def _counts(n=500, seed=3):
    rng = np.random.default_rng(seed)
    d = pd.DataFrame(
        {
            "x1": rng.normal(size=n),
            "x2": (rng.random(n) < 0.4).astype(float),
            "z": rng.random(n),
            "expo": 1 + rng.random(n),
            "w": rng.integers(1, 4, n),
            "g": rng.integers(0, 60, n),
            "region": rng.choice(["east", "north", "south"], n),
        }
    )
    mu = np.exp(0.5 + 0.4 * d.x1 - 0.3 * d.x2)
    d["y"] = rng.poisson(mu * rng.gamma(2.0, 0.5, n))
    d["y0"] = np.where(rng.random(n) < 0.25, 0, d.y)
    return d


def _same(a, b, rtol=1e-6):
    """Coefficients within 1e-6 standard errors, standard errors to rtol."""
    se = np.asarray(a.std_errors, dtype=float)
    np.testing.assert_allclose(
        np.asarray(a.params) / se, np.asarray(b.params) / se, atol=3e-6
    )
    np.testing.assert_allclose(se, np.asarray(b.std_errors), rtol=rtol)


# -- the distributions -------------------------------------------------------


@pytest.mark.parametrize("name", list(ANC))
def test_distribution_moments(name):
    # total probability, mean mu and the variance function, by summation
    mu = np.full(1, 2.3)
    anc = [np.full(1, a) for a in ANC[name]]
    k = np.arange(60000.0 if name in ("waring", "famoye") else 2000.0)
    p = np.exp(DISTS[name].log_pmf(k, np.full(k.shape, 2.3), anc))
    # the generalized Waring has a power tail: slower sums
    rtol = 2e-3 if name == "waring" else 1e-9
    assert p.sum() == pytest.approx(1, rel=min(rtol, 1e-6))
    assert (k * p).sum() == pytest.approx(2.3, rel=rtol)
    if name != "waring":
        variance = float(DISTS[name].variance(mu, anc)[0])
        assert ((k - 2.3) ** 2 * p).sum() == pytest.approx(variance, rel=1e-8)


def test_waring_variance():
    # rho = 8: the fourth moment exists and the sum converges
    k = np.arange(20000.0)
    anc = [np.full(1, np.log(6.0)), np.full(1, 0.5)]
    p = np.exp(DISTS["waring"].log_pmf(k, np.full(k.shape, 2.3), anc))
    variance = float(DISTS["waring"].variance(np.full(1, 2.3), anc)[0])
    assert ((k - 2.3) ** 2 * p).sum() == pytest.approx(variance, rel=1e-8)


@pytest.mark.parametrize(
    "options, extra",
    [
        (dict(inflate_link="logit"), [0.3]),
        (dict(inflate_link="cloglog"), [0.3]),
        (dict(heap=(5, 10)), [-0.5, -1.0]),
        (dict(truncate=(0, None)), []),
        (dict(truncate=(1, 9)), []),
    ],
)
def test_observed_counts_have_total_probability_one(options, extra):
    ob = Observation(DISTS["nb2"], **options)
    lo, hi = ob.truncate or (None, None)
    y = np.arange(0 if lo is None else lo + 1.0, 600 if hi is None else hi)
    etas = [np.full(y.shape, v) for v in [0.9, -0.4, *extra]]
    assert np.exp(ob.log_lik(y, etas)).sum() == pytest.approx(1, rel=1e-10)


def test_censored_contributions_are_tail_probabilities():
    ob = Observation(DISTS["nb2"], censor=(1, 6))
    etas = [np.full(1, 0.9), np.full(1, -0.4)]
    plain = Observation(DISTS["nb2"])
    p = np.exp(plain.log_lik(np.arange(400.0), [np.full(400, v) for v in (0.9, -0.4)]))
    got = [
        float(np.exp(ob.log_lik(np.array([y]), etas))[0])
        for y in (0.0, 1.0, 4.0, 6.0, 9.0)
    ]
    want = [p[:2].sum(), p[:2].sum(), p[4], p[6:].sum(), p[6:].sum()]
    np.testing.assert_allclose(got, want, rtol=1e-12)


# -- identities with the existing estimators ---------------------------------


def test_dispatcher_contains_the_older_models():
    d = _counts()
    f = "y ~ x1 + x2"
    _same(sp.count_reg(f, data=d, dist="poisson"), sp.poisson(f, data=d))
    for dist, disp in (("nb2", "mean"), ("nb1", "constant")):
        a = sp.count_reg(f, data=d, dist=dist)
        b = sp.nbreg(f, data=d, dispersion=disp)
        np.testing.assert_allclose(a.params.iloc[:3], b.params, atol=1e-7)
        np.testing.assert_allclose(a.std_errors.iloc[:3], b.std_errors, rtol=1e-6)
        assert a.model_info["ll"] == pytest.approx(b.model_info["ll"], abs=1e-8)
        assert np.exp(a.params.iloc[3]) == pytest.approx(
            b.model_info["dispersion"], rel=1e-6
        )
    for dist, older in (("poisson", sp.zip_model), ("nb2", sp.zinb)):
        a = sp.count_reg("y0 ~ x1 + x2", data=d, dist=dist, inflate=["z"])
        b = older("y0 ~ x1 + x2", data=d, inflate=["z"])
        assert a.model_info["ll"] == pytest.approx(b.model_info["ll"], abs=1e-7)
        for name in ("x1", "x2", "inflate:z"):
            assert a.params[name] == pytest.approx(b.params[name], abs=1e-5)
            assert a.std_errors[name] == pytest.approx(b.std_errors[name], rel=1e-5)


def test_distributions_nest():
    # P = 1 and P = 2 in NB-P are NB1 and NB2: the LR tests printed with the
    # fit are twice the differences of the three log-likelihoods
    d = _counts()
    ll = {
        k: sp.count_reg("y ~ x1 + x2", data=d, dist=k).model_info["ll"]
        for k in ("nbp", "nb1", "nb2", "poisson")
    }
    fit = sp.count_reg("y ~ x1 + x2", data=d, dist="nbp")
    power = fit.model_info["lr_power"]
    assert power["P=1"]["chi2"] == pytest.approx(2 * (ll["nbp"] - ll["nb1"]), abs=1e-6)
    assert power["P=2"]["chi2"] == pytest.approx(2 * (ll["nbp"] - ll["nb2"]), abs=1e-6)
    assert min(ll["nbp"] - ll["nb1"], ll["nbp"] - ll["nb2"]) >= -1e-8
    nb2 = sp.count_reg("y ~ x1 + x2", data=d)
    assert nb2.model_info["lr_poisson"]["chi2"] == pytest.approx(
        2 * (ll["nb2"] - ll["poisson"]), abs=1e-6
    )


def test_limits_outside_the_data_change_nothing():
    d = _counts()
    top = int(d.y.max())
    plain = sp.poisson("y ~ x1", data=d)
    _same(sp.cpoisson("y ~ x1", data=d, ul=top + 1), plain)
    # a truncation point far above the data: Pr(Y < ul) is 1 to rounding
    far = sp.count_reg("y ~ x1", data=d, dist="poisson", truncate=(None, top + 60))
    _same(far, plain)


def test_censoring_limits_by_row():
    d = _counts()
    d["cap"] = np.where(d.region == "east", 3, 6)
    d["seen"] = np.minimum(d.y, d.cap)
    fit = sp.cpoisson("seen ~ x1 + x2", data=d, ul="cap")
    assert fit.model_info["n_right_censored"] == int((d.seen >= d.cap).sum())
    d["five"] = 5
    _same(
        sp.cpoisson("y ~ x1", data=d, ul="five", dist="nb2"),
        sp.cpoisson("y ~ x1", data=d, ul=5, dist="nb2"),
    )


@pytest.mark.parametrize(
    "y, opts",
    [
        ("y", dict(dist="gpoisson", exposure="expo")),
        ("y", dict(dist="pig", lnalpha=["z"])),
        ("y0", dict(dist="nb2", inflate=["z"])),
        ("y", dict(dist="poisson", censor=(None, 4))),
    ],
)
def test_frequency_weights_are_repeated_rows(y, opts):
    d = _counts(250)
    long = d.loc[d.index.repeat(d.w)].reset_index(drop=True)
    for vce in (None, "robust"):
        a = sp.count_reg(
            f"{y} ~ x1", data=d, weights="w", weights_as="frequency", vce=vce, **opts
        )
        b = sp.count_reg(f"{y} ~ x1", data=long, vce=vce, **opts)
        _same(a, b)
        assert a.model_info["ll"] == pytest.approx(b.model_info["ll"], rel=1e-10)
        assert a.data_info["nobs"] == len(long)


def test_one_cluster_per_row_is_the_robust_variance():
    d = _counts()
    d["row"] = np.arange(len(d))
    a = sp.gnbreg("y ~ x1", data=d, lnalpha=["z"], cluster="row")
    b = sp.gnbreg("y ~ x1", data=d, lnalpha=["z"], vce="robust")
    np.testing.assert_allclose(a.std_errors, b.std_errors, rtol=1e-10)


# -- predictions -------------------------------------------------------------


def test_predictions():
    d = _counts()
    fit = sp.count_reg("y0 ~ x1 + C(region)", data=d, inflate=["z"], exposure="expo")
    np.testing.assert_allclose(fit.predict(), fit.predict(d), rtol=1e-12)
    mu, stay = fit.predict(what="mu"), 1 - fit.predict(what="pinfl")
    np.testing.assert_allclose(fit.predict(what="n"), stay * mu * d.expo, rtol=1e-10)
    k = np.arange(300)
    p = np.array([fit.predict(what=f"pr({j})") for j in k])
    np.testing.assert_allclose(p.sum(axis=0), 1, rtol=1e-8)
    np.testing.assert_allclose((k[:, None] * p).sum(axis=0), fit.predict(), rtol=1e-6)
    var = (k[:, None] ** 2 * p).sum(axis=0) - fit.predict() ** 2
    np.testing.assert_allclose(var, fit.predict(what="var"), rtol=1e-4)
    np.testing.assert_allclose(fit.predict(what="pr(2,4)"), p[2:5].sum(axis=0))
    np.testing.assert_allclose(fit.predict(what="pr(3,.)"), 1 - p[:3].sum(axis=0))
    new = d.iloc[[7, 3]]
    np.testing.assert_allclose(fit.predict(new), fit.predict()[[7, 3]], rtol=1e-12)
    with pytest.raises(MethodIncompatibility, match="not available"):
        fit.predict(what="median")
    with pytest.raises(ColumnNotFound):
        fit.predict(d.drop(columns="expo"))


def test_truncated_predictions():
    d = _counts()
    fit = sp.count_reg("y ~ x1", data=d[d.y > 0], truncate=(0, None))
    p0 = fit.predict(what="pr(0)")
    np.testing.assert_allclose(fit.predict(what="cm"), fit.predict() / (1 - p0))
    np.testing.assert_allclose(
        fit.predict(what="cpr(2)"), fit.predict(what="pr(2)") / (1 - p0)
    )
    assert np.all(fit.predict(what="cpr(0)") == 0)


def test_incidence_rate_ratios():
    d = _counts()
    fit = sp.gpoisson("y ~ x1 + x2", data=d)
    t = fit.irr()
    np.testing.assert_allclose(t["irr"], np.exp(fit.params.iloc[:3]))
    np.testing.assert_allclose(t["std_error"], t["irr"] * fit.std_errors.iloc[:3])
    assert "atanhdelta" not in t.index


# -- data handling -----------------------------------------------------------


def test_missing_rows_index_and_collinearity():
    d = _counts()
    holes = d.copy()
    holes.loc[[3, 50], "x1"] = np.nan
    holes.loc[10, "z"] = np.nan
    holes.index = [f"r{i}" for i in range(len(d))][::-1]
    a = sp.gnbreg("y ~ x1 + x2", data=holes, lnalpha=["z"])
    b = sp.gnbreg("y ~ x1 + x2", data=d.drop([3, 10, 50]), lnalpha=["z"])
    _same(a, b)
    assert a.data_info["nobs"] == len(d) - 3
    d["twice"] = 2 * d.x1
    with pytest.warns(Warning, match="twice"):
        c = sp.count_reg("y ~ x1 + twice + x2", data=d)
    ref = sp.count_reg("y ~ x1 + x2", data=d)
    kept = [n for n in c.params.index if n != "twice"]
    np.testing.assert_allclose(c.params[kept], ref.params, atol=1e-7)


def test_constant_only_poisson_is_the_log_mean():
    d = _counts()
    fit = sp.count_reg(data=d, y="y", x=[], dist="poisson")
    assert fit.params["Intercept"] == pytest.approx(np.log(d.y.mean()), abs=1e-9)
    assert fit.std_errors["Intercept"] == pytest.approx(
        1 / np.sqrt(d.y.sum()), rel=1e-8
    )


def test_factor_names_match_the_other_count_models():
    d = _counts()
    a = sp.count_reg("y ~ x1 + C(region)", data=d, dist="poisson")
    b = sp.poisson("y ~ x1 + C(region)", data=d)
    assert list(a.params.index) == list(b.params.index)


@pytest.mark.parametrize(
    "opts, text",
    [
        (dict(dist="geometric"), "dist"),
        (dict(truncate=(0, None), censor=(None, 5)), "cannot be combined"),
        (dict(truncate=(0, None)), "outside"),
        (dict(truncate=(0.5, None)), "truncate"),
        (dict(heap_x=["z"]), "need heap="),
        (dict(heap=[1]), "heap"),
        (dict(heap=[5], heap_method="interval", heap_width=[4]), "heap_width"),
        (dict(dist="nbp", lnalpha=["z"]), "lnalpha"),
        (dict(inflate=["z"], inflate_link="log"), "inflate_link"),
    ],
)
def test_refusals(opts, text):
    with pytest.raises(MethodIncompatibility, match=text):
        sp.count_reg("y ~ x1", data=_counts(120), **opts)


def test_refuses_what_is_not_a_count():
    d = _counts(120)
    d["frac"] = d.y + 0.5
    d["neg"] = d.y - 5
    for y in ("frac", "neg"):
        with pytest.raises(MethodIncompatibility):
            sp.count_reg(f"{y} ~ x1", data=d)
    d["pos"] = d.y + 1
    with pytest.raises(MethodIncompatibility, match="no zero"):
        sp.count_reg("pos ~ x1", data=d, inflate=["z"])
    with pytest.raises(MethodIncompatibility, match="limit"):
        sp.cpoisson("y ~ x1", data=d)


def test_underdispersed_counts_leave_nb2_at_its_boundary():
    rng = np.random.default_rng(0)
    d = pd.DataFrame({"x": rng.normal(size=400)})
    d["y"] = rng.binomial(6, 0.3, 400)
    with pytest.warns(Warning):
        nb = sp.count_reg("y ~ x", data=d, dist="nb2")
    pois = sp.poisson("y ~ x", data=d)
    np.testing.assert_allclose(nb.params.iloc[:2], pois.params, atol=1e-6)
    np.testing.assert_allclose(nb.std_errors.iloc[:2], pois.std_errors, rtol=1e-4)
    assert np.isnan(nb.std_errors["lnalpha"])
    gp = sp.gpoisson("y ~ x", data=d)
    # Var / mu = (1 - delta)^-2 and a binomial(6, .3) has Var / mu = .7
    delta = gp.model_info["ancillary"].loc["delta"]
    assert delta["ci_low"] < 1 - 1 / np.sqrt(0.7) < delta["ci_high"]
