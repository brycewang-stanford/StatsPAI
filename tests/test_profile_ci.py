"""``sp.profile_ci``: identities, infinite ends and refusals."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statspai as sp
from statspai.exceptions import MethodIncompatibility


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(8)
    n = 120
    d = pd.DataFrame({"x": rng.normal(size=n), "z": rng.normal(size=n)})
    d["y"] = (rng.random(n) < 1 / (1 + np.exp(-0.4 - d.x))).astype(int)
    d["c"] = rng.poisson(np.exp(0.2 + 0.4 * d.x))
    d["u"] = 1 + d.x + rng.normal(size=n)
    d["k"] = rng.integers(0, 12, n)
    return d


def test_ends_are_where_the_likelihood_ratio_test_turns(data):
    """Refit with the coefficient fixed at each end (through the offset of
    sp.glm): twice the log-likelihood lost is the chi-squared cut-off."""
    full = sp.glm("c ~ x + z", data=data, family="poisson")
    ends = sp.profile_ci(full, "x", alpha=0.10).loc["x"]
    for end in ends:
        d = data.assign(o=end * data.x)
        held = sp.glm("c ~ z", data=d, family="poisson", offset="o")
        lost = (
            2 * (full.model_info["ll"] - held.model_info["ll"])
            if ("ll" in full.model_info)
            else held.diagnostics["Deviance"] - full.diagnostics["Deviance"]
        )
        np.testing.assert_allclose(lost, stats.chi2.ppf(0.90, 1), rtol=1e-8)


def test_gaussian_identity_is_the_wald_interval(data):
    fit = sp.glm("u ~ x + z", data=data)
    np.testing.assert_allclose(sp.profile_ci(fit), fit.conf_int(), rtol=1e-9)


def test_rescaling_a_regressor_rescales_its_interval(data):
    a = sp.profile_ci(sp.logit("y ~ x + z", data=data)).loc["x"]
    d = data.assign(x=data.x * 1e5)
    b = sp.profile_ci(sp.logit("y ~ x + z", data=d)).loc["x"]
    np.testing.assert_allclose(b * 1e5, a, rtol=1e-8)


def test_intercept_only_model_has_a_closed_form():
    # 3 of 10: D(p) = 2 {3 log(.3/p) + 7 log(.7/(1-p))}
    d = pd.DataFrame({"y": [1] * 3 + [0] * 7})
    lo, hi = sp.profile_ci(sp.logit("y ~ 1", data=d)).iloc[0]
    for eta in (lo, hi):
        p = 1 / (1 + np.exp(-eta))
        dev = 2 * (3 * np.log(0.3 / p) + 7 * np.log(0.7 / (1 - p)))
        np.testing.assert_allclose(dev, stats.chi2.ppf(0.95, 1), rtol=1e-8)
    assert lo < np.log(3 / 7) < hi


@pytest.mark.filterwarnings("ignore")
def test_separation_gives_one_finite_end():
    """x = 1..6 splits the outcome, so the slope has no upper end. By the
    symmetry of the design the intercept is -3.5 b, and the lower end solves
    4 {l(b/2) + l(3b/2) + l(5b/2)} = 3.84 with l(t) = log(1 + exp(-t))."""
    d = pd.DataFrame({"x": np.arange(1.0, 7), "y": [0, 0, 0, 1, 1, 1]})
    table = sp.profile_ci(sp.glm("y ~ x", data=d, family="binomial"))
    lo, hi = table.loc["x"]
    assert hi == np.inf
    dev = 4 * sum(np.log1p(np.exp(-lo * t)) for t in (0.5, 1.5, 2.5))
    np.testing.assert_allclose(dev, stats.chi2.ppf(0.95, 1), rtol=1e-8)
    assert table.loc["Intercept"].iloc[0] == -np.inf
    assert np.isfinite(table.loc["Intercept"].iloc[1])


def test_the_table_has_the_shape_of_conf_int(data):
    fit = sp.logit("y ~ x + z", data=data, alpha=0.1)
    table = sp.profile_ci(fit)
    wald = fit.conf_int()
    assert list(table.columns) == list(wald.columns) == ["0.050", "0.950"]
    assert list(table.index) == list(wald.index)
    one = sp.profile_ci(fit, ["z", "x"])
    assert list(one.index) == ["z", "x"]
    np.testing.assert_allclose(one, table.loc[["z", "x"]], rtol=1e-12)
    pd.testing.assert_frame_equal(fit.conf_int(method="profile"), table)


def test_rows_dropped_for_missing_values_keep_their_weights(data):
    d = data.assign(w=np.linspace(0.5, 2, len(data)))
    d.loc[[3, 50], "z"] = np.nan
    kept = d.dropna().reset_index(drop=True)
    with_gaps = sp.profile_ci(
        sp.glm("c ~ x + z", data=d, family="poisson", weights="w")
    )
    clean = sp.profile_ci(sp.glm("c ~ x + z", data=kept, family="poisson", weights="w"))
    np.testing.assert_allclose(with_gaps, clean, rtol=1e-9)


def test_weighted_groups_are_the_repeated_rows(data):
    """Frequency weights on grouped counts: the same as writing the rows out."""
    d = pd.DataFrame(
        {"s": [1, 3, 4, 6], "f": [5, 4, 2, 2], "x": [0.0, 1, 2, 3], "k": [1, 2, 3, 1]}
    )
    long = d.loc[d.index.repeat(d.k)].reset_index(drop=True)
    grouped = sp.glm("cbind(s, f) ~ x", data=d, family="binomial", weights="k")
    written = sp.glm("cbind(s, f) ~ x", data=long, family="binomial")
    np.testing.assert_allclose(
        sp.profile_ci(grouped), sp.profile_ci(written), rtol=1e-8
    )


@pytest.mark.parametrize(
    "fit, message",
    [
        (lambda d: sp.logit("y ~ x", data=d, robust="robust"), "no robust version"),
        (lambda d: sp.logit("y ~ x", data=d, cluster="k"), "clustered"),
        (lambda d: sp.regress("u ~ x", data=d), "no profile likelihood"),
        (lambda d: sp.nbreg("c ~ x", data=d, dispersion="constant"), "NB2"),
        (lambda d: d, "expects a fitted model"),
    ],
)
def test_refusals(fit, message, data):
    with pytest.raises(MethodIncompatibility, match=message):
        sp.profile_ci(fit(data))


def test_bad_arguments(data):
    fit = sp.logit("y ~ x", data=data)
    with pytest.raises(MethodIncompatibility, match="no coefficient named 'q'"):
        sp.profile_ci(fit, "q")
    with pytest.raises(MethodIncompatibility, match="alpha must lie"):
        sp.profile_ci(fit, alpha=1.0)
    with pytest.raises(MethodIncompatibility, match="method="):
        fit.conf_int(method="score")


def test_coefficients_that_are_not_the_maximum_are_refused(data):
    import copy

    fit = copy.deepcopy(sp.logit("y ~ x", data=data))
    fit.params = fit.params + 0.5
    with pytest.raises(MethodIncompatibility, match="do not maximise"):
        sp.profile_ci(fit)
