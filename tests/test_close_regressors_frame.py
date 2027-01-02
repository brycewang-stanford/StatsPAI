"""Regressors close to collinear: the same model in any coordinates.

A fit does not depend on which columns span the regressors. Each estimator is
run on the raw columns, which the normal equations cannot handle, and on
uncorrelated combinations of them, which are easy; coefficient and standard
error of the last regressor must be the same number, whatever the variance.
The comparison with R is in
``tests/reference_parity/test_close_regressors_ml_parity.py``.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.core._collinear import scaled_qr, uncorrelated_basis
from statspai.core._reframe import reframe

DESIGNS = {"x5": ["x", "x5"], "cubic": ["year", "year2", "year3"]}


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(20270104)
    n = 600
    d = pd.DataFrame({"h": np.arange(n) % 12, "year": 2001.0 + np.arange(n) % 25})
    d["x"], v = rng.normal(size=n), rng.normal(size=n)
    d["x5"] = d.x + 1e-5 * v
    d["year2"], d["year3"] = d.year**2, d.year**3
    eta = 0.3 * d.x + 0.2 * v + 0.02 * (d.year - 2013)
    d["y"] = eta + 0.05 * d.h + rng.normal(size=n)
    d["b"] = (rng.uniform(size=n) < 1 / (1 + np.exp(-eta))).astype(int)
    d["c"] = rng.negative_binomial(2, 2 / (2 + np.exp(0.3 + eta)))
    d["o"] = np.digitize(eta + rng.logistic(size=n), [-1, 1])
    d["g"], d["g2"] = rng.integers(0, 40, n), rng.integers(0, 9, n)
    d["w"], d["fw"] = rng.uniform(0.5, 2, n), rng.integers(1, 4, n).astype(float)
    d["lat"], d["lon"] = rng.uniform(30, 40, n), rng.uniform(100, 110, n)
    return d


def _hdfe(**kw):
    return lambda f, d: sp.hdfe_ols(f"y ~ {f} | h", d, **kw)


def _ml(name, y, **kw):
    return lambda f, d: getattr(sp, name)(f"{y} ~ {f}", d, **kw)


FREQ = {"weights": "fw", "weights_as": "frequency"}
CASES = {
    "hdfe": _hdfe(),
    "hdfe weights cluster": _hdfe(weights="w", cluster="g"),
    "hdfe two-way": _hdfe(cluster=["g", "g2"]),
    "hdfe two-way per term": _hdfe(cluster=["g", "g2"], cluster_df="per_term"),
    "hdfe hc1": _hdfe(vce="hc1"),
    "hdfe cr2": _hdfe(vce="cr2", cluster="g"),
    "hdfe conley": _hdfe(
        vce="conley", conley_lat="lat", conley_lon="lon", conley_cutoff=100.0
    ),
    "hdfe two effects": lambda f, d: sp.hdfe_ols(f"y ~ {f} | h + g2", d),
    "hdfe slopes only": lambda f, d: sp.hdfe_ols(f"y ~ {f} | h[w]", d),
    "hdfe no effects": lambda f, d: sp.hdfe_ols(f"y ~ {f}", d, weights="w"),
    "fast.feols": lambda f, d: sp.fast.feols(f"y ~ {f}", d),
    "fast.feols cr1": lambda f, d: sp.fast.feols(
        f"y ~ {f} | h + g2", d, vcov="cr1", cluster="g", weights="w"
    ),
    "fast.fepois hc1": lambda f, d: sp.fast.fepois(f"c ~ {f} | h", d, vcov="hc1"),
    "qreg iid": lambda f, d: sp.qreg(d, f"y ~ {f}"),
    "qreg powell": lambda f, d: sp.qreg(d, f"y ~ {f}", vce="powell"),
    "qreg weights": lambda f, d: sp.qreg(d, f"y ~ {f}", vce="nid", weights="w"),
    "logit": _ml("logit", "b"),
    "logit hc3": _ml("logit", "b", robust="hc3"),
    "probit cluster": _ml("probit", "b", cluster="g"),
    "cloglog frequency": _ml("cloglog", "b", robust="robust", **FREQ),
    "poisson": _ml("poisson", "c"),
    "poisson frequency": _ml("poisson", "c", robust="robust", **FREQ),
    "nbreg": _ml("nbreg", "c"),
    "nbreg nb1": _ml("nbreg", "c", dispersion="constant", cluster="g"),
    "glm poisson hc3": _ml("glm", "c", family="poisson", robust="hc3"),
    "glm probit": _ml("glm", "b", family="binomial", link="probit"),
    "mlogit": _ml("mlogit", "o"),
    "ologit": _ml("ologit", "o", robust="robust"),
    "oprobit": _ml("oprobit", "o", cluster="g"),
    "clogit": _ml("clogit", "b", group="h"),
}


def _last(fit, name):
    if isinstance(getattr(fit, "detail", None), pd.DataFrame):
        row = fit.detail.set_index("variable").loc[name]
        return float(row["coefficient"]), float(row["se"])
    if hasattr(fit, "params"):
        b, se = fit.params, fit.std_errors
    else:
        b, se = fit.coef(), fit.se()
    key = [i for i in b.index if str(i).endswith(name)][-1]
    return float(b[key]), float(se[key])


def _turned(d, cols):
    X = d[cols].to_numpy(float)
    mean = X.mean(axis=0)
    G = np.triu(scaled_qr(X - mean)[1]) * np.sqrt(len(d))
    Z = (X - mean) @ G
    names = [f"z{j}" for j in range(len(cols))]
    return d.assign(**{z: Z[:, j] for j, z in enumerate(names)}), names, G[-1, -1]


@pytest.mark.parametrize("design", DESIGNS)
@pytest.mark.parametrize("case", CASES)
def test_same_model_in_other_coordinates(data, case, design):
    cols = DESIGNS[design]
    turned, names, unit = _turned(data, cols)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        easy = _last(CASES[case](" + ".join(names), turned), names[-1])
    with warnings.catch_warnings():
        # neither "did not converge" nor "no finite estimate"
        warnings.simplefilter("error", RuntimeWarning)
        raw = _last(CASES[case](" + ".join(cols), data), cols[-1])
    # 1e-16 over a share of 1e-10, squared away: about 1e-10 is left; the
    # IRLS of fast.fepois stops at a deviance change of 1e-10 in both fits
    np.testing.assert_allclose(raw, [easy[0] * unit, easy[1] * abs(unit)], rtol=1e-7)


@pytest.mark.parametrize("design", DESIGNS)
def test_wild_bootstrap(data, design):
    cols = DESIGNS[design]
    turned, names, unit = _turned(data, cols)
    opts = dict(cluster="g", wild=True, wild_n_boot=199, wild_seed=1)
    raw = sp.hdfe_ols(f"y ~ {' + '.join(cols)} | h", data, **opts).cluster_info
    easy = sp.hdfe_ols(f"y ~ {' + '.join(names)} | h", turned, **opts).cluster_info
    assert raw["wild_p"][cols[-1]] == easy["wild_p"][names[-1]]
    np.testing.assert_allclose(
        raw["wild_ci"][cols[-1]],
        np.sort(np.array(easy["wild_ci"][names[-1]]) * unit),
        rtol=1e-6,
    )


def test_brant_is_about_the_regressors(data):
    """One test per regressor, and the joint one, in the user's columns."""
    turned, names, _ = _turned(data, DESIGNS["x5"])
    raw = sp.ologit("o ~ x + x5", data).brant_test
    easy = sp.ologit("o ~ z0 + z1", turned).brant_test
    for a, b in (("x5", "z1"), ("_omnibus", "_omnibus")):
        assert raw[a]["chi2"] == pytest.approx(easy[b]["chi2"], rel=1e-6)
    # x and x5 are the same regressor to five digits, so are their tests
    assert raw["x"]["chi2"] == pytest.approx(raw["x5"]["chi2"], rel=1e-3)


def test_mlogit_constraint(data):
    """A constraint on a close column: dropping x5 from one equation."""
    fit = sp.mlogit("o ~ x + x5", data, constraints={"[1]x5": 0.0})
    key = [i for i in fit.params.index if "x5" in str(i)]
    assert fit.params[key[0]] == pytest.approx(0.0, abs=1e-6)
    free = sp.mlogit("o ~ x + x5", data)
    ll = [m.model_info["ll"] for m in (fit, free)]
    assert ll[0] < ll[1]


def test_ordinary_designs_are_left_alone(data):
    X = np.column_stack([np.ones(len(data)), data[["x", "y", "w"]]])
    frame = reframe(X, "find", rotate=True)
    assert frame.Z is X and frame.turn is None
    assert uncorrelated_basis(X[:, 1:]) is None
    # an exact copy is not near dependence: nothing to resolve here
    twice = np.column_stack([data.x, data.x])
    assert uncorrelated_basis(twice) is None


def test_screen_on_some_rows_misses_nothing():
    """Long data: closeness that shows in every row is found."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=50_000)
    X = np.column_stack([np.ones(x.size), x, x + 1e-6 * rng.normal(size=x.size)])
    frame = reframe(X, "find", rotate=True)
    assert frame.turn is not None
    C = np.corrcoef(frame.Z[:, 1:].T)
    assert abs(C[0, 1]) < 1e-6  # from 1 - 5e-13


def test_maps_of_a_turned_frame():
    """``Z gamma = X beta``, with the constant and with cut-points."""
    rng = np.random.default_rng(1)
    year = 2001.0 + np.arange(200) % 25
    P = np.column_stack([year, year**2, year**3])
    X = np.column_stack([np.ones(200), P])
    f = reframe(X, "find", rotate=True)
    gamma = rng.normal(size=4)
    beta = f.coef(gamma)
    # X beta cancels numbers of size |b| |x|, which sets the accuracy
    size = np.max(np.abs(X) @ np.abs(beta))
    np.testing.assert_allclose(X @ beta, f.Z @ gamma, atol=1e-13 * size)
    np.testing.assert_allclose(f.apply(X[:7]), f.Z[:7])
    g = reframe(P, "absorbed", rotate=True)
    theta = np.r_[gamma[:3], 0.5]
    mapped = g.coef(theta, cuts=1)
    size = np.max(np.abs(P) @ np.abs(mapped[:3]))
    np.testing.assert_allclose(
        mapped[3] - P @ mapped[:3], 0.5 - g.Z @ gamma[:3], atol=1e-13 * size
    )


@pytest.mark.parametrize(
    "method, terms, instead",
    [
        ("fe", "x + x5", "sp.feols"),
        ("fe", "year + year2 + year3", "sp.feols"),
        ("pooled", "year + year2 + year3", "sp.regress"),
    ],
)
def test_panel_says_what_is_wrong(data, method, terms, instead):
    """linearmodels takes the columns for copies; the reason given is that
    they are close, not that the effects absorb them."""
    d = data.assign(t=data.groupby("h").cumcount())
    with pytest.raises(sp.exceptions.MethodIncompatibility, match="close to") as err:
        sp.panel(d, f"y ~ {terms}", entity="h", time="t", method=method)
    assert set(err.value.diagnostics["collinear"]) <= set(terms.split(" + "))
    assert instead in err.value.recovery_hint


def test_panel_still_reports_absorbed_regressors(data):
    d = data.assign(t=data.groupby("h").cumcount(), fixed=data.h * 2.0)
    with pytest.raises(Exception) as err:
        sp.panel(d, "y ~ fixed", entity="h", time="t", method="fe")
    assert "close to" not in str(err.value)


@pytest.mark.parametrize("vce", [{}, {"vce": "robust"}, {"cluster": "g"}])
def test_absorbed_iv(data, vce):
    """Close regressors and close instruments; every test of the first stage
    belongs to the spans, which the coordinates do not change."""
    rng = np.random.default_rng(3)
    m, s = rng.normal(size=(2, len(data)))
    e = 0.7 * m + 0.4 * s + 0.3 * data.x + rng.normal(size=len(data))
    u = data.year - 2013
    d = data.assign(m=m, s=s, e=e, m5=m + 1e-5 * s, u=u, u2=u**2, u3=u**3)
    d["s"] = (d.m5 - d.m) * 1e5  # what the rounding of m5 left of s
    raw = sp.hdfe_ols("y ~ x + year + year2 + year3 | h | e ~ m + m5", d, **vce)
    easy = sp.hdfe_ols("y ~ x + u + u2 + u3 | h | e ~ m + s", d, **vce)
    for a, b in (("e", "e"), ("x", "x"), ("year3", "u3")):
        assert raw.params[a] == pytest.approx(easy.params[b], rel=1e-8)
        assert raw.std_errors[a] == pytest.approx(easy.std_errors[b], rel=1e-8)
    for key in (
        "kp_rk_wald_F",
        "kp_rk_lm",
        "cragg_donald_F",
        "anderson_rubin_F",
        "hansen_j",
    ):
        assert raw.iv_diagnostics[key] == pytest.approx(
            easy.iv_diagnostics[key], rel=1e-7, nan_ok=True
        )
    first, same = (f.iv_diagnostics["first_stage"]["e"] for f in (raw, easy))
    assert first["F"] == pytest.approx(same["F"], rel=1e-8)
    assert first["sw_F"] == pytest.approx(same["sw_F"], rel=1e-8)
    assert first["coef"]["m5"] == pytest.approx(1e5 * same["coef"]["s"], rel=1e-8)


def test_absorbed_iv_still_refuses_copies(data):
    d = data.assign(e=data.x + data.w, twice=2 * data.w, unit=3.0 * data.h)
    for formula in ("y ~ x | h | e ~ w + twice", "y ~ x + unit | h | e ~ w"):
        with pytest.raises(sp.exceptions.MethodIncompatibility, match="collinear"):
            sp.hdfe_ols(formula, d)
