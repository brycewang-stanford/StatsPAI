"""Fixes found replicating Cameron & Trivedi, *Microeconometrics Using Stata*.

Reference numbers are Stata 18 MP on the same data: each generator below
was written to CSV with 17 significant digits and read with
``import delimited ..., clear asdouble``. The Stata command is in the
docstring of each test.
"""

import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import MethodIncompatibility

# ---------------------------------------------------------------------------
# B1  cox().ph_test(method='approx') after a robust / clustered fit
# ---------------------------------------------------------------------------


def _cox_data() -> pd.DataFrame:
    rng = np.random.default_rng(2101)
    n = 300
    gid = np.repeat(np.arange(60), 5)
    u = rng.normal(size=60)[gid]
    x1 = rng.normal(size=n) + 0.5 * u
    x2 = rng.binomial(1, 0.4, n).astype(float)
    t = rng.exponential(1.0, n) * np.exp(-0.5 * x1 - 0.4 * u)
    t = np.where(x2 == 1, t**1.6, t)
    c = rng.exponential(2.0, n)
    d = (t <= c).astype(int)
    time = np.ceil(np.minimum(t, c) * 20) / 20  # ties
    return pd.DataFrame({"time": time, "d": d, "x1": x1, "x2": x2, "gid": gid})


# (fit keywords, transform) -> rho x1, chi2 x1, rho x2, chi2 x2, global chi2
_PH_STATA = [
    (
        dict(ties="breslow", robust="robust", ssc="stata"),
        "identity",
        (0.05350918254865, 0.47541957160144, -0.02712366650062),
        (0.14251492030784, 0.65613591908251),
    ),
    (
        dict(ties="breslow", robust="robust", ssc="stata"),
        "log",
        (0.04477771960330, 0.33292343627293, -0.17558206439395),
        (5.97205562770546, 6.52550358137224),
    ),
    (
        dict(ties="efron", cluster="gid"),
        "identity",
        (0.04731033349442, 0.42577675991050, -0.02925125059876),
        (0.13089026395440, 0.60152464343026),
    ),
    (
        dict(ties="efron", cluster="gid"),
        "km",
        (0.03325609699615, 0.21038389449140, -0.16292737837614),
        (4.06075329508735, 4.46222928794155),
    ),
    (
        dict(ties="breslow"),
        "identity",
        (0.05529582438208, 0.60223905588951, -0.02975499774479),
        (0.18507448393624, 0.79835652570307),
    ),
]


@pytest.mark.parametrize("kw, transform, head, tail", _PH_STATA)
def test_ph_test_approx_uses_the_variance_of_the_fit(kw, transform, head, tail):
    """``stset time, failure(d)``; ``stcox x1 x2, nohr breslow vce(robust)``
    (resp. ``efron vce(cluster gid)``, ``breslow``); ``estat phtest, detail``
    with no option / ``log`` / ``km``; ``r(phtest)`` columns 1-2, ``r(chi2)``.

    Stata scales the Schoenfeld residuals by e(V), the sandwich after
    vce(robust) / vce(cluster). Tolerance 1e-6: stcox stops at its own
    convergence tolerance (the default, model-based rows differ by 1e-7).
    """
    fit = sp.cox("time ~ x1 + x2", data=_cox_data(), event="d", **kw)
    ph = fit.ph_test(transform=transform, method="approx").set_index("variable")
    got = (ph.rho["x1"], ph.chi2["x1"], ph.rho["x2"], ph.chi2["x2"], ph.chi2["GLOBAL"])
    np.testing.assert_allclose(got, head + tail, rtol=1e-6)


def test_ph_test_score_method_ignores_the_reported_variance():
    """The score test (R ``cox.zph``) uses the model-based information
    whatever variance the fit reports: a robust fit and a default fit of
    the same model have the same statistics."""
    df = _cox_data()
    plain = sp.cox("time ~ x1 + x2", data=df, event="d", ties="breslow")
    robust = sp.cox(
        "time ~ x1 + x2", data=df, event="d", ties="breslow", robust="robust"
    )
    np.testing.assert_allclose(
        robust.ph_test().chi2.to_numpy(), plain.ph_test().chi2.to_numpy(), rtol=1e-12
    )


_MUS_CACHE = Path.home() / ".cache" / "mus2-data" / "mus221mccall.dta"


@pytest.mark.skipif(not _MUS_CACHE.exists(), reason="book data not cached")
def test_ph_test_book_chapter_21():
    """``stcox ui logwage, nohr vce(robust)``; ``estat phtest, detail`` on
    mus221mccall (``stset spell, fail(censor1=1)``): chi2 61.7307736291
    (ui), 4.1379347025 (logwage), 61.7464833875 (global)."""
    mc = pd.read_stata(_MUS_CACHE, convert_categoricals=False)
    fit = sp.cox(
        "spell ~ ui + logwage",
        data=mc,
        event="censor1",
        robust="robust",
        ties="breslow",
        ssc="stata",
    )
    ph = fit.ph_test(transform="identity", method="approx").set_index("variable")
    np.testing.assert_allclose(
        [ph.chi2["ui"], ph.chi2["logwage"], ph.chi2["GLOBAL"]],
        [61.7307736290959852, 4.137934702486388616, 61.74648338746261089],
        rtol=1e-6,
    )


# ---------------------------------------------------------------------------
# C1  glm().residuals(type=)
# ---------------------------------------------------------------------------


def _glm_data() -> pd.DataFrame:
    rng = np.random.default_rng(1301)
    n = 200
    x1 = rng.normal(size=n)
    x2 = rng.binomial(1, 0.5, n).astype(float)
    eta = 0.3 + 0.5 * x1 - 0.4 * x2
    return pd.DataFrame(
        {
            "x1": x1,
            "x2": x2,
            "ygau": eta + rng.normal(size=n),
            "ypoi": rng.poisson(np.exp(eta)).astype(float),
            "ybin": rng.binomial(1, 1 / (1 + np.exp(-eta))).astype(float),
            "ygam": rng.gamma(2.0, np.exp(eta) / 2.0),
            "fw": rng.integers(1, 4, n).astype(float),
        }
    )


# residual at observations 1, 2, 3 and the sum of squares over the sample
_GLM_STATA = {
    ("ygau", "gaussian", None, None): {
        t: (0.44441220482754, 0.15566772773265, 0.10996291069793, 161.257637240924)
        for t in ("response", "pearson", "deviance", "anscombe", "working")
    },
    ("ypoi", "poisson", None, None): {
        "response": (
            -1.32476502134034,
            0.13666566682311,
            0.21119636318415,
            348.472382565903,
        ),
        "pearson": (
            -1.15098437058908,
            0.14708551943656,
            0.23779459729851,
            224.280189143684,
        ),
        "deviance": (
            -1.62773770696654,
            0.14344049647344,
            0.22821701055105,
            255.126347612042,
        ),
        "anscombe": (
            -1.72647655588362,
            0.14345511703338,
            0.22827834196064,
            274.769316685400,
        ),
        "working": (
            -1.00000000000000,
            0.15829981685103,
            0.26774263368851,
            190.002666612856,
        ),
    },
    ("ybin", "binomial", None, None): {
        "response": (
            -0.55252279789254,
            -0.54507351671036,
            -0.52478140477658,
            45.544880159069,
        ),
        "pearson": (
            -1.11119337691916,
            -1.09460374816229,
            -1.05085430029867,
            199.948933770868,
        ),
        "deviance": (
            -1.26817166627884,
            -1.25508521485473,
            -1.21981997059968,
            258.685959402098,
        ),
        "anscombe": (
            -1.40131882979574,
            -1.38566663013293,
            -1.34368181360780,
            315.290327378883,
        ),
        "working": (
            -2.23475072090901,
            -2.19815736549093,
            -2.10429476045620,
            892.663096790678,
        ),
    },
    ("ygam", "gamma", "log", None): {
        "response": (
            1.18175433054794,
            -0.01811573834994,
            -0.14587251392832,
            290.470834108989,
        ),
        "pearson": (
            1.18977587204827,
            -0.01924239290539,
            -0.16973703282825,
            93.159787842399,
        ),
        "deviance": (
            0.90108454097003,
            -0.01936722033497,
            -0.18042044022138,
            111.012748983621,
        ),
        "anscombe": (
            0.89572067424745,
            -0.01936715272323,
            -0.18036337052787,
            106.609536955328,
        ),
        "working": (
            1.18977587204827,
            -0.01924239290539,
            -0.16973703282825,
            93.159787842399,
        ),
    },
    ("ygam", "inverse_gaussian", "log", None): {
        "response": (
            1.16560665706059,
            -0.00526157543504,
            -0.13946737809282,
            297.953320386378,
        ),
        "pearson": (
            1.14935303344496,
            -0.00587998416625,
            -0.17703157237090,
            87.757676297991,
        ),
        "deviance": (
            0.78298861695726,
            -0.00589671378067,
            -0.19356125633038,
            202.601822973402,
        ),
        "anscombe": (
            0.76408770406244,
            -0.00589670584755,
            -0.19330443259007,
            148.295938071295,
        ),
        "working": (
            1.15474556772391,
            -0.00566616701391,
            -0.16350261260880,
            98.131311515199,
        ),
    },
    ("ybin", "binomial", "probit", None): {
        "response": (
            -0.55096429876742,
            -0.54634051504547,
            -0.52654745978682,
            45.545800207240,
        ),
        "pearson": (
            -1.10769780071808,
            -1.09740442281164,
            -1.05458243978436,
            199.977167175252,
        ),
        "deviance": (
            -1.26542710705391,
            -1.25730536903027,
            -1.22286843384061,
            258.681630475030,
        ),
        "anscombe": (
            -1.39803287623499,
            -1.38831928082773,
            -1.34730011606741,
            315.286055042896,
        ),
        "working": (
            -1.39244029975572,
            -1.37878489830999,
            -1.32278860922949,
            334.216256434026,
        ),
    },
    ("ypoi", "poisson", None, "fw"): {
        "response": (
            -1.34985547557254,
            0.14892499282846,
            0.21940907968142,
            349.988536937030,
        ),
        "pearson": (
            -1.16183280878642,
            0.16142978534955,
            0.24833781067592,
            228.341770503841,
        ),
        "deviance": (
            -1.64307971539578,
            0.15703516438903,
            0.23788642790886,
            255.640564220433,
        ),
        "anscombe": (
            -1.74274921317963,
            0.15705447342159,
            0.23795621585581,
            275.092145288403,
        ),
        "working": (
            -1.00000000000000,
            0.17498456842646,
            0.28108074789273,
            190.457148853066,
        ),
    },
}


@pytest.mark.parametrize("spec", list(_GLM_STATA))
def test_glm_residual_types_match_stata(spec):
    """``glm y x1 x2, family(F) [link(L)]`` (the last case ``[fw=fw]``), then
    for T in response pearson deviance anscombe working:
    ``predict double r, T``; ``r[1] r[2] r[3]`` and the sum of ``r^2``.

    Tolerance 1e-7: both fits are iterated to a tolerance and the probit
    case differs by 6e-9. The frequency-weighted case shows the residual
    of a row carries no weight.
    """
    y, family, link, weights = spec
    kw = {} if link is None else {"link": link}
    if weights is not None:
        kw["weights"] = weights
    fit = sp.glm(f"{y} ~ x1 + x2", data=_glm_data(), family=family, **kw)
    for kind, ref in _GLM_STATA[spec].items():
        r = fit.residuals(kind)
        got = (r[0], r[1], r[2], float(np.sum(r**2)))
        np.testing.assert_allclose(got, ref, rtol=1e-7, err_msg=f"{spec} {kind}")


def test_glm_residuals_keeps_the_old_calls_and_refuses_unknown_types():
    df = _glm_data()
    fit = sp.glm("ypoi ~ x1 + x2", data=df, family="poisson")
    response = df["ypoi"].to_numpy() - fit.fitted_values()
    # residuals(), residuals(as_series=True) and the positional residuals(True)
    np.testing.assert_allclose(fit.residuals(), response, rtol=0, atol=1e-12)
    for series in (fit.residuals(as_series=True), fit.residuals(True)):
        assert isinstance(series, pd.Series)
        assert list(series.index) == list(df.index)
        np.testing.assert_allclose(series.to_numpy(), response, rtol=0, atol=1e-12)
    # a string is the type, never a truthy as_series
    pearson = fit.residuals("pearson")
    assert isinstance(pearson, np.ndarray)
    np.testing.assert_allclose(
        pearson, response / np.sqrt(fit.fitted_values()), rtol=1e-12
    )
    assert isinstance(fit.residuals("deviance", as_series=True), pd.Series)
    with pytest.raises(MethodIncompatibility, match="unknown type"):
        fit.residuals("pearsn")
    # survives pickling (the MCP result cache)
    clone = pickle.loads(pickle.dumps(fit))
    np.testing.assert_array_equal(
        clone.residuals("anscombe"), fit.residuals("anscombe")
    )


def test_glm_anscombe_refused_where_stata_could_not_be_reproduced():
    fit = sp.glm("ypoi ~ x1 + x2", data=_glm_data(), family="negative_binomial")
    with pytest.raises(MethodIncompatibility, match="anscombe"):
        fit.residuals("anscombe")


# ---------------------------------------------------------------------------
# C2  cluster / weights with repeated index labels
# ---------------------------------------------------------------------------


def _dup_frames():
    rng = np.random.default_rng(7)
    n = 120
    base = pd.DataFrame(
        {
            "id": np.repeat(np.arange(30), 4),
            "x": rng.normal(size=n),
            "w": rng.uniform(1, 2, n),
        }
    )
    base["yb"] = (base.x + rng.normal(size=n) > 0).astype(float)
    base["yc"] = rng.poisson(np.exp(0.2 + 0.3 * base.x)).astype(float)
    base.loc[5, "x"] = np.nan  # a dropped row, twice after replication
    dup = base.loc[np.r_[0:120, 0:40]]  # rows 0-39 twice: repeated labels
    return dup, dup.reset_index(drop=True)


_DUP_CALLS = {
    "logit": lambda d: sp.logit("yb ~ x", data=d, cluster="id"),
    "probit": lambda d: sp.probit("yb ~ x", data=d, cluster="id"),
    "cloglog": lambda d: sp.cloglog("yb ~ x", data=d, cluster="id"),
    "logit_weights": lambda d: sp.logit("yb ~ x", data=d, cluster="id", weights="w"),
    "logit_yx": lambda d: sp.logit(data=d, y="yb", x=["x"], cluster="id"),
    "glm": lambda d: sp.glm("yc ~ x", data=d, family="poisson", cluster="id"),
    "glm_weights": lambda d: sp.glm(
        "yc ~ x", data=d, family="poisson", cluster="id", weights="w"
    ),
    "poisson": lambda d: sp.poisson("yc ~ x", data=d, cluster="id"),
    "zinb": lambda d: sp.zinb("yc ~ x", data=d, inflate=["x"], cluster="id"),
    "zip": lambda d: sp.zip_model("yc ~ x", data=d, inflate=["x"], cluster="id"),
    "hurdle": lambda d: sp.hurdle("yc ~ x", data=d, cluster="id"),
}


@pytest.mark.parametrize("name", list(_DUP_CALLS))
def test_cluster_is_aligned_by_position_under_repeated_index_labels(name):
    """The fit must not depend on the index labels: the frame with repeated
    labels (``df.loc[...]`` row replication) and the same rows under a
    fresh index give the same clustered standard errors. logit / probit /
    cloglog raised "clusters length must match", glm "cannot reindex"."""
    dup, fresh = _dup_frames()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a, b = _DUP_CALLS[name](dup), _DUP_CALLS[name](fresh)
    assert len(a.params) == len(b.params)
    np.testing.assert_allclose(a.params.to_numpy(), b.params.to_numpy(), rtol=1e-10)
    np.testing.assert_allclose(
        a.std_errors.to_numpy(), b.std_errors.to_numpy(), rtol=1e-10
    )


def test_sample_index_keeps_the_callers_labels_under_repeated_labels():
    dup, _ = _dup_frames()
    fit = sp.logit("yb ~ x", data=dup, cluster="id")
    kept = dup.index[dup["x"].notna().to_numpy()]
    assert list(fit.sample_index) == list(kept)


# ---------------------------------------------------------------------------
# C5  the variance named in the summary of sp.jive / sp.liml
# ---------------------------------------------------------------------------


def _iv_data() -> pd.DataFrame:
    rng = np.random.default_rng(3)
    n = 300
    z = rng.normal(size=(n, 3))
    u = rng.normal(size=n)
    d = z @ np.array([0.5, 0.3, 0.2]) + u + rng.normal(size=n)
    x = rng.normal(size=n)
    return pd.DataFrame(
        {
            "y": 1 + 0.5 * d + 0.2 * x + u * (1 + np.abs(x)),
            "d": d,
            "x": x,
            "z1": z[:, 0],
            "z2": z[:, 1],
            "z3": z[:, 2],
            "g": np.repeat(np.arange(30), 10),
        }
    )


def _se_line(result) -> str:
    return next(ln for ln in str(result.summary()).split("\n") if "Std. err" in ln)


@pytest.mark.parametrize(
    "kw, label",
    [
        ({}, "classical (iid)"),
        ({"robust": "hc0"}, "HC0"),
        ({"robust": "robust"}, "HC0"),
        ({"cluster": "g"}, "cluster (g), G=30"),
    ],
)
def test_jive_summary_names_the_variance_it_computed(kw, label):
    fit = sp.jive(_iv_data(), "y", ["d"], ["x"], ["z1", "z2", "z3"], **kw)
    assert _se_line(fit) == f"Std. errors: {label}"


def test_jive_hc0_label_is_true_of_the_numbers():
    """The labelled HC0 standard errors are the sandwich with the
    leave-one-out fitted values as instruments and no finite-sample
    factor, rebuilt here from the coefficients."""
    df = _iv_data()
    fit = sp.jive(df, "y", ["d"], ["x"], ["z1", "z2", "z3"], robust="hc0")
    n = len(df)
    W = np.column_stack([np.ones(n), df["x"]])
    Z = np.column_stack([W, df[["z1", "z2", "z3"]]])
    X = np.column_stack([W, df["d"]])
    H = Z @ np.linalg.solve(Z.T @ Z, Z.T)
    h = np.diag(H)
    d_loo = (H @ df["d"].to_numpy() - h * df["d"].to_numpy()) / (1 - h)
    Xh = np.column_stack([W, d_loo])
    beta = fit.params[["Intercept", "x", "d"]].to_numpy()
    e = df["y"].to_numpy() - X @ beta
    bread = np.linalg.inv(Xh.T @ X)
    V = bread @ ((Xh * (e**2)[:, None]).T @ Xh) @ bread.T
    np.testing.assert_allclose(
        fit.std_errors[["Intercept", "x", "d"]].to_numpy(),
        np.sqrt(np.diag(V)),
        rtol=1e-8,
    )


@pytest.mark.parametrize(
    "kw, label",
    [
        ({}, "classical (iid)"),
        ({"robust": "hc0"}, "HC0"),
        ({"robust": "robust"}, "HC1"),  # small=True: N/(N-K)
        ({"robust": "robust", "small": False}, "HC0"),
        ({"cluster": "g"}, "cluster (g), G=30"),
    ],
)
def test_liml_summary_names_the_variance_it_computed(kw, label):
    fit = sp.liml(
        data=_iv_data(), y="y", x_endog=["d"], x_exog=["x"], z=["z1", "z2", "z3"], **kw
    )
    assert _se_line(fit) == f"Std. errors: {label}"


def test_liml_hc1_is_hc0_times_n_over_n_minus_k():
    args = dict(
        data=_iv_data(), y="y", x_endog=["d"], x_exog=["x"], z=["z1", "z2", "z3"]
    )
    hc1 = sp.liml(robust="robust", **args).std_errors.to_numpy()
    hc0 = sp.liml(robust="hc0", **args).std_errors.to_numpy()
    np.testing.assert_allclose(hc1, hc0 * np.sqrt(300 / (300 - 3)), rtol=1e-12)


# ---------------------------------------------------------------------------
# C6  factor / expression terms in sp.zinb, sp.zip_model, sp.hurdle
# ---------------------------------------------------------------------------


def _zi_data() -> pd.DataFrame:
    rng = np.random.default_rng(2007)
    n = 600
    x1 = rng.normal(size=n)
    g = rng.integers(1, 4, n)
    mu = np.exp(0.4 + 0.5 * x1 + 0.3 * (g == 2) - 0.2 * (g == 3))
    y = rng.negative_binomial(2.0, 2.0 / (2.0 + mu))
    zero = rng.random(n) < 1 / (1 + np.exp(-(-0.8 + 0.7 * x1)))
    return pd.DataFrame(
        {
            "y": np.where(zero, 0, y).astype(float),
            "x1": x1,
            "g": g,
            "cl": np.repeat(np.arange(60), 10),
        }
    )


def test_zinb_factor_term_matches_stata():
    """``zinb y x1 i.g, inflate(x1)``: e(b), sqrt of the diagonal of e(V),
    e(ll) = -807.45612574322172.

    Tolerance 1e-4 on coefficients and standard errors: the two optimisers
    stop at different points of a flat likelihood (the log-likelihoods
    agree to 1e-12 relative and ours is not the lower one).
    """
    fit = sp.zinb("y ~ x1 + C(g)", data=_zi_data(), inflate=["x1"])
    names = [
        "x1",
        "g[T.2]",
        "g[T.3]",
        "Intercept",
        "inflate:x1",
        "inflate:Intercept",
        "ln_alpha",
    ]
    b = [
        0.44800658562534,
        0.41181519531943,
        -0.03653880753980,
        0.18952958953437,
        0.87501150122408,
        -1.09192789055978,
        -0.78393693463959,
    ]
    se = [
        0.06483164729247,
        0.13668595601672,
        0.15199556379742,
        0.12701960981281,
        0.22515438644774,
        0.34288019674848,
        0.34095365413926,
    ]
    assert sorted(fit.params.index) == sorted(names)
    np.testing.assert_allclose(fit.params[names].to_numpy(), b, rtol=1e-4)
    np.testing.assert_allclose(fit.std_errors[names].to_numpy(), se, rtol=1e-4)
    ll = float(fit.diagnostics["Log-Likelihood"])
    assert ll == pytest.approx(-807.45612574322172, rel=1e-9)
    assert ll >= -807.45612574322172 - 1e-8


def test_zero_inflated_terms_equal_hand_built_columns():
    df = _zi_data()
    built = df.assign(
        g2=(df.g == 2).astype(float), g3=(df.g == 3).astype(float), sq=df.x1**2
    )
    pairs = [
        (
            sp.zinb(data=df, y="y", x=["x1", "C(g)"], inflate=["x1", "i.g"]),
            sp.zinb(
                data=built, y="y", x=["x1", "g2", "g3"], inflate=["x1", "g2", "g3"]
            ),
        ),
        (
            sp.zip_model("y ~ x1 + I(x1**2)", data=df, inflate=["x1"]),
            sp.zip_model("y ~ x1 + sq", data=built, inflate=["x1"]),
        ),
        (
            sp.hurdle("y ~ x1 + C(g)", data=df),
            sp.hurdle("y ~ x1 + g2 + g3", data=built),
        ),
    ]
    for term, plain in pairs:
        np.testing.assert_allclose(
            term.params.to_numpy(), plain.params.to_numpy(), rtol=1e-10
        )
        np.testing.assert_allclose(
            term.std_errors.to_numpy(), plain.std_errors.to_numpy(), rtol=1e-10
        )


@pytest.mark.parametrize(
    "formula", ["y ~ x1*g", "y ~ x1 + C(g, Treatment(reference=2))", "y ~ x1 + nope"]
)
def test_zinb_refuses_syntax_it_does_not_expand(formula):
    with pytest.raises(MethodIncompatibility, match="not found among the columns"):
        sp.zinb(formula, data=_zi_data())
