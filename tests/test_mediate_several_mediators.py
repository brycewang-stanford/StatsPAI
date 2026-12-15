"""Known truth and refusals of the mediation estimators for several
mediators: ``sp.mediate_linear``, ``sp.mediate_ipw``, ``sp.mediate_mr`` and
``sp.mediate_shift``.

Software comparisons are in ``reference_parity/test_mediation_cmed_parity.py``
and ``test_mediation_dml_parity.py``.
"""

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import (
    IdentificationFailure,
    MethodIncompatibility,
    StatsPAIError,
)


def expit(z):
    return 1 / (1 + np.exp(-z))


def _two(n, seed=0):
    """``D -> M1 -> M2 -> Y``; direct .3, via M2 .2, via M1 .275."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    d = (rng.random(n) < expit(0.5 * x)).astype(int)
    m1 = 0.5 * d + 0.3 * x + rng.normal(size=n)
    m2 = 0.4 * d + 0.3 * m1 + rng.normal(size=n)
    y = 0.3 * d + 0.4 * m1 + 0.5 * m2 + 0.2 * x + rng.normal(size=n)
    return pd.DataFrame({"y": y, "d": d, "m1": m1, "m2": m2, "x": x})


PATHS = {"direct": 0.3, "via_M2": 0.2, "via_M1": 0.275, "total": 0.775}


@pytest.fixture(scope="module")
def big():
    return _two(40000, 1)


@pytest.mark.parametrize(
    "fit",
    [
        lambda d, **k: sp.mediate_linear(d, "y", "d", ["m1", "m2"], ["x"], **k),
        lambda d, **k: sp.mediate_ipw(
            d, "y", "d", ["m1", "m2"], ["x"], inference="robust", **k
        ),
        lambda d, **k: sp.mediate_mr(d, "y", "d", ["m1", "m2"], ["x"], **k),
        lambda d, **k: sp.mediate_mr(
            d, "y", "d", ["m1", "m2"], ["x"], estimator="tmle", **k
        ),
    ],
    ids=["linear", "ipw", "onestep", "tmle"],
)
def test_paths_and_joint_effects_recover_the_truth(big, fit):
    p = fit(big, effect="paths").detail.set_index("effect")
    for k, v in PATHS.items():
        assert abs(p.loc[k, "estimate"] - v) < 4 * p.loc[k, "se"]
    j = fit(big).detail.set_index("effect")
    assert abs(j.loc["NIE", "estimate"] - 0.475) < 4 * j.loc["NIE", "se"]
    # the joint effect is the sum of the paths through the mediators
    assert j.loc["NDE", "estimate"] == pytest.approx(
        p.loc["direct", "estimate"], rel=1e-9
    )
    assert j.loc["TE", "estimate"] == pytest.approx(
        p.loc["total", "estimate"], abs=0.5 * p.loc["total", "se"]
    )


# ---------------------------------------------------------------- robustness


def _robust_dgp(case, n=60000):
    rng = np.random.default_rng(7)
    x, u = rng.normal(size=n), rng.normal(size=n)
    if case == "outcome models wrong":
        d = (rng.random(n) < expit(0.5 * x)).astype(int)
        m = 0.5 * d + 0.3 * x + u
        y = 0.3 * d + 0.5 * m + 0.4 * d * m + 0.3 * m**2 + 0.6 * x**2
        nie, nde = 0.45 + 0.3 * 0.25, 0.3
    elif case == "mediator-side models wrong":
        d = (rng.random(n) < expit(0.5 * x)).astype(int)
        m = 0.5 * d + 0.3 * x + 0.4 * x**2 + u * (1 + 0.6 * d)
        y = 0.3 * d + 0.5 * m + 0.4 * d * m + 0.2 * x
        nie, nde = 0.45, 0.3 + 0.4 * 0.4
    else:  # both treatment models wrong
        d = (rng.random(n) < expit(0.5 * x + 0.6 * x**2 - 0.5)).astype(int)
        m = 0.5 * d + 0.3 * x + u * (1 + 0.6 * d)
        y = 0.3 * d + 0.5 * m + 0.4 * d * m + 0.2 * x
        nie, nde = 0.45, 0.3
    y = y + rng.normal(size=n)
    return pd.DataFrame({"y": y, "d": d, "m": m, "x": x}), nie, nde


@pytest.mark.parametrize("estimator", ["onestep", "tmle"])
@pytest.mark.parametrize(
    "case",
    [
        "outcome models wrong",
        "mediator-side models wrong",
        "treatment models wrong",
    ],
)
def test_consistent_when_one_pair_of_models_is_right(case, estimator):
    df, nie, nde = _robust_dgp(case)
    r = sp.mediate_mr(df, "y", "d", "m", ["x"], estimator=estimator)
    t = r.detail.set_index("effect")
    assert abs(t.loc["NIE", "estimate"] - nie) < 4 * t.loc["NIE", "se"]
    assert abs(t.loc["NDE", "estimate"] - nde) < 4 * t.loc["NDE", "se"]


def test_single_robust_estimators_fail_where_the_robust_one_does_not():
    """The contrast that makes the previous test informative."""
    df, nie, nde = _robust_dgp("outcome models wrong")
    lin = sp.mediate_linear(df, "y", "d", "m", ["x"]).detail.set_index("effect")
    assert abs(lin.loc["NDE", "estimate"] - nde) > 6 * lin.loc["NDE", "se"]


def test_one_step_influence_values_average_to_zero(big):
    r = sp.mediate_mr(big, "y", "d", ["m1", "m2"], ["x"])
    phi = r.model_info["influence_functions"]
    assert np.abs(phi.mean()).max() < 1e-10
    se = np.sqrt((phi**2).mean() / len(phi))
    assert np.allclose(se, r.detail["se"], rtol=1e-12)


def test_tmle_solves_the_efficient_score_equation_and_stays_in_range():
    df = _two(1500, 3)
    df["y"] = (df["y"] > 1.5).astype(int)
    r = sp.mediate_mr(
        df, "y", "d", ["m1", "m2"], ["x"], estimator="tmle", outcome_model="logit"
    )
    phi = r.model_info["influence_functions"]
    assert np.abs(phi.mean()).max() < 1e-7  # the fluctuations solve the score
    assert all(0 <= v <= 1 for v in r.model_info["po_means"].values())


def test_one_step_coverage():
    """Nominal 95%; 200 draws give a Monte Carlo SE of 1.5 points."""
    truth = {"NIE": 0.475, "NDE": 0.3, "TE": 0.775}
    hit = dict.fromkeys(truth, 0)
    for s in range(200):
        r = sp.mediate_mr(_two(400, 100 + s), "y", "d", ["m1", "m2"], ["x"])
        t = r.detail.set_index("effect")
        for k, v in truth.items():
            hit[k] += t.loc[k, "ci_lower"] < v < t.loc[k, "ci_upper"]
    for k in truth:
        assert 0.89 <= hit[k] / 200 <= 0.99, k


# ------------------------------------------------------ interventional effects


def _with_l(n, seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    d = (rng.random(n) < expit(0.5 * x)).astype(int)
    lc = (rng.random(n) < expit(-0.4 + 0.7 * d + 0.4 * x)).astype(int)
    m = 0.2 + 0.5 * d + 0.6 * lc + 0.3 * x + rng.normal(size=n)
    y = 0.4 * d + 0.6 * m + 0.5 * lc + 0.4 * x + rng.normal(size=n)
    return pd.DataFrame({"y": y, "d": d, "l": lc, "m": m, "x": x})


def _truth_l():
    """Closed form given the two confounder probabilities (quadrature)."""
    z, w = np.polynomial.hermite_e.hermegauss(60)
    w = w / w.sum()
    dp = np.sum(w * (expit(0.3 + 0.4 * z) - expit(-0.4 + 0.4 * z)))
    return 0.6 * (0.5 + 0.6 * dp), 0.4 + 0.5 * dp


def test_interventional_effects_recover_the_truth():
    df = _with_l(30000, 5)
    iie, ide = _truth_l()
    fits = [
        sp.mediate_mr(df, "y", "d", "m", ["x"], post_confounders=["l"]),
        sp.mediate_linear(df, "y", "d", "m", ["x"], post_confounders=["l"]),
    ]
    for r in fits:
        t = r.detail.set_index("effect")
        assert abs(t.loc["IIE", "estimate"] - iie) < 4 * t.loc["IIE", "se"]
        assert abs(t.loc["IDE", "estimate"] - ide) < 4 * t.loc["IDE", "se"]
    ipw = sp.mediate_ipw(df, "y", "d", "m", ["x"], post_confounders=["l"], n_boot=20)
    t = ipw.detail.set_index("effect")
    assert abs(t.loc["IIE", "estimate"] - iie) < 5 * t.loc["IIE", "se"]


# ------------------------------------------------------------------ weighting


def test_the_two_weighting_factorizations_agree_when_saturated():
    """With discrete variables and saturated models, weighting by the
    treatment odds and by the mediator probabilities is the same thing."""
    rng = np.random.default_rng(4)
    n = 3000
    x = rng.integers(0, 2, n)
    d = (rng.random(n) < 0.3 + 0.3 * x).astype(int)
    m = (rng.random(n) < 0.2 + 0.3 * d + 0.2 * x).astype(int)
    y = d + m + x + rng.normal(size=n)
    df = pd.DataFrame({"y": y, "d": d, "m": m, "x": x, "mx": m * x})
    by_m = sp.mediate_ipw(
        df, "y", "d", "m", ["x"], density="mediator", treat_by_covariates=True, n_boot=2
    )
    # P(D | M, X) saturated needs the product m * x, passed as a mediator
    by_d = sp.mediate_ipw(df, "y", "d", ["m", "mx"], ["x"], n_boot=2)
    for k in ("NIE", "NDE", "TE"):
        assert by_m.model_info["effects"][k] == pytest.approx(
            by_d.model_info["effects"][k], rel=1e-8
        )


def test_robust_standard_errors_match_the_bootstrap():
    df = _two(800, 9)
    a = sp.mediate_ipw(df, "y", "d", ["m1", "m2"], ["x"], inference="robust")
    b = sp.mediate_ipw(df, "y", "d", ["m1", "m2"], ["x"], n_boot=300)
    # 300 draws estimate a standard deviation to about 4%; the rest is the
    # finite-sample gap of the sandwich
    assert np.allclose(a.detail["se"], b.detail["se"], rtol=0.25)


# ----------------------------------------------------------- incremental shift


def test_shift_effects_recover_the_truth_and_cover():
    """direct = c1 s, indirect = c2 s with s the change in E[D]."""
    z, w = np.polynomial.hermite_e.hermegauss(60)
    w = w / w.sum()
    g = expit(0.5 * z)
    s = np.sum(w * (3 * g / (3 * g + 1 - g) - g))
    truth = {"direct": 0.3 * s, "indirect": 0.475 * s, "total": 0.775 * s}
    hit = dict.fromkeys(truth, 0)
    for k in range(150):
        r = sp.mediate_shift(_two(400, 500 + k), "y", "d", ["m1", "m2"], ["x"], delta=3)
        t = r.detail.set_index("effect")
        for e, v in truth.items():
            hit[e] += t.loc[e, "ci_lower"] < v < t.loc[e, "ci_upper"]
    for e in truth:
        assert 0.88 <= hit[e] / 150 <= 0.99, e


def test_shift_of_one_changes_nothing(big):
    r = sp.mediate_shift(big, "y", "d", ["m1", "m2"], ["x"], delta=1.0)
    # at delta = 1 both shifted means estimate E[Y]; the score is Y itself for
    # the total, and Y up to a mean-zero term for the fixed-mediator mean
    total = r.detail.set_index("effect").loc["total", "estimate"]
    assert abs(total) < 1e-10


# -------------------------------------------------------------------- edges


def test_missing_rows_index_and_weights():
    df = _two(600, 2)
    df.loc[5, "m1"] = np.nan
    df.index = np.arange(600)[::-1] * 3
    for f in (sp.mediate_mr, sp.mediate_linear):
        with pytest.warns(UserWarning, match="1 of 600 rows dropped"):
            r = f(df, "y", "d", ["m1", "m2"], ["x"])
        s = f(df.dropna().reset_index(drop=True), "y", "d", ["m1", "m2"], ["x"])
        assert r.n_obs == 599
        assert np.allclose(r.detail["estimate"], s.detail["estimate"], rtol=1e-12)
    # integer weights are repeated rows
    full = df.dropna().reset_index(drop=True)
    full["w"] = np.arange(599) % 3
    rep = full.loc[full.index.repeat(full["w"])].reset_index(drop=True)
    for f in (sp.mediate_mr, sp.mediate_linear):
        a = f(full, "y", "d", ["m1", "m2"], ["x"], weights="w")
        b = f(rep, "y", "d", ["m1", "m2"], ["x"])
        assert np.allclose(a.detail["estimate"], b.detail["estimate"], rtol=1e-8)


def test_single_row_clusters_reproduce_the_unclustered_variance():
    df = _two(500, 6).assign(id=np.arange(500))
    a = sp.mediate_mr(df, "y", "d", ["m1", "m2"], ["x"])
    b = sp.mediate_mr(df, "y", "d", ["m1", "m2"], ["x"], cluster="id")
    assert np.allclose(b.detail["se"], a.detail["se"] * np.sqrt(500 / 499), rtol=1e-10)


def test_cross_fitting_uses_the_given_folds():
    from sklearn.linear_model import LinearRegression, LogisticRegression

    df = _two(300, 8)
    k = dict(outcome_learner=LinearRegression(), treat_learner=LogisticRegression())
    f = np.arange(300) % 3
    a = sp.mediate_mr(df, "y", "d", "m1", ["x"], fold_indices=f, **k)
    b = sp.mediate_mr(df, "y", "d", "m1", ["x"], fold_indices=2 - f, **k)
    assert a.model_info["n_folds"] == 3
    # relabelling the folds leaves the split, hence every fold's training set;
    # only the inner split of the nested response is drawn anew
    assert np.allclose(a.detail["estimate"], b.detail["estimate"], atol=0.02)


@pytest.mark.parametrize(
    "fn, kw, match",
    [
        ("mediate_mr", dict(density="other"), "density must be one of"),
        ("mediate_mr", dict(outcome_model="logit"), "0/1 outcome"),
        ("mediate_mr", dict(effect="interventional"), "go together"),
        ("mediate_mr", dict(propensity_bounds=(0.9, 0.1)), "propensity_bounds"),
        ("mediate_mr", dict(density="mediator"), "one 0/1"),
        ("mediate_mr", dict(treat_by_covariates=["zz"]), "main effects"),
        ("mediate_ipw", dict(censor=(1, 99)), "0 <= low < high <= 1"),
        ("mediate_linear", dict(effect="nope"), "effect must be one of"),
        ("mediate_shift", dict(delta=0), "positive"),
    ],
)
def test_bad_options_are_refused(fn, kw, match):
    with pytest.raises(MethodIncompatibility, match=match):
        getattr(sp, fn)(_two(100), "y", "d", ["m1", "m2"], ["x"], **kw)


def test_bad_data_are_refused():
    df = _two(200)
    for f in (sp.mediate_mr, sp.mediate_ipw, sp.mediate_shift):
        with pytest.raises(StatsPAIError):
            f(df.assign(d=1), "y", "d", "m1", ["x"])
        with pytest.raises(StatsPAIError):
            f(df.assign(d=df["m1"]), "y", "d", "m1", ["x"])
    df["x2"] = 0.1 * df["x"]
    for f in (sp.mediate_mr, sp.mediate_ipw, sp.mediate_shift):
        with pytest.raises(MethodIncompatibility, match="rank deficient"):
            f(df, "y", "d", "m1", ["x", "x2"])
    with pytest.raises(StatsPAIError):  # the covariate separates the arms
        sp.mediate_mr(df.assign(x=df["d"] * 2.0 + 1), "y", "d", "m1", ["x"])
    assert issubclass(IdentificationFailure, StatsPAIError)


def test_classifier_outcome_learner_needs_a_nested_regressor():
    from sklearn.linear_model import LinearRegression, LogisticRegression

    df = _two(400)
    df["yb"] = (df["y"] > 0).astype(int)
    with pytest.raises(MethodIncompatibility, match="nested_learner"):
        sp.mediate_mr(df, "yb", "d", "m1", ["x"], outcome_learner=LogisticRegression())
    r = sp.mediate_mr(
        df,
        "yb",
        "d",
        "m1",
        ["x"],
        outcome_learner=LogisticRegression(),
        nested_learner=LinearRegression(),
        n_folds=2,
    )
    ref = sp.mediate_mr(df, "yb", "d", "m1", ["x"], outcome_model="logit")
    a, b = r.detail.set_index("effect"), ref.detail.set_index("effect")
    assert abs(a.loc["TE", "estimate"] - b.loc["TE", "estimate"]) < b.loc["TE", "se"]
