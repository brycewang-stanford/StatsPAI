"""Generalized gamma regression and extended estimating equations against
Stata.

``sp.gengam`` against Stata 18 ``streg, distribution(ggamma) time`` with its
``margins``, and ``sp.pglm`` against the Stata Journal program ``pglm`` (SJ
5-4, st0092) and against Stata 18 ``gmm`` on the same estimating equations,
all on ``costs.csv``. Regenerate with
``_fixtures/_generate_costs_Stata.do``.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
REF = json.loads((FIX / "costs_Stata.json").read_text(encoding="utf-8"))

# our names under Stata's
GG = {
    "_t:x1": "x1",
    "_t:x2": "x2",
    "_t:1.x2": "C(x2)[T.1]",
    "_t:_cons": "_cons",
    "lnsigma:x1": "log(sigma):x1",
    "lnsigma:_cons": "log(sigma):_cons",
    "/lnsigma": "log(sigma):_cons",
    "kappa:1.x2": "kappa:C(x2)[T.1]",
    "kappa:_cons": "kappa:_cons",
    "/kappa": "kappa:_cons",
}
SJ = {
    "x1": "x1",
    "x2": "x2",
    "_cons": "_cons",
    "lambda": "/lambda",
    "theta1": "/theta1",
    "theta2": "/theta2",
}
GMM = {
    "lam": "/lambda",
    "b1": "x1",
    "b2": "x2",
    "b0": "_cons",
    "t1": "/theta1",
    "t2": "/theta2",
}


@pytest.fixture(scope="module")
def costs():
    return pd.read_csv(FIX / "costs.csv")


def _table(block, rows=0):
    return dict(zip(block["names"], block["values"][rows]))


def _compare(fit, ref, rename, tol_b, tol_se):
    """Estimates in units of the standard error; standard errors relative."""
    b, V = _table(ref["b"]), _table(ref["V"])
    seen = 0
    for theirs, value in b.items():
        if "0b." in theirs:
            continue
        ours = rename(theirs)
        se = np.sqrt(V[theirs])
        if se == 0:  # a fixed parameter
            assert fit.params[ours] == value and fit.std_errors[ours] == 0
            continue
        assert abs(fit.params[ours] - value) <= tol_b * se, (ours, value)
        assert abs(fit.std_errors[ours] / se - 1) <= tol_se, (ours, se)
        seen += 1
    assert seen == int((fit.std_errors > 0).sum())


@pytest.mark.parametrize(
    "case, formula, options",
    [
        ("gg", "spend ~ x1 + x2", {}),
        ("gg_scale", "spend ~ x1 + x2", {"scale": "x1"}),
        (
            "gg_shape",
            "spend ~ x1 + C(x2)",
            {"scale": "x1", "shape": "C(x2)", "vce": "robust"},
        ),
        ("gg_cluster", "spend ~ x1 + x2", {"scale": "x1", "cluster": "grp"}),
        (
            "gg_pw",
            "spend ~ x1 + x2",
            {"scale": "x1", "weights": "w", "weights_as": "sampling"},
        ),
    ],
)
def test_gengam_matches_streg(costs, case, formula, options):
    ref = REF[case]
    fit = sp.gengam(formula, costs, **options)
    # both maximise to rounding; the Hessian of the two is accurate to ~1e-8
    _compare(fit, ref, GG.__getitem__, 1e-6, 1e-6)
    assert fit.loglik == pytest.approx(ref["ll"], rel=1e-11)
    for kind in ("mean", "median"):
        if kind in ref:
            got = fit.predict(costs.head(6), type=kind)
            np.testing.assert_allclose(got, ref[kind], rtol=1e-7)
    if "me" in ref:
        terms = {"x1": "x1", "x2": "x2", "1.x2": "x2=1"}
        table = fit.margins("*").set_index("term")
        b, V = _table(ref["me"]), _table(ref["me"], 1)
        for theirs, ours in terms.items():
            if theirs in b:
                assert table.loc[ours, "estimate"] == pytest.approx(b[theirs], rel=1e-7)
                assert table.loc[ours, "std_error"] == pytest.approx(
                    np.sqrt(V[theirs]), rel=1e-6
                )
    if "me_median" in ref:
        row = fit.margins("x1", predict="median").iloc[0]
        assert row["estimate"] == pytest.approx(ref["me_median"]["values"][0][0], 1e-7)
        assert row["std_error"] == pytest.approx(
            np.sqrt(ref["me_median"]["values"][1][0]), rel=1e-6
        )


def test_gengam_shape_tests_match_stata(costs):
    fit = sp.gengam("spend ~ x1 + x2", costs)
    t = fit.model_info["special_cases"].set_index("distribution")["chi2"]
    assert t["weibull"] == pytest.approx(REF["gg"]["weibull"], rel=1e-6)
    assert t["gamma"] == pytest.approx(REF["gg"]["gamma"], rel=1e-6)


@pytest.mark.parametrize(
    "case, formula, options",
    [
        ("sj_power", "cost ~ x1 + x2", {}),
        ("sj_cluster", "cost ~ x1 + x2", {"cluster": "grp"}),
        ("sj_gamma", "cost ~ x1 + x2", {"power": 2}),
        ("sj_quadratic", "visits ~ x1 + x2", {"variance": "quadratic"}),
    ],
)
def test_pglm_matches_the_stata_journal_program(costs, case, formula, options):
    fit = sp.pglm(formula, costs, vce="expected", **options)

    def name(theirs):
        eq, _, term = theirs.partition(":")
        return SJ[eq] if eq in SJ else SJ[term]

    # pglm stops moving at about 5e-7 relative change in the estimates
    _compare(fit, REF[case], name, 1e-6, 1e-6)


def test_pglm_predictions_match_the_stata_journal_program(costs):
    ref = REF["sj_power"]
    fit = sp.pglm("cost ~ x1 + x2", costs, vce="expected")
    mu = fit.predict(costs.head(6), se=True)
    np.testing.assert_allclose(mu["mean"], ref["mu1"], rtol=1e-6)
    # pglmpredict's standard error of the mean has only the contribution of
    # lambda: the coefficients enter through predict(), which it holds fixed.
    # Ours with the other parameters' variances removed is the same number.
    keep = fit.vcov.copy()
    others = [c for c in keep.index if c != "/lambda"]
    keep.loc[others, :] = 0.0
    keep.loc[:, others] = 0.0
    fit.vcov = keep
    alone = fit.predict(costs.head(6), se=True)["std_error"]
    np.testing.assert_allclose(alone, ref["smu1"], rtol=1e-6)
    # the incremental effect of x2 and the marginal effect of x1
    both = sp.pglm("cost ~ x1 + C(x2)", costs).margins("*").set_index("term")
    assert both.loc["x2=1", "estimate"] == pytest.approx(ref["mean_ie1"], rel=1e-6)
    assert both.loc["x1", "estimate"] == pytest.approx(ref["mean_me1"], rel=1e-6)


@pytest.mark.parametrize(
    "case, options, factor",
    [
        ("gmm_robust", {}, 1.0),
        # gmm clusters without the factor G / (G - 1), G = 50
        ("gmm_cluster", {"cluster": "grp"}, np.sqrt(50 / 49)),
        ("gmm_pw", {"weights": "w"}, 1.0),
    ],
)
def test_pglm_matches_gmm(costs, case, options, factor):
    fit = sp.pglm("cost ~ x1 + x2", costs, **options)
    fit.std_errors = fit.std_errors / factor
    # gmm takes the derivatives of the moments numerically: off by up to
    # 3.4e-6, see test_gmm_standard_errors_carry_its_numerical_derivatives
    _compare(fit, REF[case], lambda s: GMM[s.split(":")[0]], 1e-6, 5e-6)


@pytest.mark.parametrize("case", ["gmm_robust", "gmm_cluster", "gmm_pw"])
def test_gmm_standard_errors_carry_its_numerical_derivatives(costs, case):
    """The sandwich of the moments, written out as in the do-file and
    differentiated by Richardson extrapolation at gmm's own estimates, is our
    standard error and not gmm's."""
    d = costs
    w = d["w"].to_numpy() if case == "gmm_pw" else np.ones(len(d))
    Z = np.column_stack([d.x1, d.x2, np.ones(len(d))])

    def moments(t):
        b, lam, t1, t2 = t[:3], t[3], t[4], t[5]
        eta = Z @ b
        g = 1 + lam * eta
        m = g ** (1 / lam)
        v = t1 * m**t2
        r = d.cost.to_numpy() - m
        d_lam = m * (eta / (lam * g) - np.log(g) / lam**2)
        e = (r**2 - v) / v**2
        cols = [Z * (r / v * m / g)[:, None], r / v * d_lam, e * v / t1]
        return np.column_stack(cols + [e * v * np.log(m)]) * w[:, None]

    order = ["b1", "b2", "b0", "lam", "t1", "t2"]
    ref = REF[case]
    b = {k.split(":")[0]: v for k, v in _table(ref["b"]).items()}
    V = {k.split(":")[0]: v for k, v in _table(ref["V"]).items()}
    t = np.array([b[k] for k in order])
    J = []
    for h in 1e-3 * np.diag(np.abs(t)):
        wide, half = (
            (moments(t + e) - moments(t - e)).sum(axis=0) / (2 * e.sum())
            for e in (h, h / 2)
        )
        J.append((4 * half - wide) / 3)
    A, M = np.linalg.inv(np.array(J).T), moments(t)
    options, scale = {}, 1.0
    if case == "gmm_pw":
        options = {"weights": "w"}
    elif case == "gmm_cluster":
        M = pd.DataFrame(M).groupby(d["grp"].to_numpy()).sum().to_numpy()
        options, scale = {"cluster": "grp"}, np.sqrt(len(M) / (len(M) - 1))
    se = np.sqrt(np.diag(A @ (M.T @ M) @ A.T))
    ours = sp.pglm("cost ~ x1 + x2", d, **options).std_errors / scale
    ours = ours[[GMM[k] for k in order]].to_numpy()
    np.testing.assert_allclose(ours, se, rtol=1e-7)
    theirs = np.sqrt([V[k] for k in order])
    assert np.abs(theirs / se - 1).max() > 2e-6


def test_pglm_margins_match_gmm(costs):
    table = sp.pglm("cost ~ x1 + x2", costs).margins("*").set_index("term")
    for v in ("x1", "x2"):
        b, V = (row[0] for row in REF["gmm_robust"][f"me_{v}"]["values"])
        assert table.loc[v, "estimate"] == pytest.approx(b, rel=1e-7)
        assert table.loc[v, "std_error"] == pytest.approx(np.sqrt(V), rel=1e-6)
