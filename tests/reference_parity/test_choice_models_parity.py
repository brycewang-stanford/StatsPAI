"""Heteroskedastic logit, mixed-logit distributions and score tests against R.

References (``_fixtures/_generate_b7_choice_R.R``, R 4.5.2): mlogit 2.0.0,
gmnl 1.1.4, apollo 0.3.9. The simulated likelihoods are compared on the same
Halton points, so they are the same function on both sides.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.regression._mixed_draws import _halton_draws
from statspai.regression._mixed_likelihood import simulated_scores

from ._exact_derivs import hessian

FIX = Path(__file__).parent / "_fixtures"


def _read(name):
    out = {}
    for line in (FIX / name).read_text(encoding="utf-8").splitlines():
        key, value = line.split(" ", 1)
        if not key.startswith("version."):
            out[key] = float(value)
    return out


R = _read("b7_choice_r.txt")


def _vec(tag, k):
    return np.array([R[f"{tag}{i}"] for i in range(1, k + 1)])


@pytest.fixture(scope="module")
def choice():
    d = pd.read_csv(FIX / "b7_choice.csv")
    for lev in "bcd":
        d[f"inc_{lev}"] = d.income * (d.alt == lev)
    return d


@pytest.fixture(scope="module")
def mixed():
    d = pd.read_csv(FIX / "b7_mixed.csv")
    d["b3"] = 3 * d.b
    d["third"] = (d.alt == 3).astype(float)
    return d


@pytest.fixture(scope="module")
def clogit(choice):
    return sp.clogit(
        "choice ~ price + time", choice, group="case", alt="alt", case_vars=["income"]
    )


# ------------------------------------------------------- heteroskedastic logit
def test_hevlogit_matches_mlogit_heterosc(choice):
    fit = sp.hevlogit(
        "choice ~ price + time",
        choice,
        group="case",
        alt="alt",
        case_vars=["income"],
        n_points=40,
        vce="opg",
    )
    order = [
        "b:Intercept", "c:Intercept", "d:Intercept", "price", "time",
        "b:income", "c:income", "d:income", "scale:b", "scale:c", "scale:d",
    ]  # fmt: skip
    # mlogit's BFGS stops with a scaled gradient of 5e-13
    np.testing.assert_allclose(fit.params[order], _vec("hev.b", 11), rtol=1e-6)
    np.testing.assert_allclose(fit.model_info["ll"], R["hev.ll"], rtol=1e-12)
    # vcov() of mlogit(heterosc = TRUE) is the inverse outer product of the
    # scores; StatsPAI's default is the observed information
    np.testing.assert_allclose(fit.std_errors[order], _vec("hev.se", 11), rtol=1e-6)


def test_hevlogit_opg_is_refused_with_clusters(choice):
    with pytest.raises(sp.MethodIncompatibility, match="opg"):
        sp.hevlogit(
            "choice ~ price", choice, group="case", alt="alt", vce="opg", cluster="case"
        )


# --------------------------------------------------------- mixed distributions
HALTON = dict(n_draws=40, halton_burn=15, halton_shift=False, robust=False)


def _fit(data, x_fixed, x_random, dist, correlated=False, **kw):
    return sp.mixlogit(
        data, y="choice", chid="case", panel_id="pid", x_fixed=x_fixed,
        x_random=x_random, random_dist=dist, correlated=correlated,
        **{**HALTON, **kw},
    )  # fmt: skip


def _at(fit, theta):
    """StatsPAI's simulated likelihood and score at somebody else's estimate."""
    s = fit._score_state
    draws = _halton_draws(
        40, len(s["random"].names), s["design"]["n_ind"], burn=15, shift=False
    )
    ll, scores = simulated_scores(
        np.asarray(theta), s["design"], s["random"], draws, scores=True
    )[:2]
    return ll.sum(), scores.sum(axis=0)


def _check_against(fit, b, se, ll, step=1e-2):
    """The two programs maximise one function and the reference stops short.

    At its estimates it reports our log-likelihood, a score that is not zero
    and the standard errors of our Hessian there; Newton steps from there end
    at our estimates and standard errors. ``step``, in standard errors, has to
    stay on one side of the kinks of a censored coefficient."""

    def curvature(x):
        return hessian(None, x, step=step, scale=se, grad=lambda t: _at(fit, t)[1])

    def errors(x):
        return np.sqrt(np.diag(np.linalg.inv(-curvature(x))))

    value, score = _at(fit, b)
    np.testing.assert_allclose(value, ll, rtol=1e-13)
    np.testing.assert_allclose(errors(b), se, rtol=1e-8)
    top = b
    for _ in range(6):
        top = top - np.linalg.solve(curvature(top), _at(fit, top)[1])
    ours = fit.params.to_numpy()
    np.testing.assert_allclose((ours - top) / se, 0, atol=1e-6)
    np.testing.assert_allclose(fit.std_errors, errors(top), rtol=5e-8)
    assert np.abs(_at(fit, ours)[1]).max() < np.abs(score).max() / 5


@pytest.mark.parametrize(
    "tag, names, dist, correlated",
    [
        ("n", ["a", "b"], {}, False),
        ("cn", ["a", "b"], {"a": "censored_normal"}, False),
        ("sb", ["a", "b3"], {"b3": "johnson_sb"}, False),
        ("cor_cn_ln", ["a", "b"], {"a": "censored_normal", "b": "lognormal"}, True),
    ],
)
def test_mixlogit_distributions_match_gmnl(mixed, tag, names, dist, correlated):
    fit = _fit(mixed, ["c"], names, dist, correlated)
    k = 6 if correlated else 5
    b, se, ll = _vec(f"gmnl.{tag}.b", k), _vec(f"gmnl.{tag}.se", k), R[f"gmnl.{tag}.ll"]
    _check_against(fit, b, se, ll, step=1e-4 if "cn" in tag else 1e-2)
    # gmnl's BFGS stops below the maximum, up to 0.003 of a standard error off
    assert fit.model_info["log_likelihood"] >= ll - 1e-10
    assert np.abs((fit.params.to_numpy() - b) / se).max() < 3e-3
    np.testing.assert_allclose(fit.std_errors, se, rtol=1e-3)


def test_truncated_normal_matches_apollo(mixed):
    """mlogit 2.0.0 fails on rpar = 'tn', so the coefficient is written out in
    apollo: m + s Phi^-1(Phi(-m/s) + u (1 - Phi(-m/s)))."""
    fit = _fit(mixed, ["c"], ["a", "b"], {"a": "truncated_normal"})
    b = _vec("apollo.truncated.b", 5)
    ll, se = R["apollo.truncated.ll"], _vec("apollo.truncated.se", 5)
    _check_against(fit, b, se, ll)
    np.testing.assert_allclose(fit.model_info["log_likelihood"], ll, rtol=1e-11)
    np.testing.assert_allclose(fit.params, b, rtol=2e-5)
    np.testing.assert_allclose(fit.std_errors, se, rtol=2e-5)


def test_partly_correlated_mixture_matches_apollo(mixed):
    """Triangular, correlated lognormal and normal, and an error component."""
    fit = _fit(
        mixed,
        [],
        ["c", "a", "b", "third"],
        {"c": "triangular", "a": "lognormal", "third": "zero_mean_normal"},
        ["a", "b"],
    )
    assert list(fit.params.index) == [
        "mean_c", "mean_a", "mean_b", "L[0,0]", "L[1,0]", "L[1,1]", "sd_c", "sd_third",
    ]  # fmt: skip
    b = _vec("apollo.mixture.b", 8)
    ll, se = R["apollo.mixture.ll"], _vec("apollo.mixture.se", 8)
    _check_against(fit, b, se, ll)
    np.testing.assert_allclose(fit.model_info["log_likelihood"], ll, rtol=1e-11)
    np.testing.assert_allclose(fit.params, b, rtol=5e-5)
    np.testing.assert_allclose(fit.std_errors, se, rtol=5e-5)


# ---------------------------------------------------------------- score tests
#: what mlogit::scoretest(rpar = , halton = NA, R = 40) evaluates: the score at
#: 0.1 for every scale, 40 Halton points after 99, outer product over the
#: choice situations
AS_R = dict(at_sd=0.1, n_draws=40, halton_burn=99, opg_by="situation")


def test_score_tests_after_clogit_match_mlogit(choice, clogit):
    # 1e-7: the restricted fits of mlogit stop about 1e-8 short
    close = dict(rtol=1e-7)
    test = sp.score_test(clogit, heteroskedastic=True, n_points=40)
    np.testing.assert_allclose(test["statistic"], R["score.het"], **close)
    nests = {"x": ["a", "b"], "y": ["c", "d"]}
    for common in (False, True):
        test = sp.score_test(clogit, nests=nests, common_nest=common)
        ref = R["score.common_nest" if common else "score.nests"]
        np.testing.assert_allclose(test["statistic"], ref, rtol=1e-6)
    small = sp.clogit("choice ~ price", choice, group="case", alt="alt")
    test = sp.score_test(
        small, choice, add=["time", "inc_b", "inc_c", "inc_d"], information="hessian"
    )
    np.testing.assert_allclose(test["statistic"], R["score.add"], **close)
    assert test["df"] == 4


@pytest.mark.parametrize("panel", [0, 1])
@pytest.mark.parametrize("correlated", [0, 1])
def test_score_tests_for_random_coefficients_match_mlogit(choice, panel, correlated):
    fit = sp.clogit(
        "choice ~ price + time", choice, group="case", alt="alt", alt_constants=False
    )
    test = sp.score_test(
        fit,
        choice,
        random=["price", "time"],
        correlated=bool(correlated),
        id="pid" if panel else None,
        **AS_R,
    )
    ref = R[f"score.random_panel{panel}_cor{correlated}"]
    np.testing.assert_allclose(test["statistic"], ref, rtol=1e-7)


@pytest.mark.parametrize("panel", [0, 1])
def test_score_test_of_correlation_after_mixlogit_matches_mlogit(mixed, panel):
    fit = sp.mixlogit(
        mixed,
        y="choice",
        chid="case",
        panel_id="pid" if panel else None,
        x_fixed=["c"],
        x_random=["a", "b"],
        n_draws=40,
        halton_burn=99,
        halton_shift=False,
    )
    test = sp.score_test(fit, correlated=True, opg_by="situation")
    # the statistic is small and quadratic in a score of order 1e-2, so the
    # 1e-7 the two optimisers differ by shows up magnified
    np.testing.assert_allclose(
        test["statistic"], R[f"score.mixed_cor_panel{panel}"], rtol=1e-6
    )
