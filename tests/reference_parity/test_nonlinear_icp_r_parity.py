"""``sp.nonlinear_icp`` against R ``nonlinearICP`` on the same bytes.

Both fit an additive model with thin plate splines and generalized
cross-validation to the pooled data for every subset of the predictors, then
compare the residuals of each environment with the rest. The reference is the
authors' package (``nonlinearICP`` / ``CondIndTests``, which call ``mgcv``);
``_fixtures/_generate_nonlinear_icp_R.R`` says what each number is.

* Kolmogorov-Smirnov test: the p-value depends on the order of the residuals
  only, so it equals ``ks.test(exact = TRUE)`` on the ``mgcv`` residuals.
  The package reports the asymptotic p-value of the same comparisons, hence
  accepted sets are compared with ``nonlinearICP()`` and p-values with R's
  exact ones.
* Wilcoxon / Levene test, the package's default: the p-value is the
  package's own. Levene's statistic moves with the smoothing parameters,
  and mgcv's default Newton stops short of the minimum of a flat GCV score,
  so against the package as shipped it agrees to 2e-4 relative. With mgcv run
  to convergence (``_generate_nonlinear_icp_tight_R.R``) it agrees to 1e-6.
* One subset of design 2 has two minima of the GCV score. Ours is the lower.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.causal_discovery._icp_nonlinear import ResidualTester

_FIX = Path(__file__).parent / "_fixtures"
REF = json.loads((_FIX / "nonlinear_icp_R.json").read_text(encoding="utf-8"))
TIGHT = json.loads((_FIX / "nonlinear_icp_tight_R.json").read_text(encoding="utf-8"))
DATA = pd.read_csv(_FIX / "nonlinear_icp_data.csv")
XS = ["x1", "x2", "x3"]
ALPHA = 0.05
#: (design, subset) where mgcv stops at the higher of two GCV minima
OTHER_MINIMUM = {(2, ("x2", "x3"))}


def _case(k):
    s = DATA[DATA["case"] == k]
    return s[XS], s["y"].to_numpy(), s["env"].to_numpy()


def _sets(listed):
    return {frozenset(s) for s in listed}


def _tester(k, regression, test):
    return ResidualTester(*_case(k), regression, test, 10)


def test_fixture():
    assert REF["nonlinearICP"] == "0.1.2.1" and REF["CondIndTests"] == "0.1.5"
    assert [c["n_env"] for c in REF["cases"]] == [2, 3, 2, 3]
    assert all(len(c["subsets"]) == 8 for c in REF["cases"])


@pytest.mark.parametrize("case", REF["cases"], ids=lambda c: f"design{c['case']}")
def test_ks_pvalues_equal_r_for_both_regressions(case):
    for regression in ("gam", "linear"):
        tester = _tester(case["case"], regression, "ks")
        for sub in case["subsets"]:
            if regression not in sub:
                continue  # the empty set has no smooth
            p, _ = tester.pvalue(sub["subset"])
            assert p == pytest.approx(
                sub[regression]["p_ks_exact"], rel=1e-6, abs=1e-300
            )


@pytest.mark.parametrize("case", REF["cases"], ids=lambda c: f"design{c['case']}")
def test_levene_wilcoxon_pvalues_equal_the_package(case):
    gam = _tester(case["case"], "gam", "levene_wilcoxon")
    linear = _tester(case["case"], "linear", "levene_wilcoxon")
    for sub in case["subsets"]:
        names = sub["subset"]
        p, _ = linear.pvalue(names)
        assert p == pytest.approx(
            sub["linear"]["p_levene_wilcoxon"], rel=1e-6, abs=1e-300
        )
        if "gam" in sub and (case["case"], tuple(names)) not in OTHER_MINIMUM:
            p, _ = gam.pvalue(names)
            assert p == pytest.approx(
                sub["gam"]["p_levene_wilcoxon"], rel=3e-4, abs=1e-300
            )


@pytest.mark.parametrize("case", REF["cases"], ids=lambda c: f"design{c['case']}")
def test_accepted_sets_are_those_of_nonlinear_icp(case):
    X, y, env = _case(case["case"])
    for kw, key in (
        (dict(), "accepted_ks"),
        (dict(test="levene_wilcoxon"), "accepted_levene_wilcoxon"),
        (dict(regression="linear"), "accepted_linear_ks"),
    ):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", sp.AssumptionWarning)  # gam_k note
            res = sp.nonlinear_icp(X, y, env, alpha=ALPHA, **kw)
        want = _sets(case[key])
        assert _sets(res.accepted_subsets) == want
        assert res.parents == set.intersection(*(set(s) for s in want))


@pytest.mark.parametrize("case", REF["cases"], ids=lambda c: f"design{c['case']}")
def test_the_gcv_score_is_never_worse_than_mgcvs(case):
    tester = _tester(case["case"], "gam", "ks")
    for sub in case["subsets"][1:]:
        fit = sp.gam(
            "y ~ " + " + ".join(f's({v}, bs="tp")' for v in sub["subset"]),
            DATA[DATA["case"] == case["case"]].reset_index(drop=True),
            method="gcv",
        )
        assert fit.gcv <= sub["gam"]["gcv"] * (1 + 1e-7)
        resid = tester._residuals([XS.index(v) for v in sub["subset"]])
        if (case["case"], tuple(sub["subset"])) in OTHER_MINIMUM:
            assert fit.gcv < sub["gam"]["gcv"] * (1 - 1e-3)
        else:
            assert resid @ resid == pytest.approx(sub["gam"]["rss"], rel=1e-5)


@pytest.mark.parametrize("case", TIGHT["cases"], ids=lambda c: f"design{c['case']}")
def test_levene_wilcoxon_pvalues_equal_the_package_on_converged_fits(case):
    """``mgcv`` at conv.tol = 1e-13 and, for the subset with two minima, at the
    lowest value of its own criterion: GCV, residual sum of squares, p-value."""
    tester = _tester(case["case"], "gam", "levene_wilcoxon")
    for sub in case["subsets"]:
        ref = sub.get("global", sub)
        assert ref["gcv"] <= sub["gcv"]
        resid = tester._residuals([XS.index(v) for v in sub["subset"]])
        assert resid @ resid == pytest.approx(ref["rss"], rel=1e-6)
        p, _ = tester.pvalue(sub["subset"])
        assert p == pytest.approx(ref["p_levene_wilcoxon"], rel=1e-6, abs=1e-300)


def test_a_predictor_with_few_values_enters_as_a_factor():
    tester = _tester(4, "gam", "ks")
    for sub in REF["few_values"]:
        resid = tester._residuals([XS.index(v) for v in sub["subset"]])
        assert resid @ resid == pytest.approx(sub["rss"], rel=1e-5)
        p, _ = tester.pvalue(sub["subset"])
        assert p == pytest.approx(sub["p_ks_exact"], rel=1e-6)


def _parabola(seed, n=600):
    """X1 -> Y -> X2 with Y = X1**2 + noise; the spread of X1 doubles."""
    rng = np.random.default_rng(seed)
    env = np.repeat([0, 1], n // 2)
    x1 = (1 + env) * rng.normal(size=n)
    y = x1**2 + rng.normal(size=n)
    return pd.DataFrame({"X1": x1, "X2": y + rng.normal(size=n)}), y, env


def test_the_true_parent_survives_at_the_stated_level_and_the_child_does_not():
    """Known graph. {X1} is the parent set, so it is rejected with
    probability alpha by a fit that contains the parabola, and always by a
    straight line."""
    reps = 40
    kept = {"gam": 0, "linear": 0}
    for seed in range(reps):
        X, y, env = _parabola(seed)
        for regression in kept:
            p, _ = ResidualTester(X, y, env, regression, "ks", 10).pvalue(["X1"])
            kept[regression] += p >= ALPHA
    assert kept["linear"] == 0
    # 40 draws at level 0.05: 8 or more rejections have probability 2e-4
    assert kept["gam"] > reps - 8


def test_a_straight_line_names_the_child_as_the_parent():
    X, y, env = _parabola(0)
    assert sp.nonlinear_icp(X, y, env).parents == {"X1"}
    assert sp.nonlinear_icp(X, y, env, regression="linear").parents == {"X2"}


def test_options_and_missing_values_are_refused():
    X, y, env = _parabola(0, n=100)
    refuse = sp.exceptions.MethodIncompatibility
    with pytest.raises(refuse, match="test='ks' is not available"):
        sp.icp(X, y, env, test="ks")
    with pytest.raises(refuse, match="regression='gam' is not available"):
        sp.icp(X, y, env, regression="gam")
    with pytest.raises(refuse, match="test='anova' is not available"):
        sp.nonlinear_icp(X, y, env, test="anova")
    with pytest.raises(refuse, match="missing or infinite values in X1"):
        sp.nonlinear_icp(X.assign(X1=X["X1"].where(X["X1"] > -2)), y, env)
    with pytest.raises(refuse, match="too small for a spline"):
        sp.nonlinear_icp(X, y, env, gam_k=3)
