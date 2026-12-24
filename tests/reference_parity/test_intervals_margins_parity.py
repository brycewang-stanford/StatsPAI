"""p-values and 95% / 90% limits of ``sp.margins`` by the model it follows.

``_fixtures/_generate_intervals_margins.do`` prints Stata's ``margins`` table
after each model. The rule it shows: t with the model's residual degrees of
freedom after ``regress`` (also for ``eydx()`` and for contrasts of margins),
t with the design degrees of freedom after ``svy:``, the normal after the
likelihood models. ``tobit`` is the special case: t(N - K) for the linear
prediction and the normal for ``e()``, ``ystar()`` and ``pr()``.
"""

from __future__ import annotations

import importlib.util
import re
import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp

from ._intervals import FIXTURES, compare, load

STATA = load("intervals_margins_Stata.csv")


def _quiet(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*args, **kwargs)


@pytest.fixture(scope="module")
def ldv():
    path = FIXTURES.parents[1] / "fixtures" / "ldv_margins" / "_data.py"
    spec = importlib.util.spec_from_file_location("_ldv_data", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.make_ldv_frame()


@pytest.fixture(scope="module")
def b6():
    return pd.read_csv(FIXTURES / "b6_margins_data.csv")


def _check(fit, data, spec, slope="dydx", categories=None, **kw):
    column = {"dydx": "dy/dx", "eydx": "ey/dx"}[slope]
    t95, t90 = (
        _quiet(sp.margins, fit, data, slope=slope, alpha=a, **kw) for a in (0.05, 0.10)
    )
    n = 0
    for name, row in STATA[spec].items():
        term, _, outcome = name.partition(":")
        mask = t95["variable"] == term
        if outcome:
            level = categories[int(re.match(r"\d+", outcome).group()) - 1]
            mask &= t95["outcome"] == level
        assert mask.sum() == 1, (name, t95)
        a, b = t95[mask].iloc[0], t90[mask].iloc[0]
        got = {
            "b": a[column],
            "se": a["se"],
            "p": a["pvalue"],
            "lo95": a["ci_lower"],
            "hi95": a["ci_upper"],
            "lo90": b["ci_lower"],
            "hi90": b["ci_upper"],
        }
        n += compare(got, row, f"{spec}[{name}]")
    assert n >= 14


@pytest.mark.parametrize(
    "model, spec, categories, kw",
    [
        ("mlogit", "mlogit", [0, 1, 2], {}),
        ("mlogit", "mlogit_mem", [0, 1, 2], {"method": "mem"}),
        ("ologit", "ologit", [0, 1, 2, 3], {}),
        ("oprobit", "oprobit", [0, 1, 2, 3], {}),
    ],
)
def test_margins_after_choice_models(ldv, model, spec, categories, kw):
    y = "ym" if model == "mlogit" else "yo"
    fit = _quiet(getattr(sp, model), f"{y} ~ x1 + x2 + C(g)", data=ldv)
    _check(fit, ldv, spec, categories=categories, **kw)


@pytest.mark.parametrize(
    "spec, kw",
    [
        ("tobit_e", {"predict": "e(0,.)"}),
        ("tobit_ystar", {"predict": "ystar(0,.)"}),
        ("tobit_pr", {"predict": "pr(0,.)"}),
        ("tobit_xb", {}),
    ],
)
def test_margins_after_tobit(ldv, spec, kw):
    """``crit_dist='t'`` puts the coefficients, hence the linear prediction,
    on Stata's t(N - K); the nonlinear predictions stay normal."""
    fit = _quiet(sp.tobit, ldv, formula="yt ~ x1 + x2 + C(g)", ll=0, crit_dist="t")
    _check(fit, ldv, spec, **kw)


def test_lincom_after_tobit_keeps_the_table_distribution(ldv):
    fit = _quiet(sp.tobit, ldv, formula="yt ~ x1 + x2 + C(g)", ll=0, crit_dist="t")
    row = STATA["tobit_xb"]["x1"]
    got = sp.lincom(fit, "x1")
    ref = [row["b"], row["se"], row["lo95"], row["hi95"]]
    have = [got["estimate"], got["se"], *got["ci"]]
    np.testing.assert_allclose(have, ref, rtol=2e-6)


def test_margins_after_robust_tobit(ldv):
    fit = _quiet(sp.tobit, ldv, formula="yt ~ x1 + x2 + C(g)", ll=0, vce="robust")
    _check(fit, ldv, "tobit_robust_e", predict="e(0,.)")


def test_margins_after_selection_and_iv_probit(ldv):
    x = ["x1", "x2", "g2", "g3"]
    kw = dict(select="s", z=["z", "x1"])
    heck = _quiet(sp.heckman, ldv, y="yh", x=x, method="ml", **kw)
    _check(heck, ldv, "heckman_xb")
    _check(heck, ldv, "heckman_ycond", predict="ycond")
    _check(_quiet(sp.heckprobit, ldv, y="ybh", x=x, **kw), ldv, "heckprobit")
    ivp = _quiet(
        sp.ivprobit, ldv, y="yb", x=["x1", "g2", "g3"], endog="xe", instruments=["z"]
    )
    _check(ivp, ldv, "ivprobit")


def test_margins_elasticities(b6):
    rhs = "x + C(h) + x:C(h) + C(g)"
    logit = _quiet(sp.logit, f"yb ~ {rhs}", data=b6, robust="robust")
    _check(logit, b6, "logit_eydx", slope="eydx")
    ols = sp.regress(f"ypos ~ {rhs}", data=b6, robust="hc1")
    _check(ols, b6, "ols_eydx", slope="eydx", variables=["h", "g"])
    at = {"x": 30, "h": 1, "g": 3}
    _check(ols, b6, "ols_eydx_at", slope="eydx", variables=["x", "h", "g"], at=at)


@pytest.mark.parametrize(
    "family, y, spec", [("binomial", "yb", "svylogit"), ("poisson", "yc", "svypois")]
)
def test_margins_after_survey_models(b6, family, y, spec):
    design = sp.svydesign(b6, weights="pw", strata="st", cluster="psu", nest=True)
    fit = _quiet(sp.svyglm, f"{y} ~ x * C(h) + C(g)", design, family=family)
    _check(fit, b6, spec)


def _table_rows(t95, t90, estimate, spec, labels):
    """Rows of a margins-type table, in order, against ``spec`` of Stata."""
    ref = list(STATA[spec].items())
    assert len(ref) == len(t95) == labels
    for i, (name, want) in enumerate(ref):
        a, b = t95.iloc[i], t90.iloc[i]
        got = {
            "b": a[estimate],
            "se": a["se"],
            "lo95": a["ci_lower"],
            "hi95": a["ci_upper"],
            "lo90": b["ci_lower"],
            "hi90": b["ci_upper"],
        }
        for key in ("pvalue_adj", "pvalue"):
            if key in t95:
                got["p"] = a[key]
                break
        compare(got, want, f"{spec}[{name}]")


@pytest.mark.parametrize(
    "spec,call",
    [
        ("iv_at", lambda f, d, **k: sp.margins_at(f, d, {"x1": [0, 1, 2]}, **k)),
        (
            "iv_at_r",
            lambda f, d, **k: sp.margins_at(
                f, d, {"x1": [0, 1, 2]}, contrast="first", **k
            ),
        ),
        ("iv_r", lambda f, d, **k: sp.contrast(f, d, "g", method="r", **k)),
        ("iv_p", lambda f, d, **k: sp.contrast(f, d, "p.g", **k)),
        ("iv_pw", lambda f, d, **k: sp.pwcompare(f, d, "g", **k)),
        (
            "iv_pw_bonf",
            lambda f, d, **k: sp.pwcompare(f, d, "g", adjust="bonferroni", **k),
        ),
    ],
)
def test_normal_margins_after_ivregress_small(spec, call):
    """The coefficient table is t(G - 1), Stata's ``margins`` family normal:
    ``crit_dist='normal'``. The default keeps the t of the fit."""
    d = pd.read_csv(FIXTURES / "scope_post.csv")
    fit = _quiet(sp.iv, "yiv ~ x1 + x2 + C(g) + (xe ~ z1 + z2)", d, vce="cluster cl")
    t95, t90 = (_quiet(call, fit, d, crit_dist="normal", alpha=a) for a in (0.05, 0.1))
    estimate = next(c for c in ("margin", "contrast", "diff") if c in t95)
    _table_rows(t95, t90, estimate, spec, len(t95))
    default = _quiet(call, fit, d)
    np.testing.assert_array_equal(default["se"], t95["se"])
    assert (default["ci_upper"] > t95["ci_upper"]).all()
    with pytest.raises(sp.MethodIncompatibility, match="crit_dist"):
        _quiet(call, fit, d, crit_dist="t")
