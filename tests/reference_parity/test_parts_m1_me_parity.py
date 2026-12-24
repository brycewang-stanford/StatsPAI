"""me* functions at their default (Laplace) and with Stata's default rule
``intmethod(mvaghermite)``, against Stata 18.

``_fixtures/parts_m1_me_Stata.csv`` from ``_generate_parts_m1_me.do`` and
``parts_m1_meoprobit_hessian_Stata.csv`` from
``_generate_parts_m1_meoprobit_hessian.do``; data
``glmm_multilevel_data.csv`` (452 rows, 30 clusters).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
OUTCOME = {
    "meprobit": "ybin",
    "mecloglog": "ybin",
    "mepoisson": "ycnt",
    "meoprobit": "yord",
    "melogit": "ybin",
    "meologit": "yord",
    "menbreg": "ynb",
    "megamma": "ygam",
}
MAIN = ["meprobit", "mecloglog", "mepoisson", "meoprobit"]


@pytest.fixture(scope="module")
def data():
    return pd.read_csv(FIX / "glmm_multilevel_data.csv")


@pytest.fixture(scope="module")
def stata():
    t = pd.read_csv(FIX / "parts_m1_me_Stata.csv", skipinitialspace=True, na_values=".")
    return {k: g.set_index("parameter") for k, g in t.groupby("fit")}


def _fit(data, command, **kw):
    return getattr(sp, command)(data, OUTCOME[command], ["x", "grp"], "cl", **kw)


def _ours(fit):
    b, se = [fit.fixed_effects[["x", "grp"]]], [fit._se_fixed[["x", "grp"]]]
    if fit.family == "ordinal":
        b, se = b + [fit.thresholds], se + [fit.thresholds_se]
    else:
        b, se = b + [fit.fixed_effects[["_cons"]]], se + [fit._se_fixed[["_cons"]]]
    b.append([fit.variance_components["var(_cons)"]])
    se.append([fit.variance_components_se["var(_cons)"]])
    return np.concatenate(b), np.concatenate(se)


def _theirs(table):
    # /lnalpha and /logs are other scales of a dispersion sp reports itself
    keep = [p for p in table.index if p not in ("ll", "/lnalpha", "/logs")]
    return table.loc[keep, "b"].to_numpy(), table.loc[keep, "se"].to_numpy()


@pytest.mark.parametrize("command", ["meprobit", "mecloglog", "mepoisson"])
def test_laplace_default_matches_stata(data, stata, command):
    ref = stata[f"{command}.laplace"]
    fit = _fit(data, command)
    assert fit.log_likelihood == pytest.approx(ref.loc["ll", "b"], rel=1e-10)
    for ours, theirs in zip(_ours(fit), _theirs(ref)):
        np.testing.assert_allclose(ours, theirs, rtol=1e-7)


@pytest.mark.parametrize(
    "key",
    [f"{c}.{r}" for c in MAIN for r in ("mv7", "mv3")]
    + ["melogit.mv7", "meologit.mv7", "menbreg.mv7", "megamma.mv7"],
)
def test_mean_variance_quadrature_matches_stata_default(data, stata, key):
    """Seven points is ``me*`` as typed; three points, where the rule itself is
    off in the third digit, shows that the nodes and the derivative with the
    nodes held fixed are Stata's."""
    command, rule = key.split(".")
    fit = _fit(data, command, nAGQ=int(rule[2:]), intmethod="mvaghermite")
    ref = stata[key]
    assert fit.log_likelihood == pytest.approx(ref.loc["ll", "b"], rel=1e-11)
    for ours, theirs in zip(_ours(fit), _theirs(ref)):
        np.testing.assert_allclose(ours, theirs, rtol=2e-7)
    assert fit._converged and "mean-variance" in fit._method


def test_meoprobit_laplace_standard_errors_are_the_curvature(data, stata):
    """Stata's Laplace ``meoprobit`` stops 1e-5 from the maximum and reports
    standard errors 0.1-0.3% off ours. The likelihood is the same function:
    ours equals ``e(ll)`` at Stata's estimates and at the 84 points around
    them where Stata was asked for it. The second differences of Stata's own
    ``e(ll)`` give our standard errors, not the ones Stata prints."""
    from statspai.multilevel import _ordinal as od

    t = pd.read_csv(FIX / "parts_m1_meoprobit_hessian_Stata.csv", skipinitialspace=True)
    centre, grid, h = t.iloc[0], t.iloc[1:], 0.004
    b0 = stata["meoprobit.laplace"]["b"].to_numpy()[1:]
    d = data.sort_values("cl", kind="stable")
    codes, gidx = d["yord"].to_numpy(int), pd.factorize(d["cl"])[0]
    codes = codes - codes.min() + 1
    X, J = d[["x", "grp"]].to_numpy(float), gidx.max() + 1

    def loglik(b):
        cuts, var = b[2:5], b[5]
        delta = np.concatenate([cuts[:1], np.log(np.diff(cuts))])
        cov = od._initial_theta(1, "unstructured", s2_init=var)
        assert od._unpack_G(cov, 1, "unstructured")[0, 0] == pytest.approx(var)
        theta = np.concatenate([b[:2], delta, cov])
        token = od._ORD_LINK.set("probit")
        try:
            return -od._ordinal_nll_ri(
                theta,
                X,
                codes,
                np.zeros(len(d)),
                gidx,
                J,
                2,
                4,
                "unstructured",
                np.zeros(J),
                1,
                None,
                None,
            )
        finally:
            od._ORD_LINK.reset(token)

    assert loglik(b0) == pytest.approx(centre["ll_pp"], rel=1e-11)
    H, V = np.zeros((6, 6)), np.zeros((6, 6))
    for _, r in grid.iterrows():
        i, j = int(r["i"]) - 1, int(r["j"]) - 1
        for col, (a, c) in {
            "ll_pp": (1, 1),
            "ll_pm": (1, -1),
            "ll_mp": (-1, 1),
            "ll_mm": (-1, -1),
        }.items():
            b = b0.copy()
            b[i] += a * h
            b[j] += c * h
            assert loglik(b) == pytest.approx(r[col], rel=5e-11)
        second = (r["ll_pp"] - r["ll_pm"] - r["ll_mp"] + r["ll_mm"]) / (4 * h * h)
        H[i, j] = H[j, i] = -second
        V[i, j] = V[j, i] = r["V"]
    fit = _fit(data, "meoprobit")
    b, se = _ours(fit)
    curvature = np.sqrt(np.diag(np.linalg.inv(H)))
    printed = np.sqrt(np.diag(V))
    ours_off = np.abs(se / curvature - 1).max()
    stata_off = np.abs(printed / curvature - 1).max()
    assert ours_off < 5e-4 < 2.5e-3 < stata_off
    np.testing.assert_allclose(se[:5], curvature[:5], rtol=2e-5)
    np.testing.assert_allclose(b, b0, rtol=1.5e-5)
    assert fit.log_likelihood >= centre["ll_pp"]


def test_what_the_mean_variance_rule_refuses(data):
    kw = {"nAGQ": 7, "intmethod": "mvaghermite"}
    with pytest.raises(sp.MethodIncompatibility, match="one random"):
        sp.meprobit(data, "ybin", ["x"], "cl", x_random=["x"], **kw)
    with pytest.raises(sp.MethodIncompatibility, match="one random"):
        sp.melogit(data, "ybin", ["x"], ["cl", "sub"], **kw)
    with pytest.raises(sp.MethodIncompatibility, match="one random"):
        sp.meoprobit(data, "yord", ["x"], "cl", vce="robust", **kw)
    with pytest.raises(sp.MethodIncompatibility, match="intmethod must be"):
        sp.meologit(data, "yord", ["x"], "cl", nAGQ=7, intmethod="ghermite")
    one = sp.melogit(data, "ybin", ["x"], "cl", nAGQ=1, intmethod="mvaghermite")
    assert one._method == "laplace"
