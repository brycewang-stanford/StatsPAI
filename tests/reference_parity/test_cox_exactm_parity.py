"""``sp.cox(ties="exactm")``, the exact marginal likelihood, vs Stata.

Reference: ``_fixtures/cox_exactm_Stata.csv`` from
``_generate_cox_exactm_Stata.do`` (Stata 18 MP, ``stcox, exactm``) on the
committed ``gaps_surv.csv``. R has none: ``?coxph`` says that the exact
marginal likelihood is not implemented there, and its ``ties = "exact"`` is the
partial likelihood of ``ties="exact"``.

Agreement is 1e-9 or better with up to 12 failures at one time. With dozens
(time rounded up to tens) Stata is off, by 1.6% in a coefficient: it
integrates with 15 Gauss-Laguerre points. Two tests show that the error is on
that side. At zero coefficients every order is equally likely, so the
likelihood is a product of binomial coefficients, which ``sp.cox`` returns and
Stata does not; and ``sp.cox`` with those 15 points reproduces Stata.
"""

from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd
import pytest
from scipy.special import gammaln

import statspai as sp
from statspai.exceptions import MethodIncompatibility
from statspai.survival._cox_exact import MarginalCoxKernel

FIX = pathlib.Path(__file__).parent / "_fixtures"
XS = ["age", "ecog", "arm"]
KW = {
    "plain": {},
    "strata": {"strata": "site"},
    "entry": {"start": "entry"},
    "entry_strata": {"start": "entry", "strata": "site"},
    "coarse": {"duration": "coarse"},
    "coarse_strata": {"duration": "coarse", "strata": "site"},
}


@pytest.fixture(scope="module")
def surv() -> pd.DataFrame:
    df = pd.read_csv(FIX / "gaps_surv.csv")
    df["coarse"] = 10 * np.ceil(df["time"] / 10)
    return df


@pytest.fixture(scope="module")
def stata() -> dict:
    df = pd.read_csv(FIX / "cox_exactm_Stata.csv")
    return {c: g.set_index("name")["value"] for c, g in df.groupby("case")}


def _fit(surv, case):
    kw = {"duration": "time", **KW[case]}
    return sp.cox(data=surv, event="event", x=XS, ties="exactm", **kw)


def _compare(fit, want, rtol):
    ci = fit.conf_int()
    for got, tag in (
        (fit.params, "b"),
        (fit.std_errors, "se"),
        (fit.pvalues, "p"),
        (ci.iloc[:, 0], "lo"),
        (ci.iloc[:, 1], "hi"),
    ):
        np.testing.assert_allclose(got[XS], [want[f"{tag}_{v}"] for v in XS], rtol=rtol)
    d = fit.diagnostics
    np.testing.assert_allclose(d["Log-likelihood"], want["ll"], rtol=1e-9)
    np.testing.assert_allclose(d["Log-likelihood (null)"], want["ll_0"], rtol=1e-9)


@pytest.mark.parametrize("case", ["plain", "strata", "entry", "entry_strata"])
def test_exactm_matches_stcox(surv, stata, case):
    _compare(_fit(surv, case), stata[case], rtol=1e-7)


@pytest.mark.parametrize("case", ["coarse", "coarse_strata"])
def test_exactm_with_stata_quadrature_is_stata(surv, stata, case, monkeypatch):
    """The 15 points are the whole difference with dozens of tied failures."""
    monkeypatch.setattr(MarginalCoxKernel, "n_points", 15)
    _compare(_fit(surv, case), stata[case], rtol=1e-6)


def test_exactm_at_zero_is_the_closed_form_that_stata_misses(surv, stata):
    t, e = surv["coarse"].to_numpy(), surv["event"].to_numpy()
    truth = 0.0
    for s in np.unique(t[e == 1]):
        n, d = np.sum(t >= s), np.sum((t == s) & (e == 1))
        truth -= gammaln(n + 1) - gammaln(d + 1) - gammaln(n - d + 1)
    ours = _fit(surv, "coarse").diagnostics["Log-likelihood (null)"]
    np.testing.assert_allclose(ours, truth, rtol=1e-11)
    assert abs(stata["coarse"]["ll_0"] - truth) > 4


def test_exactm_is_the_sum_over_the_orders():
    """Three tied failures, then a time at which everybody left fails."""
    from itertools import permutations

    df = pd.DataFrame(
        {"t": [1, 1, 1, 2, 3, 3], "e": [1, 1, 1, 0, 1, 1], "x": [0.3, 1, -1, 0.5, 0, 2]}
    )
    fit = sp.cox(data=df, duration="t", event="e", x=["x"], ties="exactm")
    r = np.exp(float(fit.params["x"]) * df["x"].to_numpy())
    total = 0.0
    for order in permutations(range(3)):
        left, p = r.sum(), 1.0
        for i in order:
            p *= r[i] / left
            left -= r[i]
        total += p
    # the last two fail with nobody else at risk: that has probability one
    np.testing.assert_allclose(fit.diagnostics["Log-likelihood"], np.log(total))


def test_exactm_without_ties_is_every_other_rule():
    rng = np.random.default_rng(5)
    df = pd.DataFrame({"t": rng.permutation(50) + 1.0, "x": rng.normal(size=50)})
    df["e"] = (rng.random(50) < 0.8).astype(int)
    fits = [
        sp.cox(data=df, duration="t", event="e", x=["x"], ties=rule)
        for rule in ("exactm", "efron")
    ]
    np.testing.assert_allclose(fits[0].params, fits[1].params, rtol=1e-10)
    np.testing.assert_allclose(fits[0].std_errors, fits[1].std_errors, rtol=1e-10)


def test_exactm_refuses_what_stcox_refuses(surv):
    for kw in ({"weights": "age"}, {"robust": "hc0"}, {"cluster": "clinic"}):
        with pytest.raises(MethodIncompatibility, match="ties='exactm'"):
            sp.cox(data=surv, duration="time", event="event", x=XS, ties="exactm", **kw)
    with pytest.raises(MethodIncompatibility, match="exactm"):
        sp.cox(
            data=surv, duration="time", event="event", x=XS, ties="exactm", tvc="age"
        )
    with pytest.raises(MethodIncompatibility, match="not available after"):
        _fit(surv, "plain").ph_test()
