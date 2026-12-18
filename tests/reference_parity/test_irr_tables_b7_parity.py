"""``irr=True`` against the coefficient tables of Stata 18 (``r(table)``).

Reference: ``_fixtures/_generate_b7_irr_Stata.do`` on ``b7_count_data.csv``
and ``b7_gee_data.csv`` (synthetic).
"""

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
F = "y ~ x1 + x2"


@lru_cache(maxsize=None)
def _tables():
    ref = pd.read_csv(
        FIX / "b7_irr_stata.csv", skipinitialspace=True, na_values=[".b", "."]
    )
    ref["term"] = ref["name"].str.split(":").str[-1].replace("_cons", "Intercept")
    return (
        pd.read_csv(FIX / "b7_count_data.csv"),
        pd.read_csv(FIX / "b7_gee_data.csv"),
        ref,
    )


CASES = {
    "poisson": (sp.poisson, {}),
    "poisson_robust_90": (
        sp.poisson,
        dict(robust="robust", exposure="expo", alpha=0.1),
    ),
    "nbreg": (sp.nbreg, {}),
    "nbreg_constant_cluster": (sp.nbreg, dict(dispersion="constant", cluster="id")),
    "xtnbreg_fe": (sp.xtnbreg, dict(model="fe")),
    "xtnbreg_re": (sp.xtnbreg, dict(model="re")),
}


def _fit(case, irr=True):
    fn, opts = CASES[case]
    counts, panel, _ = _tables()
    if fn is sp.xtnbreg:
        return fn("yn ~ x1 + x2", data=panel, entity="id", time="t", irr=irr, **opts)
    return fn(F, data=counts, irr=irr, **opts)


@pytest.mark.parametrize("case", list(CASES))
def test_irr_table(case):
    ours = _fit(case).tidy().set_index("term")
    ref = _tables()[2]
    ref = ref[ref["case"] == case].set_index("term")
    # x2 and the constant of the conditional model: x2 is constant within
    # the panels and the likelihood is flat in it (standard error of the
    # ratio 3.7 at an estimate of .88), so two maximisers stop 1e-4 apart
    terms = ["x1"] if case == "xtnbreg_fe" else ["x1", "x2", "Intercept"]
    for term in terms:
        a, b = ours.loc[term], ref.loc[term]
        # both programs stop on a convergence rule: 1e-6 covers the distance
        # to the maximum except for the standard error of the FE model
        for col, name in (("estimate", "b"), ("statistic", "z")):
            assert a[col] == pytest.approx(b[name], rel=3e-6), (term, col)
        # the ratio's standard error is exp(b) * s: its relative error is that
        # of b plus that of s (Windows put the random-effects constant 3.1e-6
        # off, with both parts inside 3e-6)
        assert a["std_error"] == pytest.approx(b["se"], rel=6e-6), term
        # a bound is exp(log b -+ 1.96 s), s = se / b: its relative error is
        # that of b plus 1.96 s times that of s (s = 2.7 for the constant of
        # the random-effects model, where Linux and macOS stop 1e-5 apart)
        tol = 3e-6 * (1.0 + 1.96 * b["se"] / b["b"])
        for col, name in (("conf_low", "lo"), ("conf_high", "hi")):
            assert a[col] == pytest.approx(b[name], rel=tol), (term, col)
        # p = 2 (1 - Phi(|z|)), so the relative error of p is that of z times
        # 2 phi(z) |z| / p. That factor tends to z^2 + 1 in the tail and is
        # larger than z^2 everywhere: at z = 1.54 (the constant of the
        # random-effects model) it is 3.04, not 2.37, and Windows put that
        # p-value 8.3e-6 off with z inside 3e-6 (nightly, 2026-12-17).
        zz = abs(float(b["z"]))
        gain = 2.0 * stats.norm.pdf(zz) * zz / float(b["p"])
        tol = 3e-6 * max(1.0, gain)
        assert a["p_value"] == pytest.approx(b["p"], rel=tol), term


@pytest.mark.parametrize("case", list(CASES))
def test_irr_tests_the_coefficient(case):
    """exp() changes the scale of the table, not the test or the interval."""
    ratio, plain = _fit(case), _fit(case, irr=False)
    np.testing.assert_allclose(ratio.tvalues, plain.tvalues, rtol=1e-9)
    np.testing.assert_allclose(ratio.pvalues, plain.pvalues, rtol=1e-7)
    expo = [n for n in plain.params.index if not n.startswith("/")]
    for alpha in (None, 0.01):
        want = np.exp(plain.conf_int(alpha).loc[expo])
        np.testing.assert_allclose(ratio.conf_int(alpha).loc[expo], want, rtol=1e-9)
    rest = [n for n in plain.params.index if n.startswith("/")]
    if rest:  # /ln_r and /ln_s are not ratios
        np.testing.assert_allclose(
            ratio.conf_int().loc[rest], plain.conf_int().loc[rest], rtol=1e-9
        )
