"""``sp.regress(cluster=[a, b], cluster_df=...)`` against Stata 18 and R.

Integer data built below (the CSV Stata and R read holds the same bytes).

Stata 18 MP:

    import delimited using tw_fix.csv, clear
    regress y x1 x2, vce(cluster a b)                  // per-term G/(G-1)
    vcemway regress y x1 x2, cluster(a b)              // same numbers
    vcemway regress y x1 x2, cluster(a b) vmcfactor(minimum)
    regress y x1 x2 [aw=w], vce(cluster a b)

R 4.x, sandwich: ``vcovCL(lm(y ~ x1 + x2, weights = w), cluster = ~ a + b,
type = "HC1")`` equals the weighted Stata line to 1e-12. The unweighted
two-way matrix is not positive semi-definite (one eigenvalue is set to zero
by Stata, vcemway and sp.regress; R ``vcovCL`` leaves it, ``fix = FALSE``),
so only Stata is the reference there. Tolerance 1e-9 relative.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statspai as sp
from statspai.exceptions import MethodIncompatibility


def _make() -> pd.DataFrame:
    rng = np.random.default_rng(91209)
    n = 600
    a = rng.integers(0, 25, n)
    b = rng.integers(0, 8, n)
    x1 = rng.integers(-20, 21, n)
    x2 = rng.integers(0, 2, n)
    w = rng.integers(1, 5, n)
    ea = rng.integers(-30, 31, 25)
    eb = rng.integers(-30, 31, 8)
    y = 3 * x1 - 10 * x2 + ea[a] + eb[b] + rng.integers(-40, 41, n)
    return pd.DataFrame({"y": y, "x1": x1, "x2": x2, "a": a, "b": b, "w": w})


@pytest.fixture(scope="module")
def d() -> pd.DataFrame:
    return _make()


# order: Intercept, x1, x2
STATA_PER_TERM = [7.3150587512089, 0.050112202130134, 2.7135526626085]
STATA_MINIMUM = [7.3446845861699, 0.051200815525734, 2.6870678937299]
STATA_PER_TERM_AW = [7.4047107866246, 0.078623974918422, 3.0619244055743]
R_VCOVCL_AW = [7.4047107866246238, 0.0786239749184226, 3.0619244055743033]


def test_per_term_matches_stata18_vce_cluster_a_b(d) -> None:
    with pytest.warns(RuntimeWarning, match="positive semi-definite"):
        r = sp.regress("y ~ x1 + x2", data=d, cluster=["a", "b"], cluster_df="per_term")
    np.testing.assert_allclose(r.std_errors.to_numpy(), STATA_PER_TERM, rtol=1e-9)
    assert r.model_info["cluster_df"] == "per_term"
    assert r.diagnostics["Two-way VCOV negative eigenvalues"] == 1


def test_default_min_matches_vcemway_minimum(d) -> None:
    with pytest.warns(RuntimeWarning, match="positive semi-definite"):
        r = sp.regress("y ~ x1 + x2", data=d, cluster=["a", "b"])
    np.testing.assert_allclose(r.std_errors.to_numpy(), STATA_MINIMUM, rtol=1e-9)
    assert r.model_info["cluster_df"] == "min"


def test_per_term_weighted_matches_stata_and_r(d) -> None:
    r = sp.regress(
        "y ~ x1 + x2", data=d, cluster=["a", "b"], weights="w", cluster_df="per_term"
    )
    se = r.std_errors.to_numpy()
    np.testing.assert_allclose(se, STATA_PER_TERM_AW, rtol=1e-9)
    np.testing.assert_allclose(se, R_VCOVCL_AW, rtol=1e-9)
    # t on G_min - 1 = 7 degrees of freedom (Stata e(df_r) = 7):
    # x2 95% CI lower bound -18.88576, p 0.007
    tval = r.params["x2"] / r.std_errors["x2"]
    assert r.pvalues["x2"] == pytest.approx(2 * stats.t.sf(abs(tval), 7), rel=1e-12)
    assert r.conf_int_lower["x2"] == pytest.approx(-18.88576, abs=5e-6)
    # vcov() carries the per-term matrix
    np.testing.assert_allclose(
        np.sqrt(np.diag(np.asarray(r.data_info["var_cov"]))),
        STATA_PER_TERM_AW,
        rtol=1e-9,
    )


def test_one_way_unchanged_by_cluster_df(d) -> None:
    a = sp.regress("y ~ x1 + x2", data=d, cluster="a")
    b = sp.regress("y ~ x1 + x2", data=d, cluster="a", cluster_df="per_term")
    np.testing.assert_allclose(a.std_errors, b.std_errors, rtol=1e-14)


def test_bad_cluster_df_rejected(d) -> None:
    with pytest.raises(MethodIncompatibility, match="cluster_df"):
        sp.regress("y ~ x1 + x2", data=d, cluster=["a", "b"], cluster_df="stata")
