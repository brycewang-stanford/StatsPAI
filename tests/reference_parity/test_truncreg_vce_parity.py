"""Reference parity: ``sp.truncreg`` covariance options vs Stata 18 ``truncreg``.

Track A module 62 pins ``truncreg``'s default (observed-information)
estimates against R and Stata.  ``robust=`` and ``cluster=`` are a separate
promise: they were accepted and silently ignored before 1.29, and nothing
pinned them afterwards.  This fixture freezes the *full* covariance matrix
that Stata reports under ``vce(oim)``, ``vce(robust)`` and
``vce(cluster cl)`` on module 62's data (read as double,
``cl = mod(_n - 1, 50)``), so a wrong sandwich or a missing finite-sample
factor cannot pass unnoticed.

StatsPAI parameterizes the scale as ``ln_sigma`` and Stata as ``sigma``, so
the comparison delta-maps our covariance with ``J = diag(1, 1, 1, sigma)``,
which is exact for a sandwich at the optimum.

Tolerances.  Coefficients and standard errors use ``rtol = 1e-6``: Stata's
``ml`` stops at its own convergence criterion, which leaves a coefficient
gap of about 8e-8 and standard-error gaps of about 5e-7 here.  Off-diagonal
covariances are compared in correlation units --- ``|V - V_stata| /
sqrt(V_ii V_jj)``, which does not blow up where a covariance is near zero
--- with ``atol = 1e-6``.  ``test_ours_is_the_exact_sandwich_at_the_maximum``
settles what is left: ours has it to 1e-9, Stata's estimates lead there.  A wrong
finite-sample factor would show up far outside both budgets: ``n / (n - 1)``
is 1e-3 on this sample and ``G / (G - 1)`` is 2e-2.

Regenerate with ``_fixtures/_generate_truncreg_vce_Stata.do`` (Stata 18,
built-in ``truncreg``; no external packages).
"""

from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd
import pytest
from scipy import special

import statspai as sp

from ._exact_derivs import hessian, maximise, scores

_ROOT = pathlib.Path(__file__).resolve().parents[1]
_TXT = pathlib.Path(__file__).parent / "_fixtures" / "truncreg_vce_Stata.txt"
_CSV = _ROOT / "r_parity" / "data" / "62_truncreg.csv"

pytestmark = pytest.mark.skipif(
    not (_TXT.exists() and _CSV.exists()),
    reason="truncreg Stata vce fixture is not materialized",
)

RTOL = 1e-6
ATOL_CORR = 1e-6
# Stata's coefficient order; StatsPAI reports ln_sigma where Stata reports sigma.
ORDER = ["x1", "x2", "Intercept", "ln_sigma"]


def _stata() -> dict:
    values: dict = {}
    for line in _TXT.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("*"):
            continue
        tag, value = line.split()
        values.setdefault(tag, []).append(float(value))
    return values


@pytest.fixture(scope="module")
def data() -> pd.DataFrame:
    df = pd.read_csv(_CSV)
    df["cl"] = np.arange(len(df)) % 50
    return df


@pytest.mark.parametrize(
    "tag,kwargs,label",
    [
        ("V0", {}, "nonrobust"),
        ("Vr", {"robust": "robust"}, "robust"),
        ("Vc", {"cluster": "cl"}, "cluster"),
    ],
)
def test_truncreg_covariance_matches_stata(data, tag, kwargs, label):
    ref = _stata()
    res = sp.truncreg(data=data, y="y", x=["x1", "x2"], ll=0.0, **kwargs)
    assert res.model_info["robust"] == label
    if label == "cluster":
        assert res.model_info["cluster"] == "cl"

    sigma = float(res.model_info["sigma"])
    order = [list(res.params.index).index(name) for name in ORDER]
    jacobian = np.diag([1.0, 1.0, 1.0, sigma])  # d sigma / d ln_sigma
    cov = np.asarray(res.data_info["var_cov"], dtype=float)[np.ix_(order, order)]
    cov = jacobian @ cov @ jacobian

    estimate = np.array([res.params[n] for n in ORDER[:3]] + [sigma])
    se = np.array(
        [res.std_errors[n] for n in ORDER[:3]] + [sigma * res.std_errors["ln_sigma"]]
    )
    stata_cov = np.array(ref[tag]).reshape(4, 4)
    stata_se = np.sqrt(np.diag(stata_cov))

    np.testing.assert_allclose(estimate, ref["b"], rtol=RTOL)
    np.testing.assert_allclose(se, stata_se, rtol=RTOL)
    # Whole matrix, in correlation units.
    scale = np.outer(stata_se, stata_se)
    np.testing.assert_allclose(cov / scale, stata_cov / scale, atol=ATOL_CORR)


def test_unsupported_vce_fails_loudly(data):
    with pytest.raises(Exception) as excinfo:
        sp.truncreg(data=data, y="y", x=["x1", "x2"], ll=0.0, robust="hc42")
    assert "hc42" in str(excinfo.value)


def _truncated_normal(y, X, lower, upper=np.inf):
    """Observation log-likelihoods in ``(b, sigma)``, complex numbers welcome."""

    def terms(theta):
        s, m = theta[-1], X @ theta[:-1]
        z = (y - m) / s
        kept = special.ndtr(-(lower - m) / s)
        if np.isfinite(upper):
            kept = kept - special.ndtr(-(upper - m) / s)
        return -0.5 * z * z - 0.5 * np.log(2 * np.pi) - np.log(s) - np.log(kept)

    return terms


def _sandwich(terms, theta, groups=None):
    A = np.linalg.inv(-hessian(lambda t: terms(t).sum(), theta))
    if groups is None:
        return A
    S = pd.DataFrame(scores(terms, theta)).groupby(np.asarray(groups)).sum()
    S = S.to_numpy()
    return A @ S.T @ S @ A * len(S) / (len(S) - 1)


_FIXTURES = pathlib.Path(__file__).parent / "_fixtures"


@pytest.mark.filterwarnings("ignore:truncreg. dropped")
@pytest.mark.parametrize("vce", ["oim", "robust", "cluster"])
@pytest.mark.parametrize("limits", ["left", "both"])
def test_ours_is_the_exact_sandwich_at_the_maximum(data, vce, limits):
    """One-sided truncation (the data above) and the two-sided case of
    ``test_ldv2_options_parity.py``, where Stata's standard errors are 1e-6 to
    2e-6 away. Derivatives by the complex step."""
    if limits == "left":
        d, y, group, upper = data, "y", "cl", np.inf
        theirs = np.array(_stata()["b"])
        opts = dict(ll=0.0)
    else:
        d, y, group, upper = (
            pd.read_csv(_FIXTURES / "ldv2_options_data.csv"),
            "yt",
            "gc",
            2.5,
        )
        ref = pd.read_csv(_FIXTURES / "ldv2_options_Stata.csv")
        theirs = ref.loc[ref["key"] == f"trunc_both_{vce}", "b"].to_numpy()
        opts = dict(ll=0.0, ul=2.5)
    used = d[(d[y] > 0) & (d[y] < upper)]
    X = np.column_stack([used["x1"], used["x2"], np.ones(len(used))])
    terms = _truncated_normal(used[y].to_numpy(), X, 0.0, upper)
    top = maximise(lambda t: terms(t).sum(), theirs)
    assert np.abs(theirs / top - 1).max() > 5e-8

    kw = {"oim": {}, "robust": {"vce": "robust"}, "cluster": {"cluster": group}}[vce]
    fit = sp.truncreg(data=d, y=y, x=["x1", "x2"], **opts, **kw)
    sigma = float(fit.model_info["sigma"])
    np.testing.assert_allclose(np.r_[fit.params[ORDER[:3]], sigma], top, rtol=1e-10)
    groups = {"oim": None, "robust": range(len(used)), "cluster": used[group]}[vce]
    exact = np.sqrt(np.diag(_sandwich(terms, top, groups)))
    ours = fit.std_errors[ORDER].to_numpy() * [1, 1, 1, sigma]
    np.testing.assert_allclose(ours, exact, rtol=1e-9)
