"""Stata side of ``sp.hurdle``, ``sp.sqreg`` and ``sp.ltsreg``, first compared
with R pscl, quantreg and robustbase.

Reference: ``logit`` with ``tpoisson`` / ``tnbreg``, ``suest``, ``sqreg`` and
``qreg`` of Stata 18; ``robreg lts`` (SSC).
``_fixtures/_generate_side_s3_robust.do`` writes the fixture.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
S = pd.read_csv(FIX / "side_s3_robust_Stata.csv", index_col="key")["value"]


def bse(key, k):
    """Coefficients and standard errors, Stata's constant moved to the front."""
    order = [k, *range(1, k)]
    return tuple(np.array([S[f"{key}.{q}.{j}"] for j in order]) for q in ("b", "se"))


def close(ours, ref, rtol=1e-6, atol=1e-8):
    ours, ref = np.asarray(ours, float), np.asarray(ref, float)
    np.testing.assert_allclose(ours, ref, rtol=rtol, atol=atol)


def test_hurdle_poisson_matches_logit_tpoisson_and_suest():
    d = pd.read_csv(FIX / "glm_ext_data.csv")
    d["g"] = np.arange(1, len(d) + 1) % 30

    def fit(**kw):
        return sp.hurdle("ycount ~ x1 + x2", d, tol=1e-12, **kw)

    m = fit()
    (b0, s0), (b1, s1) = bse("hu.oim.zero", 3), bse("hu.oim.poisson", 3)
    close(m.params, np.r_[b0, b1])
    close(m.std_errors, np.r_[s0, s1])
    close(m.diagnostics["ll"], S["hu.oim.zero.ll"] + S["hu.oim.poisson.ll"])
    # both parts at once is suest: one covariance over all 300 rows
    for key, kw in (("suest", {"robust": "robust"}), ("suestcl", {"cluster": "g"})):
        se = [S[f"hu.{key}.se.{j}"] for j in (3, 1, 2, 6, 4, 5)]
        close(fit(**kw).std_errors, se)
    # tpoisson on its own counts the 137 positive rows
    n = S["hu.robust.poisson.N"]
    own = bse("hu.robust.poisson", 3)[1] * np.sqrt((n - 1) / n * 300 / 299)
    close(fit(robust="robust").std_errors.iloc[3:], own)


@pytest.mark.parametrize("model, key", [("negbin", "mean"), ("nb1", "constant")])
def test_hurdle_negbin_matches_logit_and_tnbreg(model, key):
    d = pd.read_csv(FIX / "b7_count_data.csv")
    m = sp.hurdle("yh ~ x1 + x2", d, count_model=model, tol=1e-12)
    b0, s0 = bse("hu.nb.zero", 3)
    b1, s1 = ([S[f"hu.nb.{key}.{q}.{j}"] for j in (3, 1, 2, 4)] for q in ("b", "se"))
    close(m.params, np.r_[b0, b1])
    close(m.std_errors, np.r_[s0, s1])
    close(m.diagnostics["ll"], S["hu.nb.zero.ll"] + S[f"hu.nb.{key}.ll"])


def test_sqreg_matches_sqreg_and_qreg():
    """Coefficients are Stata's sqreg, whose errors come from random draws;
    without ``reps`` ours are the analytic ones of ``qreg``."""
    d, x = pd.read_csv(FIX / "sqreg_data.csv"), ["x1", "x2", "x3"]
    q = [0.1, 0.25, 0.5, 0.75, 0.9]
    tab = sp.sqreg(d, "y", x, quantiles=q)
    boot = sp.sqreg(d, "y", x, quantiles=q, reps=10, seed=1)
    for i, tau in enumerate(q):
        ref = [S[f"sq.all.b.{4 * i + j}"] for j in (4, 1, 2, 3)]
        close(tab[f"Q({tau})"], ref)
        close(boot.params.iloc[4 * i : 4 * i + 4], ref)
        b, se = bse(f"sq.q{100 * tau:.0f}", 4)
        close(tab[f"Q({tau})"], b)
        close(tab[f"SE({tau})"], se)


def consistency(share):
    """Trimmed standard deviation to sigma for normal errors."""
    q = stats.chi2.ppf(share, 1)
    return np.sqrt(share / stats.chi2.cdf(q, 3))


@pytest.mark.parametrize("bp", [50, 25])
@pytest.mark.parametrize("name", ["stackloss", "starsCYG", "syn"])
def test_ltsreg_matches_robreg_lts(name, bp):
    """robreg sums the 63 smallest squares of ``syn`` where ``e(h)`` times 120
    is 62 (the product is a rounding error above 62), but takes the normal
    consistency factor of the scale at 62 / 120; the two are divided by it."""
    d = pd.read_csv(FIX / "side_s3_lts_data.csv").query("set == @name")
    x = [c for c in ("x1", "x2", "x3") if d[c].notna().all()]
    k, key = len(x) + 1, f"lts.{name}{bp}"
    n, share = len(d), S[f"{key}.h"]
    h = 63 if (name, bp) == ("syn", 50) else round(share * n)
    m = sp.ltsreg("y ~ " + " + ".join(x), d, h=h, small_sample=False)
    info = m.model_info
    raw = [S[f"{key}.raw.1.{j}"] for j in (k, *range(1, k))]
    close(info["raw_coefficients"], raw)
    close(info["raw_scale"] / consistency(h / n), S[f"{key}.s0"] / consistency(share))
    close(info["objective"] / h, S[f"{key}.crit"])
    assert info["weights"].sum() == S[f"{key}.kept"]
    b, se = bse(f"{key}.rls", k)
    close(m.params, b)
    close(m.std_errors, se)
