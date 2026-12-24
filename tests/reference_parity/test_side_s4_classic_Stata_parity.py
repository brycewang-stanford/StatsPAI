"""P-value adjustment, difference in means, Lin's regression, Jarque-Bera,
Huber location and bootstrap intervals vs Stata 18.

These functions were compared with R only. Stata side:
``_fixtures/_generate_side_s4_classic_Stata.do`` -- ``qqvalue`` (SSC),
``ttest, unequal`` and ``regress, vce(hc2 | hc2 g, dfadjust | ...)``,
``summarize, detail``, ``robstat`` (SSC) and ``bstat`` on the 999 replicates
``boot::boot`` drew. Tolerance 1e-9 relative unless a line says otherwise.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
S = pd.read_csv(FIX / "side_s4_classic_Stata.csv", index_col="key")["value"].astype(
    float
)
INF = pd.read_csv(FIX / "inference_dec20.csv")


def close(ours, ref, rtol=1e-9, atol=0.0):
    np.testing.assert_allclose(
        np.asarray(ours, float), np.asarray(ref, float), rtol=rtol, atol=atol
    )


def six(key):
    return [S[f"{key}.{c}"] for c in ("b", "se", "df", "p", "lo", "hi")]


def table(key):
    """b, se, p, lower, upper from a stored column of r(table)."""
    return [S[f"{key}[{i};1]"] for i in (1, 2, 4, 5, 6)]


def ours(r):
    return [r.estimate, r.se, r.model_info["df"], r.pvalue, *r.ci]


@pytest.mark.parametrize(
    "name, method",
    [("bonferroni", "bonferroni"), ("holm", "holm"), ("benjamini_hochberg", "simes")],
)
def test_adjusted_pvalues_match_qqvalue(name, method):
    p = pd.read_csv(FIX / "side_s4_pvalues.csv")["p"].to_numpy()
    q = {
        "bonferroni": lambda: sp.bonferroni(p),
        "holm": lambda: sp.holm(p),
        "benjamini_hochberg": lambda: sp.benjamini_hochberg(p),
    }[name]()
    close(q, [S[f"{method}[{i + 1}]"] for i in range(len(p))])


def test_difference_in_means_simple_and_blocked():
    r = sp.difference_in_means(INF, "y", treat="d")
    close(ours(r), six("dim.ttest95"))
    close([r.estimate, r.se], [S["dim.simple.b"], S["dim.simple.se"]])
    close(
        ours(sp.difference_in_means(INF, "y", treat="d", alpha=0.10)),
        six("dim.ttest90"),
    )
    close(
        ours(sp.difference_in_means(INF, "y", treat="db", blocks="blk")),
        six("dim.blk"),
    )


def test_difference_in_means_clustered():
    r = sp.difference_in_means(INF, "y", treat="dc", cluster="g")
    close([r.estimate, r.se, r.pvalue, *r.ci], table("dim.cl"))


def test_jarque_bera():
    r = sp.jarque_bera(INF, "y")
    close(
        [r.skewness, r.kurtosis, r.statistic, r.pvalue],
        [S["jb.skew"], S["jb.kurt"], S["jb.stat"], S["jb.p"]],
    )


@pytest.mark.parametrize("col", ["y", "y2"])
def test_huber_location(col):
    """robstat states the tuning constant as a gaussian efficiency; 95 per
    cent is the k that solves eff(k) = 0.95. Its MAD scale divides by
    invnormal(.75); ``MASS::huber`` and ``sp.huber_location`` multiply by
    the four-digit 1.4826, so the bend k * s is matched through k."""

    def eff(k):
        inner = 2 * stats.norm.cdf(k) - 1
        second = inner - 2 * k * stats.norm.pdf(k) + 2 * k**2 * stats.norm.sf(k)
        return inner**2 / second

    from scipy.optimize import brentq

    k95 = brentq(lambda k: eff(k) - 0.95, 1, 2, xtol=1e-14)
    k = k95 / (1.4826 * stats.norm.ppf(0.75))
    r = sp.huber_location(INF[col], k=k, tol=1e-13)
    close(r.mu, S[f"huber.{col}.mu"])
    close(r.s / 1.4826, S[f"huber.{col}.mad"])


def _rho(d):
    return float(np.corrcoef(d["y"], d["x"])[0, 1])


def test_bootstrap_intervals_match_bstat():
    """The replicates are the ones boot::boot drew, replayed with
    ``indices=``; ``quantile_type=2`` reads them as ``_pctile`` does."""
    ref = json.loads((FIX / "inference_dec20_R.json").read_text(encoding="utf-8"))
    idx = np.asarray(ref["bootstrap"]["indices"])
    sub = INF.iloc[:80]

    def fit(method, **kw):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return sp.bootstrap(sub, _rho, indices=idx, ci_method=method, **kw)

    pct = fit("percentile", quantile_type=2)
    close([pct.estimate, pct.se], [S["boot.b"], S["boot.se"]])
    close(pct.bias, S["boot.bias"], rtol=1e-7)  # difference of near-equal numbers
    close(
        [pct.ci_lower, pct.ci_upper],
        [S["boot.percentile.lo"], S["boot.percentile.hi"]],
    )
    nor = fit("normal")
    close([nor.ci_lower, nor.ci_upper], [S["boot.normal.lo"], S["boot.normal.hi"]])
    bca = fit("bca", quantile_type=2)
    close([bca.ci_lower, bca.ci_upper], [S["boot.bca.lo"], S["boot.bca.hi"]])
    # the default interpolates between the two order statistics around the rank
    order = np.sort(pct.boot_distribution)
    lin = fit("percentile")
    assert order[24] <= lin.ci_lower <= order[25]
    with pytest.raises(sp.MethodIncompatibility):
        fit("percentile", quantile_type=5)


@pytest.mark.parametrize(
    "key, vce",
    [("ols", "classical"), ("robust", "hc1"), ("hc2", "hc2"), ("hc3", "hc3")],
)
def test_lm_lin(key, vce):
    d = pd.read_csv(FIX / "lm_lin.csv")
    r = sp.lm_lin(d, "y", "d", ["x1", "x2", "g"], vce=vce)
    close(ours(r), six(f"lin.{key}"))


def test_lm_lin_clustered():
    d = pd.read_csv(FIX / "lm_lin.csv")
    x = ["x1", "x2", "g"]
    s = sp.lm_lin(d, "y", "dc", x, cluster="cl", vce="stata")
    close(ours(s), six("lin.cl"))
    c = sp.lm_lin(d, "y", "dc", x, cluster="cl")
    close([c.estimate, c.se, c.pvalue, *c.ci], table("lin.cr2"))
