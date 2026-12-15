"""Known-truth tests of the bounds with double sampling and of the
confidence intervals of ``sp.attrition_bounds`` and ``sp.manski_bounds``."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statspai as sp
from statspai.exceptions import DataInsufficient, MethodIncompatibility


def _trial(rng, n):
    """Binary outcome; subjects with y = 1 respond more often in round one,
    and a fifth of the nonrespondents cannot be reached in round two."""
    z = rng.permutation(np.repeat([0, 1], n // 2))
    y = rng.binomial(1, np.where(z == 1, 0.6, 0.4)).astype(float)
    r1 = rng.binomial(1, 0.5 + 0.2 * y)
    hard = rng.binomial(1, 0.15 + 0.1 * y)
    at = (1 - r1) * rng.binomial(1, 0.5, size=n)
    r2 = at * (1 - hard)
    y = np.where((r1 == 1) | (r2 == 1), y, np.nan)
    return pd.DataFrame(dict(y=y, z=z, r1=r1, at=at))


def _identified_set():
    def arm(p, fill):
        seen1 = p * 0.7
        lost1, lost0 = p * 0.3, (1 - p) * 0.5
        return seen1 + lost1 * 0.75 + fill * (lost1 * 0.25 + lost0 * 0.15)

    return arm(0.6, 0) - arm(0.4, 1), arm(0.6, 1) - arm(0.4, 0)


KW = dict(
    treatment="z",
    observed="r1",
    attempted="at",
    method="double_sampling",
    y_lower=0,
    y_upper=1,
)


def test_double_sampling_coverage():
    """Both bounds are normal with the reported errors, the Bonferroni interval
    covers the set and the Imbens-Manski one its ends. 400 draws: 1.1 points."""
    lo, hi = _identified_set()
    assert lo < 0.2 < hi  # the effect is inside the identified set
    rng = np.random.default_rng(12)
    est, se, whole, end_lo, end_hi = [], [], 0, 0, 0
    for _ in range(400):
        df = _trial(rng, 300)
        r = sp.attrition_bounds(df, "y", ci_method="bonferroni", **KW)
        est.append((r["lower_bound"], r["upper_bound"]))
        se.append((r["se_lower"], r["se_upper"]))
        whole += r["ci_lower"] <= lo and hi <= r["ci_upper"]
        r = sp.attrition_bounds(df, "y", **KW)
        end_lo += r["ci_lower"] <= lo <= r["ci_upper"]
        end_hi += r["ci_lower"] <= hi <= r["ci_upper"]
    est, se = np.array(est), np.array(se)
    # Monte Carlo error of the mean: 0.06 / sqrt(400) = 0.003
    assert est.mean(axis=0) == pytest.approx([lo, hi], abs=0.009)
    # Monte Carlo error of a standard deviation from 400 draws: 3.5%
    assert se.mean(axis=0) == pytest.approx(est.std(axis=0), rel=0.12)
    assert whole / 400 > 0.925
    assert 0.915 < end_lo / 400 < 0.98 and 0.915 < end_hi / 400 < 0.98


def test_everybody_reached_gives_the_hansen_hurwitz_estimate():
    rng = np.random.default_rng(1)
    df = _trial(rng, 200)
    lost = df.y.isna() & (df["at"] == 1)
    df.loc[lost, "y"] = 1.0
    r = sp.attrition_bounds(df, "y", **KW)
    by_hand = 0.0
    for arm, sign in ((1, 1), (0, -1)):
        g = df[df.z == arm]
        p = g.r1.mean()
        tried = g[g["at"] == 1].y.mean()
        by_hand += sign * (p * g[g.r1 == 1].y.mean() + (1 - p) * tried)
    assert r["lower_bound"] == pytest.approx(by_hand, rel=1e-12)
    assert r["upper_bound"] == pytest.approx(by_hand, rel=1e-12)
    # point identification: the two-sided critical value
    crit = stats.norm.ppf(0.975)
    assert r["ci_upper"] - by_hand == pytest.approx(crit * r["se_upper"], rel=1e-8)


def test_nobody_lost_is_the_difference_in_means():
    rng = np.random.default_rng(2)
    df = pd.DataFrame({"z": np.tile([0, 1], 50), "y": rng.normal(size=100)})
    for method, extra in (("manski", {}), ("double_sampling", {"attempted": "at"})):
        r = sp.attrition_bounds(
            df.assign(r1=1, at=0), "y", "z", observed="r1", method=method, **extra
        )
        a, b = df.y[df.z == 1], df.y[df.z == 0]
        assert r["lower_bound"] == pytest.approx(a.mean() - b.mean(), rel=1e-12)
        assert r["se_lower"] == pytest.approx(
            np.sqrt(a.var() / 50 + b.var() / 50), rel=1e-12
        )


def test_one_stratum_changes_nothing_and_strata_average():
    df = _trial(np.random.default_rng(4), 400).assign(one="a", s=np.tile([1, 2], 200))
    plain = sp.attrition_bounds(df, "y", **KW)
    assert sp.attrition_bounds(df, "y", strata="one", **KW) == plain
    parts = [sp.attrition_bounds(df[df.s == s], "y", **KW) for s in (1, 2)]
    both = sp.attrition_bounds(df, "y", strata="s", **KW)
    assert both["lower_bound"] == pytest.approx(
        np.mean([p["lower_bound"] for p in parts]), rel=1e-12
    )
    assert both["se_upper"] == pytest.approx(
        np.hypot(*[p["se_upper"] for p in parts]) / 2, rel=1e-12
    )


def test_double_sampling_errors():
    df = _trial(np.random.default_rng(5), 100)
    with pytest.raises(MethodIncompatibility, match="attempted"):
        sp.attrition_bounds(df, "y", "z", observed="r1", method="double_sampling")
    with pytest.raises(MethodIncompatibility, match="attempted"):
        sp.attrition_bounds(df, "y", "z", attempted="at", method="manski")
    with pytest.raises(MethodIncompatibility, match="observed"):
        sp.attrition_bounds(df, "y", "z", attempted="at", method="double_sampling")
    with pytest.raises(MethodIncompatibility, match="had responded"):
        sp.attrition_bounds(df.assign(at=1), "y", **KW)
    with pytest.raises(DataInsufficient, match="followed up"):
        sp.attrition_bounds(df.assign(at=0), "y", **KW)
    with pytest.raises(MethodIncompatibility, match="no outcome"):
        sp.attrition_bounds(df.assign(got=df["at"]), "y", followup="got", **KW)
    with pytest.raises(MethodIncompatibility, match="do not contain"):
        sp.attrition_bounds(df, "y", **{**KW, "y_upper": 0.5})
    with pytest.raises(MethodIncompatibility, match="ci_method"):
        sp.attrition_bounds(df, "y", ci_method="im", **KW)
    with pytest.raises(MethodIncompatibility, match="sp.lee_bounds|no interval"):
        sp.attrition_bounds(df, "y", "z", observed="r1", alpha=0.1)


def test_manski_bounds_imbens_manski_interval():
    rng = np.random.default_rng(6)
    df = pd.DataFrame({"d": np.tile([0, 1], 200)})
    df["y"] = rng.binomial(1, 0.3 + 0.4 * df.d).astype(float)
    kw = dict(y="y", treat="d", y_lower=0, y_upper=1, n_bootstrap=200)
    wide = sp.manski_bounds(df, **kw)
    res = sp.manski_bounds(df, ci_method="imbens_manski", **kw)
    info = res.model_info
    lo, hi, s0, s1 = (
        info[k] for k in ("lower_bound", "upper_bound", "se_lower", "se_upper")
    )
    crit = (lo - res.ci[0]) / s0
    assert (res.ci[1] - hi) / s1 == pytest.approx(crit, rel=1e-8)
    # the equation that defines the critical value
    cover = stats.norm.cdf(crit + (hi - lo) / max(s0, s1)) - stats.norm.cdf(-crit)
    assert cover == pytest.approx(0.95, abs=1e-8)
    assert (lo - wide.ci[0]) / s0 == pytest.approx(stats.norm.ppf(0.975), rel=1e-12)
    assert res.estimate == wide.estimate
    with pytest.raises(MethodIncompatibility, match="ci_method"):
        sp.manski_bounds(df, ci_method="none", **kw)
