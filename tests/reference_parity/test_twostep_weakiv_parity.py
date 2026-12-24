"""``sp.twostep_weakiv`` against Stata ``twostepweakiv`` 1.0.02 (SSC).

Same CSV bytes. AR, K, the weight ``a_diff`` behind the distortion cutoff and
the 2SLS estimate with its variance are deterministic in both programs and
are compared to 1e-6. The LC weight, its critical value and ``gamma_hat`` are
simulated by Stata (10^6 draws) and exact here; the bands below are the
simulation error of those draws.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statspai as sp
from statspai.iv.twostep_weakiv import lc_cdf, lc_critical, lc_weight

FIX = Path(__file__).parent / "_fixtures"
Z3 = ["z1", "z2", "z3"]
SPECS = {
    "robust": {},
    "robust_small": {"small": True},
    "cluster": {"cluster": "cl"},
    "cluster_small": {"cluster": "cl", "small": True},
    "md2s": {"estimator": "md2s"},
}


@pytest.fixture(scope="module")
def data():
    return pd.read_csv(FIX / "twostep_weakiv.csv")


@pytest.fixture(scope="module")
def stata():
    return pd.read_csv(FIX / "twostep_weakiv_Stata.csv")


def _column(stata, spec, stat):
    rows = stata[(stata["spec"] == spec) & (stata["stat"] == stat)]
    return rows.set_index("null1")["value"]


def _scalar(stata, spec, stat):
    return float(_column(stata, spec, stat).iloc[0])


@pytest.mark.parametrize("spec", list(SPECS))
def test_ar_and_k_statistics(data, stata, spec):
    ar = _column(stata, spec, "ar_chi2")
    k = _column(stata, spec, "k_chi2" if spec == "md2s" else "k_2sls")
    lc = _column(stata, spec, "lc" if spec == "md2s" else "lc_2sls")
    assert len(ar) == 5
    for b0 in ar.index:
        res = sp.twostep_weakiv(
            data, "y", "x1", Z3, "w", h0=b0, grid=[b0], **SPECS[spec]
        )
        assert res.joint["ar"] == pytest.approx(ar[b0], rel=1e-6)
        assert res.joint["k"] == pytest.approx(k[b0], rel=1e-6)
        # Stata's simulated a is .2248 against .22568: 1e-3 * AR
        assert res.joint["lc"] == pytest.approx(lc[b0], abs=2e-3 * ar[b0])


@pytest.mark.parametrize("spec", list(SPECS))
def test_lc_gap_is_the_weight_stata_simulates(stata, spec):
    """Stata's LC is ``K + a * AR`` with one ``a`` for every null, equal to the
    exact weight up to the error of its 10^6 draws."""
    ar = _column(stata, spec, "ar_chi2")
    k = _column(stata, spec, "k_chi2" if spec == "md2s" else "k_2sls")
    lc = _column(stata, spec, "lc" if spec == "md2s" else "lc_2sls")
    a = ((lc - k) / ar).to_numpy()
    np.testing.assert_allclose(a, a.mean(), rtol=1e-6)
    assert a.mean() == pytest.approx(lc_weight(0.05, 0.05, 1, 2), abs=2e-3)


@pytest.mark.parametrize("spec", list(SPECS))
def test_two_stage_wald(data, stata, spec):
    res = sp.twostep_weakiv(data, "y", "x1", Z3, "w", grid=[0.0], **SPECS[spec])
    row = res.table.loc["x1"]
    if spec == "md2s":
        # Stata's md2s weights by Var(r), not by its inverse; see Notes.
        assert row["estimate"] == pytest.approx(0.5233857, abs=1e-6)
        assert _scalar(stata, spec, "b1") == pytest.approx(0.4647405, abs=1e-6)
        return
    assert row["estimate"] == pytest.approx(_scalar(stata, spec, "b1"), rel=1e-7)
    # Stata leaves the small-sample factor out of the Wald variance.
    n, K, G = 300, 5, 50
    factor = {"robust_small": n / (n - K)}
    factor["cluster_small"] = G / (G - 1) * (n - 1) / (n - K)
    want = _scalar(stata, spec, "v1") * factor.get(spec, 1.0)
    assert row["se"] ** 2 == pytest.approx(want, rel=1e-6)


@pytest.mark.parametrize("spec, level", [("fine", 0.05), ("fine90", 0.10)])
def test_sets_and_distortion_cutoff_on_the_same_grid(data, stata, spec, level):
    reject = _column(stata, spec, "lc_2sls_r")
    grid = reject.index.to_numpy()
    res = sp.twostep_weakiv(
        data, "y", "x1", Z3, "w", alpha=level, gamma_min=level, grid=grid
    )
    inside = np.zeros(len(grid), dtype=bool)
    for lo, hi in res.lc_sets["x1"]:
        inside |= (grid >= lo) & (grid <= hi)
    np.testing.assert_array_equal(inside, reject.to_numpy() == 0)
    # gamma_hat: 10^6 draws, standard error .05 points on a share near .25
    want = _scalar(stata, spec, "gamma_hat") / 100
    assert res.gamma_hat["x1"] == pytest.approx(want, abs=2e-3)


def test_exact_set_contains_the_grid_set(data):
    grid = np.linspace(-3, 4, 71)
    on_grid = sp.twostep_weakiv(data, "y", "x1", Z3, "w", grid=grid)
    exact = sp.twostep_weakiv(data, "y", "x1", Z3, "w")
    (glo, ghi), (lo, hi) = on_grid.lc_sets["x1"][0], exact.lc_sets["x1"][0]
    assert lo <= glo <= lo + 0.1 and hi - 0.1 <= ghi <= hi
    assert exact.gamma_hat["x1"] >= on_grid.gamma_hat["x1"]


def test_just_identified_set_is_the_anderson_rubin_set(data, stata):
    k = _column(stata, "just", "ar_chi2")
    crit = stats.chi2.ppf(0.95, 1)
    res = sp.twostep_weakiv(data, "y", "x1", "z1", "w")
    lo, hi = res.lc_sets["x1"][0]
    for end in (lo, hi):
        at_end = sp.twostep_weakiv(data, "y", "x1", "z1", "w", h0=end, grid=[end])
        assert at_end.joint["ar"] == pytest.approx(crit, rel=1e-6)
    for b0 in k.index:
        assert (lo <= b0 <= hi) == (k[b0] <= crit)
    on_grid = sp.twostep_weakiv(data, "y", "x1", "z1", "w", grid=k.index)
    want = _scalar(stata, "just", "gamma_hat") / 100
    assert on_grid.gamma_hat["x1"] == pytest.approx(want, abs=2e-3)


def test_two_endogenous_joint_tests_and_refined_projection(data, stata):
    two = stata[stata["spec"] == "two"].dropna(subset=["null1"])
    wide = two.pivot(index=["null1", "null2"], columns="stat", values="value")
    assert len(wide) == 9
    from statspai.iv.twostep_weakiv import _MinimumDistance

    C = np.column_stack([np.ones(len(data)), data["w"]])
    raw = data[["y", "x1", "x2", "z1", "z2", "z3", "z4"]].to_numpy()
    part = raw - C @ np.linalg.lstsq(C, raw, rcond=None)[0]
    md = _MinimumDistance(
        part[:, 0], part[:, 1:3], part[:, 3:], 2, "robust", None, False, "2sls"
    )
    nulls = np.array(list(wide.index))
    crit = stats.chi2.ppf(0.95, 1)
    a = lc_weight(0.05, 0.05, 1, 3)
    c = lc_critical(0.05, a, 1, 3)
    b = np.array([_scalar(stata, "two", "b1"), _scalar(stata, "two", "b2")])
    v = np.array([_scalar(stata, "two", "v1"), _scalar(stata, "two", "v2")])
    ar, k = md.at(nulls)
    np.testing.assert_allclose(ar, wide["ar_chi2"], rtol=1e-6)
    np.testing.assert_allclose(k, wide["k_2sls"], rtol=1e-6)
    for j in (0, 1):
        ar, k = md.at(nulls, j)
        outside = np.abs(nulls[:, j] - b[j]) > 1.959964 * np.sqrt(v[j])
        np.testing.assert_allclose(
            np.where(outside, (crit - k) / ar, 0.0),
            wide[f"a_diffp{j + 1}"],
            rtol=1e-6,
            atol=1e-9,
        )
        np.testing.assert_array_equal(
            k + a * ar > c, wide[f"lc_2slsp{j + 1}_r"].to_numpy() == 1
        )


def test_two_endogenous_sets(data):
    res = sp.twostep_weakiv(
        data, "y", ["x1", "x2"], ["z1", "z2", "z3", "z4"], "w", h0=[0.5, -0.3]
    )
    # a point accepted by the projected test at one value of the other
    # coefficient belongs to the set: x1 = .5 with x2 = -.5 (Stata table)
    assert any(lo <= 0.5 <= hi for lo, hi in res.lc_sets["x1"])
    assert any(lo <= -0.5 <= hi for lo, hi in res.lc_sets["x2"])
    assert res.joint["k_df"] == 2 and res.joint["ar_df"] == 4
    assert 0.05 <= res.joint["lc_pvalue"] <= 1


@pytest.mark.parametrize("p, q", [(1, 2), (1, 5), (2, 3)])
def test_weight_and_critical_value_are_exact(p, q):
    a = lc_weight(0.05, 0.05, p, q)
    c = lc_critical(0.05, a, p, q)
    assert lc_cdf(a, stats.chi2.ppf(0.95, p), p, q) == pytest.approx(0.90, abs=1e-8)
    assert lc_cdf(a, c, p, q) == pytest.approx(0.95, abs=1e-8)
    rng = np.random.default_rng(1)
    draws = (1 + a) * rng.chisquare(p, 400_000) + a * rng.chisquare(q, 400_000)
    # Monte Carlo standard error .00034
    assert np.mean(draws <= c) == pytest.approx(0.95, abs=0.0015)
