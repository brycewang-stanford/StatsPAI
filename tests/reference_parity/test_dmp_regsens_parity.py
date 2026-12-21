"""sp.breakdown_frontier(data=...) vs Stata and R ``regsensitivity``.

The data mode is the Diegert-Masten-Poirier regression sensitivity analysis
with an unrestricted outcome equation (``rybar = +inf``): closed-form bounds
on the long-regression coefficient over ``rxbar`` and ``[clow, cbar]``, and
the breakdown point in ``rxbar`` (their Theorems 1 and 3, Corollary 1 and
appendix equation S18). Both references compute the same closed forms, so
the comparison is T2 at 1e-10 relative (observed below 1e-13):

* Stata ``regsensitivity`` (SSC, Diegert, Masten and Poirier, distribution
  date 20241229): ``_fixtures/dmp_regsens_Stata.csv`` from
  ``_fixtures/_generate_dmp_Stata.do``.
* R ``regsensitivity`` 0.3.1 (CRAN, MIT, Nguyen's port):
  ``_fixtures/dmp_regsens_R.json`` from ``_fixtures/_generate_dmp_R.R``;
  it alone has ``clow``.

Data: ``_fixtures/dmp_regsens.csv`` (``_generate_dmp_data.py``), three
calibration controls, a continuous non-calibration control and six fixed
effects.

One reference departure is pinned instead of matched: where Theorem 3 makes
the set unbounded with ``cbar < 1`` (``zbar_X^2 >= var(X perp W1)`` while
``rxbar cbar < 1``), Stata prints a large finite bound (``beta_med +/-
2143.58`` here, the same for every such ``rxbar``) while R and the theorem
give ``-inf`` / ``+inf``. StatsPAI follows the theorem.
"""

from __future__ import annotations

import json
import pathlib
import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp

_FIX = pathlib.Path(__file__).parent / "_fixtures"
DATA = pd.read_csv(_FIX / "dmp_regsens.csv")
STATA = dict(
    pd.read_csv(_FIX / "dmp_regsens_Stata.csv", dtype=str).itertuples(index=False)
)
R = json.loads((_FIX / "dmp_regsens_R.json").read_text(encoding="utf-8"))
RTOL = 1e-10  # closed forms on both sides; observed < 1e-13

KW = dict(
    data=DATA,
    y="y",
    treat="x",
    covariates=["w1", "w2", "w3", "w0"],
    compare=["w1", "w2", "w3"],
    absorb="g",
)
KW_E = dict(data=DATA, y="y", treat="x", covariates=["w1", "w2", "w3"])
RX = np.round(np.arange(0, 1.51, 0.1), 1)
SUMMARY = [
    "beta_short",
    "beta_medium",
    "r2_short",
    "r2_medium",
    "var_y",
    "var_x",
    "var_x_resid",
]


def _st(key: str) -> float:
    v = STATA[key].strip()
    return {".a": -np.inf, ".b": np.inf}[v] if v in (".a", ".b") else float(v)


def _col(prefix: str, n: int, j: int) -> np.ndarray:
    return np.array([_st(f"{prefix}_{i}_{j}") for i in range(1, n + 1)])


def _r(values) -> np.ndarray:
    return np.array([float(v) for v in values])


def _same(ours, ref) -> None:
    ours, ref = np.asarray(ours, float), np.asarray(ref, float)
    assert np.array_equal(np.isinf(ours), np.isinf(ref))
    assert np.all(ours[np.isinf(ref)] == ref[np.isinf(ref)])
    fin = np.isfinite(ref)
    np.testing.assert_allclose(ours[fin], ref[fin], rtol=RTOL, atol=1e-12)


def _frontier(**kw) -> pd.DataFrame:
    return sp.breakdown_frontier(**kw).model_info["breakdown_frontier"]


def test_breakdown_frontier_over_cbar_matches_both():
    cbar = np.round(np.arange(0, 1.01, 0.1), 1)
    bf = _frontier(**KW, cbar=cbar)
    _same(bf["breakdown"], _col("A_bf", 11, 2))
    _same(bf["breakdown"], R["A_bf"]["breakdown"])
    np.testing.assert_array_equal(bf["cbar"], _col("A_bf", 11, 1))


def test_summary_statistics_match_both():
    res = sp.breakdown_frontier(**KW)
    ours = [res.model_info[k] for k in SUMMARY]
    _same(ours, [_st(f"A_{k}") for k in SUMMARY])
    _same(ours, list(R["A_summary"].values()))
    assert res.n_obs == int(_st("A_n"))


@pytest.mark.parametrize("cbar,tag", [(1.0, "1"), (0.5, "0p5"), (0.0, "0")])
def test_identified_set_matches_both(cbar, tag):
    res = sp.breakdown_frontier(**KW, rxbar=RX, cbar=cbar)
    s = res.model_info["identified_set"]
    _same(s["lower"], _r(R[f"A_bounds_c{tag}"]["lower"]))
    _same(s["upper"], _r(R[f"A_bounds_c{tag}"]["upper"]))
    lo, hi = _col(f"A_bounds_c{tag}", 16, 2), _col(f"A_bounds_c{tag}", 16, 3)
    capped = np.isinf(s["lower"].to_numpy()) & np.isfinite(lo)
    if capped.any():  # Stata's finite stand-in for an unbounded set
        assert cbar < 1
        assert np.ptp(lo[capped]) == 0 and np.ptp(hi[capped]) == 0
        assert lo[capped][0] < s["lower"][np.isfinite(s["lower"])].min()
        lo, hi = np.where(capped, -np.inf, lo), np.where(capped, np.inf, hi)
    _same(s["lower"], lo)
    _same(s["upper"], hi)
    _same([res.model_info["breakdown_point"]], [_st(f"A_bounds_c{tag}_breakdown")])
    _same([res.model_info["breakdown_point"]], [R[f"A_bounds_c{tag}"]["breakdown"]])


def test_negative_coefficient_sign_hypothesis():
    res = sp.breakdown_frontier(**dict(KW, y="y2"), cbar=[0, 0.3, 0.6, 1])
    assert res.model_info["beta_medium"] < 0
    assert res.model_info["hypothesis"] == "beta < 0"
    bf = res.model_info["breakdown_frontier"]["breakdown"]
    _same(bf, _col("C_bf", 4, 2))
    _same(bf, R["C_bf"]["breakdown"])


@pytest.mark.parametrize("cbar,tag", [(1.0, "1"), (0.4, "0p4")])
@pytest.mark.parametrize(
    "hypothesis,beta,key",
    [("greater", [0.1, 0.2, 0.3], "lb"), ("less", [0.6, 1.0, 1.5], "ub")],
)
def test_explicit_hypotheses(cbar, tag, hypothesis, beta, key):
    bf = _frontier(**KW, cbar=cbar, beta=beta, hypothesis=hypothesis)
    _same(bf["breakdown"], _col(f"D_{key}_c{tag}", 3, 2))
    _same(bf["breakdown"], R[f"D_{key}_c{tag}"]["breakdown"])
    np.testing.assert_allclose(bf["beta"], beta)


def test_every_control_calibrates():
    bf = _frontier(**KW_E, cbar=[0, 0.25, 0.5, 0.75, 1])
    _same(bf["breakdown"], _col("E_bf", 5, 2))
    _same(bf["breakdown"], R["E_bf"]["breakdown"])
    s = sp.breakdown_frontier(**KW_E, rxbar=RX[:11]).model_info["identified_set"]
    _same(s["lower"], _col("E_bounds", 11, 2))
    _same(s["upper"], _col("E_bounds", 11, 3))
    _same(s["lower"], _r(R["E_bounds"]["lower"]))


def test_clow_matches_r():
    bf = _frontier(**KW, clow=0.2, cbar=[0.2, 0.3, 0.6, 1])
    _same(bf["breakdown"], R["F_bf"]["breakdown"])
    s = sp.breakdown_frontier(**KW, clow=0.2, cbar=0.6, rxbar=RX).model_info[
        "identified_set"
    ]
    _same(s["lower"], _r(R["F_bounds"]["lower"]))
    _same(s["upper"], _r(R["F_bounds"]["upper"]))


# ---- identities and boundaries --------------------------------------------


def _corollary1(df, y, x, controls):
    """DMP Corollary 1 from partial R-squareds, an independent route."""
    w = np.column_stack([np.ones(len(df)), df[controls].to_numpy(float)])

    def res(a, b):
        return a - b @ np.linalg.lstsq(b, a, rcond=None)[0]

    xr = res(df[x].to_numpy(float), w)
    yr = res(df[y].to_numpy(float), w)
    xc = df[x].to_numpy(float) - df[x].mean()
    r2_xw = 1 - xr @ xr / (xc @ xc)
    r2_yx_w = (xr @ yr) ** 2 / ((xr @ xr) * (yr @ yr))
    return np.sqrt(r2_yx_w / (r2_xw / (1 - r2_xw) + r2_yx_w))


def test_breakdown_equals_corollary_1():
    bp = sp.breakdown_frontier(**KW_E).model_info["breakdown_point"]
    assert bp == pytest.approx(
        _corollary1(DATA, "y", "x", ["w1", "w2", "w3"]), rel=1e-12
    )


def test_bounds_close_exactly_at_the_breakdown_point():
    res = sp.breakdown_frontier(**KW, cbar=0.4)
    bp = res.model_info["breakdown_point"]
    s = sp.breakdown_frontier(**KW, cbar=0.4, rxbar=[bp]).model_info["identified_set"]
    assert abs(s["lower"].iloc[0]) <= 1e-12 * abs(res.model_info["beta_medium"])


def test_units_rescale_bounds_not_breakdown():
    scaled = DATA.assign(y=DATA["y"] * 1000.0, x=DATA["x"] / 7.0)
    a = sp.breakdown_frontier(**KW, rxbar=[0.3, 0.6])
    b = sp.breakdown_frontier(**dict(KW, data=scaled), rxbar=[0.3, 0.6])
    assert b.model_info["breakdown_point"] == pytest.approx(
        a.model_info["breakdown_point"], rel=1e-12
    )
    np.testing.assert_allclose(
        b.model_info["identified_set"]["lower"],
        a.model_info["identified_set"]["lower"] * 7000.0,
        rtol=1e-11,
    )


def test_hypothesis_false_at_baseline_breaks_down_at_zero():
    res = sp.breakdown_frontier(**KW, beta=5.0, hypothesis="greater")
    assert res.model_info["breakdown_point"] == 0.0


def test_no_selection_on_observables_never_breaks_down():
    rng = np.random.default_rng(1)
    n = 400
    w = rng.normal(size=n)
    x = rng.normal(size=n)
    x = x - np.polyval(np.polyfit(w, x, 1), w)  # exactly orthogonal to w
    df = pd.DataFrame({"y": 0.5 * x + w + rng.normal(size=n), "x": x, "w": w})
    with pytest.warns(UserWarning, match="unrelated to the comparison"):
        res = sp.breakdown_frontier(data=df, y="y", treat="x", covariates=["w"])
    assert np.isinf(res.model_info["breakdown_point"])


def test_estimate_mode_is_unchanged():
    res = sp.breakdown_frontier(0.05, 0.02)
    assert res.model_info["breakdown_point"] == pytest.approx(0.05, abs=1e-15)
    assert (res.lower, res.upper) == pytest.approx((-0.05, 0.15), abs=1e-15)


@pytest.mark.parametrize(
    "kwargs,match",
    [
        (dict(cbar=1.2), "cbar bounds a correlation"),
        (dict(clow=0.5, cbar=0.3), "clow must satisfy"),
        (dict(beta=0.2), "takes no beta value"),
        (dict(cbar=[0.2, 1], beta=[0, 0.1], hypothesis="greater"), "not both"),
        (dict(rxbar=[-0.1]), "non-negative"),
        (dict(compare=["w9"]), "not in covariates"),
        (dict(estimate=1.0), "not both"),
        (dict(assumption="exclusion_restriction"), "selection on observables"),
    ],
)
def test_invalid_inputs_raise(kwargs, match):
    with pytest.raises(sp.exceptions.MethodIncompatibility, match=match):
        sp.breakdown_frontier(**{**KW, **kwargs})


def test_needs_estimate_or_data():
    with pytest.raises(sp.exceptions.MethodIncompatibility, match="estimate= and se="):
        sp.breakdown_frontier()


def test_result_reports_no_inference():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = sp.breakdown_frontier(**KW, rxbar=[0.2])
    assert np.isnan(res.se_lower) and np.isnan(res.se_upper)
    assert "no standard errors" in res.model_info["inference"]
    assert res.model_info["rybar"] == np.inf
