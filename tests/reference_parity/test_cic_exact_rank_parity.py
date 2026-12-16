"""``sp.cic``: the counterfactual rank is computed exactly.

Athey and Imbens (2006) map a treated-pre outcome ``y`` to
``F_01^{-1}(F_00(y))``. With ``F_00(y) = k / n00`` the result is the
``ceil(k * n01 / n00)``-th order statistic of the control-post cell, an
integer. Through 1.53.0 ``sp.cic`` formed it from the float
``k / n00 * n01``; when ``n00 == n01`` (every balanced panel) that lands
a few ulps above ``k`` for some ``k`` and ``ceil`` took the next order
statistic. ``qte::CiC`` (qte 2.0.0) gives the same numbers as that float
version; qte 2.1.0 (``cic()``, November 2026) compares the rank with a
tolerance and agrees with the exact computation.

Known truth: ``_fixtures/cic_identity.csv`` is a balanced panel of 312
control and 312 treated units whose treated units have the controls'
period-1 outcomes and follow the controls' monotone map in period 2, so
the true ATT and every QTE are exactly 0. Frozen references on it:
R 4.5.2 / qte 2.0.0 (``_generate_cic_identity_R.R``), R 4.5.2 / qte
2.1.0 (``_generate_cic_qte21_R.R``, which also covers the Track A 74
data) and Stata 18 MP ``cic`` (``_generate_cic_identity_Stata.do``), all
run as black boxes.
"""

from __future__ import annotations

import json
import warnings
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.did.cic import _counterfactual_map, _quantile_func

HERE = Path(__file__).resolve().parent
FIX = HERE / "_fixtures"
ROOT = HERE.parents[1]


def _identity_panel() -> pd.DataFrame:
    """The generator of ``cic_identity.csv`` (seed 7)."""
    rng = np.random.default_rng(7)
    n = 312
    y00 = rng.normal(size=n)
    rows = []
    for i, v in enumerate(y00):
        rows += [(i, 1, 0, v), (i, 2, 0, 0.5 + 1.3 * v)]
    for i, v in enumerate(y00):
        rows += [(n + i, 1, 1, v), (n + i, 2, 1, 0.5 + 1.3 * v)]
    return pd.DataFrame(rows, columns=["id", "t", "treat", "y"])


@pytest.fixture(scope="module")
def identity():
    # Python's float() is correctly rounded, so these are the doubles R
    # and Stata read. pandas' default CSV parser is not exactly round-trip
    # on every platform (Linux CI differed in the last bit on half the
    # rows). The identity holds either way: equal strings give equal
    # doubles.
    df = pd.read_csv(FIX / "cic_identity.csv", dtype={"y": str})
    df["y"] = [float(v) for v in df["y"]]
    pd.testing.assert_frame_equal(df, _identity_panel(), check_exact=True)
    df["post"] = (df["t"] == 2).astype(int)
    return df


def _cells(df, post="post"):
    cell = lambda g, t: df.loc[
        (df.treat == g) & (df[post] == t), "y"
    ].to_numpy()  # noqa: E731
    return cell(0, 0), cell(0, 1), cell(1, 0), cell(1, 1)


def _float_rank_att(y00, y01, y10, y11):
    """The pre-1.54 computation: rank through the float k / n00 * n01."""
    s00, s01 = np.sort(y00), np.sort(y01)
    k = np.searchsorted(s00, y10, side="right")
    j = np.clip(np.ceil(k / len(s00) * len(s01)).astype(int), 1, len(s01))
    return float(np.mean(y11) - np.mean(s01[j - 1]))


def test_identity_panel_recovers_zero(identity):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = sp.cic(
            identity,
            y="y",
            group="treat",
            time="post",
            quantiles=[q / 10 for q in range(1, 10)],
            n_boot=2,
        )
    scale = float(identity["y"].abs().max())
    assert abs(fit.estimate) <= 1e-14 * scale
    assert np.all(np.abs(fit.detail["qte"].to_numpy()) <= 1e-14 * scale)


def test_references_on_the_identity_panel(identity):
    """Stata cic returns the truth; qte::CiC returns exactly what the float
    rank computation returns (to 1e-12), not 0."""
    stata = pd.read_csv(FIX / "cic_identity_Stata.csv")
    assert np.all(stata["value"].to_numpy() == 0.0)
    r = json.loads((FIX / "cic_identity_R.json").read_text(encoding="utf-8"))
    assert r["qte"] == [0] * 9
    float_att = _float_rank_att(*_cells(identity))
    assert abs(float_att) > 1e-4
    assert r["ate"] == pytest.approx(float_att, rel=1e-12)


@pytest.mark.parametrize("n00, n01", [(7, 7), (12, 9), (9, 12), (312, 312), (40, 25)])
def test_counterfactual_map_is_the_exact_generalised_inverse(n00, n01):
    """``inf{y in y01 : F_01(y) >= F_00(x)}`` evaluated in rationals."""
    rng = np.random.default_rng(n00 * 1000 + n01)
    y00, y01 = rng.normal(size=n00), rng.normal(size=n01)
    x = np.concatenate([y00, rng.normal(size=50), [y00.min() - 1, y00.max() + 1]])
    s01 = np.sort(y01)
    expected = []
    for v in x:
        q = Fraction(int(np.sum(y00 <= v)), n00)
        j = next((i for i in range(1, n01 + 1) if Fraction(i, n01) >= q), 1)
        expected.append(s01[max(j, 1) - 1])
    np.testing.assert_array_equal(_counterfactual_map(y00, y01, x), expected)


def test_quantile_at_a_rounded_integer_rank():
    """0.3 * 10 = 3.0000000000000004 is rank 3, not 4."""
    x = np.arange(10.0)
    assert _quantile_func(x, np.array([0.3, 0.7, 0.5]))[0] == 2.0
    assert _quantile_func(x, np.array([0.7]))[0] == 6.0
    assert _quantile_func(x, np.array([0.31]))[0] == 3.0


def test_track_a_74_cic():
    """ATT equals Stata cic's discrete_ci mean; the deciles equal qte::CiC."""
    df = pd.read_csv(ROOT / "tests" / "r_parity" / "data" / "74_cic.csv")
    df["post"] = (df["t"] == 2).astype(int)

    def golden(side):
        path = (
            ROOT / "tests" / "r_parity" / "results" / "74_cic_R.json"
            if side == "R"
            else ROOT / "tests" / "stata_parity" / "results" / "74_cic_Stata.json"
        )
        rows = json.loads(path.read_text(encoding="utf-8"))["rows"]
        return {row["statistic"]: row["estimate"] for row in rows}

    stata, r = golden("Stata"), golden("R")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = sp.cic(
            df,
            y="y",
            group="treat",
            time="post",
            quantiles=[q / 10 for q in range(1, 10)],
            n_boot=2,
        )
    assert fit.estimate == pytest.approx(stata["cic_ATT"], rel=1e-12)
    assert _float_rank_att(*_cells(df)) == pytest.approx(r["cic_ATT"], rel=1e-12)
    for q, qte in zip(range(10, 100, 10), fit.detail["qte"]):
        assert qte == pytest.approx(r[f"qte_{q}"], rel=1e-12)


def _fit_deciles(df):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sp.cic(
            df,
            y="y",
            group="treat",
            time="post",
            quantiles=[q / 10 for q in range(1, 10)],
            n_boot=2,
        )


def test_qte_2_1_returns_the_truth_on_the_identity_panel(identity):
    r = json.loads((FIX / "cic_qte21_R.json").read_text(encoding="utf-8"))
    assert r["qte_version"] == "2.1.0"
    assert r["identity"]["att"] == 0
    assert r["identity"]["qtt"] == [0] * 9


def test_track_a_74_matches_qte_2_1():
    """With the rounding fixed upstream, R and StatsPAI agree on the ATT
    and every decile (the JSON keeps 15 significant digits)."""
    r = json.loads((FIX / "cic_qte21_R.json").read_text(encoding="utf-8"))
    df = pd.read_csv(ROOT / "tests" / "r_parity" / "data" / "74_cic.csv")
    df["post"] = (df["t"] == 2).astype(int)
    fit = _fit_deciles(df)
    assert r["probs"] == pytest.approx([q / 10 for q in range(1, 10)])
    assert fit.estimate == pytest.approx(r["track_a_74"]["att"], rel=1e-14)
    np.testing.assert_allclose(
        fit.detail["qte"].to_numpy(), r["track_a_74"]["qtt"], rtol=1e-14
    )
