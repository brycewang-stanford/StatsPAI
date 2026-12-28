"""Reference parity: ``sp.qdid(method="ddid2")`` vs R qte 2.1.0 ``ddid``.

The distributional DiD of Callaway, Li and Oka (2018). qte 2.0.0 renamed
``ddid2`` to ``ddid`` and 2.1.0 removed the old name. Each control unit
``j`` gives the counterfactual ``(y01_j - y00_j) + Q10(F00(y00_j))``; the QTT
is ``Q11(tau)`` minus the type-1 quantile of those values, and the ATT that
qte reports is ``mean(y11)`` minus their mean.

The construction comes from the paper and the qte help pages; it was matched
to black-box output only (qte is GPL; its source was not read).

Fixture: ``_fixtures/qte21_ddid_R.json`` from ``_generate_qte21_ddid_R.R``
on the lalonde panel (1975 -> 1978, earnings with many zeros) and the
continuous ``qte21_synth_panel.csv`` (period 2 -> 3). Point estimates are
deterministic, so the gate is 1e-10 relative to the curve's scale (observed:
1.2e-15 lalonde, 5.6e-16 synth). qte's standard errors are bootstrap draws,
so they are compared as two estimates of one number (2,000 draws in R, 1,000
here; ``qte21_ddid_se_R.json``) and the gate is Monte Carlo error. The qte 1.3.1 ``ddid2`` convention
(``quantile_type=7``) is pinned in ``test_qdid_qte131_parity.py``.
"""

from __future__ import annotations

import json
import pathlib
import warnings

import numpy as np
import pandas as pd
import pytest

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    import statspai as sp

from statspai.exceptions import DataInsufficient, MethodIncompatibility

_FIX = pathlib.Path(__file__).parent / "_fixtures"
REL = 1e-10

# (csv, pre, post)
CASES = {
    "lalonde": ("qte_lalonde_panel.csv", 1975, 1978),
    "synth": ("qte21_synth_panel.csv", 2, 3),
}


@pytest.fixture(scope="module")
def rjson():
    return json.loads((_FIX / "qte21_ddid_R.json").read_text(encoding="utf-8"))


def two_period(case: str) -> pd.DataFrame:
    csv, pre, post = CASES[case]
    df = pd.read_csv(_FIX / csv)
    if case == "lalonde":
        df = pd.DataFrame(
            {"id": df["id"], "per": df["year"], "y": df["re"], "treat": df["treat"]}
        )
    two = df[df["per"].isin([pre, post])].copy()
    two["post"] = (two["per"] == post).astype(int)
    return two


def _fit(df: pd.DataFrame, **kw):
    base = dict(y="y", group="treat", time="post", id="id", method="ddid2", n_boot=2)
    base.update(kw)
    return sp.qdid(df, **base)


def _assert_close(ours: np.ndarray, ref: np.ndarray) -> None:
    scale = max(1.0, float(np.max(np.abs(ref))))
    dev = float(np.max(np.abs(ours - ref)))
    assert dev <= REL * scale, f"max |diff| {dev:.3g} on scale {scale:.3g}"


def test_fixture_records_qte_210(rjson):
    assert rjson["_meta"]["qte_version"] == "2.1.0"


@pytest.mark.parametrize("case", sorted(CASES))
def test_ddid2_type1_matches_qte_210(rjson, case):
    res = _fit(two_period(case), quantiles=list(rjson["probs"]), quantile_type=1)
    _assert_close(res.effects, np.asarray(rjson[case]["qtt"], dtype=float))
    assert res.ate == pytest.approx(rjson[case]["att"], rel=REL)
    assert res.model_info["method"] == "ddid2"
    assert res.model_info["quantile_type"] == 1


@pytest.mark.parametrize("seed", [11, 12, 13])
def test_ddid2_bootstrap_se_agrees_with_qte_210(seed):
    """Two bootstrap estimates of the same standard errors.

    An SE from B draws has relative Monte Carlo error of about
    ``sqrt(1 / (2 B))``; for 1,000 draws here and 2,000 in R the ratio has
    one of about 2.7%, more in the tail quantiles. The gate is 12%
    (observed: at most 6.4% over four seeds with 2,000 draws).
    """
    ref = json.loads((_FIX / "qte21_ddid_se_R.json").read_text(encoding="utf-8"))
    assert ref["biters"] == 2000
    res = _fit(two_period("synth"), quantiles=ref["probs"], n_boot=1000, seed=seed)
    _assert_close(res.effects, np.asarray(ref["qtt"], dtype=float))
    np.testing.assert_allclose(res.se / np.asarray(ref["se"]), 1.0, atol=0.12)


def test_ddid2_none_means_type1(rjson):
    two = two_period("lalonde")
    probs = list(rjson["probs"])
    a = _fit(two, quantiles=probs)
    b = _fit(two, quantiles=probs, quantile_type=1)
    np.testing.assert_array_equal(a.effects, b.effects)
    assert a.model_info["quantile_type"] == 1


def test_ddid2_recovers_a_location_shift_exactly():
    """Known truth: controls shift by c, treated by c + delta.

    With equal arm sizes and distinct pre-period values, Q10(F00(.)) runs
    over every treated pre-period order statistic once, so the
    counterfactual sample is y10 + c and the QTT is delta at every tau.
    """
    rng = np.random.default_rng(7)
    n, c, delta = 60, 0.8, 1.7
    y00, y10 = rng.normal(0, 1, n), rng.normal(0.5, 2, n)
    rows = []
    for i in range(n):
        rows += [(i, 0, 0, y00[i]), (i, 0, 1, y00[i] + c)]
        rows += [(n + i, 1, 0, y10[i]), (n + i, 1, 1, y10[i] + c + delta)]
    df = pd.DataFrame(rows, columns=["id", "treat", "post", "y"])
    res = _fit(df, quantiles=[0.1, 0.3, 0.5, 0.7, 0.9])
    np.testing.assert_allclose(res.effects, delta, rtol=0, atol=1e-12)
    assert res.ate == pytest.approx(delta, abs=1e-12)


def test_ddid2_zero_when_treated_copy_controls():
    """Identical arms: the counterfactual is y01 itself, so QTT = ATT = 0."""
    two = two_period("synth")
    ctrl = two[two["treat"] == 0]
    copy = ctrl.assign(id=ctrl["id"] + 10_000, treat=1)
    df = pd.concat([ctrl, copy], ignore_index=True)
    res = _fit(df, quantiles=list(np.linspace(0.05, 0.95, 19)))
    tol = 1e-14 * float(np.max(np.abs(df["y"])))  # (y01 - y00) + y00 rounding
    np.testing.assert_allclose(res.effects, 0.0, rtol=0, atol=tol)
    assert res.ate == pytest.approx(0.0, abs=tol)


def test_ddid2_row_order_does_not_matter(rjson):
    two = two_period("synth")
    shuffled = two.sample(frac=1.0, random_state=3)
    probs = list(rjson["probs"])
    np.testing.assert_array_equal(
        _fit(two, quantiles=probs).effects, _fit(shuffled, quantiles=probs).effects
    )


def test_ddid2_needs_id():
    with pytest.raises(MethodIncompatibility, match="needs id="):
        sp.qdid(two_period("synth"), y="y", group="treat", time="post", method="ddid2")


@pytest.mark.parametrize("method", ["qdid", "mdid", "cic"])
def test_id_rejected_by_other_methods(method):
    with pytest.raises(MethodIncompatibility, match="id= is used by method='ddid2'"):
        sp.qdid(
            two_period("synth"),
            y="y",
            group="treat",
            time="post",
            id="id",
            method=method,
        )


def test_ddid2_rejects_unbalanced_panel():
    """qte 2.1.0 ddid recycles vectors here (with an R warning) and returns
    numbers; we refuse instead."""
    two = two_period("synth")
    drop = two["id"].isin([1, 2, 300]) & (two["post"] == 1)
    with pytest.raises(DataInsufficient, match="3 of 400 unit"):
        _fit(two[~drop])


def test_ddid2_rejects_time_varying_group():
    two = two_period("synth")
    two.loc[(two["id"] == 1) & (two["post"] == 1), "treat"] = 1
    with pytest.raises(MethodIncompatibility, match="changes within a unit"):
        _fit(two)


def test_ddid2_rejects_duplicate_rows():
    two = two_period("synth")
    with pytest.raises(MethodIncompatibility, match="duplicated"):
        _fit(pd.concat([two, two.head(1)], ignore_index=True))


def test_ddid2_rejects_non_binary_time():
    two = two_period("synth")
    with pytest.raises(MethodIncompatibility, match="0/1"):
        _fit(two, time="per")
