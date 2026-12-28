"""Reference parity: ``quantile_type=`` of ``sp.qdid`` / ``sp.panel_qtet`` vs R qte.

qte 2.1.0 (CRAN, November 2026) replaced the two-period ``QDiD`` / ``MDiD`` /
``panel.qtet`` with the group-time ``qdid`` / ``mdid`` / ``panel_qtt`` and
changed their quantiles from R type 7 to type 1. ``qdid`` also changed its
construction: each treated pre-period outcome ``y`` is mapped to
``y + Q01(F10(y)) - Q00(F10(y))`` and the QTT compares quantiles of that
counterfactual sample. That is the default of ``sp.qdid`` since 1.64.0;
``sp.panel_qtet`` keeps the type-7 rule of qte 1.3.1
(``test_panel_qtet_parity.py``).

The 2.1.0 behaviour was reconstructed from help pages and black-box output
only (the package is GPL; its source was not read).

Fixture: ``_fixtures/qte21_R.json`` from ``_generate_qte21_R.R`` (qte 2.1.0),
on ``qte_lalonde_panel.csv`` (earnings with many zeros) and
``qte21_synth_panel.csv`` (continuous, 140 treated / 260 control, a scale
effect). Point estimates are deterministic, so the gate is 1e-10 relative to
the curve's scale (observed: 4.7e-16 for qdid, 3.4e-16 for panel_qtt).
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

from statspai.exceptions import MethodIncompatibility
from statspai.qte._core import quantile_type1

_FIX = pathlib.Path(__file__).parent / "_fixtures"
REL = 1e-10

# (csv, tmin2, tmin1, t)
CASES = {
    "lalonde": ("qte_lalonde_panel.csv", 1974, 1975, 1978),
    "synth": ("qte21_synth_panel.csv", 1, 2, 3),
}


@pytest.fixture(scope="module")
def rjson():
    return json.loads((_FIX / "qte21_R.json").read_text(encoding="utf-8"))


def _panel(case: str) -> pd.DataFrame:
    path = _FIX / CASES[case][0]
    df = pd.read_csv(path)
    if case == "lalonde":
        df = pd.DataFrame(
            {"id": df["id"], "per": df["year"], "y": df["re"], "treat": df["treat"]}
        )
    return df


def _two_period(case: str) -> pd.DataFrame:
    _, _, pre, post = CASES[case]
    df = _panel(case)
    two = df[df["per"].isin([pre, post])].copy()
    two["post"] = (two["per"] == post).astype(int)
    return two


def _assert_close(ours: np.ndarray, ref: np.ndarray) -> None:
    scale = max(1.0, float(np.max(np.abs(ref))))
    dev = float(np.max(np.abs(ours - ref)))
    assert dev <= REL * scale, f"max |diff| {dev:.3g} on scale {scale:.3g}"


def test_fixture_records_qte_210(rjson):
    assert rjson["_meta"]["qte_version"] == "2.1.0"


@pytest.mark.parametrize("case", sorted(CASES))
def test_qdid_type1_matches_qte_210(rjson, case):
    probs = list(rjson["probs"])
    res = sp.qdid(
        _two_period(case),
        y="y",
        group="treat",
        time="post",
        quantiles=probs,
        n_boot=2,
    )  # quantile_type=1 is the default
    _assert_close(res.effects, np.asarray(rjson[case]["qdid"], dtype=float))
    assert res.model_info["quantile_type"] == 1


@pytest.mark.parametrize("case", sorted(CASES))
def test_panel_qtet_type1_matches_qte_210(rjson, case):
    _, tmin2, tmin1, t = CASES[case]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # lalonde mass points
        res = sp.panel_qtet(
            _panel(case),
            y="y",
            treat="treat",
            unit="id",
            time="per",
            t=t,
            tmin1=tmin1,
            tmin2=tmin2,
            quantiles=list(rjson["probs"]),
            se="none",
            quantile_type=1,
        )
    _assert_close(res.effects, np.asarray(rjson[case]["panel_qtt"], dtype=float))
    assert res.model_info["quantile_type"] == 1


@pytest.mark.parametrize("case", sorted(CASES))
def test_mdid_type1_matches_qte_210(rjson, case):
    res = sp.qdid(
        _two_period(case),
        y="y",
        group="treat",
        time="post",
        quantiles=list(rjson["probs"]),
        n_boot=2,
        method="mdid",
    )
    _assert_close(res.effects, np.asarray(rjson[case]["mdid"], dtype=float))
    assert res.model_info["method"] == "mdid"
    assert "MDiD" in res.method


def test_mdid_shift_equivariant_conventions():
    """Under None / 7 the shifted-sample quantile is Q10(tau) + delta."""
    two = _two_period("synth")
    taus = np.array([0.1, 0.5, 0.9])

    def cell(tr: int, post: int) -> np.ndarray:
        m = (two["treat"] == tr) & (two["post"] == post)
        return two.loc[m, "y"].to_numpy(float)

    delta = cell(0, 1).mean() - cell(0, 0).mean()
    want = np.quantile(cell(1, 1), taus) - np.quantile(cell(1, 0), taus) - delta
    res = sp.qdid(
        two,
        y="y",
        group="treat",
        time="post",
        quantiles=list(taus),
        n_boot=2,
        method="mdid",
        quantile_type=7,
    )
    np.testing.assert_allclose(res.effects, want, rtol=0, atol=1e-12)
    # the mean of the shifted sample is the mean-DiD counterfactual
    assert res.ate == pytest.approx(
        cell(1, 1).mean() - cell(1, 0).mean() - delta, abs=1e-12
    )


@pytest.mark.parametrize("case", sorted(CASES))
def test_mdid_210_is_a_type1_mean_shift(rjson, case):
    """The 2.1.0 construction, written out with the shared helper."""
    _, _, pre, post = CASES[case]
    two = _two_period(case)

    def cell(tr: int, per: int) -> np.ndarray:
        return two.loc[(two["treat"] == tr) & (two["per"] == per), "y"].to_numpy(float)

    probs = np.asarray(rjson["probs"], dtype=float)
    cf = cell(1, pre) + cell(0, post).mean() - cell(0, pre).mean()
    ours = quantile_type1(cell(1, post), probs) - quantile_type1(cf, probs)
    _assert_close(ours, np.asarray(rjson[case]["mdid"], dtype=float))


def test_conventions_part_on_mass_points(rjson):
    """On zero-heavy earnings the three qdid conventions give different curves."""
    probs = list(rjson["probs"])
    two = _two_period("lalonde")
    fits = {
        qt: sp.qdid(
            two,
            y="y",
            group="treat",
            time="post",
            quantiles=probs,
            n_boot=2,
            quantile_type=qt,
        ).effects
        for qt in (None, 7, 1)
    }
    assert np.max(np.abs(fits[1] - fits[7])) > 1e3
    assert np.max(np.abs(fits[None] - fits[7])) > 1e2


def test_qdid_type7_matches_qte_131():
    """quantile_type=7 is the formula of qte 1.3.1 QDiD, to machine precision.

    ``None``, the default through 1.63, differs from it by up to ~152 on
    this fixture; see test_qdid_parity.py.
    """
    ref_json = json.loads((_FIX / "qte_panel_R.json").read_text(encoding="utf-8"))
    assert ref_json["_meta"]["qte_version"] == "1.3.1"
    ref = np.asarray(ref_json["qdid_nocov"]["qte"], dtype=float)
    res = sp.qdid(
        _two_period("lalonde"),
        y="y",
        group="treat",
        time="post",
        quantiles=list(ref_json["qdid_nocov"]["probs"]),
        n_boot=2,
        quantile_type=7,
    )
    _assert_close(res.effects, ref)


def test_panel_qtet_type7_is_the_default():
    df = _panel("synth")
    kw = dict(
        y="y",
        treat="treat",
        unit="id",
        time="per",
        t=3,
        tmin1=2,
        tmin2=1,
        quantiles=[0.25, 0.5, 0.75],
        se="none",
    )
    np.testing.assert_array_equal(
        sp.panel_qtet(df, **kw).effects,
        sp.panel_qtet(df, quantile_type=7, **kw).effects,
    )


def test_quantile_type1_order_statistics():
    """Smallest order statistic with ECDF >= p, exact multiples included."""
    x = np.array([5.0, 1.0, 3.0, 2.0, 4.0])
    got = quantile_type1(x, np.array([0.01, 0.2, 0.21, 0.6, 3 / 5, 1.0]))
    np.testing.assert_array_equal(got, [1.0, 1.0, 2.0, 3.0, 3.0, 5.0])
    # k / m rescaled to another sample size: 0.3 * 10 rounds to 3.0000000000000004
    y = np.arange(1.0, 11.0)
    assert quantile_type1(y, np.array([0.1 * 3]))[0] == 3.0


@pytest.mark.parametrize("bad", [2, 4, "1", True, 7.5])
def test_bad_quantile_type_raises(bad):
    two = _two_period("synth")
    with pytest.raises(MethodIncompatibility, match="quantile_type"):
        sp.qdid(two, y="y", group="treat", time="post", quantile_type=bad)
    with pytest.raises(MethodIncompatibility, match="quantile_type"):
        sp.panel_qtet(
            _panel("synth"),
            y="y",
            treat="treat",
            unit="id",
            time="per",
            t=3,
            tmin1=2,
            tmin2=1,
            se="none",
            quantile_type=bad,
        )


def test_panel_qtet_rejects_none():
    with pytest.raises(MethodIncompatibility, match="quantile_type"):
        sp.panel_qtet(
            _panel("synth"),
            y="y",
            treat="treat",
            unit="id",
            time="per",
            t=3,
            tmin1=2,
            tmin2=1,
            se="none",
            quantile_type=None,
        )


def test_quantile_type_with_cic_raises():
    with pytest.raises(
        MethodIncompatibility, match="method='qdid', 'mdid' or 'ddid2' only"
    ):
        sp.qdid(
            _two_period("synth"),
            y="y",
            group="treat",
            time="post",
            method="cic",
            quantile_type=7,
        )


def test_mass_points_are_announced():
    """60% of the treated earn nothing in 1975, so they share one rank."""
    from statspai.exceptions import AssumptionWarning

    kw = dict(y="y", group="treat", time="post", n_boot=2)
    with pytest.warns(AssumptionWarning, match="share one value"):
        res = sp.qdid(_two_period("lalonde"), **kw)
    assert res.model_info["tie_fraction_max"] > 0.2
    with warnings.catch_warnings():
        warnings.simplefilter("error", AssumptionWarning)
        sp.qdid(_two_period("synth"), **kw)
        sp.qdid(_two_period("lalonde"), quantile_type=7, **kw)
