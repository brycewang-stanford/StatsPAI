"""Heterogeneous panels and cross-section dependence vs R plm and Stata.

``sp.pcdtest``, ``sp.cortab``, ``sp.cips``, ``sp.xtmg`` and ``sp.xtrc``
against frozen references on the same CSV bytes.

References
----------
* ``_fixtures/panel_het_R.json`` from ``_generate_panel_het_R.R`` (R 4.5.2,
  plm 2.6.7): ``pcdtest``, ``cortab``, ``cipstest``, ``pmg``, ``pcce``,
  ``pooltest``, ``pvcm(model = "random")``.
* ``_fixtures/panel_het_Stata.json`` from ``_generate_panel_het_Stata.do``
  (Stata 18 MP with ``set type double``): official ``xtrc``; SSC ``xtmg``
  1.0.1, ``xtdcce2`` 4.7, ``pescadf`` 1.0.3, ``xtcd2`` 4.1.
* Data: ``_fixtures/panel_het.csv`` (12 x 15, column ``unb`` marks the
  unbalanced sample), ``panel_het_rw.csv`` (10 x 25), ``panel_het_swamy.csv``
  (10 x 30), written once with ``%.17g`` by ``_generate_panel_het_data.py``.

Tolerances
----------
Every compared quantity is a correlation, an OLS fit of at most 15 rows per
unit, or an average of those, in double precision on all three sides.
``RTOL = 1e-9`` leaves room for the order of summation and for LAPACK
differences between platforms (observed on macOS Accelerate: below 4e-14
for every number). Tail probabilities are compared at 1e-6: at 1e-32 the
normal tail is evaluated by different routines.

Conventions the numbers depend on
---------------------------------
* ``xtmg(method="cce_pooled")``: on an unbalanced panel ``plm::pcce`` and
  ``xtdcce2`` scale the pooled CCE variance differently (rows and
  ``min(T_i)^2`` against each unit's own ``T_i``). ``cce_scaling="plm"``
  (default) and ``"unit"`` give the two; the coefficients are identical and
  on a balanced panel so are the standard errors.
* ``xtmg(trend=True)``: Stata ``xtmg, trend`` codes the trend with another
  origin, so its intercept (and the intercept's standard error) differ; the
  slopes and the trend coefficient are the same numbers. The intercept is
  compared with plm only.
* ``xtrc``: ``delta="xtrc"`` (default) is Stata's ``Sigma`` (the
  between-unit covariance of the OLS slopes, no subtraction);
  ``delta="swamy"`` is plm's ``pvcm`` (Swamy's ``S - mean(V_i)`` when that
  is positive definite).
* ``cips``: the statistic is the untruncated average of the CADF t ratios
  (plm ``truncated = FALSE``). ``pescadf`` always censors unit t ratios at
  Pesaran's bounds; on this panel one ratio (trend, three lags) is below
  the lower bound, and censoring ours there reproduces ``pescadf``. The
  bound (-6.42 with a trend) is read off ``pescadf``'s own output:
  ``10 * tbar - sum(other nine ratios) = -6.4199999999994``.
* p-values of ``cips`` are simulated by StatsPAI for the panel at hand and
  have no deterministic reference (plm and ``pescadf`` interpolate a
  table); ``test_pcdtest_cips_parity.py`` screens the simulated critical
  values against Pesaran's table.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

_FIX = Path(__file__).parent / "_fixtures"
R = json.loads((_FIX / "panel_het_R.json").read_text(encoding="utf-8"))
ST = json.loads((_FIX / "panel_het_Stata.json").read_text(encoding="utf-8"))

RTOL = 1e-9  # closed-form double arithmetic on every side (observed < 4e-14)
PTOL = 1e-6  # tail areas down to 1e-32
F = "y ~ x1 + x2"
KW = {"id": "id", "time": "t"}


def _read(name: str) -> pd.DataFrame:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # pandas deprecates the keyword
        return pd.read_csv(_FIX / name, float_precision="round_trip")


@pytest.fixture(scope="module")
def het() -> pd.DataFrame:
    return _read("panel_het.csv")


@pytest.fixture(scope="module")
def unb(het) -> pd.DataFrame:
    return het[het["unb"] == 1].reset_index(drop=True)


@pytest.fixture(scope="module")
def rw() -> pd.DataFrame:
    return _read("panel_het_rw.csv")


@pytest.fixture(scope="module")
def swamy() -> pd.DataFrame:
    return _read("panel_het_swamy.csv")


def _ring(n: int) -> np.ndarray:
    w = np.zeros((n, n))
    for i in range(n):
        w[i, (i - 1) % n] = w[i, (i + 1) % n] = 0.5
    return w


def _close(actual, expected, rtol=RTOL):
    np.testing.assert_allclose(np.asarray(actual, float), expected, rtol=rtol)


def test_fixture_versions():
    assert R["versions"]["plm"] == "2.6.7"
    assert ST["versions"]["stata"] == "18"


# --------------------------------------------------------------------------
# sp.pcdtest
# --------------------------------------------------------------------------

_PCD = [
    (block, test)
    for block in ("formula_unbalanced", "series", "series_unbalanced", "local")
    for test in R["pcdtest"][block]
]


@pytest.mark.parametrize("block, test", _PCD)
def test_pcdtest_matches_plm(het, unb, block, test):
    ref = R["pcdtest"][block][test]
    if block == "formula_unbalanced":
        r = sp.pcdtest(unb, formula=F, test=test, **KW)
    elif block == "series":
        r = sp.pcdtest(het, "y", test=test, **KW)
    elif block == "series_unbalanced":
        r = sp.pcdtest(unb, "y", test=test, **KW)
    else:
        r = sp.pcdtest(het, "y", test=test, w=_ring(12), **KW)
    _close(r.statistic, ref["statistic"])
    if ref["pvalue"] is None:  # rho and absrho are descriptive
        assert r.pvalue is None
    else:
        _close(r.pvalue, ref["pvalue"], PTOL)


def test_pcdtest_on_cce_residuals_matches_plm(het):
    cm = sp.xtmg(het, F, method="cce", **KW)
    r = sp.pcdtest(het, cm.model_info["resid"], **KW)
    ref = R["pcdtest"]["cmg_residuals"]["cd"]
    # residuals of twelve 15-row regressions with six regressors: 1e-8
    _close(r.statistic, ref["statistic"], 1e-8)
    _close(r.pvalue, ref["pvalue"], 1e-8)


def test_pcdtest_cd_matches_stata_xtcd2(het):
    r = sp.pcdtest(het, "y", **KW)
    _close(r.statistic, ST["xtcd2_y_balanced"]["cd"])


# --------------------------------------------------------------------------
# sp.cortab
# --------------------------------------------------------------------------


def test_cortab_matches_plm(het):
    tab = sp.cortab(het, "y", group="region", **KW)
    assert list(tab.index) == ["a", "b", "c"] == list(tab.columns)
    _close(tab.to_numpy(), np.array(R["cortab"]["matrix"]))


# --------------------------------------------------------------------------
# sp.cips
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "key", [k for k in R["cips"] if not k.startswith("cmg_residuals")]
)
def test_cips_statistic_matches_plm(rw, key):
    kind, lags = key.split("_")
    r = sp.cips(rw, "x", type=kind, lags=int(lags), reps=0, **KW)
    _close(r.statistic, R["cips"][key]["statistic"])


def test_cips_on_cce_residuals_matches_plm(het):
    cm = sp.xtmg(het, F, method="cce", **KW)
    r = sp.cips(het, cm.model_info["resid"], type="none", lags=1, reps=0, **KW)
    _close(r.statistic, R["cips"]["cmg_residuals_none_1"]["statistic"], 1e-8)


@pytest.mark.parametrize("key", [k for k in ST["pescadf"] if k != "trend_3"])
def test_cips_statistic_matches_stata_pescadf(rw, key):
    # includes lags(0), which plm's cipstest refuses
    kind, lags = key.split("_")
    r = sp.cips(rw, "x", type=kind, lags=int(lags), reps=0, **KW)
    _close(r.statistic, ST["pescadf"][key])


def test_cips_truncation_is_the_only_gap_to_pescadf(rw):
    """pescadf censors unit t ratios; sp.cips (and plm by default) do not."""
    r = sp.cips(rw, "x", type="trend", lags=3, reps=0, **KW)
    _close(r.statistic, R["cips"]["trend_3"]["statistic"])
    t = r.individual_stats.to_numpy()
    assert (t < -6.42).sum() == 1
    _close(np.clip(t, -6.42, None).mean(), ST["pescadf"]["trend_3"])


# --------------------------------------------------------------------------
# sp.xtmg
# --------------------------------------------------------------------------

_PMG = {"mg": "mg", "dmg": "dmg", "cmg": "cce"}
_NAMES = {"(Intercept)": "Intercept", "_cons": "Intercept"}


def _ours(name: str) -> str:
    name = _NAMES.get(name, name)
    return name[:-4] + "_bar" if name.endswith(".bar") else name


@pytest.mark.parametrize(
    "block, model",
    [(b, m) for b in R["pmg"] for m in R["pmg"][b]],
)
def test_xtmg_matches_plm_pmg(het, unb, block, model):
    ref = R["pmg"][block][model]
    data = unb if block.startswith("unbalanced") else het
    r = sp.xtmg(data, F, method=_PMG[model], trend=block.endswith("trend"), **KW)
    assert list(r.params.index) == [_ours(n) for n in ref["names"]]
    _close(r.params, ref["coef"])
    _close(r.std_errors, ref["se"])


@pytest.mark.parametrize("block", list(R["pcce"]))
def test_xtmg_cce_pooled_matches_plm_pcce(het, unb, block):
    ref = R["pcce"][block]
    data = unb if block.startswith("unbalanced") else het
    r = sp.xtmg(data, F, method="cce_pooled", trend=block.endswith("trend"), **KW)
    assert list(r.params.index) == ref["names"]
    _close(r.params, ref["coef"])
    _close(r.std_errors, ref["se"])


def test_xtmg_pooltest_matches_plm(het):
    pool = sp.xtmg(het, F, **KW).model_info["pooltest"]
    for which in ("pooled", "within"):
        ref = R["pooltest"][which]
        _close(pool[which]["F"], ref["F"])
        assert (pool[which]["df1"], pool[which]["df2"]) == (ref["df1"], ref["df2"])
        _close(pool[which]["p"], ref["p"], PTOL)


@pytest.mark.parametrize(
    "key, method, trend, names",
    [
        ("xtmg_mg_balanced", "mg", False, ["x1", "x2", "Intercept"]),
        ("xtmg_mg_unbalanced", "mg", False, ["x1", "x2", "Intercept"]),
        # Stata's trend has another origin: intercept not comparable
        ("xtmg_mg_trend_balanced", "mg", True, ["x1", "x2", "trend"]),
        ("xtmg_mg_trend_unbalanced", "mg", True, ["x1", "x2", "trend"]),
        (
            "xtmg_cce_balanced",
            "cce",
            False,
            ["x1", "x2", "y_bar", "x1_bar", "x2_bar", "Intercept"],
        ),
        ("xtdcce2_mg_balanced", "cce", False, ["x1", "x2"]),
    ],
)
def test_xtmg_matches_stata_xtmg_and_xtdcce2(het, unb, key, method, trend, names):
    ref = ST[key]
    data = unb if key.endswith("unbalanced") else het
    r = sp.xtmg(data, F, method=method, trend=trend, **KW)
    k = len(names)  # Stata lists the constant last; the fixture keeps e(b) order
    _close(r.params[names], ref["coef"][:k])
    _close(r.std_errors[names], ref["se"][:k])


@pytest.mark.parametrize("sample", ["balanced", "unbalanced"])
def test_xtmg_cce_pooled_unit_scaling_matches_stata_xtdcce2(het, unb, sample):
    ref = ST[f"xtdcce2_pooled_{sample}"]
    data = unb if sample == "unbalanced" else het
    r = sp.xtmg(data, F, method="cce_pooled", cce_scaling="unit", **KW)
    _close(r.params[["x1", "x2"]], ref["coef"])
    _close(r.std_errors[["x1", "x2"]], ref["se"])


# --------------------------------------------------------------------------
# sp.xtrc
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "key, formula",
    [
        ("xtrc_swamy", "y ~ x"),
        ("xtrc_het_balanced", F),
        ("xtrc_het_unbalanced", F),
    ],
)
def test_xtrc_matches_stata_xtrc(het, unb, swamy, key, formula):
    ref = ST[key]
    data = {"xtrc_swamy": swamy, "xtrc_het_balanced": het}.get(key, unb)
    r = sp.xtrc(data, formula, **KW)
    names = [_ours(n) for n in ref["names"]]
    _close(r.params[names], ref["coef"])
    _close(r.std_errors[names], ref["se"])
    _close(r.model_info["chi2_constancy"], ref["chi2_c"])
    assert r.model_info["df_constancy"] == ref["df_chi2c"]


@pytest.mark.parametrize(
    "key, formula",
    [("swamy", "y ~ x"), ("het_balanced", F), ("het_unbalanced", F)],
)
def test_xtrc_swamy_delta_matches_plm_pvcm(het, unb, swamy, key, formula):
    ref = R["pvcm"][key]
    data = {"swamy": swamy, "het_balanced": het}.get(key, unb)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # fallback to S is announced
        r = sp.xtrc(data, formula, delta="swamy", **KW)
    assert list(r.params.index) == [_ours(n) for n in ref["names"]]
    _close(r.params, ref["coef"])
    _close(r.std_errors, ref["se"])
    if key == "swamy":  # S - mean(V_i) is positive definite here
        assert r.model_info["delta_used"] == "swamy"
        _close(r.model_info["delta"].to_numpy(), np.array(ref["Delta"]))


def test_xtrc_collinear_unit_matches_plm_pvcm(het):
    d = het.assign(z=np.where(het["id"] == 3, 1.0, het["x2"]))
    ref = R["pvcm"]["collinear_unit"]
    with pytest.warns(UserWarning, match="cannot estimate every coefficient"):
        r = sp.xtrc(d, "y ~ x1 + z", delta="swamy", **KW)
    _close(r.params[["Intercept", "x1", "z"]], ref["coef"])
    _close(r.std_errors[["Intercept", "x1", "z"]], ref["se"])
