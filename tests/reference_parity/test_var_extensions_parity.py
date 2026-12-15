"""VAR and VECM tools against Stata 18 (``fcast compute, dynamic()``,
``predict, stdp``) and R ``vars`` 1.6.1 / ``urca`` 1.3.4 / ``strucchange`` on
the same bytes (generators ``_generate_var_dynamic_Stata.do``,
``_generate_svec_urca.R`` and ``_generate_var_stability.R``)."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

F = Path(__file__).parent / "_fixtures"
D = pd.read_csv(F / "var_dynamic_data.csv").set_index("t")
S = D.loc[:120]
STATA = pd.read_csv(F / "var_dynamic_Stata.csv").set_index(["model", "stat"])
SVEC = json.loads((F / "svec_urca.json").read_text(encoding="utf-8"))
STAB = json.loads((F / "var_stability.json").read_text(encoding="utf-8"))
TRENDS = [("constant", "c"), ("rtrend", "rt"), ("rconstant", "rc")]
PQR = ["p", "q", "r"]


def _stata(model, stat, variable):
    t = STATA.loc[(model, stat)]
    return t[t["variable"] == variable].set_index("t")["value"]


def test_var_dynamic_forecast_matches_stata():
    fit = sp.var(S, ["a", "b"], lags=2)
    out = fit.forecast(10, param_uncertainty=True, dynamic=96)
    assert out.attrs["periods"] == list(range(96, 106))
    stdp = fit.predict("stdp")
    end = fit.forecast(5, param_uncertainty=True)
    for v in ("a", "b"):
        np.testing.assert_allclose(out[v], _stata("var", "fc", v), rtol=1e-9)
        np.testing.assert_allclose(end[v], _stata("var", "fcend", v), rtol=1e-9)
        # Stata has no standard errors from an origin inside the sample
        np.testing.assert_allclose(end[v + "_se"], _stata("var", "se", v), rtol=1e-9)
        ref = _stata("var", "stdp", v)
        np.testing.assert_allclose(stdp[v].loc[ref.index], ref, rtol=1e-9)


def test_varx_dynamic_forecast_matches_stata():
    """Origin 116: five periods with the exogenous values of the sample,
    three with the ones given."""
    fit = sp.var(S, ["a", "b"], lags=2, exog=["w"])
    out = fit.forecast(8, dynamic=116, exog=D.loc[121:123, ["w"]])
    stdp = fit.predict("stdp")
    for v in ("a", "b"):
        np.testing.assert_allclose(out[v], _stata("varx", "fc", v), rtol=1e-9)
        ref = _stata("varx", "stdp", v)
        np.testing.assert_allclose(stdp[v].loc[ref.index], ref, rtol=1e-9)


@pytest.mark.parametrize("stata, trend", TRENDS)
def test_vec_predictions_match_stata(stata, trend):
    model = "vec_" + stata
    fit = sp.vec(S, PQR, lags=2, rank=1, trend=trend)
    out = fit.forecast(10, dynamic=100)
    end = fit.forecast(5, sigma_df="unbiased")
    stdp, levels = fit.predict("stdp"), fit.predict("levels")
    ce = _stata(model, "ce", "_ce1")
    np.testing.assert_allclose(fit.predict("ce")["_ce1"].loc[ce.index], ce, atol=1e-11)
    for v in PQR:
        np.testing.assert_allclose(out[v], _stata(model, "fc", v), rtol=1e-9)
        np.testing.assert_allclose(end[v], _stata(model, "fcend", v), rtol=1e-9)
        np.testing.assert_allclose(end[v + "_se"], _stata(model, "se", v), rtol=1e-9)
        ref = _stata(model, "stdp", v)
        np.testing.assert_allclose(stdp["D_" + v].loc[ref.index], ref, rtol=1e-9)
        ref = _stata(model, "levels", v)
        np.testing.assert_allclose(levels[v].loc[ref.index], ref, rtol=1e-9)


def _zeros(*cells):
    out = np.full((3, 3), np.nan)
    for i, j in cells:
        out[i, j] = 0.0
    return out


@pytest.mark.parametrize(
    "name, trend", [("just", "c"), ("just_const", "rc"), ("just_trend", "rt")]
)
def test_svec_matches_vars(name, trend):
    """One transitory shock and one impact zero, just identified."""
    fit = sp.svec(
        sp.vec(S, PQR, lags=2, rank=1, trend=trend),
        short_run=_zeros((0, 1)),
        long_run=_zeros((0, 2), (1, 2), (2, 2)),
    )
    # vars iterates on the likelihood to conv.crit, here within 2e-9
    np.testing.assert_allclose(fit.short_run, SVEC[name]["SR"], atol=1e-8)
    np.testing.assert_allclose(fit.long_run, SVEC[name]["LR"], atol=1e-8)
    assert fit.overid is None


def test_overidentified_svec_matches_vars():
    fit = sp.svec(
        sp.vec(S, PQR, lags=2, rank=1),
        short_run=_zeros((2, 1)),
        long_run=_zeros((0, 1), (0, 2), (1, 2), (2, 2)),
    )
    ref = SVEC["over"]
    np.testing.assert_allclose(fit.short_run, ref["SR"], atol=1e-8)
    np.testing.assert_allclose(fit.long_run, ref["LR"], atol=1e-8)
    assert fit.overid["statistic"] == pytest.approx(ref["over"]["stat"], rel=1e-8)
    assert fit.overid["df"] == ref["over"]["df"]
    assert fit.overid["pvalue"] == pytest.approx(ref["over"]["p"], rel=1e-8)


def test_partly_restricted_cointegration_space_against_urca():
    """``urca::bh6lrtest`` evaluates the same hypothesis with the same
    degrees of freedom, but its iteration does not reach the maximum: the
    statistic grows when ``conv.val`` is tightened. A direct optimisation
    (``tests/test_vecm_extensions.py``) confirms the smaller value here."""
    data, H = D.loc[:120, PQR + ["a"]], np.array([[1, 0], [-1, 0], [1, 0], [0, 1.0]])
    out = sp.johansen_lrtest(data, rank=2, lags=1, beta=H, restricted_vectors=1)
    ref = SVEC["bh6"]["none"]
    assert out.df == ref["p"][1]
    assert out.statistic == pytest.approx(0.4997, abs=1e-4)
    assert out.statistic < ref["stat"]


@pytest.mark.parametrize(
    "name, trend, lags",
    [("const2", "c", 1), ("const3", "c", 2), ("trend2", "ct", 1), ("trend3", "ct", 2)],
)
def test_level_shift_date_and_critical_values_match_cajolst(name, trend, lags):
    """The date is the same; the critical values printed by ``urca`` are the
    published simulated ones, with fewer draws than ours. The statistics
    differ because ``cajolst`` removes other estimates of the deterministic
    terms (see the Notes of ``sp.coint_level_shift``)."""
    ref = SVEC["lst"][name]
    out = sp.coint_level_shift(S[PQR].reset_index(drop=True), lags=lags, trend=trend)
    assert out.break_date == ref["bp"] - 1
    ours = out.table[["cv10", "cv5", "cv1"]].to_numpy()
    np.testing.assert_allclose(ours, np.array(ref["cval"])[::-1], rtol=0.02)


TYPES = {
    "recursive-estimates": "RE",
    "moving-estimates": "ME",
    "ols-cusum": "OLS-CUSUM",
    "ols-mosum": "OLS-MOSUM",
    "recursive-cusum": "Rec-CUSUM",
    "recursive-mosum": "Rec-MOSUM",
    "score-cusum": "Score-CUSUM",
    "score-mosum": "Score-MOSUM",
}


@pytest.mark.parametrize("method", list(TYPES))
@pytest.mark.parametrize("model", ["var", "vec"])
def test_fluctuation_statistics_match_strucchange(model, method):
    """Equal after two known differences in the scale. ``strucchange``
    divides the recursive MOSUM by ``sum (w - mean w)^2 / (m - k)`` for the
    ``m`` recursive residuals, not by their variance; and it centres the
    least-squares residuals in the variance, which matters in the VECM
    equations because they have no constant."""
    if model == "var":
        fit = sp.var(S, ["a", "b"], lags=2)
        Y = fit._Y
    else:
        fit = sp.vec(S, PQR, lags=2, rank=1, trend="rc")
        Y = fit._dY
    out = fit.fluctuation_test(method)
    ref = STAB[model][TYPES[method]]
    X = fit._X
    n, k = X.shape
    e = Y - X @ np.linalg.lstsq(X, Y, rcond=None)[0]
    scale = np.ones(Y.shape[1])
    if method == "recursive-mosum":
        scale *= np.sqrt((n - 2 * k) / (n - k - 1))
    elif not method.startswith(("recursive-cusum", "score")):
        scale = np.sqrt((e**2).sum(0) / ((e - e.mean(0)) ** 2).sum(0))
    theirs = [ref[name]["stat"] for name in out.index]
    np.testing.assert_allclose(out["statistic"] * scale, theirs, rtol=1e-11)
    exact_law = method in ("recursive-cusum", "score-cusum")
    if exact_law or (model == "var" and "osum" not in method and method[0] != "m"):
        # elsewhere strucchange interpolates a table of upper quantiles
        theirs = [ref[name]["p"] for name in out.index]
        np.testing.assert_allclose(out["pvalue"], theirs, rtol=1e-6)
