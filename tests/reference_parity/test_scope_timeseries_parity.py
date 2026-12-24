"""Option grid of ``sp.arima``, ``sp.var`` / ``sp.irf`` and
``sp.local_projections`` vs Stata and R.

Estimates, standard errors, p-values and confidence limits on the same CSV
bytes (``scope_ts_data.csv``, 200 quarters).

References, frozen: ``scope_ts_Stata.csv`` / ``scope_ts_irf_Stata.csv``
(Stata 18 ``arima``, ``var``, ``irf``, ``lpirf``) by
``_generate_scope_ts_Stata.do``; ``scope_ts_R.json`` (``stats::arima``,
``vars::VAR``) by ``_generate_scope_ts_R.R``.

Tolerances. Least squares (VAR, local projections): 1e-9. ARIMA against
Stata and R: 3e-6 of a standard error on the coefficients and 3e-6 relative
on the SEs (observed 2.1e-6 and 1.2e-6). Ours are the maximum to 1e-7 standard
errors (``test_w5_causes_parity.py``, the likelihood rewritten with exact
derivatives), so the rest is the reference's search and its derivatives.
"""

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statspai as sp

from ._intervals import every_fit

#: every fit below also has its p-values and limits checked
_limits = every_fit(arima=None, local_projections=None)

FIX = Path(__file__).resolve().parent / "_fixtures"
RTOL = 1e-6
D = pd.read_csv(FIX / "scope_ts_data.csv")
R = json.loads((FIX / "scope_ts_R.json").read_text(encoding="utf-8"))
_S = pd.read_csv(FIX / "scope_ts_Stata.csv")
for _c in ("b", "se", "p", "lo", "hi"):
    _S[_c] = pd.to_numeric(_S[_c], errors="coerce")
S = {k: g.set_index("name") for k, g in _S.groupby("case")}
IRF = pd.read_csv(FIX / "scope_ts_irf_Stata.csv")


def _check(b, se, p, ci, ref, tol, ptol):
    rse = ref["se"].to_numpy()
    np.testing.assert_allclose((np.asarray(b) - ref["b"]) / rse, 0, atol=tol)
    np.testing.assert_allclose(se, rse, rtol=tol)
    # on the log scale: p goes down to 1e-180, where it magnifies z^2 times
    np.testing.assert_allclose(np.log(p), np.log(ref["p"]), rtol=ptol, atol=ptol)
    ci = np.asarray(ci, dtype=float)
    np.testing.assert_allclose((ci[:, 0] - ref["lo"]) / rse, 0, atol=5 * tol)
    np.testing.assert_allclose((ci[:, 1] - ref["hi"]) / rse, 0, atol=5 * tol)


# -- ARIMA -----------------------------------------------------------------------

#: name -> (call, our names -> Stata's)
MODELS = {
    "ar1": (dict(y="a", order=(1, 0, 0)), "const ar.L1"),
    "arma11": (dict(y="a", order=(1, 0, 1)), "const ar.L1 ma.L1"),
    "ar2": (dict(y="a", order=(2, 0, 0)), "const ar.L1 ar.L2"),
    "nocons": (dict(y="a", order=(1, 0, 1), trend="n"), "ar.L1 ma.L1"),
    "exog": (dict(y="a", order=(1, 0, 1), exog=["w"]), "w const ar.L1 ma.L1"),
    "sarma": (
        dict(y="a", order=(1, 0, 1), seasonal_order=(1, 0, 0, 4), exog=["w"]),
        "w const ar.L1 ma.L1 ar.S.L4",
    ),
    "d1drift": (dict(y="j", order=(1, 1, 1), trend="c"), "drift ar.L1 ma.L1"),
    "d1": (dict(y="j", order=(1, 1, 1)), "ar.L1 ma.L1"),
    "airline": (
        dict(y="i", order=(0, 1, 1), seasonal_order=(0, 1, 1, 4)),
        "ma.L1 ma.S.L4",
    ),
    "d1exog": (dict(y="j", order=(0, 1, 1), exog=["w"]), "w ma.L1"),
}


def _arima(model, **kw):
    spec, names = MODELS[model]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sp.arima(data=D, **spec, **kw), names.split()


@pytest.mark.parametrize("case", sorted(k for k in S if k.startswith("arima")))
def test_arima_matches_stata(case):
    _, model, method, vce = case.split(".")
    fit, names = _arima(
        model, vce=vce, method="statespace" if method == "ml" else "condition"
    )
    ref = S[case].drop(index="_ll")
    tail = ref.iloc[-1]  # sigma (ml) or sigma2 (condition), the last row
    ref = ref.iloc[:-1]
    assert len(ref) == len(names)
    b, se = fit.params[names].to_numpy(), fit.std_errors[names].to_numpy()
    if method == "ml":
        ci = fit.conf_int().loc[names].to_numpy()
        _check(b, se, fit.pvalues[names], ci, ref, 3e-6, 3e-5)
        s2, s2_se = tail["b"] ** 2, 2 * tail["b"] * tail["se"]
    else:
        np.testing.assert_allclose((b - ref["b"]) / ref["se"], 0, atol=3e-6)
        np.testing.assert_allclose(se, ref["se"], rtol=3e-6)
        s2, s2_se = tail["b"], tail["se"]
    assert fit.params["sigma2"] == pytest.approx(s2, rel=5e-6)
    assert fit.std_errors["sigma2"] == pytest.approx(s2_se, rel=5e-6)
    assert fit.log_likelihood == pytest.approx(S[case].loc["_ll", "b"], rel=1e-9)


@pytest.mark.parametrize("vce", ["opg", "oim", "robust"])
@pytest.mark.parametrize("model", ["ar1", "arma11", "ar2", "nocons", "exog"])
def test_innovations_likelihood_matches_stata(model, vce):
    fit, names = _arima(model, vce=vce, method="innovations_mle")
    ref = S[f"arima.{model}.ml.{vce}"].iloc[: len(names)]
    ci = fit.conf_int().loc[names]
    _check(
        fit.params[names],
        fit.std_errors[names],
        fit.pvalues[names],
        ci,
        ref,
        3e-6,
        3e-5,
    )


@pytest.mark.parametrize("case", sorted(R["arima"]))
def test_arima_matches_r(case):
    model, method = case.split(".")
    fit, _ = _arima(model, vce="oim", method={"ML": "statespace", "CSS": "css"}[method])
    r = R["arima"][case]
    ours = {"intercept": "const", "ar1": "ar.L1", "ar2": "ar.L2", "ma1": "ma.L1"}
    ours.update({"sar1": "ar.S.L4", "sma1": "ma.S.L4"})
    names = [ours.get(n, n) for n in r["names"]]
    rse = np.array([np.nan if v is None else v for v in r["se"]], dtype=float)
    scale = np.asarray(r["se_optim"], dtype=float)
    gap = (fit.params[names].to_numpy() - np.asarray(r["b"])) / scale
    np.testing.assert_allclose(gap, 0, atol=5e-6)
    # R's likelihood is undefined beyond the stationary region, so the
    # numerical Hessian of ``nocons.ML`` (AR root near one) does not exist
    if case != "nocons.ML":
        np.testing.assert_allclose(fit.std_errors[names], rse, rtol=5e-6)
    assert fit.params["sigma2"] == pytest.approx(r["sigma2"][0], rel=5e-6)
    # R starts the integration states from a N(0, 1e6 sigma2) prior, not a
    # diffuse one: 1e-5 on the log-likelihood of a differenced series
    diff = method == "ML" and MODELS[model][0]["order"][1] > 0
    tol = 2e-5 if diff else 1e-10
    assert fit.log_likelihood == pytest.approx(r["ll"][0], abs=tol)


# -- VAR ---------------------------------------------------------------------------

Y = ["y1", "y2", "y3"]


def _var(p, trend, exog, se_df, **kw):
    if exog:
        kw["exog"] = ["w"]
    return sp.var(D, Y, lags=p, trend=trend, se_df=se_df, **kw)


def _ours(name):
    """``y1:L2.y3`` -> ``y1:L2.y3``; Stata writes the first lag ``L.``."""
    eq, term = name.split(":")
    term = {"tt": "_trend"}.get(term, term)
    return f"{eq}:{term.replace('L.', 'L1.')}"


@pytest.mark.parametrize("case", sorted(k for k in S if k.startswith("var.")))
def test_var_matches_stata(case):
    _, trend, exog, p, se_df = case.split(".")
    fit = _var(
        int(p[1:]), trend, exog == "exog", {"stata": "stata", "dfk": "unbiased"}[se_df]
    )
    ref = S[case].drop(index="_ll")
    names = [_ours(n) for n in ref.index]
    assert sorted(names) == sorted(fit.params.index)
    ci = fit.conf_int().loc[names]
    _check(
        fit.params[names],
        fit.std_errors[names],
        fit.pvalues[names],
        ci,
        ref,
        1e-8,
        1e-7,
    )
    if se_df == "stata":
        assert fit.log_likelihood == pytest.approx(S[case].loc["_ll", "b"], rel=1e-11)


@pytest.mark.parametrize("case", ["isure", "noisure"])
def test_constrained_var_matches_stata(case):
    cns = ["[y1]L.y3 = 0", "[y3]L.y1 = 0"]
    fit = _var(2, "c", False, "stata", constraints=cns, isure=case == "isure")
    ref = S[f"varcns.{case}"].drop(index=["_ll", "y1:L.y3", "y3:L.y1"])
    names = [_ours(n) for n in ref.index]
    ci = fit.conf_int().loc[names]
    _check(
        fit.params[names],
        fit.std_errors[names],
        fit.pvalues[names],
        ci,
        ref,
        1e-6,
        1e-5,
    )


@pytest.mark.parametrize("case", sorted(R["var"]))
def test_var_matches_vars(case):
    kind, p = case.split(".")
    trend = {"const": "c", "none": "n", "both": "ct"}[kind]
    fit = _var(int(p), trend, False, "r")
    for eq in Y:
        r = R["var"][case][eq]
        # the origin of the trend differs, and with it the constant only
        keep = [
            i for i, n in enumerate(r["names"]) if not (kind == "both" and n == "const")
        ]
        ref_names = [r["names"][i] for i in keep]
        names = [{"const": "_cons", "trend": "_trend"}.get(n, n) for n in ref_names]
        names = [
            f"{eq}:L{n.split('.l')[1]}.{n.split('.l')[0]}" if ".l" in n else f"{eq}:{n}"
            for n in names
        ]
        for got, key in ((fit.params, "b"), (fit.std_errors, "se"), (fit.pvalues, "p")):
            want = np.asarray(r[key], dtype=float)[keep]
            np.testing.assert_allclose(got[names], want, rtol=1e-8, atol=1e-13)
        # confint() of vars' lm fits: t with the equation's residual df, the
        # distribution R's p-values above were computed on
        df = len(D) - int(p) - len(r["names"])
        b, se = (np.asarray(r[k], dtype=float)[keep] for k in ("b", "se"))
        for alpha in (0.05, 0.10):
            half = stats.t.ppf(1 - alpha / 2, df) * se
            got = fit.conf_int(alpha=alpha).loc[names].to_numpy(dtype=float)
            np.testing.assert_allclose(got[:, 0], b - half, rtol=1e-7, atol=1e-9)
            np.testing.assert_allclose(got[:, 1], b + half, rtol=1e-7, atol=1e-9)


#: Stata's ``irf table`` limits of the simple and orthogonalised response of
#: y2 to y1 at steps 1-4, as printed (six decimals): 95%, normal
_PRINTED = {
    "irf": (
        [0.029342, 0.110412, 0.068794, 0.023517],
        [0.281633, 0.395726, 0.320919, 0.218761],
    ),
    "oirf": (
        [0.108948, 0.177007, 0.098783, 0.025472],
        [0.399106, 0.483843, 0.385060, 0.263745],
    ),
    "cirf": (
        [0.029342, 0.172604, 0.263513, 0.305426],
        [0.281633, 0.644509, 0.943313, 1.14368],
    ),
    "coirf": (
        [0.294210, 0.512433, 0.644240, 0.696579],
        [0.758744, 1.20137, 1.55341, 1.79029],
    ),
}


@pytest.mark.parametrize("orthogonal,cumulative", [(0, 0), (1, 0), (0, 1), (1, 1)])
def test_impulse_response_limits_are_normal_at_statas_standard_errors(
    orthogonal, cumulative
):
    fit = _var(2, "c", False, "stata")
    out = sp.irf(
        fit,
        periods=8,
        orthogonal=bool(orthogonal),
        cumulative=bool(cumulative),
        ci="asymptotic",
    )
    col = "c" * cumulative + "o" * orthogonal + "irf"
    # single-precision .irf file
    kw = dict(rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(out["irf"]["y1 -> y2"], IRF[col], **kw)
    np.testing.assert_allclose(out["se"]["y1 -> y2"], IRF["std" + col], **kw)
    lo, hi = _PRINTED[col]
    # six significant digits are printed: half a unit of the last one
    np.testing.assert_allclose(out["lower"]["y1 -> y2"][1:5], lo, atol=6e-7)
    np.testing.assert_allclose(out["upper"]["y1 -> y2"][1:5], hi, rtol=5e-6)


# -- local projections ----------------------------------------------------------------


@pytest.mark.parametrize("case", sorted(k for k in S if k.startswith("lpirf")))
def test_local_projection_matches_lpirf(case):
    _, vce, dfk = case.split(".")
    kw = {"nw_lags": 3} if vce == "hac" else {}
    fit = sp.local_projections(
        D,
        "y1",
        "g",
        horizons=5,
        lags=2,
        endog_order=["y1"],
        common_sample=True,
        vce=vce,
        dfk=dfk == "dfk",
        **kw,
    )
    ref = S[case]
    ref = ref[ref.index.str.startswith("g:")]
    np.testing.assert_allclose(fit.irf, ref["b"], rtol=1e-9)
    np.testing.assert_allclose(fit.se, ref["se"], rtol=1e-9)
    half = ref["se"].to_numpy()
    np.testing.assert_allclose((fit.ci_lower - ref["lo"]) / half, 0, atol=1e-8)
    np.testing.assert_allclose((fit.ci_upper - ref["hi"]) / half, 0, atol=1e-8)


LPR = json.loads((FIX / "scope_lp_default_R.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    "case, kw",
    [("default", {}), ("nw2", {"nw_lags": 2}), ("control", {"controls": ["w"]})],
)
def test_default_local_projection_matches_lpirfs(case, kw):
    """No design option given: one automatic lag of outcome and shock, and
    Newey-West with round(1.5 H) lags at every horizon."""
    fit = sp.local_projections(D, "y1", "g", horizons=4, **kw)
    assert fit.method == "direct"
    np.testing.assert_allclose(fit.irf, LPR[case]["irf"], rtol=1e-9)
    np.testing.assert_allclose(fit.se, LPR[case]["se"], rtol=1e-9)
