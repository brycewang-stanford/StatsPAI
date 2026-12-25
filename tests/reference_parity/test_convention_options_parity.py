"""Options that switch to the definition of Stata, of R or of the paper.

Reference values: ``_generate_convention_options_Stata.do`` (Stata 18 MP) and
``_generate_convention_options_R.R`` (spdep, nonnest2, sphet), both on
``convention_options_data.csv``.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import MethodIncompatibility
from statspai.timeseries._critvals import fuller_cv

FIX = Path(__file__).resolve().parent / "_fixtures"
DATA = pd.read_csv(FIX / "convention_options_data.csv")
STATA = pd.read_csv(FIX / "convention_options_Stata.csv").set_index("key")["value"]
R = json.loads((FIX / "convention_options_R.json").read_text(encoding="utf-8"))
MODELS = {"quad": "y ~ x1 + x1sq + x2 + d", "plain": "y ~ x1 + x2 + d"}
WEIGHTS = {
    "none": {},
    "aw": {"weights": "w"},
    "pw": {"weights": "w", "weights_as": "sampling"},
}


# ---------------------------------------------------- estat ovtest, rhs
@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("wt", WEIGHTS)
def test_ovtest_rhs_is_stata(model, wt):
    """x1sq is the square of x1: Stata keeps the power and drops x1sq."""
    fit = sp.regress(MODELS[model], DATA, **WEIGHTS[wt])
    out = sp.estat(fit, "ovtest", rhs=True, version="stata", print_results=False)
    ref = {s: STATA[f"ovtest_{model}_{wt}_{s}"] for s in ("F", "df", "df_r", "p")}
    assert (out["df1"], out["df2"]) == (ref["df"], ref["df_r"])
    if (model, wt) == ("quad", "pw"):
        # Five nearly collinear powers of x1: Stata inverts X'WX and loses
        # digits (4.6292800). The exact value, from rational arithmetic on the
        # same single-precision powers, is 4.6292206.
        np.testing.assert_allclose(out["statistic"], 4.629220608206224, rtol=1e-7)
        assert abs(out["statistic"] / ref["F"] - 1) < 2e-5
        return
    np.testing.assert_allclose(out["statistic"], ref["F"], rtol=1e-6)
    np.testing.assert_allclose(out["pvalue"], ref["p"], rtol=1e-5)


def test_ovtest_rhs_default_keeps_the_fitted_model():
    """The default tests the added powers against the model as fitted: the
    square of x1 is already in it, so it is not one of the restrictions."""
    fit = sp.regress(MODELS["quad"], DATA)
    out = sp.estat(fit, "ovtest", rhs=True, powers=4, print_results=False)
    assert out["df1"] == 7 and out["df2"] == STATA["ovtest_quad_none_df_r"]
    X = np.column_stack([np.ones(len(DATA)), DATA[["x1", "x1sq", "x2", "d"]]])
    a, b = DATA.x1 / 12, DATA.x2 / 10
    wide = np.column_stack([X, a**3, a**4, b**2, b**3, b**4, a**6, a**8])
    y = DATA.y.to_numpy()
    rss = [
        np.sum((y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]) ** 2) for Z in (X, wide)
    ]
    f = (rss[0] - rss[1]) / 7 / (rss[1] / out["df2"])
    np.testing.assert_allclose(out["statistic"], f, rtol=1e-6)


# ------------------------------------------------------------- dfuller
CV_KEYS = [k for k in STATA.index if k.startswith("dfuller")]


def test_fuller_table_is_stata():
    for key in CV_KEYS:
        _, case, n, level = key.split("_")
        got = fuller_cv({"n": "nc"}.get(case, case), int(level), int(n))
        np.testing.assert_allclose(got, STATA[key], rtol=1e-12, err_msg=key)


@pytest.mark.parametrize("trend", ["n", "c", "ct"])
@pytest.mark.parametrize("n", [20, 51, 180])
def test_unitroot_fuller_critical_values(trend, n):
    walk = DATA["walk"].iloc[:n]
    out = sp.unitroot(walk, lags=0, trend=trend, critical_values="fuller")
    for level in (1, 5, 10):
        key = f"dfuller_{trend}_{out.n_obs}_{level}"
        np.testing.assert_allclose(
            out.critical_values[f"{level}%"], STATA[key], rtol=1e-12
        )
    base = sp.unitroot(walk, lags=0, trend=trend, critical_values="mackinnon")
    assert (out.statistic, out.pvalue) == (base.statistic, base.pvalue)
    assert out.reject == (out.statistic < out.critical_values["5%"])


@pytest.mark.parametrize("kw", [{"test": "pp"}, {"test": "dfgls"}, {"test": "kpss"}])
def test_fuller_table_is_for_adf_only(kw):
    with pytest.raises(MethodIncompatibility, match="ADF"):
        sp.unitroot(DATA["walk"], critical_values="fuller", **kw)
    with pytest.raises(MethodIncompatibility, match="critical_values"):
        sp.unitroot(DATA["walk"], critical_values="table")


# --------------------------------------------------- spdep::localmoran
@pytest.mark.parametrize("ddof", [0, 1])
@pytest.mark.parametrize("conditional", [True, False])
def test_moran_local_mlvar(ddof, conditional):
    w = sp.knn_weights(DATA[["lon", "lat"]].to_numpy(), k=5)
    w.transform = "R"
    out = sp.moran_local(
        DATA["y"], w, permutations=0, conditional=conditional, ddof=ddof
    )
    ref = R["moran"][f"ddof{ddof}_{'conditional' if conditional else 'total'}"]
    for ours, theirs in {"Is": "I", "E_Is": "E", "Var_Is": "V", "Z_Is": "Z"}.items():
        np.testing.assert_allclose(out[ours], ref[theirs], rtol=1e-9, err_msg=ours)
    np.testing.assert_allclose(out["p_norm"], ref["p"], rtol=1e-8)
    with pytest.raises(ValueError, match="ddof"):
        sp.moran_local(DATA["y"], w, permutations=0, ddof=2)


# ------------------------------------------------ nonnest2::vuongtest
def test_vuong_divisor_n():
    m1 = sp.poisson("count ~ x1", data=DATA)
    m2 = sp.poisson("count ~ x2 + d", data=DATA)
    out = sp.vuong(m1, m2, ddof=0)
    np.testing.assert_allclose(out["statistic"], R["vuong"]["statistic"], rtol=1e-6)
    one_sided = min(R["vuong"]["p_model1"], R["vuong"]["p_model2"])
    np.testing.assert_allclose(out["pvalue"], 2 * one_sided, rtol=1e-6)
    n = len(DATA)
    np.testing.assert_allclose(
        out["statistic"], sp.vuong(m1, m2)["statistic"] * np.sqrt(n / (n - 1))
    )
    with pytest.raises(MethodIncompatibility, match="ddof"):
        sp.vuong(m1, m2, ddof=2)


# ------------------------------------------------------- sphet::spreg
@pytest.mark.parametrize("style", ["W", "B"])
def test_sem_gmm_sphet(style):
    w = sp.knn_weights(DATA[["lon", "lat"]].to_numpy(), k=5).sparse.toarray() > 0
    w = w / (5.0 if style == "W" else 8.0)
    data = DATA.assign(z=DATA["y"] + 0.6 * w @ DATA["y"].to_numpy())
    kw = {"data": data, "formula": "z ~ x1 + x2 + d", "row_normalize": False}
    out = sp.sem_gmm(w, method="sphet", **kw)
    ref_b, ref_V = np.array(R["sphet"][style]["b"]), np.array(R["sphet"][style]["V"])
    np.testing.assert_allclose(out.params, ref_b, rtol=1e-6)
    np.testing.assert_allclose(out.std_errors, np.sqrt(np.diag(ref_V)), rtol=1e-6)
    scale = np.sqrt(np.outer(np.diag(ref_V), np.diag(ref_V)))
    V = out.model_info["vcov"].to_numpy()
    np.testing.assert_allclose(V / scale, ref_V / scale, atol=1e-6)
    # ... and it is neither of the two other estimators.
    for method in ("kp", "gs2sls"):
        other = sp.sem_gmm(w, method=method, **kw).params["lambda"]
        assert abs(other - out.params["lambda"]) > 1e-4


def test_sem_gmm_sphet_is_homoskedastic():
    w = sp.knn_weights(DATA[["lon", "lat"]].to_numpy(), k=5)
    with pytest.raises(MethodIncompatibility, match="i.i.d."):
        sp.sem_gmm(w, data=DATA, formula="y ~ x1", method="sphet", robust="het")
    with pytest.raises(MethodIncompatibility, match="'gs2sls'"):
        sp.sarar_gmm(w, data=DATA, formula="y ~ x1", method="sphet")


# ---------------------------------------------------------- nl, delta()
def _change_of_slope(p, d):
    x = d["lat"] - p["c"]
    return p["b1"] * x * (x < 0) + p["b2"] * x * (x > 0) + p["b0"]


@pytest.mark.filterwarnings("ignore::statspai.exceptions.ConvergenceWarning")
@pytest.mark.parametrize("vce", ["ols", "robust"])
def test_nls_forward_differences_at_a_kink(vce):
    start = {k: STATA[f"nl_{vce}_b_{k}"] for k in ("b1", "b2", "b0")}
    start["c"] = 0.377639  # the lat of one row: a kink of the sum of squares
    kw = {"start": start, "y": "y", "vce": vce}
    out = sp.nls(_change_of_slope, DATA, differences="forward", **kw)
    np.testing.assert_allclose(
        out.diagnostics["Residual SS"], STATA[f"nl_{vce}_rss"], rtol=1e-10
    )
    for k in start:
        np.testing.assert_allclose(out.params[k], STATA[f"nl_{vce}_b_{k}"], rtol=1e-6)
        np.testing.assert_allclose(
            out.std_errors[k], STATA[f"nl_{vce}_se_{k}"], rtol=1e-6, err_msg=k
        )
    # Central differences average the two one-sided derivatives there.
    central = sp.nls(_change_of_slope, DATA, **kw)
    assert abs(central.std_errors["c"] / out.std_errors["c"] - 1) > 1e-4


def test_nls_forward_differences_on_a_smooth_function():
    fit = {
        d: sp.nls(
            "y ~ {a} + {b}*exp({c}*lat)", DATA, start={"c": 0.5}, differences=d
        ).std_errors
        for d in ("central", "forward")
    }
    np.testing.assert_allclose(fit["forward"], fit["central"], rtol=1e-4)
    with pytest.raises(MethodIncompatibility, match="differences"):
        sp.nls("y ~ {a} + {b}*lat", DATA, differences="backward")
