"""R side of the balance tables, Mantel-Haenszel bounds, markups and the
plug-in lasso, first compared with Stata.

Reference: cobalt, CBPS, sensitivity2x2xk ``mhLS``, glmnet, hdm and base R.
``_fixtures/_generate_side_s3_design.R`` writes ``side_s3_design_R.json``.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
R = json.loads((FIX / "side_s3_design_R.json").read_text(encoding="utf-8"))
X = ["x1", "x2", "x3"]


def read(name):
    return pd.read_csv(FIX / name)


def close(ours, ref, rtol=1e-6, atol=1e-8):
    ours, ref = np.asarray(ours, float), np.asarray(ref, float)
    np.testing.assert_allclose(ours, ref, rtol=rtol, atol=atol)


@pytest.mark.parametrize("weights", ["equal", "treated", "control", "precision"])
def test_matched_set_balance_matches_r(weights):
    ref, d = R["sets"], read("te_balance_data.csv")
    got = sp.matched_set_balance(d, "d", X, strata="mset", set_weights=weights).table
    close(got["dx"], np.abs(ref["dx"]))
    close(got["sd"], ref["sd"])
    close(got["diff_after"], ref["diff"][weights])
    close(got["dxm"], np.abs(ref["diff"][weights]) / np.array(ref["sd"]))
    if weights == "precision":  # least squares with a dummy for every set
        close(got["diff_after"], ref["lm"])


@pytest.mark.parametrize("estimand", ["ATE", "ATT"])
@pytest.mark.parametrize("model", ["logit", "probit"])
def test_tebalance_matches_cobalt(model, estimand):
    """The raw columns and the weighted differences are cobalt's. For the
    weighted variances cobalt divides by the reliability weights, Stata and
    we by the rescaled number of rows less one; the ratio of the two is a
    function of the weights alone."""
    ref, d = R["ipw"][f"{model}_{estimand}"], read("te_balance_data.csv")
    res = sp.tebalance(d, "d", X, ps_model=model, estimand=estimand)
    close(res.table["smd_raw"], ref["raw"])
    close(res.table["variance_ratio_raw"], ref["vr"])
    close(res.table["smd_weighted"], ref["smd"])
    close(res.table["variance_ratio_weighted"], ref["vrw"])
    scale = np.divide(ref["vrw"], ref["cobalt_vrw"])
    close(scale, scale[0], rtol=1e-9)
    w, t = np.asarray(res.weights, float), d["d"].to_numpy() == 1
    n = len(d) / w.sum()

    def factor(v):  # reliability divisor over ours, both for the sum of squares
        return (v.sum() - (v**2).sum() / v.sum()) / (v.sum() - 1 / n)

    close(scale[0], factor(w[t]) / factor(w[~t]))
    close([res.overid["chi2"], res.overid["pvalue"]], [ref["chi2"], ref["p"]])


def test_tebalance_multivalued_and_cbps():
    d = read("te_balance_data.csv")
    res = sp.tebalance(d, "m", X)
    for g, ref in zip((1, 2), R["ipw"]["multi"]):
        close(res.table.loc[g]["smd_raw"], ref["raw"])
        close(res.table.loc[g]["smd_weighted"], ref["smd"])
        close(res.table.loc[g]["variance_ratio_weighted"], ref["vrw"])
    # CBPS's continuously updated J times N; its optimiser stops 4e-7 (relative)
    # above the minimum
    chi2 = sp.tebalance(d, "d", X).overid["chi2"]
    assert chi2 == pytest.approx(R["ipw"]["cbps"], rel=1e-5)
    assert chi2 <= R["ipw"]["cbps"]


@pytest.mark.parametrize("case", ["strata", "pooled", "pairs"])
def test_mhbounds_matches_mhls(case):
    """mhLS gives the noncentral hypergeometric mean and variance; the lower
    bound is the same function with the two rows exchanged."""
    ref = np.array(R["mh"][case])
    d = read("mhbounds_pairs.csv" if case == "pairs" else "mhbounds_data.csv")
    strata = {"strata": "s", "pooled": None, "pairs": "pair"}[case]
    support = None if case == "pairs" else "sup"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # rows without an outcome
        got = sp.mhbounds(
            d, "y", "d", strata, gamma=[1.25, 1.5, 2.0, 3.0], support=support
        ).detail
    cols = ["Gamma", "Q_mh_plus", "Q_mh_minus", "p_mh_plus", "p_mh_minus"]
    close(got[cols + ["E_plus", "E_minus"]], ref, atol=1e-12)
    if case == "strata":  # mhLS(correction = TRUE) itself, where A > E
        close(got["p_mh_plus"][:2], R["mh"]["corrected"][:2])


def test_markup_matches_r():
    """The elasticity is the first-stage coefficient of labour: lm with a
    cubic in (k, m)."""
    ref, d = R["markup"], read("prodest_panel.csv")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = sp.levinsohn_petrin(
            d, output="y", free="l", state="k", proxy="m", panel_id="id",
            time="year", polynomial_degree=3,
        )  # fmt: skip
    close(fit.coef["l"], ref["theta"])
    r = pd.DataFrame({k: ref[k] for k in ("id", "year", "mu", "mu0")})
    for corrected, column in ((True, "mu"), (False, "mu0")):
        mu = sp.markup(
            fit, revenue="y", input_cost="l", flexible_input="l", correct_eta=corrected
        )
        both = fit.sample[["id", "year"]].assign(ours=mu.to_numpy())
        both = both.merge(r, on=["id", "year"])
        assert len(both) == len(fit.sample) == 2084
        close(both["ours"], both[column])


@pytest.mark.parametrize("vce", ["robust", "iid"])
@pytest.mark.parametrize("design", ["a", "b", "c"])
def test_lasso_linear_plugin_matches_glmnet(design, vce):
    """glmnet with the penalty loadings of the plug-in iteration. hdm::rlasso
    has the same penalty; its loadings come from another iteration."""
    ref = R["lasso"][design]
    d = read(f"stata_lasso_{design}.csv")
    x = [c for c in d if c[0] == "x"]
    z = [c for c in d if c[0] == "z"] or None
    fit = sp.lasso_linear(d, "y", x, unpenalized=z, vce=vce)
    close(fit.penalty, ref[vce]["lambda"])
    if vce == "robust":
        close(fit.penalty, ref["hdm_lambda"])
    assert [c for c in fit.params.index if c[0] == "x"] == ref[vce]["x"]
    close(fit.params[ref[vce]["x"]], ref[vce]["b"])


@pytest.mark.parametrize("design", ["a", "c"])
def test_lasso_linear_path_matches_glmnet(design):
    ref = R["lasso"][design]["path"]
    d = read(f"stata_lasso_{design}.csv")
    x = [c for c in d if c[0] == "x"]
    fit = sp.lasso_linear(d, "y", x, selection="none", lambda_=ref["lambda"])
    close(fit.path["nonzero"], ref["df"])
    close(fit.path["bic"], ref["bic"])
    for j, lam in enumerate(ref["lambda"]):
        got = fit.select(lambda_=lam).params.reindex(["Intercept", *x]).fillna(0)
        np.testing.assert_allclose(got, np.array(ref["b"])[:, j], rtol=0, atol=1e-12)
