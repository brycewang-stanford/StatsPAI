"""Multiway clustering, replicate weights, multi-cutoff RD kernels, copulas,
zero-inflation links, discrete-time hazards and Chow tests, by option value.

References: ``_fixtures/_generate_option_gaps_rest_R.R`` (sandwich 3.1.1,
survey 4.5, rdmulti 2.0.0, copula, pscl, stats::glm, strucchange 1.5.4).
Closed forms at 1e-9, maximum-likelihood fits at 1e-6 unless noted.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FX = Path(__file__).parent / "_fixtures"
R = json.loads((FX / "option_gaps_rest_R.json").read_text(encoding="utf-8"))


def _csv(name=""):
    return pd.read_csv(FX / f"option_gaps_rest{name}.csv")


@pytest.fixture(scope="module")
def df():
    return _csv()


def _close(ours, ref, tol=1e-9):
    np.testing.assert_allclose(np.asarray(ours, float), np.asarray(ref, float), tol)


@pytest.mark.parametrize("df_adjust", [True, False])
@pytest.mark.parametrize("psd_correct", [True, False])
def test_multiway_cluster_covariance(df, df_adjust, psd_correct):
    X = np.column_stack([np.ones(len(df)), df.x1, df.x2])
    e = df.y.to_numpy() - X @ np.linalg.lstsq(X, df.y.to_numpy(), rcond=None)[0]
    V = sp.multiway_cluster_vcov(
        X,
        e,
        [df.g.to_numpy(), df.h.to_numpy()],
        df_adjust=df_adjust,
        psd_correct=psd_correct,
    )
    _close(
        V,
        R[
            f"mw_{df_adjust}_{psd_correct}".replace("True", "TRUE").replace(
                "False", "FALSE"
            )
        ],
    )


REPLICATE = {
    "BRR": {},
    "Fay": dict(rho=0.3),
    "JK1": {},
    "JK2": {},
    "JKn": dict(rscales=np.linspace(0.5, 1.25, 16)),
    "bootstrap": {},
    "ACS": {},
    # ours is mse=True, the Census formula; R's default is the mean of the replicates
    "successive-difference": dict(mse=False),
    "other": dict(scale=0.2, rscales=np.ones(16)),
}


@pytest.mark.parametrize("combined", [True, False])
@pytest.mark.parametrize("kind", list(REPLICATE))
def test_replicate_weight_types(df, kind, combined):
    rw = df[[f"rw{i:02d}" for i in range(1, 17)]].to_numpy()
    if combined:
        rw = rw * df.w.to_numpy()[:, None]
    design = sp.svrepdesign(
        df,
        repweights=rw,
        weights="w",
        type=kind,
        combined_weights=combined,
        **REPLICATE[kind],
    )
    ours = []
    for fit in (sp.svymean("y", design), sp.svytotal("y", design)):
        ours += [np.ravel(fit.estimate)[0], np.ravel(fit.std_error)[0]]
    _close(ours, R[f"rep_{kind}_{str(combined).upper()}"])


@pytest.mark.parametrize("bandwidth", [None, 0.6])
@pytest.mark.parametrize("kernel", ["triangular", "uniform", "epanechnikov"])
def test_multi_cutoff_rd_kernels(kernel, bandwidth):
    kw = {} if bandwidth is None else dict(bandwidth=bandwidth)
    r = sp.multi_cutoff_rd(_csv("_rd"), "y", "x", cutoff_var="c", kernel=kernel, **kw)
    ref = R[f"rdmc_{kernel}_{'auto' if bandwidth is None else 'fixed'}"]
    cuts = r.cutoff_results
    _close([c["estimate"] for c in cuts], ref["coef"][:3], 1e-8)
    _close([c["se_robust"] ** 2 for c in cuts], ref["V"][:3], 1e-8)
    _close([c["weight"] for c in cuts], ref["W"][:3])
    _close(r.pooled_estimate, ref["coef"][3], 1e-8)


COPULA = {
    "ex": ("gaussian", "abc", dict(corr="exchangeable")),
    "un": ("gaussian", "abc", {}),
    "clayton": ("clayton", "ab", {}),
    "sclayton": ("clayton", "ab", dict(survival=True)),
    "gumbel": ("gumbel", "ab", {}),
    "sgumbel": ("gumbel", "ab", dict(survival=True)),
    "frank": ("frank", "ab", {}),
    "joe": ("joe", "ab", {}),
}


@pytest.mark.parametrize("method", ["mpl", "ifm"])
@pytest.mark.parametrize("key", list(COPULA))
def test_copula_fit(key, method):
    family, columns, kw = COPULA[key]
    kw = dict(kw)
    if method == "ifm":
        kw["margins"] = ["normal", "normal", "exponential"][: len(columns)]
    r = sp.copula_fit(_csv("_cop")[list(columns)], family, method, **kw)
    ref = R[f"cop_{method}"][key]
    # R differentiates the likelihood numerically: 5e-6 in the correlations,
    # nothing in the likelihood
    _close(np.ravel(r.params), ref[:-1], 5e-6)
    _close(r.loglik, ref[-1])


@pytest.mark.parametrize("dist,name", [("poisson", "poisson"), ("nb2", "negbin")])
@pytest.mark.parametrize("link", ["logit", "probit", "cloglog"])
def test_inflation_links(df, dist, name, link):
    r = sp.count_reg("cnt ~ x1", df, dist=dist, inflate=["x2"], inflate_link=link)
    ref = R[f"zi_{name}_{link}"]
    terms = ["Intercept", "x1", "inflate:Intercept", "inflate:x2"]
    # zeroinfl's optimizer leaves 1e-8 of a coefficient (absolute)
    np.testing.assert_allclose([r.params[t] for t in terms], ref["b"], atol=1e-7)
    _close(r.diagnostics["Log-Likelihood"], ref["ll"])
    if name == "negbin":
        _close(np.exp(-r.params["lnalpha"]), ref["theta"], 1e-6)


@pytest.mark.parametrize("constant", [True, False])
@pytest.mark.parametrize("baseline", [None, "log", "dummies"])
def test_discrete_hazard_baselines(baseline, constant):
    # without frailty: a complementary log-log regression on person-periods
    r = sp.discrete_hazard(
        "exit ~ x",
        _csv("_haz"),
        id="id",
        time="t",
        frailty="none",
        baseline=baseline,
        constant=constant,
    )
    ref = R[f"haz_{baseline or 'none'}_{str(constant).upper()}"]
    _close(r.params["x"], ref["x"], 1e-6)
    _close(r.log_likelihood, ref["ll"], 1e-9)


@pytest.mark.parametrize("point", [40, 60])
def test_chow_at_a_known_date(point):
    r = sp.structural_break(
        _csv("_ts"), "y", ["x1", "x2"], method="chow", candidates=[point]
    )
    _close([r.f_stats, r.p_values], R[f"chow_{point}"])


@pytest.mark.parametrize("trim", [0.1, 0.15, 0.25])
def test_sup_f_trimming(trim):
    r = sp.structural_break(
        _csv("_ts"), "y", ["x1", "x2"], method="sup-f", min_segment=trim
    )
    stat, p = R[f"supF_{trim}"]
    _close(r.sup_wald, stat)
    # our table of Hansen's coefficients is a simulation of its own
    assert r.p_values == pytest.approx(p, abs=0.01)
