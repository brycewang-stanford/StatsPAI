"""``sp.local_iv(parity='stata')`` against Stata ``mtefe`` 20190513.

Same CSV bytes: coefficients, effects, the 99-point curve and, for the
parametric models, every analytic standard error. The bound 1e-6 covers the
stopping rule of Stata's first stage (its predictions agree with ours to about
1e-7) and the evaluation grid of the semiparametric curve, which ``mtefe``
keeps in single precision. With both put into our code, everything agrees to
1e-9: ``test_the_gap_is_statas_first_stage_and_its_single_precision_grid``.
"""

import dataclasses
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
X = ["x", "w"]
POLY = {"method": "polynomial"}
SEMI = {"method": "semiparametric"}
SPECS = {
    "normal": {},
    "normal_robust": {"vce": "robust"},
    "normal_cluster": {"cluster": "g"},
    "polynomial2": {**POLY, "degree": 2},
    "logit": {**POLY, "degree": 1, "propensity": "logit", "vce": "robust"},
    "linear": {**POLY, "degree": 1, "propensity": "linear"},
    "semi": SEMI,
    "semi_bw": {**SEMI, "bandwidth": 0.3, "x_bandwidth": 0.2, "rescale": False},
    "semi_gauss": {**SEMI, "kernel": "gaussian", "local_degree": 3},
}
EFFECT = {
    "ate": "ATE",
    "att": "ATT",
    "atut": "ATU",
    "late": "LATE",
    "mprte1": "MPRTE1",
    "mprte2": "MPRTE2",
    "mprte3": "MPRTE3",
    "prte": "PRTE",
}


@pytest.fixture(scope="module")
def data():
    return pd.read_csv(FIX / "local_iv_mte.csv")


@pytest.fixture(scope="module")
def stata():
    out = pd.read_csv(FIX / "local_iv_mte_Stata.csv")
    out["se"] = pd.to_numeric(out["se"], errors="coerce")  # "." is missing
    return out


def _fit(data, spec):
    kwargs = {"parity": "stata", "policy": "prnew", **SPECS[spec]}
    inst, cov = "z", X
    if spec == "normal_cluster":
        inst, cov = ["z", "w"], ["x"]
        kwargs.pop("policy")
    return sp.local_iv(data, "y", "d", inst, cov, **kwargs)


def _not_reproduced(spec):
    """Documented in the Notes of ``sp.local_iv``."""
    if spec.startswith("semi"):
        return {"mprte1", "mprte2", "mprte3"}
    return {"mprte1"} if spec in ("logit", "linear") else set()


@pytest.mark.filterwarnings("ignore:local_iv")
@pytest.mark.parametrize("spec", list(SPECS))
def test_estimates_and_standard_errors(data, stata, spec):
    res = _fit(data, spec)
    want = stata[(stata["spec"] == spec) & (stata["stat"] == "b")].set_index("name")
    tol = {"rel": 1e-6, "abs": 1e-6}
    n_effects = n_curve = n_coef = 0
    for name, row in want.iterrows():
        block, term = name.split(":")
        if block == "effects":
            if term in _not_reproduced(spec):
                continue
            got = res.effects.loc[EFFECT[term]]
            n_effects += 1
        elif block == "mte":
            got = res.mte.iloc[n_curve].rename({"mte": "estimate"})
            assert term == f"u{round(100 * got['u'])}" or spec.startswith("semi")
            n_curve += 1
        else:
            label = {"p1": "k:u^1", "p2": "k:u^2"}.get(term, name)
            got = res.coefficients.loc[label]
            n_coef += 1
        # the slope at the thin end of the support magnifies the 1e-7 in p
        end = {"rel": 1e-5} if block == "mte" and spec == "semi" else tol
        assert got["estimate"] == pytest.approx(row["value"], **end), name
        if np.isfinite(row["se"]) and row["se"] > 0:
            assert got["se"] == pytest.approx(row["se"], **tol), name
    assert n_curve == len(res.mte) and n_coef == len(res.coefficients)
    assert n_effects >= 5
    if spec.startswith("semi"):
        assert np.isnan(res.effects["se"]).all()
    else:
        assert want["se"].notna().all()


@pytest.mark.filterwarnings("ignore:local_iv")
@pytest.mark.parametrize("spec", list(SPECS))
def test_the_gap_is_statas_first_stage_and_its_single_precision_grid(
    data, stata, spec, monkeypatch
):
    """``mtefe`` runs ``probit`` / ``logit`` at their default tolerance (the
    coefficients are in ``local_iv_first_stage_Stata.csv``) and evaluates
    ``lpoly`` at 0.01, 0.02, ... stored as floats."""
    from statspai.iv import _local_iv_core as core

    first = pd.read_csv(FIX / "local_iv_first_stage_Stata.csv", skipinitialspace=True)
    first = first.set_index(["model", "name"])["value"]
    converged, smooth = core.fit_propensity, core.local_polynomial

    def default_tolerance(d, H, link):
        stage = converged(d, H, link)
        if link == "linear":
            return stage
        b = first[link]
        index = b["_cons"] + sum(b[v] * data[v].to_numpy(float) for v in "xwz")
        p, f, df = core.link_functions(index, link)
        assert 1e-10 < np.abs(p - stage.p).max() < 1e-7
        return dataclasses.replace(stage, p=p, f=f, df=df)

    def float_grid(at, x, *args):
        if len(at) != len(x):
            at = np.asarray(at, np.float32).astype(float)
        return smooth(at, x, *args)

    monkeypatch.setattr(core, "fit_propensity", default_tolerance)
    monkeypatch.setattr(core, "local_polynomial", float_grid)
    res = _fit(data, spec)
    want = stata[(stata["spec"] == spec) & (stata["stat"] == "b")].set_index("name")
    curve = want[want.index.str.startswith("mte:")]
    np.testing.assert_allclose(res.mte["mte"], curve["value"], rtol=1e-9)
    for name, row in want.drop(curve.index).iterrows():
        block, term = name.split(":")
        if block == "effects":
            if term in _not_reproduced(spec):
                continue
            got = res.effects.loc[EFFECT[term]]
        else:
            label = {"p1": "k:u^1", "p2": "k:u^2"}.get(term, name)
            got = res.coefficients.loc[label]
        assert got["estimate"] == pytest.approx(row["value"], rel=1e-9), name
        if row["se"] > 0:
            assert got["se"] == pytest.approx(row["se"], rel=1e-9), name
    if not spec.startswith("semi"):
        np.testing.assert_allclose(res.mte["se"], curve["se"], rtol=1e-9)


@pytest.mark.parametrize("spec", ["normal", "normal_cluster", "polynomial2"])
def test_heterogeneity_tests(data, stata, spec):
    res = _fit(data, spec)
    want = stata[stata["spec"] == spec].set_index("stat")["value"]
    assert res.heterogeneity["observed"] == pytest.approx(want["p_X"], rel=1e-6)
    assert res.heterogeneity["essential"] == pytest.approx(want["p_U"], rel=1e-6)


def test_support_of_mtefe_is_the_range_of_the_treated(data, stata):
    want = stata[(stata["spec"] == "semi") & (stata["stat"] == "support")]["value"]
    np.testing.assert_allclose(_fit(data, "semi").mte["u"], want, atol=1e-12)
    common = sp.local_iv(data, "y", "d", "z", X, **SEMI)
    lo, hi = common.support
    assert common.mte["u"].min() >= lo and common.mte["u"].max() <= hi
    assert len(common.mte) == 89  # .08 to .96: untreated scores end at .966


def test_mtefe_shifts_the_density_in_its_semiparametric_mprte(data, stata):
    """The mechanism of the numbers that are not reproduced."""
    spec = stata[stata["spec"] == "semi"]
    weights = spec[spec["stat"] == "weightsmprte2"]["value"].to_numpy()
    from statspai.iv import _local_iv_core as core

    H = np.column_stack([data[X], np.ones(len(data)), data["z"]])
    p = core.fit_propensity(data["d"].to_numpy(float), H, "probit").p
    u = np.arange(1, 100) / 100
    share = np.array([((p > t - 0.005) & (p <= t + 0.005)).mean() for t in u])
    share = share / share.sum()
    # support starts at .08, yet its first weight is the density at .01
    np.testing.assert_allclose(weights, share[:92], atol=1e-12)
    curve = _fit(data, "semi").mte["mte"].to_numpy()
    b = spec[spec["stat"] == "b"].set_index("name")["value"]
    assert weights @ curve == pytest.approx(b["effects:mprte2"], abs=1e-6)
