"""sp.mte against Stata ``mtefe`` (separate approach, polynomial MTR), on a
frozen fixture.

Reference. Stata 18 MP with ``mtefe`` (Andresen, SSC, version 20190513):
``mtefe y (d = z1 z2), separate polynomial(K) link(L) trimsupport(0)
vce(robust)``. ``_fixtures/_generate_mte_Stata.do`` wrote
``_fixtures/mte_Stata.csv`` (one number per row at ``%24.17g``). No Stata
runs at test time.

Data. ``_fixtures/mte_mtefe.csv`` (1,500 rows, two instruments, no
covariates), written by ``_fixtures/_generate_mte_data.py``. The column
``balanced`` marks 1,446 rows with as many treated as untreated.

Why no covariates. ``mtefe`` restricts the model to ``x'b_d + k_d(p)``;
``sp.mte`` interacts every polynomial term with the covariates. Without
covariates the two are the same estimator: least squares of the outcome on
a polynomial in the propensity score, arm by arm.

What maps to what.

* ``k0: p0j`` is ``theta0[j]`` and ``k: pj`` is ``theta1[j] - theta0[j]``;
  ``mte: u1 .. u99`` is the curve at 0.01 .. 0.99.
* ``beta1-beta0: _cons`` is the ATE, the exact integral of the curve.
  ``effects: ate`` is the mean of the 99 curve points instead.
* ``effects: att`` / ``atut`` are weighted sums of the 99 curve points with
  the weights in ``e(weightsatt)`` / ``e(weightsatut)``. Those weights are
  proportional to ``P(p > u)`` and ``P(p <= u)`` on the grid but do not
  sum to one (1.0004 and 0.9996 on the full sample). ``sp.mte`` integrates
  the polynomial exactly, ``E[int_0^P MTE] / E[P]``. The test rebuilds
  mtefe's two numbers from our curve and its weights to show that the
  curve is the same, and checks our exact value against fine quadrature.
  ``integration="grid"`` returns mtefe's three effects.
* ``e(iv)`` is two-stage least squares with the instruments themselves;
  ``late_2sls`` uses the fitted propensity score as the instrument. They
  are the same number under a linear first stage, which is compared.

Standard errors. Both are heteroskedasticity-robust with the propensity
score taken as given. ``sp.mte`` scales each arm by ``n_d / (n_d - K - 1)``;
mtefe scales both by ``N / (N - 2K - 2)``. On the balanced sample the two
factors are equal and every standard error is compared as is; on the full
sample the coefficient standard errors are compared after converting the
factor, which is the only difference.

Tolerances.

* Linear and probit first stage: 1e-8 relative (observed 1e-12 and 1e-10).
* Logit first stage: mtefe fits it with ``logit`` at Stata's default
  convergence tolerance, which stops three iterations in, 1e-7 short of
  the maximum on these data. The fixture records Stata's own default and
  tightly converged coefficients; ``sp.mte``'s propensity score matches
  the converged one to 1e-10. The logit rows are therefore held to 5e-6
  (degree 1 and 2) and 2e-4 (degree 3, where the cubic basis amplifies the
  first-stage gap): the reference is the imprecise side. Given Stata's own
  first-stage coefficients the logit rows agree to 1e-8 like the others
  (``test_logit_rows_agree_given_statas_first_stage``).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
U = np.arange(1, 100) / 100
LINK = {"logit": "logit", "probit": "probit", "lpm": "linear"}
CASES = [
    "all_logit_k1",
    "all_logit_k2",
    "all_logit_k3",
    "bal_logit_k1",
    "bal_logit_k2",
    "bal_logit_k3",
    "all_probit_k2",
    "bal_probit_k2",
    "all_lpm_k2",
    "bal_lpm_k2",
]


def _tol(case: str) -> float:
    """Relative tolerance of a case; see the module docstring."""
    _, link, k = case.split("_")
    if link != "logit":
        return 1e-8
    return 2e-4 if k == "k3" else 5e-6


@pytest.fixture(scope="module")
def ref():
    tab = pd.read_csv(FIX / "mte_Stata.csv", float_precision="round_trip")
    num = tab[~tab["key"].str.startswith("version_")]
    return dict(zip(num["key"], num["value"].astype(float)))


@pytest.fixture(scope="module")
def data():
    return pd.read_csv(FIX / "mte_mtefe.csv", float_precision="round_trip")


def _fit(data, case, **kw):
    sample, link, k = case.split("_")
    sub = data if sample == "all" else data[data["balanced"] == 1]
    return sp.mte(
        "y",
        "d",
        ["z1", "z2"],
        data=sub,
        poly_degree=int(k[1:]),
        propensity_model=LINK[link],
        trim=0.0,
        u_grid=U,
        **kw,
    )


def test_fixture_records_the_reference_version():
    tab = pd.read_csv(FIX / "mte_Stata.csv")
    ver = tab[tab["key"].str.startswith("version_")].set_index("key")["text"]
    assert ver["version_mtefe"].startswith("*! mtefe 20190513")


@pytest.mark.parametrize("case", CASES)
def test_coefficients_curve_and_ate_match_mtefe(ref, data, case):
    res = _fit(data, case)
    tol = _tol(case)
    K = res.poly_degree
    assert res.n_obs == ref[f"{case}_N"]
    k0 = [ref[f"{case}_b_k0__p0{j}"] for j in range(1, K + 1)]
    np.testing.assert_allclose(res.theta0[1:, 0], k0, rtol=tol)
    k = [ref[f"{case}_b_k__p{j}"] for j in range(1, K + 1)]
    np.testing.assert_allclose((res.theta1 - res.theta0)[1:, 0], k, rtol=tol)
    curve = [ref[f"{case}_b_mte__u{j}"] for j in range(1, 100)]
    np.testing.assert_allclose(res.mte_curve["mte"], curve, rtol=tol)
    # the exact integral of the curve ...
    assert res.ate == pytest.approx(ref[f"{case}_b_beta1-beta0___cons"], rel=tol)
    # ... and mtefe's "ate", the mean of the 99 grid points
    assert res.mte_curve["mte"].mean() == pytest.approx(
        ref[f"{case}_b_effects__ate"], rel=tol
    )


@pytest.mark.parametrize("case", [c for c in CASES if c.startswith("bal")])
def test_robust_standard_errors_match_on_the_balanced_sample(ref, data, case):
    res = _fit(data, case)
    tol = _tol(case)
    K = res.poly_degree
    k0 = [ref[f"{case}_se_k0__p0{j}"] for j in range(1, K + 1)]
    np.testing.assert_allclose(res.theta0_se[1:, 0], k0, rtol=tol)
    # the arms are disjoint samples: the variance of a difference is the sum
    k = [ref[f"{case}_se_k__p{j}"] for j in range(1, K + 1)]
    ours = np.sqrt(res.theta1_se[1:, 0] ** 2 + res.theta0_se[1:, 0] ** 2)
    np.testing.assert_allclose(ours, k, rtol=tol)
    curve = [ref[f"{case}_se_mte__u{j}"] for j in range(1, 100)]
    np.testing.assert_allclose(res.mte_curve["se"], curve, rtol=tol)
    assert res.ate_se == pytest.approx(ref[f"{case}_se_beta1-beta0___cons"], rel=tol)


@pytest.mark.parametrize("case", [c for c in CASES if c.startswith("all")])
def test_standard_errors_differ_by_the_degrees_of_freedom_factor_only(ref, data, case):
    res = _fit(data, case)
    tol = _tol(case)
    K = res.poly_degree
    n1 = int(round(res.treated_share * res.n_obs))
    n0 = res.n_obs - n1
    pooled = res.n_obs / (res.n_obs - 2 * (K + 1))
    c1 = pooled / (n1 / (n1 - K - 1))
    c0 = pooled / (n0 / (n0 - K - 1))
    k0 = [ref[f"{case}_se_k0__p0{j}"] for j in range(1, K + 1)]
    np.testing.assert_allclose(res.theta0_se[1:, 0] * np.sqrt(c0), k0, rtol=tol)
    k = [ref[f"{case}_se_k__p{j}"] for j in range(1, K + 1)]
    ours = np.sqrt(c1 * res.theta1_se[1:, 0] ** 2 + c0 * res.theta0_se[1:, 0] ** 2)
    np.testing.assert_allclose(ours, k, rtol=tol)
    # unconverted, the gap is the factor: below 1e-3, not zero
    plain = res.theta0_se[1:, 0] / np.asarray(k0) - 1
    assert np.all(np.abs(plain - (1 / np.sqrt(c0) - 1)) < 10 * tol)


@pytest.mark.parametrize("case", [c for c in CASES if "logit" in c])
def test_logit_rows_agree_given_statas_first_stage(ref, data, case, monkeypatch):
    """The second stage at mtefe's own propensity score: its default-tolerance
    ``logit`` coefficients are the whole gap of the logit rows."""
    import importlib

    from scipy.special import expit

    module = importlib.import_module("statspai.iv.mte")
    sample = case.split("_")[0]
    b = {v: ref[f"{sample}_logit_default_{v}"] for v in ("z1", "z2", "_cons")}

    def stata_logit(D, Z, model="logit"):
        assert model == "logit"
        sub = data if sample == "all" else data[data["balanced"] == 1]
        return expit(b["_cons"] + b["z1"] * sub["z1"] + b["z2"] * sub["z2"]).to_numpy()

    monkeypatch.setattr(module, "_fit_propensity", stata_logit)
    res = _fit(data, case)
    K = res.poly_degree
    k0 = [ref[f"{case}_b_k0__p0{j}"] for j in range(1, K + 1)]
    np.testing.assert_allclose(res.theta0[1:, 0], k0, rtol=1e-8)
    k = [ref[f"{case}_b_k__p{j}"] for j in range(1, K + 1)]
    np.testing.assert_allclose((res.theta1 - res.theta0)[1:, 0], k, rtol=1e-8)
    curve = [ref[f"{case}_b_mte__u{j}"] for j in range(1, 100)]
    np.testing.assert_allclose(res.mte_curve["mte"], curve, rtol=1e-8)
    assert res.ate == pytest.approx(ref[f"{case}_b_beta1-beta0___cons"], rel=1e-8)
    if sample == "bal":
        se = [ref[f"{case}_se_mte__u{j}"] for j in range(1, 100)]
        np.testing.assert_allclose(res.mte_curve["se"], se, rtol=1e-8)


@pytest.mark.parametrize("case", CASES)
def test_att_and_atu_are_mtefes_given_its_grid_weights(ref, data, case):
    res = _fit(data, case)
    tol = _tol(case)
    curve = res.mte_curve["mte"].to_numpy()
    w_att = np.array([ref[f"{case}_watt_{j}"] for j in range(1, 100)])
    w_atu = np.array([ref[f"{case}_watut_{j}"] for j in range(1, 100)])
    assert curve @ w_att == pytest.approx(ref[f"{case}_b_effects__att"], rel=tol)
    assert curve @ w_atu == pytest.approx(ref[f"{case}_b_effects__atut"], rel=tol)
    # The exact integrals, against midpoint quadrature on 200,000 points
    # of the weights P(p >= u) / E[p] and P(p < u) / E[1 - p].
    p = np.sort(res.extra["p_hat"])
    u = (np.arange(200_000) + 0.5) / 200_000
    theta = (res.theta1 - res.theta0)[:, 0]
    mte_u = np.polynomial.polynomial.polyval(u, theta)
    above = 1 - np.searchsorted(p, u, side="left") / len(p)  # P(p >= u)
    assert res.att == pytest.approx(np.mean(mte_u * above) / p.mean(), rel=1e-5)
    assert res.atu == pytest.approx(
        np.mean(mte_u * (1 - above)) / (1 - p).mean(), rel=1e-5
    )


@pytest.mark.parametrize("case", CASES)
def test_grid_integration_is_mtefes_effects(ref, data, case):
    """``integration="grid"``: mtefe's own ATE, ATT and ATUT, whose weights
    are P(p > u) / (99 E[p]) and P(p <= u) / (99 E[1 - p])."""
    res = _fit(data, case, integration="grid")
    tol = _tol(case)
    p = res.extra["p_hat"]
    share = (p[:, None] > U).mean(axis=0)
    w_att = [ref[f"{case}_watt_{j}"] for j in range(1, 100)]
    np.testing.assert_allclose(share / (99 * p.mean()), w_att, rtol=1e-6)
    names = {"ate": "ate", "att": "att", "atu": "atut"}
    for ours, theirs in names.items():
        want = ref[f"{case}_b_effects__{theirs}"]
        assert getattr(res, ours) == pytest.approx(want, rel=tol), ours
    # a few percent from the exact integrals
    exact = _fit(data, case)
    assert res.att == pytest.approx(exact.att, rel=0.03)
    assert abs(res.att / exact.att - 1) > 1e-6
    if case.startswith("bal"):
        se = [ref[f"{case}_se_effects__{k}"] for k in names.values()]
        got = [res.ate_se, res.extra["att_se"], res.extra["atu_se"]]
        np.testing.assert_allclose(got, se, rtol=10 * tol)


def test_grid_integration_default_grid_and_bad_value(data):
    kw = dict(data=data, propensity_model="probit", trim=0.0)
    res = sp.mte("y", "d", ["z1", "z2"], integration="grid", bootstrap=20, seed=1, **kw)
    np.testing.assert_allclose(res.mte_curve["u"], U, rtol=1e-12)
    assert res.ate == pytest.approx(res.mte_curve["mte"].mean(), rel=1e-12)
    assert res.extra["se_method"] == "bootstrap"
    with pytest.raises(sp.exceptions.MethodIncompatibility, match="integration"):
        sp.mte("y", "d", ["z1", "z2"], integration="simpson", **kw)


@pytest.mark.parametrize("case", ["all_lpm_k2", "bal_lpm_k2"])
def test_reference_2sls_matches_mtefe_under_a_linear_first_stage(ref, data, case):
    assert _fit(data, case).late_2sls == pytest.approx(ref[f"{case}_iv"], rel=1e-10)


@pytest.mark.parametrize("sample", ["all", "bal"])
@pytest.mark.parametrize("model", ["logit", "probit"])
def test_propensity_score_is_the_converged_first_stage(ref, data, sample, model):
    """sp.mte reproduces Stata's tightly converged first stage, not the
    default-tolerance one that mtefe uses."""
    sub = data if sample == "all" else data[data["balanced"] == 1]
    res = sp.mte("y", "d", ["z1", "z2"], data=sub, propensity_model=model, trim=0.0)

    def index(kind):
        g = {v: ref[f"{sample}_{model}_{kind}_{v}"] for v in ("z1", "z2", "_cons")}
        return g["_cons"] + g["z1"] * sub["z1"] + g["z2"] * sub["z2"]

    if model == "logit":
        from scipy.special import expit as cdf
    else:
        from scipy.stats import norm

        cdf = norm.cdf
    ours = res.extra["p_hat"]
    np.testing.assert_allclose(ours, cdf(index("tight")), rtol=1e-10)
    if model == "logit":
        # Stata's default stops 1e-7 short in the coefficients
        gap = np.max(np.abs(cdf(index("default")) - cdf(index("tight"))))
        assert 1e-9 < gap < 1e-6
