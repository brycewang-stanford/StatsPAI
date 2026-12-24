"""``sp.mixed`` residual structures, robust covariance and error-variance
covariates against Stata 18 ``mixed`` / ``ml`` and R ``nlme``.

Fixtures (same CSV bytes on every side, all synthetic):

* ``mixed_residuals_data.csv``        ``_generate_mixed_residuals_data.py``
* ``mixed_residuals_Stata.json``      ``_generate_mixed_residuals_stata.do``
* ``mixed_hetero_Stata.json``         ``_generate_mixed_hetero_stata.do``
* ``mixed_hetero_R.json``             ``_generate_mixed_hetero_R.R``
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
import pytest

import statspai as sp

from ._intervals import every_fit

#: every fit below also has its p-values and limits checked
#: (Stata ``mixed``: z, and t with each term's own degrees of freedom under
#: ``dfmethod(kroger)``)
_limits = every_fit(
    mixed=lambda fit, *a, **k: None if fit.df is None else fit.df.to_dict()
)

FIX = Path(__file__).parent / "_fixtures"
TERMS = ("_cons", "x", "t")


def _load(name: str) -> Dict[str, Any]:
    return dict(json.loads((FIX / name).read_text(encoding="utf-8")))


@pytest.fixture(scope="module")
def data() -> pd.DataFrame:
    d = pd.read_csv(FIX / "mixed_residuals_data.csv")
    d["sch"] = np.ceil(d["id"] / 4).astype(int)
    d["nobs"] = d.groupby("id")["id"].transform("size")
    return d


@pytest.fixture(scope="module")
def stata() -> Dict[str, Any]:
    return _load("mixed_residuals_Stata.json")


def _fit(d: pd.DataFrame, y: str, **kw: Any) -> sp.MixedResult:
    kw.setdefault("method", "ml")
    return sp.mixed(d, y, ["x", "t"], kw.pop("group", "id"), **kw)


def _check(r: sp.MixedResult, ref: Dict[str, Any], y: str, tol_se: float) -> None:
    b = np.array([ref["b"][f"{y}:{k}"] for k in TERMS])
    se = np.array([ref["se"][f"{y}:{k}"] for k in TERMS])
    # The likelihood is the sharpest comparison; Stata's optimum can sit a
    # few 1e-9 below ours, never above.
    assert -1e-7 < ref["ll"] - r.log_likelihood < 1e-7
    # 1e-6: Stata stops its Newton iterations there (e(converged) = 0 on the
    # flattest of these likelihoods even after hundreds of iterations).
    np.testing.assert_allclose(r.fixed_effects[list(TERMS)], b, rtol=1e-6)
    np.testing.assert_allclose(r.std_errors[list(TERMS)], se, rtol=tol_se)


AR2 = dict(residuals="ar", residuals_order=2, residuals_time="t")
STRUCTURES = [
    # spec, response, options, variance parameters (StatsPAI name -> Stata's
    # working parameter, transformation to the same scale)
    ("ar2", "y", AR2, {"phi1": "r_phi1_1", "phi2": "r_phi1_2"}),
    (
        "ar2_reml",
        "y",
        dict(AR2, method="reml"),
        {"phi1": "r_phi1_1", "phi2": "r_phi1_2"},
    ),
    (
        "ar3_n4",
        "y",
        dict(residuals="ar", residuals_order=3, residuals_time="t", noconstant=True),
        {"phi1": "r_phi1_1", "phi2": "r_phi1_2", "phi3": "r_phi1_3"},
    ),
    ("ma1", "yma", dict(residuals="ma", residuals_time="t"), {"theta1": "r_att1"}),
    (
        "toep2",
        "yma",
        dict(
            residuals="toeplitz",
            residuals_order=2,
            residuals_time="t",
            noconstant=True,
        ),
        {"cov1": "r_atr1_1", "cov2": "r_atr1_2"},
    ),
    (
        "toepall",
        "y",
        dict(residuals="toeplitz", residuals_time="t", noconstant=True),
        {f"cov{k}": f"r_atr1_{k}" for k in range(1, 7)},
    ),
    (
        "expo",
        "y",
        dict(residuals="exponential", residuals_time="tm", noconstant=True),
        {"rho": "r_logitr1"},
    ),
    (
        "expo_re",
        "y",
        dict(residuals="exponential", residuals_time="tm"),
        {"rho": "r_logitr1"},
    ),
]


@pytest.mark.parametrize("spec,y,opts,pars", STRUCTURES, ids=[s[0] for s in STRUCTURES])
def test_residual_structures_match_stata(
    data: pd.DataFrame, stata: Dict[str, Any], spec: str, y: str, opts: Any, pars: Any
) -> None:
    d = data[data["nobs"] >= 4] if spec == "ar3_n4" else data
    r = _fit(d, y, **opts)
    ref = stata[spec]
    _check(r, ref, y, 1e-6)
    var = float(np.exp(2 * ref["b"]["lnsig_e:_cons"]))
    vc = r.variance_components
    # 5e-6: these parameters are flatter than the fixed effects, and Stata
    # stops short of the maximum (test_mixed_optimum_parity.py).
    assert vc["var(Residual)"] == pytest.approx(var, rel=5e-6)
    for ours, theirs in pars.items():
        raw = ref["b"][f"{theirs}:_cons"]
        if theirs.startswith("r_logit"):
            value = 1.0 / (1.0 + np.exp(-raw))
        elif theirs.startswith("r_phi"):
            value = raw
        else:  # atanh of a correlation, or of theta for MA(1)
            value = np.tanh(raw) * (var if ours.startswith("cov") else 1.0)
        name = f"{ours}(Residual)"
        # or 2e-5 of the parameter's standard error (Stata's stopping point)
        flat = 2e-5 * r.variance_components_se[name]
        assert vc[name] == pytest.approx(value, rel=5e-6, abs=flat)


def _ma2_acf(t1: float, t2: float) -> np.ndarray:
    v = 1 + t1**2 + t2**2
    return np.array([(t1 + t1 * t2) / v, t2 / v])


def test_ma2_reported_invertible_with_stata_autocorrelations(
    data: pd.DataFrame, stata: Dict[str, Any]
) -> None:
    """Stata stops at the non-invertible root of the same MA(2)."""
    r = _fit(data, "yma", residuals="ma", residuals_order=2, residuals_time="t")
    ref = stata["ma2"]
    _check(r, ref, "yma", 1e-6)
    ours = [r.variance_components[f"theta{k}(Residual)"] for k in (1, 2)]
    theirs = [ref["b"][f"r_theta1_{k}:_cons"] for k in (1, 2)]
    assert theirs[1] > 1  # outside the invertible region
    assert np.all(np.abs(np.roots([1.0, ours[0], ours[1]])) < 1)
    np.testing.assert_allclose(_ma2_acf(*ours), _ma2_acf(*theirs), rtol=2e-6)


def test_ma2_is_the_toeplitz2_boundary_free_fit_by_group(
    data: pd.DataFrame, stata: Dict[str, Any]
) -> None:
    """MA(2) and Toeplitz(2) are the same model while the correlations are
    those of an MA(2).  Stata's ``residuals(ma 2, by(g))`` converges to a
    point 8.9 log-likelihood units below its own ``toeplitz 2`` fit."""
    opts = dict(residuals_order=2, residuals_time="t", residuals_by="g")
    ma = _fit(data, "yma", residuals="ma", noconstant=True, **opts)
    toep = stata["toep2_by"]
    _check(ma, toep, "yma", 1e-6)
    assert ma.log_likelihood - stata["ma2_by"]["ll"] > 8.8


@pytest.mark.parametrize(
    "spec,y,opts,tol",
    [
        ("band0", "y", dict(residuals="banded", residuals_order=0), 1e-6),
        # 3e-6: Stata's optimum is 2e-10 / 2e-9 short in the likelihood and
        # the standard errors move with the 13 to 25 covariance parameters
        # (test_mixed_optimum_parity.py).
        ("band2", "yma", dict(residuals="banded", residuals_order=2), 3e-6),
        (
            "band1_by",
            "yma",
            dict(residuals="banded", residuals_order=1, residuals_by="g"),
            3e-6,
        ),
        (
            "toep2_by",
            "yma",
            dict(residuals="toeplitz", residuals_order=2, residuals_by="g"),
            1e-6,
        ),
    ],
)
def test_matrix_and_by_group_structures_match_stata(
    data: pd.DataFrame, stata: Dict[str, Any], spec: str, y: str, opts: Any, tol: float
) -> None:
    r = _fit(data, y, residuals_time="t", noconstant=True, **opts)
    _check(r, stata[spec], y, tol)


def test_exponential_by_group_matches_stata(
    data: pd.DataFrame, stata: Dict[str, Any]
) -> None:
    r = _fit(
        data,
        "y",
        residuals="exponential",
        residuals_time="tm",
        residuals_by="g",
        noconstant=True,
    )
    _check(r, stata["expo_by"], "y", 1e-6)


def test_ar3_likelihood_is_the_exact_normal_density(
    data: pd.DataFrame, stata: Dict[str, Any]
) -> None:
    """With groups of exactly ``p = 3`` gapped rows Stata's e(ll) is not the
    likelihood of the correlations ``estat wcorrelation`` prints.

    Stata reports -598.15712 at parameters where the normal density with
    its own AR(3) autocorrelations is -598.17211; without the three
    three-row groups the two programs agree (``ar3_n4`` above).
    """
    ref = stata["ar3m"]["b"]
    phi = np.array([ref[f"r_phi1_{k}:_cons"] for k in (1, 2, 3)])
    # autocorrelations of the AR(3) from its Yule-Walker equations
    A = np.array([[1 - phi[1], -phi[2], 0], [-phi[0] - phi[2], 1, 0], [0, 0, 1]])
    rho = np.ones(8)
    rho[1:3] = np.linalg.solve(A[:2, :2], phi[:2])
    for k in range(3, 8):
        rho[k] = phi @ rho[k - 3 : k][::-1]
    beta = np.array([ref[f"y:{k}"] for k in TERMS])
    s2 = np.exp(2 * ref["lnsig_e:_cons"])

    def loglik(d: pd.DataFrame, rho: np.ndarray, beta: np.ndarray, s2: float) -> float:
        out = 0.0
        for _, g in d.groupby("id"):
            e = g["y"].to_numpy() - np.c_[np.ones(len(g)), g["x"], g["t"]] @ beta
            lag = np.abs(np.subtract.outer(g["t"].to_numpy(), g["t"].to_numpy()))
            V = s2 * rho[lag]
            out -= 0.5 * (
                len(g) * np.log(2 * np.pi)
                + np.linalg.slogdet(V)[1]
                + e @ np.linalg.solve(V, e)
            )
        return float(out)

    at_stata = loglik(data, rho, beta, float(s2))
    assert at_stata < stata["ar3m"]["ll"] - 0.014
    r = _fit(
        data,
        "y",
        residuals="ar",
        residuals_order=3,
        residuals_time="t",
        noconstant=True,
    )
    assert r.log_likelihood > at_stata  # ours is the higher exact likelihood


# ---------------------------------------------------------------------------
# Cluster-robust covariance with residual structures / nested levels
# ---------------------------------------------------------------------------

ROBUST = [
    ("ar1_rob", "y", dict(residuals="ar1", residuals_time="t", vce="robust")),
    ("ar1_clu", "y", dict(residuals="ar1", residuals_time="t", cluster="sch")),
    (
        "ex_rob",
        "y",
        dict(residuals="exchangeable", noconstant=True, vce="robust"),
    ),
    (
        "un_rob",
        "y",
        dict(
            residuals="unstructured",
            residuals_time="t",
            noconstant=True,
            vce="robust",
        ),
    ),
    ("by_rob", "y", dict(x_random=["t"], residuals_by="g", vce="robust")),
    (
        "ma1_rob",
        "yma",
        dict(residuals="ma", residuals_time="t", noconstant=True, vce="robust"),
    ),
    ("nest_rob", "y", dict(group=["sch", "id"], vce="robust")),
    (
        "nest_slope_rob",
        "y",
        dict(
            group=["sch", "id"],
            x_random=["t"],
            cov_type="diagonal",
            vce="robust",
        ),
    ),
]


@pytest.mark.parametrize("spec,y,opts", ROBUST, ids=[s[0] for s in ROBUST])
def test_robust_covariance_matches_stata(
    data: pd.DataFrame, stata: Dict[str, Any], spec: str, y: str, opts: Any
) -> None:
    r = _fit(data, y, **opts)
    ref = stata[spec]
    _check(r, ref, y, 1e-6)
    # ln(sd) -> variance: d var = 2 var d ln(sd)
    vc, se = r.variance_components, r.variance_components_se
    if "var(Residual)" in vc:
        # 5e-6: Stata's are the sandwich at the point where it stopped,
        # ours at the maximum (test_mixed_optimum_parity.py)
        assert se["var(Residual)"] == pytest.approx(
            2 * vc["var(Residual)"] * ref["se"]["lnsig_e:_cons"], rel=5e-6
        )
    if "lns1_1_1:_cons" in ref["b"] and spec not in ("by_rob",):
        name = "var(_cons|sch)" if spec.startswith("nest") else "var(_cons|id)"
        assert se[name] == pytest.approx(
            2 * vc[name] * ref["se"]["lns1_1_1:_cons"], rel=5e-6
        )


# ---------------------------------------------------------------------------
# Kenward-Roger with the new structures
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "spec,opts",
    [
        ("ar2_kr", AR2),
        ("ma1_kr", dict(residuals="ma", residuals_time="t")),
        ("toep2_kr", dict(residuals="toeplitz", residuals_order=2, residuals_time="t")),
        ("expo_kr", dict(residuals="exponential", residuals_time="tm")),
    ],
)
def test_kenward_roger_first_order_matches_stata(
    data: pd.DataFrame, stata: Dict[str, Any], spec: str, opts: Any
) -> None:
    """Stata leaves the second-derivative term out of the adjusted covariance."""
    ref = stata[spec]
    r = _fit(
        data,
        "yma",
        method="reml",
        noconstant=True,
        dfmethod="kroger_firstorder",
        **opts,
    )
    df = np.array([ref["df"][f"yma:{k}"] for k in TERMS])
    se = np.array([ref["se_df"][f"yma:{k}"] for k in TERMS])
    assert r.df is not None
    np.testing.assert_allclose(r.df[list(TERMS)], df, rtol=1e-6)
    np.testing.assert_allclose(r.std_errors[list(TERMS)], se, rtol=1e-6)


def test_kenward_roger_by_time_variances_by_hand(data: pd.DataFrame) -> None:
    """``banded`` of order 0 is one variance per time value.

    Satterthwaite-type df ``2 / (a' W a)`` written out for a diagonal
    covariance.  (Stata returns 283.9 / 203.2 / 207.8 for ``banded 0`` and
    743.6 / 497.7 / 281.0 for the same model as ``independent, by(t)``; on
    balanced data its ``banded 0`` equals ours.)
    """
    opts = dict(method="reml", noconstant=True, dfmethod="kroger")
    r = _fit(
        data, "yma", residuals="banded", residuals_order=0, residuals_time="t", **opts
    )
    times = np.sort(data["t"].unique())
    v = np.array([r.variance_components[f"var(e{k})"] for k in times])
    pos = np.searchsorted(times, data["t"].to_numpy())
    X = np.c_[np.ones(len(data)), data["x"], data["t"]]
    vi = 1.0 / v[pos]
    Phi = np.linalg.inv(X.T @ (vi[:, None] * X))
    P = np.diag(vi) - (vi[:, None] * X) @ Phi @ (X.T * vi)
    on = [pos == k for k in range(times.size)]
    info = np.array([[0.5 * np.sum(P[np.ix_(a, b)] ** 2) for a in on] for b in on])
    W = np.linalg.inv(info)
    assert r.df is not None
    for j in range(3):
        # derivative of Var(beta_j) in each variance, relative to Var(beta_j)
        a = np.array([(Phi @ (X[s].T * vi[s] ** 2) @ X[s] @ Phi)[j, j] for s in on]) / (
            Phi[j, j]
        )
        assert float(r.df.iloc[j]) == pytest.approx(2.0 / (a @ W @ a), rel=1e-8)
    by = _fit(data, "yma", residuals_by="t", **opts)
    assert by.df is not None
    np.testing.assert_allclose(by.df, r.df, rtol=1e-6)


# ---------------------------------------------------------------------------
# Error variance depending on covariates
# ---------------------------------------------------------------------------


def test_residual_covariates_match_stata_ml(data: pd.DataFrame) -> None:
    ref = _load("mixed_hetero_Stata.json")["het"]
    r = _fit(data, "yhet", residual_covariates=["z", "g"])
    assert r.log_likelihood == pytest.approx(ref["ll"], abs=1e-9)
    b = [ref["b"][f"xb:{k}"] for k in TERMS]
    np.testing.assert_allclose(r.fixed_effects[list(TERMS)], b, rtol=1e-7)
    vc, se = r.variance_components, r.variance_components_se
    for ours, theirs in (
        ("lnsigma(_cons)", "lnsd:_cons"),
        ("lnsigma(z)", "lnsd:z"),
        ("lnsigma(g)", "lnsd:g"),
    ):
        assert vc[ours] == pytest.approx(ref["b"][theirs], rel=1e-6)
        assert se[ours] == pytest.approx(ref["se"][theirs], rel=1e-6)
    tau2 = np.exp(2 * ref["b"]["/lnsu"])
    assert vc["var(_cons|id)"] == pytest.approx(tau2, rel=1e-6)
    assert se["var(_cons|id)"] == pytest.approx(2 * tau2 * ref["se"]["/lnsu"], rel=1e-6)


@pytest.mark.parametrize("method", ["ML", "REML"])
@pytest.mark.parametrize(
    "spec,opts",
    [
        ("ri", dict(residual_covariates=["z", "g"])),
        ("rs", dict(residual_covariates=["z"], x_random=["t"])),
        (
            "ar1",
            dict(residual_covariates=["z"], residuals="ar1", residuals_time="t"),
        ),
    ],
)
def test_residual_covariates_match_nlme(
    data: pd.DataFrame, method: str, spec: str, opts: Any
) -> None:
    """``lme(weights = varExp / varComb)``, also with a slope and AR(1)."""
    ref = _load("mixed_hetero_R.json")[f"{spec}_{method}"]
    r = _fit(data, "yhet", method=method.lower(), **opts)
    assert r.log_likelihood == pytest.approx(ref["ll"], abs=1e-8)
    names = ["(Intercept)", "x", "t"]
    b = [ref["b"][k] for k in names]
    np.testing.assert_allclose(r.fixed_effects[list(TERMS)], b, atol=1e-6)
    # 1e-6: nlme stops on a relative change of its own parameters, short of
    # the maximum (test_mixed_optimum_parity.py)
    vc = r.variance_components
    gamma = np.atleast_1d(ref["gamma"])
    for k, g in zip(opts["residual_covariates"], gamma):
        assert vc[f"lnsigma({k})"] == pytest.approx(g, abs=1e-6)
    assert vc["lnsigma(_cons)"] == pytest.approx(ref["lnsigma0"], abs=1e-6)
    se = [ref["se"][k] for k in names]
    np.testing.assert_allclose(r.std_errors[list(TERMS)], se, rtol=1e-6)
    if "rho" in ref:
        assert vc["rho(Residual)"] == pytest.approx(ref["rho"], abs=1e-6)


def test_constant_error_variance_is_xtreg_mle(data: pd.DataFrame) -> None:
    """Stata ``xtreg, mle`` and the same evaluator with a constant variance."""
    st = _load("mixed_hetero_Stata.json")
    r = _fit(data, "yhet")
    assert st["const"]["ll"] == pytest.approx(st["xtreg_mle"]["ll"], abs=1e-9)
    assert r.log_likelihood == pytest.approx(st["xtreg_mle"]["ll"], abs=1e-9)
    su = st["xtreg_mle"]["b"]["sigma_u:_cons"]
    # xtreg stops its own Newton iterations at 1e-6
    assert r.variance_components["var(_cons)"] == pytest.approx(su**2, rel=1e-5)


def test_residual_covariates_likelihood_by_numerical_integration(
    data: pd.DataFrame,
) -> None:
    """The reported likelihood integrates u out of the conditional density."""
    r = _fit(data, "yhet", residual_covariates=["z", "g"])
    vc = r.variance_components
    sd = np.exp(
        vc["lnsigma(_cons)"]
        + vc["lnsigma(z)"] * data["z"].to_numpy()
        + vc["lnsigma(g)"] * data["g"].to_numpy()
    )
    X = np.c_[np.ones(len(data)), data["x"], data["t"]]
    e = data["yhet"].to_numpy() - X @ r.fixed_effects[list(TERMS)].to_numpy()
    su = np.sqrt(vc["var(_cons|id)"])
    u = np.linspace(-9 * su, 9 * su, 4001)
    h = u[1] - u[0]
    total = 0.0
    for rows in data.groupby("id").indices.values():
        lf = (
            -0.5 * ((e[rows][:, None] - u[None, :]) / sd[rows][:, None]) ** 2
            - np.log(sd[rows])[:, None]
            - 0.5 * np.log(2 * np.pi)
        ).sum(axis=0)
        lf = lf - 0.5 * (u / su) ** 2 - np.log(su) - 0.5 * np.log(2 * np.pi)
        total += lf.max() + np.log(np.sum(np.exp(lf - lf.max())) * h)
    assert r.log_likelihood == pytest.approx(total, abs=1e-8)
