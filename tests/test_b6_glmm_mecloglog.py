"""Batch 6 (Rabe-Hesketh & Skrondal, ch. 2 and 14): random-intercept GLMM
analytic gradient, robust observed information, and lrtest degrees of
freedom against Stata 18.

Stata reference numbers come from Stata 18 MP runs recorded next to each
assertion.  The simulated data set is rebuilt here from a fixed seed and
was handed to Stata as a CSV written with ``%.17g`` and read with
``import delimited, asdouble``.
"""

from __future__ import annotations

import hashlib
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.multilevel import _glmm_grad as gg
from statspai.multilevel import glmm as G
from statspai.multilevel._glmm_links import binomial_link_family

# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


def _sim_cloglog() -> pd.DataFrame:
    """Discrete-time hazard with a frailty and an age-squared regressor
    (values up to 2025): the scale that made the fixed-step Hessian
    indefinite."""
    rng = np.random.default_rng(20261209)
    sizes = rng.integers(4, 16, size=300)
    g = np.repeat(np.arange(300), sizes)
    n = g.size
    x = np.round(rng.normal(size=n), 3)
    age = rng.integers(15, 46, size=n).astype(float)
    d = (rng.uniform(size=n) < 0.4).astype(float)
    u = rng.normal(0.0, 0.5, 300)[g]
    eta = 1.5 + 0.4 * x - 0.15 * age + 0.0025 * age**2 + 0.3 * d + u
    y = (rng.uniform(size=n) < -np.expm1(-np.exp(eta - 1.5))).astype(float)
    return pd.DataFrame({"y": y, "g": g, "x": x, "age": age, "age2": age**2, "d": d})


_SIM_X = ["x", "age", "age2", "d"]


def _ri_args(df, cols, group, fam, nAGQ, cov_type="unstructured", observed=True):
    codes, uniq = pd.factorize(df[group], sort=True)
    order = np.argsort(codes, kind="stable")
    X = np.column_stack([np.ones(len(df)), df[cols].to_numpy(float)])[order]
    y = df["y"].to_numpy(float)[order]
    codes = codes[order]
    if nAGQ > 1:
        nodes, wts = G._gh_nodes(nAGQ)
        log_w = np.log(wts)
    else:
        nodes, log_w = None, None
    n = len(y)
    return (
        X,
        y,
        np.ones(n),
        np.zeros(n),
        codes,
        len(uniq),
        X.shape[1],
        cov_type,
        fam,
        np.zeros(len(uniq)),
        nAGQ,
        nodes,
        log_w,
        observed,
    )


# ---------------------------------------------------------------------------
# 1. The analytic gradient is the derivative of the objective
# ---------------------------------------------------------------------------


def _small(fam_name: str) -> pd.DataFrame:
    rng = np.random.default_rng(3)
    g = np.repeat(np.arange(40), 8)
    n = g.size
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n) * 30.0
    eta = -0.5 + 0.4 * x1 + 0.01 * x2 + rng.normal(0, 0.6, 40)[g]
    if fam_name == "binomial":
        y = (rng.uniform(size=n) < 1 / (1 + np.exp(-eta))).astype(float)
    elif fam_name in ("poisson", "nbinomial"):
        y = rng.poisson(np.exp(eta)).astype(float)
    elif fam_name == "gamma":
        y = np.exp(eta) * rng.gamma(3.0, 1.0 / 3.0, size=n)
    else:
        y = eta + rng.normal(size=n)
    return pd.DataFrame({"y": y, "g": g, "x1": x1, "x2": x2})


@pytest.mark.parametrize(
    "fam_name,link,nAGQ,cov_type,observed",
    [
        ("binomial", None, 1, "unstructured", True),
        ("binomial", None, 7, "identity", True),
        ("binomial", "cloglog", 1, "unstructured", True),
        ("binomial", "cloglog", 7, "unstructured", True),
        ("binomial", "probit", 7, "diagonal", True),
        ("poisson", None, 7, "unstructured", True),
        ("nbinomial", None, 7, "unstructured", True),
        ("nbinomial", None, 1, "unstructured", False),
        ("gamma", None, 7, "unstructured", True),
        ("gamma", None, 7, "unstructured", False),
        ("gaussian", None, 7, "unstructured", True),
    ],
)
def test_ri_gradient_is_derivative_of_objective(
    fam_name, link, nAGQ, cov_type, observed
):
    fam = G._resolve_family(fam_name) if link is None else binomial_link_family(link)
    df = _small(fam_name)
    args = _ri_args(df, ["x1", "x2"], "g", fam, nAGQ, cov_type, observed)
    theta = np.concatenate(
        [[-0.4, 0.3, 0.012], [np.log(0.5)], fam.initial_dispersion() + 0.2]
    )
    f0, grad = gg.ri_nll_and_grad(theta, *args)
    # same objective value as the likelihood-only kernel
    assert f0 == pytest.approx(G._glmm_nll_ri(theta, *args), rel=1e-13)

    def f(t):
        return G._glmm_nll_ri(t, *args)

    num = np.empty_like(theta)
    for j in range(theta.size):
        h = 1e-5 * max(1.0, abs(theta[j]))
        e = np.zeros_like(theta)
        e[j] = h
        num[j] = (
            8 * (f(theta + e) - f(theta - e)) - (f(theta + 2 * e) - f(theta - 2 * e))
        ) / (12 * h)
    # 1e-7: the five-point difference of a likelihood of order 1e2 is
    # itself only accurate to ~1e-9.
    np.testing.assert_allclose(grad, num, rtol=1e-7, atol=1e-7 * np.max(np.abs(num)))


# ---------------------------------------------------------------------------
# 2. Simulated cloglog frailty model vs Stata 18 mecloglog
# ---------------------------------------------------------------------------

# Stata 18: import delimited sim.csv, asdouble
#   mecloglog y x age age2 d || g:, intmethod(mcaghermite) intpoints(7)
_ST7_LL = -1273.74212328985
_ST7_B = [
    -0.302156769412681,
    0.307328599981929,
    -0.129819626346446,
    0.00228365645556116,
    0.355795303646132,
]  # _cons x age age2 d
_ST7_VAR = 0.183526760737993
_ST7_SE = [
    0.54168452283986,
    0.0463360156265606,
    0.038316271448508,
    0.000631978260750252,
    0.0928153531030191,
]
_ST7_VAR_SE = 0.0674901084250671
#   mecloglog y x age age2 d || g:, intmethod(laplace)
_STL_B = [
    -0.305488808725592,
    0.308182987079463,
    -0.130047437521195,
    0.00228731470923245,
    0.356261306569971,
]
_STL_VAR = 0.200059378081671
_STL_SE = [
    0.542376965787959,
    0.0463738695166934,
    0.0383597198132168,
    0.000632719107227439,
    0.0929326236624984,
]
_STL_VAR_SE = 0.0685430674844406
_STL_LL = -1273.06000613287


def _fit(df, nAGQ):
    with warnings.catch_warnings():
        # The fallback warning (indefinite Hessian) must not fire.
        warnings.simplefilter("error", RuntimeWarning)
        return sp.mecloglog(df, "y", _SIM_X, "g", nAGQ=nAGQ)


def test_mecloglog_large_scale_regressor_laplace_matches_stata():
    r = _fit(_sim_cloglog(), 1)
    assert r._vce_method == "oim"
    names = ["_cons"] + _SIM_X
    np.testing.assert_allclose(r.fixed_effects[names], _STL_B, rtol=1e-6)
    np.testing.assert_allclose(r.std_errors[names], _STL_SE, rtol=1e-6)
    assert r.variance_components["var(_cons)"] == pytest.approx(_STL_VAR, rel=1e-6)
    assert r.variance_components_se["var(_cons)"] == pytest.approx(
        _STL_VAR_SE, rel=1e-6
    )
    # Stata's Laplace log likelihood sits 1.4e-8 above ours at the same
    # parameters (its conditional modes stop at a looser tolerance).
    assert r.log_likelihood == pytest.approx(_STL_LL, rel=2e-11)


def test_mecloglog_large_scale_regressor_aghq_matches_stata():
    df = _sim_cloglog()
    r = _fit(df, 7)
    assert r._vce_method == "oim"
    assert "var(_cons)" in r.variance_components_se
    # Same objective: at Stata's estimates our adaptive-quadrature
    # likelihood reproduces Stata's e(ll) ...
    fam = binomial_link_family("cloglog")
    args = _ri_args(df, _SIM_X, "g", fam, 7)
    theta_st = np.array(_ST7_B + [0.5 * np.log(_ST7_VAR)])
    f_st, _ = gg.ri_nll_and_grad(theta_st, *args)
    assert -f_st == pytest.approx(_ST7_LL, rel=1e-12)
    # ... and our optimum is at least as high (Stata holds the adaptive
    # nodes fixed within each Newton step and stops where the gradient of
    # the adaptive likelihood is not zero).
    assert r.log_likelihood >= _ST7_LL - 1e-10
    assert r.log_likelihood == pytest.approx(_ST7_LL, rel=1e-10)
    # The observed information at Stata's estimates gives Stata's
    # fixed-effect standard errors to 5e-6 (Stata differentiates with the
    # nodes held fixed; the two Hessians differ by quadrature error).
    cov = gg.oim_cov_from_gradient(
        lambda t: gg.ri_nll_and_grad(t, *args)[1],
        theta_st,
        gg.parameter_steps(args[0], 1, 1e-3),
    )
    np.testing.assert_allclose(np.sqrt(np.diag(cov))[:5], _ST7_SE, rtol=1e-5)
    # Fitted values: 1e-4 for the reasons above (the variance estimate
    # 6.7e-5, its SE 4.5e-4 from Stata's fixed-node Hessian, which at
    # intpoints(30) agrees with ours to 1.1e-6).
    names = ["_cons"] + _SIM_X
    np.testing.assert_allclose(r.fixed_effects[names], _ST7_B, rtol=1e-4)
    np.testing.assert_allclose(r.std_errors[names], _ST7_SE, rtol=1e-5)
    assert r.variance_components["var(_cons)"] == pytest.approx(_ST7_VAR, rel=1e-4)
    assert r.variance_components_se["var(_cons)"] == pytest.approx(
        _ST7_VAR_SE, rel=1e-3
    )


def test_mecloglog_aghq30_variance_se_converges_to_stata():
    # Stata 18: ... intmethod(mcaghermite) intpoints(30)
    #   e(ll) -1273.74210420636; var .18351419653426 se .0674576302701632
    r = _fit(_sim_cloglog(), 30)
    assert r.log_likelihood == pytest.approx(-1273.74210420636, rel=1e-12)
    assert r.variance_components["var(_cons)"] == pytest.approx(
        0.18351419653426, rel=5e-6
    )
    assert r.variance_components_se["var(_cons)"] == pytest.approx(
        0.0674576302701632, rel=5e-6
    )


def test_parameter_steps_move_eta_equally():
    X = np.column_stack(
        [np.ones(4), [1.0, 2.0, 3.0, 4.0], [100.0, 400.0, 900.0, 1600.0]]
    )
    st = gg.parameter_steps(X, 2, 1e-3)
    rms = np.sqrt(np.mean(X**2, axis=0))
    np.testing.assert_allclose(st[:3] * rms, 1e-3, rtol=1e-15)
    np.testing.assert_allclose(st[3:], 1e-3, rtol=0)


# ---------------------------------------------------------------------------
# 3. MLMUS4 section 14.7 (Brazilian child mortality), when the data exist
# ---------------------------------------------------------------------------

_MORT_URL = "https://www.stata-press.com/data/mlmus4/mortality.dta"
_MORT_SHA = "d2fd1283e65f0e18a6537483a26877676c151b9abb2b8c5af29aba5de05509f4"


def _mortality_path() -> Path:
    cache = Path(os.environ.get("MLMUS4_CACHE") or Path.home() / ".cache" / "mlmus4")
    path = cache / "mortality.dta"
    if not path.exists():
        if not os.environ.get("STATSPAI_FETCH_DATASETS"):
            pytest.skip(
                "mortality.dta (MLMUS4) not cached; set STATSPAI_FETCH_DATASETS=1 "
                f"to download it from {_MORT_URL}"
            )
        import urllib.request

        req = urllib.request.Request(
            _MORT_URL, headers={"User-Agent": "statspai-tests"}
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            raw = resp.read()
        if hashlib.sha256(raw).hexdigest() != _MORT_SHA:
            pytest.skip("downloaded mortality.dta does not match the pinned SHA-256")
        cache.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    if hashlib.sha256(path.read_bytes()).hexdigest() != _MORT_SHA:
        pytest.skip("cached mortality.dta does not match the pinned SHA-256")
    return path


def _mortality() -> tuple:
    m = pd.read_stata(_mortality_path(), convert_categoricals=False).astype(float)
    m["discrete"] = np.digitize(m["time"], [1, 6, 12, 24]) + 1.0
    d = m.loc[m.index.repeat(m["discrete"].astype(int))].reset_index(drop=True)
    d["interval"] = d.groupby("kidid").cumcount() + 1.0
    d["y"] = np.where(d["interval"] == d["discrete"], d["death"], 0.0)
    cols = []
    for v in range(2, 6):
        d[f"int{v}"] = (d["interval"] == v).astype(float)
        cols.append(f"int{v}")
    d["mage2"] = (d["mage"] ** 2).astype(np.float32).astype(float)
    cols += ["mage", "mage2", "border"]
    for v in range(1, 5):
        d[f"prev{v}"] = (d["prevbirth"] == v).astype(float)
        cols.append(f"prev{v}")
    d["comp12"] = ((d["nextbirth"] == 1) & (d["interval"] == 4)).astype(float)
    d["comp24e"] = ((d["nextbirth"] == 1) & (d["interval"] == 5)).astype(float)
    d["comp24l"] = ((d["nextbirth"] == 2) & (d["interval"] == 5)).astype(float)
    cols += ["pdead", "comp12", "comp24e", "comp24l"]
    return d, cols


def test_mecloglog_mlmus4_section_14_7_matches_stata():
    d, cols = _mortality()
    # Stata 18: mecloglog y int2-int5 mage mage2 border prev1-prev4 pdead
    #   comp12 comp24e comp24l || momid:, intmethod(mcaghermite) intpoints(7)
    #   e(ll) -1782.702075148263, N = 13,854, 851 mothers
    se_st = {
        "int2": 0.141693370263,
        "int3": 0.15623178161,
        "int4": 0.143411060644,
        "int5": 0.207048958679,
        "mage": 0.0600269406025,
        "mage2": 0.00106424943086,
        "border": 0.0355013204089,
        "prev1": 0.217754952798,
        "prev2": 0.189159693922,
        "prev3": 0.188041628049,
        "prev4": 0.212124887969,
        "pdead": 0.17943640254,
        "comp12": 0.466979121732,
        "comp24e": 0.735712143431,
        "comp24l": 0.366480153992,
        "_cons": 0.774104196239,
    }
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        r = sp.mecloglog(d, "y", cols, "momid", nAGQ=7)
    assert r.n_obs == 13854 and r.n_groups == 851
    assert r._vce_method == "oim"
    assert r.log_likelihood >= -1782.702075148263 - 1e-10
    assert r.log_likelihood == pytest.approx(-1782.702075148263, rel=1e-11)
    # 3e-5: Stata's fixed-node Hessian and stopping point (see above);
    # before this fix the fallback SEs were off by -12% to +3.5%.
    se = r.std_errors
    for name, value in se_st.items():
        assert se[name] == pytest.approx(value, rel=3e-5), name
    # var(_cons) .187843973108, nlcom SE .11885593649 (mcaghermite);
    # .1188461 under Stata's default mvaghermite.
    assert r.variance_components["var(_cons)"] == pytest.approx(
        0.187843973108, rel=1e-4
    )
    assert r.variance_components_se["var(_cons)"] == pytest.approx(
        0.11885593649, rel=1e-4
    )


# ---------------------------------------------------------------------------
# 4. lrtest(regress, mixed, boundary=False): one restricted parameter
# ---------------------------------------------------------------------------


def _pefr() -> pd.DataFrame:
    wm1 = [
        512,
        430,
        520,
        428,
        500,
        600,
        364,
        380,
        658,
        445,
        432,
        626,
        260,
        477,
        259,
        350,
        451,
    ]
    wm2 = [
        525,
        415,
        508,
        444,
        500,
        625,
        460,
        390,
        642,
        432,
        420,
        605,
        227,
        467,
        268,
        370,
        443,
    ]
    ids = list(range(1, 18))
    return pd.DataFrame({"id": ids + ids, "wm": [float(v) for v in wm1 + wm2]})


@pytest.mark.parametrize(
    "method,chi2,p",
    [
        # Stata 18: mixed wm || id:, mle ; est store ri ; mixed wm, mle ;
        #   lrtest ri .  -> chi2(1) = 46.269290792544, p = 1.030667676751e-11
        ("ml", 46.269290792544, 1.030667676751e-11),
        # Stata 18: same with reml -> chi2(1) = 46.960730560240,
        #   p = 7.242337490457e-12
        ("reml", 46.960730560240, 7.242337490457e-12),
    ],
)
def test_lrtest_regress_mixed_naive_df_is_one(method, chi2, p):
    d = _pefr()
    ols = sp.regress("wm ~ 1", d)
    fit = sp.mixed(d, "wm", [], "id", method=method)
    r = sp.lrtest(ols, fit, boundary=False)
    assert r.df == 1.0
    assert not r.boundary_corrected
    assert r.chi2 == pytest.approx(chi2, rel=1e-9)
    assert r.p_value == pytest.approx(p, rel=1e-6)
