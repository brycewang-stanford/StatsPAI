"""Option values that no comparison had used, against Stata 18.

Contrast operators after a nonlinear fit, smoothing kernels, the five trends of
``vecrank`` / ``vec``, ``varsoc`` without a constant, the ten ``ucm`` models,
the ``gsem`` families, ``xtnbreg``, ``xttobit``, ``mestreg`` and ``streg``.

Reference values: ``_fixtures/_generate_option_gaps_st_Stata.do`` (Stata 18,
convergence tightened so that Stata's own estimates are settled beyond 1e-8).
"""

from __future__ import annotations

import csv
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import ConvergenceWarning

FX = Path(__file__).parent / "_fixtures"


@pytest.fixture(scope="module")
def ref():
    out: dict = {}
    with open(FX / "option_gaps_st_Stata.csv", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            out.setdefault(r["key"], []).append(r)
    assert not [k for k, v in out.items() if v[0]["coef"] == "ERROR"]
    return out


@pytest.fixture(scope="module")
def ts():
    return pd.read_csv(FX / "option_gaps_st_ts.csv")


@pytest.fixture(scope="module")
def me():
    return pd.read_csv(FX / "option_gaps_st_me.csv")


@pytest.fixture(scope="module")
def ldv():
    return pd.read_csv(FX / "option_gaps_ldv.csv")


def _num(text: str) -> float:
    try:
        return float(text)
    except ValueError:  # Stata's ., .a, .b
        return float("nan")


def _matrix(rows) -> np.ndarray:
    at = [tuple(int(v) - 1 for v in r["coef"].split("_")) for r in rows]
    out = np.full((max(i for i, _ in at) + 1, max(j for _, j in at) + 1), np.nan)
    for (i, j), r in zip(at, rows):
        out[i, j] = _num(r["b"])
    return out


def _scalar(rows) -> float:
    return _num(rows[0]["b"])


def _coefs(rows) -> dict:
    """``{Stata name: (b, se)}`` of the free parameters."""
    out = {r["coef"]: (_num(r["b"]), _num(r["se"])) for r in rows}
    return {k: v for k, v in out.items() if v[1] > 0}


def _close(got, want, rtol=1e-6, atol=0.0):
    np.testing.assert_allclose(
        np.asarray(got, dtype=float), np.asarray(want, dtype=float), rtol, atol
    )


def _pairs(b, se) -> np.ndarray:
    """Rows (b, se) in an order that does not depend on the labels."""
    b, se = np.asarray(b, dtype=float), np.asarray(se, dtype=float)
    order = np.lexsort((se, b))
    return np.column_stack([b[order], se[order]])


# ----------------------------------------------------------------------
# contrasts
# ----------------------------------------------------------------------

OPERATORS = ["r", "ar", "a", "g", "gw", "h", "hw", "j", "jw", "p", "q"]


@pytest.fixture(scope="module")
def contrast_fits(ldv):
    rhs = "C(cat)*C(ivb) + x1 + x2"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # cat = 2 predicts bin perfectly: Stata drops it and its rows
        return {
            "t": sp.probit(f"bin ~ {rhs}", ldv, tol=1e-13),
            "w": sp.regress(f"yc ~ {rhs}", ldv),
        }


@pytest.mark.parametrize("op", OPERATORS)
@pytest.mark.parametrize("within", [None, "ivb"])
@pytest.mark.parametrize("fit", ["t", "w"])
def test_contrast_operators(ref, ldv, contrast_fits, fit, within, op):
    kw = {"within": within} if within else {}
    c = sp.contrast(contrast_fits[fit], ldv, "cat", method=op, **kw)
    want = _matrix(ref[f"c{fit}{'w' if within else ''}_{op}"])
    _close(_pairs(c["contrast"], c["se"]), _pairs(*want), rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("pair", ["rr", "ar", "hr", "gg", "ra", "pr"])
@pytest.mark.parametrize("fit", ["t", "w"])
def test_interaction_contrasts(ref, ldv, contrast_fits, fit, pair):
    c = sp.contrast(
        contrast_fits[fit],
        ldv,
        "cat",
        method=pair[0],
        interaction=f"{pair[1]}.ivb",
    )
    want = _matrix(ref[f"c{fit}i_{pair}"])
    _close(_pairs(c["contrast"], c["se"]), _pairs(*want), rtol=1e-9, atol=1e-12)


# ----------------------------------------------------------------------
# kernels: Stata's name -> (our name, our bandwidth per unit of Stata's)
# ----------------------------------------------------------------------

KERNELS = {
    "biweight": "biweight",
    "cosine": "raised_cosine",
    "epanechnikov": "epan",
    "epan2": "epanechnikov",
    "gaussian": "gaussian",
    "parzen": "parzen",
    "rectangle": "uniform",
    "triangle": "triangular",
}


@pytest.mark.parametrize("stata", sorted(KERNELS))
def test_kdensity_kernels(ref, ldv, stata):
    grid, want = _matrix(ref[f"kd_{stata}"]).T
    # sp.kdensity has the Epanechnikov kernel on [-1, 1]; Stata's default is
    # the same kernel at sqrt(5) times the bandwidth.
    name, bw = KERNELS[stata], 0.4
    if stata == "epanechnikov":
        name, bw = "epanechnikov", 0.4 * np.sqrt(5.0)
    got = sp.kdensity(ldv, "x1", kernel=name, bandwidth=bw, grid=grid).density
    # The end points of the grid lie one bandwidth from the extreme
    # observations: |u| = 1 up to rounding, where the rectangle jumps.
    inner = slice(1, -1) if stata == "rectangle" else slice(None)
    _close(np.asarray(got)[inner], want[inner], rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("stata", sorted(KERNELS))
def test_lpoly_kernels(ref, ldv, stata):
    grid, fit, se = _matrix(ref[f"lp_{stata}"]).T
    kw = dict(kernel=KERNELS[stata], degree=1)
    r = sp.lpoly(ldv, "yc", "x1", bandwidth=0.5, grid=grid, se_method="stata", **kw)
    ok = np.isfinite(fit)
    _close(np.asarray(r.fitted)[ok], fit[ok], rtol=1e-9)
    ok = np.isfinite(se)
    _close(np.asarray(r.se)[ok], se[ok], rtol=1e-9)
    rot = sp.lpoly(ldv, "yc", "x1", bandwidth="rot", **kw)
    _close(rot.bandwidth, _scalar(ref[f"lb_{stata}"]), rtol=1e-10)


@pytest.mark.parametrize("stata", sorted(KERNELS))
def test_npregress_kernels(ref, ldv, stata):
    mean, slope = _matrix(ref[f"np_{stata}"]).T
    r = sp.npregress(
        ldv,
        "yc",
        "x1",
        kernel=KERNELS[stata],
        bandwidth=0.5,
        gradient_bandwidth=0.7,
    )
    _close(np.asarray(r.fitted)[:20], mean, rtol=1e-9)
    _close(np.asarray(r.gradients).reshape(-1)[:20], slope, rtol=1e-9)


# ----------------------------------------------------------------------
# cointegration and lag order
# ----------------------------------------------------------------------

TRENDS = {
    "none": "n",
    "rconstant": "rc",
    "constant": "c",
    "rtrend": "rt",
    "trend": "ct",
}


@pytest.mark.parametrize("lags", [2, 3])
@pytest.mark.parametrize("stata", sorted(TRENDS))
@pytest.mark.parametrize("key,test", [("vt", "trace"), ("vm", "maxeig")])
def test_johansen_trends(ref, ts, key, test, stata, lags):
    r = sp.johansen(
        ts, ["y1", "y2", "y3"], lags=lags - 1, trend=TRENDS[stata], test=test
    )
    want = _matrix(ref[f"{key}_{stata}_{lags}"]).ravel()
    _close(r.test_stats, want[np.isfinite(want)], rtol=1e-9)


@pytest.mark.parametrize("rank", [1, 2])
@pytest.mark.parametrize("stata", sorted(TRENDS))
def test_vec_trends(ref, ts, stata, rank):
    r = sp.vec(ts, ["y1", "y2", "y3"], lags=1, rank=rank, trend=TRENDS[stata])
    _close(r.log_likelihood, _scalar(ref[f"vl_{stata}_{rank}"]), rtol=1e-10)
    # Stata stacks both matrices by cointegrating equation / by variable
    beta = _matrix(ref[f"vb_{stata}_{rank}"]).reshape(rank, -1)
    alpha = _matrix(ref[f"va_{stata}_{rank}"]).reshape(3, rank)
    _close(np.asarray(r.beta).T, beta, rtol=1e-8, atol=1e-10)
    _close(r.alpha, alpha, rtol=1e-8)


@pytest.mark.parametrize("trend", ["c", "n", "ct"])
def test_varsoc_trends(ref, ts, trend):
    r = sp.varsoc(ts, ["y1", "y2"], maxlag=4, trend=trend)
    want = _matrix(ref[f"vs_{trend}"])
    lag = want[:, 0].astype(int)  # without a constant Stata has no lag 0
    assert list(lag) == ([1, 2, 3, 4] if trend == "n" else [0, 1, 2, 3, 4])
    got = r.iloc[lag]
    _close(got["LL"], want[:, 1], rtol=1e-10)
    for col, j in (("FPE", 5), ("AIC", 6), ("HQIC", 7), ("SBIC", 8)):
        _close(got[col], want[:, j], rtol=1e-9)
    lr = np.isfinite(want[:, 2])
    _close(got["LR"][lr], want[lr, 2], rtol=1e-8)


# ----------------------------------------------------------------------
# unobserved components
# ----------------------------------------------------------------------

UCM = ["ntrend", "dconstant", "llevel", "dtrend", "lldtrend", "rwalk", "rwdrift"]


def _ucm_series(model: str) -> str:
    return "sta" if model in ("ntrend", "dconstant", "dtrend") else "lev"


@pytest.mark.parametrize("model", [*UCM, "strend"])
def test_ucm_models(ref, ts, model):
    r = sp.ucm(_ucm_series(model), model=model, data=ts)
    want = list(_coefs(ref[f"uc_{model}"]).values())
    _close(r.log_likelihood, _scalar(ref[f"ul_{model}"]), rtol=1e-10)
    _close(_pairs(r.params, r.se), _pairs(*zip(*want)), rtol=1e-6)


@pytest.mark.parametrize("model", ["llevel", "rwdrift"])
def test_ucm_with_a_regressor(ref, ts, model):
    r = sp.ucm("lev", model=model, exog=["z"], data=ts)
    want = list(_coefs(ref[f"ux_{model}"]).values())
    _close(_pairs(r.params, r.se), _pairs(*zip(*want)), rtol=1e-6)


def test_ucm_random_trend_uses_every_second_difference(ref, ts):
    """``rtrend`` has one parameter with a closed form: ``D2.y`` is white noise,
    so the maximum-likelihood variance is the mean square of its ``n - 2``
    values. Stata leaves the first of them out."""
    d2 = np.diff(ts["lev"].to_numpy(), 2) ** 2
    r = sp.ucm("lev", model="rtrend", data=ts)
    _close(r.params.iloc[0], d2.mean(), rtol=1e-9)
    _close(r.se.iloc[0], d2.mean() * np.sqrt(2.0 / d2.size), rtol=1e-6)
    ((b, se),) = _coefs(ref["uc_rtrend"]).values()
    _close(b, d2[1:].mean(), rtol=1e-8)
    _close(se, d2[1:].mean() * np.sqrt(2.0 / (d2.size - 1)), rtol=1e-6)


def test_ucm_local_linear_trend_reaches_a_higher_likelihood(ref, ts):
    """At Stata's estimates both programs compute the same log likelihood;
    Stata's search stops there, 0.36 below the maximum."""
    with pytest.warns(ConvergenceWarning, match="boundary"):
        r = sp.ucm("lev", model="lltrend", data=ts)
    rows = {x["coef"]: _num(x["b"]) for x in ref["uc_lltrend"]}
    at = [rows["/var(lev)"], rows["/var(level)"], rows["/var(slope)"]]
    stata = _scalar(ref["ul_lltrend"])
    _close(r._res.model.loglike(np.array(at)), stata, rtol=1e-10)
    assert r.log_likelihood > stata + 0.3


# ----------------------------------------------------------------------
# models with a table of coefficients
# ----------------------------------------------------------------------


def _check(result, rows, names, rtol=1e-6):
    """Every free Stata parameter is met by ours of the mapped name."""
    want = _coefs(rows)
    params = result.params
    se = getattr(result, "std_errors", None)
    se = pd.Series(np.asarray(result.se if se is None else se), index=params.index)
    seen = set()
    for stata, (b, s) in want.items():
        ours = names(stata)
        if ours is None:
            continue
        _close(params[ours], b, rtol=rtol)
        _close(se[ours], s, rtol=rtol)
        seen.add(ours)
    assert len(seen) >= 2
    return want


GSEM = {
    "gs_probit": ("b1 ~ x1 + M1", dict(family="probit")),
    "gs_cloglog": ("b2 ~ x1 + M1", dict(family="cloglog")),
    "gs_logit": ("b2 ~ x1 + M1", dict(family="logit")),
    "gs_poisson": ("c1 ~ x1 + M1", dict(family="poisson")),
    "gs_nbreg": ("c2 ~ x1 + M1", dict(family="nbreg")),
    "gs_nbreg1": ("c2 ~ x1 + M1", dict(family="nbreg", dispersion="constant")),
    "gs_gamma": ("ga ~ x1 + M1", dict(family="gamma")),
    "gs_ologit": ("o1 ~ x1 + M1", dict(family="ologit")),
    "gs_oprobit": ("o2 ~ x1 + M1", dict(family="oprobit")),
    "gs_tobit": ("to ~ x1 + M1", dict(family="tobit", ll=0.0, ul=1.8)),
    "gs_robust": ("c1 ~ x1 + M1", dict(family="poisson", vce="robust")),
    "gs_cluster": (
        "c1 ~ x1 + M1",
        dict(family="poisson", vce="cluster", cluster="h"),
    ),
    "gs_mixed": (
        ["b1 ~ x1 + M1", "c1 ~ x2 + M1", "o1 ~ x1 + M1"],
        dict(family=dict(b1="probit", c1="poisson", o1="ologit")),
    ),
}


@pytest.mark.parametrize("key", sorted(GSEM))
def test_gsem_families(ref, me, key):
    model, kw = GSEM[key]
    r = sp.gsem(model, me, latent="M1", group="g", tol=1e-10, **kw)
    want = _check(r, ref[key], lambda s: s.replace("M1[g]", "M1"))
    free = int((np.asarray(r.se, dtype=float) > 0).sum())
    assert free == len(want)


def test_mlogit_as_gsem_family(ref, me):
    r = sp.mlogit("m1 ~ x1", me)
    want = list(_coefs(ref["gs_mlogit"]).values())
    _close(_pairs(r.params, r.std_errors), _pairs(*zip(*want)), rtol=1e-6)


def _plain(stata: str):
    name = stata.split(":")[-1]
    return "Intercept" if name == "_cons" else name


@pytest.mark.parametrize("key", ["xn_pa", "xn_pacl"])
def test_nbreg_vce(ref, me, key):
    kw = dict(cluster="g") if key == "xn_pacl" else {}
    r = sp.nbreg("c2 ~ x1 + x2", me, tol=1e-12, **kw)
    _check(r, ref[key], lambda s: None if "alpha" in s else _plain(s), rtol=1e-8)


@pytest.mark.parametrize("model", ["re", "fe"])
def test_xtnbreg_models(ref, me, model):
    r = sp.xtnbreg("c2 ~ x1 + x2", me, entity="g", model=model, tol=1e-12)
    _check(r, ref[f"xn_{model}"], _plain, rtol=1e-7)


def test_xttobit_intpoints(ref, me):
    r = sp.xttobit(me, "to", ["x1", "x2"], "g", ll=0.0, ul=1.8, intpoints=12)
    _check(r, ref["xt_to"], lambda s: _plain(s).lstrip("/"), rtol=1e-7)


def _survival(stata: str):
    name = stata.split(":")[-1].lstrip("/")
    if name.startswith("var("):
        return None
    return {
        "lnsigma": "log(sigma)",
        "lngamma": "log(sigma)",
        "lntheta": "log(theta)",
    }.get(name, name)


MESTREG = {
    **{
        f"ms_{d}": dict(dist=d)
        for d in ("exponential", "weibull", "lognormal", "loglogistic", "gamma")
    },
    "ms_wcl": dict(vce="cluster", cluster="h"),
    "ms_rob": dict(vce="robust"),
    "ms_id": dict(x_random=["x1"], cov_type="identity"),
}


@pytest.mark.parametrize("key", sorted(MESTREG))
def test_mestreg_options(ref, me, key):
    r = sp.mestreg("ti ~ x1 + x2", me, event="d", group="g", **MESTREG[key])
    logs = "log(s)" if key == "ms_gamma" else "log(sigma)"
    _check(
        r,
        ref[key],
        lambda s: logs if s == "/logs" else _survival(s),
        rtol=1e-8,
    )
    # a common variance (covariance(identity)) is one row here, two in Stata
    var = {v for k, v in _coefs(ref[key]).items() if k.startswith("/var(")}
    vc = r.variance_components
    _close(_pairs(vc.iloc[:, 0], vc.iloc[:, 1]), _pairs(*zip(*var)), rtol=1e-6)


@pytest.mark.parametrize("vce", ["sr", "sc"])
@pytest.mark.parametrize(
    "dist", ["weibull", "lognormal", "loglogistic", "gompertz", "ggamma"]
)
def test_streg_distributions(ref, me, dist, vce):
    kw = dict(metric="ph") if dist == "weibull" else {}
    if vce == "sc":
        kw["cluster"] = "g"
    r = sp.survreg("ti ~ x1 + x2", me, event="d", dist=dist, **kw)
    _check(r, ref[f"{vce}_{dist}"], _survival, rtol=1e-8)


@pytest.mark.parametrize(
    "key,frailty", [("sf_gam", "gamma"), ("sf_inv", "invgaussian")]
)
def test_streg_shared_frailty(ref, me, key, frailty):
    r = sp.survreg(
        "ti ~ x1 + x2",
        me,
        event="d",
        metric="ph",
        shared="g",
        frailty=frailty,
        robust="streg",
    )
    _check(r, ref[key], _survival, rtol=1e-6)
