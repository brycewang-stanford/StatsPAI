"""Distributions, extremes, portfolios, clustering, robust scatter, skew-t
models and small panel tools vs Stata 18.

These functions were compared with R only. Stata side:
``_fixtures/_generate_side_s4_multi_Stata.do`` on the bytes the R tests read
(``side_s4_multi.csv`` holds the numbers of their json files). Commands:
``gammafit``, ``weibullfit``, ``betafit``, ``lognfit``, ``extreme``,
``lmoments``, ``hillplot``, ``gmvport``, ``ovport``, ``efrontier``, ``robmv``
and ``xtsur`` (SSC), ``mskewtreg`` / ``mskewnreg`` (Stata Journal st0207), and
the official ``mlexp``, ``poisson``, ``nbreg``, ``cluster``, ``xtgls``,
``correlate`` and ``egen rank()``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
S = pd.read_csv(
    FIX / "side_s4_multi_Stata.csv",
    index_col="key",
    skipinitialspace=True,
    na_values=["."],
)["value"]
M = pd.read_csv(FIX / "side_s4_multi.csv")
RET = pd.read_csv(FIX / "portfolio_returns.csv")[list("ABCDE")]
EC = pd.read_csv(FIX / "panel_ec_data.csv")


def close(ours, ref, rtol=1e-9, atol=0.0):
    np.testing.assert_allclose(
        np.asarray(ours, float), np.asarray(ref, float), rtol=rtol, atol=atol
    )


def mat(key):
    idx = [k for k in S.index if k.startswith(key + "[")]
    ij = np.array([[int(v) for v in k[len(key) + 1 : -1].split(";")] for k in idx])
    out = np.full(ij.max(axis=0), np.nan)
    out[ij[:, 0] - 1, ij[:, 1] - 1] = S[idx]
    return out


def col(name):
    return M[name].dropna().to_numpy()


# ------------------------------------------------------------- distributions
FAMILIES = {
    # family: (column, Stata key, order of Stata's parameters in ours)
    "gamma": ("gamma", "gamma", [0, 1]),
    "weibull": ("weibull", "weibull", [1, 0]),
    "beta": ("beta", "beta", [0, 1]),
    "lognormal": ("lognormal", "lognormal", [0, 1]),
    "exponential": ("exponential", "exponential", [0]),
    "geometric": ("geometric", "geometric", [0]),
    "chi2": ("chi2", "chi2", [0]),
    "logistic": ("logistic", "logistic", [0, 1]),
    "cauchy": ("cauchy", "cauchy", [0, 1]),
    "normal": ("logistic", "normal", [0, 1]),
    "t": ("cauchy", "t", [1, 2, 0]),
}


@pytest.mark.parametrize("dist", sorted(FAMILIES))
def test_fit_distribution(dist):
    column, key, order = FAMILIES[dist]
    fit = sp.fit_distribution(col(column), dist)
    close(fit.loglik, S[f"{key}.ll"], 1e-11)
    close(fit.coef["estimate"], mat(f"{key}.b")[0][order], 1e-6)
    close(fit.coef["se"], np.sqrt(mat(f"{key}.V")[0][order]), 1e-6)


@pytest.mark.parametrize(
    "law",
    ["std", "sstd", "ged", "sged", "ghyp", "hyp", "nig", "vg", "gld", "gld_rs"],
)
def test_fit_distribution_return_laws(law):
    """Densities written out in Mata and maximised there
    (``_generate_side_s4_laws_Stata.do``). Estimates within 1e-7 standard
    errors. The log densities of ``sstd``, ``ged``, ``sged`` and ``vg`` have a
    kink, so both sides take their second differences on one side of it."""
    ref = pd.read_csv(
        FIX / "side_s4_laws_Stata.csv", index_col="key", skipinitialspace=True
    )["value"]
    fit = sp.fit_distribution(pd.read_csv(FIX / "side_s4_laws.csv")["x"], law)
    k = [f"[1;{j}]" for j in range(1, len(fit.coef) + 1)]
    b, se = (ref[[f"law.{law}.{w}{j}" for j in k]].to_numpy() for w in ("b", "se"))
    assert fit.converged
    close(fit.loglik, ref[f"law.{law}.ll"], 1e-12)
    close(fit.coef["estimate"] / se, b / se, rtol=0, atol=1e-7)
    close(fit.coef["se"], se, 1e-6)


def test_fit_distribution_pareto():
    ref = pd.read_csv(
        FIX / "side_s4_laws_Stata.csv", index_col="key", skipinitialspace=True
    )["value"]
    x = pd.read_csv(FIX / "side_s4_laws.csv")["pareto"].dropna()
    fit = sp.fit_distribution(x, "pareto")
    want = ref[["law.pareto.min", "law.pareto.b[1;1]"]]
    # the shape has the closed form n / sum ln(x / min); paretofit stops 3e-9 off
    close(fit.coef["estimate"], want, 1e-8)
    close(fit.params["shape"], 1 / np.log(x / x.min()).mean(), 1e-12)
    close(fit.se["shape"], np.sqrt(ref["law.pareto.V[1;1]"]), 1e-6)
    close(fit.loglik, ref["law.pareto.ll"], 1e-11)


def test_fit_distribution_counts():
    fit = sp.fit_distribution(col("poisson"), "poisson")
    lam = np.exp(S["poisson.b[1;1]"])
    close(fit.loglik, S["poisson.ll"], 1e-11)
    close(fit.coef["estimate"], [lam])
    close(fit.coef["se"], [lam * np.sqrt(S["poisson.V[1;1]"])])
    fit = sp.fit_distribution(col("negative_binomial"), "negative binomial")
    b, v = mat("nb.b")[0], mat("nb.V")[0]  # log mu and log alpha, size = 1/alpha
    want = np.array([np.exp(-b[1]), np.exp(b[0])])
    close(fit.loglik, S["nb.ll"], 1e-11)
    close(fit.coef["estimate"], want, 1e-6)
    close(fit.coef["se"], want * np.sqrt(v[::-1]), 1e-6)


def test_fit_distribution_ks():
    close(
        sp.fit_distribution(col("gamma"), "gamma").ks_statistic,
        S["gamma.ks"],
        1e-6,
    )


# ------------------------------------------------------------ extreme values
@pytest.mark.parametrize("r", [1, 2, 4])
def test_gev_fit(r):
    top = M[[f"top{k}" for k in range(1, r + 1)]].dropna()
    fit = sp.gev_fit(top.to_numpy() if r > 1 else top["top1"], r=r)
    mu, lnsig, xi = mat(f"gev{r}.b")[0]
    close(fit.loglik, S[f"gev{r}.ll"], 1e-11)
    close([fit.mu, fit.sigma, fit.xi], [mu, np.exp(lnsig), xi], 1e-6)
    se = np.sqrt(mat(f"gev{r}.V")[0]) * [1, np.exp(lnsig), 1]
    close(fit.se[["mu", "sigma", "xi"]], se, 1e-6)


def test_lmoments():
    tab = sp.lmoments(col("top1")).table
    close(tab["l_moment"], [S[f"lmom.l_{k}"] for k in range(1, 5)], 1e-12)
    close(tab["ratio"].to_numpy()[2:], S[["lmom.t_3", "lmom.t_4"]], 1e-12)
    close(tab["l_moment"].iloc[1] / tab["l_moment"].iloc[0], S["lmom.t"], 1e-12)


@pytest.mark.parametrize("tail", ["lower", "upper"])
def test_hill(tail):
    x = pd.read_csv(FIX / "risk_tail_returns.csv")["r"]
    ks = [15, 50, 200]
    tab = sp.hill(x, ks, tail=tail).table
    close(tab["alpha"], [S[f"hill.{tail}.{k}"] for k in ks], 1e-12)


# ---------------------------------------------------------------- portfolios
# The three commands turn the mean of log returns m into exp(m) - 1.
SIMPLE = {"mean": np.expm1(RET.mean()), "cov": RET.cov()}


def test_portfolio_inputs():
    close(SIMPLE["mean"], mat("port.mean")[:, 0], 1e-12)
    close(SIMPLE["cov"], mat("port.cov"), 1e-12)


@pytest.mark.parametrize(
    "case, options",
    [
        ("gmv_shorts", {"shorts": True}),
        ("gmv", {}),
        ("tan_shorts", {"objective": "tangency", "rf": 1e-4, "shorts": True}),
    ],
)
def test_portfolio_optimize(case, options):
    fit = sp.portfolio_optimize(**SIMPLE, **options)
    close(fit.weights, mat(f"port.{case}.weights")[:, 0], rtol=0, atol=1e-7)
    close(fit.risk_contributions, mat(f"port.{case}.pcr")[:, 0], rtol=0, atol=1e-7)
    if f"port.{case}.sd" in S.index:
        close(fit.volatility, S[f"port.{case}.sd"])
    if f"port.{case}.ret" in S.index:
        close(fit.expected_return, S[f"port.{case}.ret"], 1e-7)
    if f"port.{case}.sharpe" in S.index:
        close(fit.sharpe_ratio, S[f"port.{case}.sharpe"])


def test_gmvport_with_a_binding_upper_bound_is_not_the_minimum():
    """Ours satisfies the same bounds with a variance 9 percent lower (R's
    quadprog gives our weights, ``test_portfolio_parity.py``)."""
    fit = sp.portfolio_optimize(**SIMPLE, lower=0.1, upper=0.35)
    theirs = mat("port.gmv_box.weights")[:, 0]
    var = theirs @ mat("port.cov") @ theirs
    assert np.all((fit.weights > 0.1 - 1e-9) & (fit.weights < 0.35 + 1e-9))
    assert fit.volatility**2 < 0.92 * var


def test_ovport_without_shorts_is_a_grid_search():
    """``ovport, noshort`` keeps the best of ``nport()`` frontier points, so
    its Sharpe ratio is just below the maximum."""
    fit = sp.portfolio_optimize(**SIMPLE, objective="tangency", rf=1e-4)
    assert 0 < fit.sharpe_ratio - S["port.tan.sharpe"] < 2e-5
    close(fit.weights, mat("port.tan.weights")[:, 0], rtol=0, atol=0.02)


@pytest.mark.parametrize("shorts, tag", [(True, "ws"), (False, "wos")])
def test_portfolio_frontier(shorts, tag):
    ret, sd = mat(f"port.ref{tag}")[:, 0], mat(f"port.sdef{tag}")[:, 0]
    ok = np.isfinite(ret) & (ret <= SIMPLE["mean"].max())
    fit = sp.portfolio_frontier(**SIMPLE, targets=ret[ok], shorts=shorts)
    close(fit.table["volatility"], sd[ok], 1e-9)
    close(fit.weights, mat(f"port.wef{tag}")[ok], rtol=0, atol=1e-6)


# ---------------------------------------------------------------- clustering
LINKAGE = {
    ("complete", "euclidean"): "completelinkage.L2",
    ("single", "euclidean"): "singlelinkage.L2",
    ("average", "euclidean"): "averagelinkage.L2",
    ("mcquitty", "euclidean"): "waveragelinkage.L2",
    ("ward.D", "sqeuclidean"): "wardslinkage.L2squared",
    ("centroid", "sqeuclidean"): "centroidlinkage.L2squared",
    ("median", "sqeuclidean"): "medianlinkage.L2squared",
    ("average", "manhattan"): "averagelinkage.L1",
    ("complete", "maximum"): "completelinkage.Linfinity",
    ("single", "manhattan"): "singlelinkage.L1",
}


@pytest.mark.parametrize("method, metric", sorted(LINKAGE))
def test_hclust(method, metric):
    key = "hc." + LINKAGE[method, metric]
    data = pd.read_csv(FIX / "pc_regression_cluster.csv")
    fit = sp.hclust(data, method=method, metric=metric)
    close(np.sort(fit.height), np.sort(mat(key + ".h")[:, 0]), 1e-12)
    for k in (4, 7):
        if f"{key}.cut{k}[1;1]" not in S.index:
            assert method in ("centroid", "median")  # reversals: Stata refuses
            continue
        ref = mat(f"{key}.cut{k}")[:, 0]
        pairs = {(a, b) for a, b in zip(fit.cut(k), ref)}
        assert len(pairs) == k == len(set(ref))  # same groups, other numbering


# --------------------------------------------- robust location and scatter
@pytest.mark.parametrize("method", ["s", "mm"])
def test_robust_cov_s_and_mm(method):
    fit = sp.robust_cov(M[["rob1", "rob2"]].dropna(), method)
    close(fit.center, mat(f"rob.{method}.mu")[0], 1e-8)
    close(fit["cov"], mat(f"rob.{method}.cov"), 1e-8)


def test_robust_cov_mcd():
    x = M[["rob1", "rob2"]].dropna()
    raw = sp.robust_cov(x, "mcd", reweight=False, small_sample=False)
    close(raw.center, mat("rob.mcd_raw.mu")[0])
    close(raw["cov"], mat("rob.mcd_raw.cov"))
    close(raw.objective, S["rob.mcd_raw.logdet"])
    # The reweighted covariance has a consistency factor c(a) = a / F4(q2(a)).
    # Ours (robustbase) takes a = 0.975, the nominal share kept; robmv takes
    # the share really kept, 42 of 48 here, and stores c in e(cdelta).

    def factor(a):
        return a / stats.chi2.cdf(stats.chi2.ppf(a, 2), 4)

    for tag, small in (("full", True), ("nosmall", False)):
        kept = sp.robust_cov(x, "mcd", small_sample=small, consistency="kept")
        close(kept.center, mat(f"rob.mcd_{tag}.mu")[0])
        close(kept["cov"], mat(f"rob.mcd_{tag}.cov"))
        fit = sp.robust_cov(x, "mcd", small_sample=small)
        share = float(np.mean(fit.weights))
        close(factor(share), S[f"rob.mcd_{tag}.cdelta"])
        close(fit.center, mat(f"rob.mcd_{tag}.mu")[0])
        close(
            fit["cov"] * factor(share) / factor(0.975),
            mat(f"rob.mcd_{tag}.cov"),
        )


# -------------------------------------------------------------------- skew-t
@pytest.mark.parametrize("family, key", [("skew_t", "skt"), ("skew_normal", "skn")])
def test_skew_t_fit(family, key):
    fit = sp.skew_t_fit(M[["sk1", "sk2"]].dropna(), family)
    # Stata: locations, slants, scale (11, 12, 22), df
    order = [0, 1, 4, 5, 6, 2, 3] + ([7] if family == "skew_t" else [])
    close(fit.loglik, S[f"{key}.ll"], 1e-11)
    close(fit.coef["estimate"], mat(f"{key}.b")[0][order], 1e-6)
    close(fit.coef["se"], np.sqrt(mat(f"{key}.V")[0][order]), 1e-6)


def test_skew_t():
    q = [[0, 0], [1, -2], [3, 1], [-4, 5]]
    args = [0.1, -0.2], [[1, 0.4], [0.4, 2]], [1.5, -0.8]
    for tag, model in (("5", sp.skew_t(*args, 5)), ("0", sp.skew_t(*args))):
        close(model.pdf(q), [S[f"skew.pdf{tag}.{k}"] for k in range(1, 5)], 1e-11)
        # quadrature on both sides
        close(model.cdf(q), [S[f"skew.cdf{tag}.{k}"] for k in range(1, 5)], 1e-7, 1e-10)
    one = sp.skew_t(0.1, 1.3**2, 2.0, 4)
    close(one.pdf([-1, 0, 2]), [S[f"skew.u.pdf.{k}"] for k in (1, 2, 3)], 1e-12)
    close(one.cdf([-1, 0, 2]), [S[f"skew.u.cdf.{k}"] for k in (1, 2, 3)], 1e-12)
    close(one.ppf([0.01, 0.5, 0.99]), [S[f"skew.u.ppf.{k}"] for k in (1, 2, 3)], 1e-9)


# --------------------------------------------------------------- panel tools
def test_pseudo_observations():
    data = pd.read_csv(FIX / "pc_regression_pobs.csv")
    for ties, key in (("average", "r"), ("min", "t"), ("max", "f")):
        close(sp.pseudo_observations(data, ties=ties), mat(f"pobs.{key}"), 1e-14)


def test_cortab():
    data = pd.read_csv(FIX / "panel_het.csv")
    tab = sp.cortab(data, "y", id="id", time="t", group="region")
    close(tab, mat("cortab"), 1e-12)


@pytest.mark.parametrize("case", ["pooling", "fd", "within", "pooling_unb"])
def test_pggls(case):
    model = case.split("_")[0]
    data = EC[EC["keep"] == 1] if case.endswith("unb") else EC
    fit = sp.pggls(data, "y ~ x1 + x2", id="id", time="t", model=model)
    names = ["x1", "x2"] + (["Intercept"] if model != "within" else [])
    b, se = mat(f"pggls.{case}.b")[0], np.sqrt(mat(f"pggls.{case}.V")[0])
    params = pd.Series(np.asarray(fit.params), index=_names(fit))
    errors = pd.Series(np.asarray(fit.std_errors), index=_names(fit))
    close(params[names], b)
    close(errors[names], se)


def _names(fit):
    return [
        "Intercept" if "ntercept" in str(n) or n == "const" else str(n)
        for n in fit.params.index
    ]


EQ = {"a": ("y1", ["x1", "x2", "w"]), "b": ("y2", ["x3", "x4"])}
ORDER = ["a:x1", "a:x2", "a:w", "a:Intercept", "b:x3", "b:x4", "b:Intercept"]


@pytest.mark.parametrize("step", ["one", "multi", "T7"])
def test_panel_system(step):
    """``xtsur`` reports the between divisor N - 1 in ``e(sigma_u)`` and
    weights with N: ``T s_u + s_e`` is shrunk by (N - 1)/N in its GLS step.
    With that matrix the coefficients and standard errors are ours. ``T7``
    is the group of 12 units with all periods of the unbalanced panel."""
    se, su = mat(f"xtsur.{step}.se"), mat(f"xtsur.{step}.su")
    n, t = (12, 7) if step == "T7" else (40, 7)
    d = EC
    if step == "T7":
        k = EC[EC["keep"] == 1]
        d = k[k.groupby("id")["t"].transform("size") == 7]
    assert d["id"].nunique() == n
    fit = sp.panel_system(EQ, d, id="id", sigma_e=se, sigma_u=su, sigma_u_divisor="N-1")
    close(fit.sigma_u, ((t * su + se) * (n - 1) / n - se) / t)
    close(fit.params[ORDER], mat(f"xtsur.{step}.b")[0], 1e-6)
    close(fit.std_errors[ORDER], np.sqrt(mat(f"xtsur.{step}.V")[0]), 1e-6)


def test_panel_system_sigma_u_divisor_input():
    eye = np.eye(2)
    with pytest.raises(sp.MethodIncompatibility):
        sp.panel_system(EQ, EC, id="id", sigma_u_divisor="N-1")
    with pytest.raises(sp.MethodIncompatibility):  # units of unequal lengths
        sp.panel_system(
            *(EQ, unequal("less1")),
            id="id",
            sigma_e=eye,
            sigma_u=eye,
            sigma_u_divisor="N-1",
        )


def unequal(case):
    if case in ("unb", "rev"):
        d = EC[EC["keep"] == 1].copy()
        if case == "rev":
            d["id"] = 41 - d["id"]
        return d
    return EC[~((EC["id"] == int(case[-1])) & (EC["t"] == 7))]


def sur_deviance(d, b, se, su):
    """log|Omega| and the GLS objective e' Omega^-1 e, unit by unit from the
    2T x 2T covariance ``I kron se + J kron su`` of the model."""
    e = np.column_stack(
        [
            d["y1"] - d[["x1", "x2", "w"]] @ b[:3] - b[3],
            d["y2"] - d[["x3", "x4"]] @ b[4:6] - b[6],
        ]
    )
    logdet = quad = 0.0
    for rows in d.groupby("id").indices.values():
        t = len(rows)
        om = np.kron(np.eye(t), se) + np.kron(np.ones((t, t)), su)
        v = e[rows].ravel()
        logdet += np.linalg.slogdet(om)[1]
        quad += v @ np.linalg.solve(om, v)
    return logdet, quad


@pytest.mark.parametrize("case", ["unb", "rev", "less1", "less2"])
def test_panel_system_unequal_lengths_xtsur_is_not_gls(case):
    """On panels of unequal lengths ``xtsur`` does not solve its own problem.

    At the covariances it reports, the GLS objective is lower at our
    coefficients than at its coefficients, and our solution is stationary.
    At its complete answer the Gaussian likelihood is lower than at ours."""
    d = unequal(case)
    b, se, su = (mat(f"xtsur.{case}.{k}") for k in ("b", "se", "su"))
    at_its = sp.panel_system(EQ, d, id="id", sigma_e=se, sigma_u=su)
    ours = at_its.params[ORDER].to_numpy()
    q_ref = sur_deviance(d, b[0], se, su)[1]
    q_our = sur_deviance(d, ours, se, su)[1]
    assert q_ref > q_our + 5.0
    for j in range(7):  # normal equations, by central differences
        h = np.zeros(7)
        h[j] = 1e-3
        up, dn = (sur_deviance(d, ours + s * h, se, su)[1] for s in (1, -1))
        assert abs(up - dn) < 1e-6 * (up + dn - 2 * q_our)
    fit = sp.panel_system(EQ, d, id="id", iterate=True)
    full = sur_deviance(d, fit.params[ORDER].to_numpy(), fit.sigma_e, fit.sigma_u)
    assert sum(sur_deviance(d, b[0], se, su)) > sum(full) + 5.0


def test_panel_system_unequal_lengths_unit_numbers():
    """Unit numbers are labels. Reversing them moves every coefficient of
    ``xtsur`` and leaves ours; taking one period from unit 1 or from unit 2
    gives ``xtsur`` a variance of 28.9 or 5.9 for the first unit effect,
    against 5.9 for ours in both."""
    b, rev = mat("xtsur.unb.b")[0], mat("xtsur.rev.b")[0]
    assert np.min(np.abs(b - rev)) > 0.03
    fits = [
        sp.panel_system(EQ, unequal(c), id="id", iterate=True) for c in ("unb", "rev")
    ]
    close(fits[0].params, fits[1].params, 1e-9)
    close(fits[0].std_errors, fits[1].std_errors, 1e-9)
    assert mat("xtsur.less1.su")[0, 0] > 28 and mat("xtsur.less2.su")[0, 0] < 6
    for c in ("less1", "less2"):
        su = np.asarray(sp.panel_system(EQ, unequal(c), id="id", iterate=True).sigma_u)
        close(su[0, 0], 5.88, 1e-3)
