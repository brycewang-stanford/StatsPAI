"""One weighted call per public function that takes observation weights.

``CALLS[name]`` is ``(frame, call)``: ``call`` takes the frame, whose column
``w`` holds the weights, and returns the result of ``sp.<name>``.
``NOT_ROW_WEIGHTS`` says for every other argument with "weight" in its name
what it is. Used by ``tests/_weights_scan.py``.
"""

from __future__ import annotations

import functools
from typing import Any, Callable, Dict, Tuple

import numpy as np
import pandas as pd

import statspai as sp

X = ["x", "x1"]


def _of_the_weighted(d: pd.DataFrame, values: np.ndarray, kept: Any = True) -> float:
    """One number of a result with one entry per row: rows of positive weight."""
    w = d.w.to_numpy()
    return float(np.sum(values[(w > 0) & kept] ** 3))


@functools.lru_cache(maxsize=None)
def frame(name: str) -> pd.DataFrame:
    """A data set with a column ``w`` of positive weights."""
    return FRAMES[name]()


def _rows() -> pd.DataFrame:
    rng = np.random.default_rng(11)
    n = 240
    d = pd.DataFrame({k: rng.normal(size=n) for k in ("x", "x1", "x2", "z", "u")})
    d["g"], d["s"] = np.arange(n) % 20, rng.integers(0, 3, n)
    d["id"] = np.arange(n)
    d["d"] = (0.4 * d.x + 0.8 * d.z + rng.normal(size=n) > 0).astype(int)
    d["d2"] = (0.3 * d.x1 + 0.4 * d.d + rng.normal(size=n) > 0.2).astype(int)
    d["arm"] = rng.integers(0, 3, n)
    d["e"] = 0.8 * d.z + 0.5 * d.u + rng.normal(size=n)
    d["m"] = 0.5 * d.d + 0.4 * d.x + rng.normal(size=n)
    d["y"] = 1 + d.x + 0.5 * d.d + 0.4 * d.e + 0.3 * d.m + d.u + rng.normal(size=n)
    d["yb"] = (0.6 * d.x + 0.4 * d.d + rng.normal(size=n) > 0).astype(int)
    d["yb2"] = (0.4 * d.x1 + 0.4 * d.yb + rng.normal(size=n) > 0).astype(int)
    d["ypos"] = np.exp(0.3 * d.x + 0.4 * rng.normal(size=n))
    d["ypos2"] = np.exp(0.2 * d.x1 + 0.5 * rng.normal(size=n))
    d["ycens"] = d.y.clip(lower=0.5)
    d["count"] = rng.negative_binomial(3, 3 / (3 + np.exp(0.5 + 0.4 * d.x)))
    d["count2"] = rng.poisson(np.exp(0.2 + 0.3 * d.x1))
    d["ord"] = pd.cut(d.x + rng.normal(size=n), [-9, -0.5, 0.7, 9], labels=False)
    d["lo"] = np.floor(d.y)
    d["hi"] = d.lo + 1
    d["sel"] = (0.7 + 0.8 * d.z + 0.4 * d.d + rng.normal(size=n) > 0).astype(int)
    d["ysel"] = d.y.where(d.sel == 1)
    d["ybsel"] = d.yb.where(d.sel == 1)
    t1, t2 = rng.exponential(np.exp(-0.4 * d.x)), rng.exponential(1.5, n)
    c = rng.exponential(3, n)
    d["t"] = np.minimum(np.minimum(t1, t2), c) + 0.01
    d["ev"] = (np.minimum(t1, t2) <= c).astype(int)
    d["cause"] = np.where(d.ev == 0, 0, np.where(t1 < t2, 1, 2))
    d["td"] = np.clip(np.ceil(d.t * 3), 1, 5).astype(int)
    d["x_err"], d["x_err2"] = d.x + 0.5 * d.u, d.x + 0.5 * rng.normal(size=n)
    d["dose"] = 0.5 * d.x + rng.normal(size=n)
    d["r"] = d.x - 0.1
    d["yr"] = 1 + d.r + 1.5 * (d.r >= 0) + 0.5 * rng.normal(size=n)
    d["p01"] = d.x.rank() / 300
    d["w"] = rng.uniform(0.5, 3, n)
    return d


def _panel() -> pd.DataFrame:
    """Staggered adoption: 48 units, 6 periods, weights fixed within unit."""
    rng = np.random.default_rng(5)
    units, periods = 48, 6
    p = pd.DataFrame(
        {
            "id": np.repeat(np.arange(units), periods),
            "t": np.tile(np.arange(1, periods + 1), units),
        }
    )
    first = np.tile([0, 0, 4, 5], units // 4)
    p["first"] = np.repeat(first, periods)
    p["ever"] = (p["first"] > 0).astype(int)
    p["d"] = ((p["first"] > 0) & (p.t >= p["first"])).astype(int)
    p["post"] = (p.t >= 4).astype(int)
    p["x"] = rng.normal(size=len(p))
    p["x0"] = np.repeat(rng.normal(size=units), periods)
    p["elig"] = p.id // 4 % 2
    a = np.repeat(rng.normal(size=units), periods)
    p["y"] = a + 0.2 * p.t + 0.5 * p.x + p.d + rng.normal(size=len(p))
    p["ypos"] = np.exp(0.3 * p.y)
    p["count"] = rng.poisson(np.exp(0.5 + 0.2 * p.x + 0.2 * a))
    p["w"] = np.repeat(rng.uniform(0.5, 3, units), periods)
    return p


def _two() -> pd.DataFrame:
    p = _panel()
    p = p[p.t.isin([3, 4]) & (p["first"] != 5)].copy()
    p["post"] = (p.t == 4).astype(int)
    p["ever"] = (p["first"] == 4).astype(int)
    return p.reset_index(drop=True)


def _cells() -> pd.DataFrame:
    """One row per group and category, with the head count as the weight."""
    cells = _rows().groupby(["d", "g"], as_index=False)["y"].mean()
    cells["w"] = np.random.default_rng(8).uniform(0.5, 3, len(cells))
    return cells


def _regions() -> pd.DataFrame:
    rng = np.random.default_rng(2)
    n = 120
    s = pd.DataFrame(rng.dirichlet(np.ones(6), n), columns=[f"s{k}" for k in range(6)])
    shock = rng.normal(size=6)
    s["b"] = s.to_numpy() @ shock + 0.3 * rng.normal(size=n)
    s["x"] = rng.normal(size=n)
    s["y"] = 0.5 * s.b + 0.3 * s.x + rng.normal(size=n)
    s["g"] = np.arange(n) % 15
    draws = pd.DataFrame(rng.normal(size=(n, 60)), columns=DRAWS)
    s["w"] = rng.uniform(0.5, 3, n)
    return pd.concat([s, draws], axis=1)


def _months() -> pd.DataFrame:
    rng = np.random.default_rng(4)
    s = pd.DataFrame(
        {"month": np.repeat(np.arange(24), 60), "stock": np.tile(np.arange(60), 24)}
    )
    s["bm"] = rng.normal(size=len(s))
    s["ret"] = 0.2 * s.bm + rng.normal(size=len(s))
    s["w"] = rng.uniform(0.5, 3, len(s))
    return s


FRAMES: Dict[str, Callable[[], pd.DataFrame]] = {
    "rows": _rows,
    "panel": _panel,
    "two": _two,
    "cells": _cells,
    "regions": _regions,
    "months": _months,
}

DRAWS = [f"draw{k}" for k in range(60)]
SHARES = [f"s{k}" for k in range(6)]
SHOCKS = pd.Series(np.linspace(-1, 1.5, 6) ** 2 + 0.1, index=SHARES)


def _sharp(d: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    return d[SHARES], SHOCKS


def _grf(d: pd.DataFrame) -> Dict[str, Any]:
    return {"weights": d.w.to_numpy(), "n_estimators": 40, "random_state": 1}


def _ring(d: pd.DataFrame) -> np.ndarray:
    n = len(d)
    m = np.zeros((n, n))
    i = np.arange(n)
    m[i, (i - 1) % n] = m[i, (i + 1) % n] = 1.0
    return m


def _trial(d: pd.DataFrame) -> Any:
    protocol = sp.target_trial_protocol(
        eligibility="x > -9",
        treatment_strategies=["a", "b"],
        assignment="randomization",
        time_zero="visit",
        followup_end="end",
        outcome="y",
        causal_contrast="ITT",
        analysis_plan="weighted regression",
        baseline_covariates=X,
    )
    return sp.target_trial_emulate(
        protocol, d, outcome_col="y", treatment_col="d", weights=d.w.to_numpy()
    )


@functools.lru_cache(maxsize=1)
def _logit() -> Any:
    """One fit on all rows; only the averaging is weighted."""
    return sp.logit("yb ~ x + d", frame("rows"))


Call = Callable[[pd.DataFrame], Any]
STAG: Dict[str, Any] = dict(group="id", time="t", first_treat="first")
CS: Dict[str, Any] = dict(g="first", t="t", i="id")

CALLS: Dict[str, Tuple[str, Call]] = {
    # ------------------------------------------------------ regressions
    "regress": ("rows", lambda d: sp.regress("y ~ x + x1", d, weights="w")),
    "ivreg": ("rows", lambda d: sp.ivreg("y ~ (e ~ z) + x", d, weights="w")),
    "iv": ("rows", lambda d: sp.iv("y ~ (e ~ z) + x", d, weights="w")),
    "glm": ("rows", lambda d: sp.glm("yb ~ x", d, family="binomial", weights="w")),
    "logit": ("rows", lambda d: sp.logit("yb ~ x + x1", d, weights="w")),
    "probit": ("rows", lambda d: sp.probit("yb ~ x + x1", d, weights="w")),
    "cloglog": ("rows", lambda d: sp.cloglog("yb ~ x + x1", d, weights="w")),
    "poisson": ("rows", lambda d: sp.poisson("count ~ x", d, weights="w")),
    "nbreg": ("rows", lambda d: sp.nbreg("count ~ x", d, weights="w")),
    "ppmlhdfe": ("rows", lambda d: sp.ppmlhdfe("count ~ x | g", d, weights="w")),
    "qreg": ("rows", lambda d: sp.qreg(d, "y ~ x", weights="w")),
    "tobit": ("rows", lambda d: sp.tobit(d, y="ycens", x=X, ll=0.5, weights="w")),
    "intreg": (
        "rows",
        lambda d: sp.intreg(d, y_lower="lo", y_upper="hi", x=X, weights="w"),
    ),
    "heckman": (
        "rows",
        lambda d: sp.heckman(
            d, y="ysel", x=["x"], select="sel", z=["z"], method="ml", weights="w"
        ),
    ),
    "heckprobit": (
        "rows",
        lambda d: sp.heckprobit(
            d, y="ybsel", x=["x"], select="sel", z=["x", "z"], weights="w"
        ),
    ),
    "count_reg": ("rows", lambda d: sp.count_reg("count ~ x", d, weights="w")),
    "gnbreg": ("rows", lambda d: sp.gnbreg("count ~ x", d, weights="w")),
    "gpoisson": ("rows", lambda d: sp.gpoisson("count ~ x", d, weights="w")),
    "cpoisson": (
        "rows",
        lambda d: sp.cpoisson(
            "c4 ~ x", d.assign(c4=d["count"].clip(upper=4)), ul=4, weights="w"
        ),
    ),
    "bivariate_count": (
        "rows",
        lambda d: sp.bivariate_count("count ~ x", "count2 ~ x1", d, weights="w"),
    ),
    "bipoisson": (
        "rows",
        lambda d: sp.bipoisson("count ~ x", "count2 ~ x1", d, weights="w"),
    ),
    "gengam": ("rows", lambda d: sp.gengam("ypos ~ x", d, weights="w")),
    "pglm": ("rows", lambda d: sp.pglm("ypos ~ x", d, weights="w")),
    "nls": (
        "rows",
        lambda d: sp.nls(
            "ypos ~ {a} * exp({b} * x)", d, start={"a": 1.0, "b": 0.1}, weights="w"
        ),
    ),
    "eivreg": (
        "rows",
        lambda d: sp.eivreg("y ~ x + x1", d, reliability={"x": 0.9}, weights="w"),
    ),
    "simex": (
        "rows",
        lambda d: sp.simex("y ~ x + x1", d, error_sd={"x": 0.3}, B=20, weights="w"),
    ),
    "cme": (
        "rows",
        lambda d: sp.cme(
            "y ~ xi + x1", d, measurements={"xi": ["x_err", "x_err2"]}, weights="w"
        ),
    ),
    "noisy_covariates": (
        "rows",
        lambda d: sp.noisy_covariates(d, "y", "d", ["x", "x1", "x2"], weights="w"),
    ),
    "eregress": (
        "rows",
        lambda d: sp.eregress("y ~ x", d, endogenous="e ~ x + z", weights="w"),
    ),
    "eprobit": (
        "rows",
        lambda d: sp.eprobit("yb ~ x", d, endogenous="e ~ x + z", weights="w"),
    ),
    "eoprobit": (
        "rows",
        lambda d: sp.eoprobit("ord ~ x", d, endogenous="e ~ x + z", weights="w"),
    ),
    "eintreg": (
        "rows",
        lambda d: sp.eintreg("lo + hi ~ x", d, endogenous="e ~ x + z", weights="w"),
    ),
    "fmm": ("rows", lambda d: sp.fmm("y ~ x", d, k=2, seed=1, n_starts=2, weights="w")),
    "gsem": (
        "rows",
        lambda d: sp.gsem(
            ["yb ~ x + L", "yb2 ~ x1 + L", "d2 ~ L"],
            d,
            family="bernoulli",
            latent="L",
            weights="w",
        ),
    ),
    "mtreatreg": (
        "rows",
        lambda d: sp.mtreatreg(
            "count ~ x",
            d,
            mtreat="arm ~ x + z",
            base_value=0,
            family="poisson",
            weights="w",
        ),
    ),
    "feols": ("rows", lambda d: sp.feols("y ~ x + x1 | g", d, weights="w")),
    "fepois": ("rows", lambda d: sp.fepois("count ~ x | g", d, weights="w")),
    "feglm": ("rows", lambda d: sp.feglm("yb ~ x | s", d, family="logit", weights="w")),
    "hdfe_ols": ("rows", lambda d: sp.hdfe_ols("y ~ x + x1 | g", d, weights="w")),
    "absorb_ols": (
        "rows",
        lambda d: sp.absorb_ols(
            d.y.to_numpy(), d[X].to_numpy(), d.g.to_numpy(), weights=d.w.to_numpy()
        ),
    ),
    "fast.feols": ("rows", lambda d: sp.fast.feols("y ~ x + x1 | g", d, weights="w")),
    "fast.fepois": (
        "rows",
        lambda d: sp.fast.fepois("count ~ x + x1 | g", d, weights="w"),
    ),
    "fast.feols_jax": (
        "rows",
        lambda d: sp.fast.feols_jax("y ~ x + x1 | g", d, weights="w"),
    ),
    "demean": (
        "rows",
        lambda d: _of_the_weighted(
            d, *sp.demean(d.y.to_numpy(), d.g.to_numpy(), weights=d.w.to_numpy())
        ),
    ),
    "Absorber": (
        "rows",
        lambda d: _of_the_weighted(
            d,
            sp.Absorber(d.g.to_numpy(), weights=d.w.to_numpy()).demean(d.y.to_numpy()),
        ),
    ),
    "panel": (
        "panel",
        lambda d: sp.panel(
            d, "y ~ x + d", entity="id", time="t", method="fe", weights="w"
        ),
    ),
    "xtnbreg": (
        "panel",
        lambda d: sp.xtnbreg("count ~ x", d, entity="id", model="pooled", weights="w"),
    ),
    "path_analysis": (
        "rows",
        lambda d: sp.path_analysis("m ~ x\ny ~ m + x", d, weights="w"),
    ),
    "anova": ("rows", lambda d: sp.anova("y ~ x + C(s)", d, weights="w")),
    "standardize_coefs": (
        "rows",
        lambda d: sp.standardize_coefs(
            sp.feols("y ~ x | g", d, weights="w"), data=d, weights="w"
        ),
    ),
    "interflex": ("rows", lambda d: sp.interflex(d, y="y", d="d", x="x", weights="w")),
    "shapley_r2": (
        "rows",
        lambda d: sp.shapley_r2(d, y="y", x=["x", "x1", "e"], weights="w"),
    ),
    "spautolm": ("rows", lambda d: sp.spautolm(_ring(d), d, "y ~ x", weights="w")),
    "cross_validate": (
        "rows",
        lambda d: sp.cross_validate(
            d, "ols", formula="y ~ x", weights="w", engines=["statspai"]
        ),
    ),
    "bayes_regress": (
        "rows",
        lambda d: sp.bayes_regress(
            "y ~ x", d, draws=60, burnin=10, seed=1, weights="w"
        ),
    ),
    "inla": ("rows", lambda d: sp.inla("y ~ x", d, weights="w")),
    "dirichlet_mle": (
        "regions",
        lambda d: sp.dirichlet_mle(d[SHARES].to_numpy(), weights=d.w.to_numpy()),
    ),
    # ------------------------------------- after a regression
    "avg_predictions": (
        "rows",
        lambda d: sp.avg_predictions(_logit(), newdata=d, wts="w"),
    ),
    "avg_slopes": ("rows", lambda d: sp.avg_slopes(_logit(), "x", newdata=d, wts="w")),
    "avg_comparisons": (
        "rows",
        lambda d: sp.avg_comparisons(_logit(), "d", newdata=d, wts="w"),
    ),
    "predictions": (
        "rows",
        lambda d: sp.predictions(_logit(), by="d", newdata=d, wts="w"),
    ),
    "slopes": ("rows", lambda d: sp.slopes(_logit(), "x", by="d", newdata=d, wts="w")),
    "comparisons": (
        "rows",
        lambda d: sp.comparisons(_logit(), "d", by="s", newdata=d, wts="w"),
    ),
    # ------------------------------------------------------ smoothing
    "kdensity": ("rows", lambda d: sp.kdensity(d, x="x", weights="w")),
    "loess": ("rows", lambda d: sp.loess(d, y="y", x="x", weights="w")),
    "smooth_spline": ("rows", lambda d: sp.smooth_spline(d, y="y", x="x", weights="w")),
    "isotonic": ("rows", lambda d: sp.isotonic(d, "y", "x", weights="w")),
    "binscatter": (
        "rows",
        lambda d: sp.binscatter(d, y="y", x="x", n_bins=8, weights="w"),
    ),
    "tree": ("rows", lambda d: sp.tree(d, "y", X, n_folds=0, weights="w")),
    "boosting": (
        "rows",
        lambda d: sp.boosting(
            d, "y", X, n_trees=20, subsample=1.0, seed=1, weights="w"
        ),
    ),
    "random_forest": (
        "rows",
        lambda d: sp.random_forest(d, "y", X, n_trees=20, seed=1, weights="w"),
    ),
    "neural_net": (
        "rows",
        lambda d: sp.neural_net(d, "y", X, hidden=2, n_starts=1, seed=1, weights="w"),
    ),
    "conditional_density": (
        "rows",
        lambda d: sp.conditional_density(d, y="dose", covariates=X, weights="w"),
    ),
    "support_points": (
        "rows",
        lambda d: sp.support_points(d[X], 10, seed=1, weights=d.w.to_numpy()),
    ),
    # -------------------------------------------------- tables, indices
    "sumstats": (
        "rows",
        lambda d: sp.sumstats(d, vars=["y", "x"], output="dataframe", weights="w"),
    ),
    "collapse": (
        "rows",
        lambda d: sp.collapse(d, "(mean) y (sd) x (count) n=y", by="s", weights="w"),
    ),
    "summary_index": (
        "rows",
        lambda d: sp.summary_index(d, ["y", "m", "x"], treat="d", weights="w"),
    ),
    "orthog": ("rows", lambda d: sp.orthog(d, ["x", "e", "m"], weights="w")),
    "orthpoly": ("rows", lambda d: sp.orthpoly(d, "x", degree=2, weights="w")),
    "leave_out_mean": ("rows", lambda d: sp.leave_out_mean(d, "y", "s", weights="w")),
    "centrography": (
        "rows",
        lambda d: sp.centrography(d[X].to_numpy(), weights=d.w.to_numpy()),
    ),
    "auc": (
        "rows",
        lambda d: sp.auc(d.yb.to_numpy(), d.x.to_numpy(), weights=d.w.to_numpy()),
    ),
    "roc_curve": (
        "rows",
        lambda d: sp.roc_curve(d.yb.to_numpy(), d.x.to_numpy(), weights=d.w.to_numpy()),
    ),
    "inequality_index": (
        "rows",
        lambda d: sp.inequality_index(d.ypos.to_numpy(), weights=d.w.to_numpy()),
    ),
    "shapley_inequality": (
        "rows",
        lambda d: sp.shapley_inequality(d, y="ypos", x=X, weights="w"),
    ),
    "source_decompose": (
        "rows",
        lambda d: sp.source_decompose(d, sources=["ypos", "ypos2"], weights="w"),
    ),
    "subgroup_decompose": (
        "rows",
        lambda d: sp.subgroup_decompose(d, y="ypos", by="s", weights="w"),
    ),
    "dfl_decompose": (
        "rows",
        lambda d: sp.dfl_decompose(d, y="y", group="d", x=X, weights="w"),
    ),
    "ffl_decompose": (
        "rows",
        lambda d: sp.ffl_decompose(d, y="y", group="d", x=X, weights="w"),
    ),
    "kitagawa_decompose": (
        "cells",
        lambda d: sp.kitagawa_decompose(d, rate="y", group="d", by="g", weights="w"),
    ),
    "pooled_price_ratio": (
        "rows",
        lambda d: sp.pooled_price_ratio("p01", data=d, weights="w"),
    ),
    "positive_correlation_test": (
        "rows",
        lambda d: sp.positive_correlation_test(
            d, "yb", "yb2", ["x"], method="residuals", weights="w"
        ),
    ),
    "portfolio_sort": (
        "months",
        lambda d: sp.portfolio_sort(d, "ret", "bm", time="month", n=5, weights="w"),
    ),
    "svydesign": ("rows", lambda d: sp.svydesign(d, weights="w").mean("y")),
    "svrepdesign": (
        "rows",
        lambda d: sp.svrepdesign(
            d.assign(**{f"r{k}": np.where(d.g % 4 == k, 0.0, 4 / 3) for k in range(4)}),
            repweights=[f"r{k}" for k in range(4)],
            weights="w",
            combined_weights=False,
        ).mean("y"),
    ),
    "rake": (
        "rows",
        lambda d: sp.rake(
            d,
            margins={"d": {0: 0.5, 1: 0.5}, "s": {0: 0.3, 1: 0.3, 2: 0.4}},
            weight="w",
        ),
    ),
    "linear_calibration": (
        "rows",
        lambda d: sp.linear_calibration(d, totals={"x": 5.0, "x1": 3.0}, weight="w"),
    ),
    # ------------------------------------------------------- survival
    "cox": ("rows", lambda d: sp.cox("t ~ x + x1", d, event="ev", weights="w")),
    "kaplan_meier": ("rows", lambda d: sp.kaplan_meier(d, "t", "ev", weights="w")),
    "rmst": ("rows", lambda d: sp.rmst(d, "t", "ev", group="d", tau=1.0, weights="w")),
    "finegray": ("rows", lambda d: sp.finegray(d, "t", "cause", ["x"], weights="w")),
    "gformula_survival": (
        "rows",
        lambda d: sp.gformula_survival(d, "td", "ev", "d", "d + x + time", weights="w"),
    ),
    "survival_tmle": (
        "rows",
        lambda d: sp.survival_tmle(
            d, "td", "ev", "d", ["x"], times=[2], n_folds=2, weights="w"
        ),
    ),
    # --------------------------------------------- treatment effects
    "ipw": (
        "rows",
        lambda d: sp.ipw(d, "y", "d", X, se_method="sandwich", weights="w"),
    ),
    "aipw": ("rows", lambda d: sp.aipw(d, "y", "d", X, seed=1, weights="w")),
    "ebalance": ("rows", lambda d: sp.ebalance(d, "y", "d", X, weights="w")),
    "ebalance[base_weights]": (
        "rows",
        lambda d: sp.ebalance(d, "y", "d", X, base_weights="w"),
    ),
    "match": ("rows", lambda d: sp.match(d, "y", "d", X, sampling_weights="w")),
    "psm": ("rows", lambda d: sp.psm(d, "y", "d", X, sampling_weights="w")),
    "psmatch2": (
        "rows",
        lambda d: sp.psmatch2(d, treat="d", covariates=X, outcome="y", weights="w"),
    ),
    "pscore": ("rows", lambda d: sp.pscore(d, "d", X, weights="w")),
    "bal_tab": ("rows", lambda d: sp.bal_tab(d, "d", X, weights="w")),
    "balance_diagnostics": (
        "rows",
        lambda d: sp.balance_diagnostics(d, "d", X, weights="w"),
    ),
    "ps_balance": ("rows", lambda d: sp.ps_balance(d, "d", X, weights=d.w.to_numpy())),
    "love_plot": ("rows", lambda d: sp.love_plot(d, "d", X, weights=d.w.to_numpy())),
    "energy_distance": ("rows", lambda d: sp.energy_distance(d, "d", X, weights="w")),
    "ess": ("rows", lambda d: sp.ess(d.w, by=d.d)),
    "l1_imbalance": ("rows", lambda d: sp.l1_imbalance(d, "d", X, weights="w")),
    "mhbounds": ("rows", lambda d: sp.mhbounds(d, "yb", "d", "s", weights="w")),
    "lm_lin": ("rows", lambda d: sp.lm_lin(d, "y", "d", X, weights="w")),
    "lee_bounds": (
        "rows",
        lambda d: sp.lee_bounds(d, "ysel", "d", "sel", trimming="exact", weights="w"),
    ),
    "tmle": (
        "rows",
        lambda d: sp.tmle(d, "y", "d", X, n_folds=2, random_state=1, weights="w"),
    ),
    "TMLE": (
        "rows",
        lambda d: sp.TMLE(d, "y", "d", X, n_folds=2, random_state=1, weights="w").fit(),
    ),
    "tmle_shift": (
        "rows",
        lambda d: sp.tmle_shift(d, "y", "dose", X, n_folds=2, weights="w"),
    ),
    "optimal_rule": (
        "rows",
        lambda d: sp.optimal_rule(d, "y", "d", X, n_folds=2, weights="w"),
    ),
    "ltmle": (
        "rows",
        lambda d: sp.ltmle(d, "y", ["d", "d2"], [["x"], ["x1"]], weights="w"),
    ),
    "ltmle_msm": (
        "rows",
        lambda d: sp.ltmle_msm(
            d,
            "y",
            ["d", "d2"],
            [["x"], ["x1"]],
            [[0, 0], [1, 0], [0, 1], [1, 1]],
            {"cum": [0, 1, 1, 2]},
            weights="w",
        ),
    ),
    "gformula_mc": (
        "rows",
        lambda d: sp.gformula_mc(
            d,
            ["d", "d2"],
            [["x"], ["x1"]],
            "y",
            strategy=(1, 1),
            n_simulations=200,
            bootstrap=0,
            seed=1,
            weights="w",
        ),
    ),
    "g_estimation": (
        "rows",
        lambda d: sp.g_estimation(
            d, "y", ["d", "d2"], [["x"], ["x", "x1"]], se_method="sandwich", weights="w"
        ),
    ),
    "GEstimation": (
        "rows",
        lambda d: sp.GEstimation(
            d, "y", ["d", "d2"], [["x"], ["x", "x1"]], se_method="sandwich", weights="w"
        ).fit(),
    ),
    "metalearner": (
        "rows",
        lambda d: sp.metalearner(
            d, "y", "d", X, learner="dr", n_folds=2, n_bootstrap=0, weights="w"
        ),
    ),
    "mediate": (
        "rows",
        lambda d: sp.mediate(d, "y", "d", "m", ["x"], inference="robust", weights="w"),
    ),
    "mediate_linear": (
        "rows",
        lambda d: sp.mediate_linear(d, "y", "d", "m", ["x"], weights="w"),
    ),
    "mediate_ipw": (
        "rows",
        lambda d: sp.mediate_ipw(d, "y", "d", "m", ["x"], n_boot=20, weights="w"),
    ),
    "mediate_mr": (
        "rows",
        lambda d: sp.mediate_mr(d, "y", "d", "m", ["x"], weights="w"),
    ),
    "mediate_shift": (
        "rows",
        lambda d: sp.mediate_shift(d, "y", "d", "m", ["x"], weights="w"),
    ),
    "dml": ("rows", lambda d: sp.dml(d, "y", "d", X, n_folds=2, sample_weight="w")),
    "dml_panel": (
        "panel",
        lambda d: sp.dml_panel(
            d, "y", "d", ["x"], unit="id", time="t", n_folds=2, sample_weight="w"
        ),
    ),
    "dml_model_averaging": (
        "rows",
        lambda d: sp.dml_model_averaging(d, "y", "d", X, n_folds=2, sample_weight="w"),
    ),
    "dml_sequence": (
        "rows",
        lambda d: sp.dml_sequence(d, "y", ["d", "d2"], [["x"], ["x1"]], weights="w"),
    ),
    "target_trial_emulate": ("rows", _trial),
    "weighted_conformal_prediction": (
        "rows",
        lambda d: np.concatenate(
            sp.weighted_conformal_prediction(
                np.arange(20.0)[:, None],
                np.arange(20.0) ** 1.1,
                d[["x"]].to_numpy(),
                d.y.to_numpy(),
                np.array([[0.0], [1.0]]),
                weights_calib=d.w.to_numpy(),
                weights_test=np.ones(2),
            )
        ),
    ),
    "grf_calibration": (
        "rows",
        lambda d: sp.grf_calibration(
            Y=d.y.to_numpy(),
            W=d.d.to_numpy(),
            Y_hat=d.x.to_numpy(),
            W_hat=np.full(len(d), 0.5),
            tau_hat=0.5 + 0.2 * d.x1.to_numpy(),
            weights=d.w.to_numpy(),
        ),
    ),
    # -------------------------------------------------------- forests
    "regression_forest": ("rows", lambda d: sp.regression_forest(d, "y", X, **_grf(d))),
    "multi_regression_forest": (
        "rows",
        lambda d: sp.multi_regression_forest(d, ["y", "m"], X, **_grf(d)),
    ),
    "probability_forest": (
        "rows",
        lambda d: sp.probability_forest(d, "arm", X, **_grf(d)),
    ),
    "quantile_forest": ("rows", lambda d: sp.quantile_forest(d, "y", X, **_grf(d))),
    "survival_forest": (
        "rows",
        lambda d: sp.survival_forest(d, "t", "ev", X, **_grf(d)),
    ),
    "causal_survival_forest": (
        "rows",
        lambda d: sp.causal_survival(d, "t", "ev", "d", X, horizon=1.0, **_grf(d)),
    ),
    "multi_arm_forest": (
        "rows",
        lambda d: sp.multi_arm_forest(d, "y", "arm", X, **_grf(d)),
    ),
    "lm_forest": ("rows", lambda d: sp.lm_forest(d, "y", ["dose"], X, **_grf(d))),
    "iv_forest": ("rows", lambda d: sp.iv_forest(d, "y", "e", "z", X, **_grf(d))),
    "instrumental_forest": (
        "rows",
        lambda d: sp.instrumental_forest(
            d, y="y", treat="e", instrument="z", covariates=X, **_grf(d)
        ),
    ),
    "sl_importance": (
        "rows",
        lambda d: sp.sl_importance(
            sp.SuperLearner(n_folds=2),
            d[X],
            d.y,
            by="remove",
            sample_weight=d.w.to_numpy(),
        ),
    ),
    # ------------------------------------------ regression discontinuity
    "rdrobust": ("rows", lambda d: sp.rdrobust(d, y="yr", x="r", weights="w")),
    "rdplot": ("rows", lambda d: sp.rdplot(d, y="yr", x="r", weights="w")),
    # --------------------------------------------------- shift-share
    "bartik": ("regions", lambda d: sp.bartik(d, "y", "b", *_sharp(d), weights="w")),
    "BartikIV": (
        "regions",
        lambda d: sp.BartikIV(d, "y", "b", *_sharp(d), weights="w").fit(),
    ),
    "ssaggregate": (
        "regions",
        lambda d: sp.ssaggregate(d, "y", "b", d[SHARES], shocks=SHOCKS, weights="w"),
    ),
    "rotemberg_summary": (
        "regions",
        lambda d: sp.rotemberg_summary(
            d,
            "y",
            "b",
            d[SHARES],
            SHOCKS.rename_axis("industry").rename("g").reset_index(),
            weights="w",
        ),
    ),
    "recentered_iv": (
        "regions",
        lambda d: sp.recentered_iv(
            d, "y", "b", "b", counterfactual=d[DRAWS].to_numpy(), weights="w"
        ),
    ),
    # --------------------------------------- differences in differences
    "did_2x2": ("two", lambda d: sp.did_2x2(d, "y", "ever", "post", weights="w")),
    "did": ("two", lambda d: sp.did(d, "y", "ever", "post", method="2x2", weights="w")),
    "ddd": ("two", lambda d: sp.ddd(d, "y", "ever", "post", "elig", weights="w")),
    "drdid": (
        "two",
        lambda d: sp.drdid(d, "y", "ever", "post", ["x0"], id="id", weights="w"),
    ),
    "callaway_santanna": (
        "panel",
        lambda d: sp.callaway_santanna(d, "y", **CS, weights="w"),
    ),
    "cs_report": (
        "panel",
        lambda d: sp.cs_report(d, "y", **CS, n_boot=30, verbose=False, weights="w"),
    ),
    "sun_abraham": ("panel", lambda d: sp.sun_abraham(d, "y", **CS, weights="w")),
    "did_imputation": (
        "panel",
        lambda d: sp.did_imputation(d, "y", **STAG, weights="w"),
    ),
    "bjs": ("panel", lambda d: sp.bjs(d, "y", **STAG, weights="w")),
    "borusyak_jaravel_spiess": (
        "panel",
        lambda d: sp.borusyak_jaravel_spiess(d, "y", **STAG, weights="w"),
    ),
    "etwfe": ("panel", lambda d: sp.etwfe(d, "y", **STAG, weights="w")),
    "gardner_did": ("panel", lambda d: sp.gardner_did(d, "y", **STAG, weights="w")),
    "did_2stage": ("panel", lambda d: sp.did_2stage(d, "y", **STAG, weights="w")),
    "stacked_did": (
        "panel",
        lambda d: sp.stacked_did(d, "y", **STAG, window=(-2, 1), weights="w"),
    ),
    "event_study": (
        "panel",
        lambda d: sp.event_study(
            d, "y", treat_time="first", time="t", unit="id", window=(-2, 2), weights="w"
        ),
    ),
    "lp_did": (
        "panel",
        lambda d: sp.lp_did(d, "y", "id", "t", "d", horizons=(-2, 1), weights="w"),
    ),
    "did_multiplegt_dyn": (
        "panel",
        lambda d: sp.did_multiplegt_dyn(
            d,
            y="y",
            group="id",
            time="t",
            treatment="d",
            placebo=1,
            dynamic=1,
            se_method="analytic",
            aggregation="switchers",
            weights="w",
        ),
    ),
    "twowayfeweights": (
        "panel",
        lambda d: sp.twowayfeweights(d, "y", "id", "t", "d", weights="w"),
    ),
    "bacon_decomposition": (
        "panel",
        lambda d: sp.bacon_decomposition(d, "y", "d", "t", "id", weights="w"),
    ),
    "did_balance": (
        "panel",
        lambda d: sp.did_balance(
            d, ["x"], **CS, base_period=3, comparison_period=4, cohort=4, weights="w"
        ),
    ),
    "distributional_did": (
        "panel",
        lambda d: sp.distributional_did(d, "ypos", **CS, n_bins=3, weights="w"),
    ),
    "functional_form_test": (
        "panel",
        lambda d: sp.functional_form_test(
            d, "ypos", **CS, n_bins=3, n_sims=500, weights="w"
        ),
    ),
    "did_workflow": (
        "panel",
        lambda d: sp.did_workflow(
            d,
            y="y",
            id="id",
            time="t",
            cohort="first",
            target="overall",
            control_group="nevertreated",
            weights="w",
        ),
    ),
    "synth_experimental_design": (
        "panel",
        lambda d: sp.synth_experimental_design(
            d[d.id < 12],
            unit="id",
            time="t",
            outcome="y",
            k=2,
            criterion="population",
            n_random=20,
            random_state=1,
            population_weights="w",
        ),
    ),
}


def _each(reason: str, names: str) -> Dict[str, str]:
    return {name: reason for name in names.split()}


#: ``function.argument``: arguments with "weight" in the name that do not hold
#: one weight per observation, and what they are
NOT_ROW_WEIGHTS: Dict[str, str] = {
    **_each(
        "a choice or a switch",
        "aggte.agg_weights cbps.weighting_point "
        "collapse.weight_type ddd_heterogeneous.weight_by etwfe_emfx.agg_weights "
        "etwfe_emfx.weighting gmm.sandwich_weight gmm.weight_is_efficient "
        "harvest_did.weighting iv_wild_bootstrap.weight_type kitagawa_test.weighting "
        "loo.save_weights lowess.noweight lpbwselect_ce_dpi.bias_weights "
        "lrvar.bw_weights ltsreg.reweight "
        "matched_set_balance.set_weights midas.weights cohen_kappa.weights "
        "model_averaging_dml.weight_rule dml_model_averaging.weight_rule "
        "mr_median.weighting residual_balance.allow_negative_weights "
        "robust_cov.reweight scigan.propensity_weights "
        "sequential_sdid.cohort_weights spatial_treatment.location_weights "
        "subcluster_wild_bootstrap.weight_type synth_to_latex.show_weights "
        "synth_to_latex.top_n_weights synth_to_markdown.show_weights "
        "synth_to_markdown.top_n_weights synthesise_evidence.weight_mode "
        "two_stage_interference.weighting wild_cluster_boot.weight_type "
        "wild_cluster_bootstrap.weight_type wild_cluster_ci_inv.weight_type "
        "wooldridge_did.cohort_weighting ivreg.wild_weight_type "
        "ppmlhdfe.wild_weight_type feols.wild_weight_type fepois.wild_weight_type "
        "feglm.wild_weight_type hdfe_ols.wild_weight_type "
        "noisy_covariates.weighted_fit svrepdesign.combined_weights "
        "regression_forest.equalize_cluster_weights "
        "multi_regression_forest.equalize_cluster_weights "
        "probability_forest.equalize_cluster_weights "
        "quantile_forest.equalize_cluster_weights "
        "survival_forest.equalize_cluster_weights "
        "causal_survival.equalize_cluster_weights "
        "causal_survival_forest.equalize_cluster_weights "
        "multi_arm_forest.equalize_cluster_weights "
        "lm_forest.equalize_cluster_weights iv_forest.equalize_cluster_weights "
        "iv_forest.reduced_form_weight psmatch2.radius_weights "
        "tmle_shift.msm_weights did_2x2.wild_weight_type did.wild_weight_type "
        "callaway_santanna.boot_weight_type callaway_santanna.weights_period "
        "did_imputation.save_weights bjs.save_weights "
        "borusyak_jaravel_spiess.save_weights etwfe.agg_weights lp_did.reweight "
        "did_multiplegt_dyn.normalized_weights",
    ),
    **_each(
        "a tuning constant, a penalty or a prior",
        "bayes_bootstrap.weight_draws bayes_garch.arch_weights "
        "bayes_synth.prior_weights_alpha causal_bert.propensity_weight "
        "causal_bert.weight_decay cfrnet.ipm_weight cfrnet.weight_decay "
        "cumby_huizinga.d_weight dragonnet.propensity_weight "
        "dragonnet.targeted_reg_weight dragonnet.weight_decay "
        "genmatch.weight_vector rreg.biweight_c snet.ortho_weight "
        "snet.propensity_weight snet.weight_decay tarnet.weight_decay "
        "xtabond.singular_weight synth_experimental_design.concentration_weight",
    ),
    **_each(
        "ties of a graph",
        "betweenness_centrality.weighted bonacich_power.weighted "
        "closeness_centrality.weighted eigenvector_centrality.weighted "
        "hits.weighted katz_centrality.weighted network_graph.weighted "
        "network_graph.weights pagerank.weighted gvar.weights",
    ),
    **_each(
        "one weight per asset, class, component, outcome, stratum, lag or "
        "evaluation point",
        "black_litterman.market_weights coherent_signed_rank.outcome_weights "
        "copula.weights direct_standardize.standard_weights "
        "portfolio_risk.weights rolling_var.portfolio_weights "
        "value_at_risk.portfolio_weights rd2d.weights boundary_rd.weights "
        "rdhte_lincom.weights svm.class_weights tssmooth.weights "
        "ltmle_msm.msm_weights weighted_conformal_prediction.weights_test",
    ),
    **_each("names of variables", "twowayfeweights.test_random_weights"),
    **_each(
        "the replicate weights, a table with a column per replicate",
        "svrepdesign.repweights",
    ),
    **_each(
        "always refused with a reason: a joint likelihood, one series, or a "
        "function that names another one",
        "causal_impact.weights mean_comparison.weights sar.weights",
    ),
}
#: the same function under another name; the second one is in ``CALLS``
SAME_AS = {
    "model_averaging_dml": "dml_model_averaging",
    "causal_survival": "causal_survival_forest",
}
