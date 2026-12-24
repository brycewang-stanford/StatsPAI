"""Bayesian structural time series of R ``CausalImpact`` 1.4.1.

The model ``CausalImpact`` builds and hands to ``bsts`` (static regression;
the seasonal component is in ``_bsts_seasonal.py``), on data standardised with
the pre-period mean and standard deviation of every column:

    y_t = mu_t + x_t' beta + eps_t,       eps_t ~ N(0, sigma_obs^2)
    mu_{t+1} = mu_t + eta_t,              eta_t ~ N(0, sigma_level^2)

* local level: ``sigma_level ~ SdPrior(prior_level_sd * sdy, sample.size = 32,
  upper.limit = sdy)``, i.e. ``1 / sigma_level^2 ~ Gamma(16, 16 (0.01 sdy)^2)``
  truncated to ``sigma_level <= sdy``; ``mu_1 ~ N(y_1, sdy^2)``;
* regression (``x`` includes the intercept): spike and slab with
  ``gamma_j ~ Bernoulli(min(1, 3 / p))``, ``beta_gamma | sigma_obs ~
  N(0, sigma_obs^2 Omega_gamma^{-1})`` where ``Omega_gamma`` is the
  ``gamma`` block of ``Omega = 0.01 (X'X / n + diag(X'X / n)) / 2`` over all
  ``n`` dates, and ``1 / sigma_obs^2 ~ Gamma(25, 25 * 0.2 sdy^2)`` truncated to
  ``sigma_obs <= 1.2 sdy`` (``expected.r2 = 0.8``, ``prior.df = 50``);
* no regressors: ``1 / sigma_obs^2 ~ Gamma(0.005, 0.005 sdy^2)`` truncated to
  ``sigma_obs <= 1.2 sdy`` (the ``bsts`` default prior).

``sdy`` is the standard deviation of the standardised pre-period response
(1 up to rounding). The constants were read from the objects ``CausalImpact``
builds (``bsts.model$prior``, ``$state.specification``) and are pinned in
``tests/reference_parity/test_causal_impact_bsts.py``.

The Gibbs sweep: the level path given the rest (a banded-precision draw),
``sigma_level`` given the path, then the inclusion indicators one at a time
with ``beta`` and ``sigma_obs`` integrated out (the truncation of
``sigma_obs`` included in that marginal), ``sigma_obs`` and ``beta`` given the
indicators. Post-period levels are a forward random walk from the last
pre-period level. The burn-in follows ``bsts::SuggestBurn(0.1, .)`` as
documented: the first iteration whose log-likelihood reaches the 0.9 quantile
of the last tenth of the run. The posterior summaries are those of
``CausalImpact``'s ``CompileSummaryTable``.

Written from the papers, the package documentation and the objects and
outputs of the R packages run as black boxes (``bsts`` and ``Boom`` are LGPL;
``CausalImpact`` is Apache-2.0).
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import special

from ..exceptions import DataInsufficient

#: ``CausalImpact`` 1.4.1 constants (``kLocalLevelPriorSampleSize`` etc.)
LEVEL_PRIOR_SAMPLE_SIZE = 32.0
EXPECTED_MODEL_SIZE = 3.0
EXPECTED_R2 = 0.8
PRIOR_DF = 50.0
PRIOR_INFORMATION_WEIGHT = 0.01
DIAGONAL_SHRINKAGE = 0.5
SIGMA_UPPER_FACTOR = 1.2

_K: Dict[str, Any] = {}


def _loglik_py(z: np.ndarray, so2: float, sl2: float, a1: float, p1: float) -> float:
    """Kalman log-likelihood of ``z_t = mu_t + N(0, so2)``, ``mu_{t+1} =
    mu_t + N(0, sl2)``, ``mu_1 ~ N(a1, p1)``."""
    a, P, ll = a1, p1, 0.0
    for t in range(z.shape[0]):
        F = P + so2
        v = z[t] - a
        ll -= 0.5 * (np.log(2.0 * np.pi * F) + v * v / F)
        K = P / F
        a += K * v
        P = P * (1.0 - K) + sl2
    return ll


def kernels() -> Dict[str, Any]:
    """Compiled log-likelihood and level draw."""
    if not _K:
        from numba import njit  # type: ignore[import-untyped]

        from ..timeseries._bayes_ucm_core import kernels as ucm_kernels

        _K["loglik"] = njit(cache=True)(_loglik_py)
        _K["level"] = ucm_kernels()["tridiag_draw"]
    return _K


# --------------------------------------------------------------------- #
#  Deterministic pieces
# --------------------------------------------------------------------- #


def standardize(v: np.ndarray, pre: np.ndarray) -> tuple[np.ndarray, float, float]:
    """``CausalImpact:::Standardize``: centre and scale with the pre-period
    mean and sample standard deviation (no scaling when that is 0)."""
    mu = float(np.mean(v[pre]))
    sd = float(np.std(v[pre], ddof=1))
    out = v - mu
    if sd > 0:
        out = out / sd
    return out, mu, sd


def suggest_burn(
    loglik: np.ndarray, proportion: float = 0.1, quantile: float = 0.9
) -> int:
    """Burn-in of ``bsts::SuggestBurn(proportion, .)``: the number of
    iterations before the first whose log-likelihood reaches the
    ``quantile`` of the last ``proportion`` of the run (at least 1, fewer
    than the run)."""
    niter = loglik.shape[0]
    cut = int(np.round(proportion * niter))  # half to even, as R round()
    if cut < 1:
        raise DataInsufficient(
            "suggest_burn: proportion * niter rounds to 0",
            recovery_hint="Run more iterations (niter=) or pass burnin= yourself.",
        )
    thresh = float(np.quantile(loglik[niter - cut :], quantile))
    hit = np.flatnonzero(loglik >= thresh)
    burn = int(hit[0]) if hit.size else 0
    if burn >= niter:
        burn = niter - 1
    return max(burn, 1)


def priors(
    y_pre: np.ndarray,
    X: Optional[np.ndarray],
    prior_level_sd: float,
) -> Dict[str, Any]:
    """The prior constants ``CausalImpact`` passes to ``bsts`` (see module
    docstring), for the standardised pre-period response and the design
    over all dates (intercept first)."""
    sdy = float(np.std(y_pre, ddof=1))
    out: Dict[str, Any] = {
        "sdy": sdy,
        "level_sigma_guess": prior_level_sd * sdy,
        "level_df": LEVEL_PRIOR_SAMPLE_SIZE,
        "level_upper": sdy,
        "initial_mean": float(y_pre[0]),
        "initial_sd": sdy,
        "obs_upper": SIGMA_UPPER_FACTOR * sdy,
    }
    if X is None:
        out.update(obs_sigma_guess=sdy, obs_df=0.01)
        return out
    n, p = X.shape
    xtx = X.T @ X / n
    omega = PRIOR_INFORMATION_WEIGHT * (
        (1.0 - DIAGONAL_SHRINKAGE) * xtx + DIAGONAL_SHRINKAGE * np.diag(np.diag(xtx))
    )
    incl = np.full(p, min(1.0, EXPECTED_MODEL_SIZE / p))
    incl[np.all(X == 0, axis=0)] = 0.0
    out.update(
        obs_sigma_guess=float(np.sqrt((1.0 - EXPECTED_R2) * sdy**2)),
        obs_df=PRIOR_DF,
        omega=omega,
        inclusion=incl,
    )
    return out


def compile_summary(
    y_post: np.ndarray,
    y_samples_post: np.ndarray,
    point_pred_post: np.ndarray,
    alpha: float,
) -> pd.DataFrame:
    """``CausalImpact:::CompileSummaryTable``: rows Average and Cumulative."""
    lo, hi = alpha / 2, 1 - alpha / 2
    q = np.quantile
    avg = y_samples_post.mean(axis=1)
    cum = y_samples_post.sum(axis=1)
    eff = y_post[None, :] - y_samples_post
    rel = y_post.sum() / cum - 1.0
    rows = {}
    for name, f, pred, e in (
        ("Average", np.mean, avg, eff.mean(axis=1)),
        ("Cumulative", np.sum, cum, eff.sum(axis=1)),
    ):
        rows[name] = {
            "Actual": float(f(y_post)),
            "Pred": float(f(point_pred_post)),
            "Pred.lower": float(q(pred, lo)),
            "Pred.upper": float(q(pred, hi)),
            "Pred.sd": float(np.std(pred, ddof=1)),
            "AbsEffect": float(f(y_post) - f(point_pred_post)),
            "AbsEffect.lower": float(q(e, lo)),
            "AbsEffect.upper": float(q(e, hi)),
            "AbsEffect.sd": float(np.std(e, ddof=1)),
            "RelEffect": float(np.mean(rel)),
            "RelEffect.lower": float(q(rel, lo)),
            "RelEffect.upper": float(q(rel, hi)),
            "RelEffect.sd": float(np.std(rel, ddof=1)),
        }
    table = pd.DataFrame(rows).T
    table["alpha"] = alpha
    tot = np.append(cum, y_post.sum())
    s = y_post.sum()
    table["p"] = min(int(np.sum(tot >= s)), int(np.sum(tot <= s))) / (cum.size + 1)
    return table


# --------------------------------------------------------------------- #
#  Gibbs sampler
# --------------------------------------------------------------------- #


def _upper_prec_draw(rng: np.random.Generator, a: float, b: float, lo: float) -> float:
    """Draw from Gamma(shape a, rate b) restricted to ``>= lo`` (inverse
    CDF of the upper tail)."""
    tail = float(special.gammaincc(a, b * lo)) if lo > 0 else 1.0
    u = tail * (1.0 - rng.random())
    if u <= 0.0:  # the bound lies far in the upper tail
        return lo
    return float(special.gammainccinv(a, u)) / b


def _log_tail(a: float, b: float, lo: float) -> float:
    if lo <= 0:
        return 0.0
    with np.errstate(divide="ignore"):
        return float(np.log(special.gammaincc(a, b * lo)))


class _Regression:
    """Spike-and-slab block given the level: ``r = y - mu`` on ``X``."""

    def __init__(self, X: np.ndarray, pr: Dict[str, Any]) -> None:
        self.X = X
        self.xtx = X.T @ X
        self.omega = pr["omega"]
        self.pi = pr["inclusion"]
        n = X.shape[0]
        self.a = 0.5 * (pr["obs_df"] + n)
        self.ss0 = pr["obs_df"] * pr["obs_sigma_guess"] ** 2
        self.lo = 1.0 / pr["obs_upper"] ** 2
        with np.errstate(divide="ignore"):
            self.lp1 = np.log(self.pi)
            self.lp0 = np.log1p(-self.pi)
        self.free = np.flatnonzero((self.pi > 0) & (self.pi < 1))

    def _marginal(
        self, g: np.ndarray, xtr: np.ndarray, rtr: float
    ) -> Tuple[float, Tuple[np.ndarray, Any, Any, float]]:
        idx = np.flatnonzero(g)
        prior = float(np.sum(np.where(g, self.lp1, self.lp0)))
        if idx.size == 0:
            ss = rtr
            ld, L, w = 0.0, None, None
        else:
            P = self.xtx[np.ix_(idx, idx)] + self.omega[np.ix_(idx, idx)]
            L = np.linalg.cholesky(P)
            Lo = np.linalg.cholesky(self.omega[np.ix_(idx, idx)])
            w = np.linalg.solve(L, xtr[idx])
            ss = rtr - float(w @ w)
            ld = float(np.sum(np.log(np.diag(Lo))) - np.sum(np.log(np.diag(L))))
        b = 0.5 * (self.ss0 + ss)
        lm = ld - self.a * np.log(b) + _log_tail(self.a, b, self.lo) + prior
        return lm, (idx, L, w, b)

    def draw(
        self, rng: np.random.Generator, r: np.ndarray, g: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        xtr = self.X.T @ r
        rtr = float(r @ r)
        cur, parts = self._marginal(g, xtr, rtr)
        for j in rng.permutation(self.free):
            g2 = g.copy()
            g2[j] = not g[j]
            alt, alt_parts = self._marginal(g2, xtr, rtr)
            # probability of the flipped configuration
            if np.log(rng.random()) < alt - np.logaddexp(cur, alt):
                g, cur, parts = g2, alt, alt_parts
        idx, L, w, b = parts
        prec = _upper_prec_draw(rng, self.a, b, self.lo)
        beta = np.zeros(self.X.shape[1])
        if idx.size:
            z = w + rng.standard_normal(idx.size) / np.sqrt(prec)
            beta[idx] = np.linalg.solve(L.T, z)
        return beta, g, 1.0 / np.sqrt(prec)


def sample(
    y_pre: np.ndarray,
    X: Optional[np.ndarray],
    n_post: int,
    pr: Dict[str, Any],
    niter: int,
    rng: np.random.Generator,
    n_seasons: int = 1,
    season_duration: int = 1,
) -> Dict[str, np.ndarray]:
    """Run the chain on standardised data. ``X`` covers all dates (pre
    first), ``None`` without regressors. Returns the draws of every
    iteration (no burn-in removed)."""
    from . import _bsts_seasonal as seasonal

    S, dur = int(n_seasons), int(season_duration)
    ks = seasonal.kernels() if S > 1 else {}
    n_new = (y_pre.shape[0] - 1) // dur  # seasons begun after the first date
    sea_guess = seasonal.SEASON_SIGMA_GUESS * pr["sdy"]
    sea_a = 0.5 * (seasonal.SEASON_PRIOR_DF + n_new)
    sea_ss0 = seasonal.SEASON_PRIOR_DF * sea_guess**2
    sea_lo = 1.0 / pr["sdy"] ** 2
    pg, sg = pr["sdy"] ** 2, sea_guess
    k = kernels()
    n0 = y_pre.shape[0]
    p = 0 if X is None else X.shape[1]
    # an empty design without regressors: the regression term is then 0
    Xpre = np.zeros((n0, 0)) if X is None else X[:n0]
    reg = None if X is None else _Regression(Xpre, pr)

    a1, p1 = pr["initial_mean"], pr["initial_sd"] ** 2
    lev_a = 0.5 * (pr["level_df"] + n0 - 1)
    lev_ss0 = pr["level_df"] * pr["level_sigma_guess"] ** 2
    lev_lo = 1.0 / pr["level_upper"] ** 2
    obs_a = 0.5 * (pr["obs_df"] + n0)
    obs_ss0 = pr["obs_df"] * pr["obs_sigma_guess"] ** 2
    obs_lo = 1.0 / pr["obs_upper"] ** 2

    sl = pr["level_sigma_guess"]
    so = pr["obs_sigma_guess"]
    beta = np.zeros(p)
    g = np.ones(p, dtype=bool) if reg is None else reg.pi > 0
    ones = np.ones(n0)

    out = {
        "sigma_obs": np.empty(niter),
        "sigma_level": np.empty(niter),
        "loglik": np.empty(niter),
        "beta": np.empty((niter, p)),
        "level": np.empty((niter, n0 + n_post)),
    }
    if S > 1:
        out["season"] = np.empty((niter, n0 + n_post))
        out["sigma_season"] = np.empty(niter)
    for it in range(niter):
        z = y_pre - Xpre @ beta
        if S > 1:
            path, sea, q_lev, q_sea = ks["draw"](
                rng, z, so * so, sl * sl, sg * sg, S, dur, a1, p1, pg, n_post
            )
            mu = (path + sea)[:n0]
            sg = 1.0 / np.sqrt(
                _upper_prec_draw(rng, sea_a, 0.5 * (sea_ss0 + q_sea), sea_lo)
            )
        else:
            q = np.full(n0, sl * sl)
            q[0] = p1
            mu = k["level"](rng, z, ones * (so * so), q, a1, 0.0)
            d = np.diff(mu)
            q_lev = float(d @ d)
        sl = 1.0 / np.sqrt(
            _upper_prec_draw(rng, lev_a, 0.5 * (lev_ss0 + q_lev), lev_lo)
        )
        if reg is not None:
            beta, g, so = reg.draw(rng, y_pre - mu, g)
        else:
            e = y_pre - mu
            so = 1.0 / np.sqrt(
                _upper_prec_draw(rng, obs_a, 0.5 * (obs_ss0 + float(e @ e)), obs_lo)
            )
        z = y_pre - Xpre @ beta
        if S > 1:
            out["loglik"][it] = ks["loglik"](
                z, so * so, sl * sl, sg * sg, S, dur, a1, p1, pg
            )
            out["sigma_season"][it] = sg
            out["season"][it] = sea
        else:
            out["loglik"][it] = k["loglik"](z, so * so, sl * sl, a1, p1)
        out["sigma_obs"][it] = so
        out["sigma_level"][it] = sl
        out["beta"][it] = beta
        lev = out["level"][it]
        if S > 1:
            lev[:] = path
            continue
        lev[:n0] = mu
        if n_post:
            lev[n0:] = mu[-1] + np.cumsum(sl * rng.standard_normal(n_post))
    return out


def fit(
    Y: np.ndarray,
    Xraw: Optional[np.ndarray],
    n_pre: int,
    alpha: float,
    niter: int,
    burnin: Optional[int],
    prior_level_sd: float,
    seed: Any,
    n_seasons: int = 1,
    season_duration: int = 1,
) -> Dict[str, Any]:
    """Standardise, run the chain and compile ``CausalImpact``'s outputs.
    The first ``n_pre`` rows are the pre-period, the rest the post-period."""
    n = Y.shape[0]
    pre = np.zeros(n, dtype=bool)
    pre[:n_pre] = True
    ys, y_mu, y_sd = standardize(Y, pre)
    X = None
    x_scale = []
    if Xraw is not None and Xraw.shape[1] > 0:
        cols = [np.ones(n)]
        for j in range(Xraw.shape[1]):
            xs, m, s = standardize(Xraw[:, j], pre)
            cols.append(xs)
            x_scale.append((m, s))
        X = np.column_stack(cols)
    pr = priors(ys[:n_pre], X, prior_level_sd)
    rng = np.random.default_rng(seed)
    draws = sample(ys[:n_pre], X, n - n_pre, pr, niter, rng, n_seasons, season_duration)
    burn = suggest_burn(draws["loglik"]) if burnin is None else int(burnin)
    keep = slice(burn, None)
    level = draws["level"][keep]
    beta = draws["beta"][keep]
    sig = draws["sigma_obs"][keep]
    season = draws["season"][keep] if n_seasons > 1 else None
    state = level + (beta @ X.T if X is not None else 0.0)
    if season is not None:
        state = state + season
    noise = rng.standard_normal(state.shape) * sig[:, None]

    def unstd(v: np.ndarray) -> np.ndarray:
        return (v * y_sd if y_sd > 0 else v) + y_mu

    y_samples = unstd(state + noise)
    point = unstd(state.mean(axis=0))
    lo, hi = alpha / 2, 1 - alpha / 2
    pred_lo = np.quantile(y_samples, lo, axis=0)
    pred_hi = np.quantile(y_samples, hi, axis=0)
    post = ~pre
    summary = compile_summary(Y[post], y_samples[:, post], point[post], alpha)

    # cumulative series (``ComputeCumulativePredictions``)
    cum_pre = np.cumsum(Y[pre])
    cum_samples = np.cumsum(y_samples[:, post], axis=1) + cum_pre[-1]
    cum_pred = np.concatenate([cum_pre, np.cumsum(point[post]) + cum_pre[-1]])
    cum_lo = np.concatenate([cum_pre, np.quantile(cum_samples, lo, axis=0)])
    cum_hi = np.concatenate([cum_pre, np.quantile(cum_samples, hi, axis=0)])
    cum_y = np.cumsum(Y)

    names = ["(Intercept)"] + [f"x{j + 1}" for j in range(len(x_scale))]
    return {
        "summary": summary,
        "point_pred": point,
        "pred_lower": pred_lo,
        "pred_upper": pred_hi,
        "pred_sd": np.std(y_samples, axis=0, ddof=1),
        "cum_pred": cum_pred,
        "cum_effect": cum_y - cum_pred,
        "cum_effect_lower": cum_y - cum_hi,
        "cum_effect_upper": cum_y - cum_lo,
        "burnin": burn,
        "n_kept": int(sig.size),
        "sigma_obs": draws["sigma_obs"],
        "sigma_level": draws["sigma_level"],
        "sigma_season": draws.get("sigma_season"),
        # posterior mean of the seasonal component, in the units of y
        "season": (
            None if season is None else season.mean(axis=0) * (y_sd if y_sd > 0 else 1)
        ),
        "loglik": draws["loglik"],
        "beta": draws["beta"],
        "beta_names": names if X is not None else [],
        "priors": pr,
        "y_scale": (y_mu, y_sd),
        "x_scale": x_scale,
        "y_samples_post": y_samples[:, post],
    }
