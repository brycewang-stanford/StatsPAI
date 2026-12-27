"""
Stochastic volatility by MCMC: ``sp.stochvol``.

    y_t = exp(h_t / 2) eps_t,            eps_t ~ N(0, 1)
    h_t = mu + phi (h_{t-1} - mu) + sigma eta_t

The log of ``y_t^2`` is ``h_t`` plus a log chi-square(1) error. That error
is replaced by a mixture of seven normals, which makes the model linear
and Gaussian given the mixture indicators, so the whole volatility path is
drawn in one block by forward filtering and backward sampling. The priors
are those of the R package ``stochvol``.
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
import pandas as pd

from .._input_validation import check_columns
from ..exceptions import ConvergenceWarning, DataInsufficient, MethodIncompatibility
from ..output._lineage import records_provenance
from ._chains import ChainRun
from ._core import check_mcmc_args, refuse_idle, rtruncnorm, spawn_rngs
from ._results import posterior_table
from ._sv_regression import _stochvol_regression, _sv_design
from .regress import BayesRegressResult

# Seven-normal approximation of the log chi-square(1) density: weights,
# means (before the common shift of -1.2704) and variances. The test suite
# checks the approximation against the exact density.
_MIX_Q = np.array([0.00730, 0.10556, 0.00002, 0.04395, 0.34001, 0.24566, 0.25750])
_MIX_M = (
    np.array([-10.12999, -3.97281, -8.56686, 2.77786, 0.61942, 1.79518, -1.08819])
    - 1.2704
)
_MIX_V = np.array([5.79596, 2.61369, 5.17950, 0.16735, 0.64009, 0.34023, 1.26261])

_KERNEL: Dict[str, Any] = {}


def _ffbs_py(
    ystar: np.ndarray,
    off: np.ndarray,
    var: np.ndarray,
    mu: float,
    phi: float,
    sig2: float,
    z: np.ndarray,
) -> np.ndarray:
    """Draw the AR(1) state path given ``ystar_t = h_t + off_t + N(0, var_t)``."""
    n = ystar.shape[0]
    m = np.zeros(n)
    c = np.zeros(n)
    a_prev = mu
    r_prev = sig2 / (1.0 - phi * phi)
    for t in range(n):
        if t > 0:
            a_prev = mu + phi * (m[t - 1] - mu)
            r_prev = phi * phi * c[t - 1] + sig2
        q = r_prev + var[t]
        k = r_prev / q
        m[t] = a_prev + k * (ystar[t] - off[t] - a_prev)
        c[t] = r_prev * (1.0 - k)
    h = np.zeros(n)
    h[n - 1] = m[n - 1] + np.sqrt(c[n - 1]) * z[n - 1]
    for t in range(n - 2, -1, -1):
        r_next = phi * phi * c[t] + sig2
        j = phi * c[t] / r_next
        mean = m[t] + j * (h[t + 1] - mu - phi * (m[t] - mu))
        v = c[t] - j * j * r_next
        if v < 0.0:
            v = 0.0
        h[t] = mean + np.sqrt(v) * z[t]
    return h


def _ffbs() -> Any:
    if "f" not in _KERNEL:
        from numba import njit  # type: ignore[import-untyped]

        _KERNEL["f"] = njit(cache=True)(_ffbs_py)
    return _KERNEL["f"]


def _mixture_logp(ystar: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Log weight plus log density of every component at ``ystar - h``, up
    to the common ``-log(2 pi) / 2``."""
    dev = ystar[:, None] - h[:, None] - _MIX_M[None, :]
    out: np.ndarray = (
        np.log(_MIX_Q)[None, :]
        - 0.5 * np.log(_MIX_V)[None, :]
        - 0.5 * dev * dev / _MIX_V
    )
    return out


def _draw_indicators(rng: np.random.Generator, logp: np.ndarray) -> np.ndarray:
    logp = logp - logp.max(axis=1, keepdims=True)
    cum = np.cumsum(np.exp(logp), axis=1)
    s = (rng.random(len(logp))[:, None] * cum[:, -1:] > cum).sum(axis=1)
    return np.asarray(np.minimum(s, 6))


def _log_weight_py(
    y2: np.ndarray,
    ystar: np.ndarray,
    h: np.ndarray,
    logq: np.ndarray,
    m: np.ndarray,
    half_prec: np.ndarray,
) -> float:
    total = 0.0
    k = m.shape[0]
    lp = np.empty(k)
    for t in range(h.shape[0]):
        top = -np.inf
        for j in range(k):
            d = ystar[t] - h[t] - m[j]
            lp[j] = logq[j] - half_prec[j] * d * d
            if lp[j] > top:
                top = lp[j]
        dens = 0.0
        for j in range(k):
            dens += np.exp(lp[j] - top)
        total += -0.5 * (h[t] + y2[t] * np.exp(-h[t])) - top - np.log(dens)
    return total


def _log_weight(y2: np.ndarray, ystar: np.ndarray, h: np.ndarray) -> float:
    """Log of the normal likelihood of the returns given the path over the
    mixture's, up to a constant that does not depend on the path."""
    if "w" not in _KERNEL:
        from numba import njit

        _KERNEL["w"] = njit(cache=True)(_log_weight_py)
    logq = np.log(_MIX_Q) - 0.5 * np.log(_MIX_V)
    return float(_KERNEL["w"](y2, ystar, h, logq, _MIX_M, 0.5 / _MIX_V))


def acceptance_info(on: bool, accepted: np.ndarray, sweeps: int) -> Dict[str, Any]:
    """``model_info`` entry of ``correct_mixture=True``."""
    if not on:
        return {}
    path, joint = (float(a) / max(sweeps, 1) for a in accepted)
    return {"mixture_acceptance": {"path": path, "mu_sigma": joint}}


def _sv_sweep(
    rng: np.random.Generator,
    ystar: np.ndarray,
    h: np.ndarray,
    theta: np.ndarray,
    prior: Tuple[float, float, float, float, float],
    y2: Optional[np.ndarray] = None,
    accepted: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One sweep: indicators, volatility path, then (mu, phi, sigma2).

    With ``y2`` (the squared returns) the two steps that use the mixture are
    proposals. Drawing fresh indicators given the path and then the path
    given the indicators is a data-augmentation step, reversible with
    respect to the posterior under the mixture, so accepting it with the
    ratio of :func:`_log_weight` leaves the posterior under the normal
    likelihood invariant; the same holds for the interweaving step.
    ``accepted`` counts the acceptances of the two steps.
    """
    b_mu, B_mu, a0, b0, B_sig = prior
    mu, phi, sig2 = theta
    n = ystar.shape[0]
    # 1. mixture indicators
    s = _draw_indicators(rng, _mixture_logp(ystar, h))
    # 2. volatility path
    path = _ffbs()(ystar, _MIX_M[s], _MIX_V[s], mu, phi, sig2, rng.standard_normal(n))
    if y2 is None:
        h = path
    else:
        lw, lw_new = _log_weight(y2, ystar, h), _log_weight(y2, ystar, path)
        if np.log(rng.random()) < lw_new - lw:
            h, lw = path, lw_new
            if accepted is not None:
                accepted[0] += 1
    # 3a. mu
    prec = 1.0 / B_mu + ((1.0 - phi * phi) + (n - 1) * (1.0 - phi) ** 2) / sig2
    num = (
        b_mu / B_mu
        + ((1.0 - phi * phi) * h[0] + (1.0 - phi) * (h[1:] - phi * h[:-1]).sum()) / sig2
    )
    mu = num / prec + rng.standard_normal() / np.sqrt(prec)
    # 3b. phi: proposal from the AR regression, corrected for the prior and
    #     the stationary density of the first state
    x = h[:-1] - mu
    sxx = float(x @ x)
    cand = float(
        rtruncnorm(
            rng,
            np.array([float(x @ (h[1:] - mu)) / sxx]),
            np.sqrt(sig2 / sxx),
            -1.0,
            1.0,
        )[0]
    )

    def g(ph: float) -> float:
        return float(
            (a0 - 1.0) * np.log1p(ph)
            + (b0 - 1.0) * np.log1p(-ph)
            + 0.5 * np.log1p(-ph * ph)
            - (1.0 - ph * ph) * (h[0] - mu) ** 2 / (2.0 * sig2)
        )

    if np.log(rng.random()) < g(cand) - g(phi):
        phi = cand
    # 3c. sigma2: inverse-gamma proposal from the likelihood, corrected for
    #     the Gamma(1/2, 1 / (2 B)) prior
    e = h[1:] - mu - phi * (h[:-1] - mu)
    ss = (1.0 - phi * phi) * (h[0] - mu) ** 2 + float(e @ e)
    cand = (ss / 2.0) / rng.gamma((n - 1) / 2.0)
    if np.log(rng.random()) < -(cand - sig2) / (2.0 * B_sig):
        sig2 = cand
    # 4. interweaving: redraw (mu, sigma) with the standardised path
    #    (h - mu) / sigma held fixed, where both are regression
    #    coefficients of the linearised observation equation
    if y2 is not None:
        s = _draw_indicators(rng, _mixture_logp(ystar, h))
    sig = np.sqrt(sig2)
    ht = (h - mu) / sig
    w = 1.0 / _MIX_V[s]
    yy = ystar - _MIX_M[s]
    p00 = w.sum() + 1.0 / B_mu
    p01 = float(w @ ht)
    p11 = float(w @ (ht * ht)) + 1.0 / B_sig
    r0 = float(w @ yy) + b_mu / B_mu
    r1 = float(w @ (ht * yy))
    det = p00 * p11 - p01 * p01
    m0 = (p11 * r0 - p01 * r1) / det
    m1 = (p00 * r1 - p01 * r0) / det
    l00 = np.sqrt(p11 / det)
    l10 = -p01 / det / l00
    l11 = np.sqrt(max(p00 / det - l10 * l10, 0.0))
    z0, z1 = rng.standard_normal(2)
    mu_new = m0 + l00 * z0
    sig_new = m1 + l10 * z0 + l11 * z1
    path = mu_new + sig_new * ht
    if y2 is None or np.log(rng.random()) < _log_weight(y2, ystar, path) - lw:
        h, mu, sig2 = path, mu_new, sig_new * sig_new
        if accepted is not None:
            accepted[1] += 1
    return h, np.array([mu, phi, sig2]), s


@records_provenance("sp.stochvol", record_defaults=("seed",))
def stochvol(
    y: Union[str, np.ndarray, pd.Series],
    data: Optional[pd.DataFrame] = None,
    demean: bool = True,
    mu_prior: Tuple[float, float] = (0.0, 100.0),
    phi_prior: Tuple[float, float] = (5.0, 1.5),
    sigma_prior: float = 1.0,
    draws: int = 10000,
    burnin: int = 2000,
    thin: int = 1,
    chains: int = 1,
    seed: Optional[int] = None,
    level: float = 0.95,
    inits: Any = None,
    continue_from: Any = None,
    verbose: bool = False,
    keep_burnin: bool = False,
    covariates: Any = None,
    beta_prior: Tuple[float, float] = (0.0, 1e8),
    in_mean: bool = False,
    in_mean_prior: Tuple[float, float] = (0.0, 100.0),
    correct_mixture: bool = False,
) -> BayesRegressResult:
    """Stochastic volatility model for a return series.

    The log variance ``h_t`` of the returns follows a stationary AR(1)
    with level ``mu``, persistence ``phi`` and volatility of volatility
    ``sigma``. Unlike GARCH the variance has its own shock, and the whole
    path of volatilities is estimated with its uncertainty.

    Parameters
    ----------
    y : array, Series or str
        Returns (not prices), or a column name of ``data``.
    data : DataFrame, optional
        Missing or infinite values in the series are refused
        (``MethodIncompatibility``); a gap in a time series is not a row that
        can be skipped, so remove or fill them first.
    demean : bool, default True
        Subtract the sample mean first.
    mu_prior : (mean, variance), default (0, 100)
        Normal prior of the level of the log variance.
    phi_prior : (a, b), default (5, 1.5)
        ``(phi + 1) / 2 ~ Beta(a, b)``: prior mean of ``phi`` 0.54, most
        mass on positive persistence.
    sigma_prior : float, default 1
        ``sigma^2 ~ Gamma(1/2, 1 / (2 * sigma_prior))``, equivalently
        ``+-sigma ~ N(0, sigma_prior)``.
    draws, burnin, thin, chains, seed, level
        As in :func:`statspai.bayes_regress`.
    inits : dict, list of dicts or array, optional
        Starting values of mu, phi and sigma, for every chain or one
        set per chain; the log-variance path starts flat at mu.
        ``result.inits`` records the starting state of each chain.
    continue_from : BayesRegressResult, optional
        Extend the chains of an earlier ``stochvol`` fit of the same
        data, prior and settings by ``draws`` more draws each, from
        where each chain stopped and with its own generator, with no
        new burn-in. The sampler draws its random numbers iteration by
        iteration, so a fit of ``m`` draws continued by ``m'`` equals
        one fit of ``m + m'`` draws with the same seed, draw for draw.
        model_info['volatility'] then summarises the paths of both
        runs.
    verbose : bool, default False
        Print a line to standard output when each chain starts and
        ends. Warnings are not affected.
    keep_burnin : bool, default False
        Keep the burn-in iterations in ``result.burnin_draws`` (shown
        by ``plot(kind='trace')``); they are never used in the
        summaries.
    covariates : list of str, DataFrame or 2-D array, optional
        Regressors of the mean: ``y_t = x_t' beta + exp(h_t / 2) eps_t``
        (R ``stochvol::svsample(designmatrix=)``). Column names of
        ``data``, or the design itself with one row per observation.
        With covariates, ``demean=True`` adds an intercept column named
        ``Intercept`` instead of subtracting the mean, and
        ``demean=False`` uses the columns exactly as given (R's
        ``designmatrix``, which has no implicit intercept).
    beta_prior : (mean, variance), default (0, 1e8)
        Independent normal prior of each coefficient in ``beta``; the
        default is R ``stochvol``'s ``priorbeta = c(0, 10000)`` (mean, sd).
    in_mean : bool, default False
        Stochastic volatility in mean: add ``in_mean * exp(h_t)``, the
        variance of the date, to the mean of ``y_t``. With ``demean=True``
        the mean also has an intercept, named ``Intercept``.
    in_mean_prior : (mean, variance), default (0, 100)
        Normal prior of the coefficient ``in_mean``.
    correct_mixture : bool, default False
        Remove the approximation of the log chi-square error by a mixture
        of normals (see Notes) with a Metropolis step, so that the draws
        come from the posterior of the model itself (R ``stochvol``:
        ``expert = list(correct_model_misspecification = TRUE)``). Costs
        about twice the time. ``model_info['mixture_acceptance']`` has the
        acceptance rates. ``in_mean=True`` never uses the mixture.

    Returns
    -------
    BayesRegressResult
        ``model='stochvol'``, parameters ``mu``, ``phi``, ``sigma`` (then
        the coefficients of ``covariates``, by name, and ``in_mean``).
        ``model_info['volatility']`` is a DataFrame with the posterior
        mean and interval of the standard deviation ``exp(h_t / 2)`` at
        every date.

    Notes
    -----
    With covariates the sampler alternates the volatility sweep on the
    residuals ``y_t - x_t' beta`` with a draw of ``beta`` from its full
    conditional, the generalised least squares posterior
    ``N(P^{-1} (X' W y + b0 / B0), P^{-1})`` with
    ``P = X' W X + I / B0`` and ``W = diag(exp(-h_t))``.

    With ``in_mean=True`` the mixture device below is not available. The
    path is drawn in random blocks of 25 dates from a Gaussian centred at
    the mode of the block, with a Metropolis correction, so that sampler
    has no approximation error.

    The log chi-square error of ``log y_t^2`` is approximated by a
    mixture of seven normals; the approximation error is small next to
    posterior uncertainty in samples of the usual size. Exact zeros in
    ``y`` are offset by a small constant before taking logs, and the
    result says so. With ``correct_mixture=True`` the path drawn under the
    mixture is a proposal, accepted with the ratio of the normal
    likelihood of the returns to the mixture's at the new and the old
    path, and so is the joint redraw of ``mu`` and ``sigma``.

    .. versionchanged:: 1.61.0
        ``correct_mixture`` was added. The default is unchanged.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> h = np.zeros(300)
    >>> for t in range(1, 300):
    ...     h[t] = -1 + 0.95 * (h[t - 1] + 1) + 0.2 * rng.normal()
    >>> y = np.exp(h / 2) * rng.normal(size=300)
    >>> fit = sp.stochvol(y, draws=500, burnin=300, seed=1)
    >>> list(fit.params.index)
    ['mu', 'phi', 'sigma']
    >>> fit.model_info["volatility"].shape
    (300, 3)

    References
    ----------
    kastner2014ancillarity, ramirezhassan2026introduction
    """
    check_mcmc_args(draws, burnin, thin, chains)
    ctl = ChainRun(
        "stochvol",
        inits=inits,
        continue_from=continue_from,
        verbose=verbose,
        keep_burnin=keep_burnin,
    )
    if not 0.0 < level < 1.0:
        raise MethodIncompatibility(f"level must be in (0, 1); got {level}.")
    if isinstance(y, str):
        if data is None:
            raise MethodIncompatibility(
                f"y={y!r} names a column, but data= was not given.",
                recovery_hint="Pass data=<DataFrame>, or pass y as an array.",
            )
        check_columns(data, {"y": y}, function="sp.stochvol")
        series = data[y]
    elif isinstance(y, pd.Series):
        series = y
    else:
        arr = np.asarray(y, dtype=float)
        if arr.ndim > 2 or (arr.ndim == 2 and arr.shape[1] != 1):
            raise MethodIncompatibility(
                "y must be one series (a vector, or a matrix with one "
                f"column); got shape {arr.shape}. The model is univariate: "
                "fit each series on its own."
            )
        series = pd.Series(
            arr.reshape(-1),
            index=y.index if isinstance(y, pd.DataFrame) else None,
        )
    index = series.index
    r = series.to_numpy(dtype=float)
    if not np.isfinite(r).all():
        raise MethodIncompatibility(
            "sp.stochvol: The series has missing or infinite values; remove them first."
        )
    n = r.size
    if n < 30:
        raise DataInsufficient(f"{n} observations are too few for a volatility model.")
    if np.ptp(r) <= 1e-12 * float(np.abs(r).max()):
        raise MethodIncompatibility("The series is constant.")
    Xreg, xnames = _sv_design(covariates, data, n, demean, index)
    if not isinstance(in_mean, (bool, np.bool_)):
        raise MethodIncompatibility(
            f"sp.stochvol: in_mean must be True or False; got {in_mean!r}.",
            recovery_hint="in_mean=True adds the variance exp(h_t) to the mean.",
        )
    refuse_idle(
        "stochvol",
        {
            "in_mean_prior": (
                tuple(in_mean_prior) != (0.0, 100.0) and not in_mean,
                "in_mean=True",
            ),
            "beta_prior": (
                tuple(beta_prior) != (0.0, 1e8) and Xreg is None and not in_mean,
                "covariates=",
            ),
        },
    )
    if in_mean and Xreg is None and demean:
        Xreg, xnames = np.ones((n, 1)), ["Intercept"]
    if Xreg is None and demean:
        r = r - r.mean()
    if np.allclose(r, 0.0):
        raise MethodIncompatibility("The series is constant.")
    b_mu, B_mu = (float(v) for v in mu_prior)
    a0, b0 = (float(v) for v in phi_prior)
    B_sig = float(sigma_prior)
    if B_mu <= 0 or a0 <= 0 or b0 <= 0 or B_sig <= 0:
        raise MethodIncompatibility("sp.stochvol: The prior scales must be positive.")
    if not isinstance(correct_mixture, (bool, np.bool_)):
        raise MethodIncompatibility(
            "sp.stochvol: correct_mixture must be True or False; got "
            f"{correct_mixture!r}."
        )
    notes = []
    offset = 0.0
    if in_mean:
        from ._sv_mean import stochvol_in_mean

        return stochvol_in_mean(
            r,
            Xreg,
            xnames,
            index,
            (b_mu, B_mu, a0, b0, B_sig),
            beta_prior,
            in_mean_prior,
            ctl,
            draws=draws,
            burnin=burnin,
            thin=thin,
            chains=chains,
            seed=seed,
            level=level,
        )
    if Xreg is not None:
        return _stochvol_regression(
            r,
            Xreg,
            xnames,
            index,
            (b_mu, B_mu, a0, b0, B_sig),
            beta_prior,
            ctl,
            correct_mixture=bool(correct_mixture),
            draws=draws,
            burnin=burnin,
            thin=thin,
            chains=chains,
            seed=seed,
            level=level,
        )
    if np.any(r == 0.0):
        offset = 1e-6 * float(np.mean(r * r))
        notes.append(
            f"{int((r == 0).sum())} zero returns: {offset:.3g} was added to "
            "the squared returns before taking logs"
        )
    ystar = np.log(r * r + offset)
    y2 = r * r if correct_mixture else None
    accepted = np.zeros(2)
    prior = (b_mu, B_mu, a0, b0, B_sig)
    ctl.setup(
        {
            "ystar": ystar,
            "prior": prior,
            **({"correct_mixture": True} if correct_mixture else {}),
        },
        chains=chains,
        thin=thin,
        burnin=burnin,
        draws=draws,
        seed=seed,
        default_burnin=2000,
        make_rngs=lambda c: spawn_rngs(seed, c),
        exact=True,
        init_names=["mu", "phi", "sigma"],
        support=lambda row: bool(abs(row[1]) < 1 and row[2] > 0),
        support_text="phi must lie in (-1, 1) and sigma be positive",
        to_state=lambda row: (
            np.full(n, row[0]),
            np.array([row[0], row[1], row[2] ** 2]),
        ),
    )
    chains, thin, run_burnin, n_iter = ctl.chains, ctl.thin, ctl.burnin, ctl.n_iter
    pieces = []
    store = []
    for ch in range(chains):
        ctl.begin(ch)
        rng = ctl.rngs[ch]
        if ctl.starts[ch] is not None:
            h, theta = (np.array(a, dtype=float) for a in ctl.starts[ch])
        else:
            theta = np.array([float(ystar.mean() + 1.27), 0.9, 0.05])
            if chains > 1:
                theta[0] += rng.normal()
                theta[1] = rng.uniform(0.5, 0.97)
            h = np.full(n, theta[0])
        first = np.array([theta[0], theta[1], np.sqrt(theta[2])])
        out = np.empty((draws, 3))
        burn = np.empty((run_burnin if ctl.keep_burnin else 0, 3))
        hs = np.empty((draws, n), dtype=np.float32)
        kept = 0
        for it in range(n_iter):
            h, theta, _ = _sv_sweep(rng, ystar, h, theta, prior, y2, accepted)
            if it >= run_burnin and (it - run_burnin) % thin == 0:
                out[kept] = (theta[0], theta[1], np.sqrt(theta[2]))
                hs[kept] = h
                kept += 1
            elif it < len(burn):
                burn[it] = (theta[0], theta[1], np.sqrt(theta[2]))
        pieces.append(out)
        store.append(hs)
        ctl.end(ch, (h.copy(), theta.copy()), start=first, burn=burn)
    prev = ctl.prev
    hs_all = ctl.stack(
        store,
        None if prev is None else prev._extras["log_vol"],
        None if prev is None else prev.chain,
    )
    sd_path = np.exp(0.5 * hs_all)
    lo = (1.0 - level) / 2.0
    vol = pd.DataFrame(
        {
            "mean": sd_path.mean(axis=0),
            "lower": np.quantile(sd_path, lo, axis=0),
            "upper": np.quantile(sd_path, 1.0 - lo, axis=0),
        },
        index=index,
    )
    d_df = pd.DataFrame(
        ctl.stack(
            pieces,
            None if prev is None else prev.draws.to_numpy(),
            None if prev is None else prev.chain,
        ),
        columns=["mu", "phi", "sigma"],
    )
    chain_idx = ctl.chain_index()
    table, diag = posterior_table(d_df, chain_idx, chains, level)
    diag["warnings"].extend(notes)
    res = BayesRegressResult(
        model="stochvol",
        formula="y_t = exp(h_t / 2) eps_t",
        params=table["mean"].copy(),
        std_errors=table["sd"].copy(),
        table=table,
        draws=d_df,
        chain=chain_idx,
        n_obs=n,
        n_draws=len(d_df),
        burnin=burnin,
        thin=thin,
        chains=chains,
        sampler="Gibbs with interweaving (normal-mixture "
        + ("proposals, Metropolis correction" if correct_mixture else "approximation")
        + ", FFBS)",
        acceptance_rate=None,
        prior={
            "mu": f"N({b_mu:g}, {B_mu:g})",
            "phi": f"(phi + 1) / 2 ~ Beta({a0:g}, {b0:g})",
            "sigma2": f"Gamma(0.5, rate {1 / (2 * B_sig):g})",
        },
        level=level,
        model_info={
            "volatility": vol,
            "offset": offset,
            "demean": bool(demean),
            **acceptance_info(correct_mixture, accepted, chains * n_iter),
        },
        diagnostics_info=diag,
        _model=None,
        # the log-variance paths, kept so that a continued run summarises
        # the volatility over all its draws
        _extras={"log_vol": hs_all},
    )
    ctl.attach(res, ["mu", "phi", "sigma"], res.model_info)
    ctl.done(diag["min_ess"], diag["max_split_rhat"])
    if diag["min_ess"] < 100:
        text = (
            "The chain mixes slowly: effective sample size "
            f"{diag['min_ess']:.0f} for '{table['ess'].idxmin()}'. Increase "
            "draws; the volatility of volatility is the slowest parameter."
        )
        diag["warnings"].append(text)
        warnings.warn(text, ConvergenceWarning, stacklevel=2)
    return res
