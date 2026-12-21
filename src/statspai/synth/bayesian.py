"""
Bayesian Synthetic Control Method.

Places a Dirichlet prior on donor weights and draws from the joint
posterior of (weights, sigma) with a Gibbs sampler.  The
posterior distribution of treatment effects yields credible intervals
that incorporate both estimation uncertainty and model uncertainty —
avoiding the need for asymptotic approximations or permutation-based
inference.

Model
-----
Prior:      w ~ Dirichlet(alpha)
            sigma ~ InverseGamma(a0, b0)  [weakly informative]
Likelihood: Y1_pre | w, sigma ~ N(Y0_pre.T @ w, sigma^2 I)
Posterior:  p(w, sigma | Y1_pre) via Gibbs sampling
Effect:     tau_t = Y1_post_t - Y0_post_t.T @ w   for each posterior draw

References
----------
Vives, J. and Martinez, A. (2024). "Bayesian Synthetic Control Methods."
*Journal of Computational and Graphical Statistics*.

Brodersen, K. H., Gallusser, F., Koehler, J., Remy, N. and Scott, S. L.
(2015). "Inferring causal impact using Bayesian structural time-series
models." *The Annals of Applied Statistics*, 9(1), 247-274. [@brodersen2015inferring]
"""

from __future__ import annotations

import math
import warnings
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.special import ndtri

from ..core.results import CausalResult
from ..exceptions import ConvergenceWarning
from ._core import perfect_fit_floor

# ====================================================================== #
#  Public API
# ====================================================================== #


def bayesian_synth(
    data: pd.DataFrame,
    outcome: str,
    unit: str,
    time: str,
    treated_unit: Any,
    treatment_time: Any,
    covariates: Optional[List[str]] = None,
    n_iter: int = 2000,
    n_warmup: int = 1000,
    n_chains: int = 2,
    dirichlet_alpha: float = 1.0,
    seed: Optional[int] = None,
    alpha: float = 0.05,
) -> CausalResult:
    """
    Bayesian Synthetic Control Method.

    Estimates the ATT by placing a Dirichlet prior on donor weights and
    sampling from the posterior with a Gibbs sampler.  Returns
    full posterior credible intervals for the treatment effect.

    Parameters
    ----------
    data : pd.DataFrame
        Panel data in long format with columns for unit, time, and outcome.
    outcome : str
        Name of the outcome variable column.
    unit : str
        Name of the unit identifier column.
    time : str
        Name of the time period column.
    treated_unit : scalar
        Value in *unit* that identifies the treated unit.
    treatment_time : scalar
        First period of treatment (inclusive).
    covariates : list of str, optional
        Additional pre-treatment predictors to include in the matching
        objective.  Covariates are appended to the pre-treatment outcome
        series for each unit before fitting.
    n_iter : int, default 2000
        Total MCMC iterations per chain (including warmup).
    n_warmup : int, default 1000
        Number of warmup (burn-in) iterations, discarded.  Must be
        strictly less than *n_iter*.
    n_chains : int, default 2
        Number of independent MCMC chains.  Multiple chains enable the
        R-hat convergence diagnostic.
    dirichlet_alpha : float, default 1.0
        Concentration parameter for the symmetric Dirichlet prior on
        donor weights.  ``alpha = 1`` gives a uniform prior on the
        simplex; values < 1 encourage sparsity; values > 1 encourage
        more uniform weights.
    seed : int, optional
        Random seed for reproducibility.
    alpha : float, default 0.05
        Significance level for credible intervals.

    Returns
    -------
    CausalResult
        With ``.estimate`` equal to the posterior mean ATT averaged over
        all post-treatment periods, ``.ci`` giving the equal-tailed
        credible interval, and rich diagnostics in ``model_info``.

    Raises
    ------
    ValueError
        If the panel has fewer than 2 pre-treatment periods, no
        post-treatment periods, or no valid donor units.

    Examples
    --------
    Called through the ``sp.synth`` dispatcher; extra keyword arguments
    are forwarded to this estimator:

    >>> import statspai as sp
    >>> df = sp.dgp_synth(n_units=10, n_periods=20, treatment_time=15,
    ...                   effect=2.0, seed=0)
    >>> result = sp.synth(
    ...     df, outcome='y', unit='unit', time='time',
    ...     treated_unit=0, treatment_time=15, method='bayesian',
    ...     n_iter=500, n_warmup=250, n_chains=2, seed=42,
    ... )
    >>> result.method, result.estimand
    ('Bayesian Synthetic Control', 'ATT')
    >>> 'att_draws' in result.model_info
    True

    Notes
    -----
    One iteration redraws the weights of ``2 J`` pairs of donors (``J``
    donors), moving mass from one to the other with the sum held fixed, and
    then the noise scale. Every move is a draw from its full conditional
    distribution, so nothing is tuned and nothing is rejected. Every second
    draw is kept.

    ``model_info['rhat_att']``, ``['rhat_sigma']`` and ``['rhat']`` (one per
    donor weight) are split R-hats over the chains. A value above 1.05 raises a
    ``ConvergenceWarning`` and is recorded in ``model_info['diagnostics']``:
    increase ``n_iter`` and ``n_warmup``. With one chain they are NaN.

    The outcome is divided by the treated unit's pre-treatment standard
    deviation before sampling. The prior on the noise scale, InverseGamma(1,
    1), refers to that unit.

    .. versionchanged:: 1.62.0
        The prior and the proposal scales were in units of the outcome:
        with an outcome in the thousands the chains did not move (credible
        intervals of width zero), with small shares the prior swamped the
        data. The sampler is new as well: the random walk used before did not
        converge with more than a handful of donors (R-hat of 1.3 to 4 and
        more on California's 38 donors, without a warning).
        ``model_info['acceptance_rates']`` is 1.0 for every chain.

    References
    ----------
    Vives, J. and Martinez, A. (2024). "Bayesian Synthetic Control Methods."
    *Journal of Computational and Graphical Statistics*.
    """
    # ------------------------------------------------------------------
    # Input validation
    # ------------------------------------------------------------------
    if n_warmup >= n_iter:
        raise ValueError(
            f"n_warmup ({n_warmup}) must be strictly less than n_iter ({n_iter})"
        )
    if n_chains < 1:
        raise ValueError("n_chains must be >= 1")
    if dirichlet_alpha <= 0:
        raise ValueError("dirichlet_alpha must be positive")
    if not (0 < alpha < 1):
        raise ValueError(f"bayesian_synth: alpha must be in (0, 1); got {alpha!r}.")

    # ------------------------------------------------------------------
    # Reshape to wide panel
    # ------------------------------------------------------------------
    panel = data.pivot_table(index=unit, columns=time, values=outcome)
    all_times = sorted(panel.columns)
    pre_times = [t for t in all_times if t < treatment_time]
    post_times = [t for t in all_times if t >= treatment_time]

    if len(pre_times) < 2:
        raise ValueError("Need at least 2 pre-treatment periods")  # pragma: no cover
    if len(post_times) < 1:
        raise ValueError("Need at least 1 post-treatment period")  # pragma: no cover

    Y1_pre = panel.loc[treated_unit, pre_times].values.astype(np.float64)
    Y1_post = panel.loc[treated_unit, post_times].values.astype(np.float64)

    donors = [u for u in panel.index if u != treated_unit]
    if len(donors) < 2:
        raise ValueError("Need at least 2 donor units")  # pragma: no cover

    Y0_pre = panel.loc[donors, pre_times].values.astype(np.float64)  # (J, T0)
    Y0_post = panel.loc[donors, post_times].values.astype(np.float64)  # (J, T1)

    # ------------------------------------------------------------------
    # Optionally append covariate features to matching objective
    #
    # We standardise each covariate block by the outcome's pre-treatment
    # residual scale so that the Gaussian likelihood sigma^2 is estimated
    # primarily from outcome residuals rather than being dominated by
    # mismatch in covariate scale. Without this, the likelihood's
    # -0.5 * (T0+K) * log(2 pi sigma^2) term would artificially inflate
    # the penalty on sigma proportional to the number of covariate rows.
    # ------------------------------------------------------------------
    if covariates is not None and len(covariates) > 0:
        # Reference scale: pooled pre-treatment outcome SD (treated + donors).
        outcome_sd = float(np.std(np.concatenate([Y1_pre, Y0_pre.ravel()]), ddof=1))

        for cov in covariates:
            cov_panel = data.pivot_table(index=unit, columns=time, values=cov)
            cov_treated = cov_panel.loc[treated_unit, pre_times].values.astype(
                np.float64
            )
            cov_donors = cov_panel.loc[donors, pre_times].values.astype(np.float64)
            # Z-score the covariate block, then rescale to outcome's SD.
            block = np.concatenate([cov_treated, cov_donors.ravel()])
            mu = float(np.mean(block))
            sd = float(np.std(block, ddof=1))
            if sd <= 8.0 * np.finfo(np.float64).eps * float(np.abs(block).max()):
                sd = np.inf  # a constant covariate contributes nothing
            cov_treated = (cov_treated - mu) / sd * outcome_sd
            cov_donors = (cov_donors - mu) / sd * outcome_sd

            Y1_pre = np.concatenate([Y1_pre, cov_treated])
            Y0_pre = np.concatenate([Y0_pre, cov_donors], axis=1)

    J = len(donors)
    T0 = len(pre_times)  # outcome pre-periods (for post-estimate bookkeeping)
    T1 = len(post_times)

    # ------------------------------------------------------------------
    # Run MCMC
    # ------------------------------------------------------------------
    # Sampled on the outcome in units of the treated unit's own pre-treatment
    # standard deviation, so that the prior on sigma and the proposal steps,
    # which are absolute numbers, are weakly informative in any unit.
    y_scale = float(np.std(Y1_pre[:T0]))
    if y_scale <= np.sqrt(perfect_fit_floor(Y1_pre[:T0], Y0_pre[:, :T0])):
        y_scale = float(np.std(np.concatenate([Y1_pre, Y0_pre.ravel()])))
    y_scale = y_scale if y_scale > 0 else 1.0

    rng = np.random.default_rng(seed)
    chain_seeds = rng.integers(0, 2**31, size=n_chains)

    all_w_samples: List[np.ndarray] = []
    all_sigma_samples: List[np.ndarray] = []
    acceptance_rates: List[float] = []

    for c in range(n_chains):
        w_chain, sigma_chain, acc_rate = _mcmc_sampler(
            Y1_pre=Y1_pre / y_scale,
            Y0_pre=Y0_pre / y_scale,
            n_iter=n_iter,
            n_warmup=n_warmup,
            dirichlet_alpha=dirichlet_alpha,
            seed=int(chain_seeds[c]),
        )
        all_w_samples.append(w_chain)
        all_sigma_samples.append(sigma_chain * y_scale)
        acceptance_rates.append(acc_rate)

    # Stack chains: each is (n_post_warmup/thin, J) or (n_post_warmup/thin,)
    w_samples = np.concatenate(all_w_samples, axis=0)  # (S, J)
    sigma_samples = np.concatenate(all_sigma_samples, axis=0)  # (S,)
    S = w_samples.shape[0]

    # ------------------------------------------------------------------
    # Posterior counterfactual and effects
    # ------------------------------------------------------------------
    # Y_synth_post[s, t] = Y0_post[:, t].T @ w_samples[s]
    posterior_counterfactual = w_samples @ Y0_post  # (S, T1)
    effects_posterior = Y1_post[np.newaxis, :] - posterior_counterfactual  # (S, T1)

    # Period-level summaries
    effect_mean_by_period = np.mean(effects_posterior, axis=0)  # (T1,)
    effect_sd_by_period = np.std(effects_posterior, axis=0, ddof=1)
    lo = alpha / 2
    hi = 1 - alpha / 2
    ci_lower_by_period = np.quantile(effects_posterior, lo, axis=0)
    ci_upper_by_period = np.quantile(effects_posterior, hi, axis=0)

    # ATT: average over post-treatment periods for each draw, then summarise
    att_draws = np.mean(effects_posterior, axis=1)  # (S,)
    att = float(np.mean(att_draws))
    att_se = float(np.std(att_draws, ddof=1))
    att_ci = (
        float(np.quantile(att_draws, lo)),
        float(np.quantile(att_draws, hi)),
    )

    # Posterior probability that effect > 0
    prob_positive = float(np.mean(att_draws > 0))
    # Two-sided Bayesian p-value: 2 * min(P(tau > 0), P(tau < 0))
    pvalue = float(2 * min(prob_positive, 1 - prob_positive))
    pvalue = max(pvalue, 1 / (S + 1))  # floor

    # ------------------------------------------------------------------
    # Convergence diagnostics
    # ------------------------------------------------------------------
    rhat_weights = _compute_rhat(all_w_samples)  # (J,)
    rhat_sigma = _compute_rhat_scalar(all_sigma_samples)
    rhat_att = _compute_rhat_scalar(
        [np.mean(Y1_post - w_chain @ Y0_post, axis=1) for w_chain in all_w_samples]
    )
    convergence = _convergence_record(rhat_att, rhat_sigma, rhat_weights, donors)
    if not convergence["converged"]:
        warnings.warn(convergence["message"], ConvergenceWarning, stacklevel=2)
    n_eff_weights = _compute_neff(all_w_samples)  # (J,)

    # ------------------------------------------------------------------
    # Pre-treatment fit (posterior mean weights)
    # ------------------------------------------------------------------
    w_mean = np.mean(w_samples, axis=0)
    w_sd = np.std(w_samples, axis=0, ddof=1)
    Y1_hat_pre = Y0_pre.T @ w_mean  # (T0,) — using original T0 columns
    pre_residuals = Y1_pre[:T0] - Y1_hat_pre[:T0]
    pre_rmspe = float(np.sqrt(np.mean(pre_residuals**2)))

    # ------------------------------------------------------------------
    # Build output DataFrame
    # ------------------------------------------------------------------
    counterfactual_mean = np.mean(posterior_counterfactual, axis=0)
    effects_df = pd.DataFrame(
        {
            "time": post_times,
            "treated": Y1_post,
            "counterfactual": counterfactual_mean,
            "effect": effect_mean_by_period,
            "effect_sd": effect_sd_by_period,
            "ci_lower": ci_lower_by_period,
            "ci_upper": ci_upper_by_period,
        }
    )

    # Credible intervals by period as a list of tuples
    credible_intervals_by_period = list(
        zip(
            post_times,
            ci_lower_by_period.tolist(),
            ci_upper_by_period.tolist(),
        )
    )

    return CausalResult(
        method="Bayesian Synthetic Control",
        estimand="ATT",
        estimate=att,
        se=att_se,
        pvalue=pvalue,
        ci=att_ci,
        alpha=alpha,
        n_obs=len(data),
        detail=effects_df,
        model_info={
            "model_type": "Bayesian Synthetic Control (MCMC)",
            # Weights diagnostics
            "weights_posterior_mean": dict(zip(donors, w_mean.tolist())),
            "weights_posterior_sd": dict(zip(donors, w_sd.tolist())),
            "sigma_posterior_mean": float(np.mean(sigma_samples)),
            "sigma_posterior_sd": float(np.std(sigma_samples, ddof=1)),
            # Posterior draws (for downstream analysis)
            "posterior_draws": posterior_counterfactual,
            "effects_posterior": effects_posterior,
            "att_draws": att_draws,
            # Convergence
            "rhat": dict(zip(donors, rhat_weights.tolist())),
            "rhat_sigma": rhat_sigma,
            "rhat_att": rhat_att,
            "diagnostics": {"mcmc_convergence": convergence},
            "n_eff": dict(zip(donors, n_eff_weights.tolist())),
            # Fit
            "pre_rmspe": pre_rmspe,
            "post_rmspe": float(np.sqrt(np.mean(effect_mean_by_period**2))),
            # Panel dimensions
            "n_donors": J,
            "n_pre_periods": T0,
            "n_post_periods": T1,
            "n_mcmc_samples": S,
            "n_chains": n_chains,
            "acceptance_rates": acceptance_rates,
            "dirichlet_alpha": dirichlet_alpha,
            # Inference
            "posterior_prob_positive": prob_positive,
            "credible_intervals_by_period": credible_intervals_by_period,
            "effects_by_period": effects_df,
        },
    )


# ====================================================================== #
#  MCMC internals
# ====================================================================== #


def _draw_truncated_normal(
    rng: np.random.Generator, mean: float, sd: float, lo: float, hi: float
) -> float:
    """One draw from N(mean, sd^2) restricted to [lo, hi]."""
    if not hi > lo:
        return lo
    a, b = (lo - mean) / sd, (hi - mean) / sd
    flip = a + b > 0.0  # work in the lower tail, where the cdf keeps its digits
    if flip:
        a, b = -b, -a
    if b > -5.0:
        p_a = 0.5 * math.erfc(-a / math.sqrt(2.0))
        p_b = 0.5 * math.erfc(-b / math.sqrt(2.0))
        z = float(ndtri(p_a + rng.random() * (p_b - p_a)))
    else:
        # far tail: exponential proposal on [a, b], rejection
        width = -math.expm1(b * (b - a))
        while True:
            gap = -math.log1p(-rng.random() * width) / -b
            if rng.random() <= math.exp(-0.5 * gap * gap):
                break
        z = b - gap
    z = -z if flip else z
    return min(max(mean + sd * z, lo), hi)


def _draw_sigma(
    rng: np.random.Generator, sigma: float, ssr: float, n_obs: int
) -> float:
    """Slice-sampling update of sigma given the weights.

    The density is ``sigma^-(n + 2) exp(-1 / sigma - ssr / (2 sigma^2))``:
    Gaussian likelihood times the InverseGamma(1, 1) prior on sigma. The
    update runs on ``log sigma``, where the density has a single mode.
    """

    def log_density(x: float) -> float:
        inv = math.exp(-x)
        return -(n_obs + 1) * x - inv - 0.5 * ssr * inv * inv

    x = math.log(sigma)
    level = log_density(x) + math.log(1.0 - rng.random())
    step = 4.0 / math.sqrt(2.0 * (n_obs + 1))
    left = x - step * rng.random()
    right = left + step
    while log_density(left) > level:
        left -= step
    while log_density(right) > level:
        right += step
    while True:
        new = left + rng.random() * (right - left)
        if log_density(new) > level:
            return math.exp(new)
        if new < x:
            left = new
        else:
            right = new


def _mcmc_sampler(
    Y1_pre: np.ndarray,
    Y0_pre: np.ndarray,
    n_iter: int,
    n_warmup: int,
    dirichlet_alpha: float,
    seed: int,
    thin: int = 2,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Single-chain Gibbs sampler for (w, sigma).

    Target: ``Y1_pre ~ N(Y0_pre' w, sigma^2 I)``, ``w ~ Dirichlet(alpha)``,
    ``sigma ~ InverseGamma(1, 1)``.

    Moving mass ``k`` from donor ``j`` to donor ``i`` leaves the sum of the
    weights alone, and the conditional density of ``k`` is a normal restricted
    to ``[-w_i, w_j]`` when ``alpha = 1``. For another ``alpha`` the factors
    ``w^(alpha - 1)`` of the prior are handled by one uniform auxiliary
    variable each, which only tightens the interval.

    Parameters
    ----------
    Y1_pre : np.ndarray, shape (T0,) or (T0 + n_cov * T0,)
        Treated unit's matching vector.
    Y0_pre : np.ndarray, shape (J, T0) or (J, T0 + n_cov * T0)
        Donor matching matrix.
    n_iter : int
        Total iterations (warmup + sampling).
    n_warmup : int
        Warmup iterations.
    dirichlet_alpha : float
        Dirichlet prior concentration.
    seed : int
        RNG seed.
    thin : int, default 2
        Thinning interval for post-warmup draws.

    Returns
    -------
    w_samples : np.ndarray, shape (n_kept, J)
        Post-warmup, thinned weight draws.
    sigma_samples : np.ndarray, shape (n_kept,)
        Post-warmup, thinned sigma draws.
    acceptance_rate : float
        1.0, every draw comes from a full conditional.
    """
    rng = np.random.default_rng(seed)
    J, n_obs = Y0_pre.shape

    gram = Y0_pre @ Y0_pre.T
    diag = np.diag(gram)
    # chains start apart, so that R-hat can tell whether they have met
    w = rng.dirichlet(np.ones(J))
    residual = Y1_pre - Y0_pre.T @ w
    sigma = float(np.std(residual)) + 1e-3
    shape = dirichlet_alpha - 1.0

    w_store = []
    sigma_store = []
    for it in range(n_iter):
        score = Y0_pre @ residual  # donors' cross product with the residual
        for _ in range(2):
            order = rng.permutation(J)
            partner = np.roll(order, 1)
            for i, j in zip(order.tolist(), partner.tolist()):
                w_i, w_j = float(w[i]), float(w[j])
                if i == j or w_i + w_j <= 0.0:
                    continue
                lo, hi = -w_i, w_j
                if shape != 0.0:
                    # keep w_i and w_j above (alpha > 1) or below (alpha < 1)
                    # the level drawn under their prior factor
                    f_i = (1.0 - rng.random()) ** (1.0 / shape)
                    f_j = (1.0 - rng.random()) ** (1.0 / shape)
                    if shape > 0.0:
                        lo, hi = w_i * (f_i - 1.0), w_j * (1.0 - f_j)
                    else:
                        lo = max(lo, w_j * (1.0 - f_j))
                        hi = min(hi, w_i * (f_i - 1.0))
                curvature = float(diag[i] + diag[j] - 2.0 * gram[i, j])
                if curvature > 1e-14 * float(diag[i] + diag[j]):
                    k = _draw_truncated_normal(
                        rng,
                        float(score[i] - score[j]) / curvature,
                        sigma / math.sqrt(curvature),
                        lo,
                        hi,
                    )
                else:  # two identical donors: the data say nothing about k
                    k = lo + rng.random() * (hi - lo)
                w[i], w[j] = max(w_i + k, 0.0), max(w_j - k, 0.0)
                score -= k * (gram[:, i] - gram[:, j])
        w /= w.sum()
        residual = Y1_pre - Y0_pre.T @ w
        sigma = _draw_sigma(rng, sigma, float(residual @ residual), n_obs)

        if it >= n_warmup and (it - n_warmup) % thin == 0:
            w_store.append(w.copy())
            sigma_store.append(sigma)

    return np.array(w_store), np.array(sigma_store), 1.0


# ====================================================================== #
#  Convergence diagnostics
# ====================================================================== #


def _compute_rhat(chain_samples: List[np.ndarray]) -> np.ndarray:
    """
    Compute the split-R-hat convergence diagnostic for each weight
    dimension across chains.

    Uses the Gelman-Rubin potential scale reduction factor.  Values
    close to 1.0 indicate convergence; values > 1.05 suggest the
    chains have not mixed.

    Parameters
    ----------
    chain_samples : list of np.ndarray
        Each element has shape (n_samples, J).

    Returns
    -------
    np.ndarray, shape (J,)
        R-hat for each donor weight dimension.
    """
    if len(chain_samples) < 2:
        # Cannot compute R-hat with a single chain; return NaN
        J = chain_samples[0].shape[1]
        return np.full(J, np.nan)

    # Split each chain in half for split-R-hat
    splits = []
    for ch in chain_samples:
        n = ch.shape[0]
        mid = n // 2
        if mid > 0:
            splits.append(ch[:mid])
            splits.append(ch[mid:])

    M = len(splits)
    if M < 2:
        return np.full(chain_samples[0].shape[1], np.nan)

    N = min(s.shape[0] for s in splits)
    splits = [s[:N] for s in splits]

    J = splits[0].shape[1]
    rhat = np.empty(J)

    for j in range(J):
        chain_means = np.array([np.mean(s[:, j]) for s in splits])
        chain_vars = np.array([np.var(s[:, j], ddof=1) for s in splits])

        B = N * np.var(chain_means, ddof=1)  # between-chain variance
        W = np.mean(chain_vars)  # within-chain variance

        if W < 1e-30:
            rhat[j] = 1.0
        else:
            var_hat = (1 - 1 / N) * W + B / N
            rhat[j] = np.sqrt(var_hat / W)

    return rhat


def _convergence_record(
    rhat_att: float,
    rhat_sigma: float,
    rhat_weights: np.ndarray,
    donors: List[Any],
    limit: float = 1.05,
) -> Dict[str, Any]:
    """Largest R-hats and the verdict for ``model_info['diagnostics']``."""
    worst = int(np.nanargmax(rhat_weights)) if np.isfinite(rhat_weights).any() else 0
    values = {
        "the ATT": float(rhat_att),
        "sigma": float(rhat_sigma),
        f"the weight of donor {donors[worst]!r}": float(rhat_weights[worst]),
    }
    high = [f"{v:.3f} for {k}" for k, v in values.items() if v > limit]
    return {
        "converged": not high,
        "max_rhat_weights": float(rhat_weights[worst]),
        "rhat_sigma": float(rhat_sigma),
        "rhat_att": float(rhat_att),
        "limit": limit,
        "message": (
            "bayesian_synth: the chains have not converged (split R-hat "
            + ", ".join(high)
            + "). Increase n_iter and n_warmup before using the interval."
            if high
            else ""
        ),
    }


def _compute_rhat_scalar(chain_samples: List[np.ndarray]) -> float:
    """
    R-hat for a scalar parameter (sigma) across chains.

    Parameters
    ----------
    chain_samples : list of np.ndarray
        Each element has shape (n_samples,).

    Returns
    -------
    float
        Split R-hat.
    """
    reshaped = [s.reshape(-1, 1) for s in chain_samples]
    rhat_arr = _compute_rhat(reshaped)
    return float(rhat_arr[0])


def _compute_neff(chain_samples: List[np.ndarray]) -> np.ndarray:
    """
    Estimate the effective sample size (ESS) for each weight dimension
    using the initial monotone sequence estimator.

    Parameters
    ----------
    chain_samples : list of np.ndarray
        Each element has shape (n_samples, J).

    Returns
    -------
    np.ndarray, shape (J,)
        Effective sample size per dimension.
    """
    combined = np.concatenate(chain_samples, axis=0)  # (S_total, J)
    S, J = combined.shape
    n_eff = np.empty(J)

    for j in range(J):
        x = combined[:, j]
        x_mean = np.mean(x)
        x_centered = x - x_mean
        var_x = np.var(x, ddof=1)

        if var_x < 1e-30:
            n_eff[j] = float(S)
            continue  # pragma: no cover

        # Autocorrelation via FFT
        max_lag = min(S - 1, 500)
        acf = _autocorr_fft(x_centered, max_lag)

        # Initial positive sequence estimator
        # Sum pairs of consecutive autocorrelations; stop when sum < 0
        tau = 1.0
        for k in range(1, max_lag - 1, 2):
            pair_sum = acf[k] + acf[k + 1] if k + 1 < max_lag else acf[k]
            if pair_sum < 0:
                break
            tau += 2.0 * pair_sum

        n_eff[j] = max(1.0, S / tau)

    return n_eff


def _autocorr_fft(x: np.ndarray, max_lag: int) -> np.ndarray:
    """
    Normalised autocorrelation function via FFT.

    Parameters
    ----------
    x : np.ndarray, shape (N,)
        Zero-mean series.
    max_lag : int
        Maximum lag to compute.

    Returns
    -------
    np.ndarray, shape (max_lag,)
        Normalised autocorrelation at lags 0 .. max_lag-1.
    """
    N = len(x)
    fft_size = 1
    while fft_size < 2 * N:
        fft_size *= 2

    fft_x = np.fft.rfft(x, n=fft_size)
    acf_raw = np.fft.irfft(fft_x * np.conj(fft_x), n=fft_size)[:N]

    if acf_raw[0] < 1e-30:
        return np.zeros(max_lag)

    acf_norm = acf_raw / acf_raw[0]
    return np.asarray(acf_norm[:max_lag])
