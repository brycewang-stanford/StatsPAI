"""Quasi-Bayesian instrumental-variable quantile regression:
``sp.bayes_ivqr``."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
import pandas as pd
from scipy import linalg

from .._input_validation import require_finite
from ..core._linalg import lstsq as _lstsq
from ..exceptions import MethodIncompatibility
from ..output._lineage import records_provenance
from ._assemble import assemble
from ._chains import ChainRun
from ._core import check_mcmc_args, is_default, note_default_prior
from ._gibbs import run_sampler
from ._moment_models import AdaptiveMH, coefficient_prior, drop_history, iv_data
from .regress import BayesRegressResult

_FN = "sp.bayes_ivqr"


@dataclass
class BayesIVQRResult(BayesRegressResult):
    """Quasi-posterior of a quantile regression fitted by :func:`bayes_ivqr`.

    Everything of :class:`BayesRegressResult`; ``model_info['tau']`` is the
    quantile.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> z, u = rng.normal(size=(2, 300))
    >>> d = z + 0.5 * u + rng.normal(size=300)
    >>> df = pd.DataFrame({"y": 1 + d + u, "d": d, "z": z})
    >>> fit = sp.bayes_ivqr("y ~ (d ~ z)", df, draws=500, burnin=500, seed=1)
    >>> isinstance(fit, sp.BayesIVQRResult)
    True
    >>> fit.model_info["tau"]
    0.5
    """

    _parts: Any = field(default=None, repr=False)

    _citation_keys = ("chernozhukov2003mcmc", "chernozhukov2005model")

    def objective(self, theta: Any) -> float:
        """The GMM criterion ``n g(theta)' W g(theta)`` at a coefficient
        vector, in the order of ``params``."""
        t = np.asarray(theta, dtype=float)
        if t.shape != (len(self.params),):
            raise MethodIncompatibility(
                f"objective: theta must have {len(self.params)} entries."
            )
        return float(-2.0 * self._parts["criterion"](t))


@records_provenance(_FN, record_defaults=("seed",))
def bayes_ivqr(
    formula: str,
    data: pd.DataFrame,
    tau: float = 0.5,
    prior_mean: Any = 0.0,
    prior_var: Any = 1000.0,
    draws: int = 10000,
    burnin: int = 3000,
    thin: int = 1,
    chains: int = 1,
    seed: Optional[int] = None,
    level: float = 0.95,
    continue_from: Optional[BayesIVQRResult] = None,
    verbose: bool = False,
    keep_burnin: bool = False,
) -> BayesIVQRResult:
    """Quasi-Bayesian quantile regression with endogenous regressors.

    The structural quantile model says that ``P(y <= w'theta | z) = tau``.
    Its GMM criterion is a step function that is hard to minimise, and its
    standard errors need a density estimate. Chernozhukov and Hong (2003)
    treat ``exp(-criterion / 2)`` times a prior as a posterior: with the
    weight matrix used here its quantiles are asymptotically valid confidence
    limits.

    Parameters
    ----------
    formula : str
        ``"y ~ x + (d ~ z1 + z2)"``, several endogenous regressors allowed.
        Without the part in parentheses the model is ordinary quantile
        regression.
    data : DataFrame
        Rows with a missing value are dropped.
    tau : float
        Quantile, strictly between 0 and 1.
    prior_mean, prior_var : float or sequence
        Independent normal prior of the coefficients.
    draws, burnin, thin, chains, seed, level
        As in :func:`statspai.bayes_regress`. The proposal is tuned during
        the burn-in only.
    continue_from : BayesIVQRResult, optional
        Extend the chains of an earlier fit of the same model without a new
        burn-in.
    verbose : bool, default False
        Print a line when each chain starts and ends.
    keep_burnin : bool, default False
        Keep the burn-in iterations in ``result.burnin_draws``.

    Returns
    -------
    BayesIVQRResult

    Notes
    -----
    The criterion is ``n g' W g`` with ``g`` the sample mean of
    ``(tau - 1[y <= w'theta]) z`` and ``W`` the inverse of
    ``tau (1 - tau) Z'Z / n``. Its large-sample justification needs strong
    instruments; with weak ones the quasi-posterior is wide, possibly with
    several modes, and :func:`statspai.ivqreg` with a grid shows its shape.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> n = 600
    >>> z, u, v = rng.normal(size=(3, n))
    >>> d = np.exp(0.5 * z + 0.4 * u + 0.3 * v)
    >>> df = pd.DataFrame({"y": 1 + (1 + 0.5 * u) * d, "d": d, "z": z})
    >>> fit = sp.bayes_ivqr("y ~ (d ~ z)", df, tau=0.5, draws=1000,
    ...                     burnin=1000, seed=1)
    >>> list(fit.params.index)
    ['Intercept', 'd']
    >>> bool(abs(fit.params["d"] - 1.0) < 0.3)
    True

    References
    ----------
    [@chernozhukov2003mcmc; @chernozhukov2005model]
    """
    check_mcmc_args(draws, burnin, thin, chains)
    if not 0.0 < level < 1.0:
        raise MethodIncompatibility(f"level must be in (0, 1); got {level}.")
    if not 0.0 < tau < 1.0:
        raise MethodIncompatibility(
            f"{_FN}: tau must be strictly between 0 and 1; got {tau}."
        )
    ctl = ChainRun(
        "bayes_ivqr",
        continue_from=continue_from,
        verbose=verbose,
        keep_burnin=keep_burnin,
    )
    iv = iv_data(formula, data, _FN, need_iv="(" in formula.partition("~")[2])
    y, W, Z = iv.y, iv.W, iv.Z
    require_finite(pd.DataFrame({iv.lhs: y}), [iv.lhs], function=_FN)
    n, k = W.shape
    # instruments rotated so that the weight matrix is the identity
    Zs = Z @ np.linalg.inv(linalg.cholesky(Z.T @ Z / n, lower=True)).T
    Zs = Zs / np.sqrt(n * tau * (1.0 - tau))
    total = tau * Zs.sum(axis=0)
    m0, s0, log_prior, text = coefficient_prior(k, prior_mean, prior_var, None, _FN)

    def criterion(t: np.ndarray) -> float:
        g = total - Zs[y <= W @ t].sum(axis=0)
        return float(-0.5 * (g @ g))

    def log_post(t: np.ndarray) -> float:
        return criterion(t) + log_prior(t)

    # start: two-stage least squares shifted to the quantile of its residual,
    # with the covariance of the estimator for an error independent of z
    b = iv.two_stage()
    r = y - W @ b
    sd = float(np.std(r))
    if not sd > 1e-10 * float(np.abs(y).max()):
        raise MethodIncompatibility(f"{_FN}: the outcome is fitted exactly.")
    q = float(np.quantile(r, tau))
    one = _lstsq(W, np.ones(n), rcond=None)[0]
    b = b + q * one
    r = y - W @ b
    iqr = float(np.subtract(*np.quantile(r, [0.75, 0.25])))
    h = 1.06 * min(sd, iqr / 1.349 if iqr > 0 else sd) * n ** (-0.2)
    dens = float(np.mean(np.exp(-0.5 * (r / h) ** 2)) / (h * np.sqrt(2 * np.pi)))
    G = Zs.T @ W * max(dens, 0.05 / sd)
    cov = np.linalg.inv(G.T @ G + np.diag(1.0 / s0**2))
    sampler = AdaptiveMH(log_post, b, 0.5 * (cov + cov.T))
    pieces, rate = run_sampler(
        ctl,
        sampler,
        {"y": y, "W": W, "Z": Z, "tau": tau, "prior": [m0, s0]},
        draws=draws,
        burnin=burnin,
        thin=thin,
        chains=chains,
        seed=seed,
        default_burnin=3000,
    )
    drop_history(ctl._end)
    res = assemble(
        BayesIVQRResult,
        ctl,
        pieces,
        iv.names,
        level=level,
        burnin=burnin,
        info={"tau": float(tau), "instruments": iv.znames, "moments": Z.shape[1]},
        model="ivqr",
        formula=formula,
        n_obs=n,
        sampler="adaptive Metropolis-Hastings on the GMM quasi-posterior",
        acceptance_rate=ctl.rate(
            rate, None if ctl.prev is None else ctl.prev.acceptance_rate
        ),
        prior={"coefficients": text},
    )
    if is_default(prior_var, 1000.0):
        t = res.table
        note_default_prior(
            res.diagnostics_info["warnings"],
            iv.names,
            t["mean"].to_numpy(),
            t["sd"].to_numpy(),
            m0,
            s0,
        )
    res._parts = {"criterion": criterion}
    return res  # type: ignore[no-any-return]


__all__ = ["bayes_ivqr", "BayesIVQRResult"]
