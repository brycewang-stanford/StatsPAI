"""Quantile regression for counts by jittering (Stata/SSC ``qcount``).

The conditional quantile of a count is a step function of the regressors, so
it has no regression of its own. [@machado2005quantiles] add uniform noise,
``Z = Y + U``: ``Z`` is continuous, its quantile
``Q_Z(tau | x) = tau + exp(x'b)`` is estimated by a linear quantile
regression of ``ln(Z - tau)``, and ``Q_Y = ceil(Q_Z - 1)``. Averaging the
estimates over many draws of ``U`` removes most of the noise that was added.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .._deferred import stats
from .._input_validation import offset_rule
from ..core._call_record import records_call
from ..core._term_names import INTERCEPT
from ..core._units import column_scales, unscale_matrix
from ..core.results import EconometricResults
from ..exceptions import DataInsufficient, MethodIncompatibility, NumericalInstability
from ._count_fit import CountSample, build_sample
from ._optim_helpers import se_from_vcov

__all__ = ["QCountResults", "qcount"]

#: floor of ``Z - tau`` before the logarithm (as in the published article)
_FLOOR = 1e-5


class QCountResults(EconometricResults):
    """Result of :func:`qcount`.

    Examples
    --------
    >>> import numpy as np, pandas as pd, statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> df = pd.DataFrame({"x": rng.normal(size=400)})
    >>> df["y"] = rng.poisson(np.exp(1.5 + 0.4 * df["x"]))
    >>> fit = sp.qcount("y ~ x", data=df, quantile=0.5, reps=40, seed=1)
    >>> type(fit).__name__
    'QCountResults'
    >>> median = fit.predict()
    >>> bool(np.all(median == np.round(median)))
    True
    """

    _qc_sample: CountSample
    _count_terms: Dict[str, Any]
    _margins_adapter: Callable[..., Any]

    def predict(
        self, data: Optional[pd.DataFrame] = None, what: str = "qy"
    ) -> np.ndarray:
        """Conditional quantiles on the estimation rows or on ``data``.

        Parameters
        ----------
        data : pd.DataFrame, optional
        what : {'qy', 'qz', 'xb'}, default 'qy'
            ``'qy'`` the quantile of the count, an integer; ``'qz'`` that of
            the jittered count, ``tau + exp(x'b)``; ``'xb'`` the index.

        Returns
        -------
        numpy.ndarray
        """
        if what not in ("qy", "qz", "xb"):
            raise MethodIncompatibility(
                f"predict: what={what!r} is not 'qy', 'qz' or 'xb'.",
                recovery_hint="Use what='qy' for the quantile of the count.",
            )
        from ..postestimation._ldv_count_reg import QCountModel

        model = QCountModel(self)
        if data is None:
            s = self._qc_sample
            idx = [s.eqs["mean"][0] @ self.params.to_numpy(), s.offset]
        else:
            idx = [
                D.build(data) @ model.theta[p]
                for D, p in zip(model.designs(data), model.eq_pos)
            ]
        return np.asarray(model.predict(model.theta, idx, model.parse(what))[:, 0])

    def mfx(self, alpha: Optional[float] = None) -> pd.DataFrame:
        """Marginal effects at the means of the regressors.

        Parameters
        ----------
        alpha : float, optional
            One minus the confidence level, default that of the fit.

        Returns
        -------
        pandas.DataFrame
            Effects on ``Q_Z`` (a derivative, or the change from 0 to 1 for
            a 0/1 column) with delta-method standard errors (``qcount_mfx``),
            and ``dqy``, the change of the count's quantile when the column
            rises by one unit from its mean, or from 0 to 1.
        """
        a = float(self.model_info["alpha"]) if alpha is None else float(alpha)
        zc = float(stats.norm.ppf(1 - a / 2))
        s = self._qc_sample
        X, cols = s.eqs["mean"]
        b = self.params.to_numpy()
        V = np.asarray(self.data_info["var_cov"])
        m = X.mean(axis=0)
        off = float(s.offset.mean())
        tau = float(self.model_info["quantile"])

        def qy(x: np.ndarray) -> float:
            return float(np.ceil(tau + np.exp(x @ b + off) - 1.0))

        rows = {}
        for j, name in enumerate(cols):
            if name == INTERCEPT:
                continue
            binary = bool(np.all(np.isin(X[:, j], (0.0, 1.0))))
            lo, hi = m.copy(), m.copy()
            if binary:
                lo[j], hi[j] = 0.0, 1.0
                g1, g0 = np.exp(hi @ b + off), np.exp(lo @ b + off)
                eff, grad = float(g1 - g0), g1 * hi - g0 * lo
            else:
                hi[j] += 1.0
                mu = float(np.exp(m @ b + off))
                eff, grad = float(mu * b[j]), mu * b[j] * m
                grad[j] += mu
            se = float(np.sqrt(max(grad @ V @ grad, 0.0)))
            rows[name] = {
                "dqz": eff,
                "std_error": se,
                "z": eff / se,
                "p_value": 2 * float(stats.norm.sf(abs(eff / se))),
                "ci_low": eff - zc * se,
                "ci_high": eff + zc * se,
                "dqy": qy(hi) - qy(lo),
                "mean": float(m[j]),
            }
        return pd.DataFrame(rows).T


def _draws(
    s: CountSample, tau: float, reps: int, rng: np.random.Generator
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(estimates, covariance, jitter sd of the estimates)``."""
    from .quantile import _qreg_fit

    X = s.eqs["mean"][0]
    s_x = column_scales(X)  # the condition-number check needs like units
    X = X / s_x
    y, n = s.y, s.y.size
    k = X.shape[1]
    est = np.empty((reps, k))
    V = np.zeros((k, k))
    used = 0

    def moment(c: np.ndarray) -> np.ndarray:
        return np.asarray(X.T @ (c[:, None] * X) / n)

    for r in range(reps):
        z = y + rng.random(n)
        g = _qreg_fit(np.log(np.maximum(z - tau, _FLOOR)) - s.offset, X, tau)
        est[r] = g
        mu = np.exp(X @ g + s.offset)
        q = mu + tau
        # the density of Z at its quantile is Pr(Y = floor(Q)), estimated by
        # the indicator that the observation falls in that unit interval
        fl = np.floor(q)
        D = moment(mu * ((z >= fl) & (z < fl + 1.0)))
        try:
            Di = np.linalg.inv(D)
        except np.linalg.LinAlgError:
            continue
        if np.linalg.cond(D) > 1e12:
            continue
        # variance of the score of one draw, and the part of it the draws
        # share: E[1(Z <= Q) | Y] = clip(Q - Y, 0, 1)
        own = moment(((z <= q) - tau) ** 2)
        shared = moment((tau - np.clip(q - y, 0.0, 1.0)) ** 2)
        V += Di @ (own / reps + (1.0 - 1.0 / reps) * shared) @ Di / n
        used += 1
    if used < max(1, reps // 2):
        raise NumericalInstability(
            "qcount: the density of the jittered count at this quantile is zero "
            f"in {reps - used} of {reps} draws; the covariance is not defined.",
            recovery_hint="Use a quantile closer to the centre, or fewer regressors.",
            diagnostics={"singular_draws": reps - used},
        )
    sd = est.std(axis=0, ddof=1) if reps > 1 else np.full(k, np.nan)
    return est / s_x, unscale_matrix(V / used, 1.0 / s_x), sd / s_x


@records_call("qcount")
@offset_rule("qcount", drop=False)
def qcount(
    formula: Optional[str] = None,
    data: Optional[pd.DataFrame] = None,
    y: Optional[str] = None,
    x: Optional[Sequence[str]] = None,
    quantile: float = 0.5,
    *,
    reps: int = 1000,
    seed: Optional[int] = 0,
    exposure: Optional[str] = None,
    offset: Optional[str] = None,
    alpha: float = 0.05,
) -> QCountResults:
    """Quantile regression for a count outcome (SSC ``qcount``).

    Estimates ``Q_Z(tau | x) = tau + exp(x'b)``, the ``tau``-quantile of the
    count plus uniform noise, averaging over ``reps`` draws of the noise. The
    quantile of the count itself is ``ceil(Q_Z - 1)`` (``predict()``).

    Parameters
    ----------
    formula : str, optional
        ``"y ~ x1 + x2"``.
    data : pd.DataFrame
    y : str, optional
        Outcome column, with ``x=``, in place of a formula.
    x : list of str, optional
        Regressors; a constant is added.
    quantile : float, default 0.5
        ``tau``, strictly between 0 and 1.
    reps : int, default 1000
        Number of jittered samples (``qcount``'s default).
    seed : int or None, default 0
        Seed of the jitter.
    exposure, offset : str, optional
        ``ln(exposure)`` / ``offset`` enters the index with coefficient 1.
    alpha : float, default 0.05

    Returns
    -------
    QCountResults
        ``params`` (mean over the draws), ``std_errors``; ``predict(data,
        what=)``, ``mfx()``; ``model_info['jitter_se']``, the simulation
        standard error of each coefficient, which ``reps`` controls.

    Notes
    -----
    The covariance is that of the averaged estimator,
    ``D^-1 [A / m + (1 - 1/m) B] D^-1 / n`` with ``A`` the variance of one
    draw's score and ``B`` the part all draws share, each averaged over the
    draws. It does not assume the quantile model holds at other quantiles.

    The slope of a zero-heavy count is badly determined at a ``tau`` below
    the share of zeros: the quantile is then 0 whatever ``x``.

    .. versionchanged:: 1.62.0
        Estimates no longer depend on the units of the covariates.

    Examples
    --------
    >>> import numpy as np, pandas as pd, statspai as sp
    >>> rng = np.random.default_rng(1)
    >>> df = pd.DataFrame({"x": rng.normal(size=600)})
    >>> df["y"] = rng.poisson(np.exp(1.5 + 0.4 * df["x"]))
    >>> fit = sp.qcount("y ~ x", data=df, quantile=0.75, reps=40)
    >>> bool(0.2 < fit.params["x"] < 0.6)
    True
    >>> list(fit.mfx().index)
    ['x']

    References
    ----------
    [@machado2005quantiles]
    """
    who = "qcount"
    tau = float(quantile)
    if not 0.0 < tau < 1.0:
        raise MethodIncompatibility(
            f"{who}: quantile={quantile!r} must lie strictly between 0 and 1.",
            recovery_hint="Use quantile=0.5 for the median.",
        )
    if int(reps) != reps or reps < 1:
        raise MethodIncompatibility(
            f"{who}: reps={reps!r} must be a positive integer.",
            recovery_hint="Use reps=1000.",
        )
    s = build_sample(who, data, formula, y, x, {}, exposure=exposure, offset=offset)
    X, names = s.eqs["mean"]
    n, k = X.shape
    if n <= k:
        raise DataInsufficient(
            f"{who}: {n} observations for {k} coefficients.",
            recovery_hint="Use fewer regressors or a larger sample.",
        )
    est, V, sd = _draws(s, tau, int(reps), np.random.default_rng(seed))
    b = est.mean(axis=0)
    fitted = tau + np.exp(X @ b + s.offset)
    info: Dict[str, Any] = {
        "model_type": f"Count quantile regression (tau = {tau:g})",
        "family": "quantile (jittered count)",
        "link": "log",
        "method": f"Average over {int(reps)} jittered samples",
        "quantile": tau,
        "reps": int(reps),
        "seed": seed,
        "jitter_se": pd.Series(sd / np.sqrt(reps), index=names),
        "share_zero": float(np.mean(s.y == 0)),
        "exposure": exposure,
        "offset": offset,
        "vce": "robust",
        "robust": "robust",
        "omitted": s.omitted,
        "alpha": alpha,
        "converged": True,
    }
    if formula is not None:
        info["formula"] = formula
    labels: List[str] = list(names)
    out = QCountResults(
        params=pd.Series(b, index=labels),
        std_errors=pd.Series(se_from_vcov(V), index=labels),
        model_info=info,
        data_info={
            "nobs": n,
            "df_model": k - 1,
            "df_resid": n - k,
            "dependent_var": s.dep_var,
            "fitted_values": np.ceil(fitted - 1.0),
            "residuals": s.y - np.ceil(fitted - 1.0),
            "y": s.y,
            "X": X,
            "var_cov": V,
            "var_names": labels,
            "n_params": k,
            "inference": "z",
            "sample_index": s.index,
        },
        diagnostics={"Quantile": tau, "Jittered samples": int(reps)},
    )
    out._qc_sample = s
    out._count_terms = {
        "eqs": {"mean": labels},
        "written": s.terms,
        "positions": [np.arange(k)],
        "index_names": ["mean"],
    }

    def adapter(predict: Optional[str] = None) -> Any:
        from ..postestimation._ldv_count_reg import QCountModel

        return QCountModel(out)

    out._margins_adapter = adapter
    return out
