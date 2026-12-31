"""Result object shared by the estimators built on :mod:`._latent_ml`."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, ClassVar, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .._deferred import stats
from .._result_serialize import ResultProtocolMixin
from ..exceptions import ConvergenceWarning, MethodIncompatibility
from ._latent_ml import LatentFit, LatentModel


def ancillary_interval(
    name: str, b: float, s: float, crit: float
) -> Tuple[float, float, bool]:
    """Interval on the scale Stata uses, and whether a z test against zero
    is meaningful: variances on the log scale, correlations on Fisher's z,
    cutpoints and log parameters untransformed."""
    if name.startswith("/var("):
        half = crit * s / b if b > 0 else np.nan
        return float(b * np.exp(-half)), float(b * np.exp(half)), False
    if name.startswith("/corr("):
        half = crit * s / (1.0 - b * b)
        z = np.arctanh(b)
        return float(np.tanh(z - half)), float(np.tanh(z + half)), True
    return b - crit * s, b + crit * s, name.startswith(("/cov(", "/lambda["))


def warn_boundary(who: str, names: Any, est: np.ndarray, scale: float) -> None:
    """Warn when an error or latent variance has gone to zero."""
    for name, b in zip(names, est):
        if str(name).startswith("/var(") and 0.0 < float(b) < 1e-5 * scale:
            warnings.warn(
                f"sp.{who}: {name} = {float(b):.3g} is at the edge of its range; "
                "the standard errors do not apply there.",
                ConvergenceWarning,
                stacklevel=3,
            )


@dataclass
class LatentResult(ResultProtocolMixin):
    """Fit of a model with Gaussian latent variables.

    Returned by :func:`statspai.gsem`, :func:`statspai.xtheckman` and
    :func:`statspai.mtreatreg`.

    Attributes
    ----------
    params, std_errors : pd.Series
        Coefficients as ``"y:x"``; ancillary parameters as ``"/var(e.y)"``,
        ``"/var(L)"``, ``"/corr(a,b)"``, ``"/cov(a,b)"``, ``"/y:cut1"``.
    vcov : pd.DataFrame
        Covariance matrix of ``params``. Fixed parameters have zero rows.
    loglik, aic, bic : float
        Log likelihood and information criteria.
    n_obs, n_groups : int
        Rows used, and clusters of rows that share the latent variables.
    equations : list of str
        Names of the responses.
    latent : pd.DataFrame
        Posterior mean of each latent variable (or random effect) per
        cluster, and its posterior standard deviation (``"<name>_sd"``):
        empirical Bayes predictions.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> x, u = rng.normal(size=(2, 800))
    >>> y = rng.poisson(np.exp(0.2 + 0.5 * x + 0.6 * u))
    >>> df = pd.DataFrame({"y": y, "x": x})
    >>> res = sp.gsem("y ~ x + L", df, family="poisson", latent="L")
    >>> type(res).__name__, res.equations
    ('LatentResult', ['y'])
    >>> bool(abs(res.params["/var(L)"] - 0.36) < 0.15)
    True
    """

    command: str
    params: pd.Series
    std_errors: pd.Series
    vcov: pd.DataFrame
    loglik: float
    n_obs: int
    n_groups: int
    equations: List[str]
    vce: str
    alpha: float
    converged: bool
    iterations: int
    n_free: int
    latent: pd.DataFrame
    model_info: Dict[str, Any] = field(default_factory=dict)
    _post: Any = field(default=None, repr=False)

    _citation_keys: ClassVar[Tuple[str, ...]] = ()

    @property
    def method(self) -> str:
        return str(self.model_info.get("model_type", self.command))

    @property
    def se(self) -> pd.Series:
        return self.std_errors

    @property
    def aic(self) -> float:
        return -2.0 * self.loglik + 2.0 * self.n_free

    @property
    def bic(self) -> float:
        return -2.0 * self.loglik + float(np.log(self.n_obs)) * self.n_free

    @property
    def pvalues(self) -> pd.Series:
        return self.tidy().set_index("name")["p_value"]

    def tidy(self, conf_level: Optional[float] = None) -> pd.DataFrame:
        """One row per parameter: ``equation``, ``term``, estimate, standard
        error, z, p-value and interval. Variance intervals are on the log
        scale, correlation intervals on Fisher's z scale."""
        level = 1.0 - self.alpha if conf_level is None else float(conf_level)
        crit = float(stats.norm.ppf(0.5 + level / 2.0))
        rows = []
        for name in self.params.index:
            b, s = float(self.params[name]), float(self.std_errors[name])
            if name.startswith("/"):
                lo, hi, test = ancillary_interval(name, b, s, crit)
                eq, _, term = name[1:].rpartition(":")
            else:
                lo, hi, test = b - crit * s, b + crit * s, True
                eq, term = name.split(":", 1)
            z = b / s if s > 0 and test else np.nan
            p = float(2.0 * stats.norm.sf(abs(z))) if np.isfinite(z) else np.nan
            if s == 0:  # a constrained parameter
                lo = hi = np.nan
            rows.append(
                {
                    "name": name,
                    "equation": eq,
                    "term": term,
                    "estimate": b,
                    "std_error": s,
                    "statistic": z,
                    "p_value": p,
                    "conf_low": lo,
                    "conf_high": hi,
                }
            )
        return pd.DataFrame(rows)

    def summary(self) -> str:
        rule = "-" * 78
        lines = [
            self.method,
            "=" * 78,
            f"  Observations : {self.n_obs}"
            + (f"   Groups : {self.n_groups}" if self.n_groups != self.n_obs else ""),
            f"  Log likelihood : {self.loglik:.4f}   Std. err.: {self.vce}   "
            f"Integration points : {self.model_info.get('intpoints')}",
        ]
        t = self.tidy()
        for eq in dict.fromkeys(t["equation"]):
            block = t[t["equation"] == eq].set_index("term")[
                ["estimate", "std_error", "statistic", "p_value"]
                + ["conf_low", "conf_high"]
            ]
            block.index.name = None
            lines += [rule, f"  {eq or 'Ancillary parameters'}", rule]
            lines.append(block.to_string(float_format=lambda v: f"{v: .6g}", na_rep=""))
        lines.append(rule)
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.summary()

    def __repr__(self) -> str:
        return (
            f"<LatentResult {self.command}, equations={self.equations}, "
            f"n={self.n_obs}, ll={self.loglik:.4f}>"
        )

    def predict(self, type: str = "mu", equation: Optional[str] = None) -> pd.DataFrame:
        """Predictions for the estimation rows.

        Parameters
        ----------
        type : str, default "mu"
            ``"xb"``: linear index of each response without the latent
            variables. Others depend on the estimator: :func:`statspai.gsem`
            has ``"mu"`` (mean at the empirical Bayes means of the latent
            variables, Stata's default), ``"fixedonly"`` (at zero) and
            ``"marginal"`` (latent variables integrated out);
            :func:`statspai.xtheckman` has ``"mu"`` (the mean of the outcome
            whether or not selected), ``"pselect"`` and ``"ycond"`` (mean
            among the selected); :func:`statspai.mtreatreg` has ``"mu"``,
            ``"po"`` (potential outcome means) and ``"pr"``.
        equation : str, optional
            Keep one response.
        """
        if self._post is None:
            raise MethodIncompatibility(
                f"{self.command}.predict: the fit holds no prediction data.",
                recovery_hint="Refit the model; a result read back from a file "
                "has only its estimates.",
            )
        out = self._post(str(type).lower())
        if equation is None:
            return out
        keep = [
            c for c in out.columns if (c[0] if isinstance(c, tuple) else c) == equation
        ]
        if not keep:
            raise MethodIncompatibility(
                f"{self.command}.predict: {equation!r} is not a response.",
                recovery_hint=f"Use one of {self.equations}.",
            )
        return out[keep]

    def margins(
        self,
        dydx: Union[str, Sequence[str]],
        *,
        predict: str = "marginal",
        equation: Optional[str] = None,
    ) -> pd.DataFrame:
        """Average marginal effects on the mean of each response (or on the
        probability of each category), with delta-method standard errors.
        Available after :func:`statspai.gsem`.

        Parameters
        ----------
        dydx : str or list of str
            Covariates, ``"*"`` for all. A factor gives discrete changes
            from its first level.
        predict : {"marginal", "fixedonly"}, default "marginal"
            Latent variables integrated out, or held at their means (Stata
            ``predict(mu marginal)`` and ``predict(mu fixedonly)``).
        equation : str, optional
            Keep one response.
        """
        if not hasattr(self._post, "margins"):
            raise MethodIncompatibility(
                f"{self.command}.margins: not available for this model.",
                recovery_hint="In a linear outcome equation the effects are the "
                "coefficients.",
            )
        out: pd.DataFrame = self._post.margins(dydx, str(predict).lower(), equation)
        return out


def effects_table(
    model: LatentModel, fit: LatentFit, names: List[str], mix: np.ndarray, index: Any
) -> pd.DataFrame:
    """Posterior means and standard deviations of the latent variables
    ``xi = mix u`` from those of the standard normal ``u``."""
    mean = fit.centre @ mix.T
    half = np.einsum("ij,cjk->cik", mix, fit.chol)
    sd = np.sqrt(np.einsum("cik,cik->ci", half, half))
    cols = {}
    for j, nm in enumerate(names):
        cols[nm] = mean[:, j]
        cols[f"{nm}_sd"] = sd[:, j]
    return pd.DataFrame(cols, index=index)
