"""Result object of the cost regressions: a model of ``E(y | x)`` whose
covariates enter through several equations.

:func:`statspai.gengam` and :func:`statspai.pglm` hand over a function of the
parameters and of a data frame; predictions on new rows, average marginal
effects and their delta-method standard errors follow from it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, ClassVar, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .._deferred import stats
from .._result_serialize import ResultProtocolMixin
from ..core._units import unit_scale
from ..exceptions import ColumnNotFound, MethodIncompatibility
from ._optim_helpers import se_from_vcov

#: ``mean_function(theta, frame, kind)``
MeanFunction = Callable[[np.ndarray, pd.DataFrame, str], np.ndarray]


def central_jacobian(
    f: Callable[[np.ndarray], np.ndarray],
    theta: np.ndarray,
    se: np.ndarray,
    step: float = 1e-3,
) -> np.ndarray:
    """Jacobian by central differences of steps ``h`` and ``h / 2``,
    extrapolated to error ``h**4``.

    ``h`` is relative to the parameter or, near zero, to 0.1; the standard
    errors ``se`` tell when the units of a covariate make 0.1 a wrong size.
    """
    cols = []
    for j in range(theta.size):
        floor = 0.1 * unit_scale(float(se[j]), 2.0**-10, 2.0**10)
        h = step * max(abs(float(theta[j])), floor)
        d = []
        for s in (h, 0.5 * h):
            up, dn = theta.copy(), theta.copy()
            up[j] += s
            dn[j] -= s
            d.append((np.atleast_1d(f(up)) - np.atleast_1d(f(dn))) / (2.0 * s))
        cols.append((4.0 * d[1] - d[0]) / 3.0)
    return np.column_stack(cols)


@dataclass
class MeanModelResult(ResultProtocolMixin):
    """Fit of a cost regression.

    Returned by :func:`statspai.gengam` and :func:`statspai.pglm`.

    Attributes
    ----------
    params, std_errors : pd.Series
        Coefficients of the index under the covariate names; the other
        parameters as ``"/lambda"``, ``"/theta1"``, ``"log(sigma):_cons"``,
        ``"kappa:_cons"``.
    vcov : pd.DataFrame
        Covariance matrix of ``params``.
    loglik : float or None
        Log likelihood of ``gengam``; ``None`` for estimating equations.
    n_obs : int
        Rows used.
    fitted : pd.Series
        Estimated mean of each row used.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> x = rng.normal(size=800)
    >>> df = pd.DataFrame({"x": x, "cost": rng.gamma(2, np.exp(1 + 0.3 * x) / 2)})
    >>> res = sp.gengam("cost ~ x", df)
    >>> type(res).__name__
    'MeanModelResult'
    >>> me = res.margins("x")
    >>> bool(me.loc[0, "std_error"] > 0)
    True
    """

    command: str
    formula: str
    params: pd.Series
    std_errors: pd.Series
    vcov: pd.DataFrame
    n_obs: int
    vce: str
    alpha: float
    converged: bool
    iterations: int
    fitted: pd.Series
    loglik: Optional[float] = None
    model_info: Dict[str, Any] = field(default_factory=dict)
    _mean: Optional[MeanFunction] = field(default=None, repr=False)
    _frame: Optional[pd.DataFrame] = field(default=None, repr=False)
    _weights: Optional[np.ndarray] = field(default=None, repr=False)
    _moves: Any = field(default=None, repr=False)
    _kinds: Tuple[str, ...] = ("mean",)

    _citation_keys: ClassVar[Tuple[str, ...]] = ()

    @property
    def method(self) -> str:
        return str(self.model_info.get("model_type", self.command))

    @property
    def se(self) -> pd.Series:
        return self.std_errors

    @property
    def aic(self) -> float:
        if self.loglik is None:
            return float("nan")
        return -2.0 * self.loglik + 2.0 * len(self.params)

    @property
    def bic(self) -> float:
        if self.loglik is None:
            return float("nan")
        return -2.0 * self.loglik + float(np.log(self.n_obs)) * len(self.params)

    @property
    def pvalues(self) -> pd.Series:
        return self.tidy().set_index("term")["p_value"]

    def tidy(self, conf_level: Optional[float] = None) -> pd.DataFrame:
        """One row per parameter with standard error, z, p-value, interval."""
        level = 1.0 - self.alpha if conf_level is None else float(conf_level)
        return _table(
            list(self.params.index),
            self.params.to_numpy(),
            self.std_errors.to_numpy(),
            level,
        )

    def summary(self) -> str:
        rule = "-" * 78
        head = f"  Observations : {self.n_obs}   Std. err.: {self.vce}"
        if self.loglik is not None:
            head += f"   Log likelihood : {self.loglik:.4f}"
        lines = [self.method, "=" * 78, head]
        for key in ("link", "variance"):
            if key in self.model_info:
                lines.append(f"  {key.capitalize()} : {self.model_info[key]}")
        t = self.tidy().set_index("term")
        t.index.name = None
        lines += [rule, t.to_string(float_format=lambda v: f"{v: .6g}", na_rep="")]
        lines.append(rule)
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.summary()

    def __repr__(self) -> str:
        return f"<MeanModelResult {self.command} '{self.formula}', n={self.n_obs}>"

    # ------------------------------------------------------------------
    def _need(self, who: str) -> Tuple[MeanFunction, pd.DataFrame]:
        if self._mean is None or self._frame is None:
            raise MethodIncompatibility(
                f"{self.command}.{who}: the fit holds no prediction data.",
                recovery_hint="Refit the model; a result read back from a file "
                "has only its estimates.",
            )
        return self._mean, self._frame

    def _kind(self, kind: str, who: str) -> str:
        key = {"mu": "mean", "response": "mean"}.get(str(kind).lower(), str(kind))
        if key not in self._kinds:
            raise MethodIncompatibility(
                f"{self.command}.{who}: choose one of {list(self._kinds)}; "
                f"got {kind!r}.",
                recovery_hint="'mean' is E(y | x).",
            )
        return key

    def predict(
        self,
        newdata: Optional[pd.DataFrame] = None,
        type: str = "mean",
        *,
        se: bool = False,
    ) -> Union[pd.Series, pd.DataFrame]:
        """Predictions on the estimation rows or on ``newdata``.

        Parameters
        ----------
        newdata : pd.DataFrame, optional
            New rows with the covariates of the formulas.
        type : str, default "mean"
            ``"mean"`` or ``"xb"``; :func:`statspai.gengam` also has
            ``"median"`` and ``"sigma"``, :func:`statspai.pglm`
            ``"variance"``.
        se : bool, default False
            Return a table with the delta-method standard error.
        """
        f, frame = self._need("predict")
        kind = self._kind(type, "predict")
        rows = frame if newdata is None else newdata
        theta = self.params.to_numpy(dtype=float)
        val = f(theta, rows, kind)
        if not se:
            return pd.Series(val, index=rows.index, name=kind)
        se_ = self.std_errors.to_numpy(dtype=float)
        J = central_jacobian(lambda t: f(t, rows, kind), theta, se_)
        var = np.einsum("ij,jk,ik->i", J, self.vcov.to_numpy(), J)
        return pd.DataFrame(
            {kind: val, "std_error": np.sqrt(np.maximum(var, 0.0))}, index=rows.index
        )

    def margins(
        self,
        dydx: Union[str, Sequence[str]] = "*",
        *,
        predict: str = "mean",
    ) -> pd.DataFrame:
        """Average marginal effects, with delta-method standard errors.

        The derivative is taken in every equation the covariate enters, so
        the effect of a variable on the scale of a generalized gamma counts.
        A factor gives the average change from its first level (the
        incremental effect by recycled predictions).

        Parameters
        ----------
        dydx : str or list of str, default "*"
            Covariates; ``"*"`` for all.
        predict : str, default "mean"
            The prediction whose derivative is averaged.
        """
        f, frame = self._need("margins")
        kind = self._kind(predict, "margins")
        covs, moves = self._moves
        names = (
            (covs if dydx in ("*", "all") else [dydx])
            if isinstance(dydx, str)
            else list(dydx)
        )
        lost = [v for v in names if v not in covs]
        if lost:
            raise ColumnNotFound(
                f"{self.command}.margins: {lost} are not covariates of the model.",
                recovery_hint=f"Use some of {covs}, or '*'.",
            )
        w = self._weights if self._weights is not None else np.ones(len(frame))
        w = w / w.sum()
        theta = self.params.to_numpy(dtype=float)
        theta_se = self.std_errors.to_numpy(dtype=float)
        labels: List[str] = []
        est: List[float] = []
        J = []
        for v in names:
            for label, up, dn, div in moves(v):

                def g(t: np.ndarray) -> np.ndarray:
                    return np.atleast_1d(w @ (f(t, up, kind) - f(t, dn, kind)) / div)

                labels.append(label)
                est.append(float(g(theta)[0]))
                J.append(central_jacobian(g, theta, theta_se)[0])
        D = np.array(J)
        ses = se_from_vcov(D @ self.vcov.to_numpy() @ D.T)
        return _table(labels, np.array(est), ses, 1.0 - self.alpha)


def _table(
    names: List[str], est: np.ndarray, se: np.ndarray, level: float
) -> pd.DataFrame:
    crit = float(stats.norm.ppf(0.5 + level / 2.0))
    free = se > 0
    with np.errstate(all="ignore"):
        z = np.where(free, est / np.where(free, se, 1.0), np.nan)
    return pd.DataFrame(
        {
            "term": names,
            "estimate": est,
            "std_error": se,
            "statistic": z,
            "p_value": 2.0 * stats.norm.sf(np.abs(z)),
            "conf_low": np.where(free, est - crit * se, np.nan),
            "conf_high": np.where(free, est + crit * se, np.nan),
        }
    )


def covariate_moves(
    texts: Sequence[str], frame: pd.DataFrame
) -> Tuple[List[str], Callable[[str], List[Tuple[str, Any, Any, float]]]]:
    """Covariates of the right-hand sides, and for each the pairs of frames
    whose difference is its effect."""
    from ._erm_build import _words
    from ._fmm_margins import _is_factor

    text = " + ".join(texts)
    covs = [c for c in dict.fromkeys(_words(text)) if c in frame.columns]

    def moves(name: str) -> List[Tuple[str, Any, Any, float]]:
        col = frame[name]
        if _is_factor(text, name, col):
            lev = sorted(col.dropna().unique())
            base = frame.assign(**{name: lev[0]})
            return [
                (f"{name}={v}", frame.assign(**{name: v}), base, 1.0) for v in lev[1:]
            ]
        x = col.astype(float)
        h = 1e-4 * max(float(x.std()), 1e-6 * max(float(x.abs().max()), 1.0))
        up, dn = frame.assign(**{name: x + h}), frame.assign(**{name: x - h})
        return [(name, up, dn, 2.0 * h)]

    return covs, moves
