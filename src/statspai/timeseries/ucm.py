"""Unobserved-components models (Stata ``ucm``), estimated by exact
maximum likelihood with an exact diffuse initialisation of the
nonstationary states. statsmodels' ``UnobservedComponents`` is the engine;
it is imported when the function runs."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats

from .._result_serialize import ResultProtocolMixin
from ..core._call_record import records_call
from ..exceptions import ConvergenceWarning, DataInsufficient, MethodIncompatibility

__all__ = ["ucm", "UCMResult"]

#: Stata ``model()`` names; statsmodels uses the same abbreviations
_MODELS: Dict[str, str] = {
    "ntrend": "no trend: irregular only",
    "dconstant": "deterministic constant",
    "llevel": "local level",
    "dtrend": "deterministic trend",
    "lldtrend": "local level with deterministic trend",
    "rwalk": "random walk",
    "rwdrift": "random walk with drift",
    "lltrend": "local linear trend",
    "strend": "smooth trend",
    "rtrend": "random trend",
}

_RENAME = {
    "sigma2.irregular": "sigma2.irregular",
    "sigma2.level": "sigma2.level",
    "sigma2.trend": "sigma2.slope",
    "sigma2.seasonal": "sigma2.seasonal",
}


@dataclass
class UCMResult(ResultProtocolMixin):
    """Fitted unobserved-components model from :func:`statspai.ucm`.

    Attributes
    ----------
    params : pandas.Series
        Variances ``sigma2.irregular``, ``sigma2.level``, ``sigma2.slope``,
        ``sigma2.seasonal`` (those the model has) and the regressors'
        coefficients by name. Stata labels the irregular
        variance ``var(depvar)``.
    se : pandas.Series
        Standard errors (missing for a variance estimated at zero, where
        Stata reports none either).
    vcov : pandas.DataFrame
    log_likelihood : float
    n : int
    model : str
    seasonal : int or None

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> y = np.cumsum(rng.normal(size=100)) + rng.normal(size=100)
    >>> res = sp.ucm(y, model="llevel")
    >>> list(res.params.index)
    ['sigma2.irregular', 'sigma2.level']
    """

    params: pd.Series
    se: pd.Series
    vcov: pd.DataFrame
    log_likelihood: float
    n: int
    model: str
    seasonal: Optional[int]
    exog_names: Tuple[str, ...] = ()
    model_info: Dict[str, Any] = field(default_factory=dict)
    _res: Any = field(default=None, repr=False)
    _index: Optional[pd.Index] = field(default=None, repr=False)

    @property
    def aic(self) -> float:
        """``-2 ll + 2 k`` (statsmodels also counts the diffuse states)."""
        return float(self._res.aic)

    @property
    def bic(self) -> float:
        """``-2 ll + k log n``."""
        return float(self._res.bic)

    @property
    def pvalues(self) -> pd.Series:
        """Two-sided normal p-values (variances: test against zero is one
        sided, as Stata notes)."""
        z = (self.params / self.se).to_numpy(dtype=float)
        return pd.Series(2.0 * stats.norm.sf(np.abs(z)), index=self.params.index)

    def components(self, smoothed: bool = True) -> pd.DataFrame:
        """Estimated components: ``level``, ``slope``, ``seasonal`` (those
        in the model).

        Parameters
        ----------
        smoothed : bool, default True
            Smoothed estimates (all data; Stata ``predict, smethod(smooth)``)
            or filtered ones (data up to each period; ``smethod(filter)``).

        Returns
        -------
        pandas.DataFrame
        """
        kind = "smoothed" if smoothed else "filtered"
        out: Dict[str, np.ndarray] = {}
        for name, attr in (
            ("level", "level"),
            ("slope", "trend"),
            ("seasonal", "seasonal"),
        ):
            comp = getattr(self._res, attr, None)
            if comp is not None:
                out[name] = np.asarray(comp[kind], dtype=float)
        frame = pd.DataFrame(out)
        if self._index is not None:
            frame.index = self._index
        return frame

    def predict(self, dynamic: Optional[int] = None) -> pd.DataFrame:
        """In-sample predictions of the series and their standard errors
        (Stata ``predict, xb`` and ``rmse()``).

        Parameters
        ----------
        dynamic : int, optional
            0-based position from which the predictions use the data before
            it only (Stata ``predict, dynamic()``).

        Returns
        -------
        pandas.DataFrame
            ``prediction`` and ``rmse``.
        """
        n = self.n
        kw: Dict[str, Any] = {"start": 0, "end": n - 1}
        if dynamic is not None:
            if isinstance(dynamic, bool) or int(dynamic) != dynamic:
                raise MethodIncompatibility(
                    f"UCMResult.predict: dynamic={dynamic!r} is not an integer "
                    "position.",
                    recovery_hint="Pass the 0-based position of the first "
                    "dynamic prediction.",
                )
            if not 0 < int(dynamic) < n:
                raise MethodIncompatibility(
                    f"UCMResult.predict: dynamic={dynamic!r} is outside 1 .. {n - 1}.",
                    recovery_hint="Forecasts beyond the sample are forecast(h).",
                )
            kw["dynamic"] = int(dynamic)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pr = self._res.get_prediction(**kw)
        frame = pd.DataFrame(
            {
                "prediction": np.asarray(pr.predicted_mean, dtype=float),
                "rmse": np.sqrt(np.asarray(pr.var_pred_mean, dtype=float)),
            }
        )
        if self._index is not None:
            frame.index = self._index
        return frame

    def forecast(
        self, horizon: int = 10, alpha: float = 0.05, exog: Optional[Any] = None
    ) -> pd.DataFrame:
        """Forecasts with normal prediction intervals.

        Parameters
        ----------
        horizon : int, default 10
        alpha : float, default 0.05
        exog : array-like, optional
            Future regressor values (one row per period) for a model with
            regressors.

        Returns
        -------
        pandas.DataFrame
            ``forecast``, ``se``, ``lower``, ``upper``.
        """
        h = int(horizon)
        if h < 1:
            raise MethodIncompatibility(
                f"UCMResult.forecast: horizon must be at least 1, got {horizon!r}.",
                recovery_hint="Pass a positive number of periods.",
            )
        k = len(self.exog_names)
        x_f = None
        if k:
            if exog is None:
                raise MethodIncompatibility(
                    "UCMResult.forecast: the model has regressors; pass their "
                    "future values in exog=.",
                    recovery_hint="One row per forecast period.",
                )
            x_f = np.asarray(exog, dtype=float).reshape(h, k)
        elif exog is not None:
            raise MethodIncompatibility(
                "UCMResult.forecast: exog was given but the model has no regressors.",
                recovery_hint="Drop exog=.",
            )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fc = self._res.get_forecast(steps=h, exog=x_f)
        pred = np.asarray(fc.predicted_mean, dtype=float)
        se = np.sqrt(np.asarray(fc.var_pred_mean, dtype=float))
        z = float(stats.norm.ppf(1.0 - alpha / 2.0))
        return pd.DataFrame(
            {
                "forecast": pred,
                "se": se,
                "lower": pred - z * se,
                "upper": pred + z * se,
            },
            index=pd.RangeIndex(self.n, self.n + h),
        )

    def summary(self) -> str:
        """Plain-text table."""
        lines = [
            f"Unobserved-components model: {_MODELS[self.model]}"
            + (f", seasonal({self.seasonal})" if self.seasonal else ""),
            f"  observations     {self.n}",
            f"  log-likelihood   {self.log_likelihood:.6f}",
            "",
            f"  {'':<18s} {'coef':>12s} {'std err':>12s}",
        ]
        for nm, val in self.params.items():
            lines.append(f"  {nm:<18s} {val:>12.6g} {self.se[nm]:>12.6g}")
        return "\n".join(lines)

    def __repr__(self) -> str:
        return self.summary()


@records_call("ucm")
def ucm(
    y: Any,
    model: str = "rwalk",
    seasonal: Optional[int] = None,
    exog: Optional[Any] = None,
    data: Optional[pd.DataFrame] = None,
    vce: str = "oim",
) -> UCMResult:
    """Unobserved-components model, Stata's ``ucm``.

    The series is the sum of a trend (``model``), an optional stochastic
    seasonal in dummy-variable form, regressors and an irregular term; all
    variances are estimated by exact maximum likelihood, the nonstationary
    states started from an exact diffuse prior (as Stata does).

    Parameters
    ----------
    y : array-like, pandas.Series or str
        The series (a column name with ``data=``), in time order.
    model : str, default 'rwalk'
        Trend, by Stata's ``model()`` names: ``'ntrend'`` (irregular only),
        ``'dconstant'``, ``'llevel'``, ``'dtrend'``, ``'lldtrend'``,
        ``'rwalk'``, ``'rwdrift'``, ``'lltrend'``, ``'strend'``,
        ``'rtrend'``. ``'rwalk'`` (Stata's default) has no irregular term.
    seasonal : int, optional
        Period of a stochastic seasonal component (Stata
        ``seasonal(#)``).
    exog : array-like, DataFrame or list of str, optional
        Regressors (column names with ``data=``).
    data : pandas.DataFrame, optional
    vce : {'oim', 'opg'}, default 'oim'
        ``'oim'``: inverse of the numerical Hessian of the log-likelihood
        (Stata's default); ``'opg'``: outer product of the scores.

    Returns
    -------
    UCMResult
        ``params``, ``se``, ``log_likelihood``, ``components()``,
        ``predict(dynamic=)``, ``forecast()``.

    Notes
    -----
    statsmodels' ``UnobservedComponents`` (with ``use_exact_diffuse=True``)
    is the engine. Several optimisers are run in turn, because variances
    near zero make the likelihood flat. A variance estimated at zero has no
    standard error; the function warns and records it in
    ``model_info['boundary']``.

    Stata's stochastic cycles (``cycle()``) are not offered: statsmodels'
    damped cycle does not give Stata's likelihood at Stata's estimates.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> rng = np.random.default_rng(3)
    >>> n = 120
    >>> level = np.cumsum(0.3 * rng.normal(size=n))
    >>> season = np.tile([1.0, -0.5, -1.5, 1.0], n // 4)
    >>> y = 10 + level + season + 0.3 * rng.normal(size=n)
    >>> res = sp.ucm(y, model="llevel", seasonal=4)
    >>> res.components().columns.tolist()
    ['level', 'seasonal']
    >>> res.forecast(4).shape
    (4, 4)
    """
    from statsmodels.tsa.statespace.structural import UnobservedComponents

    from .spectral import _series

    mdl = str(model).lower()
    if mdl not in _MODELS:
        raise MethodIncompatibility(
            f"sp.ucm: model={model!r} is not one of {sorted(_MODELS)}.",
            recovery_hint="Stata's model() names: 'llevel' local level, "
            "'lltrend' local linear trend, 'strend' smooth trend, ...",
        )
    if vce not in ("oim", "opg"):
        raise MethodIncompatibility(
            f"sp.ucm: vce={vce!r} is not 'oim' or 'opg'.",
            recovery_hint="'oim' is Stata's default.",
        )
    if seasonal is not None and (
        isinstance(seasonal, bool) or int(seasonal) != seasonal or int(seasonal) < 2
    ):
        raise MethodIncompatibility(
            f"sp.ucm: seasonal={seasonal!r} must be an integer period of at least 2.",
            recovery_hint="4 for quarterly, 12 for monthly data.",
        )
    index: Optional[pd.Index] = None
    names: Tuple[str, ...] = ()
    if data is not None:
        if not isinstance(y, str):
            raise MethodIncompatibility(
                "sp.ucm: with data=, y must name a column.",
                recovery_hint="sp.ucm('y', data=df).",
            )
        x = _series(data, y, "ucm")
        if x.size != len(data):
            raise MethodIncompatibility(
                f"sp.ucm: column {y!r} has missing values at the ends; drop "
                "those rows so that the regressors line up.",
                recovery_hint="Pass data.dropna(subset=[y]).",
            )
        index = data.index
        if exog is not None:
            cols = [exog] if isinstance(exog, str) else list(exog)
            missing = [c for c in cols if c not in data.columns]
            if missing:
                raise MethodIncompatibility(
                    f"sp.ucm: exog columns {missing} are not in data.",
                    recovery_hint="Check the column names.",
                )
            names = tuple(str(c) for c in cols)
            exog = data[cols].to_numpy(dtype=float)
    else:
        if isinstance(y, str):
            raise MethodIncompatibility(
                f"sp.ucm: y={y!r} names a column; pass data= as well.",
                recovery_hint=f"sp.ucm({y!r}, data=df).",
            )
        if isinstance(y, pd.Series):
            index = y.index
        x = _series(y, None, "ucm")
        if index is not None and len(index) != x.size:
            index = None
        if exog is not None:
            if isinstance(exog, pd.DataFrame):
                names = tuple(str(c) for c in exog.columns)
            elif isinstance(exog, pd.Series):
                names = (str(exog.name or "x1"),)
            exog = np.asarray(exog, dtype=float)
            if exog.ndim == 1:
                exog = exog.reshape(-1, 1)
            if not names:
                names = tuple(f"x{i + 1}" for i in range(exog.shape[1]))
    X: Optional[np.ndarray] = None
    if exog is not None:
        X = np.asarray(exog, dtype=float)
        if X.shape[0] != x.size or not np.isfinite(X).all():
            raise MethodIncompatibility(
                "sp.ucm: exog must have one complete row per observation.",
                recovery_hint="Align the regressors with the series and fill gaps.",
            )
    n = x.size
    if n < 10 or (seasonal and n < 2 * int(seasonal) + 2):
        raise DataInsufficient(
            f"sp.ucm: {n} observations are too few for this model.",
            recovery_hint="Use a longer series or a simpler model.",
        )
    if isinstance(index, pd.RangeIndex) and index.start == 0 and index.step == 1:
        index = None
    kwargs: Dict[str, Any] = {"level": mdl, "use_exact_diffuse": True}
    if seasonal:
        kwargs["seasonal"] = int(seasonal)
    mod = UnobservedComponents(x, exog=X, **kwargs)
    cov_type = "approx" if vce == "oim" else "opg"
    best: Any = None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        start = None
        for meth, it in (("lbfgs", 2000), ("nm", 5000), ("bfgs", 2000)):
            try:
                res = mod.fit(
                    start, disp=False, method=meth, maxiter=it, cov_type=cov_type
                )
            except (ValueError, np.linalg.LinAlgError):
                continue
            if best is None or res.llf > best.llf - 1e-10:
                best = res
                start = res.params
    if best is None or not np.isfinite(best.llf):
        raise MethodIncompatibility(
            "sp.ucm: the likelihood could not be maximised.",
            recovery_hint="Try a simpler trend model.",
        )
    raw_names: List[str] = list(mod.param_names)
    new_names: List[str] = []
    for nm in raw_names:
        if nm.startswith("beta."):
            j = len(new_names) - sum(not s.startswith("beta.") for s in raw_names)
            new_names.append(names[j] if names else nm[5:])
        else:
            new_names.append(_RENAME.get(nm, nm))
    params = pd.Series(np.asarray(best.params, dtype=float), index=new_names)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cov = np.asarray(best.cov_params(), dtype=float)
    diag = np.diag(cov)
    boundary = [
        nm
        for nm, v in params.items()
        if nm.startswith("sigma2.") and v <= 1e-8 * max(float(np.var(x)), 1e-300)
    ]
    se_vals = np.sqrt(np.where(diag > 0.0, diag, np.nan))
    se = pd.Series(se_vals, index=new_names)
    for nm in boundary:
        se[nm] = np.nan
    if boundary:
        warnings.warn(
            f"sp.ucm: {', '.join(boundary)} estimated at zero (the boundary); "
            "no standard error is reported for it. The component may be "
            "deterministic: a simpler model fits as well.",
            ConvergenceWarning,
            stacklevel=2,
        )
    elif np.isnan(se_vals).any():
        warnings.warn(
            "sp.ucm: the information matrix is not positive definite at the "
            "estimates; some standard errors are missing.",
            ConvergenceWarning,
            stacklevel=2,
        )
    return UCMResult(
        params=params,
        se=se,
        vcov=pd.DataFrame(cov, index=new_names, columns=new_names),
        log_likelihood=float(best.llf),
        n=int(n),
        model=mdl,
        seasonal=int(seasonal) if seasonal else None,
        exog_names=names,
        model_info={"boundary": boundary, "vce": vce},
        _res=best,
        _index=index,
    )
