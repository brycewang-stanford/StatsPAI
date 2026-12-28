"""Multivariate GARCH models: :func:`mgarch`.

The likelihood recursions are in ``_mgarch_core`` / ``_mgarch_models``, the
two-step estimators in ``_mgarch_twostep``, component models in
``_mgarch_factor``, forecasts in ``_mgarch_forecast`` and the result class
in ``_mgarch_results``.
"""

from __future__ import annotations

from typing import Any, Literal, Optional, Sequence

import numpy as np
import pandas as pd

from ..core._call_record import records_call
from ..exceptions import MethodIncompatibility
from . import _mgarch_build as _mb
from . import _mgarch_input as _mi
from ._mgarch_results import MGARCHResult
from ._mgarch_tools import CommonVolatilityResult, common_volatility, mgarch_diag

__all__ = [
    "mgarch",
    "MGARCHResult",
    "mgarch_diag",
    "common_volatility",
    "CommonVolatilityResult",
]

_CORR = ("ccc", "dcc", "vcc")


@records_call("mgarch")
def mgarch(
    data: Any,
    y: Optional[Sequence[str]] = None,
    *,
    model: Literal[
        "dcc", "ccc", "vcc", "dvech", "bekk", "ewma", "cholesky", "gogarch", "copula"
    ] = "dcc",
    p: int = 1,
    q: int = 1,
    mean: Any = True,
    exog: Any = None,
    variance_exog: Any = None,
    dist: Literal["normal", "t", "skewt"] = "normal",
    estimation: Optional[Literal["ml", "two_step"]] = None,
    variance_model: Literal[
        "garch", "gjr", "egarch", "aparch", "tgarch", "ngarch"
    ] = "garch",
    structure: Literal["full", "diagonal", "scalar"] = "full",
    targeting: bool = False,
    copula: Literal["t", "normal", "angles"] = "t",
    rotation: Any = "ica",
    lam: Optional[float] = None,
    window: Optional[int] = None,
    presample: Literal["stata", "rugarch"] = "stata",
    constraints: Literal["stationary", "positive_variance"] = "stationary",
    vce: Optional[Literal["oim", "opg", "robust"]] = None,
    ssc: Optional[str] = None,
    seed: Optional[int] = None,
) -> MGARCHResult:
    """Fit a multivariate GARCH model: time-varying covariance matrices
    ``H_t`` of K return series, ``y_t = mu + e_t``, ``e_t = H_t^{1/2}
    xi_t``.

    Parameters
    ----------
    data : DataFrame or array, T x K
        The series in time order. Incomplete rows at either end are
        dropped; a gap inside the sample is an error.
    y : list of str, optional
        Columns of ``data`` (default: every numeric column).
    model : str, default 'dcc'
        * ``'ccc'``: univariate GARCH variances and a constant correlation
          matrix (Bollerslev; Stata ``mgarch ccc``).
        * ``'dcc'``: Engle's dynamic conditional correlations, ``Q_t = (1 -
          a - b) Q + a z_{t-1} z_{t-1}' + b Q_{t-1}`` rescaled to a
          correlation matrix (Stata ``mgarch dcc``; rmgarch ``dccfit``).
        * ``'vcc'``: Tse and Tsui's varying correlations, ``R_t = (1 - a -
          b) R + a Psi_{t-1} + b R_{t-1}`` with ``Psi`` the correlation of
          the last ``window`` standardised residuals (Stata ``mgarch
          vcc``).
        * ``'dvech'``: diagonal VECH, every element of ``H_t`` has its own
          GARCH equation (Stata ``mgarch dvech``). Positive definiteness is
          checked at the sample dates only.
        * ``'bekk'``: ``H_t = C C' + A' e_{t-1} e_{t-1}' A + B' H_{t-1} B``
          (Engle and Kroner), positive definite by construction. ``A[i,j]``
          is the effect of a shock to series i on series j.
        * ``'ewma'``: ``H_t = (1 - lam) e_{t-1} e_{t-1}' + lam H_{t-1}``
          (RiskMetrics); ``lam`` given or estimated.
        * ``'cholesky'``: Tsay's Cholesky volatility: each series is
          regressed on the earlier ones with recursively updated, smoothed
          coefficients, and the orthogonal residuals get univariate GARCH
          variances. Depends on the order of the series.
        * ``'gogarch'``: generalised orthogonal GARCH (van der Weide), a
          fixed linear map of K uncorrelated factors with univariate
          GARCH variances.
        * ``'copula'``: univariate GARCH margins joined by a copula whose
          correlations follow the DCC recursion, or Tsay's angles.
    p, q : int, default 1
        Lags of the variance and of the squared shocks, as in
        :func:`garch`, in every equation. The correlation recursions have
        one lag each.
    mean : bool, default True
        Estimate a constant in every mean equation. ``'ewma'``,
        ``'cholesky'`` and ``'gogarch'`` subtract the sample means.
    exog : str, list, array, DataFrame or dict, optional
        Regressors of the mean equations (Stata ``(y1 = x1) (y2 = x2)``):
        the same for every series, or a dict from series to its own. A VAR
        mean is fitted by passing the residuals of ``sp.var`` with
        ``mean=False``. Models ``'ccc'``, ``'dcc'``, ``'vcc'``,
        ``'dvech'``, ``'bekk'`` and ``'copula'``.
    variance_exog : str, list, array, DataFrame or dict, optional
        Regressors of the variances, multiplicative as in Stata's
        ``het()``: the constant of the variance equation becomes
        ``exp(ln_omega + x_t' g)``. ``'ccc'``, ``'dcc'`` and ``'vcc'`` by
        ``estimation='ml'``.
    dist : {'normal', 't', 'skewt'}, default 'normal'
        Distribution of the standardised vector: normal, or multivariate t
        scaled to unit variance with ``nu`` estimated. For ``'copula'`` it
        is the distribution of the margins (``'skewt'`` only there). With
        ``estimation='two_step'`` and ``'t'`` the univariate models are
        still Gaussian quasi-maximum likelihood.
    estimation : {'ml', 'two_step'}, optional
        ``'ccc'``, ``'dcc'``, ``'vcc'``: joint maximum likelihood (default,
        Stata) or Engle's two steps (rmgarch): univariate models first,
        then the correlation parameters given their standardised residuals,
        with the correlation target at its sample value. Two steps are far
        cheaper for many series. The other models have one estimator.
    variance_model : str, default 'garch'
        Univariate variance equation of ``estimation='two_step'`` and
        ``'copula'``, as ``model=`` of :func:`garch`.
    structure : {'full', 'diagonal', 'scalar'}, default 'full'
        Shape of ``A`` and ``B`` in ``'bekk'``.
    targeting : bool, default False
        ``'bekk'`` and ``'dvech'``: fix the constant so that the long-run
        covariance is the sample covariance of the residuals.
    copula : {'t', 'normal', 'angles'}, default 't'
        ``'t'`` and ``'normal'``: the residuals go through the distribution
        function of their margin (rmgarch ``cgarchfit``, parametric
        transformation). ``'angles'``: Tsay's t copula (``MTS::mtCopula``).
    rotation : {'ica', 'ml'} or K x K array, default 'ica'
        ``'gogarch'``: how the orthogonal matrix ``U`` in ``e_t = S^{1/2} U
        f_t`` is found (``S^{1/2}`` the symmetric root of the residual
        covariance): independent component analysis, maximum likelihood
        over the rotation angles (van der Weide), or given.
    lam : float, optional
        Decay: the ``'ewma'`` parameter (default: estimated; RiskMetrics
        uses 0.94 for daily data), and the smoothing of the ``'cholesky'``
        coefficients (default 0.96).
    window : int, optional
        ``'vcc'`` and ``copula='angles'``: dates in the local correlation
        (default K + 1, and the larger of K + 1 and K (K - 1) / 2 + 1
        for the angles). ``'cholesky'``: dates used
        only to start the recursive regressions (default 36).
    presample : {'stata', 'rugarch'}, default 'stata'
        Start of the recursions. ``'stata'``: values before the sample equal
        the average cross product of the residuals. ``'rugarch'``: the
        first variances are that average and the correlation recursion
        starts at its target. Use ``'rugarch'`` with
        ``estimation='two_step'`` to reproduce rmgarch.
    constraints : {'stationary', 'positive_variance'}, default 'stationary'
        ``'stationary'``: non-negative ARCH and GARCH coefficients and a
        covariance-stationary process. ``'positive_variance'``: only
        positive definite matrices at the sample dates.
    vce : {'oim', 'opg', 'robust'}, optional
        ``'oim'`` (default of the one-step models): inverse observed
        information. ``'opg'``: outer product of the scores. ``'robust'``:
        sandwich; with two steps (default there) it stacks the equations of
        both steps and of the correlation target, so that the first-step
        uncertainty is carried over.
    ssc : {None, 'stata'}, optional
        ``'stata'`` multiplies the robust covariance by ``T / (T - 1)``.
    seed : int, optional
        Start of the independent component analysis.

    Returns
    -------
    MGARCHResult
        ``params``, ``std_errors``, ``vcov``, ``covariances`` (T x K x K),
        ``correlations``, ``correlation_path()``, ``forecast()``,
        ``portfolio_volatility()``, ``value_at_risk()``,
        ``volatility_irf()``, ``diagnostic_tests()``, ``summary()``.

    Notes
    -----
    **Agreement with Stata.** With the defaults the log likelihood is the
    one ``mgarch ccc | dcc | vcc | dvech`` reports, including the start of
    the correlation recursions, which Stata's manual does not state
    (recovered from its likelihood at fixed parameters). Stata names the
    DCC / VCC parameters ``lambda1`` (``a``) and ``lambda2`` (``b``), and
    ``predict`` after ``mgarch dcc`` / ``vcc`` uses other starting values
    than the likelihood, so its variances differ from ``covariances`` in
    the first dates.

    **Two steps.** The correlation target is the covariance matrix of the
    standardised residuals (rmgarch). The standard errors that rmgarch
    prints come from a coarse numerical Hessian and differ by several per
    cent from the ones here.

    **GO-GARCH, Cholesky, angles.** Standard errors of the second step take
    the sample means, the rotation (unless ``rotation='ml'``) and the
    recursive coefficients as known, as the R packages do.

    **Log likelihood** of the copula model is the sum of the margins' and
    the copula's. ``n_params`` counts the correlation target, the rotation
    and the sample moments that were estimated outside the likelihood.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(3)
    >>> z = rng.normal(size=(500, 2)) @ np.array([[1.0, 0.6], [0.0, 0.8]])
    >>> vol = np.exp(0.4 * np.sin(np.arange(500) / 40.0))
    >>> df = pd.DataFrame(z * vol[:, None], columns=["us", "uk"])
    >>> res = sp.mgarch(df, y=["us", "uk"], model="dcc", estimation="two_step")
    >>> list(res.params.index[-2:])
    ['a', 'b']
    >>> res.forecast(horizon=5).shape
    (5, 2, 2)
    >>> bool(res.value_at_risk([0.5, 0.5], alpha=0.01) < 0)
    True

    References
    ----------
    [@bollerslev1990modelling; @engle2002dynamic; @tse2002multivariate;
    @bollerslev1988capital; @engle1995multivariate; @vanderweide2002go;
    @tsay2014multivariate]
    """
    _mi.option(
        model,
        (
            "dcc",
            "ccc",
            "vcc",
            "dvech",
            "bekk",
            "ewma",
            "cholesky",
            "gogarch",
            "copula",
        ),
        "model",
    )
    _mi.option(presample, ("stata", "rugarch"), "presample")
    _mi.option(constraints, ("stationary", "positive_variance"), "constraints")
    _mi.option(structure, ("full", "diagonal", "scalar"), "structure")
    _mi.option(copula, ("t", "normal", "angles"), "copula")
    _mi.option(
        variance_model,
        ("garch", "gjr", "egarch", "aparch", "tgarch", "ngarch"),
        "variance_model",
    )
    _mi.option(
        dist,
        ("normal", "t", "skewt") if model == "copula" else ("normal", "t"),
        "dist",
    )
    _mi.option(vce, (None, "oim", "opg", "robust"), "vce")
    _mi.option(ssc, (None, "stata"), "ssc")
    p, q = _mi.order(p, "p", 0), _mi.order(q, "q", 1)
    if estimation is None:
        two = model in ("copula", "gogarch", "cholesky")
        estimation = "two_step" if two else "ml"
    allowed = ("ml", "two_step") if model in _CORR else (
        ("ml",) if model in ("dvech", "bekk", "ewma") else ("two_step",)
    )  # fmt: skip
    _mi.option(estimation, allowed, "estimation")
    two_step = estimation == "two_step" and model in _CORR + ("copula",)
    _mi.refuse(
        model if not two_step else f"{model}' with estimation='two_step",
        {
            "exog": exog is not None and model in ("ewma", "cholesky", "gogarch"),
            "variance_exog": variance_exog is not None
            and not (model in _CORR and not two_step),
            "variance_model": variance_model != "garch" and not two_step,
            "structure": structure != "full" and model != "bekk",
            "targeting": targeting and model not in ("bekk", "dvech"),
            "copula": copula != "t" and model != "copula",
            "rotation": not (isinstance(rotation, str) and rotation == "ica")
            and model != "gogarch",
            "lam": lam is not None and model not in ("ewma", "cholesky"),
            "p": p != 1 and model in ("ewma", "cholesky"),
            "q": q != 1 and model in ("ewma", "cholesky"),
            "window": window is not None
            and not (model in ("vcc", "cholesky") or copula == "angles"),
            "dist": dist != "normal" and model in ("cholesky", "gogarch"),
        },
    )
    if lam is not None and not (isinstance(lam, (int, float)) and 0.0 < lam < 1.0):
        raise MethodIncompatibility(
            f"mgarch: lam must be in (0, 1), got {lam!r}.",
            recovery_hint="RiskMetrics uses lam=0.94 for daily and 0.97 for "
            "monthly data; lam=None estimates it.",
        )
    mean_flag = _mean_flag(mean)

    Y, series, frame, index = _mi.read_series(data, y)
    T0, k = Y.shape
    if window is not None:
        # k + 1 dates make a centred correlation matrix of full rank
        full_rank = model == "cholesky" or copula == "angles"
        _mi.order(window, "window", k + 1 if full_rank else k)
    X, x_names = _mi.read_regressors(exog, series, frame, T0, "exog")
    Z, z_names = _mi.read_regressors(variance_exog, series, frame, T0, "variance_exog")
    rows, _ = _mi.trim(Y, X, Z)
    Y, X, Z = Y[rows], [x[rows] for x in X], [z[rows] for z in Z]
    if index is None:
        index = pd.RangeIndex(T0)
    index = index[rows]
    X_full = [
        np.column_stack([np.ones(Y.shape[0]), x]) if mean_flag else x for x in X
    ]  # fmt: skip
    _mi.check_design(Y, series, X_full, max(30, 5 * k))
    job = _mb.Job(
        Y=Y,
        series=series,
        index=index,
        X=X,
        X_full=X_full,
        x_names=x_names,
        Z=Z,
        z_names=z_names,
        mean=mean_flag,
        model=model,
        p=p,
        q=q,
        dist=dist,
        presample=presample,
        constraints=constraints,
        vce=vce,
        ssc=ssc,
        window=window,
        lam=None if lam is None else float(lam),
    )
    if two_step:
        return _mb.fit_two_step(job, variance_model, copula)
    if model in _CORR + ("dvech", "bekk"):
        return _mb.fit_joint(job, structure, bool(targeting))
    if model == "ewma":
        return _mb.fit_ewma(job)
    if model == "cholesky":
        return _mb.fit_cholesky(job)
    return _mb.fit_gogarch(job, rotation, seed)


def _mean_flag(mean: Any) -> bool:
    from .garch import _mean_flag as parse

    return parse(mean, "mgarch")
