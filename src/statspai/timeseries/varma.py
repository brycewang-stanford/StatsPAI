"""Vector autoregressive moving-average models (VMA, VARMA, seasonal VARMA,
Kronecker-index and scalar-component forms) by conditional or exact maximum
likelihood."""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .._input_validation import check_columns
from ..core._call_record import records_call
from ..exceptions import (
    AssumptionWarning,
    ConvergenceFailure,
    ConvergenceWarning,
    DataInsufficient,
    MethodIncompatibility,
)
from . import _varma_core as core
from ._varma_fit import (
    Conditional,
    Full,
    Restriction,
    covariance,
    scaled_inverse,
    starting_values,
)
from ._varma_result import VARMAResult
from ._varma_spec import Spec, kronecker_spec, plain_spec, scm_spec
from .var import _consecutive_rows, _require_independent_series

__all__ = ["varma", "VARMAResult"]

_METHODS = {"conditional": "conditional", "css": "conditional", "exact": "exact"}


def _order(value: Any, name: str) -> int:
    if isinstance(value, bool) or int(value) != value or value < 0:
        raise MethodIncompatibility(
            f"sp.varma: {name} must be a non-negative integer, got {value!r}.",
            recovery_hint="e.g. sp.varma(df, p=1, q=1).",
        )
    return int(value)


def _seasonal(value: Any) -> Tuple[int, int, int]:
    if value is None:
        return 0, 0, 0
    try:
        P, Q, s = (_order(v, "seasonal") for v in value)
    except (TypeError, ValueError) as err:
        raise MethodIncompatibility(
            f"sp.varma: seasonal={value!r} must be (P, Q, s).",
            recovery_hint="seasonal=(0, 1, 12) is a seasonal MA(1) of "
            "monthly data. Difference the series before the call.",
        ) from err
    if P + Q and s < 2:
        raise MethodIncompatibility(
            f"sp.varma: the season length must be at least 2, got {s}.",
            recovery_hint="Use 12 for monthly and 4 for quarterly data.",
        )
    return (P, Q, s) if P + Q else (0, 0, 0)


def _prepare(
    data: Any, variables: Optional[Sequence[str]], missing: str
) -> Tuple[np.ndarray, List[str], pd.Index]:
    """The series as a ``T x k`` array (NaN where missing if allowed)."""
    if not isinstance(data, pd.DataFrame):
        arr = np.asarray(data, dtype=float)
        if arr.ndim == 1:
            arr = arr[:, None]
        data = pd.DataFrame(arr, columns=[f"y{i + 1}" for i in range(arr.shape[1])])
    if variables is None:
        variables = data.select_dtypes(include=[np.number]).columns.tolist()
    names = [variables] if isinstance(variables, str) else list(variables)
    check_columns(data, {"variables": names}, function="sp.varma")
    if not names or len(set(names)) != len(names):
        raise MethodIncompatibility(
            "sp.varma: variables= must name each series once.",
            recovery_hint="Pass the list of series of the system.",
        )
    frame = data[names]
    if missing == "raise":
        try:
            frame = _consecutive_rows(frame, "sp.varma")
        except MethodIncompatibility as err:
            if "missing value" not in str(err):
                raise
            raise MethodIncompatibility(
                str(err).split("\n")[0],
                recovery_hint="Set missing='ml' to integrate the missing values "
                "out of the likelihood, or use a stretch without gaps.",
            ) from err
    elif missing == "ml":
        from ._forecast_common import require_time_order

        require_time_order(frame.index, fn="sp.varma")
        seen = np.flatnonzero(frame.notna().any(axis=1).to_numpy())
        if not seen.size:
            raise DataInsufficient(
                "sp.varma: no observation.", recovery_hint="Check the columns."
            )
        frame = frame.iloc[seen[0] : seen[-1] + 1]
    else:
        raise MethodIncompatibility(
            f"sp.varma: missing must be 'raise' or 'ml', got {missing!r}.",
            recovery_hint="'ml' integrates the missing values out of the "
            "likelihood and estimates them.",
        )
    values = frame.to_numpy(dtype=float)
    if np.isinf(values).any():
        raise MethodIncompatibility(
            "sp.varma: the series contain infinite values.",
            recovery_hint="Clean the data first (log of zero?).",
        )
    return values, [str(v) for v in names], frame.index


def _interpolate(values: np.ndarray) -> np.ndarray:
    """Missing values filled linearly, for starting values only."""
    return np.asarray(
        pd.DataFrame(values).interpolate(limit_direction="both").to_numpy(),
        dtype=float,
    )


def _restriction(spec: Spec, constraints: Any) -> Tuple[Restriction, List[str]]:
    n = len(spec.coefs)
    if constraints is None:
        return Restriction(np.zeros(n), np.eye(n)), []
    from ._var_constrained import _reparametrise, parse_constraints

    C, q, text = parse_constraints(constraints, spec.labels, who="sp.varma")
    theta0, _, _ = _reparametrise(C, q, who="sp.varma")
    if np.all((C != 0).sum(axis=1) == 1):
        # single coefficients are fixed: keep the others as they are
        free = ~(C != 0).any(axis=0)
        return Restriction(theta0, np.eye(n)[:, free]), text
    _, N, _ = _reparametrise(C, q, who="sp.varma")
    return Restriction(theta0, N), text


def _build_spec(
    names: List[str],
    p: int,
    q: int,
    seasonal: Tuple[int, int, int],
    constant: bool,
    factor_order: str,
    kronecker: Any,
    scm: Any,
    scm_pivots: Any,
) -> Spec:
    if factor_order not in ("regular", "seasonal"):
        raise MethodIncompatibility(
            f"sp.varma: factor_order must be 'regular' or 'seasonal', got "
            f"{factor_order!r}.",
            recovery_hint="'regular' puts the regular factor on the left.",
        )
    structured = kronecker is not None or scm is not None
    if structured and (p or q or any(seasonal) or None not in (kronecker, scm)):
        raise MethodIncompatibility(
            "sp.varma: give either p= / q= / seasonal=, or kronecker=, or scm=.",
            recovery_hint="The orders of a structured model follow from its "
            "indices.",
        )
    if scm_pivots is not None and scm is None:
        raise MethodIncompatibility(
            "sp.varma: scm_pivots= needs scm=.", recovery_hint="Drop scm_pivots=."
        )
    if kronecker is not None:
        return kronecker_spec(names, kronecker, constant)
    if scm is not None:
        pivots = list(range(len(names))) if scm_pivots is None else list(scm_pivots)
        unknown = [v for v in pivots if isinstance(v, str) and v not in names]
        if unknown:
            raise MethodIncompatibility(
                f"sp.varma: scm_pivots names {unknown}, not among {names}.",
                recovery_hint="Use the names of the series.",
            )
        index = [names.index(v) if isinstance(v, str) else int(v) for v in pivots]
        return scm_spec(names, scm, index, constant)
    if p + q + sum(seasonal[:2]) < 1:
        raise MethodIncompatibility(
            "sp.varma: all orders are zero.",
            recovery_hint="Give p=, q= or seasonal=(P, Q, s).",
        )
    return plain_spec(names, p, q, seasonal, constant, factor_order == "seasonal")


def _start_rows(startup: Any, m: int, k: int) -> Optional[np.ndarray]:
    if isinstance(startup, str):
        if startup == "zero":
            return np.zeros((m, k))
        if startup == "recursive":
            return None
        raise MethodIncompatibility(
            f"sp.varma: startup must be 'zero', 'recursive' or an array, got "
            f"{startup!r}.",
            recovery_hint="'recursive' reproduces MTS::VARMA.",
        )
    arr = np.asarray(startup, dtype=float)
    if arr.shape != (m, k) or not np.all(np.isfinite(arr)):
        raise MethodIncompatibility(
            f"sp.varma: startup has shape {arr.shape}; ({m}, {k}) is needed, "
            "the innovations of the rows the likelihood conditions on.",
            recovery_hint="Use startup='zero'.",
        )
    return arr


@records_call("varma")
def varma(
    data: Any,
    variables: Optional[Sequence[str]] = None,
    p: int = 0,
    q: int = 0,
    *,
    seasonal: Optional[Tuple[int, int, int]] = None,
    trend: str = "c",
    method: str = "conditional",
    kronecker: Optional[Sequence[int]] = None,
    scm: Optional[Sequence[Tuple[int, int]]] = None,
    scm_pivots: Optional[Sequence[Union[str, int]]] = None,
    constraints: Optional[Any] = None,
    missing: str = "raise",
    startup: Any = "zero",
    factor_order: str = "regular",
    vce: str = "oim",
    start: Optional[Union[Mapping[str, float], Sequence[float]]] = None,
    alpha: float = 0.05,
    maxiter: int = 200,
    tol: float = 1e-14,
) -> VARMAResult:
    """Estimate a vector ARMA model by maximum likelihood.

    ``z_t = c + A_1 z_{t-1} + ... + A_p z_{t-p} + a_t + M_1 a_{t-1} + ... +
    M_q a_{t-q}`` with Gaussian innovations of covariance ``Sigma``. The
    moving-average matrices carry a plus sign, as in :func:`statspai.arima`
    and Stata; R's ``MTS`` (``VARMA``, ``VMA``, ``VMAe``, ``sVARMA``,
    ``Kronfit``, ``SCMfit``) reports ``Theta = -M``.

    Parameters
    ----------
    data : pandas.DataFrame or array
        The series in time order, already differenced if needed.
    variables : sequence of str, optional
        The series of the system; default every numeric column.
    p, q : int, default 0
        Orders of the autoregressive and the moving-average part. ``p=0``
        is a VMA(q).
    seasonal : (P, Q, s), optional
        Multiplicative seasonal factors of period ``s``: ``(I - A(B))
        (I - A_s(B^s)) z_t = c + (I + M(B)) (I + M_s(B^s)) a_t``.
    trend : {'c', 'n'}, default 'c'
        A constant in every equation, or none.
    method : {'conditional', 'exact'}, default 'conditional'
        ``'conditional'``: the likelihood given the first ``m`` rows, ``m``
        the largest lag, with their innovations set by ``startup``.
        ``'exact'``: the likelihood of all rows under stationarity, the
        pre-sample values integrated out (what Stata's ``sspace`` or a
        Kalman filter started at the stationary distribution evaluates).
        Prefer it with a moving-average root near the unit circle.
    kronecker : sequence of int, optional
        Kronecker indices, one per series: the echelon form of
        :func:`statspai.kronecker_index`, a uniquely identified VARMA.
    scm : sequence of (p_i, q_i), optional
        Orders of the scalar components found by
        :func:`statspai.scm_order`.
    scm_pivots : sequence of str or int, optional
        For each component the series whose weight is normalised to one
        (``Tdx`` of ``MTS::SCMfit``). Default: the series in order.
    constraints : str, list of str or dict, optional
        Linear restrictions on the coefficients, named as in ``params``:
        ``{"y:L1.x": 0}`` or ``"y:L1.e.x = 0"``. See
        :meth:`VARMAResult.refine` to drop insignificant coefficients.
    missing : {'raise', 'ml'}, default 'raise'
        ``'ml'`` integrates missing values out of the likelihood; their
        estimates and standard errors are in ``result.missing``.
    startup : {'zero', 'recursive'} or array, default 'zero'
        Innovations of the rows a conditional fit conditions on: zero; the
        recursion run from the first row with the unavailable lags counted as
        zero (``MTS``); or given values, ``m x k``.
    factor_order : {'regular', 'seasonal'}, default 'regular'
        Which factor of a seasonal model stands on the left. Matrices do not
        commute, so the two models differ (``switch`` of ``MTS::sVARMA``).
    vce : {'oim', 'eim'}, default 'oim'
        Standard errors from the observed information, or from the products
        of the innovation derivatives (``'conditional'`` without missing
        values only). For ``q = 0`` the second is the covariance of
        :func:`statspai.var`.
    start : dict or sequence, optional
        Starting values of all coefficients (missing names start at the
        default). Default: the two-stage Hannan-Rissanen regression.
    alpha : float, default 0.05
        One minus the level of the confidence intervals.
    maxiter : int, default 200
    tol : float, default 1e-14
        Convergence: half the Newton decrement, the expected rise of the
        log likelihood in one more step.

    Returns
    -------
    VARMAResult
        ``params``, ``std_errors``, ``vcov``, ``ar`` / ``ma`` (matrices by
        lag), ``const``, ``sigma_u``, ``residuals``, the information
        criteria, and ``forecast()``, ``psi_weights()``, ``irf()``,
        ``autocov()``, ``mq()``, ``refine()``.

    Raises
    ------
    MethodIncompatibility
        Orders, restrictions or options that do not go together.
    DataInsufficient
        Too few observations for the number of coefficients.

    Notes
    -----
    A VARMA(p, q) with both orders positive need not be identified: factors
    of the two polynomials can cancel, and the same process can have several
    representations with the same orders. The observed information is then
    nearly singular and a warning is given. The Kronecker and scalar
    component forms remove the problem.

    The conditional and the exact estimate differ by terms of order ``1 /
    T``. The information criteria divide by the number of rows in the
    likelihood, as those of :func:`statspai.var`.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(1)
    >>> e = rng.normal(size=(301, 2))
    >>> y = e[1:] + e[:-1] @ np.array([[0.5, 0.0], [0.3, 0.4]])
    >>> df = pd.DataFrame(y, columns=["a", "b"])
    >>> fit = sp.varma(df, q=1, method="exact")
    >>> [round(float(v), 1) for v in fit.ma[1].loc["a"]]
    [0.5, 0.3]
    >>> bool(fit.converged)
    True

    References
    ----------
    [@tsay2014multivariate], [@lutkepohl2005new]
    """
    from .ardl import _check_alpha

    _check_alpha(alpha, "sp.varma")
    key = _METHODS.get(str(method).lower())
    if key is None:
        raise MethodIncompatibility(
            f"sp.varma: method must be 'conditional' or 'exact', got {method!r}.",
            recovery_hint="Use method='exact' for the stationary likelihood.",
        )
    if trend not in ("c", "n"):
        raise MethodIncompatibility(
            f"sp.varma: trend must be 'c' or 'n', got {trend!r}.",
            recovery_hint="Remove a time trend before the fit.",
        )
    if vce not in ("oim", "eim"):
        raise MethodIncompatibility(
            f"sp.varma: vce must be 'oim' or 'eim', got {vce!r}.",
            recovery_hint="Use the default 'oim'.",
        )
    values, names, index = _prepare(data, variables, missing)
    spec = _build_spec(
        names,
        _order(p, "p"),
        _order(q, "q"),
        _seasonal(seasonal),
        trend == "c",
        factor_order,
        kronecker,
        scm,
        scm_pivots,
    )
    T, k = values.shape
    m = spec.max_lag
    gap = np.isnan(values)
    filled = _interpolate(values) if gap.any() else values
    if (T - m) * k - int(gap.sum()) <= len(spec.coefs) + k:
        raise DataInsufficient(
            f"sp.varma: {T} observations are too few for {len(spec.coefs)} "
            f"coefficients at lag {m}.",
            recovery_hint="Lower the orders or use a longer series.",
            diagnostics={"n_obs": T, "n_coefficients": len(spec.coefs)},
        )
    if k > 1:
        _require_independent_series(filled, names, "sp.varma", constant=trend == "c")
    elif np.ptp(filled) == 0:
        raise MethodIncompatibility(
            "sp.varma: the series is constant.", recovery_hint="Check the data."
        )
    if gap.any() and key == "conditional" and gap[:m].any():
        raise MethodIncompatibility(
            f"sp.varma: a missing value in the first {m} rows, which the "
            "conditional likelihood takes as given.",
            recovery_hint="Use method='exact', or start the sample later.",
        )
    if vce == "eim" and (key == "exact" or gap.any()):
        raise MethodIncompatibility(
            "sp.varma: vce='eim' needs method='conditional' and complete data.",
            recovery_hint="Use vce='oim'.",
        )

    res, text = _restriction(spec, constraints)
    if res.N.shape[1] == 0:
        raise MethodIncompatibility(
            "sp.varma: the constraints fix every coefficient.",
            recovery_hint="sp.varma_impute and VARMAResult methods work with "
            "known coefficients.",
        )
    a_start = _start_rows(startup, m, k) if key == "conditional" else None

    if start is None:
        phi = starting_values(spec, filled, res, key == "exact")
    else:
        phi = _user_start(start, spec, res, filled, key == "exact")
    full = key == "exact" or bool(gap.any())
    cond = Conditional(
        spec,
        filled,
        res,
        a_start if key == "conditional" else np.zeros((m, k)),
    )
    with np.errstate(over="ignore", invalid="ignore"):
        if not full:
            phi, info = cond.maximise(phi, maxiter, tol)
        else:
            lay = core.Layout(
                np.where(gap, 0.0, values),
                np.nonzero(gap)[0],
                np.nonzero(gap)[1],
                exact=key == "exact",
                m=0 if key == "exact" else m,
                a_start=a_start,
            )
            engine = Full(spec, lay, res)
            # the conditional optimum is the better start when it is feasible
            x = _full_start(engine, cond, phi, maxiter)
            x, info = engine.maximise(x, filled, maxiter, tol)
            phi = x[: res.N.shape[1]]
    notes: List[str] = []

    def warn(message: str, category: Any = AssumptionWarning) -> None:
        notes.append(message)
        warnings.warn(message, category, stacklevel=3)

    if not info["converged"]:
        warn(
            f"sp.varma: no convergence after {info['iterations']} iterations "
            f"(Newton decrement {info['newton_decrement']:.2g}); the moving "
            "average may be at the edge of the invertible region.",
            ConvergenceWarning,
        )
    theta = res.full(phi)
    red = spec.reduced(theta)
    fields: Dict[str, Any] = {}
    if not full:
        a = core.innovations(red, filled, m, a_start)
        ll, sigma = core.concentrated(a[m:], k)
        n_obs, resid = T - m, a[m:]
        eim = cond.information(phi)
        V = (
            scaled_inverse(eim)
            if vce == "eim"
            else covariance(cond.grad, eim, phi, warn)
        )
        fields["start_innovations"] = a[:m]
    else:
        red, sigma = engine.split(x)
        post = core.gaussian(red, sigma, lay)
        ll = float(post.loglik)
        n_obs = T if key == "exact" else T - m
        resid = post.resid if key == "exact" else post.resid[m:]
        V_all = covariance(engine.grad, engine.scoring_at(phi, sigma, filled), x, warn)
        n_free = phi.size
        V = V_all[:n_free, :n_free]
        fields["sigma_vcov"] = V_all[n_free:, n_free:]
        fields["start_innovations"] = post.resid[: (0 if key == "exact" else m)]
        fields["posterior"] = post
        if gap.any():
            n_pre = post.start.size
            var = np.diag(post.cov)[n_pre:]
            fields["missing"] = pd.DataFrame(
                {
                    "row": index[lay.miss_t],
                    "variable": [names[j] for j in lay.miss_j],
                    "estimate": post.missing,
                    "se": np.sqrt(np.clip(var, 0.0, None)),
                }
            )
            filled = np.where(gap, 0.0, values)
            filled[lay.miss_t, lay.miss_j] = post.missing
    roots = core.describe(red)
    if roots["max_ma_root"] > 0.999:
        warn(
            "sp.varma: the moving average has a root on the unit circle "
            f"(modulus {roots['max_ma_root']:.6f}); its standard errors are "
            "not valid. Over-differencing does this."
        )
    if roots["max_ar_root"] >= 1.0:
        warn(
            "sp.varma: the estimated autoregression is not stationary "
            f"(largest root {roots['max_ar_root']:.4f}); impulse responses do "
            "not die out."
        )
    return VARMAResult(
        spec=spec,
        theta=theta,
        free=res,
        vcov=res.N @ V @ res.N.T,
        reduced=red,
        sigma=sigma,
        residuals=pd.DataFrame(resid, index=index[T - len(resid) :], columns=names),
        levels=filled,
        index=index,
        gaps=gap,
        loglik=float(ll),
        n_obs=n_obs,
        method=key,
        trend=trend,
        vce=vce,
        alpha=float(alpha),
        constraints=text,
        info=info,
        roots=roots,
        notes=notes,
        options={
            "startup": startup,
            "missing": missing,
            "factor_order": factor_order,
            "maxiter": maxiter,
            "tol": tol,
        },
        **fields,
    )


def _user_start(
    start: Any, spec: Spec, res: Restriction, z: np.ndarray, stationary: bool
) -> np.ndarray:
    labels = spec.labels
    if isinstance(start, (Mapping, pd.Series)):
        theta = res.full(starting_values(spec, z, res, stationary))
        for name, value in dict(start).items():
            if name not in labels:
                raise MethodIncompatibility(
                    f"sp.varma: start names {name!r}, not a coefficient.",
                    recovery_hint=f"Names look like {labels[0]!r}.",
                )
            theta[labels.index(name)] = float(value)
        return res.free(theta)
    theta = np.asarray(start, dtype=float).ravel()
    if theta.size != len(labels):
        raise MethodIncompatibility(
            f"sp.varma: start has {theta.size} values for {len(labels)} "
            "coefficients.",
            recovery_hint="Give them in the order of .params, or as a dict.",
        )
    return res.free(theta)


def _full_start(
    engine: Full, cond: Conditional, phi: np.ndarray, maxiter: int
) -> np.ndarray:
    """Best feasible of the linear and the conditional estimate."""
    best, best_ll = None, -np.inf
    candidates = [phi]
    try:
        candidates.append(cond.maximise(phi, maxiter, 1e-8)[0])
    except (ConvergenceFailure, np.linalg.LinAlgError):
        pass  # the linear start still stands
    for cand in candidates:
        _, a = cond.innovations(cand)
        S = a[cond.m :].T @ a[cond.m :] / cond.n
        x = np.concatenate([cand, S[engine.tri]])
        ll = engine.value(x)
        if best is None or ll > best_ll:
            best, best_ll = x, ll
    assert best is not None
    return np.asarray(best)
