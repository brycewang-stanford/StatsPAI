"""Transfer-function and intervention models with ARIMA noise: ``sp.arimax``.

``y_t = x_t' b + sum_k w_k(B) / d_k(B) z_{k,t-b_k} + N_t``, with ``N_t`` a
(seasonal) ARIMA process, estimated by exact maximum likelihood. The plain
regressors ``x`` and the numerators ``w_k`` enter linearly and are
concentrated out by generalised least squares; the search runs over the
denominators ``d_k`` and the ARMA coefficients
(:mod:`._arma_gls`). Conventions follow the R package TSA (Cryer and Chan),
run as a black box.
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from ..core._call_record import records_call
from ..exceptions import (
    AssumptionWarning,
    ColumnNotFound,
    ConvergenceWarning,
    DataInsufficient,
    IdentificationFailure,
    MethodIncompatibility,
)
from . import _arima_helpers as _lags
from ._arimax_result import (
    ARIMAXResult,
    _delayed,
    _difference,
    _intervention,
    _outlier_path,
    _Transfer,
)
from ._arma_core import expand
from ._arma_gls import (
    ArmaFit,
    ArmaRegression,
    Orders,
    hannan_rissanen_start,
    lag_filter,
)
from ._forecast_common import read_series
from ._nlts_common import check_int

__all__ = ["arimax", "ARIMAXResult"]

_KINDS = ("pulse", "step", "ramp")


def _position(index: Optional[pd.Index], n: int, when: Any, fn: str) -> int:
    """0-based position of a period given by its label, or by position."""
    if index is not None:
        key = when
        if isinstance(index, pd.PeriodIndex) and not isinstance(when, pd.Period):
            try:
                key = pd.Period(str(when), freq=index.freq)
            except (ValueError, TypeError):
                key = when
        elif isinstance(index, pd.DatetimeIndex):
            try:
                key = pd.Timestamp(when)
            except (ValueError, TypeError):
                key = when
        if key in index:
            loc = index.get_loc(key)
            if isinstance(loc, (int, np.integer)):
                return int(loc)
        if not pd.api.types.is_integer_dtype(index) and isinstance(
            when, (int, np.integer)
        ):
            index = None
    if index is None and isinstance(when, (int, np.integer)) and 0 <= when < n:
        return int(when)
    raise MethodIncompatibility(
        f"{fn}: the period {when!r} is not in the series.",
        recovery_hint="Give a label of the series' index, or a 0-based position "
        f"between 0 and {n - 1} for a series without one.",
        diagnostics={"period": str(when)},
    )


def _read_transfer(transfer: Any, known: Sequence[str]) -> List[_Transfer]:
    """Transfer specifications as a flat list, labels made unique."""
    if transfer is None:
        return []
    if isinstance(transfer, Mapping):
        items: List[Tuple[Any, Any]] = []
        for name, spec in transfer.items():
            several = isinstance(spec, list) and all(
                isinstance(s, (tuple, list, Mapping)) for s in spec
            )
            items += [(name, s) for s in spec] if several else [(name, spec)]
    else:
        items = [tuple(entry) for entry in transfer]
    out: List[_Transfer] = []
    used: Dict[str, int] = {}
    for entry in items:
        if len(entry) != 2:
            raise MethodIncompatibility(
                f"arimax: transfer entry {entry!r} is not (name, (den, num)).",
                recovery_hint="transfer={'x': (1, 0)} is w0 / (1 - d1 B) x.",
            )
        name, spec = entry
        if isinstance(spec, Mapping):
            extra = set(spec) - {"den", "num", "delay"}
            parts = [spec.get("den", 0), spec.get("num", 0), spec.get("delay", 0)]
        else:
            extra = set()
            parts = list(spec) if isinstance(spec, (tuple, list)) else [None]
        if extra or len(parts) not in (2, 3):
            raise MethodIncompatibility(
                f"arimax: transfer[{name!r}]={spec!r} must be (den, num), "
                "(den, num, delay) or a dict with those keys.",
                recovery_hint="den is the order of the denominator, num that of "
                "the numerator (num + 1 coefficients), delay the dead time.",
            )
        if name not in known:
            raise ColumnNotFound(
                f"arimax: transfer input {name!r} is neither a column of data "
                "nor an intervention.",
                recovery_hint=f"Known names: {list(known)}.",
            )
        den, num, delay = (
            check_int(v, f"transfer[{name!r}] {what}", "arimax")
            for v, what in zip(parts + [0] * (3 - len(parts)), ("den", "num", "delay"))
        )
        used[str(name)] = used.get(str(name), 0) + 1
        k = used[str(name)]
        label = str(name) if k == 1 else f"{name}#{k}"
        out.append(_Transfer(label, str(name), den, num, delay))
    return out


def _orders(order: Any, seasonal_order: Any) -> Tuple[Any, Optional[Any], Orders]:
    order = _lags.normalise_order(order)
    if _lags.is_subset(order[0]) or _lags.is_subset(order[2]):
        raise MethodIncompatibility(
            "arimax: lag lists are not supported; give the orders p and q.",
            recovery_hint="sp.arima fits subset models with plain regressors.",
        )
    if seasonal_order is None:
        return order, None, Orders(order[0], order[2])
    seas = _lags.normalise_seasonal(seasonal_order)
    if seas[3] < 2 or seas[:3] == (0, 0, 0):
        return order, None, Orders(order[0], order[2])
    return order, seas, Orders(order[0], order[2], seas[0], seas[2], seas[3])


def _delta_starts(blocks: List[int]) -> List[np.ndarray]:
    """Starting denominators, one common decay rate at a time."""
    if not blocks:
        return [np.empty(0)]
    out = []
    for r in (0.5, 0.9, 0.0, -0.5):
        out.append(np.concatenate([np.r_[r, np.zeros(b - 1)] for b in blocks]))
    return out


@records_call("arimax")
def arimax(
    y: Any,
    order: Tuple[int, int, int] = (1, 0, 0),
    seasonal_order: Optional[Tuple[int, int, int, int]] = None,
    *,
    data: Optional[pd.DataFrame] = None,
    exog: Optional[Union[str, Sequence[str], pd.DataFrame, pd.Series]] = None,
    transfer: Optional[Any] = None,
    interventions: Optional[Mapping[str, Tuple[str, Any]]] = None,
    innovation_outliers: Optional[Sequence[Any]] = None,
    trend: Optional[str] = None,
) -> ARIMAXResult:
    """Transfer-function and intervention model with ARIMA noise.

    ``y_t = c + x_t' b + sum_k w_k(B) / d_k(B) z_{k, t - b_k} + N_t``, where
    ``N_t`` follows ARIMA ``order`` x ``seasonal_order``,
    ``w(B) = w_0 + w_1 B + ...`` and ``d(B) = 1 - d_1 B - ...``. A pulse
    with ``w_0 / (1 - d_1 B)`` is a shock that dies out geometrically; a
    step with the same filter is a level shift reached gradually (Box and
    Tiao 1975).

    Parameters
    ----------
    y : array-like, pandas.Series or str
        The series in time order; a column name when ``data`` is given.
    order : (p, d, q)
        Orders of the ARIMA noise.
    seasonal_order : (P, D, Q, s), optional
    data : pandas.DataFrame, optional
        Frame holding ``y``, the regressors and the transfer inputs.
    exog : str, list of str, DataFrame or Series, optional
        Regressors with an immediate effect only. Column names when
        ``data`` is given. A plain 0/1 pulse here is an additive outlier.
    transfer : dict or list of pairs, optional
        Inputs with a distributed-lag effect: ``{name: (den, num)}`` or
        ``(den, num, delay)``, orders of the denominator and numerator
        polynomials and the dead time (``(1, 0)`` is
        ``w_0 / (1 - d_1 B)``, two coefficients). ``name`` is a column of
        ``data`` (or of a DataFrame ``exog``) or an intervention. A list of
        specifications, or a list of pairs, gives one input several filters.
        TSA's ``transfer=list(c(1, 0))`` is ``(1, 0)``.
    interventions : dict, optional
        Indicators built by name: ``{"law": ("step", when)}``, with
        ``"pulse"`` (one period), ``"step"`` (from then on) or ``"ramp"``
        (1, 2, 3, ... from then on); ``when`` is a label of the series'
        index or a 0-based position. Those not named in ``transfer`` enter as
        plain regressors.
    innovation_outliers : list, optional
        Periods with an innovation outlier: a shock to the innovation, whose
        effect on the series spreads through the ARIMA model itself (TSA
        ``io=``). :func:`statspai.arima_outliers` finds candidates.
    trend : {None, 'c', 'n'}, optional
        As in :func:`statspai.arima`: a constant by default without
        differencing, none with it; ``'c'`` with ``d + D = 1`` is a drift.

    Returns
    -------
    ARIMAXResult

    Notes
    -----
    The exact Gaussian likelihood of the differenced series is maximised
    from several starting values of the ARMA and denominator coefficients,
    which are kept in the stationary, invertible and stable region; every
    other coefficient is a generalised least-squares estimate given those.
    Standard errors come from the numerical Hessian of the log likelihood,
    as in R.

    The filter of a transfer function starts at the first row of ``data``, the
    input being taken as 0 before it. Rows where ``y`` is still missing but
    the input is not are therefore used as its past; without any, centre a
    stochastic input, otherwise its level is read as a jump at the first
    observation.

    TSA's ``arimax(method="ML")`` maximises the same likelihood, with two
    differences. With a numerator of order ``q`` it treats the first ``q``
    observations of ``y`` as missing (set them to NaN here to reproduce it).
    With ``io=`` in a model that has a mean, its innovation-outlier regressor
    also moves slightly before the outlier; without a mean, or after
    differencing, it is the one used here. Its optimiser stops early at the
    default tolerance and can end in a lower maximum. Stata's ``arima`` has
    plain regressors only, no denominators.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> n = 200
    >>> effect = np.where(np.arange(n) >= 100, 4 * 0.7 ** (np.arange(n) - 100.0), 0)
    >>> y = pd.Series(10 + effect + rng.normal(scale=0.5, size=n), name="y")
    >>> res = sp.arimax(y, order=(0, 0, 0),
    ...                 interventions={"shock": ("pulse", 100)},
    ...                 transfer={"shock": (1, 0)})
    >>> list(res.params.index)
    ['const', 'shock:omega0', 'shock:delta1']
    >>> bool(abs(res.params["shock:delta1"] - 0.7) < 0.1)
    True
    >>> res.impulse_response("shock", 3).shape
    (4, 2)

    References
    ----------
    [@box1975intervention]; [@cryer2008time]
    """
    values, index, name = read_series(y, data, fn="arimax")
    n = values.shape[0]
    order_, seas, o = _orders(order, seasonal_order)
    d, D = int(order_[1]), int(seas[1]) if seas else 0
    if trend not in (None, "c", "n"):
        raise MethodIncompatibility(
            f"arimax: trend must be None, 'c' or 'n', got {trend!r}.",
            recovery_hint="'c' estimates a constant (a drift once differenced).",
        )
    if trend == "c" and d + D > 1:
        raise MethodIncompatibility(
            "arimax: a constant with d + D > 1 is a polynomial trend in the level.",
            recovery_hint="Use trend='n', or difference the series once less.",
        )
    det = None
    if trend == "c" or (trend is None and d + D == 0):
        det = "const" if d + D == 0 else "drift"

    frame, columns, pre = _collect(y, data, exog, n)
    plan: Dict[str, Tuple[str, int]] = {}
    for key, spec in (interventions or {}).items():
        if (
            not isinstance(spec, (tuple, list))
            or len(spec) != 2
            or spec[0] not in _KINDS
        ):
            raise MethodIncompatibility(
                f"arimax: interventions[{key!r}]={spec!r} must be (kind, when) "
                f"with kind in {list(_KINDS)}.",
                recovery_hint="interventions={'law': ('step', '2001-09')}",
            )
        if str(key) in frame:
            raise MethodIncompatibility(
                f"arimax: the intervention {key!r} has the name of a column.",
                recovery_hint="Give it another name.",
            )
        plan[str(key)] = (str(spec[0]), _position(index, n, spec[1], "arimax"))
    inputs = dict(frame)
    for key, (kind, at) in plan.items():
        inputs[key] = _intervention(kind, at + pre, n + pre)
    transfers = _read_transfer(transfer, list(inputs))
    filtered = {tr.source for tr in transfers}
    plain = [c for c in columns if c not in filtered] + [
        k for k in plan if k not in filtered
    ]
    burn = d + D * o.s
    outliers: List[Tuple[str, int]] = []
    for when in innovation_outliers or ():
        at = _position(index, n, when, "arimax")
        if at < burn:
            raise MethodIncompatibility(
                f"arimax: an innovation outlier at {when!r} lies in the first "
                f"{burn} observations, which the differencing uses up.",
                recovery_hint="Leave it out, or start the series later.",
            )
        outliers.append((f"IO.{when}", at))
    used = {c: inputs[c] for c in {*plain, *filtered}}
    for c, z in used.items():
        if not np.isfinite(z[pre:]).all():
            raise MethodIncompatibility(
                f"arimax: {c!r} has missing or infinite values in the sample.",
                recovery_hint="Every regressor must be observed in every period.",
            )
        gap = np.flatnonzero(~np.isfinite(z[:pre]))
        if gap.size:  # the filters start after the last gap before the sample
            used[c] = np.r_[np.zeros(gap[-1] + 1), z[gap[-1] + 1 :]]

    # -- the differenced series and its regressors ------------------------
    w = _difference(values, d, D, o.s)
    n_used = w.shape[0]
    fixed: List[np.ndarray] = []
    if det == "const":
        fixed.append(np.ones(n_used))
    elif det == "drift":
        fixed.append(_difference(np.arange(1.0, n + 1.0), d, D, o.s))
    fixed += [_difference(used[c][pre:], d, D, o.s) for c in plain]
    n_lin = len(fixed) + sum(tr.num + 1 for tr in transfers) + len(outliers)
    blocks = [tr.den for tr in transfers]
    k_all = n_lin + sum(blocks) + o.n_coef
    if n_used <= k_all + 1:
        raise DataInsufficient(
            f"arimax: {n_used} observations after differencing for {k_all} "
            "coefficients and the innovation variance.",
            recovery_hint="Use a longer series or a smaller model.",
            diagnostics={"n_used": n_used, "n_params": k_all + 1},
        )
    fixed_X = np.column_stack(fixed) if fixed else np.empty((n_used, 0))
    units = [(tr, _delayed(used[tr.source], tr.delay)) for tr in transfers]

    def design(arma: np.ndarray, extra: np.ndarray) -> np.ndarray:
        cols = [fixed_X]
        pos = 0
        for tr, z in units:
            den = extra[pos : pos + tr.den]
            pos += tr.den
            base = lag_filter(z, np.ones(1), den)
            lagged = np.column_stack([_delayed(base, j) for j in range(tr.num + 1)])
            cols.append(_difference(lagged[pre:], d, D, o.s))
        if outliers:
            phi, theta = expand(np.ascontiguousarray(arma), *o)
            for _, at in outliers:
                e = _intervention("pulse", at - burn, n_used)
                cols.append(lag_filter(e, np.r_[1.0, theta], phi)[:, None])
        return np.column_stack(cols)

    labels = ([det] if det else []) + list(plain)
    for tr in transfers:
        labels += [f"{tr.label}:omega{j}" for j in range(tr.num + 1)]
    labels += [key for key, _ in outliers]
    _check_rank(design, o, blocks, labels, w)

    # unit spread of the series: the search and the Hessian steps are then
    # the same whatever the units
    scale = float(np.std(w))
    if not scale > 1e-12 * max(1.0, float(np.abs(values).max())):
        raise DataInsufficient(
            "arimax: the (differenced) series has no variation.",
            recovery_hint="Check the column and the order of differencing.",
        )
    model = ArmaRegression(w / scale, o, design, blocks)
    fit = _search(model, o, blocks, design)
    if not fit.converged:
        warnings.warn(
            "arimax: the search did not reach a stationary point of the "
            "likelihood; a smaller model may fit cleanly.",
            ConvergenceWarning,
            stacklevel=2,
        )
    cov = model.covariance(fit)
    return _assemble(
        fit,
        cov,
        scale,
        labels,
        transfers,
        outliers,
        o,
        dict(
            y=values,
            index=index,
            name=name,
            n=n,
            n_used=n_used,
            d=d,
            D=D,
            order=order_,
            seas=seas,
            det=det,
            plain=plain,
            inputs=used,
            pre=pre,
            interventions=plan,
        ),
    )


def _collect(
    y: Any,
    data: Optional[pd.DataFrame],
    exog: Any,
    n: int,
) -> Tuple[Dict[str, np.ndarray], List[str], int]:
    """Every candidate input, the names of the plain regressors, and the number
    of rows the inputs have before the first observation of the series."""
    if data is not None:
        col = data[y].to_numpy(dtype=float)
        lo = int(np.flatnonzero(np.isfinite(col))[0])
        names = [exog] if isinstance(exog, str) else list(exog or [])
        absent = [c for c in names if c not in data.columns]
        if absent:
            raise ColumnNotFound(
                f"arimax: exog columns {absent} are not in data.",
                recovery_hint=f"Columns: {list(data.columns)[:20]}.",
            )
        frame = {}
        for c in data.columns:
            if c != y and pd.api.types.is_numeric_dtype(data[c]):
                frame[str(c)] = data[c].to_numpy(dtype=float)[: lo + n]
        missing = [c for c in names if str(c) not in frame]
        if missing:
            raise MethodIncompatibility(
                f"arimax: exog columns {missing} are not numeric.",
                recovery_hint="Encode categories as indicators first.",
            )
        return frame, [str(c) for c in names], lo
    if exog is None:
        return {}, [], 0
    if isinstance(exog, pd.Series):
        exog = exog.to_frame(exog.name if exog.name is not None else "x1")
    if not isinstance(exog, pd.DataFrame):
        arr = np.asarray(exog, dtype=float)
        arr = arr.reshape(-1, 1) if arr.ndim == 1 else arr
        exog = pd.DataFrame(arr, columns=[f"x{j + 1}" for j in range(arr.shape[1])])
    if len(exog) != n:
        raise MethodIncompatibility(
            f"arimax: exog has {len(exog)} rows, the series {n}.",
            recovery_hint="Align the regressors with the series (the series is "
            "trimmed of leading and trailing missing values).",
        )
    frame = {str(c): exog[c].to_numpy(dtype=float) for c in exog.columns}
    return frame, list(frame), 0


def _check_rank(
    design: Any, o: Orders, blocks: List[int], labels: List[str], w: np.ndarray
) -> None:
    """Refuse regressors that the differenced sample cannot tell apart."""
    arma = np.zeros(o.n_coef)
    extra = np.concatenate([np.r_[0.5, np.zeros(b - 1)] for b in blocks if b] or [[]])
    X = design(arma, np.asarray(extra, dtype=float))
    if not X.shape[1]:
        return
    size = np.sqrt((X**2).sum(axis=0))
    top = float(size.max()) if size.size else 0.0
    dead = [labels[j] for j in range(X.shape[1]) if not size[j] > 1e-10 * top]
    if not dead:
        from scipy.linalg import qr

        _, R, piv = qr(X / size, mode="economic", pivoting=True)
        diag = np.abs(np.diag(R))
        dead = [labels[piv[j]] for j in range(diag.size) if diag[j] < 1e-9 * diag[0]]
    if dead:
        raise IdentificationFailure(
            f"arimax: {', '.join(dead)} cannot be estimated: zero after "
            "differencing, or a linear combination of the other terms.",
            recovery_hint="Drop one of the terms (a step at the first observation "
            "is the constant; an input needs variation inside the sample).",
            diagnostics={"terms": dead},
        )


def _search(
    model: ArmaRegression, o: Orders, blocks: List[int], design: Any
) -> ArmaFit:
    """Maximise from several ARMA and denominator starting values, then retry
    each denominator alone from the best point."""
    active = [b for b in blocks if b]
    starts: List[np.ndarray] = []
    for extra in _delta_starts(active):
        X = design(np.zeros(o.n_coef), extra)
        rough = hannan_rissanen_start(model.w, o, X)
        for arma in (rough, np.zeros(o.n_coef)):
            starts.append(model.join(arma, extra))
            if not np.any(rough):
                break
    fit = model.maximise(starts, thorough=True)
    if len(active) > 1:
        retry, pos = [], 0
        for b in active:
            for r in (0.5, 0.9, -0.5):
                extra = fit.extra.copy()
                extra[pos : pos + b] = np.r_[r, np.zeros(b - 1)]
                retry.append(model.join(fit.arma, extra))
            pos += b
        other = model.maximise(retry, thorough=True)
        if other.loglik > fit.loglik + 1e-9:
            fit = other
    return fit


def _assemble(
    fit: ArmaFit,
    cov: np.ndarray,
    scale: float,
    labels: List[str],
    transfers: List[_Transfer],
    outliers: List[Tuple[str, int]],
    o: Orders,
    st: Dict[str, Any],
) -> ARIMAXResult:
    """Put the estimates in reading order, map them back to the units of the
    series, and derive the effects."""
    k_a, k_e = fit.arma.size, fit.extra.size
    arma_names = (
        [f"ar.L{j}" for j in range(1, o.p + 1)]
        + [f"ma.L{j}" for j in range(1, o.q + 1)]
        + [f"ar.S.L{j * o.s}" for j in range(1, o.P + 1)]
        + [f"ma.S.L{j * o.s}" for j in range(1, o.Q + 1)]
    )
    delta_names = [
        f"{tr.label}:delta{j}" for tr in transfers for j in range(1, tr.den + 1)
    ]
    raw = arma_names + delta_names + labels
    unit = np.r_[np.ones(k_a + k_e), np.full(len(labels), scale)]
    est = pd.Series(np.r_[fit.arma, fit.extra, fit.beta] * unit, index=raw)
    V = pd.DataFrame(cov * np.outer(unit, unit), index=raw, columns=raw)
    first = [k for k in labels if ":omega" not in k and not k.startswith("IO.")]
    wanted: List[str] = list(first)
    for tr in transfers:
        wanted += [f"{tr.label}:omega{j}" for j in range(tr.num + 1)]
        wanted += [f"{tr.label}:delta{j}" for j in range(1, tr.den + 1)]
    wanted += [key for key, _ in outliers] + arma_names
    est, V = est.loc[wanted], V.loc[wanted, wanted]
    with np.errstate(invalid="ignore"):
        se = pd.Series(np.sqrt(np.diag(V.to_numpy())), index=wanted)
    if not np.isfinite(se.to_numpy()).all():
        warnings.warn(
            "arimax: the observed information is not positive definite at the "
            "estimates; some standard errors are missing.",
            AssumptionWarning,
            stacklevel=3,
        )

    n, index, pre = st["n"], st["index"], st["pre"]
    idx = index if index is not None else pd.RangeIndex(n)
    state = dict(
        st,
        orders=o,
        arma=fit.arma,
        arma_names=arma_names,
        transfers=transfers,
        outliers=outliers,
        columns=list(st["inputs"]),
    )
    parts: Dict[str, np.ndarray] = {}
    for c in st["plain"]:
        parts[c] = float(est[c]) * st["inputs"][c][pre:]
    gains = []
    for tr in transfers:
        w_keys = [f"{tr.label}:omega{j}" for j in range(tr.num + 1)]
        d_keys = [f"{tr.label}:delta{j}" for j in range(1, tr.den + 1)]
        wv, dv = est[w_keys].to_numpy(float), est[d_keys].to_numpy(float)
        parts[tr.label] = _delayed(
            lag_filter(st["inputs"][tr.source], wv, dv), tr.delay
        )[pre:]
        left = 1.0 - dv.sum()
        g = wv.sum() / left
        grad = np.r_[np.full(len(w_keys), 1.0 / left), np.full(len(d_keys), g / left)]
        keys = w_keys + d_keys
        var = float(grad @ V.loc[keys, keys].to_numpy() @ grad)
        gains.append((tr.label, g, np.sqrt(var) if var >= 0 else np.nan))
        if tr.den:
            modulus = _lags.min_root_modulus(dv, -1.0)
            if modulus < 1.01:
                warnings.warn(
                    AssumptionWarning(
                        f"arimax: the denominator of {tr.label!r} has a root of "
                        f"modulus {modulus:.4f}: its effect hardly dies out and "
                        "the long-run effect is not identified.",
                        recovery_hint="For a lasting effect use a step instead "
                        "of a pulse, or difference the input.",
                    ),
                    stacklevel=3,
                )
    for key, at in outliers:
        parts[key] = float(est[key]) * _outlier_path(state, at, n)
    effects = pd.DataFrame(parts, index=idx)
    noise = pd.Series(
        st["y"] - (effects.to_numpy().sum(axis=1) if parts else 0.0),
        index=idx,
        name="noise",
    )
    n_used = st["n_used"]
    ll = fit.loglik - n_used * float(np.log(scale))
    k = len(est) + 1
    resid = np.full(n, np.nan)
    resid[n - n_used :] = fit.innovations * scale
    return ARIMAXResult(
        order=tuple(st["order"]),  # type: ignore[arg-type]
        seasonal_order=st["seas"],
        params=est,
        std_errors=se,
        sigma2=fit.sigma2 * scale**2,
        log_likelihood=ll,
        aic=-2 * ll + 2 * k,
        bic=-2 * ll + k * float(np.log(n_used)),
        aicc=-2 * ll + 2 * k + 2 * k * (k + 1) / max(n_used - k - 1, 1),
        n=n,
        n_used=n_used,
        vcov=V,
        gain=pd.DataFrame(
            [(g, s) for _, g, s in gains],
            index=[lab for lab, _, _ in gains],
            columns=["gain", "std_error"],
        ),
        effects=effects,
        noise=noise,
        residuals=pd.Series(resid, index=idx, name="residual"),
        converged=fit.converged,
        name=st["name"],
        model_info={"vce": "oim", "trend": st["det"]},
        _state=state,
    )
