"""Keane-Runkle (1992) forward-filtered 2SLS for panels (SSC ``xtkr``).

The errors of a short panel are serially correlated in an unknown way and
the instruments are predetermined, not strictly exogenous. Ordinary GLS
mixes all periods of a unit, so period ``t``'s transformed error contains
earlier and later errors and the instruments of ``t`` are no longer valid
for it. The forward filter mixes period ``t`` with *later* periods only:
with ``S`` the ``T x T`` covariance of the errors, the rows of a unit are
multiplied by the upper triangular ``P`` with ``P S P' = I``. Instruments
of period ``t``, uncorrelated with the errors of ``t`` and after, stay
valid as they are.

1. 2SLS of ``y`` on the regressors;
2. ``S`` from its residuals, any pattern over time;
3. 2SLS of the filtered ``y`` on the filtered regressors with the
   *original* instruments.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .._aliases import accepts_aliases
from .._input_validation import check_columns
from ..core._call_record import records_call
from ..core._term_names import INTERCEPT, attach_term_aliases
from ..core.results import EconometricResults
from ..exceptions import DataInsufficient, IdentificationFailure, MethodIncompatibility

__all__ = ["keane_runkle"]

_FN = "sp.keane_runkle"


def _as_list(v: Union[str, Sequence[str], None]) -> List[str]:
    if v is None:
        return []
    return [v] if isinstance(v, str) else list(v)


def _expand(
    data: pd.DataFrame, terms: List[str], id: str, time: str
) -> Tuple[List[str], Dict[str, np.ndarray]]:
    """Lag-operator terms (``L.y``, ``L(1/2).x``, ``L.D.x``) as columns.

    Returns the names the coefficients carry and the values by name.
    """
    from ..utils.tsops import TS_TERM, get_xtset, parse_ts_ops, rewrite_ts_terms

    decl = get_xtset(data)
    delta = 1.0
    if isinstance(decl, dict) and decl.get("time") == time:
        delta = float(decl.get("delta") or 1.0)
    names: List[str] = []
    values: Dict[str, np.ndarray] = {}
    for term in terms:
        hit = None if term in data.columns else TS_TERM.fullmatch(term)
        if hit is None:
            check_columns(data, {"variables": [term]}, function=_FN)
            names.append(term)
            values[term] = data[term].to_numpy(dtype=float, na_value=np.nan)
            continue
        text, cols = rewrite_ts_terms(term, data, (id, time), delta=delta)
        if hit.group("ops") is not None:
            # one column: keep the operator spelling as its name
            ops = "".join(
                f"{o}{k if k > 1 else ''}" for o, k in parse_ts_ops(hit["ops"])
            )
            label = f"{ops}.{hit['var']}"
            names.append(label)
            values[label] = cols.get(text, data.get(text, pd.Series(dtype=float)))
            values[label] = np.asarray(values[label], dtype=float)
            continue
        for k, name in zip(range(int(hit["lo"]), int(hit["hi"]) + 1), text.split()):
            tail = (hit["tail"] or "").upper()
            head = "" if k == 0 else hit["kind"].upper() + ("" if k == 1 else str(k))
            label = f"{head}{tail}.{hit['var']}" if head or tail else hit["var"]
            source = cols[name] if name in cols else data[name]
            names.append(label)
            values[label] = np.asarray(source, dtype=float)
    return names, values


def _tsls(
    y: np.ndarray, W: np.ndarray, Z: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(b, residuals, (W' P_Z W)^-1)`` with ``Z`` of full column rank."""
    Q, _ = np.linalg.qr(Z)
    A = Q.T @ W
    s = np.linalg.svd(A, compute_uv=False)
    if s[-1] <= 1e-9 * s[0]:
        raise IdentificationFailure(
            f"{_FN}: the instruments do not identify every coefficient (the "
            "projected regressors are rank deficient).",
            recovery_hint="Drop collinear regressors or add instruments that "
            "move the endogenous ones.",
        )
    bread = np.linalg.inv(A.T @ A)
    b = bread @ (A.T @ (Q.T @ y))
    return b, y - W @ b, bread


def _independent(Z: np.ndarray) -> np.ndarray:
    """The columns of ``Z`` without those spanned by earlier ones."""
    keep: List[int] = []
    Q = np.zeros((Z.shape[0], 0))
    for j in range(Z.shape[1]):
        v = Z[:, j]
        r = v - Q @ (Q.T @ v)
        r = r - Q @ (Q.T @ r)
        if np.linalg.norm(r) > 1e-9 * max(float(np.linalg.norm(v)), 1e-300):
            keep.append(j)
            Q = np.column_stack([Q, r / np.linalg.norm(r)])
    return Z[:, keep]


def _period_covariance(
    e: np.ndarray, rows: List[np.ndarray], pos: np.ndarray, m: int
) -> Tuple[np.ndarray, str]:
    """``m x m`` covariance of the residuals over time, and how it was got."""
    from .pggls import _em_omega

    E = np.zeros((len(rows), m))
    M = np.zeros((len(rows), m))
    for i, r in enumerate(rows):
        E[i, pos[r]], M[i, pos[r]] = e[r], 1.0
    count = M.T @ M
    if np.any(count == 0):
        a, b = np.argwhere(count == 0)[0]
        raise DataInsufficient(
            f"{_FN}: no unit is observed in both periods {a + 1} and {b + 1} of "
            f"the {m}, so their error covariance is not identified.",
            recovery_hint="Restrict the sample to periods that overlap.",
        )
    S = E.T @ E / count
    rule = "residual cross-products"
    eig = np.linalg.eigvalsh(S)
    if eig[0] <= 1e-9 * eig[-1] and np.any(M == 0):
        S, _ = _em_omega(e, rows, pos, m, False)
        eig = np.linalg.eigvalsh(S)
        rule = "maximum likelihood (the pairwise one is not positive definite)"
    if eig[0] <= 1e-9 * eig[-1]:
        raise DataInsufficient(
            f"{_FN}: the {m} x {m} covariance of the errors over time, from "
            f"{len(rows)} units, is singular; the filter needs its inverse.",
            recovery_hint="The estimator is for many units and few periods: use "
            "fewer periods, or sp.xtabond with collapse=True.",
            diagnostics={"n_units": len(rows), "n_periods": m},
        )
    return S, rule


@records_call("keane_runkle")
@accepts_aliases(entity="id", robust="vce")
def keane_runkle(
    data: pd.DataFrame,
    y: str,
    x: Union[str, Sequence[str], None] = None,
    endog: Union[str, Sequence[str], None] = None,
    instruments: Union[str, Sequence[str], None] = None,
    *,
    id: str,
    time: str,
    constant: bool = True,
    time_demean: bool = False,
    vce: Optional[str] = None,
    alpha: float = 0.05,
) -> EconometricResults:
    """
    Keane-Runkle forward-filtered 2SLS for panel data.

    Instrumental variables for a short panel whose errors are serially
    correlated in an unrestricted way, with instruments that only need to
    be uncorrelated with the current and future errors (predetermined). It
    is the counterpart of the SSC command ``xtkr`` for Stata. It uses far
    fewer moments than Arellano-Bond GMM.

    Parameters
    ----------
    data : pd.DataFrame
        Long panel, one row per unit and period.
    y : str
        Dependent variable. Like all the variable arguments it can carry
        Stata's lag and difference operators (``"D.y"``), read from
        ``time``.
    x : str or list of str, optional
        Exogenous regressors; they instrument themselves.
    endog : str or list of str, optional
        Endogenous regressors, a lagged dependent variable (``"L.y"``)
        included. Without any, the fit is forward-filtered least squares.
    instruments : str or list of str, optional
        Excluded instruments, at least as many as ``endog``. Lag lists such
        as ``"L(1/2).x"`` and ``"L(0/1).D.x"`` are read.
    id, time : str
        Unit and period columns.
    constant : bool, default True
        Include a constant among the regressors and the instruments.
        ``False`` is ``xtkr``'s ``nocons``.
    time_demean : bool, default False
        Subtract the period means from every variable first (``xtkr``'s
        ``tdum``). It stands in for period dummies, which the filter makes
        collinear.
    vce : {'nonrobust', 'robust'}, optional
        ``'nonrobust'`` (default): ``(X*' P_Z X*)^{-1}`` for the filtered
        regressors ``X*``. The filter scales the errors to unit variance,
        so no estimate of it is needed. ``'robust'`` clusters on the unit
        and allows the covariance over time to differ between units.
    alpha : float, default 0.05

    Returns
    -------
    EconometricResults
        z inference. ``model_info`` has the estimated covariance of the
        errors over time (``'omega'``), the first-step 2SLS coefficients
        (``'first_step'``), ``'n_groups'``, ``'n_periods'`` and
        ``'n_instruments'``.

    Notes
    -----
    Step 1 is 2SLS; its residuals give ``S``, the ``T x T`` covariance of a
    unit's errors. With ``P`` upper triangular and ``P S P' = I``, row
    ``t`` of ``P`` combines the errors of period ``t`` and later, so an
    instrument that is uncorrelated with those stays valid. Step 2 is 2SLS
    of ``P y_i`` on ``P X_i`` with the instruments ``Z_i`` unfiltered.

    To remove unit effects, either write the model in first differences
    and instrument with levels, or keep the levels and instrument with
    differences: ``y="D.y", x="D.x", endog="L.D.y",
    instruments=["L2.y", "L(1/2).x"]``.

    Coefficients equal those of ``xtkr`` to rounding on a balanced panel
    (after ``set type double``; its working variables are floats otherwise).
    Its standard errors are these times one scalar, the same for every
    coefficient and near one (0.998 to 1.007 on the test data).

    ``xtkr`` refuses unbalanced panels. Here a unit is filtered with the
    part of ``S`` for the periods it is seen in. ``S`` averages the
    products of the periods observed together; when that is not positive
    definite, the maximum likelihood estimate takes its place.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> n, periods = 200, 6
    >>> mu = rng.normal(size=n)
    >>> x = rng.normal(size=(n, periods)) + mu[:, None]
    >>> y = np.zeros((n, periods))
    >>> y[:, 0] = mu / 0.5 + rng.normal(size=n)
    >>> for t in range(1, periods):
    ...     y[:, t] = 0.5 * y[:, t - 1] + x[:, t] + mu + rng.normal(size=n)
    >>> df = pd.DataFrame({"id": np.repeat(np.arange(n), periods),
    ...                    "t": np.tile(np.arange(periods), n),
    ...                    "y": y.ravel(), "x": x.ravel()})
    >>> fit = sp.keane_runkle(df, y="D.y", x="D.x", endog="L.D.y",
    ...                       instruments=["L2.y", "L.x"], id="id", time="t")
    >>> list(fit.params.index)
    ['D.x', 'LD.y', 'Intercept']

    References
    ----------
    Keane, M. P. and Runkle, D. E. (1992). On the Estimation of Panel-Data
    Models With Serial Correlation When Instruments Are Not Strictly
    Exogenous. *Journal of Business & Economic Statistics*.
    [@keane1992estimation]
    """
    from ..core._vcov_spec import parse_se_request

    req = parse_se_request(
        vce, None, function="keane_runkle", supported=("nonrobust", "robust")
    )
    check_columns(data, {"id": id, "time": time}, function=_FN)
    xs, en, iv = _as_list(x), _as_list(endog), _as_list(instruments)
    (y_name,), y_val = _expand(data, [y], id, time)
    (x_names, x_val), (e_names, e_val), (z_names, z_val) = (
        _expand(data, v, id, time) for v in (xs, en, iv)
    )
    if not x_names and not e_names:
        raise MethodIncompatibility(
            f"{_FN}: the model has no regressor.",
            recovery_hint="Name regressors in x= or endog=.",
        )
    if len(set(z_names) - set(x_names)) < len(e_names):
        raise IdentificationFailure(
            f"{_FN}: {len(e_names)} endogenous regressor(s) need at least as "
            f"many excluded instruments; got {len(set(z_names) - set(x_names))}.",
            recovery_hint="Add variables or lags to instruments=.",
        )
    values = {**y_val, **x_val, **e_val, **z_val}
    frame = pd.DataFrame(values, index=data.index)
    ok = frame.notna().all(axis=1) & data[[id, time]].notna().all(axis=1)
    frame = frame.loc[ok.to_numpy()]
    codes, units = pd.factorize(data.loc[ok.to_numpy(), id], sort=True)
    pos, periods = pd.factorize(data.loc[ok.to_numpy(), time], sort=True)
    n, N, m = len(frame), len(units), len(periods)
    order = np.lexsort((pos, codes))
    frame, codes, pos = frame.iloc[order], codes[order], pos[order]
    if n and np.any((np.diff(codes) == 0) & (np.diff(pos) == 0)):
        raise MethodIncompatibility(
            f"{_FN}: a unit has several rows in one period ({id!r}, {time!r}).",
            recovery_hint="Aggregate or drop the duplicated rows.",
        )
    names = x_names + e_names + ([INTERCEPT] if constant else [])
    k = len(names)
    if N < 2 or n <= k:
        raise DataInsufficient(
            f"{_FN}: {n} complete rows of {N} unit(s) for {k} coefficients.",
            recovery_hint="Lags and differences cost periods; check for missing "
            "values. A panel observed every second year needs sp.xtset(data, "
            "id=, time=, delta=2) for L. and D. to find the period before.",
            diagnostics={"n_obs": n, "n_units": N},
        )
    arr = frame.to_numpy(dtype=float)
    if time_demean:
        count = np.bincount(pos, minlength=m).astype(float)
        means = np.zeros((m, arr.shape[1]))
        np.add.at(means, pos, arr)
        arr = arr - (means / count[:, None])[pos]
    col = {name: arr[:, j] for j, name in enumerate(frame.columns)}
    one = [np.ones(n)] if constant else []
    yv = col[y_name]
    W = np.column_stack([col[v] for v in x_names + e_names] + one)
    Z = _independent(
        np.column_stack([col[v] for v in x_names] + one + [col[v] for v in z_names])
    )
    Q_z = np.linalg.qr(Z)[0]
    if min(_independent(M).shape[1] for M in (W, Q_z @ (Q_z.T @ W))) < k:
        raise IdentificationFailure(
            f"{_FN}: the {k} coefficients are rank deficient: the regressors are "
            "collinear, or the instruments do not move them independently.",
            recovery_hint="Drop the redundant regressor, or add instruments.",
            diagnostics={"regressors": names, "n_instruments": Z.shape[1]},
        )
    b1, e1, _ = _tsls(yv, W, Z)

    rows = np.split(np.arange(n), np.flatnonzero(np.diff(codes)) + 1)
    S, rule = _period_covariance(e1, rows, pos, m)
    filters: Dict[bytes, np.ndarray] = {}
    stacked = np.column_stack([yv, W])
    for r in rows:
        p = pos[r]
        key = p.tobytes()
        if key not in filters:
            # P S P' = I with P upper triangular: transpose of the lower
            # Cholesky factor of the inverse
            filters[key] = np.linalg.cholesky(np.linalg.inv(S[np.ix_(p, p)])).T
        stacked[r] = filters[key] @ stacked[r]
    ys, Ws = stacked[:, 0], stacked[:, 1:]
    b, e, bread = _tsls(ys, Ws, Z)
    if req.kind == "robust":
        Q, _ = np.linalg.qr(Z)
        score = (Q @ (Q.T @ Ws)) * e[:, None]
        sums = np.zeros((N, k))
        np.add.at(sums, codes, score)
        V = bread @ (sums.T @ sums) @ bread * N / (N - 1)
    else:
        V = bread
    se = np.sqrt(np.diag(V))
    info: Dict[str, Any] = {
        "model_type": "Keane-Runkle forward-filtered 2SLS",
        "method": "keane_runkle",
        "robust": req.kind,
        "cluster": id if req.kind == "robust" else None,
        "n_groups": N,
        "n_periods": m,
        "n_instruments": Z.shape[1],
        "endog": e_names,
        "instruments": z_names,
        "time_demean": bool(time_demean),
        "omega": pd.DataFrame(S, index=periods, columns=periods),
        "omega_rule": rule,
        "first_step": pd.Series(b1, index=names),
        "alpha": alpha,
        "citation_key": "keane1992estimation",
    }
    if req.kind == "robust":
        info["n_clusters"] = N
    result = EconometricResults(
        params=pd.Series(b, index=names),
        std_errors=pd.Series(se, index=names),
        model_info=info,
        data_info={
            "nobs": n,
            "n_obs": n,
            "dependent_var": y_name,
            "var_cov": V,
            "var_names": names,
            "df_resid": n - k,
            "inference": "z",
        },
        diagnostics={
            "N units": N,
            "N periods": m,
            "N instruments": Z.shape[1],
        },
    )
    return attach_term_aliases(result, {"_cons": INTERCEPT}, _FN)
