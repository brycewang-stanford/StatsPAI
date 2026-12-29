"""Design, covariance and choice probabilities of ``sp.mprobit``.

Module-level so that a fitted result can carry a picklable ``predict``:
the probabilities on new data (Stata ``predict`` after ``cmmprobit`` /
``mprobit`` on changed data, R ``predict(fit, newdata=)``) and at given
parameters (Stata ``from(b) iterate(0)``). ``sp.mprobit`` builds its
likelihood from the same functions, so a prediction on the estimation data
at the estimate reproduces ``model_info['probabilities']``.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from ..exceptions import MethodIncompatibility


def long_design(
    df: pd.DataFrame,
    xs: Sequence[str],
    zs: Sequence[str],
    alts: Sequence[Any],
    base: Any,
    constants: bool,
) -> np.ndarray:
    """``d V / d beta`` (cases x alternatives x coefficients).

    ``df`` is sorted by case and alternative with every alternative listed
    once per case. Alternative-specific regressors ``xs`` take one
    coefficient each; case variables ``zs`` (and the constant) one per
    alternative but the base, zero for the base.
    """
    J = len(alts)
    n = len(df) // J
    X = (
        df[list(xs)].to_numpy(dtype=float).reshape(n, J, len(xs))
        if xs
        else np.zeros((n, J, 0))
    )
    Zc = df[list(zs)].to_numpy(dtype=float).reshape(n, J, len(zs))[:, 0, :]
    if zs and not np.allclose(
        df[list(zs)].to_numpy(dtype=float).reshape(n, J, len(zs)), Zc[:, None, :]
    ):
        raise MethodIncompatibility(
            "sp.mprobit: a case_vars column varies within a case.",
            recovery_hint="Put regressors that vary over alternatives in x=.",
        )
    if constants:
        Zc = np.column_stack([Zc, np.ones(n)])
    kx, kz = len(xs), Zc.shape[1]
    others = [a for a in alts if a != base]
    design = np.zeros((n, J, kx + kz * len(others)))
    design[:, :, :kx] = X
    col_of = {a: i for i, a in enumerate(alts)}
    for row, a in enumerate(others):
        design[:, col_of[a], kx + row * kz : kx + (row + 1) * kz] = Zc
    return design


def covariance(tail: np.ndarray, kind: Tuple[str, str], d: int) -> np.ndarray:
    """Covariance of the errors differenced with the base, in ``order``."""
    if kind[0] == "independent":
        sd = np.ones(d)
        if tail.size:
            sd[1:] = np.exp(tail)
        return np.asarray(np.diag(sd**2) + 1.0)
    L = np.zeros((d, d))
    L[0, 0] = np.sqrt(2.0)
    L[np.arange(1, d), np.arange(1, d)] = np.exp(tail[: d - 1])
    position = d - 1
    for i in range(1, d):
        for j in range(i):
            L[i, j] = tail[position]
            position += 1
    return np.asarray(L @ L.T)


def difference_maps(
    alts: Sequence[Any], base: Any, order: Sequence[Any]
) -> Dict[int, Tuple[np.ndarray, List[int]]]:
    """For each alternative ``j``: the differences ``e_k - e_j``, ``k != j``,
    as a linear map of the base-differenced errors (``e_base = 0``)."""
    d = len(alts) - 1
    col_of = {a: i for i, a in enumerate(alts)}
    b_col = col_of[base]
    order = list(order)
    maps: Dict[int, Tuple[np.ndarray, List[int]]] = {}
    for a in alts:
        j = col_of[a]
        rest = [col_of[k] for k in alts if k != a]
        A = np.zeros((d, d))
        for row, k_col in enumerate(rest):
            if k_col != b_col:
                A[row, order.index(alts[k_col])] += 1.0
            if j != b_col:
                A[row, order.index(a)] -= 1.0
        maps[j] = (A, rest)
    return maps


def choice_probabilities(
    V: np.ndarray, theta: np.ndarray, state: Dict[str, Any]
) -> np.ndarray:
    """Cases x alternatives probabilities at utilities ``V`` and ``theta``.

    The integration rule is the one the fit finished with: Gauss-Legendre
    (GHK form) up to four alternatives, 1-D Gauss-Hermite under
    independent errors with five or more, Halton points otherwise.
    """
    from .mprobit import _hermite_nodes, _independent_probability, _nodes, _orthant

    alts, order = list(state["alts"]), list(state["order"])
    J, d = len(alts), len(alts) - 1
    sigma = covariance(
        np.asarray(theta[state["k_beta"] :], dtype=float), state["structure"], d
    )
    n = V.shape[0]
    out = np.empty((n, J))
    if state["structure"][0] == "independent" and d - 1 > 2:
        col_of = {a: i for i, a in enumerate(alts)}
        sd = np.ones(J)
        for m, a in enumerate(order):
            sd[col_of[a]] = np.sqrt(sigma[m, m] - 1.0)
        nodes = _hermite_nodes(int(state["n_points"] or 64))
        for j in range(J):
            out[:, j] = _independent_probability(V, sd, j, nodes)
        return out
    rule = _nodes(d - 1, state["n_points"])
    for j, (A, rest) in difference_maps(alts, state["base"], order).items():
        chol = np.linalg.cholesky(A @ sigma @ A.T)
        out[:, j] = _orthant(V[:, [j]] - V[:, rest], chol, *rule)
    return out


def choice_effect(
    state: Dict[str, Any],
    cov: np.ndarray,
    variable: str,
    outcome: Any,
    alternative: Any,
) -> Tuple[float, float]:
    """Average effect on ``P(outcome)`` of a unit change in ``variable`` for
    ``alternative``, with a delta-method standard error."""
    xs, alts = state["xs"], state["alts"]
    if variable not in xs:
        raise MethodIncompatibility(
            f"sp.mprobit: {variable!r} is not an alternative-specific regressor.",
            recovery_hint=f"Choose one of {xs}.",
        )
    position = xs.index(variable)
    out_col, at_col = alts.index(outcome), alts.index(alternative)
    design, k_beta = state["design"], state["k_beta"]
    theta = np.asarray(state["theta"], dtype=float)
    step = 1e-4 * max(1.0, float(np.std(design[:, :, position])))

    def average(t: np.ndarray) -> float:
        V = design @ t[:k_beta]
        up, down = V.copy(), V.copy()
        up[:, at_col] += t[position] * step
        down[:, at_col] -= t[position] * step
        hi = choice_probabilities(up, t, state)[:, out_col]
        lo = choice_probabilities(down, t, state)[:, out_col]
        return float(np.mean((hi - lo) / (2.0 * step)))

    g = np.zeros(theta.size)
    for m in range(theta.size):
        h = 1e-5 * max(1.0, abs(theta[m]))
        hi_t, lo_t = theta.copy(), theta.copy()
        hi_t[m] += h
        lo_t[m] -= h
        g[m] = (average(hi_t) - average(lo_t)) / (2.0 * h)
    return average(theta), float(np.sqrt(g @ cov @ g))


def bound_mprobit_predict(
    state: Dict[str, Any],
    data: Optional[pd.DataFrame] = None,
    what: str = "pr",
    newdata: Optional[pd.DataFrame] = None,
    params: Any = None,
) -> pd.DataFrame:
    """Predictions of a ``sp.mprobit`` fit (picklable via partial).

    Parameters
    ----------
    data : DataFrame, optional
        Long-format data, one row per case and alternative, holding the
        case identifier, the alternatives variable and the regressors (the
        outcome is not needed). After a fit on wide data: one row per case
        with the case variables. Default: the estimation sample.
    what : {'pr', 'xb'}, default 'pr'
        ``'pr'`` (also ``'mean'``): choice probabilities; ``'xb'`` (also
        ``'link'``): the deterministic utilities ``V``, zero for the base
        alternative.
    newdata : DataFrame, optional
        Alias of ``data`` (the R spelling).
    params : array-like or Series, optional
        Parameters to evaluate at instead of the estimate, in the order of
        ``result.params`` (Stata ``from(b) iterate(0)``). A Series is
        aligned by name.

    Returns
    -------
    DataFrame
        One row per case (indexed by the case identifier), one column per
        alternative.
    """
    key = str(what).lower()
    if key not in ("pr", "mean", "xb", "link"):
        raise MethodIncompatibility(
            f"predict(): what={what!r} is not available after mprobit; use "
            "'pr' (probabilities) or 'xb' (utilities).",
            recovery_hint="what='pr' or what='xb'.",
            diagnostics={"what": repr(what)},
        )
    if data is not None and newdata is not None:
        raise MethodIncompatibility(
            "mprobit predict(): pass the new data once, as data= or newdata=.",
            recovery_hint="Drop one of data= / newdata=.",
        )
    data = newdata if data is None else data
    names = list(state["names"])
    theta = np.asarray(state["theta"], dtype=float)
    if params is not None:
        if isinstance(params, pd.Series):
            unknown = [p for p in params.index if p not in names]
            absent = [p for p in names if p not in params.index]
            if unknown or absent:
                raise MethodIncompatibility(
                    "predict(): params= does not name the parameters of the "
                    f"fit (unknown {unknown}, missing {absent}).",
                    recovery_hint="Start from result.params and change values.",
                    diagnostics={"unknown": unknown, "missing": absent},
                )
            theta = params.reindex(names).to_numpy(dtype=float)
        else:
            theta = np.asarray(params, dtype=float).ravel()
            if theta.size != len(names):
                raise MethodIncompatibility(
                    f"predict(): params= has {theta.size} values; the fit has "
                    f"{len(names)} ({names}).",
                    recovery_hint="Start from result.params and change values.",
                )
        if not np.all(np.isfinite(theta)):
            raise MethodIncompatibility(
                "predict(): params= has a non-finite value.",
                recovery_hint="Pass finite parameter values.",
            )
    alts = list(state["alts"])
    if data is None:
        design = state["design"]
        index = state["case_index"]
    else:
        design, index = _design_on(data, state)
    V = design @ theta[: state["k_beta"]]
    columns = [str(a) for a in alts]
    if key in ("xb", "link"):
        return pd.DataFrame(V, index=index, columns=columns)
    return pd.DataFrame(
        choice_probabilities(V, theta, state), index=index, columns=columns
    )


def wide_frame(data: pd.DataFrame, state: Dict[str, Any]) -> pd.DataFrame:
    """The rows of wide ``data`` a fit on them uses."""
    missing = [c for c in state["zs"] if c not in data.columns]
    if missing:
        raise MethodIncompatibility(
            f"margins after mprobit: column(s) {missing} are not in data.",
            recovery_hint="Pass the data the model was fitted on, one row per case.",
            diagnostics={"missing": missing},
        )
    used = [*state["zs"], *(c for c in state["wide"] if c in data.columns)]
    return data.dropna(subset=list(dict.fromkeys(used)))


def repeat_cases(data: pd.DataFrame, state: Dict[str, Any]) -> pd.DataFrame:
    """Each row of wide ``data`` once per alternative, with the case and
    alternative columns of the fit."""
    alts, n = list(state["alts"]), len(data)
    long = data.iloc[np.repeat(np.arange(n), len(alts))].reset_index(drop=True)
    long[state["chid"]] = np.repeat(np.arange(n), len(alts))
    long[state["alt"]] = pd.Series(alts * n, index=long.index)
    return long


def _wide_design(data: pd.DataFrame, state: Dict[str, Any]) -> Tuple[np.ndarray, Any]:
    """Design of new data with one row per case."""
    zs, alts = list(state["zs"]), list(state["alts"])
    missing = [c for c in zs if c not in data.columns]
    if missing:
        raise MethodIncompatibility(
            f"predict(): column(s) {missing} are not in the new data.",
            recovery_hint="Pass one row per case with the regressors of the fit.",
            diagnostics={"missing": missing},
        )
    frame = data[zs]
    if frame.isna().any().any():
        raise MethodIncompatibility(
            "predict(): the new data have missing values in "
            f"{frame.columns[frame.isna().any()].tolist()}.",
            recovery_hint="Drop or fill the incomplete cases first.",
        )
    long = frame.iloc[np.repeat(np.arange(len(frame)), len(alts))]
    design = long_design(long, [], zs, alts, state["base"], state["constants"])
    return design, data.index


def _design_on(data: pd.DataFrame, state: Dict[str, Any]) -> Tuple[np.ndarray, Any]:
    if not isinstance(data, pd.DataFrame):
        raise MethodIncompatibility(
            "predict(): new data after mprobit must be a DataFrame laid out as "
            "the data of the fit.",
            recovery_hint="One row per case and alternative; one row per case "
            "after a fit on wide data.",
            diagnostics={"data_type": data.__class__.__name__},
        )
    if state.get("wide"):
        return _wide_design(data, state)
    chid, alt = state["chid"], state["alt"]
    xs, zs = list(state["xs"]), list(state["zs"])
    cols = list(dict.fromkeys([chid, alt] + xs + zs))
    missing = [c for c in cols if c not in data.columns]
    if missing:
        raise MethodIncompatibility(
            f"predict(): column(s) {missing} are not in the new data.",
            recovery_hint="Pass long-format data with the case identifier, "
            "the alternatives variable and the regressors of the fit.",
            diagnostics={"missing": missing},
        )
    df = data[cols]
    if df.isna().any().any():
        raise MethodIncompatibility(
            "predict(): the new data have missing values in "
            f"{df.columns[df.isna().any()].tolist()}; a case needs every "
            "alternative to have a probability.",
            recovery_hint="Drop or fill the incomplete cases first.",
        )
    df = df.sort_values([chid, alt])
    alts = list(state["alts"])
    J = len(alts)
    sizes = df.groupby(chid, sort=False)[alt].agg(["size", "nunique"])
    listed = set(pd.unique(df[alt]).tolist())
    if listed != set(alts) or not (
        sizes["size"].eq(J).all() and sizes["nunique"].eq(J).all()
    ):
        raise MethodIncompatibility(
            "predict(): every case of the new data must list each of the "
            f"fitted alternatives {alts} exactly once.",
            recovery_hint="Prediction for a changed choice set needs a refit.",
        )
    design = long_design(df, xs, zs, alts, state["base"], state["constants"])
    return design, sizes.index
