"""Least trimmed squares regression.

LTS minimises the sum of the ``h`` smallest squared residuals, so up to
``n - h`` observations may be arbitrary. The search follows the C-steps of
Rousseeuw and Van Driessen (2006): refitting on the ``h`` observations that
a candidate fits best never increases the objective.
"""

from __future__ import annotations

import warnings
from itertools import combinations, islice
from math import comb
from typing import Any, Dict, Iterator, List, Optional, Tuple

import numpy as np
import pandas as pd

from ..core._linalg import lstsq as _lstsq
from ..core._linalg import matrix_rank as _matrix_rank
from ..core._linalg import pinv as _pinv
from ..core.results import EconometricResults
from ..core.utils import create_design_matrices
from ..exceptions import (
    AssumptionWarning,
    DataInsufficient,
    IdentificationFailure,
    MethodIncompatibility,
)

__all__ = ["ltsreg"]

_ALL_SUBSETS = 50_000  # C(n, h) up to which every h-subset is fitted
_ALL_ELEMENTAL = 10_000  # C(n, p) up to which every elemental start is used
_CUT = 0.9875  # observations beyond this normal quantile are dropped
_SIM_ROWS = 200  # rows of the design used to simulate the scale corrections
_BATCH = 2_000_000  # residuals held at once


def _coverage_size(coverage: float, n: int, p: int) -> int:
    """``h`` between ``[(n + p + 1) / 2]`` (coverage 0.5) and ``n``."""
    low = (n + p + 1) // 2
    return int(np.floor(2 * low - n + 2 * (n - low) * coverage))


def _fit_rows(X: np.ndarray, Y: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Least squares on each row set: ``rows`` is ``m x h``, ``Y`` ``n`` or
    ``m x n``; returns ``m x p``. Singular sets give a minimum-norm fit."""
    Xs = X[rows]
    ys = Y[rows] if Y.ndim == 1 else np.take_along_axis(Y, rows, axis=1)
    A = np.einsum("mhi,mhj->mij", Xs, Xs)
    c = np.einsum("mhi,mh->mi", Xs, ys)
    out: np.ndarray = np.einsum(
        "mij,mj->mi", np.linalg.pinv(A, rcond=1e-11, hermitian=True), c
    )
    return out


def _smallest(X: np.ndarray, Y: np.ndarray, B: np.ndarray, h: int) -> Any:
    """Rows of the ``h`` smallest squared residuals and their sum."""
    r2 = (Y - B @ X.T) ** 2
    if h >= X.shape[0]:
        rows = np.broadcast_to(np.arange(X.shape[0]), r2.shape)
    else:
        rows = np.argpartition(r2, h - 1, axis=1)[:, :h]
    return rows, np.take_along_axis(r2, rows, axis=1).sum(axis=1)


def _c_steps(
    X: np.ndarray, Y: np.ndarray, B: np.ndarray, h: int, steps: int
) -> Tuple[np.ndarray, np.ndarray]:
    """``steps`` C-steps (until no change when that comes first)."""
    rows, obj = _smallest(X, Y, B, h)
    for _ in range(steps):
        B = _fit_rows(X, Y, rows)
        rows, new = _smallest(X, Y, B, h)
        done = bool(np.all(obj - new <= 1e-12 * np.abs(obj)))
        obj = new
        if done:
            break
    return B, obj


def _chunks(items: Iterator[Any], size: int) -> Iterator[np.ndarray]:
    while True:
        block = list(islice(items, size))
        if not block:
            return
        yield np.asarray(block, dtype=np.intp)


def _search(
    X: np.ndarray,
    y: np.ndarray,
    h: int,
    n_resample: int,
    n_keep: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, float, str]:
    """The best fit found, its objective and how it was searched."""
    n, p = X.shape
    size = max(_BATCH // n, 1)
    if comb(n, h) <= _ALL_SUBSETS:
        how = "exact"
        starts = _chunks(combinations(range(n), h), max(_BATCH // (h * p), 1))
        steps = 0
    elif comb(n, p) <= _ALL_ELEMENTAL:
        how = "all elemental subsets"
        starts = _chunks(combinations(range(n), p), size)
        steps = 500
    else:
        how = "random elemental subsets"
        draws = iter([rng.choice(n, size=p, replace=False) for _ in range(n_resample)])
        starts = _chunks(draws, size)
        # two steps and then the best n_keep only, when all would be costly
        steps = 500 if n_resample * n <= 250_000 else 2
    keep_b: List[np.ndarray] = []
    keep_o: List[np.ndarray] = []
    for rows in starts:
        B, obj = _c_steps(X, y, _fit_rows(X, y, rows), h, steps)
        _, best = np.unique(np.round(obj, 10), return_index=True)
        best = best[:n_keep]
        keep_b.append(B[best])
        keep_o.append(obj[best])
    B = np.vstack(keep_b)
    # several starts end in one place: keep different candidates
    _, order = np.unique(np.round(np.concatenate(keep_o), 10), return_index=True)
    B, obj = _c_steps(X, y, B[order[:n_keep]], h, 500)
    j = int(np.argmin(obj))
    return B[j], float(obj[j]), how


def _consistency(share: float) -> float:
    """Factor that makes the root mean square of the ``share`` smallest
    squared normal residuals consistent for sigma."""
    from scipy.stats import norm

    if share >= 1.0:
        return 1.0
    q = norm.ppf((1.0 + share) / 2.0)
    return float(1.0 / np.sqrt(1.0 - 2.0 * q * norm.pdf(q) / share))


def _simulated_corrections(
    X: np.ndarray, h: int, rng: np.random.Generator
) -> Tuple[float, float]:
    """Factors that make the raw and the reweighted scale unbiased for
    normal errors on this design (the idea of Pison, Van Aelst and Willems
    2002, who tabulated them for normal designs)."""
    from scipy.stats import norm

    full = X.shape[0]
    if full > _SIM_ROWS:
        # the bias is of order 1 / n: take it from a subsample of the design
        rows = rng.choice(full, size=_SIM_ROWS, replace=False)
        share = h / full
        X, h = X[rows], int(round(share * _SIM_ROWS))
    n, p = X.shape
    shrink = n / full
    reps, starts = (500, 30) if n <= 100 else (200, 20)
    E = rng.normal(size=(reps, n))
    best_b = np.zeros((reps, p))
    best_o = np.full(reps, np.inf)
    for _ in range(starts):
        rows = np.argpartition(rng.random((reps, n)), p - 1, axis=1)[:, :p]
        B, obj = _c_steps(X, E, _fit_rows(X, E, rows), h, 3)
        better = obj < best_o
        best_b[better], best_o[better] = B[better], obj[better]
    _, best_o = _c_steps(X, E, best_b, h, 50)
    B, _ = _c_steps(X, E, best_b, h, 50)
    raw = np.sqrt(best_o / h) * _consistency(h / n)
    c_raw = 1.0 / float(raw.mean())
    W = np.abs(E - B @ X.T) <= norm.ppf(_CUT) * (c_raw * raw)[:, None]
    A = np.einsum("mn,ni,nj->mij", W.astype(float), X, X)
    c = (W * E) @ X
    B2 = np.einsum("mij,mj->mi", _pinv(A, hermitian=True), c)
    r2 = np.where(W, (E - B2 @ X.T) ** 2, 0.0).sum(axis=1)
    kept = W.sum(axis=1)
    factor = np.array([_consistency(k / n) for k in kept])
    rew = np.sqrt(r2 / np.maximum(kept - 1, 1)) * factor
    c_rew = 1.0 / float(rew.mean())
    return 1.0 + shrink * (c_raw - 1.0), 1.0 + shrink * (c_rew - 1.0)


def ltsreg(
    formula: str,
    data: pd.DataFrame,
    *,
    coverage: float = 0.5,
    h: Optional[int] = None,
    reweight: bool = True,
    small_sample: bool = True,
    n_resample: int = 500,
    n_keep: int = 10,
    seed: Optional[int] = 0,
    alpha: float = 0.05,
) -> EconometricResults:
    """Least trimmed squares regression (FAST-LTS) with reweighting.

    Minimises the sum of the ``h`` smallest squared residuals
    [@rousseeuw1984least], which resists up to about ``n - h`` arbitrary
    observations, outliers in the regressors included, and then refits by
    least squares on the observations that are not outlying. Counterpart of
    R ``robustbase::ltsReg`` and ``MASS::lqs(method = "lts")``.

    Parameters
    ----------
    formula : str
        Regression formula, e.g. ``"y ~ x1 + x2"``.
    data : pd.DataFrame
    coverage : float, default 0.5
        In [0.5, 1]. 0.5 gives the smallest ``h``, ``[(n + p + 1) / 2]``,
        and the highest breakdown point; 1 is least squares; in between
        ``h`` is interpolated (``alpha`` of ``ltsReg``). 0.75 is a common
        compromise when at most a quarter of the data can be bad.
    h : int, optional
        The number of residuals kept, given directly. ``MASS::lqs`` has
        ``h = floor(n / 2) + floor((p + 1) / 2)``.
    reweight : bool, default True
        Report least squares on the observations whose raw residual is
        within 2.24 (the 0.9875 normal quantile) robust standard
        deviations. ``False`` reports the raw LTS coefficients, without
        standard errors.
    small_sample : bool, default True
        Correct the two residual scales for their bias in small samples.
        The factors are simulated for the design at hand with normal
        errors; ``ltsReg`` uses a formula fitted to such simulations
        [@pison2002small]. They matter: with 21 observations and 4
        coefficients the raw scale is too small by almost a half, and good
        observations would be dropped. ``False`` is ``ltsReg(use.correction
        = FALSE)``. Above 200 rows the bias is simulated on 200 of them
        and scaled by ``200 / n``.
    n_resample : int, default 500
        Random elemental starts, when there are too many to try them all.
    n_keep : int, default 10
        Best candidates iterated to convergence.
    seed : int, optional
        Seed of the starts and of the simulated corrections.
    alpha : float, default 0.05
        Level of the confidence intervals.

    Returns
    -------
    EconometricResults
        ``model_info`` holds ``raw_coefficients``, ``raw_scale``,
        ``scale`` (of the reweighted fit), ``objective`` (the trimmed sum
        of squares), ``h``, ``weights`` (1 for the observations kept, 0 for
        those flagged as outliers), ``search``, and the two corrections.

    Notes
    -----
    The search is exact when there are at most 50,000 subsets of size
    ``h`` (``n <= 18`` at half coverage): every one is fitted. With at most
    10,000 subsets of ``p`` observations each starts the C-steps
    [@rousseeuw2006computing], which is deterministic; beyond that
    ``n_resample`` random ones do, reproducible through ``seed``.
    ``model_info['search']`` says which.

    The standard errors are those of least squares on the kept
    observations, as ``summary(ltsReg)`` prints. They take the selection as
    given and are too small as a result; for inference
    :func:`sp.robreg` (MM estimation) accounts for the weighting.

    See Also
    --------
    statspai.robreg : M, S and MM estimation.

    Examples
    --------
    >>> import numpy as np, pandas as pd, statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> x = rng.normal(size=60)
    >>> y = 1 + 2 * x + 0.5 * rng.normal(size=60)
    >>> x[:15], y[:15] = 6.0 + x[:15], -10.0  # a cluster of bad leverage points
    >>> fit = sp.ltsreg("y ~ x", pd.DataFrame({"y": y, "x": x}))
    >>> bool(abs(fit.params["x"] - 2) < 0.3)
    True
    >>> int((fit.model_info["weights"].iloc[:15] == 0).sum())
    15

    References
    ----------
    [@rousseeuw1984least], [@rousseeuw2006computing], [@pison2002small]
    """
    from scipy.stats import norm

    if not 0.5 <= float(coverage) <= 1.0:
        raise MethodIncompatibility(
            f"ltsreg: coverage= must lie in [0.5, 1], got {coverage!r}.",
            recovery_hint="It is the share of the observations that is fitted; "
            "0.5 is the most resistant.",
        )
    for arg, value in (("n_resample", n_resample), ("n_keep", n_keep)):
        if int(value) != value or value < 1:
            raise MethodIncompatibility(
                f"ltsreg: {arg}= must be a positive integer, got {value!r}.",
                recovery_hint="The defaults are 500 and 10.",
            )
    y_df, X_df = create_design_matrices(formula, data)
    names = [str(c) for c in X_df.columns]
    X = np.asarray(X_df, dtype=float)
    y = np.asarray(y_df, dtype=float).ravel()
    n, p = X.shape
    if n < 2 * p + 1:
        raise DataInsufficient(
            f"ltsreg: {n} observations for {p} coefficients.",
            recovery_hint="At half coverage LTS needs more than 2 p rows.",
        )
    norms = np.linalg.norm(X, axis=0)
    if np.any(norms == 0) or _matrix_rank(X / norms) < p:
        raise IdentificationFailure(
            "ltsreg: the regressors are collinear.",
            recovery_hint="Drop the redundant regressor(s).",
        )
    if h is None:
        keep = _coverage_size(float(coverage), n, p)
    else:
        keep = int(h)
        if keep != h or not p < keep <= n or keep < n // 2:
            raise MethodIncompatibility(
                f"ltsreg: h= must be an integer from {max(n // 2, p + 1)} to {n}, "
                f"got {h!r}.",
                recovery_hint="Or use coverage=.",
            )
    # orthonormal regressors and a unit-scale outcome for the search
    Q, R = np.linalg.qr(X)
    Q = Q * np.sqrt(n)
    centre = float(np.median(y))
    unit = float(np.median(np.abs(y - centre))) or float(np.std(y)) or 1.0
    z = (y - centre) / unit if "Intercept" in names else y / unit
    rng = np.random.default_rng(seed)
    b, _, how = _search(Q, z, keep, int(n_resample), int(n_keep), rng)
    r2 = (z - Q @ b) ** 2
    rows = np.sort(np.argsort(r2, kind="stable")[:keep])
    raw = _lstsq(X[rows], y[rows], rcond=None)[0]
    r = y - X @ raw
    objective = float(np.sort(r**2)[:keep].sum())
    if not np.sqrt(objective / keep) > 1e-10 * unit:
        raise DataInsufficient(
            f"ltsreg: at least {keep} of {n} observations lie exactly on one "
            "plane, so the residual scale is zero.",
            recovery_hint="Look at that subset: the rest of the data are the "
            "exceptions. Rounded or discrete outcomes also do this.",
            diagnostics={"coefficients": dict(zip(names, raw.tolist()))},
        )
    c_raw = c_rew = 1.0
    if small_sample and keep < n:
        c_raw, c_rew = _simulated_corrections(Q, keep, np.random.default_rng(rng))
    raw_scale = float(np.sqrt(objective / keep) * _consistency(keep / n) * c_raw)
    weight = (np.abs(r) <= norm.ppf(_CUT) * raw_scale).astype(float)
    on = weight > 0
    n_on = int(on.sum())
    df = n_on - p
    if df < 1 or _matrix_rank(X[on] / norms) < p:
        raise IdentificationFailure(
            "ltsreg: the observations that are not outlying do not identify "
            "every coefficient.",
            recovery_hint="A dummy may be 1 only for outliers: drop it, or raise "
            "coverage=.",
        )
    beta = _lstsq(X[on], y[on], rcond=None)[0]
    e = y - X @ beta
    rss = float(np.sum(e[on] ** 2))
    scale = float(np.sqrt(rss / max(n_on - 1, 1)) * _consistency(n_on / n) * c_rew)
    Rw = np.linalg.qr(X[on], mode="r")
    Ri = np.linalg.solve(Rw, np.eye(p))
    cov = rss / df * Ri @ Ri.T
    if not reweight:
        beta, e, cov = raw, r, np.full((p, p), np.nan)
    index = X_df.index
    info: Dict[str, Any] = {
        "model_type": "Least trimmed squares regression",
        "method": "reweighted LTS" if reweight else "LTS",
        "formula": formula,
        "alpha": float(alpha),
        "se_type": (
            "least squares on the observations kept" if reweight else "not available"
        ),
        "h": keep,
        "coverage": float(coverage) if h is None else keep / n,
        "objective": objective,
        "raw_coefficients": pd.Series(raw, index=names),
        "raw_scale": raw_scale,
        "scale": scale,
        "weights": pd.Series(weight, index=index, name="weight"),
        "n_outliers": n - n_on,
        "search": how,
        "correction_raw": c_raw,
        "correction_scale": c_rew,
    }
    with warnings.catch_warnings():
        if not reweight:
            warnings.filterwarnings("ignore", "Standard errors are not finite")
        result = EconometricResults(
            params=pd.Series(beta, index=names),
            std_errors=pd.Series(np.sqrt(np.diag(cov)), index=names),
            model_info=info,
            data_info={
                "nobs": n,
                "n_obs": n,
                "dependent_var": str(y_df.columns[-1]),
                "df_resid": df,
                "df_model": p - 1 if "Intercept" in names else p,
                "var_cov": cov,
                "var_names": names,
                "residuals": e,
                "fitted_values": X @ beta,
                "alpha": float(alpha),
            },
            diagnostics={
                "scale": scale,
                "raw_scale": raw_scale,
                "n_outliers": n - n_on,
                "h": keep,
            },
        )
    if reweight and n_on < 0.5 * n:
        warnings.warn(
            AssumptionWarning(
                f"ltsreg: only {n_on} of {n} observations were kept.",
                recovery_hint="More than half the data look outlying: the linear "
                "model itself may be wrong.",
            ),
            stacklevel=2,
        )
    return result
