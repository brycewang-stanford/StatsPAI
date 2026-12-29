"""General FGLS with an unrestricted within-unit error covariance.

R ``plm::pggls``: the errors of a unit may be correlated across its periods
in any way (heteroskedastic over time, any serial correlation), with the
same ``T x T`` covariance ``Omega`` for every unit and no correlation
between units. A first-step OLS on the (pooled, within-transformed or
first-differenced) data gives residuals ``e_i``; ``Omega[s, t]`` is the
mean of ``e_is e_it`` over the units observed in both periods; the second
step is GLS, ``b = (sum X_i' Omega_i^- X_i)^-1 sum X_i' Omega_i^- y_i`` with
``Omega_i`` the rows and columns of the periods unit ``i`` is observed in,
and ``V(b) = (sum X_i' Omega_i^- X_i)^-1``. The within residuals of a unit
sum to zero, so their ``Omega`` is singular: its Moore-Penrose inverse is
used, which is what plm's numbers correspond to.

On an unbalanced panel the pairwise means need not form a covariance
matrix: they come from different units, and the within residuals moreover
are deviations from means over different sets of periods, so averaging
their products does not estimate any one matrix. ``_em_omega`` is the
alternative: the maximum likelihood estimate of ``Omega`` from the
first-step residuals (EM, the unobserved periods treated as missing, the
unit means as nuisance in the within model). It is positive definite, and
equals the pairwise mean when the panel is balanced.

This is not Stata's ``xtgls`` (``sp.panel_fgls``), whose menu restricts the
within-panel correlation to AR(1) and lets the variance differ across
panels instead.
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, Literal, Tuple

import numpy as np
import pandas as pd

from ..core._linalg import lstsq as _lstsq
from ..core._linalg import matrix_rank as _matrix_rank
from ..core._linalg import pinv as _pinv
from ..core.results import EconometricResults
from ..exceptions import (
    ConvergenceWarning,
    DataInsufficient,
    MethodIncompatibility,
    NumericalInstability,
)
from ._hetero_core import independent_columns, panel_design

__all__ = ["pggls"]

_MODELS = ("pooling", "within", "fd")


def _transform(
    y: np.ndarray,
    X: np.ndarray,
    names: List[str],
    unit: np.ndarray,
    period: np.ndarray,
    clock: np.ndarray,
    model: str,
) -> Dict[str, Any]:
    """The data the GLS step runs on, and each row's unit and period."""
    has_const = "Intercept" in names
    if model == "pooling":
        return {"y": y, "X": X, "names": names, "unit": unit, "period": period}
    slopes = [j for j, n in enumerate(names) if n != "Intercept"]
    Xs, s_names = X[:, slopes], [names[j] for j in slopes]
    if model == "within":
        frame = pd.DataFrame(np.column_stack([y, Xs]))
        dm = (frame - frame.groupby(unit).transform("mean")).to_numpy()
        return {
            "y": dm[:, 0],
            "X": dm[:, 1:],
            "names": s_names,
            "unit": unit,
            "period": period,
        }
    # fd: differences between neighbouring periods of a unit, labelled by the
    # later one (plm also differences across a gap, which would put two-step
    # differences under the covariance of one-step ones); the intercept of
    # the formula stays as the intercept of the differenced equation
    same = np.r_[False, (unit[1:] == unit[:-1]) & (np.diff(clock) == 1)]
    keep = np.flatnonzero(same)
    dy = y[keep] - y[keep - 1]
    dX = Xs[keep] - Xs[keep - 1]
    if has_const:
        dX = np.column_stack([np.ones(len(keep)), dX])
        s_names = ["Intercept"] + s_names
    return {
        "y": dy,
        "X": dX,
        "names": s_names,
        "unit": unit[keep],
        "period": period[keep],
    }


def _centred_basis(m: int) -> np.ndarray:
    """Orthonormal basis (``m x (m - 1)``) of the vectors that sum to zero."""
    Q, _ = np.linalg.qr(np.column_stack([np.ones(m), np.eye(m)[:, : m - 1]]))
    return np.asarray(Q[:, 1:], dtype=float)


def _em_omega(
    e: np.ndarray,
    rows: List[np.ndarray],
    pos: np.ndarray,
    m: int,
    within: bool,
    tol: float = 1e-11,
    max_iter: int = 20000,
) -> Tuple[np.ndarray, int]:
    """ML estimate of the ``m x m`` covariance of the errors from residuals
    observed on subsets of the periods; in the within model only contrasts
    of a unit's residuals are data and ``Omega`` is that of the errors less
    their mean over all ``m`` periods."""
    H = _centred_basis(m) if within else np.eye(m)
    q = H.shape[1]
    patterns: Dict[bytes, List[np.ndarray]] = {}
    for r in rows:
        patterns.setdefault(pos[r].tobytes(), []).append(r)
    blocks = []
    for members in patterns.values():
        p = pos[members[0]]
        if within:
            if len(p) < 2:
                continue
            C = _centred_basis(len(p)).T
        else:
            C = np.eye(len(p))
        E = np.column_stack([C @ e[r] for r in members])
        blocks.append((C @ H[p], E @ E.T, len(members)))
    total = sum(c for _, _, c in blocks)
    gamma = (
        np.eye(q)
        * float(sum(np.trace(S) for _, S, _ in blocks))
        / sum(c * B.shape[0] for B, _, c in blocks)
    )

    def em(g: np.ndarray) -> np.ndarray:
        new = np.zeros((q, q))
        for B, S, c in blocks:
            K = np.linalg.solve(B @ g @ B.T, B @ g).T
            new += K @ S @ K.T + c * (g - K @ B @ g)
        return np.asarray(0.5 * (new + new.T) / total)

    def degenerate(g: np.ndarray) -> bool:
        eig = np.linalg.eigvalsh(g)
        return bool(eig[0] <= 1e-9 * eig[-1])

    # EM steps, pairs of them extrapolated (squared iterative scheme); an
    # extrapolation that leaves the positive definite matrices, or after
    # which the next step is longer, is dropped for the plain EM point
    it, moved, converged = 0, np.inf, False
    while it < max_iter and not converged:
        one = em(gamma)
        two = em(one)
        it += 2
        r, v = one - gamma, two - 2.0 * one + gamma
        moved = float(np.max(np.abs(r)))
        nxt = two
        nv = float(np.linalg.norm(v))
        if nv > 0:
            a = max(float(np.linalg.norm(r)) / nv, 1.0)
            trial = gamma + 2.0 * a * r + a * a * v
            if not degenerate(trial):
                after = em(trial)
                it += 1
                if np.max(np.abs(after - trial)) <= np.max(np.abs(two - one)):
                    nxt = after
        gamma = nxt
        converged = moved <= tol * float(np.max(np.diag(gamma)))
        if degenerate(gamma):
            # too few units per pattern: the likelihood has no interior
            # maximum; the rank check of the caller reports it
            eig, U = np.linalg.eigh(gamma)
            gamma = (U[:, 1:] * eig[1:]) @ U[:, 1:].T
            break
    else:
        if not converged:
            warnings.warn(
                f"sp.pggls: the EM iterations for the error covariance still "
                f"move by {moved:.2g} after {it} steps.",
                ConvergenceWarning,
                stacklevel=3,
            )
    return np.asarray(H @ gamma @ H.T), it


def pggls(
    data: pd.DataFrame,
    formula: str,
    id: str,
    time: str,
    model: Literal["pooling", "within", "fd"] = "pooling",
    alpha: float = 0.05,
    omega: Literal["auto", "pairwise", "ml"] = "auto",
) -> EconometricResults:
    """General feasible GLS for panels, R ``plm::pggls``.

    Parameters
    ----------
    data : pd.DataFrame
        Long panel, one row per unit and period.
    formula : str
        ``"y ~ x1 + x2"`` (patsy).
    id, time : str
        Unit and period columns.
    model : {'pooling', 'within', 'fd'}, default 'pooling'
        The first step and the data of the GLS step: pooled OLS with the
        intercept (``'pooling'``), the within transformation (``'within'``,
        unit fixed effects), or first differences with an intercept
        (``'fd'``).
    alpha : float, default 0.05
        Level of the confidence intervals.
    omega : {'auto', 'pairwise', 'ml'}, default 'auto'
        Estimator of the error covariance on an unbalanced panel (on a
        balanced one all three are the same). ``'pairwise'`` averages the
        residual products of each pair of periods over the units observed in
        both, plm's rule; it is refused when the result is not positive
        definite. ``'ml'`` is the maximum likelihood estimate from the
        first-step residuals, always a covariance matrix. ``'auto'`` takes
        ``'pairwise'`` for ``'pooling'`` and ``'fd'`` when it is positive
        definite, and ``'ml'`` otherwise and for ``'within'``.

    Returns
    -------
    EconometricResults
        Coefficients with ``V(b) = (sum X_i' Omega_i^- X_i)^-1`` and t
        inference on ``n - k`` degrees of freedom (plm's ``df.residual``);
        ``model_info['sigma']`` is the estimated ``Omega`` (a DataFrame
        indexed by period) and ``model_info['omega']`` the rule used.

    Raises
    ------
    MethodIncompatibility
        Unknown ``model`` or ``omega``.
    DataInsufficient
        Fewer than two units, no residual degrees of freedom, fewer units
        than periods (a singular ``Omega``), or two periods in which no unit
        is observed together.
    NumericalInstability
        ``omega='pairwise'`` gives an indefinite matrix.

    Notes
    -----
    ``Omega`` has ``T(T+1)/2`` free elements estimated from ``N`` units, so
    the estimator is meant for panels with many more units than periods;
    with ``N < T`` ``Omega`` is singular and the call is refused (plm
    returns numbers there that depend on how a singular matrix is
    inverted). The within
    ``Omega`` is singular by construction (each unit's residuals sum to
    zero) and the Moore-Penrose inverse is used.

    On balanced panels, and on unbalanced ones with ``'pooling'`` or
    ``'fd'`` and a positive definite pairwise ``Omega``, the coefficients
    and standard errors match plm 2.6.7 to about 1e-10. Where the pairwise
    ``Omega`` has a negative eigenvalue (every ``'within'`` fit on an
    unbalanced panel is at risk, since the residuals of units seen in
    different periods are deviations from different means) plm runs a
    Cholesky-type solver meant for non-negative matrices on it, and its
    numbers are not the GLS estimate for any weighting matrix; this
    function does not follow it there. First differences are taken between
    neighbouring periods only; plm differences across gaps as well.
    (``tests/reference_parity/test_pggls_unbalanced_parity.py``,
    ``tests/test_pggls_unbalanced.py``)

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> rows = []
    >>> for i in range(30):
    ...     a, e = rng.normal(), 0.0
    ...     for t in range(5):
    ...         e = 0.5 * e + rng.normal()
    ...         x = rng.normal()
    ...         rows.append((i, t, 1 + 0.7 * x + a + e, x))
    >>> df = pd.DataFrame(rows, columns=["id", "t", "y", "x"])
    >>> fit = sp.pggls(df, "y ~ x", id="id", time="t", model="within")
    >>> round(float(fit.params["x"]), 3)
    0.707
    """
    if model not in _MODELS:
        raise MethodIncompatibility(
            f"sp.pggls: model={model!r} is not one of {list(_MODELS)}.",
            recovery_hint="Pass model='pooling', 'within' or 'fd'.",
            diagnostics={"model": model},
        )
    if omega not in ("auto", "pairwise", "ml"):
        raise MethodIncompatibility(
            f"sp.pggls: omega={omega!r} is not 'auto', 'pairwise' or 'ml'.",
            recovery_hint="Leave it at 'auto'.",
            diagnostics={"omega": omega},
        )
    design = panel_design(formula, data, id, time, "sp.pggls")
    N, T = len(design.unit_labels), len(design.period_labels)
    if N < 2:
        raise DataInsufficient(
            "sp.pggls needs two or more units.",
            recovery_hint="Check the id column.",
            diagnostics={"n_units": N},
        )
    balanced = len(design.y) == N * T
    levels = np.sort(data[time].dropna().unique())
    clock = np.searchsorted(levels, np.asarray(design.period_labels))[design.period]
    td = _transform(
        design.y, design.X, design.names, design.unit, design.period, clock, model
    )
    y, X, names = td["y"], td["X"], td["names"]
    keep = independent_columns(X)
    dropped = [n for n, k in zip(names, keep) if not k]
    if dropped:
        warnings.warn(
            f"sp.pggls(model={model!r}): {dropped} omitted because of collinearity"
            + ("." if model == "pooling" else " within units."),
            UserWarning,
            stacklevel=2,
        )
    X, names = X[:, keep], [n for n, k in zip(names, keep) if k]
    n, k = X.shape
    if n - k <= 0:
        raise DataInsufficient(
            f"sp.pggls(model={model!r}): {n} rows for {k} coefficients.",
            recovery_hint="Use more periods or units.",
            diagnostics={"n": n, "k": k},
        )
    b_ols = _lstsq(X, y, rcond=None)[0]
    e = y - X @ b_ols
    unit, period = td["unit"], td["period"]
    periods = np.unique(period)
    pos = np.searchsorted(periods, period)
    m = len(periods)
    S = np.zeros((m, m))
    C = np.zeros((m, m))
    rows = [np.flatnonzero(unit == u) for u in np.unique(unit)]
    for r in rows:
        p = pos[r]
        S[np.ix_(p, p)] += np.outer(e[r], e[r])
        C[np.ix_(p, p)] += 1.0
    if np.any(C == 0.0):
        i, j = np.argwhere(C == 0.0)[0]
        raise DataInsufficient(
            f"sp.pggls(model={model!r}): no unit is observed in both periods "
            f"{design.period_labels[int(periods[i])]!r} and "
            f"{design.period_labels[int(periods[j])]!r}, so their error "
            "covariance is not identified.",
            recovery_hint="Restrict the sample to periods that overlap, or "
            "use sp.panel_fgls / sp.panel with cluster-robust SEs.",
            diagnostics={"n_pairs_without_units": int(np.sum(C == 0.0) // 2)},
        )
    balanced = balanced and bool(np.all(C == C[0, 0]))
    weight = S / C
    rule = "pairwise"
    iterations = 0
    if not balanced:
        low = float(np.linalg.eigvalsh(weight)[0])
        if omega == "pairwise" and (low <= 0 or model == "within"):
            raise NumericalInstability(
                f"sp.pggls(model={model!r}, omega='pairwise'): "
                + (
                    "the average residual products of an unbalanced panel "
                    f"have eigenvalue {low:.3g} and are no covariance matrix."
                    if low <= 0
                    else "within residuals of units observed in different "
                    "periods are deviations from different means; their "
                    "pairwise average does not estimate a covariance."
                ),
                recovery_hint="Use omega='ml' (or 'auto').",
                diagnostics={"smallest_eigenvalue": low},
            )
        if omega == "ml" or low <= 0 or model == "within":
            rule = "ml"
            if omega == "auto" and model != "within":
                warnings.warn(
                    f"sp.pggls(model={model!r}): the pairwise error covariance "
                    f"of this unbalanced panel has eigenvalue {low:.3g}; the "
                    "maximum likelihood estimate (omega='ml') is used instead.",
                    UserWarning,
                    stacklevel=2,
                )
            weight, iterations = _em_omega(e, rows, pos, m, model == "within")
    need = m - 1 if model == "within" else m
    if _matrix_rank(weight) < need:
        raise DataInsufficient(
            f"sp.pggls(model={model!r}): the {m} x {m} error covariance "
            f"estimated from {N} units has rank below {need}, so the GLS "
            "weight is not identified (it needs more units than periods, and "
            "more still when many periods are missing).",
            recovery_hint="Use sp.panel_fgls (xtgls structures) or "
            "sp.panel with cluster-robust SEs when units are few.",
            diagnostics={"n_units": N, "n_periods": m, "model": model},
        )
    A = np.zeros((k, k))
    c = np.zeros(k)
    for r in rows:
        p = pos[r]
        block = weight[np.ix_(p, p)]
        if model == "within":
            # the unit's own demeaning, not that over all periods
            block = block - block.mean(axis=0) - block.mean(axis=1)[:, None]
            block = block + weight[np.ix_(p, p)].mean()
        inv = _pinv(block)
        A += X[r].T @ inv @ X[r]
        c += X[r].T @ inv @ y[r]
    cov = np.linalg.inv(A)
    beta = cov @ c
    resid = y - X @ beta
    labels = [design.period_labels[int(t)] for t in periods]
    result = EconometricResults(
        params=pd.Series(beta, index=names),
        std_errors=pd.Series(np.sqrt(np.clip(np.diag(cov), 0.0, None)), index=names),
        model_info={
            "alpha": alpha,
            "model_type": "Panel general FGLS (plm::pggls)",
            "model": model,
            "sigma": pd.DataFrame(weight, index=labels, columns=labels),
            "vcov": pd.DataFrame(cov, index=names, columns=names),
            "omitted": dropped,
            "balanced": balanced,
            "omega": rule,
            "em_iterations": iterations,
            "n_units": N,
        },
        data_info={
            "nobs": int(n),
            "dependent_var": design.yname,
            "df_resid": int(n - k),
            "df_model": len([x for x in names if x != "Intercept"]),
            "var_cov": cov,
            "fitted_values": X @ beta,
            "residuals": resid,
        },
        diagnostics={"n_units": N, "n_periods": m},
    )
    return result
