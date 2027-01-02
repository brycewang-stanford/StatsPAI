"""Nearly collinear regressors: fit in better coordinates, report in the user's.

Two regressors that differ by one part in a million are not redundant, and
neither are the powers of a calendar year: R ``lm`` and :func:`sp.regress`
keep both. (fixest compares what is left of a column's sum of squares with an
absolute ``collin.tol``, so it keeps or drops the same column depending on its
units.) The normal equations cannot answer for them, though: they square the
condition number of the design, and with it the rounding error.
The fitted values do not depend on which columns span the regressors, so the
native engine fits ``Z = (X - m) G``, whose columns are close to uncorrelated,
and ``b = G c``, ``V = G V_c G'`` are the numbers of the original columns.
``G`` is upper triangular: each column of ``Z`` is a regressor minus its
projection on the ones before it. Any ``G`` of that form gives the same
answer, so its own rounding error does no harm; what counts is that ``Z`` is
computed from the raw columns, where the difference of two close numbers is
exact.
"""

from __future__ import annotations

import dataclasses
import warnings
from dataclasses import dataclass
from typing import Any, Callable, List, Optional, Tuple

import numpy as np
import pandas as pd

from ..core._collinear import scaled_qr
from ..exceptions import NumericalInstability, StatsPAIWarning
from ..fast._validation import COLLINEAR_EIG, EXACT_EIG

#: Share of a regressor left by the others (an eigenvalue of their correlation
#: matrix) below which the fit changes coordinates. The normal equations are
#: off by about 1e-16 over this share.
NEAR_EIG = 1e-9


@dataclass
class Basis:
    """``Z = (X - mean) G`` for the regressors ``names`` of a plan."""

    names: List[str]
    mean: np.ndarray
    G: np.ndarray

    def _map(self, k: int) -> np.ndarray:
        """``T`` with ``b = T c`` for ``k`` coefficients: the intercept, when
        there is one, comes first and takes up the means."""
        p = len(self.names)
        if k == p:
            return self.G
        T = np.zeros((k, k))
        T[0, 0] = 1.0
        T[1:, 1:] = self.G
        T[0, 1:] = -self.mean @ self.G
        return T

    def coef(self, c: np.ndarray) -> np.ndarray:
        """Coefficients of the original regressors."""
        out: np.ndarray = self._map(len(c)) @ c
        return out

    def vcov(self, V: np.ndarray, extra: int = 0) -> np.ndarray:
        """Their covariance; the last ``extra`` parameters are left alone."""
        k = V.shape[0] - extra
        T = np.eye(V.shape[0])
        T[:k, :k] = self._map(k)
        out: np.ndarray = T @ V @ T.T
        return out

    def inverse(self, b: np.ndarray) -> np.ndarray:
        """Slopes of ``Z`` from the slopes of the original regressors."""
        return np.asarray(np.linalg.solve(self.G, b), dtype=float)

    def design(self, Z: np.ndarray) -> np.ndarray:
        """The original regressors, residualised, from residualised ``Z``."""
        return np.asarray(np.linalg.solve(self.G.T, Z.T).T, dtype=float)


def near(exc: BaseException) -> Optional[Tuple[List[str], np.ndarray]]:
    """What the identification check found out about a near dependence."""
    found: Optional[Tuple[List[str], np.ndarray]] = getattr(exc, "near_basis", None)
    return found


def change(p: Any, exc: BaseException) -> Optional[Any]:
    """The plan ``p`` in the coordinates that the refusal ``exc`` suggests.

    ``None`` when the refusal is about something else, when the plan is an IV
    one (its blocks have to be kept apart) or has changed coordinates before.
    """
    found = near(exc)
    if found is None or p.endog or p.basis is not None or found[0] != list(p.rhs):
        return None
    names, G = found
    X = p.data[names].to_numpy(dtype=float)
    mean = X.mean(axis=0)
    Z = (X - mean) @ G
    if not np.isfinite(Z).all():
        return None
    inner = [f"__z{j}__" for j in range(len(names))]
    if set(inner) & set(map(str, p.data.columns)):
        return None
    renames = {**p.renames}
    renames.update({z: p.renames.get(c, c) for z, c in zip(inner, names)})
    return dataclasses.replace(
        p,
        rhs=inner,
        data=p.data.assign(**{z: Z[:, j] for j, z in enumerate(inner)}),
        renames=renames,
        basis=Basis(names, mean, G),
    )


def note(entry: str, names: List[str], eig: float, stacklevel: int) -> None:
    """Say that regressors with next to no variation of their own were kept."""
    warnings.warn(
        StatsPAIWarning(
            f"{entry}: {names} are close to collinear (the smallest eigenvalue "
            f"of their correlation matrix is {eig:.1e}). None is an exact copy, "
            "so all are kept, as sp.regress does; their separate coefficients "
            "rest on very little variation.",
            recovery_hint="Leave one of them out unless the difference between "
            "them is meant to be in the model.",
            diagnostics={"collinear": names, "min_eigenvalue": eig},
        ),
        stacklevel=stacklevel + 1,
    )


def close_columns(D: np.ndarray, names: List[str]) -> Tuple[List[str], float]:
    """The closest dependence among the columns of ``D`` and its eigenvalue."""
    Z = D / np.linalg.norm(D, axis=0)
    lam, vec = np.linalg.eigh(Z.T @ Z)
    v = np.abs(vec[:, 0])
    return [names[j] for j in np.flatnonzero(v >= 0.3 * v.max())], float(lam[0])


def two_stages(
    D: np.ndarray, k_ex: int, k_en: int, names: List[str], entry: str
) -> Tuple[np.ndarray, Optional[Tuple[np.ndarray, np.ndarray]]]:
    """Coordinates for an IV fit whose regressors or instruments are close.

    ``D`` holds the residualised exogenous, endogenous and instrument
    columns. Returns ``(D, None)`` when they will do. Otherwise the exogenous
    columns are made uncorrelated, and the endogenous and the instrument
    columns are each cleared of them (and of the ones before them in their
    block). The second value is then ``(G, Gz)``, which map the coefficients
    of the second and of the first stage back, ``b = G c``. The two stages
    span the same spaces as before.
    """
    k = k_ex + k_en
    first = np.r_[np.arange(k_ex), np.arange(k, D.shape[1])]
    found = [
        close_columns(D[:, at], [names[j] for j in at])
        for at in (np.arange(k), first)
        if len(at) > 1
    ]
    bad, eig = min(found, key=lambda f: f[1], default=([], 1.0))
    if not eig <= NEAR_EIG:
        return D, None
    Gz = np.triu(scaled_qr(D[:, first])[1])
    G = np.triu(scaled_qr(D[:, :k])[1])
    G[:k_ex, :k_ex] = Gz[:k_ex, :k_ex]  # one exogenous block for both stages
    out = D.copy()
    out[:, first] = D[:, first] @ Gz
    out[:, k_ex:k] = D[:, :k] @ G[:, k_ex:]
    if eig <= COLLINEAR_EIG:
        note(entry, bad, eig, stacklevel=6)
    return out, (G, Gz)


def without_near_dependence(
    fit: Callable[..., Any], formula: str, data: pd.DataFrame, entry: str
) -> Any:
    """``fit(formula, data, near_eig=...)`` for ``sp.fast.feols`` / ``fepois``.

    When the identification check refuses regressors that are close to
    collinear but not redundant, the fit is repeated on uncorrelated
    combinations of them and its coefficients are those of the regressors.
    """
    from ..fast.fepois import _parse_fepois_formula

    try:
        return fit(formula, data, near_eig=NEAR_EIG)
    except NumericalInstability as exc:
        found = near(exc)
        if found is None:
            raise
        eig = float(exc.diagnostics["min_eigenvalue"])
        close = list(exc.diagnostics["collinear"])
    names, G = found
    lhs, rhs, fe = _parse_fepois_formula(formula)
    inner = [f"__z{j}__" for j in range(len(names))]
    if [t for t in rhs if t != "1"] != list(names) or set(inner) & set(
        map(str, data.columns)
    ):
        return fit(formula, data, near_eig=COLLINEAR_EIG)
    X = data[names].to_numpy(dtype=float)
    mean = X.mean(axis=0)
    Z = (X - mean) @ G
    text = f"{lhs} ~ " + " + ".join((["1"] if "1" in rhs else []) + inner)
    out = fit(
        text + (f" | {' + '.join(fe)}" if fe else ""),
        data.assign(**{z: Z[:, j] for j, z in enumerate(inner)}),
        near_eig=EXACT_EIG,
    )
    if eig <= COLLINEAR_EIG:
        note(entry, close, eig, stacklevel=4)
    basis = Basis(list(names), mean, G)
    label = dict(zip(inner, names))
    return dataclasses.replace(
        out,
        formula=formula,
        coef_names=[label.get(c, c) for c in out.coef_names],
        coef_vec=basis.coef(out.coef_vec),
        vcov_matrix=basis.vcov(out.vcov_matrix),
    )
