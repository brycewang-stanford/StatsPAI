"""Linear algebra of systems of equations with error components.

``y_j = Z_j d_j + mu_j + nu_j``, ``j = 1..G``, with unit effects ``mu_i ~
(0, Su)`` and idiosyncratic errors ``nu_it ~ (0, Se)`` correlated across
equations. Within a unit of ``T_i`` periods the within part of the errors
has covariance ``Se`` and the unit means ``Su + Se / T_i``; the two parts
are uncorrelated. Every estimator of ``sp.panel_system`` is a linear GMM
estimator with moments built from the two parts separately.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.linalg import block_diag

from ..core._linalg import lstsq as _lstsq
from ..exceptions import DataInsufficient, MethodIncompatibility, NumericalInstability

__all__ = [
    "Equation",
    "Panel",
    "components",
    "moment_system",
    "residual_components",
    "span",
    "unit_moments",
    "within_covariance",
]


def unit_means(values: np.ndarray, unit: np.ndarray, Ti: np.ndarray) -> np.ndarray:
    total = np.zeros((len(Ti),) + values.shape[1:])
    np.add.at(total, unit, values)
    return np.asarray(total / Ti.reshape((-1,) + (1,) * (values.ndim - 1)))


def span(A: np.ndarray, tol: float = 1e-10) -> np.ndarray:
    """Orthonormal basis of the columns of ``A`` (column-scaled)."""
    norm = np.sqrt(np.sum(A * A, axis=0))
    A = A[:, norm > 0] / norm[norm > 0]
    if A.shape[1] == 0:
        return A
    u, s, _ = np.linalg.svd(A, full_matrices=False)
    return np.asarray(u[:, s > tol * s[0]])


@dataclass
class Panel:
    unit: np.ndarray
    Ti: np.ndarray
    n: int = field(init=False)
    N: int = field(init=False)

    def __post_init__(self) -> None:
        self.n, self.N = len(self.unit), len(self.Ti)

    def mean(self, values: np.ndarray) -> np.ndarray:
        return unit_means(values, self.unit, self.Ti)


@dataclass
class Equation:
    """One equation: levels, unit means and within parts.

    ``W`` and ``B`` are orthonormal bases of its within instruments
    (``n`` rows) and between instruments (one row per unit, weighted by
    ``sqrt(T_i)``); ``levels`` the instruments of the pooled first step.
    """

    name: str
    y: np.ndarray
    Z: np.ndarray
    columns: List[str]
    W: np.ndarray
    B: np.ndarray
    levels: np.ndarray
    panel: Panel
    ybar: np.ndarray = field(init=False)
    Zbar: np.ndarray = field(init=False)
    yw: np.ndarray = field(init=False)
    Zw: np.ndarray = field(init=False)
    varies: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        p = self.panel
        self.ybar, self.Zbar = p.mean(self.y), p.mean(self.Z)
        self.yw = self.y - self.ybar[p.unit]
        self.Zw = self.Z - self.Zbar[p.unit]
        scale = np.abs(self.Z).max(axis=0)
        self.varies = np.abs(self.Zw).max(axis=0) > 1e-10 * np.where(
            scale > 0, scale, 1.0
        )
        self.Zw[:, ~self.varies] = 0.0


def single_fit(
    y: np.ndarray, Z: np.ndarray, X: np.ndarray, what: str, name: str
) -> np.ndarray:
    """2SLS coefficients of one equation with the instruments ``X``."""
    X = span(X)
    G = X.T @ Z
    # regressors collinear in this part alone (unit means of period dummies
    # on a balanced panel) leave the fitted values well defined
    rank = span(Z).shape[1]
    if span(G).shape[1] < rank:
        raise MethodIncompatibility(
            f"sp.panel_system: the {what} regression of equation {name!r} is "
            f"not identified: {X.shape[1]} independent instruments explain "
            f"{span(G).shape[1]} of its {rank} independent regressors.",
            recovery_hint="Add instruments for this equation, drop collinear "
            "regressors, or choose random_method='walhus' (pooled residuals), "
            "or 'amemiya' (within residuals), which skip the between regression.",
        )
    return np.asarray(_lstsq(G, X.T @ y, rcond=None)[0])


def _within_residual(eq: Equation) -> Tuple[np.ndarray, np.ndarray]:
    """``(Q e, slopes)`` of the within 2SLS (zeros for dropped columns)."""
    d = np.zeros(eq.Z.shape[1])
    if eq.varies.any():
        d[eq.varies] = single_fit(eq.yw, eq.Zw[:, eq.varies], eq.W, "within", eq.name)
    return eq.yw - eq.Zw @ d, d


def _cross(E: List[np.ndarray]) -> np.ndarray:
    M = np.column_stack(E)
    return np.asarray(M.T @ M)


def _annihilators(basis: List[np.ndarray], weight: Optional[np.ndarray]) -> np.ndarray:
    """``tr(M_j D M_k)`` for ``M_j = I - P_j``, ``D = diag(weight)``."""
    G = len(basis)
    rows = basis[0].shape[0]
    w = np.ones(rows) if weight is None else weight
    out = np.zeros((G, G))
    for j in range(G):
        for k in range(G):
            J, K = basis[j], basis[k]
            inner = J.T @ K
            out[j, k] = (
                w.sum()
                - np.sum(J * J * w[:, None])
                - np.sum(K * K * w[:, None])
                + np.sum((J.T @ (K * w[:, None])) * inner)
            )
    return out


def within_covariance(
    eqs: List[Equation], panel: Panel, corrected: bool = True
) -> np.ndarray:
    """``Se`` from the within residuals, equation by equation.

    ``corrected`` divides each cross product by its expectation; otherwise
    all are divided by ``n - N``.
    """
    S = _cross([_within_residual(e)[0] for e in eqs])
    if not corrected:
        return np.asarray(S / (panel.n - panel.N))
    free = _annihilators([span(e.Zw[:, e.varies]) for e in eqs], None) - panel.N
    if np.any(np.diag(free) <= 0):
        raise DataInsufficient(
            "sp.panel_system: the within regressions have no residual "
            "degrees of freedom.",
            recovery_hint="Use more periods per unit.",
        )
    return np.asarray(S / free)


def components(
    eqs: List[Equation], panel: Panel, random_method: str
) -> Tuple[np.ndarray, np.ndarray]:
    """``(Se, Su)`` from equation-by-equation residuals.

    ``'swar'``: within and between residuals, each cross product divided by
    its expectation (for OLS residuals the estimates are unbiased; with one
    equation they are Swamy-Arora's). ``'walhus'`` / ``'amemiya'``: pooled /
    within residuals without a degrees-of-freedom correction (Avery /
    Baltagi).
    """
    root = np.sqrt(panel.Ti)
    if random_method == "swar":
        Se = within_covariance(eqs, panel)
        between, bb = [], []
        for e in eqs:
            Zb = e.Zbar * root[:, None]
            d = single_fit(e.ybar * root, Zb, e.B, "between", e.name)
            between.append(e.ybar * root - Zb @ d)
            bb.append(span(Zb))
        free_b = _annihilators(bb, None)
        if np.any(np.diag(free_b) <= 0.5):
            raise DataInsufficient(
                f"sp.panel_system: the between regressions have no residual "
                f"degrees of freedom ({panel.N} units).",
                recovery_hint="Use random_method='walhus' or 'amemiya'.",
            )
        Su = (_cross(between) - free_b * Se) / _annihilators(bb, panel.Ti)
        return Se, Su
    resid = []
    for e in eqs:
        if random_method == "walhus":
            d = single_fit(e.y, e.Z, e.levels, "pooled", e.name)
            resid.append(e.y - e.Z @ d)
        else:
            _, d = _within_residual(e)
            u = e.y - e.Z @ d
            resid.append(u - u.mean())
    return residual_components(resid, panel)


def residual_components(
    resid: List[np.ndarray], panel: Panel
) -> Tuple[np.ndarray, np.ndarray]:
    """Analysis-of-variance estimates from residuals in levels."""
    E = np.column_stack(resid)
    Eb = panel.mean(E)
    Ew = E - Eb[panel.unit]
    Se = Ew.T @ Ew / (panel.n - panel.N)
    Su = ((Eb * panel.Ti[:, None]).T @ Eb - panel.N * Se) / panel.n
    return Se, Su


def _spd_inverse(S: np.ndarray, what: str) -> np.ndarray:
    lam, vec = np.linalg.eigh(S)
    if lam[..., 0].min() <= 1e-12 * np.abs(lam).max():
        raise NumericalInstability(
            f"sp.panel_system: {what} is singular or indefinite.",
            recovery_hint="Drop an equation that is a combination of the "
            "others (shares that add up to one), reduce the instruments, or "
            "use another random_method.",
            diagnostics={"smallest_eigenvalue": float(lam.min())},
        )
    return np.asarray(np.einsum("...ik,...k,...jk->...ij", vec, 1.0 / lam, vec))


def moment_system(
    eqs: List[Equation],
    panel: Panel,
    Se: np.ndarray,
    Su: Optional[np.ndarray],
    common: bool,
    mixed: bool,
) -> Dict[str, Any]:
    """Moments ``g - G d``, their variance ``V`` and what inference needs.

    ``Su=None`` keeps the within moments only (fixed effects). With
    ``common`` instruments the moments are those of the GLS-transformed
    system, ``(S^-1 kron X)'u``; with equation-specific instruments they are
    ``X_j'u_j``, which asks an instrument to be exogenous in its own
    equation only. ``mixed`` adds the within and the between moments up
    instead of stacking them (G2SLS).
    """
    n_eq = len(eqs)
    root = np.sqrt(panel.Ti)
    Se_inv = _spd_inverse(Se, "the covariance of the idiosyncratic errors")
    blocks = []
    if common:
        W = eqs[0].W
        blocks.append(
            {
                "X": W,
                "unit": panel.unit,
                "weight": np.broadcast_to(Se_inv, (panel.n, n_eq, n_eq)),
                "G": [e.Zw for e in eqs],
                "y": [e.yw for e in eqs],
            }
        )
    else:
        blocks.append(
            {
                "X": [e.W for e in eqs],
                "unit": panel.unit,
                "weight": np.broadcast_to(Se, (panel.n, n_eq, n_eq)),
                "G": [e.Zw for e in eqs],
                "y": [e.yw for e in eqs],
            }
        )
    if Su is not None:
        S1 = Se[None] + panel.Ti[:, None, None] * Su[None]
        S1_inv = _spd_inverse(S1, "the covariance of the unit means")
        blocks.append(
            {
                "X": eqs[0].B if common else [e.B for e in eqs],
                "unit": np.arange(panel.N),
                "weight": S1_inv if common else S1,
                "G": [e.Zbar * root[:, None] for e in eqs],
                "y": [e.ybar * root for e in eqs],
            }
        )
    parts = [_block(b, common) for b in blocks]
    if mixed and len(parts) == 2:
        # same instruments in levels: X = within part + unit means
        out = {k: parts[0][k] + parts[1][k] for k in ("G", "g", "V")}
    else:
        out = {
            "G": np.vstack([p["G"] for p in parts]),
            "g": np.concatenate([p["g"] for p in parts]),
            "V": block_diag(*[p["V"] for p in parts]),
        }
    out["blocks"], out["parts"] = blocks, parts
    out["mixed"], out["common"] = mixed and len(parts) == 2, common
    return out


def _block(b: Dict[str, Any], common: bool) -> Dict[str, np.ndarray]:
    weight, n_eq = b["weight"], len(b["y"])
    if common:
        X = b["X"]
        G = np.block(
            [
                [X.T @ (weight[:, j, k][:, None] * b["G"][k]) for k in range(n_eq)]
                for j in range(n_eq)
            ]
        )
        g = np.concatenate(
            [
                sum(X.T @ (weight[:, j, k] * b["y"][k]) for k in range(n_eq))
                for j in range(n_eq)
            ]
        )
        V = np.block(
            [
                [X.T @ (weight[:, j, k][:, None] * X) for k in range(n_eq)]
                for j in range(n_eq)
            ]
        )
        return {"G": G, "g": g, "V": V}
    Xs = b["X"]
    return {
        "G": block_diag(*[Xs[j].T @ b["G"][j] for j in range(n_eq)]),
        "g": np.concatenate([Xs[j].T @ b["y"][j] for j in range(n_eq)]),
        "V": np.block(
            [
                [Xs[j].T @ (weight[:, j, k][:, None] * Xs[k]) for k in range(n_eq)]
                for j in range(n_eq)
            ]
        ),
    }


def unit_moments(
    system: Dict[str, Any], d: List[np.ndarray], n_units: int
) -> np.ndarray:
    """Moment contributions of each unit at the coefficients ``d``."""
    out = []
    for b in system["blocks"]:
        n_eq = len(b["y"])
        u = np.column_stack([b["y"][j] - b["G"][j] @ d[j] for j in range(n_eq)])
        if system["common"]:
            u = np.einsum("ijk,ik->ij", b["weight"], u)
        cols = []
        for j in range(n_eq):
            X = b["X"] if system["common"] else b["X"][j]
            m = np.zeros((n_units, X.shape[1]))
            np.add.at(m, b["unit"], X * u[:, j][:, None])
            cols.append(m)
        out.append(np.column_stack(cols))
    if system["mixed"]:
        return np.asarray(out[0] + out[1])
    return np.column_stack(out)
