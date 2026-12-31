"""Parametric confounding bridges and their estimating equations.

Shared by :func:`statspai.proximal_regression` (Cui, Pu, Shi, Miao and
Tchetgen Tchetgen 2024) and :func:`statspai.fortified_pci` (Yu, Shi and
Tchetgen Tchetgen 2025). Both papers use the same two parametric bridges

* outcome bridge, linear:  ``h(W, A, X) = H b``;
* treatment bridge:        ``q(Z, A, X) = 1 + exp(s V t)`` with
  ``s = (-1)^(1 - A)``;

and the same final moment
``E[h(W, 1, X) - h(W, 0, X) + s q (Y - h(W, A, X))]``. They differ in the
columns of ``H`` and in the moments that pin ``t``, so one solver and one
variance formula serve both.

Standard errors come from the stacked estimating equations: the influence
function of the effect carries the influence functions of ``b`` and ``t``.
No finite-sample factor is applied.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .._deferred import optimize, stats
from ..core._linalg import lstsq as _lstsq
from ..exceptions import ConvergenceFailure, IdentificationFailure

__all__ = [
    "BridgeDesign",
    "BridgeFit",
    "cragg_donald",
    "fit_bridges",
    "linear_iv",
    "standardize",
    "treatment_bridge_design",
    "z_products",
]

# exp() argument beyond which a trial value of the treatment bridge is
# capped while the solver searches. The accepted solution must lie below it.
_MAX_INDEX = 50.0
# Relative size of the smallest singular value below which a moment Jacobian
# counts as rank deficient (columns are scaled first).
_RANK_TOL = 1e-9


@dataclass
class BridgeDesign:
    """Matrices of one fit. Every array has one row per observation."""

    H: np.ndarray  # regressors of the outcome bridge
    dH: np.ndarray  # H at A = 1 minus H at A = 0
    G: np.ndarray  # instruments of the outcome bridge
    V: np.ndarray  # index of the treatment bridge (before the sign)
    N: np.ndarray  # multipliers of the treatment-bridge moments
    C: np.ndarray  # their targets, N(A = 1) - N(A = 0)
    h_names: List[str] = field(default_factory=list)
    q_names: List[str] = field(default_factory=list)
    # t in the units of the data is ``q_to_raw @ t``
    q_to_raw: Optional[np.ndarray] = None
    # columns projected out of Y in the weighting estimator (fortified only)
    B: Optional[np.ndarray] = None


@dataclass
class BridgeFit:
    """Estimates of the three proximal estimators with their variances."""

    b: np.ndarray
    t: np.ndarray
    por: float
    por_se: float
    pipw: float
    pipw_se: float
    pdr: float
    pdr_se: float
    q: np.ndarray
    overid_stat: float
    overid_df: int
    overid_p: float
    solved: bool  # False: just identified but without a root
    moment_gap: float  # largest scaled sample moment of the treatment bridge

    def effective_sizes(self, A: np.ndarray) -> Tuple[float, float]:
        """Kish effective sample size of the weights ``q`` in each arm."""
        out = []
        for a in (1.0, 0.0):
            w = self.q[A == a]
            out.append(float(w.sum() ** 2 / (w**2).sum()))
        return out[0], out[1]


def standardize(M: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Centre and scale the columns of ``M``; constant columns are refused."""
    mean = M.mean(axis=0)
    sd = M.std(axis=0)
    bad = sd <= 1e-12 * (1.0 + np.abs(mean))
    if bad.any():
        raise IdentificationFailure(
            "A proxy or covariate column is constant in the estimation "
            f"sample (position(s) {np.flatnonzero(bad).tolist()} of the block).",
            recovery_hint="Drop the constant column.",
        )
    return (M - mean) / sd, mean, sd


def z_products(
    Z: np.ndarray, names: Sequence[str], max_order: int
) -> Tuple[np.ndarray, List[str]]:
    """Products of up to ``max_order`` distinct columns of ``Z``.

    These span the sums of functions that each leave out ``K - max_order``
    proxies, with linear working models (Yu et al. 2025, section 3.2 and
    section 5).
    """
    cols: List[np.ndarray] = []
    labels: List[str] = []
    for order in range(1, max_order + 1):
        for idx in combinations(range(Z.shape[1]), order):
            cols.append(np.prod(Z[:, list(idx)], axis=1))
            labels.append(":".join(names[j] for j in idx))
    if not cols:
        return np.zeros((len(Z), 0)), []
    return np.column_stack(cols), labels


def treatment_bridge_design(
    A: np.ndarray,
    Z: np.ndarray,
    X: np.ndarray,
    by_arm: bool,
    z_names: Sequence[str],
    x_names: Sequence[str],
) -> Tuple[np.ndarray, List[str], np.ndarray]:
    """Index columns of ``q`` on standardised proxies, names, back-transform.

    ``by_arm=False`` is ``(1, Z, A, X)``, equation (14) of Cui et al.
    ``by_arm=True`` gives every arm its own coefficients, which adds the
    ``A`` interactions those authors use in their application.
    """
    n = len(A)
    ZX = np.hstack([Z, X])
    S, mean, sd = standardize(ZX)
    k = ZX.shape[1]
    # (1, S) g  =  (1, ZX) R g
    R = np.zeros((k + 1, k + 1))
    R[0, 0] = 1.0
    R[0, 1:] = -mean / sd
    R[1:, 1:] = np.diag(1.0 / sd)
    base = np.column_stack([np.ones(n), S])
    kz = Z.shape[1]
    names = ["intercept", *z_names, *x_names]
    if by_arm:
        V = np.hstack([base * A[:, None], base * (1.0 - A)[:, None]])
        back = np.block([[R, np.zeros_like(R)], [np.zeros_like(R), R]])
        labels = [f"D=1:{m}" for m in names] + [f"D=0:{m}" for m in names]
        return V, labels, back
    V = np.column_stack([np.ones(n), S[:, :kz], A, S[:, kz:]])
    order = [0, *range(1, kz + 1), *range(kz + 1, k + 1)]
    back = np.zeros((k + 2, k + 2))
    keep = [0, *range(1, kz + 1), *range(kz + 2, k + 2)]
    back[np.ix_(keep, keep)] = R[np.ix_(order, order)]
    back[kz + 1, kz + 1] = 1.0
    return V, ["intercept", *z_names, "D", *x_names], back


def linear_iv(
    Y: np.ndarray, H: np.ndarray, G: np.ndarray, what: str
) -> Tuple[np.ndarray, np.ndarray]:
    """Two-stage least squares and the influence function of its coefficients.

    The influence function is the one of the estimating equation
    ``Pn[Pi' G (Y - H b)] = 0`` with the first stage ``Pi`` held at its
    limit, so the implied variance is the HC0 sandwich.
    """
    n = len(Y)
    scale = np.sqrt((H**2).mean(axis=0))
    if (scale == 0).any():
        raise IdentificationFailure(
            f"{what}: a regressor of the outcome bridge is zero everywhere.",
            recovery_hint="Drop the empty column.",
        )
    Hs = H / scale
    gs = np.sqrt((G**2).mean(axis=0))
    U, sv, _ = np.linalg.svd(G / np.where(gs > 0, gs, 1.0), full_matrices=False)
    U = U[:, sv > _RANK_TOL * sv[0]]
    fitted = U @ (U.T @ Hs)
    sv_f = np.linalg.svd(fitted, compute_uv=False)
    if sv_f.size < H.shape[1] or sv_f[-1] <= _RANK_TOL * sv_f[0]:
        raise IdentificationFailure(
            f"{what}: the outcome bridge is not identified. The instruments "
            "leave the bridge regressors rank deficient.",
            recovery_hint=(
                "Check that no covariate duplicates another column and that "
                "the treatment proxies move the outcome proxies."
            ),
            diagnostics={"smallest_singular_value": float(sv_f[-1])},
        )
    M = fitted.T @ fitted / n
    b = np.linalg.solve(M, fitted.T @ Y / n)
    infl = np.linalg.solve(M, (fitted * (Y - Hs @ b)[:, None]).T).T
    return b / scale, infl / scale


def cragg_donald(W: np.ndarray, G: np.ndarray, exog: np.ndarray) -> Optional[float]:
    """Minimum-eigenvalue first-stage F of ``W`` on the instruments in ``G``.

    ``exog`` holds the included instruments. With one column in ``W`` this is
    the first-stage F statistic. ``None`` when nothing is left over after
    ``exog`` or the first stage fits without error.
    """
    q_ex, _ = np.linalg.qr(exog)

    def resid(M: np.ndarray) -> np.ndarray:
        return np.asarray(M - q_ex @ (q_ex.T @ M))

    Wr, Gr = resid(W), resid(G)
    scale = np.sqrt((G**2).mean(axis=0))
    U, sv, _ = np.linalg.svd(Gr / scale, full_matrices=False)
    U = U[:, sv > _RANK_TOL * max(sv[0], np.sqrt(len(W)))]
    k2, df = U.shape[1], len(W) - exog.shape[1] - U.shape[1]
    if k2 == 0 or df <= 0:
        return None
    fit = U @ (U.T @ Wr)
    err = Wr - fit
    sigma = err.T @ err / df
    if np.linalg.eigvalsh(sigma)[0] <= 1e-14 * np.trace(Wr.T @ Wr) / df:
        return None
    root = np.linalg.inv(np.linalg.cholesky(sigma))
    return float(np.linalg.eigvalsh(root @ (fit.T @ fit) @ root.T)[0] / k2)


def _logit_start(V: np.ndarray, A: np.ndarray) -> np.ndarray:
    """Few Newton steps of a lightly ridged logit: a starting value only."""
    g = np.zeros(V.shape[1])
    ridge = 1e-3 * np.eye(V.shape[1])
    for _ in range(15):
        p = 1.0 / (1.0 + np.exp(-np.clip(V @ g, -30, 30)))
        hess = (V * (p * (1 - p))[:, None]).T @ V / len(A) + ridge
        step = np.linalg.solve(hess, V.T @ (A - p) / len(A) - ridge @ g)
        g = g + step
        if np.abs(step).max() < 1e-8:
            break
    return g


def _solve_treatment_bridge(
    A: np.ndarray, V: np.ndarray, N: np.ndarray, C: np.ndarray, what: str
) -> Tuple[np.ndarray, np.ndarray, float, bool, float]:
    """Solve ``Pn[s q(t) N - C] = 0``, or its two-step GMM form.

    Returns ``t``, the combination matrix ``L`` (``L Pn[m] = 0`` holds at the
    solution), the overidentification statistic, whether a just-identified
    system was solved exactly, and the largest scaled sample moment.
    """
    n, k = V.shape
    m = N.shape[1]
    s = np.where(A == 1.0, 1.0, -1.0)
    sV = V * s[:, None]
    target = C.mean(axis=0)

    def moments(t: np.ndarray) -> np.ndarray:
        e = np.exp(np.minimum(sV @ t, _MAX_INDEX))
        return np.asarray((s * (1.0 + e)) @ N / n - target)

    def jacobian(t: np.ndarray) -> np.ndarray:
        e = np.exp(np.minimum(sV @ t, _MAX_INDEX))
        return np.asarray((N * e[:, None]).T @ V / n)

    scale = np.sqrt((N**2).mean(axis=0))
    # Starting values: the bridge that would hold if Z measured the
    # confounder without error (an inverse logit propensity), then zero.
    # The treatment column cannot enter a logit for the treatment.
    drop = np.array([np.allclose(V[:, j], A) for j in range(k)])
    by_arm = not np.allclose(V[:, 0], 1.0)
    if by_arm:
        half = k // 2
        g = _logit_start(V[:, :half] + V[:, half:], A)
        start = -np.concatenate([g, g])
    else:
        start = np.zeros(k)
        start[~drop] = -_logit_start(V[:, ~drop], A)

    def minimise(root: np.ndarray, exact: bool = False) -> Optional[np.ndarray]:
        best: Optional[np.ndarray] = None
        best_val = np.inf
        for t0 in (start, 0.5 * start, np.zeros(k)):
            res = optimize.least_squares(
                lambda t: root @ moments(t),
                t0,
                jac=lambda t: root @ jacobian(t),
                method="lm",
                xtol=1e-15,
                ftol=1e-15,
                gtol=1e-15,
                max_nfev=2000,
            )
            t = np.asarray(res.x, dtype=float)
            # Gauss-Newton polish to the stationary point.
            for _ in range(25):
                J = root @ jacobian(t)
                step = _lstsq(J, -(root @ moments(t)), rcond=None)[0]
                if not np.isfinite(step).all() or np.abs(step).max() > 1.0:
                    break
                t = t + step
                if np.abs(step).max() < 1e-13 * (1.0 + np.abs(t).max()):
                    break
            if (sV @ t).max() >= _MAX_INDEX:
                continue
            J = root @ jacobian(t)
            r = root @ moments(t)
            grad = np.abs(J.T @ r).max()
            solved = np.abs(moments(t) / scale).max() < 1e-9 if exact else grad < 1e-9
            val = float(r @ r)
            if solved and val < best_val - 1e-12:
                best, best_val = t, val
            if best is not None and exact:
                break
        return best

    def fail() -> ConvergenceFailure:
        return ConvergenceFailure(
            f"{what}: no finite coefficients of the treatment bridge "
            "q(Z, A, X) solve or minimise its estimating equations in this "
            "sample.",
            recovery_hint=(
                "This happens when Z and W are weakly related, when the "
                "treatment is nearly determined by Z, or when the bridge form "
                "does not fit. Use stronger proxies or more data, try another "
                "by_arm, or report the outcome bridge alone "
                "(diagnostics['por'])."
            ),
            diagnostics={"n_moments": m, "n_parameters": k},
        )

    first_omega = np.linalg.inv(N.T @ N / n)
    first = np.linalg.cholesky(first_omega).T
    solved = True
    t = minimise(np.diag(1.0 / scale), exact=True) if m == k else None
    if t is not None:
        L = np.eye(k)
        stat = 0.0
    elif m == k:
        # No root: the bridge form cannot balance the sample. The minimiser
        # still gives a consistent estimate when the outcome bridge is right.
        solved = False
        t = minimise(first)
        if t is None:
            raise fail()
        L = jacobian(t).T @ first_omega
        stat = float("nan")
    else:
        t1 = minimise(first)
        if t1 is None:
            raise fail()
        e = np.exp(sV @ t1)
        mi = (s * (1.0 + e))[:, None] * N - C
        omega = np.linalg.inv(mi.T @ mi / n)
        t = minimise(np.linalg.cholesky(omega).T)
        if t is None:
            raise fail()
        L = jacobian(t).T @ omega
        g = moments(t)
        stat = float(n * g @ omega @ g)

    J = jacobian(t)
    sv = np.linalg.svd(J / scale[:, None], compute_uv=False)
    if sv[-1] <= _RANK_TOL * sv[0]:
        raise IdentificationFailure(
            f"{what}: the treatment bridge is not identified. The moments in "
            "W do not determine the coefficients on Z.",
            recovery_hint=(
                "Use proxies that are related given A and X, name fewer "
                "candidate proxies, or report the outcome bridge alone "
                "(diagnostics['por'])."
            ),
            diagnostics={"smallest_singular_value": float(sv[-1])},
        )
    return t, L, stat, solved, float(np.abs(moments(t) / scale).max())


def fit_bridges(
    Y: np.ndarray, A: np.ndarray, design: BridgeDesign, what: str
) -> BridgeFit:
    """Fit both bridges and the three estimators built on them."""
    n = len(Y)
    d = design
    s = np.where(A == 1.0, 1.0, -1.0)
    b, infl_b = linear_iv(Y, d.H, d.G, what)
    contrast = d.dH @ b
    por = float(contrast.mean())
    if_por = contrast - por + infl_b @ d.dH.mean(axis=0)

    def se(infl: np.ndarray) -> float:
        return float(np.sqrt(np.mean(infl**2) / n))

    try:
        t, L, stat, solved, gap = _solve_treatment_bridge(A, d.V, d.N, d.C, what)
    except (ConvergenceFailure, IdentificationFailure) as exc:
        # The outcome bridge was fitted; say what it gives on its own.
        raise type(exc)(
            f"{exc.args[0]} The outcome bridge alone gives {por:.4g} "
            f"(SE {se(if_por):.4g}), without double robustness.",
            recovery_hint=exc.recovery_hint,
            diagnostics={**exc.diagnostics, "por": por, "por_se": se(if_por)},
        ) from exc

    e = np.exp(s * (d.V @ t))
    q = 1.0 + e
    mi = (s * q)[:, None] * d.N - d.C
    LJ = L @ ((d.N * e[:, None]).T @ d.V / n)
    infl_t = -np.linalg.solve(LJ, L @ mi.T).T

    resid = Y - d.H @ b

    # Weighting estimator. With B, q is replaced by its residual on B, which
    # is the same as taking B out of Y.
    Yw, if_rho = Y, None
    if d.B is not None:
        rho, if_rho = linear_iv(Y, d.B, d.B, what)
        Yw = Y - d.B @ rho
    phi = s * q * Yw
    pipw = float(phi.mean())
    if_pipw = phi - pipw + infl_t @ ((d.V * (e * Yw)[:, None]).mean(axis=0))
    if if_rho is not None and d.B is not None:
        if_pipw = if_pipw - if_rho @ (d.B * (s * q)[:, None]).mean(axis=0)

    phi = contrast + s * q * resid
    pdr = float(phi.mean())
    if_pdr = (
        phi
        - pdr
        + infl_b @ (d.dH - d.H * (s * q)[:, None]).mean(axis=0)
        + infl_t @ (d.V * (e * resid)[:, None]).mean(axis=0)
    )

    df = d.N.shape[1] - d.V.shape[1]
    return BridgeFit(
        b=b,
        t=t if d.q_to_raw is None else d.q_to_raw @ t,
        por=por,
        por_se=se(if_por),
        pipw=pipw,
        pipw_se=se(if_pipw),
        pdr=pdr,
        pdr_se=se(if_pdr),
        q=q,
        overid_stat=stat,
        overid_df=df,
        overid_p=float(stats.chi2.sf(stat, df)) if df > 0 else float("nan"),
        solved=solved,
        moment_gap=gap,
    )


def named(names: Sequence[str], values: np.ndarray) -> Dict[str, Any]:
    """``dict`` of plain floats, for results and JSON."""
    return {k: float(v) for k, v in zip(names, values)}
