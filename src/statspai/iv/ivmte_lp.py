"""
Sharp identified bounds on Marginal Treatment Effect parameters —
Mogstad, Santos and Torgovitsky (2018, ECMA).

Instead of assuming a parametric form for the marginal treatment response
functions m_0, m_1 as in Brinch-Mogstad-Wiswall, MST characterise the
sharp identified set for a target parameter β* = E[ω₀ m₀ + ω₁ m₁] as the
solution of a pair of linear programs:

    LB = min_{m₀, m₁}  E[ω₀ m₀ + ω₁ m₁]
    UB = max_{m₀, m₁}  E[ω₀ m₀ + ω₁ m₁]

subject to
    (i) the IV moments implied by the data (reduced-form regressions on
        selected test functions of the propensity score);
    (ii) shape restrictions (e.g. bounded MTR, monotone MTE, etc.).

This module implements the LP pipeline with a polynomial basis. It
complements :func:`sp.iv.mte` (point-identified BMW) by giving the
*sharp* identified set under weaker assumptions — and, crucially, under
user-supplied shape restrictions.

Supported target parameters
---------------------------
- ``ate``, ``att``, ``atu``, ``late`` (via ``late_bounds`` argument)
- Policy-Relevant Treatment Effect (PRTE) — change in P(Z) policy
- Custom weights: pass ``omega=(omega0, omega1)`` callables.

Supported shape restrictions
----------------------------
- ``bounds_outcome`` — box-bound the outcome / MTR function.
- ``decreasing_mte`` — assume MTE is non-increasing in u (standard
  under "diminishing returns"; Heckman-Vytlacil 1999).
- ``monotone_d_on_z`` — imposed via the IV moments (Vytlacil 2002).

References
----------
Mogstad, M., Santos, A. and Torgovitsky, A. (2018). "Using Instrumental
    Variables for Inference about Policy Relevant Treatment Parameters."
    *Econometrica*, 86(5), 1589-1619. [@mogstad2018instrumental]

Heckman, J.J. and Vytlacil, E.J. (2005). Op. cit. [@heckman2005structural]
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from scipy.optimize import linprog

from .._aliases import accepts_aliases
from ..core._linalg import lstsq as _lstsq
from ..core._units import binary_scale


@dataclass
class IVMTEBounds:
    """Sharp bounds on an MTE-type target returned by :func:`ivmte_bounds`.

    ``lower_bound`` and ``upper_bound`` bound the ``target``; ``point_bmw`` is
    the point estimate of :func:`sp.iv.mte` on the same basis, for comparison.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> n = 3000
    >>> z = rng.normal(size=n)
    >>> v = rng.uniform(size=n)
    >>> d = (v < 1 / (1 + np.exp(-z))).astype(float)
    >>> y = 1 + (2 - 2 * v) * d + rng.normal(size=n)  # MTE(u) = 2 - 2u
    >>> df = pd.DataFrame({"y": y, "d": d, "z": z})
    >>> b = sp.ivmte_bounds("y", "d", ["z"], data=df, target="ate")
    >>> isinstance(b, sp.IVMTEBounds)
    True
    """

    target: str
    lower_bound: float
    upper_bound: float
    point_bmw: Optional[float]  # BMW point-identified estimate for comparison
    basis_degree: int
    n_moments: int
    n_obs: int
    shape_restrictions: List[str]
    lp_status: Tuple[str, str]
    extra: Dict

    def summary(self) -> str:
        lines = [
            f"MST (2018) sharp identified bounds — target: {self.target}",
            "-" * 60,
            f"  Lower bound          : {self.lower_bound:>10.4f}",
            f"  Upper bound          : {self.upper_bound:>10.4f}",
        ]
        if self.point_bmw is not None:
            lines.append(f"  BMW point (compare)  : {self.point_bmw:>10.4f}")
        lines.append(f"  Polynomial degree    : {self.basis_degree}")
        lines.append(f"  IV moments used      : {self.n_moments}")
        lines.append(f"  Shape restrictions   : {self.shape_restrictions or '[none]'}")
        lines.append(
            f"  LP solve status      : LB={self.lp_status[0]},  UB={self.lp_status[1]}"
        )
        return "\n".join(lines)


# ═══════════════════════════════════════════════════════════════════════
#  Helpers
# ═══════════════════════════════════════════════════════════════════════


def _grab(v: Any, data: Any, cols: bool = False) -> np.ndarray:
    if isinstance(v, str):
        return np.asarray(data[v].values.astype(float))
    if cols and isinstance(v, list) and all(isinstance(x, str) for x in v):
        return np.asarray(data[v].values.astype(float))
    return np.asarray(v, dtype=float)


def _fit_logit(D: np.ndarray, Z: np.ndarray) -> np.ndarray:
    """Short logit Newton-Raphson; returns fitted P(D=1 | Z)."""
    n, k = Z.shape
    # The ridge and the stopping rule below are for columns of order one.
    Z = Z / binary_scale(np.sqrt((Z**2).mean(axis=0)))
    beta = np.zeros(k)
    for _ in range(60):
        eta = Z @ beta
        p = 1.0 / (1.0 + np.exp(-eta))
        W = p * (1 - p)
        g = Z.T @ (D - p)
        H = Z.T @ (Z * W[:, None]) + 1e-8 * np.eye(k)
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:  # pragma: no cover
            step = _lstsq(H, g, rcond=None)[0]
        beta += step
        if np.linalg.norm(step) < 1e-8:
            break
    return np.asarray(np.clip(1.0 / (1.0 + np.exp(-(Z @ beta))), 1e-4, 1 - 1e-4))


def _poly_u(u: np.ndarray, K: int) -> np.ndarray:
    u = np.asarray(u, dtype=float).reshape(-1)
    return np.vander(u, N=K + 1, increasing=True)


def _int_poly(a: float, b: float, K: int) -> np.ndarray:
    """∫_a^b [1, u, ..., u^K] du  (length K+1)."""
    return np.array([(b ** (k + 1) - a ** (k + 1)) / (k + 1) for k in range(K + 1)])


# ═══════════════════════════════════════════════════════════════════════
#  IV moments
# ═══════════════════════════════════════════════════════════════════════


def _build_iv_moments(
    p_hat: np.ndarray,
    D: np.ndarray,
    Y: np.ndarray,
    K: int,
    n_bins: int = 8,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Construct IV moment constraints using binned propensity-score cells.

    For each observation ``i`` with propensity ``P_i`` the MTR
    parameterisation ``m_d(u) = Σ_k θ_{d,k} u^k`` gives

        E[Y_i · D_i | P_i]         = Σ_k θ_{1,k} · P_i^{k+1} / (k+1)
        E[Y_i · (1 - D_i) | P_i]   = Σ_k θ_{0,k} · (1 - P_i^{k+1}) / (k+1)

    Multiplying both sides by ``1{P_i ∈ bin b}`` and averaging over ``i``
    turns each bin into two linear moment equations for ``θ``. Binning is
    the transparent special case of MST's test-function framework.

    Returns
    -------
    A_theta : (n_moments, 2(K+1)) matrix of moment coefficients.
    b       : (n_moments,) empirical LHS values.
    edges   : (n_bins+1,) bin edges used.
    counts  : (n_bins, 2) treated / untreated counts per bin.
    """
    edges = np.quantile(p_hat, np.linspace(0, 1, n_bins + 1))
    edges[0] = min(edges[0], 0.0)
    edges[-1] = max(edges[-1], 1.0)
    edges = np.unique(edges)
    n_bins = len(edges) - 1

    n = len(Y)
    rows_A = []
    rows_b = []
    bin_counts = np.zeros((n_bins, 2), dtype=int)

    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        in_bin = (p_hat >= lo) & (p_hat <= hi if b == n_bins - 1 else p_hat < hi)
        if in_bin.sum() < 2:
            continue  # pragma: no cover
        treated = in_bin & (D == 1)
        untreated = in_bin & (D == 0)
        bin_counts[b, 0] = treated.sum()
        bin_counts[b, 1] = untreated.sum()

        # Per-obs coefficient vectors (shape K+1)
        p_in = p_hat[in_bin]
        # treated row: coefficient on θ_{1,k} is E[P^{k+1}/(k+1) · 1{P∈b}]
        c1 = np.array([(p_in ** (k + 1)).sum() / (k + 1) / n for k in range(K + 1)])
        # untreated row: coefficient on θ_{0,k} is E[(1 - P^{k+1})/(k+1) · 1{P∈b}]
        c0 = np.array(
            [((1 - p_in ** (k + 1)).sum() / (k + 1) / n) for k in range(K + 1)]
        )

        if treated.sum() >= 1:
            row = np.zeros(2 * (K + 1))
            row[: K + 1] = c1
            rows_A.append(row)
            rows_b.append(float((Y * treated).sum() / n))
        if untreated.sum() >= 1:
            row = np.zeros(2 * (K + 1))
            row[K + 1 :] = c0
            rows_A.append(row)
            rows_b.append(float((Y * untreated).sum() / n))

    if not rows_A:
        raise RuntimeError("No usable propensity-score bins.")  # pragma: no cover
    return np.array(rows_A), np.array(rows_b), edges, bin_counts


# ═══════════════════════════════════════════════════════════════════════
#  Target parameter weights
# ═══════════════════════════════════════════════════════════════════════


def _target_weights(
    target: str,
    K: int,
    p_hat: np.ndarray,
    late_bounds: Optional[Tuple[float, float]] = None,
    policy_prob: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Return the length-(2*(K+1)) vector c such that β* = c·[theta_1; theta_0]."""
    ones = _int_poly(0.0, 1.0, K)  # ∫_0^1 u^k du

    if target == "ate":
        # ATE = E[m_1 - m_0] = theta_1' ones - theta_0' ones
        c = np.concatenate([ones, -ones])
        return np.asarray(c)

    orders = np.arange(1, K + 2)  # k + 1
    # int_0^p u^k du, one row per observation
    upper = p_hat[:, None] ** orders / orders

    if target == "att":
        # A unit with propensity p is treated when its resistance U is
        # below p, so ATT = E[int_0^P MTE(u) du] / E[P]: the average runs
        # over the whole sample, every unit weighted by its propensity.
        wk = upper.mean(axis=0) / p_hat.mean()
        return np.concatenate([wk, -wk])

    if target == "atu":
        # ATU = E[int_P^1 MTE(u) du] / E[1 - P]
        wk = (ones - upper).mean(axis=0) / (1.0 - p_hat).mean()
        return np.concatenate([wk, -wk])

    if target == "late":
        if late_bounds is None:
            raise ValueError("target='late' requires late_bounds=(p_lo, p_hi).")
        pl, ph = late_bounds
        c = (_int_poly(pl, ph, K) - 0) / (ph - pl)
        return np.concatenate([c, -c])

    if target == "prte":
        # PRTE(ψ) = E[ψ_1(P) · (m_1 - m_0)] / E[ψ_1(P) - ψ_0(P)]
        # Simplest version: compare two policies p_hat vs `policy_prob`.
        # Approximate numerator using the policy density shift.
        if policy_prob is None:
            raise ValueError("target='prte' requires policy_prob array.")
        # PRTE = E[int_P^{P'} MTE(u) du] / E[P' - P], with the integrals of
        # the polynomial basis in closed form.
        policy = np.asarray(policy_prob, dtype=float).reshape(-1)
        denom = float(policy.mean() - p_hat.mean())
        if abs(denom) < 1e-8:
            raise ValueError(
                "PRTE denominator too small; policy shift is negligible."
            )  # pragma: no cover
        new = policy[:, None] ** orders / orders
        wk = (new.mean(axis=0) - upper.mean(axis=0)) / denom
        return np.concatenate([wk, -wk])

    raise ValueError(f"Unknown target: {target}")


# ═══════════════════════════════════════════════════════════════════════
#  Shape constraint matrices
# ═══════════════════════════════════════════════════════════════════════


def _shape_constraints(
    K: int,
    bounds_outcome: Optional[Tuple[float, float]] = None,
    decreasing_mte: bool = False,
    u_discretisation: int = 51,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (A_ub, b_ub) for inequality constraints in the LP."""
    rows = []
    rhs = []
    u_grid = np.linspace(0.0, 1.0, u_discretisation)

    if bounds_outcome is not None:
        lo, hi = bounds_outcome
        # For each u in grid, m_d(u) ≤ hi  and  -m_d(u) ≤ -lo
        for u in u_grid:
            poly = np.array([u**k for k in range(K + 1)])
            zeros = np.zeros(K + 1)
            # m_1(u) ≤ hi:       [poly, 0] @ theta ≤ hi
            rows.append(np.concatenate([poly, zeros]))
            rhs.append(hi)
            # -m_1(u) ≤ -lo
            rows.append(-np.concatenate([poly, zeros]))
            rhs.append(-lo)
            # m_0(u) ≤ hi:       [0, poly] @ theta ≤ hi
            rows.append(np.concatenate([zeros, poly]))
            rhs.append(hi)
            rows.append(-np.concatenate([zeros, poly]))
            rhs.append(-lo)

    if decreasing_mte:
        # d/du MTE(u) ≤ 0  ⟺  sum_{k=1} k*u^{k-1} (theta_{1,k} - theta_{0,k}) ≤ 0
        for u in u_grid:
            dpoly = np.array(
                [0.0 if k == 0 else k * u ** (k - 1) for k in range(K + 1)]
            )
            rows.append(np.concatenate([dpoly, -dpoly]))
            rhs.append(0.0)

    if not rows:
        return np.empty((0, 2 * (K + 1))), np.empty(0)
    return np.array(rows), np.array(rhs)


# ═══════════════════════════════════════════════════════════════════════
#  Two-step estimator (minimum criterion, then bounds)
# ═══════════════════════════════════════════════════════════════════════


def _cell_shares(counts: np.ndarray, n: int) -> np.ndarray:
    """Sample share of the (bin, arm) cell behind each moment row, in the
    order ``_build_iv_moments`` writes the rows."""
    shares = [c / n for row in counts for c in row if c > 0]
    return np.asarray(shares, dtype=float)


def _criterion_bounds(
    A_eq: np.ndarray,
    b_eq: np.ndarray,
    shares: np.ndarray,
    c: np.ndarray,
    A_shape: np.ndarray,
    b_shape: np.ndarray,
    tol: float,
) -> Tuple[Any, Any, float]:
    """Bounds over the MTRs that nearly minimise the moment criterion.

    The moments are rescaled to cell means. With ``a = a_plus - a_minus``
    the deviation of each one, step 1 minimises ``sum(a_plus + a_minus)``
    under the shape restrictions; step 2 minimises and maximises the
    target with that sum held to ``(1 + tol)`` times its minimum.
    """
    from ..exceptions import NumericalInstability

    G = A_eq / shares[:, None]
    beta = b_eq / shares
    m, n_vars = G.shape
    A_fit = np.hstack([G, -np.eye(m), np.eye(m)])
    A_ub = np.hstack([A_shape, np.zeros((A_shape.shape[0], 2 * m))])
    bounds = [(None, None)] * n_vars + [(0, None)] * (2 * m)
    total = np.concatenate([np.zeros(n_vars), np.ones(2 * m)])
    kw: Dict[str, Any] = dict(A_eq=A_fit, b_eq=beta, bounds=bounds, method="highs")
    first = linprog(
        c=total,
        A_ub=A_ub if A_ub.shape[0] else None,
        b_ub=b_shape if A_ub.shape[0] else None,
        **kw,
    )
    if not first.success:
        raise NumericalInstability(
            "sp.ivmte_bounds: the criterion could not be minimised under the "
            f"shape restrictions ({first.message}).",
            recovery_hint=(
                "Check that bounds_outcome=(lo, hi) has lo < hi and contains "
                "the outcome, or drop decreasing_mte."
            ),
        )
    q_min = float(first.fun)
    A_ub2 = np.vstack([A_ub, total])
    b_ub2 = np.concatenate([b_shape, [q_min * (1.0 + tol)]])
    obj = np.concatenate([c, np.zeros(2 * m)])
    res_lo = linprog(c=obj, A_ub=A_ub2, b_ub=b_ub2, **kw)
    res_hi = linprog(c=-obj, A_ub=A_ub2, b_ub=b_ub2, **kw)
    return res_lo, res_hi, q_min


# ═══════════════════════════════════════════════════════════════════════
#  Public API
# ═══════════════════════════════════════════════════════════════════════


@accepts_aliases(treatment="treat")
def ivmte_bounds(
    y: Union[np.ndarray, pd.Series, str],
    treat: Union[np.ndarray, pd.Series, str],
    instruments: Union[np.ndarray, pd.DataFrame, List[str]],
    exog: Optional[Union[np.ndarray, pd.DataFrame, List[str]]] = None,
    data: Optional[pd.DataFrame] = None,
    target: str = "ate",
    late_bounds: Optional[Tuple[float, float]] = None,
    policy_prob: Optional[np.ndarray] = None,
    basis_degree: int = 3,
    n_propensity_bins: int = 8,
    bounds_outcome: Optional[Tuple[float, float]] = None,
    decreasing_mte: bool = False,
    add_const: bool = True,
    include_bmw_point: bool = True,
    criterion_tol: Optional[float] = None,
    shape_grid: int = 51,
) -> IVMTEBounds:
    """
    Sharp identified bounds for an MTE-type target parameter — MST (2018).

    Parameters
    ----------
    y, treat, instruments, exog, data : usual IV arguments (``treatment``
        is accepted for ``treat``); ``treat``
        must be binary.
    target : {'ate', 'att', 'atu', 'late', 'prte'}
    late_bounds : (p_lo, p_hi), only for ``target='late'``.
    policy_prob : new propensity realisation, only for ``target='prte'``.
    basis_degree : polynomial order K for the MTR basis.
    n_propensity_bins : number of propensity-score cells used for the
        reduced-form IV moments.
    bounds_outcome : (lo, hi) box-constraint on the MTR functions.
        If your outcome is in [0, 1] (e.g. employment), pass (0, 1).
    decreasing_mte : if True, impose non-increasing MTE (Heckman-Vytlacil).
    include_bmw_point : also run :func:`sp.iv.mte` with the same basis
        and return the point estimate for side-by-side reporting.
    criterion_tol : float, optional
        How the moments are allowed to miss. ``None`` (default): every
        moment may deviate by about twice its least-squares residual, and
        by at least 2e-4 standard deviations of the outcome. A number selects
        the two-step estimator of Mogstad, Santos and Torgovitsky (2018)
        as R's ``ivmte`` runs it: first minimise the sum of the absolute
        deviations of the moments under the shape restrictions, then bound
        the target over every MTR pair whose criterion is at most
        ``(1 + criterion_tol)`` times that minimum. The moments are then
        stated as cell means, ``E[Y | D = d, P in bin]``, the coefficients
        of the saturated regression ``y ~ 0 + d:bin + (1 - d):bin`` that
        ``ivmte(ivlike = ...)`` would be given. ``ivmte``'s default is
        ``criterion.tol = 1e-4``.
    shape_grid : int, default 51
        Number of equally spaced values of ``u`` in [0, 1] at which
        ``bounds_outcome`` and ``decreasing_mte`` are imposed. Raise it when
        ``basis_degree`` is 3 or more; the error of the bounds falls with the
        square of the spacing.

    Returns
    -------
    IVMTEBounds

    Notes
    -----
    The shape restrictions are imposed at ``shape_grid`` equally spaced
    values of ``u``. That is exact for an outcome bound on linear MTRs and for a
    decreasing MTE on linear or quadratic MTRs; for higher degrees the
    restriction can be violated between grid points, by an amount that
    moved a bound by 6e-5 in the cubic case of the reference comparison.
    R's ``ivmte`` audits on its own grid and states monotonicity as
    differences between neighbouring grid points, so the two agree to
    solver precision where the grid does not bind and to about 1e-4
    otherwise. With 2,000 points on both sides (``shape_grid=2001`` here,
    ``audit.nu`` there) the cubic case agrees to 1e-6.

    The ATT, ATU and PRTE weights are exact integrals of the polynomial
    basis over the whole sample: a unit with propensity ``p`` is treated
    when its resistance is below ``p``, so ``ATT = E[int_0^P MTE] / E[P]``.

    The linear programs are solved for the outcome in standard deviations
    and the bounds are converted back, so that they scale with the outcome
    (and with ``bounds_outcome``).

    .. versionchanged:: 1.62.0
        The least slack of a moment was 2e-4 in the units of the outcome and
        is now 2e-4 standard deviations. Before, the bounds were too wide
        for an outcome with a small standard deviation.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> n = 3000
    >>> z = rng.normal(size=n)
    >>> v = rng.uniform(size=n)
    >>> d = (v < 1 / (1 + np.exp(-z))).astype(float)
    >>> y = 1 + (2 - 2 * v) * d + rng.normal(size=n)  # MTE(u) = 2 - 2u
    >>> df = pd.DataFrame({"y": y, "d": d, "z": z})
    >>> b = sp.ivmte_bounds("y", "d", ["z"], data=df, target="ate")
    >>> bool(b.lower_bound <= b.upper_bound)
    True
    """
    if int(shape_grid) != shape_grid or shape_grid < 2:
        from ..exceptions import MethodIncompatibility

        raise MethodIncompatibility(
            f"sp.ivmte_bounds: shape_grid={shape_grid!r} must be a whole number "
            "of at least 2, so that both ends of [0, 1] are on the grid.",
            recovery_hint="Use the default 51, or more for basis_degree >= 3.",
            diagnostics={"shape_grid": shape_grid},
        )
    if criterion_tol is not None:
        from ..exceptions import MethodIncompatibility

        if not np.isfinite(criterion_tol) or criterion_tol < 0:
            raise MethodIncompatibility(
                f"sp.ivmte_bounds: criterion_tol={criterion_tol!r} must be a "
                "finite number that is not negative.",
                recovery_hint=(
                    "Pass criterion_tol=1e-4 (R ivmte's default) or leave it "
                    "at None for the residual-slack rule."
                ),
            )
    Y = _grab(y, data).reshape(-1)
    D = _grab(treat, data).reshape(-1)
    uniq = np.unique(D[~np.isnan(D)])
    if not set(uniq.tolist()).issubset({0.0, 1.0}):
        raise ValueError("MST ivmte requires binary 0/1 treatment.")  # pragma: no cover
    Z = _grab(instruments, data, cols=True)
    if Z.ndim == 1:
        Z = Z.reshape(-1, 1)

    n = len(Y)
    if exog is None:
        X = np.ones((n, 1)) if add_const else np.empty((n, 0))
    else:
        Xn = _grab(exog, data, cols=True)
        if Xn.ndim == 1:
            Xn = Xn.reshape(-1, 1)
        X = np.column_stack([np.ones(n), Xn]) if add_const else Xn

    # Propensity score using [1, X, Z]
    Zprop = np.column_stack([X, Z]) if X.shape[1] else Z
    p_hat = _fit_logit(D, Zprop)

    # NOTE: X covariates enter only the propensity score; MTRs are modelled
    # as functions of ``u`` alone (equivalent to MTE at ``X = X̄``). Full
    # support for ``X``-varying MTRs is a planned extension — see R's
    # ``ivmte`` for the reference implementation.

    K = int(basis_degree)
    # The slack floor and the solver's tolerance are absolute, so the programs
    # are stated for the outcome in standard deviations.
    sd = float(Y.std())
    level = sd if np.isfinite(sd) and sd > 0 else 1.0
    # Build IV moments
    A_eq, b_eq, edges, counts = _build_iv_moments(
        p_hat,
        D,
        Y / level,
        K,
        n_bins=n_propensity_bins,
    )
    n_moments = A_eq.shape[0]

    # Target parameter objective: c' theta
    c = _target_weights(
        target, K, p_hat, late_bounds=late_bounds, policy_prob=policy_prob
    )

    # Shape constraints
    A_ub, b_ub = _shape_constraints(
        K,
        bounds_outcome=(
            None
            if bounds_outcome is None
            else (bounds_outcome[0] / level, bounds_outcome[1] / level)
        ),
        decreasing_mte=decreasing_mte,
        u_discretisation=int(shape_grid),
    )

    n_vars = 2 * (K + 1)
    bounds = [(None, None)] * n_vars  # unrestricted

    # Replace strict equality with slack inequalities:
    #   -ε ≤ A_eq θ - b ≤ ε
    # The slack absorbs sampling error so the LP is always feasible; MST
    # (2018) §4 propose a data-driven choice, which we approximate by the
    # standard error of each moment estimated via plug-in residuals.
    moment_se = np.sqrt((A_eq @ _lstsq(A_eq, b_eq, rcond=None)[0] - b_eq) ** 2 + 1e-8)
    # Use a fixed small slack (2 × residual scale) to accommodate over-id
    slack = 2.0 * moment_se

    # Stack: [A_eq; -A_eq] θ ≤ [b + slack; -b + slack]
    A_ub_full = np.vstack([A_eq, -A_eq])
    b_ub_full = np.concatenate([b_eq + slack, -b_eq + slack])
    if A_ub.size > 0:
        A_ub_full = np.vstack([A_ub_full, A_ub])
        b_ub_full = np.concatenate([b_ub_full, b_ub])

    kw = dict(
        A_ub=A_ub_full,
        b_ub=b_ub_full,
        bounds=bounds,
        method="highs",
    )

    criterion_min = None
    if criterion_tol is None:
        # Lower bound: minimise c' theta
        res_lo = linprog(c=c, **kw)
        # Upper bound: maximise -> minimise -c
        res_hi = linprog(c=-c, **kw)
    else:
        res_lo, res_hi, criterion_min = _criterion_bounds(
            A_eq, b_eq, _cell_shares(counts, n), c, A_ub, b_ub, float(criterion_tol)
        )
        criterion_min *= level

    lb = float(res_lo.fun) * level if res_lo.success else np.nan
    ub = float(-res_hi.fun) * level if res_hi.success else np.nan
    if not (res_lo.success and res_hi.success):
        import warnings

        from ..exceptions import StatsPAIWarning

        hint = (
            "Pass criterion_tol=1e-4: the minimum-criterion estimator has a "
            "solution whenever the shape restrictions are consistent."
            if criterion_tol is None
            else "Check bounds_outcome and decreasing_mte."
        )
        warnings.warn(
            StatsPAIWarning(
                "sp.ivmte_bounds: the linear program has no solution, so a "
                "bound is NaN (lower: "
                f"{res_lo.message if not res_lo.success else 'optimal'}; upper: "
                f"{res_hi.message if not res_hi.success else 'optimal'}). "
                + (
                    "No MTR pair meets every moment within its residual slack "
                    "and the shape restrictions at once. "
                    if criterion_tol is None
                    else ""
                )
                + hint,
                recovery_hint=hint,
            ),
            stacklevel=2,
        )

    # BMW point (if requested)
    bmw_point = None
    if include_bmw_point:
        try:
            from .mte import mte

            m = mte(
                y=y,
                treat=treat,
                instruments=instruments,
                exog=exog,
                data=data,
                poly_degree=K,
                add_const=add_const,
            )
            bmw_point = {
                "ate": m.ate,
                "att": m.att,
                "atu": m.atu,
                "late": m.late_2sls,
            }.get(target, None)
        except Exception as exc:  # pragma: no cover
            from ..core._fallback import warn_fallback

            warn_fallback(
                "ivmte_lp parametric (Brinch-Mogstad-Wiswall) point estimate",
                exc,
                "only the bounds are reported",
            )
            bmw_point = None

    shape_strs = []
    if bounds_outcome is not None:
        shape_strs.append(f"bounds_outcome={bounds_outcome}")
    if decreasing_mte:
        shape_strs.append("decreasing_mte")

    return IVMTEBounds(
        target=target,
        lower_bound=lb,
        upper_bound=ub,
        point_bmw=bmw_point,
        basis_degree=K,
        n_moments=n_moments,
        n_obs=n,
        shape_restrictions=shape_strs,
        lp_status=(
            res_lo.message if not res_lo.success else "optimal",
            res_hi.message if not res_hi.success else "optimal",
        ),
        extra={
            "propensity_edges": edges,
            "bin_counts": counts,
            "theta_lo": res_lo.x[:n_vars] * level if res_lo.success else None,
            "theta_hi": res_hi.x[:n_vars] * level if res_hi.success else None,
            "p_hat": p_hat,
            "moment_rule": (
                "residual slack" if criterion_tol is None else "minimum criterion"
            ),
            "criterion_tol": criterion_tol,
            "criterion_min": criterion_min,
        },
    )


__all__ = ["ivmte_bounds", "IVMTEBounds"]
