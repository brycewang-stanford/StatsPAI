"""
Weak-IV-robust confidence *sets* for a single endogenous regressor.

These routines invert weak-IV-robust tests across a grid of candidate
values of β₀ to yield confidence sets that remain valid regardless of
instrument strength. Three variants:

- :func:`anderson_rubin_ci` — AR (1949) test by grid inversion.
- :func:`conditional_lr_ci` — Moreira (2003) CLR test by grid inversion
  (uniformly most powerful invariant in the single-endogenous case).
- :func:`k_test_ci`         — Kleibergen (2002, 2005) K/K-J test by grid
  inversion; faster than CLR and also weak-IV-robust.

When the first-stage F is large, all three sets collapse to the usual
normal Wald CI; when identification is weak, they can be much wider
(or even unbounded / disconnected), which is the *correct* behaviour.

References
----------
Anderson, T.W. and Rubin, H. (1949).
    "Estimation of the Parameters of a Single Equation in a Complete
    System of Stochastic Equations." *AMS*, 20(1), 46-63. [@anderson1949estimation]

Moreira, M.J. (2003). "A conditional likelihood ratio test for structural
    models." *Econometrica*, 71(4), 1027-1048. [@moreira2003conditional]

Kleibergen, F. (2002). "Pivotal statistics for testing structural
    parameters in instrumental variables regression."
    *Econometrica*, 70(5), 1781-1803. [@kleibergen2002pivotal]

Kleibergen, F. (2005). "Testing parameters in GMM without assuming
    that they are identified." *Econometrica*, 73(4), 1103-1123. [@kleibergen2005testing]

Andrews, I., Stock, J.H. and Sun, L. (2019). "Weak Instruments in IV
    Regression: Theory and Practice." *Annual Review of Economics*, 11. [@andrews2019weak]
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from scipy import special

from .._deferred import integrate, optimize, stats
from ..core._linalg import lstsq as _lstsq
from ..core._linalg import matrix_rank as _matrix_rank
from ..core._projection import TallGram, unit_lstsq
from ..exceptions import DataInsufficient, IdentificationFailure, MethodIncompatibility


def _clr_conditional_pvalue(m: float, qt: float, k: int) -> float:
    """Exact null p-value of the CLR statistic given ``T'T = qt``.

    Under H0 the CLR statistic is a function of ``Q1 ~ chi2(1)`` and
    ``Q_{k-1} ~ chi2(k-1)`` (independent) given ``qt``; integrating out the
    angle between ``S`` and ``T`` gives

        P(CLR > m | qt) = 1 - 2K int_0^1 F_k((qt + m) / (1 + qt x^2 / m))
                                        (1 - x^2)^((k-3)/2) dx,

    ``K = Gamma(k/2) / (sqrt(pi) Gamma((k-1)/2))`` and ``F_k`` the chi2(k)
    CDF (``x = sin(t)`` for ``k = 2``, where the weight is singular). This is
    the representation R ``ivmodel::condPvalue`` evaluates; with one
    instrument CLR equals AR and the p-value is the chi2(1) tail (ivmodel
    uses F(1, n - p - 1) there). Checked against 4e6-draw simulation to
    MC error for k = 2, 3, 5 when it was added.
    """
    if not np.isfinite(m):
        return 0.0
    if m <= 0:
        return 1.0
    if k == 1:
        return float(stats.chi2.sf(m, 1))
    K = special.gamma(k / 2.0) / (np.sqrt(np.pi) * special.gamma((k - 1) / 2.0))
    if k == 2:
        val = integrate.quad(
            lambda t: special.chdtr(k, (qt + m) / (1.0 + qt * np.sin(t) ** 2 / m)),
            0.0,
            np.pi / 2.0,
            epsabs=1e-14,
            epsrel=1e-12,
            limit=200,
        )[0]
    else:
        e = (k - 3) / 2.0
        val = integrate.quad(
            lambda x: special.chdtr(k, (qt + m) / (1.0 + qt * x * x / m))
            * (1.0 - x * x) ** e,
            0.0,
            1.0,
            epsabs=1e-14,
            epsrel=1e-12,
            limit=200,
        )[0]
    return float(min(max(1.0 - 2.0 * K * val, 0.0), 1.0))


def _clr_conditional_critical_value(qt: float, k: int, level: float) -> float:
    """``c`` with ``P(CLR > c | qt) = 1 - level`` (exact; see above)."""
    alpha = 1.0 - level
    if k == 1:
        return float(stats.chi2.ppf(level, 1))
    # CLR lies between the LM (chi2(1)) and AR (chi2(k)) pivots, so the
    # conditional quantile is bracketed by their quantiles.
    lo = float(stats.chi2.ppf(level, 1)) * (1.0 - 1e-9)
    hi = float(stats.chi2.ppf(level, k)) * (1.0 + 1e-9)
    return float(
        optimize.brentq(
            lambda c: _clr_conditional_pvalue(c, qt, k) - alpha,
            lo,
            hi,
            xtol=1e-12,
            rtol=1e-13,
        )
    )


@dataclass
class WeakIVConfidenceSet:
    method: str
    level: float
    beta_grid: np.ndarray
    statistic: np.ndarray
    critical_value: np.ndarray
    in_set: np.ndarray
    lower: float
    upper: float
    is_empty: bool
    is_connected: bool
    is_unbounded: bool
    extra: dict
    # The pieces of the set over the whole real line, found when the grid is
    # the default one. ``None`` with a user's ``beta_grid``: the grid is then
    # the range the user asked about, and the set is read off it.
    pieces: Optional[List[Tuple[float, float]]] = None

    def __repr__(self) -> str:
        if self.is_empty:
            body = "empty"
        else:
            body = f"lower={self.lower:.6g}, upper={self.upper:.6g}"
            if not self.is_connected:
                body += ", disconnected"
            if self.is_unbounded:
                body += ", unbounded" if self.pieces else ", may be unbounded"
        return (
            f"WeakIVConfidenceSet(method={self.method!r}, "
            f"level={self.level:g}, {body}, grid={len(self.beta_grid)} points)"
        )

    def as_intervals(self) -> List[Tuple[float, float]]:
        """Return the CI as a list of (lo, hi) intervals (handles disconnection).

        With the default grid every endpoint is root-found and an unbounded
        side is ``-inf`` / ``inf``. With a user's ``beta_grid`` the grid
        decides the pieces: the outermost two endpoints are root-found (see
        :func:`_build_set`) and interior boundaries stay at grid resolution.
        A connected set reports exactly ``[(lower, upper)]``.
        """
        if self.is_empty:
            return []
        if self.pieces is not None:
            return [(float(lo), float(hi)) for lo, hi in self.pieces]
        intervals = []
        in_set = self.in_set
        grid = self.beta_grid
        i = 0
        n = len(grid)
        while i < n:
            if in_set[i]:
                j = i
                while j + 1 < n and in_set[j + 1]:
                    j += 1
                intervals.append((float(grid[i]), float(grid[j])))
                i = j + 1
            else:
                i += 1
        if intervals and np.isfinite(self.lower):
            intervals[0] = (float(self.lower), intervals[0][1])
        if intervals and np.isfinite(self.upper):
            intervals[-1] = (intervals[-1][0], float(self.upper))
        return intervals

    def to_dict(self, detail: str = "standard") -> dict:
        """JSON-safe description of the confidence set.

        The set itself (``lower`` / ``upper`` / ``intervals`` and the three
        shape flags) is what a caller reports; the test-inversion grid is
        left out. Without this method the agent / MCP serializers found no
        fields to read and returned only the method name.

        Parameters
        ----------
        detail : {"minimal", "standard", "agent"}, default "standard"
            Accepted for the common result protocol; every level returns
            the same fields.

        Returns
        -------
        dict
            ``method``, ``level``, ``lower``, ``upper``, ``ci``,
            ``intervals``, ``is_empty``, ``is_connected``, ``is_unbounded``,
            ``n_grid``, ``grid_range`` and the scalar entries of ``extra``.
            A non-finite endpoint is reported as ``None``.
        """

        def _num(v: float) -> Optional[float]:
            return float(v) if np.isfinite(v) else None

        out = {
            "method": self.method,
            "level": float(self.level),
            "lower": None if self.is_empty else _num(self.lower),
            "upper": None if self.is_empty else _num(self.upper),
            "intervals": [[_num(lo), _num(hi)] for lo, hi in self.as_intervals()],
            "is_empty": bool(self.is_empty),
            "is_connected": bool(self.is_connected),
            "is_unbounded": bool(self.is_unbounded),
            "n_grid": int(len(self.beta_grid)),
            "grid_range": [float(self.beta_grid[0]), float(self.beta_grid[-1])],
        }
        out["ci"] = [out["lower"], out["upper"]]
        for key, value in (self.extra or {}).items():
            if isinstance(value, (bool, int, float, str)) or value is None:
                out[str(key)] = value
            elif isinstance(value, np.generic):
                out[str(key)] = value.item()
        return out

    def summary(self) -> str:
        intervals = self.as_intervals()
        lines = [
            f"{self.method} — weak-IV-robust confidence set",
            "-" * 60,
            f"  level                : {self.level * 100:g}%",
            f"  grid                 : {len(self.beta_grid)} points on "
            f"[{self.beta_grid[0]:.3f}, {self.beta_grid[-1]:.3f}]",
        ]
        if self.is_empty:
            lines.append("  confidence set       : EMPTY  ← mis-specification?")
        elif len(intervals) == 1:
            lo, hi = intervals[0]
            lines.append(f"  confidence set       : [{lo:.4f}, {hi:.4f}]")
        else:
            pieces = " ∪ ".join(f"[{lo:.3f}, {hi:.3f}]" for lo, hi in intervals)
            lines.append(f"  confidence set       : {pieces}   (disconnected!)")
        if self.is_unbounded and self.pieces is None:
            lines.append(
                "  NOTE                 : CI touches grid boundary — may be unbounded."
            )
        return "\n".join(lines)


def _grab(v: Any, data: Any, cols: bool = False) -> np.ndarray:
    if isinstance(v, str):
        return np.asarray(data[v].values.astype(float))
    if cols and isinstance(v, list) and all(isinstance(x, str) for x in v):
        return np.asarray(data[v].values.astype(float))
    return np.asarray(v, dtype=float)


def _refuse_missing(entry: str, **blocks: Any) -> None:
    """The complete-case step shared by the array-style weak-IV helpers:
    refuse, by name, any input with a missing or infinite value.

    These functions take arrays that are aligned by position (with each
    other and with ``cluster``), so rows cannot be dropped here without
    the caller knowing; left in, one NaN turns every statistic into NaN --
    reported as an empty confidence set, NaN endpoints, or ``pvalue = 0``.
    """
    bad = {}
    for name, block in blocks.items():
        if block is None:
            continue
        arr = np.asarray(block, dtype=float)
        if arr.size == 0:
            continue
        rows = ~np.isfinite(arr.reshape(arr.shape[0], -1)).all(axis=1)
        if rows.any():
            bad[name] = int(rows.sum())
    if bad:
        detail = ", ".join(f"{name} ({count} row(s))" for name, count in bad.items())
        raise MethodIncompatibility(
            f"{entry}: missing or non-finite values in {detail}.",
            recovery_hint="Drop the incomplete rows from every input first, "
            "e.g. data.dropna(subset=[...]).",
            diagnostics={"n_incomplete_rows": bad},
        )


def _check_level(level: Any, name: str = "level") -> float:
    """A confidence level strictly inside (0, 1); ``level=95`` used to give
    a NaN critical value and an empty set."""
    try:
        value = float(level)
    except (TypeError, ValueError):
        value = float("nan")
    if not 0.0 < value < 1.0:
        raise MethodIncompatibility(
            f"{name} must be strictly between 0 and 1; got {level!r}.",
            recovery_hint=(
                f"Pass a proportion, e.g. {name}=0.05 for 95% confidence."
                if name == "alpha"
                else f"Pass a proportion, e.g. {name}=0.95."
            ),
        )
    return value


def _sorted_grid(beta_grid: Any) -> np.ndarray:
    """A user grid in increasing order: the endpoints are bisected between
    neighbouring grid points, which must be neighbours on the line."""
    grid = np.asarray(beta_grid, dtype=float).reshape(-1)
    if grid.size == 0 or not np.isfinite(grid).all():
        raise MethodIncompatibility(
            "beta_grid must be a non-empty array of finite values.",
            recovery_hint="Pass e.g. np.linspace(lo, hi, 401).",
        )
    if np.all(grid[1:] >= grid[:-1]):
        return grid
    return np.sort(grid)


def _residualize(M: np.ndarray, W: np.ndarray) -> np.ndarray:
    if W.size == 0 or W.shape[1] == 0:
        return M
    return np.asarray(M - W @ unit_lstsq(W, M))


def _check_instrument_rank(
    Zt: np.ndarray,
    instruments: Any,
    what: str = "the Anderson-Rubin / CLR statistics",
) -> None:
    """Refuse a rank-deficient instrument matrix instead of inverting it.

    Every weak-IV routine in this module forms ``(Z'Z)^-1`` — via
    ``np.linalg.solve`` or a Cholesky factor. When the (residualised)
    instruments are collinear that Gram matrix is singular, and what happens
    next is decided by the BLAS build rather than by the data: some LAPACK
    implementations raise ``LinAlgError: Singular matrix`` while others return
    a garbage inverse and the routine reports a confidence set computed from
    it. Neither is acceptable — one is an opaque crash, the other is a silently
    wrong answer — so detect the condition here and say what to do about it.
    """
    if Zt.size == 0 or Zt.shape[1] == 0:
        return
    tall = TallGram.of(Zt)
    if tall is not None and tall.length.min() > 1e-6 * tall.length.max():
        # Full rank certified from the cross-product (large designs). The
        # certificate looks at unit-length columns, so a column that is the
        # rounding residue of partialling out is caught by its length.
        return
    rank = int(_matrix_rank(Zt))
    k = int(Zt.shape[1])
    if rank >= k:
        return
    if isinstance(instruments, list) and all(isinstance(c, str) for c in instruments):
        names = list(instruments)
    elif isinstance(instruments, str):
        names = [instruments]
    else:
        names = [f"z{i}" for i in range(k)]
    raise IdentificationFailure(
        f"the instrument matrix is rank deficient: {k} instruments "
        f"({', '.join(names)}) span only {rank} dimension(s) after "
        "partialling out the exogenous regressors, so Z'Z is singular and "
        f"{what} are not defined.",
        recovery_hint=(
            "Drop the redundant instrument(s) — one is an exact linear "
            "combination of the others (or of the exogenous controls) — and "
            "re-run."
        ),
        diagnostics={"n_instruments": k, "rank": rank, "instruments": names},
    )


def _prep(
    y: Any, endog: Any, instruments: Any, exog: Any, data: Any, add_const: Any
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
    Y = _grab(y, data).reshape(-1)
    D = _grab(endog, data).reshape(-1)
    Z = _grab(instruments, data, cols=True)
    if Z.ndim == 1:
        Z = Z.reshape(-1, 1)
    n = len(Y)
    if exog is None:
        Wx = None
        W = np.ones((n, 1)) if add_const else np.empty((n, 0))
    else:
        Wx = _grab(exog, data, cols=True)
        if Wx.ndim == 1:
            Wx = Wx.reshape(-1, 1)
        W = np.column_stack([np.ones(n), Wx]) if add_const else Wx
    _refuse_missing("weak-IV confidence set", y=Y, endog=D, instruments=Z, exog=Wx)
    Yt = _residualize(Y.reshape(-1, 1), W).ravel()
    Dt = _residualize(D.reshape(-1, 1), W).ravel()
    Zt = _residualize(Z, W)
    _check_instrument_rank(Zt, instruments)
    return Yt, Dt, Zt, W.shape[1], n


def _default_grid(
    Yt: np.ndarray, Dt: np.ndarray, Zt: np.ndarray, n_points: int
) -> np.ndarray:
    """β grid centered on 2SLS ± 10 × conservative SE."""
    PZ = Zt @ np.linalg.solve(Zt.T @ Zt, Zt.T)
    D_hat = PZ @ Dt
    denom = float(D_hat @ Dt)
    tiny = float(np.finfo(float).tiny)
    if not abs(denom) > 1e-14 * float(Dt @ Dt):
        # instruments totally irrelevant — center grid on 0 with broad span
        se = np.std(Yt) / max(float(np.std(Dt)), tiny)
        return np.linspace(-10 * se, 10 * se, n_points)
    b2sls = float(D_hat @ Yt) / denom
    se = np.std(Yt - b2sls * Dt) / max(float(np.std(D_hat)), tiny) / np.sqrt(len(Yt))
    return np.linspace(b2sls - 10 * se, b2sls + 10 * se, n_points)


# ═══════════════════════════════════════════════════════════════════════
#  AR confidence set
# ═══════════════════════════════════════════════════════════════════════


def anderson_rubin_ci(
    y: Union[np.ndarray, pd.Series, str],
    endog: Union[np.ndarray, pd.Series, str],
    instruments: Union[np.ndarray, pd.DataFrame, List[str]],
    exog: Optional[Union[np.ndarray, pd.DataFrame, List[str]]] = None,
    data: Optional[pd.DataFrame] = None,
    level: float = 0.95,
    n_grid: int = 401,
    beta_grid: Optional[np.ndarray] = None,
    add_const: bool = True,
    cluster: Optional[Union[str, np.ndarray, pd.Series]] = None,
) -> WeakIVConfidenceSet:
    """
    Anderson-Rubin (1949) confidence set by grid inversion.

    For each candidate β₀, compute the AR F-statistic

        AR(β₀) = (u₀' P_Z u₀ / k) / (u₀' M_Z u₀ / (n - k - kW))
        u₀ = y - β₀ · d  (partialled out of exogenous controls)

    and include β₀ in the CI whenever ``AR(β₀) ≤ F_{k, n-k-kW}^{1-α}``.

    Valid under any instrument strength. Under weak identification the
    set can be disconnected or unbounded — we flag both.

    With ``cluster`` (a column of ``data`` or an array) the statistic is the
    cluster-robust Wald form ``ivreg2`` / ``ivreghdfe`` report: the Wald test
    of the instruments in the regression of ``y - b0 d`` on them, CR0 meat,
    scaled to an F by ``(n - kW - k) / (n - 1) * (G - 1) / G`` and referred
    to ``F(k, G - 1)``. (For absorbed fixed effects use
    :func:`sp.anderson_rubin_test` with ``absorb=``.)
    """
    level = _check_level(level)
    Yt, Dt, Zt, kW, n = _prep(y, endog, instruments, exog, data, add_const)
    k = Zt.shape[1]
    dfd = max(n - kW - k, 1)
    cl_codes = None
    if cluster is not None:
        cl = data[cluster] if isinstance(cluster, str) else pd.Series(cluster)
        if len(cl) != n or pd.isna(cl).any():
            raise MethodIncompatibility(
                "cluster must be row-aligned with the data and have no "
                "missing values.",
                recovery_hint="Drop rows with a missing cluster id first.",
            )
        cl_codes = pd.factorize(np.asarray(cl))[0]
        G = int(cl_codes.max()) + 1
        if G < 2:
            raise MethodIncompatibility("cluster needs at least two clusters.")
        if G - 1 < k:
            # the cluster score sums add up to zero (Z'e = 0), so the meat
            # has rank at most G - 1 and cannot be inverted for k instruments
            raise DataInsufficient(
                f"the cluster-robust Anderson-Rubin statistic for {k} "
                f"instruments needs at least {k + 1} clusters; found {G}.",
                recovery_hint="Cluster at a finer level, use fewer "
                "instruments, or drop cluster=.",
                diagnostics={"n_clusters": G, "n_instruments": k},
            )
        crit = stats.f.ppf(level, k, G - 1)
        scale = (n - kW - k) / (n - 1) * (G - 1) / G
        ZtZ_inv = np.linalg.inv(Zt.T @ Zt)
    else:
        crit = stats.f.ppf(level, k, dfd)

    whole_line = beta_grid is None
    if beta_grid is not None:
        beta_grid = _sorted_grid(beta_grid)
    if beta_grid is None:
        beta_grid = _default_grid(Yt, Dt, Zt, n_grid)
        if cluster is not None:
            # clustered sets are wider than the homoskedastic SE suggests
            mid = 0.5 * (beta_grid[0] + beta_grid[-1])
            beta_grid = mid + 4.0 * (beta_grid - mid)

    def _ar_cluster(b0: float) -> float:
        u0 = Yt - b0 * Dt
        pi = ZtZ_inv @ (Zt.T @ u0)
        e = u0 - Zt @ pi
        sc = np.zeros((G, k))
        np.add.at(sc, cl_codes, Zt * e[:, None])
        V = ZtZ_inv @ (sc.T @ sc) @ ZtZ_inv
        try:
            wald = float(pi @ np.linalg.solve(V, pi))
        except np.linalg.LinAlgError:  # pragma: no cover - degenerate
            return float("inf")
        return float(wald / k * scale)

    def _ar_stat(b0: float) -> float:
        if cl_codes is not None:
            return _ar_cluster(b0)
        u0 = Yt - b0 * Dt
        pi, *_ = _lstsq(Zt, u0, rcond=None)
        u_hat = Zt @ pi
        rss_full = float((u0 - u_hat) @ (u0 - u_hat))
        rss_red = float(u0 @ u0)
        if rss_full <= 0:  # pragma: no cover - degenerate
            return float("inf")
        return float(((rss_red - rss_full) / k) / (rss_full / dfd))

    stats_arr = np.array([_ar_stat(b0) for b0 in beta_grid], dtype=float)
    in_set = stats_arr <= crit

    return _build_set(
        "Anderson-Rubin (AR)",
        level,
        beta_grid,
        stats_arr,
        np.full_like(stats_arr, crit),
        in_set,
        extra={
            "df_num": k,
            "df_denom": (G - 1) if cl_codes is not None else dfd,
            "vcov": "cluster" if cl_codes is not None else "homoskedastic",
        },
        excess=lambda b0: _ar_stat(b0) - crit,
        whole_line=whole_line,
    )


# ═══════════════════════════════════════════════════════════════════════
#  CLR (Moreira 2003) confidence set by grid inversion
# ═══════════════════════════════════════════════════════════════════════


def conditional_lr_ci(
    y: Union[np.ndarray, pd.Series, str],
    endog: Union[np.ndarray, pd.Series, str],
    instruments: Union[np.ndarray, pd.DataFrame, List[str]],
    exog: Optional[Union[np.ndarray, pd.DataFrame, List[str]]] = None,
    data: Optional[pd.DataFrame] = None,
    level: float = 0.95,
    n_grid: int = 201,
    beta_grid: Optional[np.ndarray] = None,
    n_sim: int = 5000,
    add_const: bool = True,
    random_state: Optional[int] = None,
    method: str = "exact",
) -> WeakIVConfidenceSet:
    """
    Moreira (2003) CLR confidence set by grid inversion.

    At each candidate β₀, compute the CLR statistic and its conditional
    critical value given ``T'T``; include β₀ iff ``CLR(β₀) ≤ c(T'T, 1-α)``.

    ``method='exact'`` (default) evaluates the conditional null distribution
    by one-dimensional numerical integration -- the closed form R
    ``ivmodel::CLR`` and Stata ``weakiv`` use -- so the set is
    deterministic. ``method='simulate'`` draws ``n_sim`` normals instead
    (the pre-1.29 behaviour); under weak identification its endpoints
    move by several percent between seeds at the default ``n_sim``.

    Uniformly most powerful invariant under normal errors with a single
    endogenous regressor. Tight under strong ID, wide under weak ID.
    """
    if method not in ("exact", "simulate"):
        raise MethodIncompatibility(
            f"method must be 'exact' or 'simulate'; got {method!r}"
        )
    level = _check_level(level)
    Yt, Dt, Zt, kW, n = _prep(y, endog, instruments, exog, data, add_const)
    return _clr_set(
        Yt,
        Dt,
        Zt,
        kW,
        n,
        level=level,
        n_grid=n_grid,
        beta_grid=beta_grid,
        n_sim=n_sim,
        random_state=random_state,
        method=method,
    )


def _clr_set(
    Yt: np.ndarray,
    Dt: np.ndarray,
    Zt: np.ndarray,
    kW: int,
    n: int,
    *,
    level: float,
    n_grid: int,
    beta_grid: Optional[np.ndarray],
    n_sim: int,
    random_state: Optional[int],
    method: str,
) -> WeakIVConfidenceSet:
    """CLR set from variables already net of the ``kW`` exogenous
    regressors (``kW`` counts absorbed fixed effects too)."""
    k = Zt.shape[1]
    # Orthonormalise instruments
    L = np.linalg.cholesky(Zt.T @ Zt)
    # Zs = Zt L'^-1 so that Zs'Zs = L^-1 (L L') L'^-1 = I. Through 1.28.0
    # this solved against L' instead of L, giving Zs = Zt L^-1 -- not
    # orthonormal once k >= 2 -- which mis-scaled every S / T statistic.
    Zs = np.linalg.solve(L, Zt.T).T

    whole_line = beta_grid is None
    if beta_grid is None:
        beta_grid = _default_grid(Yt, Dt, Zt, n_grid)
    else:
        beta_grid = _sorted_grid(beta_grid)

    df_r = max(n - kW - k, 1)

    def _clr_stat(b0: float) -> Tuple[float, np.ndarray]:
        """CLR statistic at b0 and the vector T (Moreira 2003 notation)."""
        ustar = Yt - b0 * Dt
        # Sigma = YD' M_Z YD / df, avoiding n×n M_Z via YD'YD - (Zs'YD)'(Zs'YD)
        YD = np.column_stack([ustar, Dt])
        ZsYD = Zs.T @ YD  # (k, 2)
        Sigma = (YD.T @ YD - ZsYD.T @ ZsYD) / df_r
        suu = float(Sigma[0, 0])
        svv = float(Sigma[1, 1])
        suv = float(Sigma[0, 1])
        if suu <= 0 or svv <= 0:  # pragma: no cover - degenerate
            return float("nan"), np.zeros(k)
        S = Zs.T @ ustar / np.sqrt(suu)
        d_perp = Dt - (suv / suu) * ustar
        sperp = max(svv - suv**2 / suu, 1e-12 * svv)
        T = Zs.T @ d_perp / np.sqrt(sperp)
        ar = float(S @ S)
        qt = float(T @ T)
        lm = float((S @ T) ** 2 / max(qt, 1e-12))
        clr = 0.5 * (
            ar - qt + np.sqrt(max((ar + qt) ** 2 - 4 * (ar * qt - lm * qt), 0.0))
        )
        return clr, T

    if method == "exact":

        def _clr_pair(b0: float) -> Tuple[float, float]:
            clr, T = _clr_stat(b0)
            if not np.isfinite(clr):  # pragma: no cover - degenerate
                return 0.0, float("inf")
            return clr, _clr_conditional_critical_value(float(T @ T), k, level)

        def _clr_excess(b0: float) -> float:
            # Sign-equivalent to CLR - c(qt) without inverting for c:
            # negative inside the set, positive outside.
            clr, T = _clr_stat(b0)
            return (1.0 - level) - _clr_conditional_pvalue(clr, float(T @ T), k)

    else:
        rng = np.random.default_rng(random_state)
        # Pre-sample a k × m normal matrix once and reuse for each β₀
        S_sim_base = rng.standard_normal((int(n_sim), k))

        def _clr_pair(b0: float) -> Tuple[float, float]:
            clr, T = _clr_stat(b0)
            if not np.isfinite(clr):  # pragma: no cover - degenerate
                return 0.0, float("inf")
            qt = float(T @ T)
            # Simulate S ~ N(0, I_k) independent of T (under H0);
            # LM_sim = s1^2 with s1 the coordinate along T.
            T_dir = T / max(np.linalg.norm(T), 1e-12)
            s1 = S_sim_base @ T_dir
            ar_sim = np.sum(S_sim_base**2, axis=1)
            lm_sim = s1**2
            clr_sim = 0.5 * (
                ar_sim
                - qt
                + np.sqrt(
                    np.maximum(
                        (ar_sim + qt) ** 2 - 4 * (ar_sim * qt - lm_sim * qt), 0.0
                    )
                )
            )
            return clr, float(np.quantile(clr_sim, level))

        def _clr_excess(b0: float) -> float:
            s_, c_ = _clr_pair(b0)
            return s_ - c_

    stat_arr = np.empty(len(beta_grid))
    crit_arr = np.empty(len(beta_grid))
    for i, b0 in enumerate(beta_grid):
        stat_arr[i], crit_arr[i] = _clr_pair(b0)

    in_set = stat_arr <= crit_arr

    return _build_set(
        "Moreira CLR",
        level,
        beta_grid,
        stat_arr,
        crit_arr,
        in_set,
        extra={"n_sim": n_sim if method == "simulate" else 0, "method": method},
        excess=_clr_excess,
        whole_line=whole_line,
    )


# ═══════════════════════════════════════════════════════════════════════
#  Kleibergen K test CI
# ═══════════════════════════════════════════════════════════════════════


def k_test_ci(
    y: Union[np.ndarray, pd.Series, str],
    endog: Union[np.ndarray, pd.Series, str],
    instruments: Union[np.ndarray, pd.DataFrame, List[str]],
    exog: Optional[Union[np.ndarray, pd.DataFrame, List[str]]] = None,
    data: Optional[pd.DataFrame] = None,
    level: float = 0.95,
    n_grid: int = 401,
    beta_grid: Optional[np.ndarray] = None,
    add_const: bool = True,
) -> WeakIVConfidenceSet:
    """
    Kleibergen (2002) K-test confidence set by grid inversion.

    The K-statistic projects the AR score onto the (estimated) score
    direction of β, giving a 1-df χ²-valued pivot even under weak ID.

        K(β₀)  =  n · (score_β|β₀)² / var
               ≈  (S'T)² / (T'T)

    where S and T are the AR score and "T-statistic" from Moreira (2003).
    Faster than CLR but slightly less powerful; still weak-IV-robust.
    """
    level = _check_level(level)
    Yt, Dt, Zt, kW, n = _prep(y, endog, instruments, exog, data, add_const)
    return _k_set(Yt, Dt, Zt, kW, n, level=level, n_grid=n_grid, beta_grid=beta_grid)


def _k_set(
    Yt: np.ndarray,
    Dt: np.ndarray,
    Zt: np.ndarray,
    kW: int,
    n: int,
    *,
    level: float,
    n_grid: int,
    beta_grid: Optional[np.ndarray],
) -> WeakIVConfidenceSet:
    """K set from variables already net of the ``kW`` exogenous regressors
    (``kW`` counts absorbed fixed effects too)."""
    k = Zt.shape[1]
    L = np.linalg.cholesky(Zt.T @ Zt)
    # Zs = Zt L'^-1 so that Zs'Zs = L^-1 (L L') L'^-1 = I. Through 1.28.0
    # this solved against L' instead of L, giving Zs = Zt L^-1 -- not
    # orthonormal once k >= 2 -- which mis-scaled every S / T statistic.
    Zs = np.linalg.solve(L, Zt.T).T

    whole_line = beta_grid is None
    if beta_grid is None:
        beta_grid = _default_grid(Yt, Dt, Zt, n_grid)
    else:
        beta_grid = _sorted_grid(beta_grid)

    crit = stats.chi2.ppf(level, df=1)

    stat_arr = np.empty(len(beta_grid))
    df_r = max(n - kW - k, 1)

    def _k_stat(b0: float) -> float:
        ustar = Yt - b0 * Dt
        YD = np.column_stack([ustar, Dt])
        ZsYD = Zs.T @ YD
        Sigma = (YD.T @ YD - ZsYD.T @ ZsYD) / df_r
        suu = float(Sigma[0, 0])
        svv = float(Sigma[1, 1])
        suv = float(Sigma[0, 1])
        if suu <= 0 or svv <= 0:  # pragma: no cover - degenerate
            return 0.0
        S = Zs.T @ ustar / np.sqrt(suu)
        if k == 1:
            # (S T)^2 / T^2 = S^2: T cancels. Computed as a ratio it is 0/0
            # where T = 0, and a guarded 0 there reads as "accepted".
            return float(S @ S)
        d_perp = Dt - (suv / suu) * ustar
        sperp = max(svv - suv**2 / suu, 1e-12 * svv)
        T = Zs.T @ d_perp / np.sqrt(sperp)
        qt = float(T @ T)
        return float((S @ T) ** 2 / max(qt, 1e-12))

    for i, b0 in enumerate(beta_grid):
        stat_arr[i] = _k_stat(b0)

    crit_arr = np.full_like(stat_arr, crit)
    in_set = stat_arr <= crit
    return _build_set(
        "Kleibergen K",
        level,
        beta_grid,
        stat_arr,
        crit_arr,
        in_set,
        extra={"df": 1},
        excess=lambda b0: _k_stat(b0) - crit,
        whole_line=whole_line,
        probes=_k_piece_midpoints(Yt, Dt, Zs, beta_grid, crit, df_r),
    )


def _k_piece_midpoints(
    Yt: np.ndarray,
    Dt: np.ndarray,
    Zs: np.ndarray,
    beta_grid: np.ndarray,
    crit: float,
    df_r: int,
) -> np.ndarray:
    """One point inside every region where ``K - crit`` keeps its sign.

    With ``a = Zs'y`` and ``g = Zs'd`` (``Zs`` orthonormal) and the reduced-
    form covariance ``W`` of ``(y, d)``, ``K(b) = (s't)^2 / (q t't)`` where
    ``s = a - b g``, ``q = W_yy - 2 b W_yd + b^2 W_dd`` and
    ``t = g (W_yy - b W_yd) + a (b W_dd - W_yd)``. So ``K = crit`` is a
    quartic equation in ``b`` and the set has at most three pieces. The
    points returned lie between consecutive real roots; they keep a narrow
    piece, or a narrow gap, from falling between two grid points. With one
    instrument ``t`` cancels and the equation is the quadratic ``s^2 = crit q``.
    """
    centre = 0.5 * float(beta_grid[0] + beta_grid[-1])
    half = 0.5 * float(beta_grid[-1] - beta_grid[0])
    if not half > 0:
        return np.empty(0)
    YD = np.column_stack([Yt - centre * Dt, half * Dt])  # b = centre + half x
    proj = Zs.T @ YD
    a, g = proj[:, 0], proj[:, 1]
    W = (YD.T @ YD - proj.T @ proj) / df_r
    q = np.array([W[0, 0], -2.0 * W[0, 1], W[1, 1]])
    if a.size == 1:
        s = np.array([a[0], -g[0]])
        poly = np.convolve(s, s) - crit * q
    else:
        t0, t1 = g * W[0, 0] - a * W[0, 1], a * W[1, 1] - g * W[0, 1]
        st = np.array([a @ t0, a @ t1 - g @ t0, -(g @ t1)])
        tt = np.array([t0 @ t0, 2.0 * (t0 @ t1), t1 @ t1])
        poly = np.convolve(st, st) - crit * np.convolve(q, tt)
    if not np.isfinite(poly).all():  # pragma: no cover - degenerate
        return np.empty(0)
    roots = np.roots(poly[::-1])
    real = np.sort(roots.real[np.abs(roots.imag) <= 1e-9 * (1.0 + np.abs(roots))])
    return np.asarray(centre + half * 0.5 * (real[1:] + real[:-1]))


# ═══════════════════════════════════════════════════════════════════════
#  Shared result builder
# ═══════════════════════════════════════════════════════════════════════


def _bisect_boundary(excess: Any, outside: float, inside: float) -> float:
    """Locate the sign change of ``excess`` between an out- and an in-point.

    Plain bisection rather than Brent: ``excess`` is cheap here but not
    guaranteed smooth (the CLR critical value is simulated), and bisection
    only needs the sign, which the simulation reproduces stably because the
    normal draws are fixed across beta.
    """
    f_out = float(excess(outside))
    f_in = float(excess(inside))
    if not (np.isfinite(f_out) and np.isfinite(f_in)) or f_out <= 0 or f_in > 0:
        # No usable bracket (the grid point next door is also inside, or the
        # statistic is degenerate). Keep the grid endpoint rather than
        # inventing one.
        return inside
    a, b = (outside, inside) if outside < inside else (inside, outside)
    step = b - a
    for _ in range(200):
        mid = 0.5 * (a + b)
        if excess(mid) <= 0:
            if outside < inside:
                a_new, b_new = a, mid
            else:
                a_new, b_new = mid, b
        else:
            if outside < inside:
                a_new, b_new = mid, b
            else:
                a_new, b_new = a, mid
        if b_new - a_new <= 1e-14 * max(step, abs(mid)):
            a, b = a_new, b_new
            break
        a, b = a_new, b_new
    return float(0.5 * (a + b))


def _whole_line_pieces(
    beta_grid: np.ndarray,
    in_set: np.ndarray,
    excess: Any,
    probes: Optional[np.ndarray],
) -> List[Tuple[float, float]]:
    """The maximal intervals of ``{b : excess(b) <= 0}`` on the real line."""
    grid = np.asarray(beta_grid, dtype=float)
    centre, half = 0.5 * (grid[0] + grid[-1]), 0.5 * (grid[-1] - grid[0])
    reach = np.geomspace(1.0, 1e6, 121)[1:] * half
    more = np.concatenate([centre - reach, centre + reach])
    if probes is not None:
        more = np.concatenate([more, np.asarray(probes, dtype=float)])
    more = np.setdiff1d(more, grid)
    points = np.concatenate([grid, more])
    inside = np.concatenate(
        [np.asarray(in_set, dtype=bool), [bool(excess(float(b)) <= 0) for b in more]]
    )
    order = np.argsort(points)
    points, inside = points[order], inside[order]
    # first and last accepted point of every run
    change = np.diff(np.concatenate([[False], inside, [False]]).astype(int))
    pieces = []
    for i, j in zip(np.flatnonzero(change == 1), np.flatnonzero(change == -1) - 1):
        lo = hi = np.inf
        if i > 0:
            lo = _bisect_boundary(excess, float(points[i - 1]), float(points[i]))
        if j < len(points) - 1:
            hi = _bisect_boundary(excess, float(points[j + 1]), float(points[j]))
        pieces.append((-np.inf if i == 0 else lo, hi))
    return pieces


def _build_set(
    method: Any,
    level: Any,
    beta_grid: Any,
    stat_arr: Any,
    crit_arr: Any,
    in_set: Any,
    extra: dict,
    excess: Any = None,
    whole_line: bool = False,
    probes: Optional[np.ndarray] = None,
) -> WeakIVConfidenceSet:
    """Assemble the result, refining the two endpoints off the grid.

    ``excess(beta)`` returns ``statistic(beta) - critical_value(beta)``,
    which is negative inside the set and positive outside it. The reported
    endpoints used to be the extreme *grid points* still inside the set,
    which biases the interval inward by up to one grid step -- on the
    default 320-point grid that is a relative error of ~8e-3 on the AR set
    and ~2e-2 on the CLR set, against ivmodel's root-found endpoints. The
    grid still decides the *shape* of the set (emptiness, disconnection,
    unboundedness); only the two boundaries are bisected.

    ``excess=None`` keeps the old grid-point behaviour, for callers that
    cannot cheaply re-evaluate the statistic at an arbitrary beta.

    ``whole_line=True`` (the default grid) looks past the two ends of the
    grid. The grid spans ten standard errors on each side of 2SLS, and a
    K set or a weak-instrument set can be wider: through 1.65.1 the reported
    endpoint was then the end of the grid, a number with no meaning. The
    search goes on geometrically to a million half-widths; a side still
    accepted there is reported as infinite. ``probes`` are further points to
    evaluate, where the caller knows that the set may have a narrow piece.
    """
    if whole_line and excess is not None and len(beta_grid) > 1:
        pieces = _whole_line_pieces(beta_grid, in_set, excess, probes)
        return WeakIVConfidenceSet(
            method=method,
            level=level,
            beta_grid=np.asarray(beta_grid, dtype=float),
            statistic=stat_arr.astype(float),
            critical_value=crit_arr.astype(float),
            in_set=in_set.astype(bool),
            lower=pieces[0][0] if pieces else np.nan,
            upper=pieces[-1][1] if pieces else np.nan,
            is_empty=not pieces,
            is_connected=len(pieces) == 1,
            is_unbounded=bool(
                pieces and (np.isinf(pieces[0][0]) or np.isinf(pieces[-1][1]))
            ),
            extra=extra,
            pieces=pieces,
        )
    if not in_set.any():
        lo = hi = np.nan
        is_empty = True
    else:
        lo = float(beta_grid[in_set].min())
        hi = float(beta_grid[in_set].max())
        is_empty = False
        if excess is not None:
            idx0 = int(np.where(in_set)[0].min())
            idx1 = int(np.where(in_set)[0].max())
            if idx0 > 0:
                lo = _bisect_boundary(excess, float(beta_grid[idx0 - 1]), lo)
            if idx1 < len(beta_grid) - 1:
                hi = _bisect_boundary(excess, float(beta_grid[idx1 + 1]), hi)

    # Detect disconnection: the set {β : in_set[i]} should be a contiguous run
    idx = np.where(in_set)[0]
    is_connected = (not is_empty) and (len(idx) == idx.max() - idx.min() + 1)
    # Unbounded hint: first or last grid point is in the set
    is_unbounded = (not is_empty) and (bool(in_set[0]) or bool(in_set[-1]))

    return WeakIVConfidenceSet(
        method=method,
        level=level,
        beta_grid=np.asarray(beta_grid, dtype=float),
        statistic=stat_arr.astype(float),
        critical_value=crit_arr.astype(float),
        in_set=in_set.astype(bool),
        lower=lo,
        upper=hi,
        is_empty=is_empty,
        is_connected=is_connected,
        is_unbounded=is_unbounded,
        extra=extra,
    )


__all__ = [
    "anderson_rubin_ci",
    "conditional_lr_ci",
    "k_test_ci",
    "WeakIVConfidenceSet",
]
