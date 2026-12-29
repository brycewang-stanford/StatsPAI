"""
Level-1 residual covariance structures of ``sp.mixed``.

Within a lowest-level group the residual covariance is

    ``sigma2 * D Omega D``,

``Omega`` one of the structures of Stata ``mixed, residuals()`` and ``D`` a
diagonal of ``exp(z'gamma)`` when ``residual_covariates`` are given (one
otherwise).  Raw parameters are unconstrained; ``natural`` maps them to what
is reported.

=============  =========================================  ==================
kind           correlation / covariance                   reported
=============  =========================================  ==================
independent    none                                       variance
exchangeable   constant                                   variance, cov
ar1            ``rho ** |t - s|`` (integer times)         variance, rho
ar (order p)   Yule-Walker of ``phi_1 .. phi_p``          variance, phi
ma (order q)   ``sum theta_j theta_(j+k) / sum theta^2``  variance, theta
toeplitz (q)   free ``rho_k`` for each observed lag       variance, cov
exponential    ``rho ** |t - s|``, real times, rho in     variance, rho
               (0, 1)
banded (q)     free within the first ``q`` off-diagonals  var / cov per time
unstructured   free                                       var / cov per time
=============  =========================================  ==================

The variance is that of the error itself, not of the innovation, as in
Stata.  AR and MA coefficients are carried by partial autocorrelations
(``tanh`` of the raw parameter), so every value is stationary / invertible;
a full Toeplitz matrix is carried by its partial autocorrelations, which are
in one-to-one correspondence with positive-definite correlation sequences; a
banded matrix by its (banded) Cholesky factor.  A Toeplitz structure of
restricted order is carried by the correlations themselves, and values at
which the matrix is not positive definite are rejected by the criterion.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

from ..core._linalg import matrix_rank as _matrix_rank
from ..exceptions import MethodIncompatibility

__all__ = ["RESIDUAL_KINDS", "ResidualSpec", "residual_spec", "check_residual_options"]

RESIDUAL_KINDS = (
    "independent",
    "exchangeable",
    "ar1",
    "ar",
    "ma",
    "banded",
    "toeplitz",
    "exponential",
    "unstructured",
)
#: structures with one covariance per pair of time points
_MATRIX_KINDS = ("unstructured", "banded")
#: structures that read the time column, and whether it must be integer
_TIME_KINDS = {
    "ar1": True,
    "ar": True,
    "ma": True,
    "toeplitz": True,
    "exponential": False,
    "unstructured": False,
    "banded": False,
}
_ORDER_KINDS = ("ar", "ma", "banded", "toeplitz")


def check_residual_options(
    residuals: str, order: Optional[int], func: str = "sp.mixed"
) -> Tuple[str, Optional[int]]:
    """Validate ``residuals`` / ``residuals_order``; returns them normalised."""
    if residuals not in RESIDUAL_KINDS:
        raise MethodIncompatibility(
            f"{func}: residuals must be one of {list(RESIDUAL_KINDS)}, got "
            f"{residuals!r}",
            recovery_hint="Use one of the listed structures, e.g. "
            "residuals='ar', residuals_order=2.",
            diagnostics={"residuals": residuals},
        )
    if order is None:
        return residuals, (1 if residuals in ("ar", "ma") else None)
    if isinstance(order, bool) or int(order) != order:
        raise MethodIncompatibility(
            f"{func}: residuals_order must be an integer, got {order!r}.",
            recovery_hint="Pass e.g. residuals_order=2.",
        )
    order = int(order)
    if residuals == "ar1" and order == 1:
        return residuals, None
    if residuals not in _ORDER_KINDS:
        raise MethodIncompatibility(
            f"{func}: residuals_order applies to residuals in "
            f"{list(_ORDER_KINDS)}, not {residuals!r}.",
            recovery_hint="Drop residuals_order= or use residuals='ar' / 'ma'.",
        )
    low = 0 if residuals == "banded" else 1
    if order < low:
        raise MethodIncompatibility(
            f"{func}: residuals={residuals!r} needs residuals_order >= {low}, "
            f"got {order}.",
            recovery_hint="Use a larger order.",
        )
    return residuals, order


# ---------------------------------------------------------------------------
# Partial autocorrelations <-> coefficients / correlations
# ---------------------------------------------------------------------------


def _ar_from_pacf(pacf: np.ndarray) -> np.ndarray:
    """AR coefficients with these partial autocorrelations (Durbin-Levinson)."""
    phi: np.ndarray = np.zeros(0)
    for r in pacf:
        phi = np.append(phi - r * phi[::-1], r)
    return np.asarray(phi)


def _pacf_from_ar(phi: np.ndarray) -> np.ndarray:
    phi = np.asarray(phi, dtype=float).copy()
    out = np.zeros(phi.size)
    for k in range(phi.size - 1, -1, -1):
        r = phi[k]
        out[k] = r
        head = phi[:k]
        phi = (head + r * head[::-1]) / (1.0 - r * r) if abs(r) < 1 else head * np.nan
    return out


def _ar_acf(phi: np.ndarray, max_lag: int) -> np.ndarray:
    """Autocorrelations of an AR(p) at lags ``0 .. max_lag`` (Yule-Walker)."""
    p = phi.size
    A = np.eye(p)
    b = np.zeros(p)
    for k in range(1, p + 1):
        for j in range(1, p + 1):
            lag = abs(k - j)
            if lag == 0:
                b[k - 1] += phi[j - 1]
            else:
                A[k - 1, lag - 1] -= phi[j - 1]
    rho = np.ones(max(max_lag, p) + 1)
    rho[1 : p + 1] = np.linalg.solve(A, b)
    for k in range(p + 1, rho.size):
        rho[k] = phi @ rho[k - p : k][::-1]
    return np.asarray(rho[: max_lag + 1])


def _ma_acf(theta: np.ndarray, max_lag: int) -> np.ndarray:
    c = np.concatenate([[1.0], theta])
    rho = np.zeros(max_lag + 1)
    den = float(c @ c)
    for k in range(min(max_lag, theta.size) + 1):
        rho[k] = float(c[: c.size - k] @ c[k:]) / den
    return rho


def _acf_from_pacf(pacf: np.ndarray) -> np.ndarray:
    """Correlations at lags ``1 .. K`` with these partial autocorrelations."""
    rho: List[float] = []
    phi: np.ndarray = np.zeros(0)
    v = 1.0
    for r in pacf:
        prev = np.asarray(rho[::-1], dtype=float)
        rho.append(float(phi @ prev + r * v) if phi.size else float(r))
        phi = np.append(phi - r * phi[::-1], r)
        v *= 1.0 - r * r
    return np.asarray(rho)


def _pacf_from_acf(rho: np.ndarray) -> np.ndarray:
    out = np.zeros(rho.size)
    phi: np.ndarray = np.zeros(0)
    v = 1.0
    for k in range(rho.size):
        prev = np.asarray(rho[:k][::-1], dtype=float)
        r = (rho[k] - (phi @ prev if k else 0.0)) / v
        out[k] = r
        phi = np.append(phi - r * phi[::-1], r)
        v *= 1.0 - r * r
    return out


def _logit(s: float) -> float:
    return float(np.log(s / (1.0 - s)))


def _expit(x: float) -> float:
    return float(0.5 * (1.0 + np.tanh(0.5 * x)))


def _fmt_time(t: Any) -> str:
    try:
        tf = float(t)
        return str(int(tf)) if tf == int(tf) else str(tf)
    except (TypeError, ValueError):
        return str(t)


@dataclass
class ResidualSpec:
    """Level-1 residual covariance within the residual blocks."""

    kind: str  # one of RESIDUAL_KINDS
    block: np.ndarray  # (n,) residual block code per row (contiguous after sort)
    by_codes: np.ndarray  # (n,) by-level code per row (zeros without by)
    by_labels: List[Any]
    by_name: Optional[str]
    time: Optional[np.ndarray]  # (n,) time values, or positions (matrix kinds)
    time_values: Optional[np.ndarray]  # distinct times (matrix kinds)
    #: per pattern: (by level, positions tuple, row index matrix (nb, m))
    patterns: List[Tuple[int, Tuple[float, ...], np.ndarray]] = field(
        default_factory=list
    )
    max_block: Dict[int, int] = field(default_factory=dict)
    order: Optional[int] = None
    #: toeplitz: estimated lags per by level
    lags: Dict[int, np.ndarray] = field(default_factory=dict)
    #: toeplitz: by levels whose every lag up to the largest is estimated
    full_lags: Set[int] = field(default_factory=set)
    #: standardised scale covariates (n, r), their means and scales, names
    scale_Z: Optional[np.ndarray] = None
    scale_center: np.ndarray = field(default_factory=lambda: np.zeros(0))
    scale_sd: np.ndarray = field(default_factory=lambda: np.zeros(0))
    scale_names: List[str] = field(default_factory=list)

    @property
    def n_by(self) -> int:
        return len(self.by_labels)

    @property
    def T(self) -> int:
        return 0 if self.time_values is None else int(len(self.time_values))

    @property
    def n_scale(self) -> int:
        return len(self.scale_names)

    @property
    def trivial(self) -> bool:
        return self.kind == "independent" and self.n_by == 1 and self.n_scale == 0

    # -- matrix kinds: the free entries of the lower triangle ---------------
    def _tril(self) -> Tuple[np.ndarray, np.ndarray]:
        ii, jj = np.tril_indices(self.T)
        if self.kind == "banded":
            q = self.T - 1 if self.order is None else self.order
            keep = (ii - jj) <= q
            ii, jj = ii[keep], jj[keep]
        return ii, jj

    # -- raw parameter layout ------------------------------------------------
    def n_corr(self, lev: int) -> int:
        """Correlation parameters of one by level (scalar-variance kinds)."""
        if self.kind in ("exchangeable", "ar1", "exponential"):
            return 1
        if self.kind in ("ar", "ma"):
            return int(self.order or 1)
        if self.kind == "toeplitz":
            return int(self.lags[lev].size)
        return 0

    def n_par_level(self, lev: int) -> int:
        if self.kind in _MATRIX_KINDS:
            k = int(self._tril()[0].size)
            return k - 1 if lev == 0 else k
        # log sd ratio vs the reference level, then the correlations
        return (0 if lev == 0 else 1) + self.n_corr(lev)

    @property
    def n_par(self) -> int:
        levels = sum(self.n_par_level(lev) for lev in range(self.n_by))
        return int(levels) + self.n_scale

    def start(self) -> np.ndarray:
        return np.zeros(self.n_par)

    def _exch_lower(self, lev: int) -> float:
        m = self.max_block.get(lev, 2)
        return -1.0 / max(m - 1, 1)

    def level_pars(self, par: np.ndarray) -> List[np.ndarray]:
        out, k = [], 0
        for lev in range(self.n_by):
            n = self.n_par_level(lev)
            out.append(np.asarray(par[k : k + n]))
            k += n
        return out

    def scale_pars(self, par: np.ndarray) -> np.ndarray:
        """Raw coefficients of the standardised scale covariates."""
        return np.asarray(par[par.size - self.n_scale :])

    # -- correlation parameters ------------------------------------------------
    def corr_natural(self, lev: int, raw: np.ndarray) -> np.ndarray:
        """Reported correlation parameters from the raw ones."""
        if self.kind == "exchangeable":
            lo = self._exch_lower(lev)
            return np.array([lo + (1.0 - lo) / (1.0 + np.exp(-raw[0]))])
        if self.kind == "ar1":
            return np.array([np.tanh(raw[0])])
        if self.kind == "exponential":
            return np.array([_expit(raw[0])])
        if self.kind == "ar":
            return _ar_from_pacf(np.tanh(raw))
        if self.kind == "ma":
            return -_ar_from_pacf(np.tanh(raw))
        if self.kind == "toeplitz":
            r = np.tanh(raw)
            return _acf_from_pacf(r) if lev in self.full_lags else r
        return np.zeros(0)

    def corr_raw(self, lev: int, nat: np.ndarray) -> np.ndarray:
        """Inverse of :meth:`corr_natural`."""
        nat = np.asarray(nat, dtype=float)
        if self.kind == "exchangeable":
            lo = self._exch_lower(lev)
            return np.array([_logit((nat[0] - lo) / (1.0 - lo))])
        if self.kind == "ar1":
            return np.array([np.arctanh(nat[0])])
        if self.kind == "exponential":
            return np.array([_logit(nat[0])])
        if self.kind == "ar":
            return np.asarray(np.arctanh(_pacf_from_ar(nat)))
        if self.kind == "ma":
            return np.asarray(np.arctanh(_pacf_from_ar(-nat)))
        if self.kind == "toeplitz":
            r = _pacf_from_acf(nat) if lev in self.full_lags else nat
            return np.asarray(np.arctanh(r))
        return np.zeros(0)

    def corr_matrix(
        self, lev: int, nat: np.ndarray, m: int, times: Optional[np.ndarray]
    ) -> np.ndarray:
        """Correlation matrix of one block from the reported parameters."""
        if self.kind == "independent":
            return np.eye(m)
        if self.kind == "exchangeable":
            C = np.full((m, m), float(nat[0]))
            np.fill_diagonal(C, 1.0)
            return C
        t = np.asarray(times, dtype=float)
        lag = np.abs(t[:, None] - t[None, :])
        if self.kind in ("ar1", "exponential"):
            return np.asarray(float(nat[0]) ** lag)
        ilag = np.rint(lag).astype(np.intp)
        top = int(ilag.max()) if ilag.size else 0
        if self.kind == "ar":
            acf = _ar_acf(np.asarray(nat, dtype=float), top)
        elif self.kind == "ma":
            acf = _ma_acf(np.asarray(nat, dtype=float), top)
        else:  # toeplitz
            acf = np.zeros(top + 1)
            acf[0] = 1.0
            for k, r in zip(self.lags[lev], nat):
                if k <= top:
                    acf[int(k)] = r
        return np.asarray(acf[ilag])

    def _matrix_C(self, lev: int, pl: np.ndarray) -> np.ndarray:
        """Relative covariance over all time points (matrix kinds)."""
        T = self.T
        ii, jj = self._tril()
        L = np.zeros((T, T))
        L[ii, jj] = np.concatenate([[0.0], pl]) if lev == 0 else pl
        d = np.arange(T)
        L[d, d] = np.exp(L[d, d])
        return np.asarray(L @ L.T)

    def relative_matrix(
        self,
        lev: int,
        pl: np.ndarray,
        positions: Sequence[float],
        times: Optional[np.ndarray],
    ) -> np.ndarray:
        """Relative covariance ``Omega_b`` of one block (sigma2 factored out)."""
        if self.kind in _MATRIX_KINDS:
            idx = np.asarray(positions, dtype=np.intp)
            return np.asarray(self._matrix_C(lev, pl)[np.ix_(idx, idx)])
        scale = 1.0 if lev == 0 else float(np.exp(2.0 * pl[0]))
        nat = self.corr_natural(lev, pl[0 if lev == 0 else 1 :])
        return np.asarray(scale * self.corr_matrix(lev, nat, len(positions), times))

    # -- natural parameters ----------------------------------------------------
    def _corr_names(self, lev: int, tag: str) -> List[str]:
        if self.kind == "exchangeable":
            what = "corr" if self.n_scale else "cov"
            return [f"{what}(Residual{tag})"]
        if self.kind in ("ar1", "exponential"):
            return [f"rho(Residual{tag})"]
        if self.kind == "ar":
            return [f"phi{k + 1}(Residual{tag})" for k in range(self.n_corr(lev))]
        if self.kind == "ma":
            return [f"theta{k + 1}(Residual{tag})" for k in range(self.n_corr(lev))]
        if self.kind == "toeplitz":
            what = "corr" if self.n_scale else "cov"
            return [f"{what}{int(k)}(Residual{tag})" for k in self.lags[lev]]
        return []

    def _pairs(self) -> List[Tuple[int, int]]:
        ii, jj = self._tril()
        return [(int(i), int(j)) for i, j in zip(ii, jj) if i != j]

    def natural_names(self) -> List[str]:
        names: List[str] = []
        for lev in range(self.n_by):
            tag = (
                ""
                if self.by_name is None
                else f": {self.by_name}={self.by_labels[lev]}"
            )
            if self.kind in _MATRIX_KINDS:
                tv: Any = self.time_values if self.time_values is not None else []
                names.extend(f"var(e{_fmt_time(t)}{tag})" for t in tv)
                names.extend(
                    f"cov(e{_fmt_time(tv[j])},e{_fmt_time(tv[i])}{tag})"
                    for i, j in self._pairs()
                )
                continue
            names.append("lnsigma(_cons)" if self.n_scale else f"var(Residual{tag})")
            names.extend(self._corr_names(lev, tag))
        names.extend(f"lnsigma({z})" for z in self.scale_names)
        return names

    def natural(self, par: np.ndarray, sigma2: float) -> List[float]:
        out: List[float] = []
        gam = np.zeros(0)
        if self.n_scale:
            gam = self.scale_pars(par) / self.scale_sd
        for lev, pl in enumerate(self.level_pars(par)):
            if self.kind in _MATRIX_KINDS:
                C = sigma2 * self._matrix_C(lev, pl)
                out.extend(float(C[i, i]) for i in range(self.T))
                out.extend(float(C[i, j]) for i, j in self._pairs())
                continue
            var = sigma2 * (1.0 if lev == 0 else float(np.exp(2.0 * pl[0])))
            nat = self.corr_natural(lev, pl[0 if lev == 0 else 1 :])
            if self.n_scale:
                out.append(0.5 * float(np.log(var)) - float(gam @ self.scale_center))
                out.extend(float(v) for v in nat)
            else:
                out.append(float(var))
                mult = var if self.kind in ("exchangeable", "toeplitz") else 1.0
                out.extend(float(mult * v) for v in nat)
        out.extend(float(g) for g in gam)
        return out

    def n_natural_level(self, lev: int) -> int:
        if self.kind in _MATRIX_KINDS:
            return int(self._tril()[0].size)
        return 1 + self.n_corr(lev)


# ---------------------------------------------------------------------------
# Construction from data
# ---------------------------------------------------------------------------


def _time_column(
    df: pd.DataFrame, kind: str, time_col: Optional[str], func: str
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    if kind not in _TIME_KINDS:
        return None, None
    if time_col is None:
        raise MethodIncompatibility(
            f"{func}: residuals={kind!r} needs residuals_time=<time column> "
            "(Stata: residuals(..., t(varname))).",
            recovery_hint="Pass residuals_time='<column>'.",
        )
    tv = pd.to_numeric(df[time_col], errors="raise").to_numpy(dtype=float)
    if _TIME_KINDS[kind] and not np.allclose(tv, np.round(tv)):
        raise MethodIncompatibility(
            f"{func}: residuals={kind!r} needs integer time values in "
            f"{time_col!r} (Stata: t() must be integer).",
            recovery_hint="Use residuals='exponential' for real-valued times.",
        )
    if kind in _MATRIX_KINDS:
        values = np.unique(tv)
        return np.searchsorted(values, tv).astype(float), values
    return tv, None


def _scale_design(
    df: pd.DataFrame, cols: Sequence[str], func: str
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Standardised scale covariates, their means and standard deviations."""
    Z = df[list(cols)].to_numpy(dtype=float)
    center = Z.mean(axis=0)
    sd = Z.std(axis=0)
    flat = sd <= 1e-12 * np.maximum(np.abs(center), 1.0)
    Zs = (Z - center) / np.where(flat, 1.0, sd)
    if flat.any() or _matrix_rank(Zs) < Z.shape[1]:
        raise MethodIncompatibility(
            f"{func}: residual_covariates={list(cols)} are constant or "
            "collinear (the log standard deviation has its own constant).",
            recovery_hint="Drop constant or linearly dependent columns.",
        )
    return Zs, center, sd


def residual_spec(
    df: pd.DataFrame,
    block_codes: np.ndarray,
    kind: str,
    time_col: Optional[str],
    by_col: Optional[str],
    func: str = "sp.mixed",
    order: Optional[int] = None,
    covariates: Optional[Sequence[str]] = None,
) -> ResidualSpec:
    """Build a :class:`ResidualSpec`; rows of ``df`` must be sorted by block."""
    n = len(df)
    if by_col is not None:
        by_codes, by_labels = pd.factorize(df[by_col], sort=True)
        by_labels = list(by_labels)
    else:
        by_codes, by_labels = np.zeros(n, dtype=np.intp), [None]
    by_codes = np.asarray(by_codes, dtype=np.intp)
    cov = list(covariates or [])
    if cov and (by_col is not None or kind in _MATRIX_KINDS):
        raise MethodIncompatibility(
            f"{func}: residual_covariates= cannot be combined with "
            + (
                "residuals_by="
                if by_col is not None
                else f"residuals={kind!r}, which has one variance per time value"
            )
            + ".",
            recovery_hint="Enter group dummies among residual_covariates instead.",
        )
    time, time_values = _time_column(df, kind, time_col, func)
    if kind == "banded" and time_values is not None and order is not None:
        if order > len(time_values) - 1:
            raise MethodIncompatibility(
                f"{func}: residuals='banded' with {len(time_values)} time values "
                f"takes residuals_order <= {len(time_values) - 1}, got {order}.",
                recovery_hint="Lower residuals_order, or drop it for all bands.",
            )
    # Independent residuals are uncorrelated: every row is its own block.
    blk = np.arange(n) if kind == "independent" else np.asarray(block_codes)
    starts = np.flatnonzero(np.r_[True, blk[1:] != blk[:-1]])
    if len(np.unique(blk)) != len(starts):
        raise MethodIncompatibility(
            f"{func}: residual blocks are not contiguous (internal)."
        )
    ends = np.r_[starts[1:], n]
    pats: Dict[Tuple[int, Tuple[float, ...]], List[np.ndarray]] = {}
    max_block: Dict[int, int] = {}
    if kind == "independent":
        # one pattern per by level; every row is a block of its own
        for lev in range(len(by_labels)):
            pats[(lev, (0,))] = [np.flatnonzero(by_codes == lev)[:, None]]
            max_block[lev] = 1
        starts = ends = np.zeros(0, dtype=np.intp)
    for s, e in zip(starts, ends):
        rows = np.arange(s, e)
        levs = np.unique(by_codes[rows])
        if levs.size != 1:
            raise MethodIncompatibility(
                f"{func}: residuals_by={by_col!r} must be constant within each "
                "lowest-level group for residuals other than 'independent'."
            )
        lev = int(levs[0])
        if time is not None:
            tt = time[rows]
            if len(np.unique(tt)) != tt.size:
                raise MethodIncompatibility(
                    f"{func}: repeated time values within a group in "
                    f"{time_col!r}; residuals={kind!r} needs distinct times."
                )
            rows = rows[np.argsort(tt, kind="stable")]
            key_pos: Tuple[float, ...] = (
                tuple(int(v) for v in time[rows])
                if kind in _MATRIX_KINDS
                else tuple(float(v) - float(time[rows][0]) for v in time[rows])
            )
        else:
            key_pos = tuple(range(e - s))
        max_block[lev] = max(max_block.get(lev, 0), e - s)
        pats.setdefault((lev, key_pos), []).append(rows)
    patterns = [
        (lev, pos, np.vstack(rs).astype(np.intp)) for (lev, pos), rs in pats.items()
    ]
    if kind == "exchangeable" and max(max_block.values()) < 2:
        raise MethodIncompatibility(
            f"{func}: residuals='exchangeable' needs groups with two or more rows."
        )
    spec = ResidualSpec(
        kind=kind,
        block=blk,
        by_codes=by_codes,
        by_labels=by_labels,
        by_name=by_col,
        time=time,
        time_values=time_values,
        patterns=patterns,
        max_block=max_block,
        order=order,
        scale_names=cov,
    )
    if cov:
        spec.scale_Z, spec.scale_center, spec.scale_sd = _scale_design(df, cov, func)
    if kind in ("ar", "ma", "toeplitz"):
        _check_lags(spec, func)
    return spec


def _check_lags(spec: ResidualSpec, func: str) -> None:
    """Record the observed lags; refuse orders the data cannot identify."""
    for lev in range(spec.n_by):
        seen: set = set()
        for lv, pos, _ in spec.patterns:
            if lv == lev:
                p = np.rint(np.asarray(pos)).astype(int)
                seen.update(np.unique(np.abs(p[:, None] - p[None, :])).tolist())
        lags = np.array(sorted(seen - {0}), dtype=int)
        top = int(lags.max()) if lags.size else 0
        order = spec.order if spec.order is not None else top
        if lags.size == 0 or order > top:
            raise MethodIncompatibility(
                f"{func}: residuals={spec.kind!r} of order {order} needs pairs of "
                f"observations {order} periods apart; the largest observed lag is "
                f"{top}.",
                recovery_hint="Lower residuals_order.",
                diagnostics={"order": order, "max_lag": top},
            )
        if spec.kind == "toeplitz":
            spec.lags[lev] = lags[lags <= order]
            if np.array_equal(spec.lags[lev], np.arange(1, top + 1)):
                spec.full_lags.add(lev)
