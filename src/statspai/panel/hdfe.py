"""
High-Dimensional Fixed Effects (HDFE) absorber.

Native Python/NumPy implementation of within-transformation (mean-sweep) for
regressions absorbing many high-cardinality fixed effects. Functionally
mirrors Stata's ``reghdfe`` (Correia 2017) and R's ``fixest::feols``
(Bergé 2018) core routine.

Algorithm
---------
The within-transformation on multiple FE groups ``G_1, ..., G_K`` is the
orthogonal projection onto the complement of the span of K group-indicator
matrices. When K = 1 this reduces to de-meaning; when K >= 2 no closed
form exists and alternating projections (method of alternating
projections, von Neumann 1933) are used:

    repeat:
        for k in 1..K:
            x <- x - mean_{G_k}(x)
    until ||dx|| < tol

This converges linearly. To get industrial speed we use the Irons-Tuck /
Aitken scalar acceleration (Δ²), which cuts iteration count by 3-10x for
the typical panel case. See Correia (2017) §2.3 for details.

Varying slopes
--------------
Besides ordinary FE dimensions, the absorber handles *varying-slope*
terms — Stata's ``absorb(i.g#c.x)`` / ``absorb(i.g##c.x)`` and fixest's
``g[[x]]`` / ``g[x]``. These absorb the columns ``x · 1[g = j]`` (one
slope per level of ``g``), optionally alongside the level dummies. The
corresponding projection residualizes ``x``-wise *within* each level
rather than de-meaning, and participates in the alternating projections
on the same footing as an ordinary FE. See :class:`SlopeSpec` and
``_hdfe_kernels.sweep_slope``.

Singleton detection
-------------------
Observations whose FE group has only one observation do not contribute to
within-variation and bias degrees-of-freedom. Iterative singleton pruning
(Correia 2015) removes them. We run a single-pass prune; subsequent rounds
only matter for K > 3 in pathological data.

Exported API
------------
``Absorber``: class that holds FE columns + weights, with ``demean`` /
``residualize`` methods.
``demean``: functional convenience wrapper.
``absorb_ols``: solve an OLS with absorbed FEs in one call (returns
coefs, SE, absorbed residuals, FE-adjusted R²).

References
----------
Correia, S. (2015). "Singletons, Cluster-Robust Standard Errors and
Fixed Effects." Working paper.
Correia, S. (2017). "Linear Models with High-Dimensional Fixed Effects."
Working paper. https://scorreia.com/research/hdfe.pdf
Bergé, L. (2018). "Efficient estimation of maximum likelihood models
with multiple fixed-effects: the R package FENmlm." CREA DP 13.
Gaure, S. (2013). "OLS with multiple high dimensional category variables."
Computational Statistics & Data Analysis, 66, 8-18.
Guimarães, P. and Portugal, P. (2010). "A simple feasible procedure to
fit models with high-dimensional fixed effects." Stata Journal, 10(4).
"""

from __future__ import annotations

import warnings
from typing import Any, List, NamedTuple, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .._input_validation import refuse_weights
from .._rust_backend import rust as _rust
from ..core._collinear import uncorrelated_basis
from ..core._linalg import lstsq as _lstsq
from ..core._projection import origin_shift
from ..exceptions import MethodIncompatibility

_VALID_SOLVERS = ("map", "lsmr", "lsqr")

# Relative tolerance below which a per-level slope normal equation counts as
# rank-deficient. Compared against that level's own uncentered second moment
# ``Σ w x²``, so it is scale-free in the units of ``x``.
_SLOPE_RANK_TOL = 1e-12


def _hdfe_kernels() -> Any:
    """Load Numba HDFE kernels on first HDFE use, not on package import."""
    from . import _hdfe_kernels as _kernels

    return _kernels


# ======================================================================
# Core demean kernel
# ======================================================================


def _factorize(fe: np.ndarray) -> Tuple[np.ndarray, int]:
    """Return integer codes in [0, G) and the group count G.

    Handles both numeric and object/string arrays. ``pd.factorize`` is
    used for speed and NaN-safety.
    """
    codes, uniq = pd.factorize(fe, sort=False, use_na_sentinel=True)
    if (codes < 0).any():
        raise ValueError(
            "HDFE: NaN values in fixed-effect column are not allowed."
        )  # pragma: no cover
    return codes.astype(np.int64), len(uniq)


def _factorize_multi(cols: Sequence[np.ndarray]) -> Tuple[np.ndarray, int]:
    """Factorize the *combination* of several label columns.

    Returns dense codes in ``[0, G)`` identifying each distinct observed
    tuple, plus ``G``.

    Implemented by combining integer codes in mixed radix rather than by
    joining string representations. String joining is not safe here: a
    separator that can appear in the data merges distinct groups, and
    ``pd.factorize`` truncates object strings at an embedded NUL byte, so
    even ``"\\0"`` — the usual "impossible" separator — silently collapses
    ``("0", "1")`` and ``("0", "2")`` into one group. Re-factorizing after
    every merge keeps the running code range at most ``n``, so the
    ``codes * G_k + c_k`` product cannot overflow int64.
    """
    codes, _ = _factorize(np.asarray(cols[0]))
    for c in cols[1:]:
        ck, Gk = _factorize(np.asarray(c))
        codes, _ = _factorize(codes * Gk + ck)
    G = int(codes.max()) + 1 if codes.size else 0
    return codes, G


def _group_mean_sweep(
    x: np.ndarray,
    codes: np.ndarray,
    counts: np.ndarray,
    weights: Optional[np.ndarray] = None,
    wsum: Optional[np.ndarray] = None,
) -> None:
    """In-place de-mean x by group codes. 2D x supported (column-wise).

    Delegates the per-column pass to the Numba-accelerated kernels in
    :mod:`_hdfe_kernels` when Numba is installed; otherwise falls back
    to a pure-NumPy ``bincount`` path. Weighted and unweighted variants
    share the same dispatch.
    """
    kernels = _hdfe_kernels()
    if x.ndim == 1:
        col = np.ascontiguousarray(x)
        if weights is None:
            kernels.sweep(col, codes, counts)
        else:
            kernels.sweep_weighted(col, weights, codes, wsum)
        if col is not x:
            x[:] = col
    else:
        if weights is None:
            for j in range(x.shape[1]):
                col = np.ascontiguousarray(x[:, j])
                kernels.sweep(col, codes, counts)
                x[:, j] = col
        else:
            for j in range(x.shape[1]):
                col = np.ascontiguousarray(x[:, j])
                kernels.sweep_weighted(col, weights, codes, wsum)
                x[:, j] = col


def _map_ap(
    x: np.ndarray,
    fe_codes: List[np.ndarray],
    counts_list: List[np.ndarray],
    weights: Optional[np.ndarray],
    wsum_list: Optional[List[np.ndarray]],
) -> None:
    """One full alternating-projection sweep over all FE dimensions (in place).

    Currently unused — :meth:`Absorber.demean` drives the AP loop through
    :func:`_group_mean_sweep_seq`. Note that this helper handles ordinary
    FE dimensions only; it does **not** apply varying-slope terms, so do
    not wire it back in without adding a ``slope_ops`` pass.
    """
    K = len(fe_codes)
    for k in range(K):
        _group_mean_sweep(
            x,
            fe_codes[k],
            counts_list[k],
            weights=weights,
            wsum=wsum_list[k] if wsum_list is not None else None,
        )


def _aitken_accelerate(x0: np.ndarray, x1: np.ndarray, x2: np.ndarray) -> np.ndarray:
    """Irons-Tuck / vector Aitken-like Δ² acceleration.

    Given three successive iterates x0, x1, x2 of a contraction map
    ``T``, return the accelerated value

        x_acc = x0 - α · (x1 - x0)

    where ``α = <dx1, d2> / <d2, d2>`` (the Minimum-Polynomial
    Extrapolation / Irons-Tuck scalar, Smith-Ford-Sidi 1987). This is
    numerically safer than element-wise Aitken (no per-element
    division blow-up) and equivalent in the limit. See Varadhan-Roland
    (2008) §3.

    Falls back to x2 if the denominator is near-zero (no acceleration
    signal).
    """
    dx1 = x1 - x0
    d2 = x2 - 2.0 * x1 + x0
    denom = float(d2 @ d2)
    if denom < 1e-30:
        return x2
    alpha = float(dx1 @ d2) / denom
    return np.asarray(x0 - alpha * dx1)


# ======================================================================
# Varying slopes
# ======================================================================


class SlopeSpec(NamedTuple):
    """A varying-slope absorbed term.

    Represents Stata's ``absorb(i.g#c.x)`` / ``absorb(i.g##c.x)`` and
    fixest's ``| g[[x]]`` / ``| g[x]``.

    Attributes
    ----------
    group : ndarray (n,)
        Raw group labels (numeric or object). Factorized internally.
    x : ndarray (n,)
        Continuous variable whose coefficient varies across levels of
        ``group``.
    with_intercept : bool
        False → absorb only the ``G`` slope columns ``x · 1[g = j]``
        (Stata ``#``, fixest ``[[x]]``). True → additionally absorb the
        ``G`` level intercepts ``1[g = j]`` (Stata ``##``, fixest
        ``[x]``).
    name : str
        Display name, used in diagnostics and warnings.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> g = np.repeat(np.arange(4), 25)
    >>> x = rng.normal(size=100)
    >>> spec = sp.SlopeSpec(group=g, x=x, with_intercept=False, name="i.g#c.x")
    >>> spec.with_intercept
    False
    >>> spec.name
    'i.g#c.x'
    """

    group: np.ndarray
    x: np.ndarray
    with_intercept: bool = False
    name: str = "slope"


class _SlopeOp(NamedTuple):
    """Pre-factorized, pre-conditioned slope projector (internal)."""

    codes: np.ndarray
    x: np.ndarray
    gsum: np.ndarray
    xsum: np.ndarray
    inv_denom: np.ndarray
    with_intercept: bool
    n_levels: int
    n_degenerate: int
    name: str


def _level_effects_absorbed(
    codes: np.ndarray, n_levels: int, fe_codes: Sequence[np.ndarray]
) -> bool:
    """Whether some fixed effect spans the intercepts of these levels.

    It does when every level of the effect lies within one level of
    ``codes``: the same factor (``a + a#c.x``) or a finer one.
    """
    for fe in fe_codes:
        n_fe = int(fe.max()) + 1
        pairs = np.unique(np.asarray(fe, dtype=np.int64) * n_levels + codes)
        if len(pairs) == np.count_nonzero(np.bincount(fe, minlength=n_fe)):
            return True
    return False


def _slope_stats(
    codes: np.ndarray,
    x: np.ndarray,
    n_levels: int,
    with_intercept: bool,
    weights: Optional[np.ndarray],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Per-level sufficient statistics for a varying-slope projection.

    Returns ``(gsum, xsum, inv_denom, n_degenerate)`` where ``gsum`` is
    ``Σ w`` (or the group count), ``xsum`` is ``Σ w·x``, and ``inv_denom``
    is the reciprocal of the normal-equation denominator with ``0.0``
    marking rank-deficient levels.

    The denominator is ``Σ w·x²`` for a slope-only term and the *centered*
    ``Σ w·x² − (Σ w·x)² / Σ w`` when level intercepts are also absorbed.
    A level is declared rank-deficient when that denominator collapses
    relative to the level's own uncentered second moment — which is
    exactly the single-observation and zero-within-level-variance cases.
    """
    w = np.ones_like(x) if weights is None else weights
    gsum = np.bincount(codes, weights=w, minlength=n_levels)
    xsum = np.bincount(codes, weights=w * x, minlength=n_levels)
    xxsum = np.bincount(codes, weights=w * x * x, minlength=n_levels)

    if with_intercept:
        with np.errstate(divide="ignore", invalid="ignore"):
            denom = xxsum - np.where(
                gsum > 0, xsum**2 / np.where(gsum > 0, gsum, 1.0), 0.0
            )
    else:
        denom = xxsum

    # Rank test relative to the level's own uncentered second moment: a level
    # with all-zero x (xxsum == 0) or with x collinear with the intercept
    # (denom ≈ 0) is degenerate. Never divides by ~0.
    ok = denom > _SLOPE_RANK_TOL * xxsum
    inv_denom = np.zeros(n_levels, dtype=np.float64)
    np.divide(1.0, denom, out=inv_denom, where=ok)
    n_degenerate = int((~ok).sum())
    return (
        np.ascontiguousarray(gsum, dtype=np.float64),
        np.ascontiguousarray(xsum, dtype=np.float64),
        inv_denom,
        n_degenerate,
    )


def _slope_sweep(
    col: np.ndarray,
    op: _SlopeOp,
    weights: Optional[np.ndarray],
) -> None:
    """Apply one varying-slope projection to ``col`` in place (1D)."""
    kernels = _hdfe_kernels()
    if weights is None:
        kernels.sweep_slope(
            col,
            op.x,
            op.codes,
            op.gsum,
            op.xsum,
            op.inv_denom,
            op.with_intercept,
        )
    else:
        kernels.sweep_slope_weighted(
            col,
            op.x,
            weights,
            op.codes,
            op.gsum,
            op.xsum,
            op.inv_denom,
            op.with_intercept,
        )


# ======================================================================
# Singleton pruning
# ======================================================================


def _detect_singletons(
    fe: np.ndarray,
    fe_codes_raw: List[np.ndarray],
) -> np.ndarray:
    """Iteratively drop singleton observations (groups of size 1).

    Each pass: mark obs whose code in any dimension appears only once; if
    any found, drop them and recount. Repeat until stable. Returns the
    keep mask (True = keep).

    Worst-case quadratic in number of passes but in practice converges in
    <= 3 passes even on nested panels (Correia 2015).
    """
    n = fe.shape[0]
    keep = np.ones(n, dtype=bool)
    K = len(fe_codes_raw)

    while True:
        dropped = False
        for k in range(K):
            codes_k = fe_codes_raw[k][keep]
            counts_k = np.bincount(codes_k)
            single_groups = np.where(counts_k == 1)[0]
            if single_groups.size == 0:
                continue
            single_mask_local = np.isin(codes_k, single_groups)
            if single_mask_local.any():
                # Map back to global indices
                global_idx = np.where(keep)[0]
                keep[global_idx[single_mask_local]] = False
                dropped = True
        if not dropped:
            break
    return keep


# ======================================================================
# Absorber class
# ======================================================================


class Absorber:
    """Reusable HDFE demean operator.

    Build once from a DataFrame's FE columns; reuse ``demean`` to sweep any
    outcome / regressor vector or matrix. Useful when fitting many models
    that share the same absorbing FEs (e.g. event-study coefficient paths).

    Parameters
    ----------
    fe_data : DataFrame, ndarray (n, K), or None
        FE columns. Must have no NaN. May be ``None`` (or an ``(n, 0)``
        array) when only varying-slope terms are absorbed, in which case
        ``n_obs`` is inferred from ``slopes``.
    weights : ndarray (n,), optional
        Observation weights. If given, weighted means are used.
    drop_singletons : bool, default True
        If True, singleton observations (FE groups of size 1) are pruned
        before building the absorber. ``keep_mask`` stores the surviving
        rows.
    tol : float, default 1e-8
        Convergence threshold on max |dx| per iteration.
    maxiter : int, default 10000
        Maximum alternating-projection iterations.
    accelerate : bool, default True
        Enable Irons-Tuck Δ² acceleration.
    solver : {"map", "lsmr", "lsqr"}, default "map"
        Within-transformation backend. ``"map"`` uses alternating
        projections with Irons-Tuck acceleration (default, typically
        fastest on well-conditioned panels). ``"lsmr"`` / ``"lsqr"``
        delegate to ``scipy.sparse.linalg.lsmr`` / ``lsqr`` on the
        sparse FE design matrix — more robust for ill-conditioned or
        highly nested FE structures. See the migration guide for how
        this maps to ``pyreghdfe``.
    slopes : sequence of SlopeSpec, optional
        Varying-slope terms to absorb alongside ``fe_data``. Each counts
        as one more absorbed dimension in the alternating projections.
    n_obs : int, optional
        Row count, required only when ``fe_data`` is ``None`` and
        ``slopes`` is empty.

    Attributes
    ----------
    keep_mask : ndarray of bool
        Rows retained after singleton pruning. Callers must apply this
        mask to ``y``, ``X``, and any weights before passing to
        ``demean``.
    n_kept : int
        Number of surviving observations.
    n_dropped : int
        Number of singleton observations removed.
    n_fe : list of int
        Number of groups per FE dimension (post-prune).
    slope_ops : list
        Pre-conditioned varying-slope projectors (post-prune). Each
        exposes ``n_levels`` and ``n_degenerate`` (levels whose
        within-level design is rank-deficient and absorbs nothing).
    n_slope_levels : list of int
        Number of levels per varying-slope term (post-prune).

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np, pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> n = 300
    >>> fe_data = pd.DataFrame({
    ...     "firm": rng.integers(0, 20, n),
    ...     "year": rng.integers(0, 5, n),
    ... })
    >>> y = (fe_data["firm"] * 0.5 + fe_data["year"] * 0.3
    ...      + rng.normal(0, 1, n))
    >>> absorber = sp.Absorber(fe_data)
    >>> y_within = absorber.demean(y.to_numpy())  # keep_mask applied
    >>> absorber.n_fe
    [20, 5]
    >>> bool(abs(y_within.mean()) < 1e-6)
    True
    """

    __slots__ = (
        "fe_codes",
        "counts_list",
        "wsum_list",
        "weights",
        "keep_mask",
        "n_kept",
        "n_dropped",
        "n_fe",
        "slope_ops",
        "n_slope_levels",
        "tol",
        "maxiter",
        "accelerate",
        "solver",
        "_converged",
        "_iters",
        "_seen",
        "fe_kernel",
        "fe_solver",
    )

    def __init__(
        self,
        fe_data: Union[pd.DataFrame, np.ndarray, None],
        weights: Optional[np.ndarray] = None,
        drop_singletons: bool = True,
        tol: float = 1e-8,
        maxiter: int = 10_000,
        accelerate: bool = True,
        solver: str = "map",
        slopes: Optional[Sequence[SlopeSpec]] = None,
        n_obs: Optional[int] = None,
    ) -> None:
        if solver not in _VALID_SOLVERS:
            raise ValueError(
                f"solver={solver!r} invalid; expected one of {_VALID_SOLVERS}."
            )
        slope_specs: List[SlopeSpec] = list(slopes) if slopes else []

        if fe_data is None:
            if n_obs is None:
                if not slope_specs:
                    raise ValueError(
                        "HDFE: at least one fixed-effect column or one slope "
                        "term is required."
                    )
                n_obs = int(np.asarray(slope_specs[0].group).shape[0])
            fe_arr = np.empty((int(n_obs), 0))
        elif isinstance(fe_data, pd.DataFrame):
            fe_arr = fe_data.values
        else:
            fe_arr = np.asarray(fe_data)
            if fe_arr.ndim == 1:
                fe_arr = fe_arr.reshape(-1, 1)

        n, K = fe_arr.shape
        if K == 0 and not slope_specs:
            raise ValueError(
                "HDFE: at least one fixed-effect column or one slope term is "
                "required."
            )
        for spec in slope_specs:
            if np.asarray(spec.group).shape[0] != n or np.asarray(spec.x).shape[0] != n:
                raise ValueError(
                    f"HDFE: slope term {spec.name!r} has length "
                    f"{np.asarray(spec.group).shape[0]} but the absorber was "
                    f"built on {n} rows."
                )

        # Factorize each FE column
        fe_codes_raw: List[np.ndarray] = []
        for k in range(K):
            codes_k, _ = _factorize(fe_arr[:, k])
            fe_codes_raw.append(codes_k)

        # The categorical part of a slope term participates in singleton
        # detection exactly like an ordinary FE — this is what reghdfe does
        # (``absorb(i.g#c.x)`` on a panel with one-observation ``g`` levels
        # reports those rows in ``e(num_singletons)``).
        slope_codes_raw: List[np.ndarray] = [
            _factorize(np.asarray(spec.group))[0] for spec in slope_specs
        ]

        # Singleton pruning
        if drop_singletons:
            keep_mask = _detect_singletons(fe_arr, fe_codes_raw + slope_codes_raw)
        else:
            keep_mask = np.ones(n, dtype=bool)
        n_kept = int(keep_mask.sum())
        n_dropped = n - n_kept

        # Re-factorize on kept rows so codes are dense in [0, G)
        fe_codes: List[np.ndarray] = []
        counts_list: List[np.ndarray] = []
        n_fe: List[int] = []
        for codes_k in fe_codes_raw:
            codes_kept = codes_k[keep_mask]
            dense, uniq = pd.factorize(codes_kept, sort=False, use_na_sentinel=True)
            dense = dense.astype(np.int64)
            G = len(uniq)
            counts = np.bincount(dense, minlength=G).astype(np.float64)
            fe_codes.append(dense)
            counts_list.append(counts)
            n_fe.append(G)

        # Weighted group sums, pre-compute wsum per group
        wsum_list: Optional[List[np.ndarray]]
        self.weights: Optional[np.ndarray]
        if weights is not None:
            w_kept = np.ascontiguousarray(weights[keep_mask], dtype=np.float64)
            if np.isnan(w_kept).any():
                raise MethodIncompatibility(
                    f"Absorber: {int(np.isnan(w_kept).sum())} missing weight(s); "
                    "the result has one value per row.",
                    recovery_hint="Drop the rows with a missing weight first.",
                )
            refuse_weights(w_kept, "weights", "Absorber")
            _wsum: List[np.ndarray] = []
            for codes_k, G in zip(fe_codes, n_fe):
                _wsum.append(np.bincount(codes_k, weights=w_kept, minlength=G))
            wsum_list = _wsum
            self.weights = w_kept
        else:
            wsum_list = None
            self.weights = None

        # Build the slope projectors on the surviving rows.
        slope_ops: List[_SlopeOp] = []
        for spec, codes_raw in zip(slope_specs, slope_codes_raw):
            codes_kept = codes_raw[keep_mask]
            dense, uniq = pd.factorize(codes_kept, sort=False, use_na_sentinel=True)
            dense = np.ascontiguousarray(dense, dtype=np.int64)
            G = len(uniq)
            x_kept = np.ascontiguousarray(
                np.asarray(spec.x, dtype=np.float64)[keep_mask]
            )
            if not np.all(np.isfinite(x_kept)):
                raise ValueError(
                    f"HDFE: slope term {spec.name!r} has non-finite values in "
                    "its continuous variable; drop or impute them first."
                )
            moved = origin_shift(x_kept[:, None])
            if moved is not None and (
                spec.with_intercept or _level_effects_absorbed(dense, G, fe_codes)
            ):
                # the level intercepts absorb the mean of the variable, and
                # its spread is lost in rounding when that mean is huge
                x_kept = x_kept - moved[0]
            gsum, xsum, inv_denom, n_deg = _slope_stats(
                dense, x_kept, G, spec.with_intercept, self.weights
            )
            if n_deg:
                warnings.warn(
                    f"HDFE: slope term {spec.name!r} has {n_deg} of {G} level(s) "
                    "with a rank-deficient within-level design (single "
                    "observation, or no within-level variation in the "
                    "continuous variable). Those levels absorb nothing and are "
                    "excluded from dof_fe; the slope is not identified there.",
                    UserWarning,
                    stacklevel=2,
                )
            slope_ops.append(
                _SlopeOp(
                    codes=dense,
                    x=x_kept,
                    gsum=gsum,
                    xsum=xsum,
                    inv_denom=inv_denom,
                    with_intercept=bool(spec.with_intercept),
                    n_levels=G,
                    n_degenerate=n_deg,
                    name=spec.name,
                )
            )

        self.fe_codes = fe_codes
        self.counts_list = counts_list
        self.wsum_list = wsum_list
        self.keep_mask = keep_mask
        self.n_kept = n_kept
        self.n_dropped = n_dropped
        self.n_fe = n_fe
        self.slope_ops = slope_ops
        self.n_slope_levels = [op.n_levels for op in slope_ops]
        self.tol = tol
        self.maxiter = maxiter
        self.accelerate = accelerate
        self.solver = solver
        self._converged = False
        self._iters = 0
        self._seen = False
        #: Kernel of the last multi-FE sweep: ``"rust"`` (the optional
        #: ``statspai_hdfe`` extension), ``"native"`` (Numba / NumPy), or
        #: ``"cg"`` / ``"direct"`` on worker-firm shaped data.
        self.fe_kernel = "native"
        #: ``"conjugate gradients"`` on worker-firm shaped data,
        #: ``"sparse direct"`` once a column was finished by the direct
        #: solve because the iterations stopped short of the tolerance.
        self.fe_solver = "iterative"

    def _note_converged(self, converged: bool) -> None:
        """``_converged`` is True only if every column so far converged."""
        self._converged = bool(converged) and (self._converged or not self._seen)
        self._seen = True

    # ------------------------------------------------------------------
    # Demean
    # ------------------------------------------------------------------

    def demean(
        self,
        x: np.ndarray,
        copy: bool = True,
        already_masked: bool = False,
    ) -> np.ndarray:
        """Within-transform ``x`` by sweeping out all absorbed FEs.

        Parameters
        ----------
        x : ndarray, shape (n,) or (n, p)
            Variable(s) to residualize. ``n`` must equal either the full
            input size (then ``keep_mask`` is applied) or ``n_kept``
            (when ``already_masked=True``).
        copy : bool, default True
            If True, operate on a copy; if False, modify ``x`` in place.
            Callers passing fresh arrays can set False to save memory.
        already_masked : bool, default False
            Skip application of ``keep_mask``.

        Returns
        -------
        ndarray
            Residualized ``x`` with shape ``(n_kept,)`` or ``(n_kept, p)``.
        """
        x = np.asarray(x, dtype=np.float64)
        if not already_masked:
            x = x[self.keep_mask]
        if copy:
            x = x.copy()
        if x.ndim == 1:
            x = x.reshape(-1, 1)
            squeeze = True
        else:
            squeeze = False

        fe_codes = self.fe_codes
        counts_list = self.counts_list
        wsum_list = self.wsum_list
        weights = self.weights
        slope_ops = self.slope_ops
        K = len(fe_codes)
        # A varying-slope term is one more absorbed dimension in the
        # alternating projection, exactly like an ordinary FE. An
        # intercept-bearing slope term still counts as ONE dimension because
        # the [1, x] within-level fit is done jointly (see _hdfe_kernels).
        n_dims = K + len(slope_ops)

        if K or any(op.with_intercept for op in slope_ops):
            shift = origin_shift(x)
            if shift is not None:
                x -= shift  # absorbed with the effects

        # Single absorbed dimension: closed-form, no iteration needed.
        if n_dims == 1:
            if K == 1:
                _group_mean_sweep(
                    x,
                    fe_codes[0],
                    counts_list[0],
                    weights,
                    wsum_list[0] if wsum_list else None,
                )
            else:
                for j in range(x.shape[1]):
                    col = np.ascontiguousarray(x[:, j])
                    _slope_sweep(col, slope_ops[0], weights)
                    x[:, j] = col
            self._note_converged(True)
            self._iters = max(self._iters, 1)
            return x.ravel() if squeeze else x

        # K>=2: alternating projections with optional Irons-Tuck acceleration
        tol = self.tol
        maxiter = self.maxiter
        accelerate = self.accelerate

        # Krylov solvers (LSMR / LSQR) bypass the AP loop entirely: build the
        # sparse FE design matrix once and delegate the within-projection to
        # scipy. See ``_solve_krylov`` for the √w weight handling.
        flags: List[bool] = []
        if self.solver != "map":
            for j in range(x.shape[1]):
                col = x[:, j]
                r, iters, converged = _solve_krylov(
                    col,
                    fe_codes,
                    weights,
                    solver=self.solver,
                    tol=tol,
                    maxiter=maxiter,
                    slope_ops=slope_ops,
                )
                x[:, j] = r
                self._iters = max(self._iters, iters)
                flags.append(bool(converged))
            self._finish_unconverged(x, flags)
            return x.ravel() if squeeze else x

        # Worker-firm shaped data, on which the projections below crawl:
        # conjugate gradients on the normal equations (``fast/_fe_cg.py``).
        if accelerate and not slope_ops:
            from ..fast._fe_cg import SOLVER_LABEL, residualise_cg

            cg = residualise_cg(x, fe_codes, weights)
            if cg is not None:
                self._iters = max(self._iters, *cg.iters)
                self.fe_kernel = cg.method
                self.fe_solver = SOLVER_LABEL[cg.method]
                self._note_converged(True)
                return x.ravel() if squeeze else x

        # Plain FEs with the optional Rust kernels: the same weighted
        # projection solved in the space of the FE coefficients, in parallel
        # over columns (``statspai._rust_backend``). The stopping rule is the
        # one below with ``max|dx| <= tol * max|x0|``.
        if _rust is not None and not slope_ops:
            xf = np.array(x, dtype=np.float64, order="F", copy=True)
            codes = [np.ascontiguousarray(c, dtype=np.int64) for c in fe_codes]
            groups = [np.ascontiguousarray(c, dtype=np.float64) for c in counts_list]
            if weights is None:
                infos = _rust.demean_2d(
                    xf,
                    codes,
                    groups,
                    int(maxiter),
                    0.0,
                    float(tol),
                    bool(accelerate),
                    5,
                )
            else:
                infos = _rust.demean_2d_weighted(
                    xf,
                    codes,
                    groups,
                    np.ascontiguousarray(weights, dtype=np.float64),
                    int(maxiter),
                    0.0,
                    float(tol),
                    bool(accelerate),
                    5,
                )
            for info in infos:
                self._iters = max(self._iters, int(info["iters"]))
                flags.append(bool(info["converged"]))
            self.fe_kernel = "rust"
            x[:, :] = xf
            self._finish_unconverged(x, flags)
            return x.ravel() if squeeze else x

        # Per-column AP loop
        for j in range(x.shape[1]):
            col = x[:, j].copy()  # work on a copy to avoid in-place surprises
            base_scale = np.max(np.abs(col)) + 1e-30

            # Standard AP loop with periodic Irons-Tuck acceleration.
            # Every ACCEL_PERIOD sweeps, apply the vector-Aitken jump built
            # from three consecutive iterates (classic SQUAREM layout).
            accel_period = 5
            col_hist: list = []
            converged = False
            for it in range(maxiter):
                col_before = col.copy()
                _group_mean_sweep_seq(
                    col, fe_codes, counts_list, weights, wsum_list, slope_ops
                )
                dx = np.max(np.abs(col - col_before)) / base_scale
                if dx < tol:
                    converged = True
                    self._iters = max(self._iters, it + 1)
                    break
                if accelerate:
                    col_hist.append(col.copy())
                    if len(col_hist) >= 3 and (it + 1) % accel_period == 0:
                        col_acc = _aitken_accelerate(
                            col_hist[-3], col_hist[-2], col_hist[-1]
                        )
                        # Only accept the jump if it does not blow up
                        if np.max(np.abs(col_acc)) < 10 * base_scale:
                            col = col_acc
                        col_hist = []
            flags.append(converged)
            self.fe_kernel = "native"
            if not converged:
                self._iters = maxiter
            x[:, j] = col

        self._finish_unconverged(x, flags)
        return x.ravel() if squeeze else x

    def _finish_unconverged(self, x: np.ndarray, flags: List[bool]) -> None:
        """Residualise exactly the columns the iterations left unconverged.

        Projections (and LSMR / LSQR) crawl on poorly connected fixed-effect
        graphs; the columns they stop short on are finished by a sparse
        direct solve of the normal equations (``fast/_fe_direct.py``). A
        column counts as converged only if one of the two got there.
        """
        bad = [j for j, ok in enumerate(flags) if not ok]
        if bad:
            # The iterations stop on step size, not on the distance to the
            # projection: on a graph slow enough to leave one column
            # unconverged, a column that "converged" can still be off by
            # an error in the fixed-effect space. The slope is immune (x is
            # residualised exactly) but the residual variance is not: the
            # pure-Python path gave a weighted SE 7e-5 off the dummy
            # regression. Finish every column with the direct solve.
            bad = list(range(x.shape[1]))
            from ..fast._fe_direct import residualise

            n = x.shape[0]
            first = int(self.fe_codes[0].max()) + 1 if self.fe_codes else 0
            try:
                _, ok = residualise(
                    x,
                    _build_fe_design(self.fe_codes, n, self.slope_ops),
                    self.weights,
                    columns=bad,
                    n_diag=first if self.fe_codes else 0,
                )
            except MemoryError:  # pragma: no cover - machine dependent
                ok = False
            if ok:
                for j in bad:
                    flags[j] = True
                self.fe_solver = "sparse direct"
        for ok in flags:
            self._note_converged(ok)

    # ------------------------------------------------------------------
    # Residualize (alias + sanity)
    # ------------------------------------------------------------------

    def residualize(self, x: np.ndarray, copy: bool = True) -> np.ndarray:
        """Alias for ``demean`` — returns FE-residualized version of x."""
        return self.demean(x, copy=copy)

    def __repr__(self) -> str:
        slope = (
            f", slopes={[(op.name, op.n_levels) for op in self.slope_ops]}"
            if self.slope_ops
            else ""
        )
        return (
            f"Absorber(K={len(self.fe_codes)}, n_kept={self.n_kept}, "
            f"n_dropped={self.n_dropped}, groups={self.n_fe}{slope})"
        )


def _group_mean_sweep_seq(
    col: np.ndarray,
    fe_codes: List[np.ndarray],
    counts_list: List[np.ndarray],
    weights: Optional[np.ndarray],
    wsum_list: Optional[List[np.ndarray]],
    slope_ops: Optional[Sequence[_SlopeOp]] = None,
) -> None:
    """One full sequential sweep over all absorbed dimensions (in place, 1D).

    Ordinary FE dimensions are swept first, then any varying-slope terms.
    Alternating projections converge to the projection onto the orthogonal
    complement of the *union* of the absorbed spans regardless of the order
    in which the individual projectors are applied (von Neumann 1933), so
    slope terms participate on exactly the same footing as plain FEs.

    Dispatches to :mod:`_hdfe_kernels` for Numba-accelerated kernels.
    """
    kernels = _hdfe_kernels()
    K = len(fe_codes)
    if weights is None:
        for k in range(K):
            kernels.sweep(col, fe_codes[k], counts_list[k])
    else:
        assert wsum_list is not None
        for k in range(K):
            kernels.sweep_weighted(col, weights, fe_codes[k], wsum_list[k])
    if slope_ops:
        for op in slope_ops:
            _slope_sweep(col, op, weights)


# ======================================================================
# Krylov solvers (LSMR / LSQR) — pyreghdfe-compatible path
# ======================================================================


def _build_fe_design(
    fe_codes: List[np.ndarray],
    n_rows: int,
    slope_ops: Optional[Sequence[_SlopeOp]] = None,
) -> Any:
    """Horizontally stack the absorbed design blocks into a sparse CSR.

    Each FE dimension contributes an ``(n_rows, G_k)`` indicator block. A
    varying-slope term contributes an ``(n_rows, G)`` block holding ``x``
    in the level's column instead of ``1`` — and, when the term also
    absorbs level intercepts, a plain indicator block alongside it.
    """
    from scipy import sparse as _sp

    blocks = []
    rows = np.arange(n_rows)
    for codes in fe_codes:
        G = int(codes.max()) + 1
        data = np.ones(n_rows, dtype=np.float64)
        blocks.append(_sp.csr_matrix((data, (rows, codes)), shape=(n_rows, G)))
    for op in slope_ops or ():
        if op.with_intercept:
            blocks.append(
                _sp.csr_matrix(
                    (np.ones(n_rows), (rows, op.codes)), shape=(n_rows, op.n_levels)
                )
            )
        blocks.append(
            _sp.csr_matrix((op.x, (rows, op.codes)), shape=(n_rows, op.n_levels))
        )
    return _sp.hstack(blocks, format="csr")


def _solve_krylov(
    x: np.ndarray,
    fe_codes: List[np.ndarray],
    weights: Optional[np.ndarray],
    solver: str,
    tol: float,
    maxiter: int,
    slope_ops: Optional[Sequence[_SlopeOp]] = None,
) -> Tuple[np.ndarray, int, bool]:
    """One-column within-transformation via scipy.sparse.linalg.

    Solves ``min_α ‖W^{1/2}(x − D α)‖₂`` and returns the residual
    ``r = x − D α*`` in the **original (unweighted) scale** so that the
    downstream FWL OLS matches the MAP path byte-for-byte.
    """
    from scipy.sparse.linalg import lsmr, lsqr

    n = x.shape[0]
    D = _build_fe_design(fe_codes, n, slope_ops)

    if weights is not None:
        sw = np.sqrt(weights)
        # Row-scale D by sqrt(w); equivalent to left-multiplying by diag(sw).
        D_solve = D.multiply(sw[:, None]).tocsr()
        x_solve = sw * x
    else:
        D_solve = D
        x_solve = x

    if solver == "lsmr":
        out = lsmr(D_solve, x_solve, atol=tol, btol=tol, maxiter=maxiter)
        alpha = out[0]
        istop = out[1]
        iters = out[2]
    elif solver == "lsqr":
        out = lsqr(D_solve, x_solve, atol=tol, btol=tol, iter_lim=maxiter)
        alpha = out[0]
        istop = out[1]
        iters = out[2]
    else:  # pragma: no cover — Absorber.__init__ guards against this.
        raise ValueError(f"solver={solver!r} invalid.")

    # istop == 7 in both lsmr and lsqr means maxiter reached without convergence.
    converged = istop != 7
    # Residual in the ORIGINAL (unweighted) scale — this is what the caller
    # feeds into OLS. Using the weighted residual here would double-apply √w.
    r = x - D @ alpha
    return r, int(iters), converged


# ======================================================================
# Functional API
# ======================================================================


def demean(
    x: np.ndarray,
    fe: Union[pd.DataFrame, np.ndarray, None],
    weights: Optional[np.ndarray] = None,
    drop_singletons: bool = True,
    tol: float = 1e-8,
    maxiter: int = 10_000,
    solver: str = "map",
    slopes: Optional[Sequence[SlopeSpec]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return the within-transformed ``x`` and the singleton keep mask.

    Convenience wrapper around :class:`Absorber`. See ``Absorber`` for
    the ``solver`` kwarg semantics.

    Examples
    --------
    Sweep firm and year fixed effects out of a column:

    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> n = 200
    >>> fe = pd.DataFrame({"firm": rng.integers(0, 20, n),
    ...                    "year": rng.integers(0, 5, n)})
    >>> x = rng.normal(size=n) + 2.0 * fe["firm"].to_numpy()
    >>> xw, keep = sp.demean(x, fe)
    >>> print(xw.shape, int(keep.sum()))  # no singletons dropped
    (200,) 200
    >>> print(abs(xw.mean()) < 1e-8)      # FE means swept out
    True
    """
    ab = Absorber(
        fe,
        weights=weights,
        drop_singletons=drop_singletons,
        tol=tol,
        maxiter=maxiter,
        solver=solver,
        slopes=slopes,
        n_obs=np.asarray(x).shape[0],
    )
    xw = ab.demean(x)
    return xw, ab.keep_mask


# ======================================================================
# High-level API: absorb_ols
# ======================================================================


def absorb_ols(
    y: np.ndarray,
    X: np.ndarray,
    fe: Union[pd.DataFrame, np.ndarray, None],
    weights: Optional[np.ndarray] = None,
    cluster: Optional[Union[np.ndarray, List[np.ndarray]]] = None,
    drop_singletons: bool = True,
    tol: float = 1e-8,
    maxiter: int = 10_000,
    return_absorber: bool = False,
    solver: str = "map",
    slopes: Optional[Sequence[SlopeSpec]] = None,
    cluster_df: Optional[str] = None,
    collinear_tol: Optional[float] = None,
    absorb_dof: str = "reghdfe",
) -> dict:
    """OLS with absorbed high-dimensional fixed effects (reghdfe-style).

    Solves ``y = X β + Σ_k α_{g_k} + ε`` by sweeping out the FEs from
    both y and X (Frisch-Waugh-Lovell) and running OLS on residuals.

    Parameters
    ----------
    y : ndarray, shape (n,)
    X : ndarray, shape (n, p)
        Regressors *excluding* the absorbed FEs and the constant (the
        constant is absorbed by any FE dimension).
    fe : DataFrame or ndarray (n, K)
        Fixed-effect columns.
    weights : ndarray (n,), optional
        Observation weights.
    cluster : ndarray or list of ndarrays, optional
        One-way or multi-way cluster variables for robust SEs. If
        provided, returns cluster-robust SEs (one-way: Liang-Zeger
        sandwich; multi-way: inclusion-exclusion Cameron-Gelbach-Miller).
    drop_singletons : bool, default True
    tol, maxiter : float, int
        Demean convergence controls.
    return_absorber : bool, default False
        If True, also return the ``Absorber`` object for reuse.
    solver : {"map", "lsmr", "lsqr"}, default "map"
        Within-transformation backend. See :class:`Absorber`.
    collinear_tol : float, optional
        The ``tol`` that reghdfe's collinearity screen is derived from
        (``min(1e-6, collinear_tol / 10)``); defaults to ``tol``. Lets a
        caller tighten the sweep without moving the collinearity threshold.
    absorb_dof : {"reghdfe", "areg"}, default "reghdfe"
        Degrees of freedom the absorbed effects cost a clustered variance.
        ``"reghdfe"`` does not charge an effect nested in the cluster
        variable (firm effects under firm clustering); ``"areg"`` charges
        every absorbed level, which is the dummy-variable regression and
        Stata's ``areg``. The two agree without clustering and whenever no
        effect is nested in a cluster.
    cluster_df : {"per_term", "min"}, optional
        Small-sample factor of the multi-way (inclusion-exclusion) cluster
        variance.  ``"per_term"`` scales each term by its own
        ``G_S/(G_S − 1)`` (R ``sandwich::vcovCL``, :func:`multiway_cluster_vcov`);
        ``"min"`` scales every term by ``G_min/(G_min − 1)`` with ``G_min`` the
        smallest one-way cluster count -- Stata ``reghdfe``'s convention (and
        ``fixest``'s ``cluster.df = "min"``).  Identical for one-way
        clustering.  ``None`` (the default) is ``"min"``, as in
        ``sp.hdfe_ols``.

        .. versionchanged:: 1.42.0
            The default was ``"per_term"`` (with a ``FutureWarning`` for
            multi-way clustering in 1.41).

    Returns
    -------
    dict with keys:
        ``coef`` (p,), ``se`` (p,), ``vcov`` (p,p), ``resid`` (n_kept,),
        ``n`` (n_kept), ``df_resid``, ``dof_fe``, ``r2_within``,
        ``rss`` / ``tss_within`` (weighted when ``weights`` is given),
        ``n_singletons_dropped``, ``converged``, ``iters``,
        ``absorber`` (if requested)

    Examples
    --------
    Two-way (firm + year) fixed effects with firm-clustered SEs:

    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> n = 500
    >>> firm = rng.integers(0, 30, n)
    >>> year = rng.integers(0, 10, n)
    >>> X = rng.normal(size=(n, 2))
    >>> y = (X @ np.array([1.5, -0.7]) + rng.normal(size=30)[firm]
    ...      + rng.normal(size=10)[year] + rng.normal(0, 0.5, n))
    >>> fe = pd.DataFrame({"firm": firm, "year": year})
    >>> out = sp.absorb_ols(y, X, fe, cluster=firm)
    >>> print(np.round(out["coef"], 2))   # truth [1.5, -0.7]
    [ 1.53 -0.71]
    >>> print(out["n"], out["converged"])
    500 True
    """
    if absorb_dof not in ("reghdfe", "areg"):
        raise MethodIncompatibility(
            f"absorb_ols: absorb_dof={absorb_dof!r} is not 'reghdfe' or 'areg'.",
            recovery_hint="Use absorb_dof='reghdfe' (the default) or 'areg'.",
        )
    y = np.asarray(y, dtype=np.float64).ravel()
    X = np.asarray(X, dtype=np.float64)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    n, p = X.shape
    if y.shape[0] != n:
        raise ValueError("y and X length mismatch.")  # pragma: no cover
    if cluster_df is None:
        # 1.42: reghdfe / fixest (and sp.hdfe_ols since 1.41); identical to
        # 'per_term' for one-way clustering
        cluster_df = "min"
    if cluster_df not in ("per_term", "min"):
        raise MethodIncompatibility(
            f"cluster_df must be 'per_term' or 'min'; got {cluster_df!r}.",
            recovery_hint="Pass cluster_df='per_term' or cluster_df='min'.",
        )

    # A row of weight zero is not in the sample (reghdfe, fixest): counted, it
    # made N, the degrees of freedom and the cluster count too large.
    positive = None
    if weights is not None:
        weights = np.asarray(weights, dtype=np.float64).ravel()
        if (weights == 0).any() and (weights > 0).any():
            positive = weights > 0
            y, X, weights = y[positive], X[positive], weights[positive]
            if fe is not None:
                fe = fe[positive] if hasattr(fe, "iloc") else np.asarray(fe)[positive]
            slopes = [
                s._replace(
                    group=np.asarray(s.group)[positive], x=np.asarray(s.x)[positive]
                )
                for s in slopes or ()
            ]
            if isinstance(cluster, list):
                cluster = [np.asarray(c)[positive] for c in cluster]
            elif cluster is not None:
                cluster = np.asarray(cluster)[positive]
    ab = Absorber(
        fe,
        weights=weights,
        drop_singletons=drop_singletons,
        tol=tol,
        maxiter=maxiter,
        solver=solver,
        slopes=slopes,
        n_obs=len(y),
    )
    if ab.fe_codes or any(op.with_intercept for op in ab.slope_ops):
        shift = origin_shift(X)
        if shift is not None:
            # the screens below measure the columns in their own units
            X = X - shift
    # One call, so that when the direct solve has to finish any column it
    # finishes y and X alike (see Absorber._finish_unconverged).
    yX = ab.demean(np.column_stack([y, X]))
    yw, Xw = np.ascontiguousarray(yX[:, 0]), np.ascontiguousarray(yX[:, 1:])
    w = ab.weights

    # Regressors collinear with the FEs or with each other are omitted, as
    # reghdfe does; solving with them in made exact collinearity raise and
    # near collinearity (float noise) blow up the coefficient and move the
    # others.
    p_full = p
    kept_cols = _reghdfe_kept_columns(
        X[ab.keep_mask], Xw, w, tol if collinear_tol is None else collinear_tol
    )
    omitted_cols = [j for j in range(p_full) if j not in set(kept_cols)]
    if omitted_cols:
        if not kept_cols:
            raise MethodIncompatibility(
                "Every regressor is collinear with the absorbed fixed effects.",
                recovery_hint="Drop regressors that do not vary within the FEs.",
                diagnostics={"omitted": omitted_cols},
            )
        Xw = Xw[:, kept_cols]
        p = len(kept_cols)

    # Weighted OLS on residuals
    def _cross(Z: np.ndarray) -> np.ndarray:
        return np.asarray(Z.T @ (Z if w is None else Z * w[:, None]))

    XtX = _cross(Xw)
    basis: Optional[np.ndarray] = None
    turned = uncorrelated_design(ab, X, Xw, kept_cols, gram=XtX)
    if turned is not None:
        Xw, basis = turned
        XtX = _cross(Xw)
    Xty = Xw.T @ (yw if w is None else yw * w)
    # Solve (use pinv fallback if near-singular)
    try:
        coef = np.linalg.solve(XtX, Xty)
    except np.linalg.LinAlgError:  # pragma: no cover
        coef = _lstsq(XtX, Xty, rcond=None)[0]
    resid = yw - Xw @ coef

    # DOF: n - p - absorbed. Intercept-bearing FE dimensions share one
    # constant between them (hence the K-1 credit); varying-slope terms are
    # charged in full. See _absorbed_total_dof.
    dof_fe = _absorbed_total_dof(ab.n_fe, ab.slope_ops, fe_codes=ab.fe_codes)
    df_resid = ab.n_kept - p - dof_fe
    if df_resid <= 0:
        raise ValueError(  # pragma: no cover
            f"Degrees of freedom exhausted: n_kept={ab.n_kept}, p={p}, "
            f"dof_fe={dof_fe}. Reduce regressors or drop a FE dimension."
        )

    # Within R² (FE already swept)
    if w is None:
        ss_res = float((resid**2).sum())
        y_demeaned = yw - yw.mean()
        ss_tot = float((y_demeaned**2).sum())
    else:
        ss_res = float((resid**2 * w).sum())
        y_bar_w = (yw * w).sum() / w.sum()
        ss_tot = float(((yw - y_bar_w) ** 2 * w).sum())
    r2_within = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan

    # Variance-covariance matrix
    XtX_inv = np.linalg.inv(XtX)
    if cluster is None:
        # Classical (with DOF adjustment)
        sigma2 = ss_res / df_resid
        vcov = sigma2 * XtX_inv
    else:
        # Clip cluster arrays to the singleton-pruned subsample so shapes
        # match the within-transformed X and residuals.
        keep = ab.keep_mask
        if isinstance(cluster, list):
            cluster_sub = [np.asarray(c)[keep] for c in cluster]
        else:
            cluster_sub = np.asarray(cluster)[keep]
        if absorb_dof == "areg":
            dof_fe_cluster = dof_fe
            nested_fe_in_cluster = [False] * len(ab.n_fe)
        else:
            dof_fe_cluster, nested_fe_in_cluster = _cluster_effective_fe_dof(
                ab.fe_codes,
                ab.n_fe,
                cluster_sub,
                ab.slope_ops,
            )
        vcov = _cluster_sandwich(
            Xw,
            resid,
            coef,
            XtX_inv,
            cluster_sub,
            df_resid=df_resid,
            weights=w,
            n_absorbed=dof_fe_cluster + p,
            cluster_df=cluster_df,
            # areg and xtreg, fe have one absorbed effect; with more, only
            # fixest scales the terms separately, and it repairs the slopes
            # in the units of the data (X_raw=None)
            X_raw=(
                X[ab.keep_mask][:, kept_cols]
                if cluster_df == "min" or (len(ab.n_fe) == 1 and not ab.slope_ops)
                else None
            ),
            basis=basis,
        )
    if cluster is None:
        dof_fe_cluster = dof_fe
        nested_fe_in_cluster = [False] * len(ab.n_fe)
    fitted_within = Xw @ coef
    if basis is not None:
        coef = basis @ coef
        if cluster is None:
            vcov = basis @ vcov @ basis.T
    se = np.sqrt(np.maximum(np.diag(vcov), 0.0))
    if omitted_cols:
        coef, se, vcov = _expand_omitted(coef, se, vcov, kept_cols, p_full)

    out = {
        "coef": coef,
        "se": se,
        "vcov": vcov,
        "omitted": omitted_cols,
        "resid": resid,
        "fitted_within": fitted_within,  # within-prediction (excludes FE)
        "n": ab.n_kept,
        "df_resid": df_resid,
        "dof_fe": dof_fe,
        "dof_fe_cluster": dof_fe_cluster,
        "nested_fe_in_cluster": nested_fe_in_cluster,
        "r2_within": r2_within,
        "rss": ss_res,
        "tss_within": ss_tot,
        "n_singletons_dropped": ab.n_dropped,
        "converged": ab._converged,
        "iters": ab._iters,
        "fe_kernel": ab.fe_kernel,
        "n_fe": ab.n_fe,
        "n_slope_levels": ab.n_slope_levels,
        "slope_names": [op.name for op in ab.slope_ops],
        "n_slope_degenerate": [op.n_degenerate for op in ab.slope_ops],
    }
    if return_absorber:
        if positive is not None:
            full = np.zeros(n, dtype=bool)
            full[np.flatnonzero(positive)[ab.keep_mask]] = True
            ab.keep_mask = full
        out["absorber"] = ab
    return out


def uncorrelated_design(
    ab: Absorber,
    X: np.ndarray,
    Xw: np.ndarray,
    cols: Optional[Sequence[int]] = None,
    gram: Optional[np.ndarray] = None,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """``(Zw, G)`` for regressors that are close to collinear, else None.

    ``X`` holds the regressors (all rows, or those of the estimation sample;
    all columns, or the ones that ``cols`` picks) and ``Xw`` what the fixed
    effects leave of them, with the cross-product ``gram``. The normal
    equations lose the square of the condition number, so the fit runs on
    ``Zw = M X G``, whose columns are uncorrelated, and ``b = G c``,
    ``V = G V_c G'``. ``X G`` is formed before the effects are swept out: an
    iterative sweep stops at a fraction of each column, which is more than
    what two close columns differ by.
    """
    G = uncorrelated_basis(Xw, ab.weights, gram)
    if G is None:
        return None
    D = X if cols is None else X[:, list(cols)]
    if len(D) != len(Xw):
        D = D[ab.keep_mask]
    if ab.fe_codes or any(op.with_intercept for op in ab.slope_ops):
        D = D - D.mean(axis=0)
    Zw = ab.demean(D @ G, copy=True, already_masked=True)
    return np.ascontiguousarray(Zw), G


# ======================================================================
# Clustered sandwich (one-way + N-way inclusion-exclusion)
# ======================================================================


def _absorbed_fe_dof(fe_counts: List[int]) -> int:
    """Return the absorbed-FE parameter count under native HDFE conventions."""
    if not fe_counts:
        return 0
    return int(sum(int(G) for G in fe_counts) - (len(fe_counts) - 1))


def _slope_intercept_counts(slope_ops: Sequence[_SlopeOp]) -> List[int]:
    """Level counts of the intercept-bearing part of each slope term."""
    return [op.n_levels for op in slope_ops if op.with_intercept]


def _slope_dof(slope_ops: Sequence[_SlopeOp]) -> int:
    """Slope parameters actually absorbed, net of rank-deficient levels.

    A level whose within-level design is rank-deficient — an all-zero ``x``,
    or (in the intercept-bearing case) an ``x`` collinear with the constant
    — contributes a linearly dependent column that absorbs nothing, so it
    must not be charged. ``reghdfe`` reaches the same number through its
    ``Redundant`` column: ``absorb(big i.g#c.zc)`` with ``zc`` constant
    within ``g`` reports ``40 categories − 1 redundant = 39``.
    """
    return int(sum(op.n_levels - op.n_degenerate for op in slope_ops))


def _reghdfe_kept_columns(
    X_raw: np.ndarray, X_within: np.ndarray, w: Optional[np.ndarray], tol: float
) -> List[int]:
    """Columns kept after reghdfe's two collinearity screens.

    1. Collinear with the FEs: the within sum of squares is at most
       ``min(1e-6, tol / 10)`` of the column's centred sum of squares
       (``reghdfe``'s ``collinear_tol``, which divides by the sum of squares
       about zero: with a mean far above the spread reghdfe omits a regressor
       that ``fixest`` and this function still estimate).
    2. Collinear with earlier regressors after partialling out the FEs
       (``_rmcoll`` / ``invsym``): dropped in formula order.
    """
    ww = np.ones(X_raw.shape[0]) if w is None else np.asarray(w, dtype=float)
    mean = (ww[:, None] * X_raw).sum(0) / ww.sum()
    norm2 = (ww[:, None] * (X_raw - mean) ** 2).sum(0)
    # A constant column (sp.feols adds one when only slopes are absorbed)
    # has no centred variation; measure it against its raw sum of squares,
    # so it is dropped only when the FEs really absorb the constant.
    raw2 = (ww[:, None] * X_raw**2).sum(0)
    norm2 = np.where(norm2 > 1e-12 * raw2, norm2, raw2)
    within = (ww[:, None] * X_within**2).sum(0)
    ctol = min(1e-6, tol / 10)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(norm2 > 0, within / norm2, 0.0)
    cand = [j for j in range(X_raw.shape[1]) if ratio[j] > ctol]
    if not cand:
        return []
    Xc = X_within[:, cand] * np.sqrt(ww)[:, None]
    A = Xc.T @ Xc
    kept: List[int] = []
    for j in range(len(cand)):
        ajj = A[j, j]
        if kept:
            Akk = A[np.ix_(kept, kept)]
            akj = A[kept, j]
            try:
                resid = ajj - akj @ np.linalg.solve(Akk, akj)
            except np.linalg.LinAlgError:  # pragma: no cover
                resid = ajj - akj @ _lstsq(Akk, akj, rcond=None)[0]
        else:
            resid = ajj
        if ajj > 0 and resid > 1e-12 * ajj:
            kept.append(j)
    return [cand[j] for j in kept]


def _expand_omitted(
    coef: np.ndarray,
    se: np.ndarray,
    vcov: np.ndarray,
    kept: Sequence[int],
    p_full: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Place kept-column results in the full layout; omitted columns are NaN."""
    c = np.full(p_full, np.nan)
    e = np.full(p_full, np.nan)
    V = np.full((p_full, p_full), np.nan)
    idx = np.asarray(kept)
    c[idx] = coef
    e[idx] = se
    V[np.ix_(idx, idx)] = vcov
    return c, e, V


def _mobility_groups(a: np.ndarray, b: np.ndarray, na: int, nb: int) -> int:
    """Connected components of the bipartite graph linking two FE's levels."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    a = np.asarray(a, dtype=np.int64)
    b = np.asarray(b, dtype=np.int64)
    n = int(na) + int(nb)
    graph = coo_matrix((np.ones(len(a)), (a, b + int(na))), shape=(n, n))
    _, labels = connected_components(graph, directed=False)
    present = np.zeros(n, dtype=bool)
    present[a] = True
    present[b + int(na)] = True
    return int(len(np.unique(labels[present])))


def _reghdfe_intercept_dof(
    codes: Sequence[np.ndarray], counts: Sequence[int], any_nested: bool
) -> int:
    """Parameters absorbed by the intercept-bearing FEs, as ``reghdfe``.

    ``reghdfe``'s default ``dofadjustments(pairwise clusters continuous)``:
    every intercept after the first has one redundant level (the first as
    well once some FE was dropped as nested in a cluster), and for each pair
    ``(i, j)`` of intercepts the later one has at least as many redundant
    levels as the pair has mobility groups (connected components). Without
    the pairwise step a FE nested in another (``year`` inside
    ``region x year``) was charged in full and the SEs came out too large.
    """
    n = len(counts)
    if n == 0:
        return 0
    M = [0] * n
    if n > 1 or any_nested:
        for i in range(n):
            if i == 0 and not any_nested:
                continue
            M[i] = 1
    for i in range(n):
        for j in range(i + 1, n):
            m = _mobility_groups(codes[i], codes[j], counts[i], counts[j])
            M[j] = max(M[j], m)
    return int(sum(int(c) for c in counts) - sum(M))


def _absorbed_total_dof(
    fe_counts: List[int],
    slope_ops: Sequence[_SlopeOp],
    fe_codes: Optional[Sequence[np.ndarray]] = None,
) -> int:
    """Absorbed parameter count including varying-slope terms (``e(df_a)``).

    A varying-slope term absorbs ``G`` parameters — one slope per level —
    and **not** ``G - 1``: the columns ``x · 1[g = j]`` do not contain the
    constant, so no level is redundant against the intercept. Only the
    intercept-bearing dimensions (ordinary FEs, plus the ``1[g = j]`` block
    of an ``i.g##c.x`` term) share the single constant and therefore give
    up ``K_intercept - 1`` degrees of freedom between them.

    Verified against Stata ``reghdfe``'s ``e(df_a)`` — see
    ``tests/test_hdfe_varying_slopes.py``. Example:
    ``absorb(county i.pref#c.year)`` with 30 counties and 6 prefectures
    reports ``e(df_a) = 36 = 30 + 6``, not ``35``.
    """
    intercept_counts = list(fe_counts) + _slope_intercept_counts(slope_ops)
    if fe_codes is not None:
        codes = list(fe_codes) + [op.codes for op in slope_ops if op.with_intercept]
        dof = _reghdfe_intercept_dof(codes, intercept_counts, any_nested=False)
    else:
        dof = _absorbed_fe_dof(intercept_counts) if intercept_counts else 0
    dof += _slope_dof(slope_ops)
    return int(dof)


def _codes_nested_in_cluster(
    fe_codes: np.ndarray,
    cluster_codes: np.ndarray,
    n_fe: int,
) -> bool:
    """True when every FE level maps to exactly one cluster level.

    Vectorised: record one cluster per FE level (any of its rows), then
    check every row against its level's record. A level that spans two
    clusters fails the check whichever row was recorded. (Until 1.41 this
    was a Python loop over the rows, which on a nested design -- where it
    cannot stop early -- took ~1.2 s per million rows: 25 s of a 20M-row
    ``ivreghdfe``-style fit.)
    """
    fe_codes = np.asarray(fe_codes)
    cluster_codes = np.asarray(cluster_codes)
    if fe_codes.size == 0:
        return True
    level_cluster = np.full(int(n_fe), -1, dtype=np.int64)
    level_cluster[fe_codes] = cluster_codes
    return bool(np.array_equal(level_cluster[fe_codes], cluster_codes))


def _cluster_effective_fe_dof(
    fe_codes: List[np.ndarray],
    fe_counts: List[int],
    cluster: Union[np.ndarray, List[np.ndarray]],
    slope_ops: Sequence[_SlopeOp] = (),
) -> Tuple[int, List[bool]]:
    """Return FE dof charged to CRV1 after omitting cluster-nested FEs.

    Varying-slope terms are always charged in full. A slope column
    ``x · 1[g = j]`` is not constant within a cluster even when ``g`` is
    nested in it, so the nesting redundancy that lets an ordinary FE be
    dropped does not apply — this matches ``reghdfe``, which reports
    ``e(df_a) = 6`` for ``absorb(county i.pref#c.year) vce(cluster county)``
    (county dropped as nested, the 6 slopes retained).
    """
    if not isinstance(cluster, list):
        clusters_list = [np.asarray(cluster)]
    else:
        clusters_list = [np.asarray(c) for c in cluster]

    cluster_codes_list = [_factorize(c)[0] for c in clusters_list]
    nested: List[bool] = []
    for codes, n_fe in zip(fe_codes, fe_counts):
        nested.append(
            any(
                _codes_nested_in_cluster(codes, cluster_codes, int(n_fe))
                for cluster_codes in cluster_codes_list
            )
        )
    slope_dof = _slope_dof(slope_ops)

    if not any(nested):
        return _absorbed_total_dof(fe_counts, slope_ops, fe_codes=fe_codes), nested
    effective_codes = [c for c, is_nested in zip(fe_codes, nested) if not is_nested]
    effective_codes += [op.codes for op in slope_ops if op.with_intercept]
    effective_counts = [
        int(n_fe) for n_fe, is_nested in zip(fe_counts, nested) if not is_nested
    ]
    effective_counts += _slope_intercept_counts(slope_ops)
    # Every remaining intercept loses a level (reghdfe), and the constant
    # itself -- not nested away -- is charged its single degree of freedom
    # (reghdfe's nested_adj). With every intercept nested this leaves the
    # slopes plus one.
    dof = _reghdfe_intercept_dof(effective_codes, effective_counts, any_nested=True)
    return dof + slope_dof + 1, nested


def _cluster_sandwich(
    X: np.ndarray,
    resid: np.ndarray,
    coef: np.ndarray,
    XtX_inv: np.ndarray,
    cluster: Union[np.ndarray, List[np.ndarray]],
    df_resid: int,
    weights: Optional[np.ndarray] = None,
    n_absorbed: int = 0,
    cluster_df: str = "per_term",
    X_raw: Optional[np.ndarray] = None,
    basis: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Cluster-robust variance (one-way or multi-way, PSD-corrected).

    With ``basis`` the columns of ``X`` are the regressors times that matrix
    (:func:`uncorrelated_design`); the variance returned is the one of the
    coefficients on the regressors.

    ``cluster_df='min'`` applies ``G_min/(G_min − 1)`` to every
    inclusion-exclusion term (reghdfe); ``'per_term'`` each term's own
    ``G/(G − 1)``.

    A multi-way variance can have negative eigenvalues, which are set to
    zero. The result depends on the units and on the coefficients in the
    matrix, so with ``X_raw`` (the regressors before the fixed effects are
    swept out) the repair is that of the program whose factor is asked for:
    ``reghdfe`` works on regressors divided by their standard deviation,
    Stata's ``areg`` and ``xtreg, fe`` on the original units with ``_cons``
    in the matrix. Without ``X_raw`` the slopes are repaired in the original
    units, as R ``fixest`` does.
    """
    if not isinstance(cluster, list):
        clusters_list = [np.asarray(cluster)]
    else:
        clusters_list = [np.asarray(c) for c in cluster]

    n, k = X.shape
    scores = X * resid[:, None] if weights is None else X * (resid * weights)[:, None]

    g_min: Optional[int] = None
    if cluster_df == "min" and len(clusters_list) > 1:
        g_min = min(int(_factorize(c)[0].max()) + 1 for c in clusters_list)

    def _one_way(
        c: np.ndarray, scores: np.ndarray = scores, bread: np.ndarray = XtX_inv
    ) -> np.ndarray:
        codes, _ = _factorize(c)
        G = int(codes.max()) + 1
        # Aggregate scores by cluster
        agg = np.zeros((G, scores.shape[1]))
        np.add.at(agg, codes, scores)
        meat = agg.T @ agg
        G_adj = G if g_min is None else g_min
        scale = (G_adj / max(G_adj - 1, 1)) * ((n - 1) / max(n - n_absorbed, 1))
        V = np.asarray(scale * bread @ meat @ bread)
        if basis is not None:
            T = np.eye(len(V))  # the constant, when there is one, comes last
            T[:k, :k] = basis
            V = T @ V @ T.T
        return V

    if len(clusters_list) == 1:
        V = _one_way(clusters_list[0])
    else:
        # N-way CGM via inclusion-exclusion over all non-empty subsets.
        # Intersection cluster: one group per distinct label tuple.
        # ⚠ correctness fix — this previously joined the labels with
        # "\0" and factorized the resulting strings, but pandas
        # truncates object strings at a NUL byte, so every
        # intersection collapsed back onto its first cluster
        # variable and the inclusion-exclusion terms were wrong.
        from itertools import combinations

        M = len(clusters_list)
        terms = [
            ((-1) ** (r + 1), _factorize_multi([clusters_list[i] for i in combo])[0])
            for r in range(1, M + 1)
            for combo in combinations(range(M), r)
        ]

        def _multi_way(scores: np.ndarray, bread: np.ndarray) -> np.ndarray:
            return np.asarray(sum(s * _one_way(c, scores, bread) for s, c in terms))

        from ..inference.multiway_cluster import (
            _project_psd,
            _project_psd_reghdfe,
            _project_psd_with_cons,
            _warn_if_lost,
        )

        if X_raw is None:
            V = _project_psd(_multi_way(scores, XtX_inv))
        elif cluster_df == "min":
            V = _project_psd_reghdfe(_multi_way(scores, XtX_inv), X_raw)
        else:
            w = np.ones(n) if weights is None else np.asarray(weights, dtype=float)
            # the swept regressors have mean zero, so the bread is diagonal
            # in the constant
            bread = np.zeros((k + 1, k + 1))
            bread[:k, :k], bread[k, k] = XtX_inv, 1.0 / w.sum()
            V = _project_psd_with_cons(
                _multi_way(np.column_stack([scores, resid * w]), bread),
                np.average(X_raw, axis=0, weights=w),
            )
        _warn_if_lost("hdfe_ols", V)
    return V


__all__ = [
    "Absorber",
    "SlopeSpec",
    "demean",
    "absorb_ols",
]
