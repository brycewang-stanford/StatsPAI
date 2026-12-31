"""Conditional moment-inequality confidence sets for Honest DiD (native).

Rambachan and Roth [@rambachan2023more] build confidence sets for a
post-treatment target ``theta = l' tau_post`` under a polyhedral restriction
``Delta = {delta : A delta <= d}`` on the parallel-trends violation by
inverting, over a grid of ``theta``, the conditional (and conditional
least-favourable hybrid) moment-inequality tests of Andrews, Roth and Pakes
[@andrews2023inference]. This module implements that inversion in Python for
the relative-magnitudes restriction ``Delta^RM(Mbar)`` -- the union over the
location ``s`` and sign of the largest pre-period first difference of
polyhedral pieces -- so that ``sp.honest_did(method="relative_magnitude")``
no longer needs R. This module holds the moment matrices, the linear programs
and the tests; their inversion over the ``theta`` grid is in
:mod:`statspai.did._arp_sets`.

The construction follows the reference implementation, R ``HonestDiD`` 0.2.8
(Rambachan and Roth; MIT licence, copyright 2023 HonestDiD authors; the
notice is reproduced in THIRD_PARTY_NOTICES.md), step for step: the same
moment matrices, the same default ``theta`` grid (``+/- 20`` standard
deviations of the target, 1,000 points), the same primal linear program for
the test statistic, the same degeneracy rule for switching between the
primal and the dual computation of the truncation points, and the same
bisection tolerances. Matching those choices is what makes a finite-grid
confidence set comparable point by point: both implementations report the
smallest and largest accepted grid value, so agreement is exact when every
grid decision agrees.

Two things cannot be made identical and are documented rather than hidden:

* The conditional least-favourable hybrid (``"C-LF"``, HonestDiD's
  default) calibrates its first stage with a simulated least-favourable
  critical value. HonestDiD uses 1,000 draws from R's generator, this module
  10,000 from NumPy's, so that critical value -- and hence the hybrid set --
  can differ by Monte Carlo error, most of it the reference's. The purely
  conditional test (``"Conditional"``) involves no simulation.
* Degenerate linear programs can admit several optimal dual vertices; the
  test then depends on which vertex the solver returns. HiGHS and
  ``lpSolve`` usually agree; where they do not, the difference is confined
  to grid points adjacent to the set boundary.
"""

from __future__ import annotations

import functools
import math
from typing import List, Optional, Tuple

import numpy as np
from scipy import special

from .._deferred import optimize, stats
from ..core._linalg import lstsq as _lstsq
from ..core._linalg import matrix_rank as _matrix_rank
from ..core._mvn import draw_mvn

__all__ = [
    "create_a_rm",
    "conditional_test",
    "accept_polyhedron",
]

_TOL_LAMBDA = 1e-6
_TOL_EQUALITY = 1e-6
_TOL_C = 1e-6
#: The conditional-FLCI hybrid's grid is the first-stage FLCI itself, so its
#: two end points sit on the first-stage boundary, where the conditional
#: stage's truncation interval collapses and its verdict is decided by
#: rounding (HonestDiD rejected one end and StatsPAI accepted it on the same
#: inputs). Points within this fraction of the FLCI length of that boundary
#: are rejected by the first stage: a measure-zero set, never interior.
_FLCI_EDGE = 1e-10


# ---------------------------------------------------------------------------
#  Restriction matrices
# ---------------------------------------------------------------------------


def create_a_rm(
    n_pre: int, n_post: int, m_bar: float, s: int, max_positive: bool
) -> np.ndarray:
    """Moment matrix ``A`` of ``Delta^RM_{s,sign}(Mbar)`` (``d = 0``).

    Columns index ``delta`` without the normalised reference period. Rows
    impose ``|delta_{r+1} - delta_r| <= +/-(delta_{s+1} - delta_s)`` on every
    pre-period first difference and ``<= Mbar`` times that on every
    post-period one, where ``s`` (in ``-(n_pre - 1), ..., 0``) locates the
    largest pre-period difference and ``max_positive`` fixes its sign.
    """
    k = n_pre + n_post
    a_tilde = np.zeros((k, k + 1))
    for r in range(k):
        a_tilde[r, r : r + 2] = (-1.0, 1.0)
    v = np.zeros(k + 1)
    # R: v_max_dif[(numPre + s):(numPre + 1 + s)] <- c(-1, 1) (1-based).
    v[n_pre + s - 1 : n_pre + s + 1] = (-1.0, 1.0)
    if not max_positive:
        v = -v
    a_ub = np.vstack([np.tile(v, (n_pre, 1)), np.tile(m_bar * v, (n_post, 1))])
    a = np.vstack([a_tilde - a_ub, -a_tilde - a_ub])
    a = a[np.einsum("ij,ij->i", a, a) > 1e-10]
    return np.delete(a, n_pre, axis=1)


def _construct_gamma(l_vec: np.ndarray) -> np.ndarray:
    """Invertible change of basis whose first row is ``l`` (HonestDiD's RREF rule)."""
    l_vec = np.asarray(l_vec, dtype=float).ravel()
    b = np.column_stack([l_vec, np.eye(l_vec.size)])
    pivots: List[int] = []
    rows = b.copy()
    r = 0
    for c in range(rows.shape[1]):
        if r >= rows.shape[0]:
            break
        p = r + int(np.argmax(np.abs(rows[r:, c])))
        if abs(rows[p, c]) < 1e-12:
            continue
        rows[[r, p]] = rows[[p, r]]
        rows[r] /= rows[r, c]
        for i in range(rows.shape[0]):
            if i != r:
                rows[i] -= rows[i, c] * rows[r]
        pivots.append(c)
        r += 1
    return b[:, pivots].T


# ---------------------------------------------------------------------------
#  Linear programs
# ---------------------------------------------------------------------------


def _eta_lp(
    y: np.ndarray, x: np.ndarray, sigma: np.ndarray
) -> Tuple[float, np.ndarray, np.ndarray, bool]:
    """``min eta`` s.t. ``y - X delta <= eta * sd`` -> (eta, delta, lambda, ok).

    ``lambda`` are the (non-negative) multipliers of the inequality rows:
    the dual solution ``gamma`` of Andrews, Roth and Pakes.
    """
    sd = np.sqrt(np.diag(sigma))
    k = x.shape[1]
    c = np.r_[1.0, np.zeros(k)]
    a_ub = -np.column_stack([sd, x])
    res = optimize.linprog(
        c,
        A_ub=a_ub,
        b_ub=-y,
        bounds=[(None, None)] * (k + 1),
        method="highs-ds",
    )
    if res.status != 0:
        return float("nan"), np.full(k, np.nan), np.zeros(y.size), False
    lam = -np.asarray(res.ineqlin.marginals, dtype=float)
    return float(res.fun), np.asarray(res.x[1:], dtype=float), lam, True


def _max_program(s_t, gamma, sigma, w_t, c) -> Tuple[float, np.ndarray]:
    """``max f'x`` s.t. ``W' x = e_1``, ``x >= 0`` (value, solution)."""
    b = (sigma @ gamma) / float(gamma @ sigma @ gamma)
    f = s_t + b * c
    beq = np.zeros(w_t.shape[1])
    beq[0] = 1.0
    res = optimize.linprog(
        -f, A_eq=w_t.T, b_eq=beq, bounds=[(0, None)] * f.size, method="highs-ds"
    )
    if res.status != 0:
        return float("nan"), np.full(f.size, np.nan)
    return float(-res.fun), np.asarray(res.x, dtype=float)


#: Vertex enumeration is used for the dual value function when the number of
#: candidate bases is at most this; larger problems fall back to one LP per
#: evaluation.
_MAX_BASES = 20000

#: Draws of the simulated C-LF first-stage critical value. HonestDiD uses
#: 1,000, whose error can move a bound by two grid points between seeds; at
#: 10,000 the bounds of different seeds differ by at most one.
LF_DRAWS = 10_000


def _polytope_vertices(w_t: np.ndarray) -> Optional[np.ndarray]:
    """All vertices of ``{x >= 0 : W' x = e_1}`` (rows), or ``None`` if too many.

    The first column of ``W`` is the vector of moment standard deviations,
    which is strictly positive, so the polytope is bounded and the maximum
    of any linear objective over it is attained at one of these vertices.
    The dual bisection evaluates that maximum dozens of times with only the
    objective changing; enumerating the vertices once replaces each of those
    linear programs with a matrix-vector product.
    """
    from itertools import combinations
    from math import comb

    m = w_t.shape[0]
    q = int(_matrix_rank(w_t))
    if q == 0 or comb(m, q) > _MAX_BASES:
        return None
    e1 = np.zeros(w_t.shape[1])
    e1[0] = 1.0
    if q == w_t.shape[1]:
        return _square_basis_vertices(w_t, q, e1)
    out = []
    for basis in combinations(range(m), q):
        wb = w_t[list(basis)].T  # (k+1) x q
        if _matrix_rank(wb) < q:
            continue
        xb, *_ = _lstsq(wb, e1, rcond=None)
        if np.max(np.abs(wb @ xb - e1)) > 1e-10 or np.min(xb) < -1e-12:
            continue
        x = np.zeros(m)
        x[list(basis)] = np.maximum(xb, 0.0)
        out.append(x)
    if not out:
        return None
    return np.unique(np.round(np.asarray(out), 14), axis=0)


@functools.lru_cache(maxsize=64)
def _combinations(m: int, q: int) -> np.ndarray:
    """All ``q``-subsets of ``range(m)`` as rows, in ``itertools`` order."""
    from itertools import combinations

    out = np.array(list(combinations(range(m), q)), dtype=np.intp)
    out.setflags(write=False)
    return out


def _square_basis_vertices(
    w_t: np.ndarray, q: int, e1: np.ndarray
) -> Optional[np.ndarray]:
    """:func:`_polytope_vertices` when ``W`` has full column rank, batched.

    Every candidate basis is then a square ``q x q`` system, so all of them
    are solved in one batched call instead of a Python loop with a rank test
    and a least-squares solve per basis (on 7 pre and 7 post periods that
    loop was 95% of a 100-second relative-magnitudes table). The decisions
    are the loop's: a basis is skipped when its matrix is rank deficient by
    ``numpy.linalg.matrix_rank``'s default tolerance (computed here from the
    same singular values), and a solution is a vertex when it solves the
    system to 1e-10 and is non-negative to -1e-12.
    """
    m = w_t.shape[0]
    idx = _combinations(m, q)
    mats = np.transpose(w_t[idx], (0, 2, 1))  # (n_bases, k+1, q), as wb above
    # Full rank by matrix_rank's rule <=> sigma_min > sigma_max * q * eps.
    # sigma_min >= |det| / F^(q-1) and sigma_max <= F (F the Frobenius
    # norm), so |det| / F^(q-1) > F * q * eps settles it without an SVD;
    # only the bases that fail that bound (singular or nearly so) get one.
    eps = np.finfo(float).eps
    fro = np.sqrt(np.einsum("nij,nij->n", mats, mats))
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        surely = np.abs(np.linalg.det(mats)) > fro**q * q * eps
    ok = surely.copy()
    unsure = np.flatnonzero(~surely)
    if unsure.size:
        sv = np.linalg.svd(mats[unsure], compute_uv=False)
        tol = sv[:, :1] * q * eps
        ok[unsure] = np.sum(sv > tol, axis=1) == q
    if not ok.any():
        return None
    idx, mats = idx[ok], mats[ok]
    xb = np.linalg.solve(mats, np.broadcast_to(e1, (mats.shape[0], q))[..., None])[
        ..., 0
    ]
    resid = np.max(np.abs(np.einsum("nij,nj->ni", mats, xb) - e1), axis=1)
    keep = (resid <= 1e-10) & (np.min(xb, axis=1) >= -1e-12)
    if not keep.any():
        return None
    out = np.zeros((int(keep.sum()), m))
    rows = np.arange(out.shape[0])[:, None]
    out[rows, idx[keep]] = np.maximum(xb[keep], 0.0)
    return np.unique(np.round(out, 14), axis=0)


def _roundeps(x: float, eps: float = np.finfo(float).eps ** 0.75) -> float:
    return 0.0 if abs(x) < eps else x


def _vlo_vup_dual(eta, s_t, gamma, sigma, w_t, vertices=None) -> Tuple[float, float]:
    """Truncation points of the conditional test via the dual LP value function."""

    if vertices is None:
        vertices = _polytope_vertices(w_t)
    b_vec = (sigma @ gamma) / float(gamma @ sigma @ gamma)
    if vertices is not None:
        v_s, v_b = vertices @ s_t, vertices @ b_vec

    def check(c):
        if vertices is None:
            value, x = _max_program(s_t, gamma, sigma, w_t, c)
        else:
            obj = v_s + v_b * c
            j = int(np.argmax(obj))
            value, x = float(obj[j]), vertices[j]
        return (not np.isnan(value)) and abs(c - value) <= _TOL_EQUALITY, x

    sigma_b = float(np.sqrt(gamma @ sigma @ gamma))
    low_initial = min(-100.0, eta - 20.0 * sigma_b)
    high_initial = max(100.0, eta + 20.0 * sigma_b)
    maxiters, switchiters = 10000, 10
    ok, _ = check(eta)
    if not ok:
        return eta, float("inf")
    b = (sigma @ gamma) / float(gamma @ sigma @ gamma)

    def newton_then_bisect(start, inner, upward):
        ok, x = check(start)
        if ok:
            return float("inf") if upward else float("-inf")
        dif, iters = 0.0, 1
        mid = _roundeps(float(x @ s_t)) / (1.0 - float(x @ b))
        while True:
            ok, x = check(mid)
            if ok or iters >= maxiters:
                break
            iters += 1
            if iters >= switchiters:
                dif = _TOL_C + 1.0
                break
            mid = _roundeps(float(x @ s_t)) / (1.0 - float(x @ b))
        lo, hi = (inner, mid) if upward else (mid, inner)
        while dif > _TOL_C and iters < maxiters:
            iters += 1
            mid = 0.5 * (hi + lo)
            if check(mid)[0]:
                if upward:
                    lo = mid
                else:
                    hi = mid
            elif upward:
                hi = mid
            else:
                lo = mid
            dif = hi - lo
        return mid

    vup = newton_then_bisect(high_initial, eta, upward=True)
    vlo = newton_then_bisect(low_initial, eta, upward=False)
    return vlo, vup


def _truncnorm_quantile(p: float, lo: float, hi: float) -> float:
    """Quantile of a standard normal truncated to ``[lo, hi]``.

    The formulas of ``scipy.stats.truncnorm.ppf`` (log-space mass of the
    interval, taken in whichever tail keeps it accurate) on scalars. The
    generic distribution machinery costs ~200 microseconds a call, and a
    relative-magnitudes confidence set makes a few thousand of them per
    grid; this agrees with it to 4e-15 and anything unusual is handed
    back to scipy.
    """
    if not (0.0 < p < 1.0 and lo < hi):
        return float(stats.truncnorm.ppf(p, lo, hi))
    if hi <= 0:
        top = float(special.log_ndtr(hi))
        log_mass = top + math.log1p(-math.exp(float(special.log_ndtr(lo)) - top))
    elif lo > 0:
        top = float(special.log_ndtr(-lo))
        log_mass = top + math.log1p(-math.exp(float(special.log_ndtr(-hi)) - top))
    else:
        log_mass = math.log1p(-float(special.ndtr(lo)) - float(special.ndtr(-hi)))
    if lo < 0:
        log_cdf = np.logaddexp(special.log_ndtr(lo), math.log(p) + log_mass)
        return float(special.ndtri_exp(log_cdf))
    log_sf = np.logaddexp(special.log_ndtr(-hi), math.log1p(-p) + log_mass)
    return float(-special.ndtri_exp(log_sf))


# ---------------------------------------------------------------------------
#  Conditional (ARP) test with nuisance parameters
# ---------------------------------------------------------------------------


def conditional_test(
    y: np.ndarray,
    x: np.ndarray,
    sigma: np.ndarray,
    alpha: float,
    hybrid: str = "ARP",
    lf_cv: Optional[float] = None,
    kappa: Optional[float] = None,
    vertices: Optional[np.ndarray] = None,
    flci: Optional[tuple] = None,
) -> bool:
    """Reject ``H0: exists delta, E[y] - X delta <= 0`` at level ``alpha``?

    ``hybrid="ARP"`` is the conditional test; ``"LF"`` the conditional
    least-favourable hybrid with first-stage critical value ``lf_cv`` and
    first-stage size ``kappa``; ``"FLCI"`` the conditional-FLCI hybrid
    (HonestDiD's ``"C-F"``), whose first stage is a fixed-length confidence
    interval at level ``kappa``: ``flci = (vbar, dbar, y_full, sigma_full,
    rows)`` with ``y`` and ``sigma`` the ``rows`` of ``y_full`` and
    ``sigma_full`` (HonestDiD's ``rowsForARP``). ``vertices`` (from
    :func:`_polytope_vertices` of ``[sd, X]``) may be passed when the same
    ``X`` and ``sigma`` are tested at many ``y``: the test statistic is then
    the maximum of ``gamma' y`` over those vertices -- the dual of the primal
    program -- and the maximising vertex is the dual solution.
    """
    m, k = x.shape
    if vertices is None:
        eta, _, lam, ok = _eta_lp(y, x, sigma)
    else:
        vals = vertices @ y
        j = int(np.argmax(vals))
        eta, lam, ok = float(vals[j]), vertices[j], True
    if not ok:
        return False  # HonestDiD: LP did not converge -> do not reject
    if hybrid == "LF":
        mod_size = (alpha - kappa) / (1.0 - kappa)
        if eta > lf_cv:
            return True
    elif hybrid == "FLCI":
        mod_size = (alpha - kappa) / (1.0 - kappa)
        vbar, dbar, y_full, sigma_full, rows = flci
        vy = float(vbar @ y_full)
        if max(vy - dbar[0], -vy - dbar[1]) > -_FLCI_EDGE * abs(dbar[0] + dbar[1]):
            return True
    else:
        mod_size = alpha

    b_idx = lam > _TOL_LAMBDA
    degenerate = int(b_idx.sum()) != k + 1
    x_b = x[b_idx]
    full_rank = min(x_b.shape) > 0 and _matrix_rank(x_b) == min(x_b.shape)

    if (not full_rank) or degenerate:
        sd = np.sqrt(np.diag(sigma))
        w_t = np.column_stack([sd, x])
        gamma = lam
        s2 = float(gamma @ sigma @ gamma)
        if abs(s2) < np.finfo(float).eps:
            return eta > 0
        s_t = y - (sigma @ gamma) * float(gamma @ y) / s2
        vlo, vup = _vlo_vup_dual(eta, s_t, gamma, sigma, w_t, vertices)
        if hybrid == "FLCI":
            vlo, vup = _flci_truncation(gamma, flci, vlo, vup)
        sigma_b = np.sqrt(s2)
        maxstat = eta / sigma_b
        zlo = vlo / sigma_b
        zup = (min(vup, lf_cv) if hybrid == "LF" else vup) / sigma_b
    else:
        sd = np.sqrt(np.diag(sigma))
        bc_idx = ~b_idx
        eye = np.eye(m)
        s_b, s_bc = eye[b_idx], eye[bc_idx]
        w_b_inv = np.linalg.inv(np.column_stack([sd[b_idx], x_b]))
        gamma_b = np.column_stack([sd[bc_idx], x[bc_idx]]) @ w_b_inv @ s_b - s_bc
        e1 = np.zeros(int(b_idx.sum()))
        e1[0] = 1.0
        v_b = (e1 @ w_b_inv @ s_b).ravel()
        sigma2_b = float(v_b @ sigma @ v_b)
        sigma_b = np.sqrt(sigma2_b)
        rho = (gamma_b @ sigma @ v_b) / sigma2_b
        with np.errstate(divide="ignore", invalid="ignore"):
            bound = (-gamma_b @ y) / rho + float(v_b @ y)
        vlo = float(np.max(bound[rho > 0])) if np.any(rho > 0) else float("-inf")
        vup = float(np.min(bound[rho < 0])) if np.any(rho < 0) else float("inf")
        if hybrid == "FLCI":
            vlo, vup = _flci_truncation(v_b, flci, vlo, vup)
        maxstat = eta / sigma_b
        zlo = vlo / sigma_b
        zup = (min(vup, lf_cv) if hybrid == "LF" else vup) / sigma_b

    if not (zlo <= maxstat <= zup):
        return False
    cval = max(0.0, _truncnorm_quantile(1.0 - mod_size, zlo, zup))
    return bool(maxstat > cval)


def _flci_truncation(gamma, flci, vlo: float, vup: float) -> Tuple[float, float]:
    """Intersect ``[vlo, vup]`` with the conditional-FLCI hybrid's truncation.

    HonestDiD's ``.FLCI_computeVloVup``: the first-stage event
    ``|vbar' y - ...| <= dbar`` restricts the conditioning set; ``gamma`` is
    the dual direction on the ``rows`` used by the test, embedded in the full
    moment vector.
    """
    vbar, dbar, y_full, sigma_full, rows = flci
    g = np.zeros(y_full.size)
    g[rows] = gamma
    c = (sigma_full @ g) / float(g @ sigma_full @ g)
    s_vec = y_full - c * float(g @ y_full)
    vc = float(vbar @ c)
    vs = float(vbar @ s_vec)
    den = np.array([vc, -vc])
    with np.errstate(divide="ignore", invalid="ignore"):
        val = (np.asarray(dbar, dtype=float) - np.array([vs, -vs])) / den
    lo = float(np.max(val[den < 0])) if np.any(den < 0) else float("-inf")
    hi = float(np.min(val[den > 0])) if np.any(den > 0) else float("inf")
    return max(vlo, lo), min(vup, hi)


def _least_favorable_cv(
    x: Optional[np.ndarray],
    sigma: np.ndarray,
    kappa: float,
    sims: Optional[int] = None,
    seed: int = 0,
    vertices: Optional[np.ndarray] = None,
) -> float:
    """First-stage critical value of the conditional-LF hybrid (simulated).

    ``vertices`` are those of ``[sd, x]`` (:func:`_polytope_vertices`) when
    the caller has them already. ``sims`` defaults to :data:`LF_DRAWS`.
    """
    rng = np.random.default_rng(seed)
    sims = LF_DRAWS if sims is None else sims
    draws = draw_mvn(rng, np.zeros(sigma.shape[0]), sigma, size=sims)
    if x is None:
        eta = np.max(draws / np.sqrt(np.diag(sigma)), axis=1)
        return float(np.quantile(eta, 1.0 - kappa))
    # HonestDiD solves the eta program at y = xi for each draw. Its value is
    # the maximum of gamma' xi over the dual polytope's vertices.
    verts = (
        vertices
        if vertices is not None
        else _polytope_vertices(np.column_stack([np.sqrt(np.diag(sigma)), x]))
    )
    if verts is not None:
        etas = np.max(draws @ verts.T, axis=1)
    else:
        etas = []
        for xi in draws:
            e, _, _, ok = _eta_lp(xi, x, sigma)
            if ok:
                etas.append(e)
        etas = np.asarray(etas)
    return float(np.quantile(etas, 1.0 - kappa))


# ---------------------------------------------------------------------------
#  No-nuisance case (a single post-treatment period)
# ---------------------------------------------------------------------------


def _test_no_nuisance(y, sigma, a, d, alpha, hybrid, lf_cv, kappa, flci=None) -> bool:
    """HonestDiD's ``.testInIdentifiedSet`` and its LF / FLCI hybrids.

    ``flci = (flci_l, half_length)`` for ``hybrid="FLCI"``: the level-``kappa``
    FLCI's affine estimator (all periods) and half-length.
    """
    sig_tilde = np.sqrt(np.diag(a @ sigma @ a.T))
    a_t = a / sig_tilde[:, None]
    d_t = d / sig_tilde
    moments = a_t @ y - d_t
    j = int(np.argmax(moments))
    max_moment = float(moments[j])
    if hybrid == "LF" and max_moment > lf_cv:
        return True
    a_bar = a_t - a_t[j][None, :]
    d_bar = d_t - d_t[j]
    if hybrid == "FLCI":
        a_fs = np.vstack([flci[0], -np.asarray(flci[0])])
        d_fs = np.array([flci[1], flci[1]], dtype=float)
        if float(np.max(a_fs @ y - d_fs)) > -_FLCI_EDGE * 2.0 * abs(flci[1]):
            return True
        a_bar = np.vstack([a_bar, a_fs])
        d_bar = np.concatenate([d_bar, d_fs])
    gamma = a_t[j]
    s2 = float(gamma @ sigma @ gamma)
    sigmabar = np.sqrt(s2)
    c = (sigma @ gamma) / s2
    z = y - c * float(gamma @ y)
    ac = a_bar @ c
    with np.errstate(divide="ignore", invalid="ignore"):
        obj = (d_bar - a_bar @ z) / ac
    vlo = float(np.max(obj[ac < 0])) if np.any(ac < 0) else float("-inf")
    vup = float(np.min(obj[ac > 0])) if np.any(ac > 0) else float("inf")
    size = (alpha - kappa) / (1.0 - kappa) if hybrid in ("LF", "FLCI") else alpha
    mu = float(d_t[j])
    q = _truncnorm_quantile(1.0 - size, (vlo - mu) / sigmabar, (vup - mu) / sigmabar)
    crit = max(0.0, mu + q * sigmabar)
    return bool(max_moment + mu > crit)


# ---------------------------------------------------------------------------
#  Delta^RM confidence set
# ---------------------------------------------------------------------------


def accept_polyhedron(
    betahat: np.ndarray,
    sigma: np.ndarray,
    n_pre: int,
    n_post: int,
    l_vec: np.ndarray,
    a: np.ndarray,
    d: np.ndarray,
    alpha: float,
    hybrid: str,
    kappa: float,
    grid: np.ndarray,
    seed: int = 0,
    skip: Optional[np.ndarray] = None,
    flci: Optional[Tuple[np.ndarray, float]] = None,
    nonuis_post_rows_only: bool = False,
) -> np.ndarray:
    """Acceptance vector over ``grid`` of ``theta = l' tau_post`` under one
    polyhedral restriction ``{delta : A delta <= d}``.

    One post-treatment period: HonestDiD's ``.APR_computeCI_NoNuis`` (with
    ``nonuis_post_rows_only`` the rows of ``A`` that do not involve the post
    period are dropped first, as the relative-magnitude families do).
    Several: ``.ARP_computeCI`` on the rows that involve a post period
    (``postPeriodMomentsOnly``). ``hybrid`` is ``"ARP"`` (conditional),
    ``"LF"`` or ``"FLCI"``; for ``"FLCI"``, ``flci = (flci_l, half_length)``
    is the level-``kappa`` FLCI's affine estimator over all periods and its
    half-length.

    Points flagged in ``skip`` are already accepted by another piece of a
    union and are not re-tested (their entry here is left at 0): the union's
    acceptance vector is unchanged, and the test count falls sharply.
    """
    if skip is None:
        skip = np.zeros(grid.size, dtype=bool)
    a = np.asarray(a, dtype=float)
    d = np.asarray(d, dtype=float)
    post_cols = slice(n_pre, n_pre + n_post)
    accept = np.zeros(grid.size)
    if n_post == 1:
        if nonuis_post_rows_only:
            keep = a[:, -1] != 0
            a, d = a[keep], d[keep]
        lf_cv = None
        if hybrid == "LF":
            lf_cv = _least_favorable_cv(None, a @ sigma @ a.T, kappa, seed=seed)
        e_post = np.zeros(betahat.size)
        e_post[n_pre] = 1.0
        for i, theta in enumerate(grid):
            if skip[i]:
                continue
            reject = _test_no_nuisance(
                betahat - e_post * theta,
                sigma,
                a,
                d,
                alpha,
                hybrid,
                lf_cv,
                kappa,
                flci=flci,
            )
            accept[i] = 0.0 if reject else 1.0
        return accept

    rows = np.flatnonzero(np.any(a[:, post_cols] != 0, axis=1))
    gamma_mat = _construct_gamma(l_vec)
    a_gi = a[:, post_cols] @ np.linalg.inv(gamma_mat)
    a_one, a_rest = a_gi[:, 0], a_gi[:, 1:]
    y_all = a @ betahat - d
    sigma_y = a @ sigma @ a.T
    x_arp = a_rest[rows]
    sigma_arp = sigma_y[np.ix_(rows, rows)]
    # X and sigma do not move with theta, so neither does the dual polytope.
    verts = _polytope_vertices(np.column_stack([np.sqrt(np.diag(sigma_arp)), x_arp]))
    lf_cv = None
    if hybrid == "LF":
        lf_cv = _least_favorable_cv(x_arp, sigma_arp, kappa, seed=seed, vertices=verts)
    if hybrid == "FLCI":
        # HonestDiD's vbar minimises ||flci_l - A' vbar||^2 (a CVXR solve).
        # The test depends on vbar only through A' vbar, the projection of
        # flci_l on the row space of A, which every minimiser shares.
        vbar = _lstsq(a.T, np.asarray(flci[0], dtype=float), rcond=None)[0]
        half = float(flci[1])
        v_d = float(vbar @ d)
        v_one = float(vbar @ a_one)
    for i, theta in enumerate(grid):
        if skip[i]:
            continue
        y_full = y_all - a_one * theta
        fl = None
        if hybrid == "FLCI":
            shift = (1.0 - v_one) * theta
            dbar = np.array([half - v_d + shift, half + v_d - shift])
            fl = (vbar, dbar, y_full, sigma_y, rows)
        reject = conditional_test(
            y_full[rows],
            x_arp,
            sigma_arp,
            alpha,
            hybrid,
            lf_cv,
            kappa,
            vertices=verts,
            flci=fl,
        )
        accept[i] = 0.0 if reject else 1.0
    return accept


#: The grid inversion lives in :mod:`._arp_sets`; these names resolve there so
#: ``from statspai.did._arp import rm_confidence_set`` keeps working.
_MOVED_TO_SETS = frozenset({"union_confidence_set", "rm_confidence_set", "_ci_fixed_s"})


def __getattr__(name: str):
    if name in _MOVED_TO_SETS:
        from . import _arp_sets

        return getattr(_arp_sets, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
