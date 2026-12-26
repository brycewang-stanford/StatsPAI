"""Zero-inflated count models whose inflation part has no finite estimate.

The likelihood of a zero-inflated model can keep rising while some inflation
coefficients run off: the regressors separate part of the sample, whose
probability of a structural zero goes to one (rows that are all zeros) or to
zero (rows without excess zeros). There is then no maximum, only a supremum
at infinity, and what an optimiser returns is the point where it gave up. The
count coefficients and the robust standard errors moved with that point, by
6e-5 and 9e-4 across platforms on Cameron and Trivedi's data.

The supremum itself is an ordinary maximum of a smaller model. With the
separated rows at their limits the log likelihood of row ``i`` is

* 0 where the structural-zero probability is one (``y = 0`` there),
* the count density ``log f(y)`` where it is zero,
* the zero-inflated ``log(pi + (1 - pi) f(0))`` or ``log((1 - pi) f(y))`` in
  the remaining rows,

in the count coefficients and in those combinations of the inflation
coefficients that the remaining rows identify. :func:`limit_fit` finds which
rows are separated, maximises that model by Newton's method and returns
estimates that depend on the data only.

**Which rows.** The indices ``z'g`` at the optimiser's last point say which
rows have run off. For a threshold ``c`` the rows with ``|z'g| <= c`` stay in
the zero-inflated part; the directions ``d`` that leave their indices alone
(``z'd = 0``) are the candidates, and one that sends every other row to the
side its index points to makes the candidate limit model. Several thresholds
are tried, the likelihoods decide between them, and a limit is accepted only
if it is at least as high as the point the optimiser reached and no finite
point on the way to it, or beside that way, is higher; otherwise the search
goes on from the higher point. When the inflation part can tell every zero from
every positive count no search is needed (:func:`_split`).

The likelihood can still have several maxima, as that of any zero-inflated
model. With few zeros and many inflation regressors, separating one or two
extreme zeros is a maximum of its own, and which is found depends on the search.

**What is reported for a coefficient that has no finite estimate.** Its place
on the ray ``g0 + t d`` to the limit, with ``d`` the direction of largest
margin (the shortest vector with ``|z'd| >= 1`` in every separated row, which
is unique) and ``t`` the smallest value at which every separated row has
``|z'g| >= 30``, a probability within 1e-13 of its limit. The numbers are a
convention, but the same one on every machine.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, List, Optional, Sequence, Tuple

import numpy as np
from scipy import special

from ..core._vcov import ml_vcov
from ._nb_loglik import nb2_size_derivatives, nb_log_pmf, nb_log_pmf_zero
from ._optim_helpers import inverse_information, newton_convergence, se_from_vcov

__all__ = ["ZILimit", "limit_fit"]

#: thresholds on ``|z'g|`` that sort rows into finite and separated ones
_THRESHOLDS = (0.0, 1.0, 2.0, 3.0, 5.0, 8.0, 12.0, 17.0, 23.0, 30.0)
#: index of the nearest separated row at the reported point
_MARGIN = 30.0
#: standard error reported along a direction without information, for a
#: regressor scaled to a largest value of one
_NO_INFORMATION_SE = 1e6
#: a candidate limit whose likelihood starts this far below the optimiser's
#: is not the limit it was running to
_SCREEN = 0.1
#: smallest eigenvalue of the scaled inflation information above which the
#: fit is an ordinary interior maximum
_FLAT_INFORMATION = 1e-3
_RANK_TOL = 1e-9
#: a search of the finite model stops when a step gains less than this: along
#: a separating direction each further step only moves the index by one
_CLIMBED = 1e-8

#: Overdispersion ``alpha * mean(mu)`` below which the NB2 dispersion is
#: taken to sit at its boundary alpha = 0 (the variance exceeds the Poisson
#: variance by less than 0.01%). There the information about ln(alpha) is
#: nil and the log likelihood is evaluated as a difference of log-gamma
#: values near 1/alpha, so inverting the full Hessian returns rounding noise
#: whose sign depends on the platform's BLAS: NaN on Linux and macOS, a
#: finite number on Windows (seen on CI, 2026-10-17).
_DISPERSION_BOUNDARY = 1e-4
_LN_ALPHA_FLOOR_FACTOR = 1e-2


@dataclass
class ZILimit:
    """The limit fit, in the parameter order ``(b, g[, ln alpha])``."""

    theta: np.ndarray
    vcov: np.ndarray
    #: covariance of the estimable part alone: zero along the directions
    #: without a finite estimate, for the variance of predictions
    vcov_estimable: np.ndarray
    se: np.ndarray
    llobs: np.ndarray
    converged: bool
    at_boundary: bool
    #: coefficients without a finite estimate (inflation part) or without
    #: any information (count part)
    unbounded: np.ndarray
    n_certain: int
    n_empty: int
    n_pure: int
    n_mixed: int


@dataclass
class _Face:
    """Rows and parameter combinations of one candidate limit model."""

    certain: np.ndarray  # structural-zero probability one
    mixed: np.ndarray  # zero-inflated rows
    basis_x: np.ndarray  # b = basis_x @ free count parameters
    null_x: np.ndarray
    basis_z: np.ndarray  # g = basis_z @ free inflation parameters + ray
    null_z: np.ndarray
    ray: np.ndarray


# ---------------------------------------------------------------------------
# Likelihood in the two indices
# ---------------------------------------------------------------------------


def _log_expit(z: np.ndarray) -> np.ndarray:
    """``log(expit(z))`` without overflow; complex-step safe.

    ``1 / (1 + exp(-z))`` overflows once ``-z`` passes ~709, and one
    overflowing row turns the whole complex-step Hessian into NaN. That
    happens whenever a binary-part coefficient runs off under
    quasi-complete separation.
    """
    neg = np.real(z) < 0
    return np.asarray(np.where(neg, z, 0.0) - np.log1p(np.exp(np.where(neg, z, -z))))


def _logaddexp(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """``log(exp(a) + exp(b))``; complex-step safe (``np.logaddexp`` is not)."""
    a_big = np.real(a) >= np.real(b)
    hi = np.where(a_big, a, b)
    lo = np.where(a_big, b, a)
    return np.asarray(hi + np.log1p(np.exp(lo - hi)))


def _log_count(
    y: np.ndarray, eta: np.ndarray, lna: Any, nb: bool
) -> Tuple[np.ndarray, np.ndarray]:
    """``log f(y)`` and ``log f(0)`` of the count part; complex-step safe."""
    mu = np.exp(eta)
    if nb:
        m = np.exp(-lna)
        return nb_log_pmf(y, mu, m), nb_log_pmf_zero(mu, m)
    return y * eta - mu - special.gammaln(y + 1.0), -mu


def _row_loglik(
    y: np.ndarray, eta: np.ndarray, zeta: np.ndarray, lna: Any, nb: bool, mixed: Any
) -> np.ndarray:
    """Log likelihood of rows that are not certain zeros. ``mixed`` marks the
    zero-inflated ones; in the others the structural probability is zero."""
    log_f, log_f0 = _log_count(y, eta, lna, nb)
    log_1mpi = _log_expit(-zeta)
    inflated = np.where(
        y == 0, _logaddexp(_log_expit(zeta), log_1mpi + log_f0), log_1mpi + log_f
    )
    return np.asarray(np.where(mixed, inflated, log_f))


def _count_derivatives(
    y: np.ndarray, eta: np.ndarray, lna: Any, nb: bool
) -> Tuple[np.ndarray, ...]:
    """Derivatives of ``log f(y)`` in the index ``eta`` and in ``a = ln(alpha)``:
    first ``(eta, a)``, second ``(eta eta, eta a, a a)``."""
    mu = np.exp(eta)
    if not nb:
        none = np.zeros_like(mu)
        return y - mu, none, -mu, none, none
    m = np.exp(-lna)
    share = 1.0 / (m + mu)
    by_m, by_mm = nb2_size_derivatives(y, mu, m)
    return (
        m * (y - mu) * share,
        -m * by_m,
        -m * mu * (m + y) * share**2,
        -m * mu * (y - mu) * share**2,
        m * by_m + m * m * by_mm,
    )


def _row_derivatives(
    y: np.ndarray,
    eta: np.ndarray,
    zeta: np.ndarray,
    lna: Any,
    nb: bool,
    mixed: np.ndarray,
) -> Tuple[List[np.ndarray], List[List[np.ndarray]]]:
    """First and second derivatives of :func:`_row_loglik` in ``x'b``, ``z'g``
    and ``ln(alpha)``, in closed form.

    A zero-inflated zero is a mixture, ``log(pi + (1 - pi) f(0))``. With ``q``
    the probability that it is structural given ``y = 0``, its derivative in
    ``z'g`` is ``q - pi``, that in ``log f(0)`` is ``1 - q``, and the second
    derivatives add ``q (1 - q)`` terms.
    """
    c, ca, cc, cca, caa = _count_derivatives(y, eta, lna, nb)
    pi = special.expit(zeta)
    spread = pi * (1.0 - pi)
    log_f0 = _log_count(np.zeros_like(y), eta, lna, nb)[1]
    zero = mixed & (y == 0)
    q = np.where(zero, special.expit(zeta - log_f0), 0.0)
    t = q * (1.0 - q)
    keep = 1.0 - q  # one in every row that is not a zero-inflated zero
    first = [keep * c, np.where(mixed, q - pi, 0.0), keep * ca]
    in_eta = keep * cc + t * c * c
    in_a = keep * caa + t * ca * ca
    cross = keep * cca + t * c * ca
    in_zeta = np.where(mixed, t - spread, 0.0)
    second = [
        [in_eta, -t * c, cross],
        [-t * c, in_zeta, -t * ca],
        [cross, -t * ca, in_a],
    ]
    return first, second


class _Model:
    """One limit model (or, with every row mixed, the model itself).

    The log likelihood of a row depends on the parameters through ``x'b``,
    ``z'g`` and ``ln alpha`` only; the scores and the Hessian are the
    derivatives in those three numbers times the designs.
    """

    def __init__(
        self,
        y: np.ndarray,
        X: np.ndarray,
        Z: np.ndarray,
        nb: bool,
        face: _Face,
        held_lna: Optional[float] = None,
    ) -> None:
        self.nb = nb
        self.face = face
        self.held = held_lna
        active = ~face.certain
        self.active = active
        self.y = np.asarray(y, dtype=float)[active]
        self.mixed = face.mixed[active]
        self.D = [
            X[active] @ face.basis_x,
            np.where(self.mixed[:, None], Z[active] @ face.basis_z, 0.0),
        ]
        self.kx, self.kz = self.D[0].shape[1], self.D[1].shape[1]
        self.free_lna = nb and held_lna is None
        self.size = self.kx + self.kz + int(self.free_lna)

    def split(self, psi: np.ndarray) -> Tuple[np.ndarray, np.ndarray, Any]:
        eta = self.D[0] @ psi[: self.kx]
        zeta = self.D[1] @ psi[self.kx : self.kx + self.kz]
        lna: Any = 0.0
        if self.nb:
            lna = self.held if self.held is not None else psi[-1]
        return eta, zeta, lna

    def rows(self, psi: np.ndarray) -> np.ndarray:
        eta, zeta, lna = self.split(np.asarray(psi, dtype=float))
        with np.errstate(all="ignore"):
            return _row_loglik(self.y, eta, zeta, lna, self.nb, self.mixed)

    def total(self, psi: np.ndarray) -> float:
        value = float(np.sum(self.rows(psi)))
        return value if np.isfinite(value) else -np.inf

    def derivatives(self, psi: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """``(n, k)`` scores and the Hessian of the total."""
        eta, zeta, lna = self.split(np.asarray(psi, dtype=float))
        with np.errstate(all="ignore"):
            s, W = _row_derivatives(self.y, eta, zeta, lna, self.nb, self.mixed)
        designs = self.D + ([np.ones((len(self.y), 1))] if self.free_lna else [])
        S = np.hstack([d * v[:, None] for d, v in zip(designs, s)])
        p = range(len(designs))
        H = np.block(
            [[designs[i].T @ (designs[j] * W[i][j][:, None]) for j in p] for i in p]
        )
        return S, 0.5 * (H + H.T)

    def reach(self, step: np.ndarray) -> float:
        """Largest move of an index (or of ``ln alpha``) under ``step``."""
        eta, zeta = self.D[0] @ step[: self.kx], self.D[1] @ step[self.kx :][: self.kz]
        far = max(np.max(np.abs(eta), initial=0.0), np.max(np.abs(zeta), initial=0.0))
        return float(max(far, abs(step[-1])) if self.free_lna else far)


def _newton(
    model: _Model,
    psi: np.ndarray,
    stop: Optional[Callable[[np.ndarray], bool]] = None,
    gain: float = 0.0,
    maxiter: int = 100,
    tol: float = 1e-11,
) -> Tuple[np.ndarray, float]:
    """Newton's method for a maximum: the curvature is made negative definite
    where it is not, no index moves by more than 5 in a step, and the step is
    halved until the likelihood does not fall. Stops early once a step
    promises to raise the log likelihood by less than ``gain``."""
    psi = np.asarray(psi, dtype=float).copy()
    ll = model.total(psi)
    if model.size == 0 or not np.isfinite(ll):
        return psi, ll
    for _ in range(maxiter):
        S, H = model.derivatives(psi)
        g = S.sum(axis=0)
        if not (np.all(np.isfinite(g)) and np.all(np.isfinite(H))):
            break
        d = np.sqrt(np.maximum(np.abs(np.diag(H)), 1e-300))
        values, vectors = np.linalg.eigh(-H / np.outer(d, d))
        values = np.maximum(np.abs(values), 1e-12 * np.max(np.abs(values)))
        step = (vectors @ ((vectors.T @ (g / d)) / values)) / d
        promised = 0.5 * float(g @ step)
        step = step * min(1.0, 5.0 / max(model.reach(step), 1e-300))
        for _halving in range(40):
            trial = psi + step
            ll_new = model.total(trial)
            if ll_new >= ll - 1e-12 * abs(ll):
                break
            step = step / 2.0
        else:
            break
        psi, ll = trial, ll_new
        if stop is not None and stop(psi):
            break
        if promised < gain:
            break
        if np.max(np.abs(step)) < tol * (1.0 + np.max(np.abs(psi))):
            break
    return psi, ll


# ---------------------------------------------------------------------------
# Candidate limits
# ---------------------------------------------------------------------------


def _row_space(M: np.ndarray, scale: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Bases of the coefficient combinations the rows of ``M`` identify and
    of those they do not.

    ``M @ first`` has orthogonal columns of mean square one, so that Newton's
    method works in units free of the regressors' location and scale. The
    second basis is orthonormal for regressors divided by ``scale``.
    """
    k = M.shape[1]
    m = M.shape[0]
    if m == 0:
        return np.zeros((k, 0)), np.diag(1.0 / scale)
    R = np.linalg.qr(M / scale, mode="r")
    _, sv, Vt = np.linalg.svd(R)
    sv = np.append(sv, np.zeros(k - len(sv)))
    top = float(sv[0]) if k else 0.0
    rank = int(np.sum(sv > _RANK_TOL * max(top, 1e-300)))
    null = Vt[rank:].T
    null = np.where(np.abs(null) < 1e-12, 0.0, null)
    basis = Vt[:rank].T / sv[:rank] * np.sqrt(m)
    return basis / scale[:, None], null / scale[:, None]


def _largest_margin(A: np.ndarray) -> Optional[np.ndarray]:
    """The shortest ``u`` with ``A u >= 1``, or ``None`` when there is none.

    The dual active-set method of Goldfarb and Idnani for this quadratic
    program. It starts at ``u = 0`` and takes in the row violated most, letting
    go of rows that stop binding on the way. ``None`` means that a violated row
    is a non-positive combination of the binding ones, so no step helps.

    Rows that agree up to rounding are common (regressors with few values) and
    harmless here: once one of them binds, the others are not violated. They
    are not harmless in non-negative least squares, the textbook route: the
    routine of scipy 1.15 stops early on them, on some machines only.
    """
    norm = np.linalg.norm(A, axis=1)
    if not (np.all(np.isfinite(norm)) and np.min(norm) > 0.0):
        return None
    N, b = A / norm[:, None], 1.0 / norm
    u = np.zeros(A.shape[1])
    binding: List[int] = []
    force = np.zeros(0)  # multipliers of the binding rows
    for _ in range(100 * (A.shape[1] + 1)):
        slack = N @ u - b
        rounding = 1e-14 * (float(np.max(np.abs(u))) + b)
        slack = np.where(slack < -(1e-9 * b + rounding), slack, 0.0)
        p = int(np.argmin(slack))
        if slack[p] == 0.0:
            break
        push = 0.0
        while True:
            active = N[binding].T
            r = np.linalg.lstsq(active, N[p], rcond=1e-13)[0]
            z = N[p] - active @ r
            z = z - active @ np.linalg.lstsq(active, z, rcond=1e-13)[0]
            room = float(z @ z)
            full = np.inf
            if len(binding) < A.shape[1] and room > 1e-20:
                full = float(b[p] - N[p] @ u) / room
            ratio = np.full(len(r), np.inf)
            np.divide(force, r, out=ratio, where=r > 1e-12)
            part = float(np.min(ratio, initial=np.inf))
            step = min(full, part)
            if not np.isfinite(step):
                return None
            if np.isfinite(full):
                u = u + step * z
            force, push = force - step * r, push + step
            if full <= part:
                binding.append(p)
                force = np.append(force, push)
                break
            leave = int(np.argmin(ratio))
            del binding[leave]
            force = np.delete(force, leave)
    else:
        return None
    # the binding rows say what u is; solve for it once more, from them alone
    u = np.asarray(
        np.linalg.lstsq(A[binding], np.ones(len(binding)), rcond=1e-13)[0], dtype=float
    )
    return u if float(np.min(A @ u)) > 1.0 - 1e-6 else None


def _candidates(
    y: np.ndarray, X: np.ndarray, Z: np.ndarray, zeta: np.ndarray
) -> List[_Face]:
    """Limit models the indices ``zeta`` point to, the one with the most
    separated rows first."""
    scale_x, scale_z = _scales(X), _scales(Z)
    faces: List[_Face] = []
    seen = set()
    for c in _THRESHOLDS:
        basis, null = _row_space(Z[np.abs(zeta) <= c], scale_z)
        if null.shape[1] == 0:
            break  # more rows identify no fewer combinations
        A = Z @ null
        separated = np.max(np.abs(A), axis=1) > 1e-8
        # rows with a large index that the null directions leave alone
        mixed = ~separated
        if np.any(mixed & (np.abs(zeta) > c)):
            basis, _ = _row_space(Z[mixed], scale_z)
            if basis.shape[1] + null.shape[1] != Z.shape[1]:
                continue
        side = np.where(zeta > 0, 1.0, -1.0)
        certain = separated & (side > 0)
        if not np.any(separated) or np.any(y[certain] > 0):
            continue
        key = (mixed.tobytes(), certain.tobytes())
        if key in seen:
            continue
        seen.add(key)
        u = _largest_margin(A[separated] * side[separated, None])
        if u is None:
            continue
        basis_x, null_x = _row_space(X[~certain], scale_x)
        faces.append(_Face(certain, mixed, basis_x, null_x, basis, null, null @ u))
    return faces


def _scales(M: np.ndarray) -> np.ndarray:
    top = np.max(np.abs(M), axis=0)
    return np.asarray(np.where(top > 0, top, 1.0), dtype=float)


def _held_ln_alpha(mean_mu: float) -> float:
    """Where ``ln(alpha)`` is held for a fit with the dispersion at zero."""
    floor = _DISPERSION_BOUNDARY * _LN_ALPHA_FLOOR_FACTOR
    return float(np.log(floor / max(mean_mu, 1e-300)))


@dataclass
class _Fit:
    face: _Face
    model: _Model
    psi: np.ndarray
    ll: float
    theta: np.ndarray
    lna: float
    at_boundary: bool


def _start(model: _Model, X: np.ndarray, Z: np.ndarray, theta: np.ndarray) -> Any:
    """Coordinates of ``theta`` in the free parameters of ``model``."""
    kx = X.shape[1]
    act, mix = model.active, model.face.mixed
    parts = [
        model.D[0].T @ (X[act] @ theta[:kx]) / max(int(act.sum()), 1),
        model.D[1][model.mixed].T
        @ (Z[mix] @ theta[kx : kx + Z.shape[1]])
        / max(int(mix.sum()), 1),
    ]
    if model.free_lna:
        parts.append(theta[-1:])
    return np.concatenate(parts)


def _maximise(
    y: np.ndarray,
    X: np.ndarray,
    Z: np.ndarray,
    nb: bool,
    face: _Face,
    theta: np.ndarray,
    floor: float = -np.inf,
    gain: float = 1e-11,
) -> Optional[_Fit]:
    """Maximum of one limit model, or ``None`` when it starts below ``floor``."""
    model = _Model(y, X, Z, nb, face)
    psi = _start(model, X, Z, theta)
    if not model.total(psi) >= floor:
        return None

    def mean_mu(p: np.ndarray) -> float:
        eta = X @ (face.basis_x @ p[: model.kx])
        return float(np.mean(np.exp(np.clip(eta, -20, 20))))

    def small(p: np.ndarray) -> bool:
        return nb and float(np.exp(p[-1])) * mean_mu(p) < _DISPERSION_BOUNDARY

    psi, ll = _newton(model, psi, stop=small, gain=gain)
    lna = float(psi[-1]) if nb else 0.0
    at_boundary = small(psi)
    if at_boundary:
        # alpha = 0: ln(alpha) is held where the model is its Poisson limit to
        # 1e-6; the second round takes the mean count of the first
        psi = psi[:-1]
        for _ in range(2):
            lna = _held_ln_alpha(mean_mu(psi))
            model = _Model(y, X, Z, nb, face, held_lna=lna)
            psi, ll = _newton(model, psi, gain=gain)
    if not np.isfinite(ll):
        return None
    b = face.basis_x @ psi[: model.kx]
    g = face.basis_z @ psi[model.kx : model.kx + model.kz]
    tail = [np.array([lna])] if nb else []
    return _Fit(face, model, psi, ll, np.concatenate([b, g] + tail), lna, at_boundary)


def _at_margin(Z: np.ndarray, face: _Face, g: np.ndarray, margin: float) -> np.ndarray:
    """``g`` moved along the ray until every separated row has an index of at
    least ``margin`` on its side."""
    rows = ~face.mixed
    side = np.where(face.certain[rows], 1.0, -1.0)
    base, slope = side * (Z[rows] @ g), side * (Z[rows] @ face.ray)
    return np.asarray(g + max(float(np.max((margin - base) / slope)), 0.0) * face.ray)


def _higher_finite_point(
    y: np.ndarray, X: np.ndarray, Z: np.ndarray, nb: bool, fit: _Fit
) -> Optional[np.ndarray]:
    """The best point before the limit when the likelihood is higher there."""
    kx, kz = X.shape[1], Z.shape[1]
    best, bar = None, fit.ll + 1e-10 * (1.0 + abs(fit.ll))
    for margin in (1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0, 13.0, 16.0, 20.0):
        point = fit.theta.copy()
        point[kx : kx + kz] = _at_margin(Z, fit.face, point[kx : kx + kz], margin)
        ll = _loglik(y, X, Z, nb, point)
        if ll > bar:
            best, bar = point, ll
    return best


def _higher_tilted_point(
    y: np.ndarray, X: np.ndarray, Z: np.ndarray, nb: bool, fit: _Fit
) -> Optional[np.ndarray]:
    """A finite point beside the ray that is higher than the limit, if any.

    A limit can be the best along its own ray and not in other directions: with
    no structural zeros anywhere, giving a little probability to the one group
    or tail that has too many zeros may still help. The separated rows are
    tilted along each direction that leaves the other rows alone, and moved out
    until the nearest has a given index. Far out the change in the likelihood
    is a sum over rows of a weight times ``exp(-index)``, which screens the
    directions; the likelihood itself is evaluated for the best few.
    """
    kx, kz = X.shape[1], Z.shape[1]
    rows = ~fit.face.mixed
    if not np.any(rows):
        return None
    side = np.where(fit.face.certain[rows], 1.0, -1.0)
    zeros = np.zeros(int(rows.sum()))
    log_p0 = _log_count(zeros, X[rows] @ fit.theta[:kx], fit.lna, nb)[1]
    p0 = np.exp(np.clip(log_p0, -30.0, 0.0))
    weight = np.where(y[rows] > 0, -1.0, (1.0 - p0) / p0)
    weight = np.where(fit.face.certain[rows], p0 - 1.0, weight)

    g = fit.theta[kx : kx + kz]
    A = side[:, None] * (Z[rows] @ fit.face.null_z)
    units, _ = _row_space(A, _scales(A))
    base, slope = side * (Z[rows] @ g), side * (Z[rows] @ fit.face.ray)
    sizes = np.array([-4.0, -2.0, -1.0, -0.5, 0.5, 1.0, 2.0, 4.0])
    found: List[Tuple[float, np.ndarray]] = []
    for unit in units.T:
        index = base[:, None] + np.outer(A @ unit, sizes)
        for margin in (3.0, 6.0, 10.0):
            move = np.max((margin - index) / slope[:, None], axis=0)
            gains = weight @ np.exp(-(index + np.outer(slope, move)))
            k = int(np.argmax(gains))
            if gains[k] > 0.0:
                step = sizes[k] * (fit.face.null_z @ unit) + move[k] * fit.face.ray
                found.append((float(gains[k]), step))
    best, bar = None, fit.ll + 1e-10 * (1.0 + abs(fit.ll))
    for _gain, step in sorted(found, key=lambda pair: -pair[0])[:5]:
        point = fit.theta.copy()
        point[kx : kx + kz] = g + step
        ll = _loglik(y, X, Z, nb, point)
        if ll > bar:
            best, bar = point, ll
    return best


def _loglik(
    y: np.ndarray, X: np.ndarray, Z: np.ndarray, nb: bool, theta: np.ndarray
) -> float:
    """Log likelihood of the zero-inflated model at a finite point."""
    kx, kz = X.shape[1], Z.shape[1]
    eta, zeta = X @ theta[:kx], Z @ theta[kx : kx + kz]
    everywhere = np.ones(len(y), dtype=bool)
    with np.errstate(all="ignore"):
        return float(np.sum(_row_loglik(y, eta, zeta, theta[-1], nb, everywhere)))


def _best_limit(
    y: np.ndarray, X: np.ndarray, Z: np.ndarray, nb: bool, theta: np.ndarray
) -> Tuple[Optional[_Fit], Optional[np.ndarray]]:
    """The highest limit the point ``theta`` leads to, if any is as high as
    the point itself. Of equal ones, that with the most separated rows: the
    others are still on their way to it. When there is none, the second value
    is a finite point that is higher than one of the limits tried."""
    kx = X.shape[1]
    ll = _loglik(y, X, Z, nb, theta)
    zeta = Z @ theta[kx : kx + Z.shape[1]]
    fits: List[_Fit] = []
    passed_by: List[float] = []
    escape: Optional[np.ndarray] = None
    for face in _candidates(y, X, Z, zeta):
        fit = _maximise(y, X, Z, nb, face, theta, floor=ll - _SCREEN)
        if fit is None:
            continue
        reached = ll
        if fit.at_boundary:
            # ln(alpha) is held in the limit fit: compare at the same value
            reached = _loglik(y, X, Z, nb, np.append(theta[:-1], fit.lna))
        if fit.ll < reached - 1e-10 * (1.0 + abs(reached)):
            continue
        if any(abs(fit.ll - v) <= 1e-9 * (1.0 + abs(v)) for v in passed_by):
            continue  # the same limit, approached with fewer rows separated
        higher = _higher_finite_point(y, X, Z, nb, fit)
        if higher is None:
            fits.append(fit)
        else:
            passed_by.append(fit.ll)
            escape = higher if escape is None else escape
    if not fits:
        return None, escape
    top = max(f.ll for f in fits)
    best = next(f for f in fits if f.ll >= top - 1e-9 * (1.0 + abs(top)))
    beside = _higher_tilted_point(y, X, Z, nb, best)
    return (best, None) if beside is None else (None, beside)


def _inflation_curvature(model: _Model, psi: np.ndarray) -> float:
    """Smallest eigenvalue of the inflation part's information per row, in
    units free of the regressors' location and scale."""
    if model.kz == 0:
        return np.inf
    H = model.derivatives(psi)[1]
    block = slice(model.kx, model.kx + model.kz)
    info = -H[block, block] / max(int(model.mixed.sum()), 1)
    return float(np.linalg.eigvalsh(info)[0]) if np.all(np.isfinite(info)) else 0.0


def _whole(X: np.ndarray, Z: np.ndarray) -> _Face:
    """The zero-inflated model of all rows, in free parameters."""
    everywhere = np.ones(len(X), dtype=bool)
    basis_x, null_x = _row_space(X, _scales(X))
    basis_z, null_z = _row_space(Z, _scales(Z))
    ray = np.zeros(Z.shape[1])
    return _Face(~everywhere, everywhere, basis_x, null_x, basis_z, null_z, ray)


@dataclass
class _End:
    """Where a search ends: at a limit, or at a finite point."""

    fit: Optional[_Fit]
    theta: np.ndarray
    ll: float
    flat: bool


def _follow(
    y: np.ndarray,
    X: np.ndarray,
    Z: np.ndarray,
    nb: bool,
    theta: np.ndarray,
    rounds: int = 5,
) -> _End:
    """The limit ``theta`` runs to, if any, or the best finite point seen."""
    kx, kz = X.shape[1], Z.shape[1]
    if nb:
        # the search is indifferent to ln(alpha) at the boundary and can leave
        # it at any value; below this one the likelihood no longer changes
        mean_mu = float(np.mean(np.exp(np.clip(X @ theta[:kx], -20, 20))))
        theta = np.append(theta[:-1], max(float(theta[-1]), _held_ln_alpha(mean_mu)))
    ll = _loglik(y, X, Z, nb, theta)
    if not np.isfinite(ll):
        return _End(None, theta, -np.inf, True)
    fit, escape = _best_limit(y, X, Z, nb, theta)
    if fit is None:
        whole = _whole(X, Z)
        model = _Model(y, X, Z, nb, whole)
        if _inflation_curvature(model, _start(model, X, Z, theta)) > _FLAT_INFORMATION:
            return _End(None, theta, ll, False)
        # The search ended on a flat stretch that is not (yet) a limit: it
        # stopped before the separated rows stood out, or beside a higher
        # finite point. Continue from there by Newton's method.
        for _ in range(5):
            begin = theta if escape is None else escape
            further = _maximise(y, X, Z, nb, whole, begin, gain=_CLIMBED)
            if further is None:
                break
            gain = further.ll - ll
            if gain > 0.0:
                theta, ll = further.theta, further.ll
            fit, escape = _best_limit(y, X, Z, nb, further.theta)
            if fit is not None or escape is None or gain <= 1e-10 * (1.0 + abs(ll)):
                break
    # the limit model can itself be running to a limit
    for _ in range(kz):
        if fit is None or fit.model.kz == 0:
            break
        if _inflation_curvature(fit.model, fit.psi) > _FLAT_INFORMATION:
            break
        point = fit.theta.copy()
        point[kx : kx + kz] = _at_margin(Z, fit.face, point[kx : kx + kz], _MARGIN)
        deeper, escape = _best_limit(y, X, Z, nb, point)
        if escape is not None and rounds > 0:
            # a finite point is higher than the limit of the limit: go there
            climbed = _maximise(y, X, Z, nb, _whole(X, Z), escape, gain=_CLIMBED)
            if climbed is not None and climbed.ll > fit.ll + 1e-8 * (1 + abs(fit.ll)):
                return _follow(y, X, Z, nb, climbed.theta, rounds - 1)
        if deeper is None or deeper.face.mixed.sum() >= fit.face.mixed.sum():
            break
        fit = deeper
    return _End(fit, theta, ll if fit is None else fit.ll, True)


def _split(y: np.ndarray, X: np.ndarray, Z: np.ndarray) -> Optional[_Face]:
    """The limit in which every zero is structural, if the inflation part can
    tell zeros from positive counts.

    No finite point does better: a zero contributes at most 0 and a positive
    count at most its log probability under the count part. The limit reaches
    both bounds, so nothing needs to be searched.
    """
    zero = y == 0
    if not np.any(zero):
        return None
    _, null = _row_space(Z[:0], _scales(Z))
    u = _largest_margin((Z @ null) * np.where(zero, 1.0, -1.0)[:, None])
    if u is None:
        return None
    basis_x, null_x = _row_space(X[~zero], _scales(X))
    none = np.zeros(len(y), dtype=bool)
    return _Face(zero, none, basis_x, null_x, np.zeros((Z.shape[1], 0)), null, null @ u)


def _find(
    y: np.ndarray,
    X: np.ndarray,
    Z: np.ndarray,
    nb: bool,
    theta: np.ndarray,
    starts: Sequence[np.ndarray],
) -> _End:
    """Follow ``theta``; if it ended on a flat stretch, also climb from the
    starting points by Newton's method and keep the highest end.

    A quasi-Newton search can leap onto a flat stretch, past a higher maximum
    that Newton's method, whose steps are limited, reaches from the same start.
    """
    split = _split(y, X, Z)
    if split is not None:
        fit = _maximise(y, X, Z, nb, split, theta)
        if fit is not None:
            return _End(fit, fit.theta, fit.ll, True)
    best = _follow(y, X, Z, nb, theta)
    if not best.flat:
        return best
    whole = _whole(X, Z)
    for start in starts:
        begin = np.asarray(start, dtype=float)
        climbed = _maximise(y, X, Z, nb, whole, begin, gain=_CLIMBED)
        if climbed is None or climbed.ll < best.ll - _SCREEN:
            continue
        end = _follow(y, X, Z, nb, climbed.theta)
        if end.ll > best.ll + 1e-8 * (1.0 + abs(best.ll)):
            best = _End(end.fit, end.theta, end.ll, True)
    return best


def _empty_counts(
    y: np.ndarray, X: np.ndarray
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Zeros whose count mean goes to zero, and the direction it does so.

    A category in which every count is zero is the common case: its
    coefficient in the count equation runs to minus infinity whatever the
    inflation part is, since every zero becomes more likely. The rows are the
    ones a direction ``e`` with ``x'e = 0`` at every positive count and
    ``x'e <= 0`` at every zero can lower.
    """
    from scipy import sparse

    from ._separation import _strict_rows

    none = np.zeros(len(y), dtype=bool)
    null = _row_space(X[y > 0], _scales(X))[1]
    if null.shape[1] == 0:
        return none, None
    A = -(X @ null)
    A[np.abs(A) < 1e-9] = 0.0
    zeros = np.flatnonzero(np.any(A != 0.0, axis=1))
    strict = _strict_rows(sparse.csr_matrix(A[zeros]), np.ones(null.shape[1]))
    if strict is None or not np.any(strict):
        return none, None
    empty = none.copy()
    empty[zeros[strict]] = True
    null = _row_space(X[~empty], _scales(X))[1]
    u = _largest_margin(-(X[empty] @ null)) if null.shape[1] else None
    return (none, None) if u is None else (empty, null @ u)


def limit_fit(
    Y: np.ndarray,
    X: np.ndarray,
    Z: np.ndarray,
    theta: np.ndarray,
    *,
    nb: bool,
    robust: str,
    clusters: Any = None,
    starts: Sequence[np.ndarray] = (),
) -> Tuple[Optional[ZILimit], np.ndarray]:
    """The fit at infinity a zero-inflated model is running to.

    Parameters
    ----------
    Y, X, Z : arrays
        Counts and the designs of the count and inflation equations.
    theta : array
        Where the optimiser stopped, ``(b, g)`` or ``(b, g, ln alpha)``.
    nb : bool
        NB2 count part (``theta`` ends in ``ln alpha``) or Poisson.
    robust, clusters
        Kind of covariance matrix, as :func:`~statspai.core._vcov.ml_vcov`.
    starts : sequence of arrays
        The points the search began at, tried again when it ended on a flat
        stretch of the likelihood.

    Returns
    -------
    (limit, start)
        ``limit`` is ``None`` when the model has an ordinary maximum.
        ``start`` is then where to look for it: ``theta`` itself, or a point
        of higher likelihood when ``theta`` was on a flat stretch.
    """
    y = np.asarray(Y, dtype=float)
    theta = np.asarray(theta, dtype=float)
    if not np.any(y > 0) or not np.all(np.isfinite(theta)):
        return None, theta
    empty, fall = _empty_counts(y, X)
    rest = ~empty
    starts = [t for t in starts if np.all(np.isfinite(t))]
    end = _find(y[rest], X[rest], Z[rest], nb, theta, starts)
    fit = end.fit
    if fit is None and fall is None:
        return None, (end.theta if end.flat and np.isfinite(end.ll) else theta)
    if fit is None:
        whole = _whole(X[rest], Z[rest])
        fit = _maximise(y[rest], X[rest], Z[rest], nb, whole, end.theta)
        if fit is None:
            return None, theta
    fit = _maximise(y[rest], X[rest], Z[rest], nb, fit.face, fit.theta, gain=0.0)
    if fit is None:
        return None, theta

    face, model = fit.face, fit.model
    n, kx, kz = len(y), X.shape[1], Z.shape[1]
    size = kx + kz + int(nb)
    out = fit.theta.copy()
    if not np.all(face.mixed):
        out[kx : kx + kz] = _at_margin(Z[rest], face, out[kx : kx + kz], _MARGIN)
    if fall is not None:
        base, slope = -(X[empty] @ out[:kx]), -(X[empty] @ fall)
        out[:kx] += max(float(np.max((_MARGIN - base) / slope)), 0.0) * fall

    # rows of the model that carry information
    active = rest.copy()
    active[rest] = model.active
    S, H = model.derivatives(fit.psi)
    scores = np.zeros((n, model.size))
    scores[active] = S
    V_free = ml_vcov(inverse_information(H), scores, kind=robust, clusters=clusters)
    if robust == "hc1":
        # N/(N - K) counts the coefficients of the model; at the dispersion
        # boundary ln(alpha) is not one of them, as in an ordinary fit
        # (``_nb_standard_errors``)
        V_free = V_free * (n - model.size) / (n - size + int(fit.at_boundary))
    J = np.zeros((size, model.size))
    J[:kx, : model.kx] = face.basis_x
    J[kx : kx + kz, model.kx : model.kx + model.kz] = face.basis_z
    if model.free_lna:
        J[-1, -1] = 1.0
    estimable = J @ V_free @ J.T
    estimable = 0.5 * (estimable + estimable.T)
    if fit.at_boundary:
        estimable[-1, :] = estimable[:, -1] = np.nan
    vcov = estimable.copy()
    unbounded = np.zeros(size, dtype=bool)
    for start, null, M in ((0, face.null_x, X), (kx, face.null_z, Z)):
        stop = start + null.shape[0]
        vcov[start:stop, start:stop] += _NO_INFORMATION_SE**2 * (null @ null.T)
        size_of = np.max(np.abs(null) * _scales(M)[:, None], axis=1, initial=0.0)
        unbounded[start:stop] = size_of > 1e-7
        part = out[start:stop]  # a coefficient off the ray: zero, not rounding
        part[unbounded[start:stop] & (np.abs(part) * _scales(M) < 1e-9)] = 0.0

    llobs = np.zeros(n)
    llobs[active] = model.rows(fit.psi)
    limit = ZILimit(
        theta=out,
        vcov=vcov,
        vcov_estimable=estimable,
        se=se_from_vcov(vcov),
        llobs=llobs,
        converged=bool(model.size == 0 or newton_convergence(S, H)[0]),
        at_boundary=fit.at_boundary,
        unbounded=unbounded,
        n_certain=int(face.certain.sum()),
        n_empty=int(empty.sum()),
        n_pure=int((~face.certain & ~face.mixed).sum()),
        n_mixed=int(face.mixed.sum()),
    )
    return limit, theta
