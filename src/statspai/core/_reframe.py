"""Fit on ordinary columns, report in the units the user gave.

A likelihood or a least-squares criterion does not depend on the units or the
origin of a regressor, but the arithmetic does. With total assets in yuan
(1e12) or a Unix timestamp in seconds (1.7e9) among the regressors, the
information matrix loses all its digits, a stopping rule on the coefficients
is met at the first step, and a start value of zero is the wrong place.

:func:`reframe` brings such columns to mean zero and unit size and keeps the
linear map back::

    f = reframe(X, intercept=0)
    gamma, V = fit(f.Z)
    beta, V = f.coef(gamma), f.vcov(V)

A design whose columns are all of ordinary size is returned as it is, so that
its results do not change by a single bit.

Columns can also be too close to each other: the powers of a calendar year, or
two measurements that differ in the sixth digit. The information matrix holds
the square of the condition number of the design, so its inverse is off by
about 1e-16 over the share of a column that the others leave. With
``rotate=True`` such a design is fitted on columns that are uncorrelated, each
one cleared of those before it, and mapped back in the same way.
"""

from __future__ import annotations

from typing import Any, Optional, Sequence, Tuple, Union

import numpy as np

from ._collinear import CLOSE, uncorrelated_basis
from ._units import binary_scale

#: a column whose size is within these limits keeps its units
_LOW, _HIGH = 2.0**-13, 2.0**17
#: a column whose mean is beyond this multiple of its spread is centred
_FAR = 2.0**10

#: every column centred, the units as in the default
CENTRE_ALL = (_LOW, _HIGH, 0.0)

#: the limits for a search that is not Newton's method
NARROW = (2.0**-4, 2.0**4, 2.0**4)


class Frame:
    """``Z = (X - centre) / size``, with the maps of what is fitted on ``Z``.

    ``intercept`` is the position of the constant that takes up the centring,
    or None when the model takes it up elsewhere (cut-points, conditioning)
    or when nothing was centred. With ``turn``, a k x k matrix, ``Z`` is the
    above times ``turn``.
    """

    def __init__(
        self,
        X: np.ndarray,
        centre: np.ndarray,
        size: np.ndarray,
        intercept: Optional[int],
        turn: Optional[np.ndarray] = None,
    ):
        self.centre, self.size, self.turn = centre, size, turn
        self.changed = bool(
            np.any(centre != 0) or np.any(size != 1) or turn is not None
        )
        self.Z = self.apply(X)
        k = X.shape[1]
        #: ``beta = T @ gamma``
        self.T = np.diag(1.0 / size)
        if intercept is not None and k:
            self.T[intercept] -= centre / size / float(X[0, intercept])
        if turn is not None:
            self.T = self.T @ turn

    def apply(self, X: np.ndarray) -> np.ndarray:
        """New rows of the raw design in the frame of the fit."""
        if not self.changed:
            return X
        Z = np.asarray((X - self.centre) / self.size)
        return Z if self.turn is None else np.asarray(Z @ self.turn)

    def map(self, k: int, blocks: int, cuts: int) -> np.ndarray:
        """The matrix that :meth:`coef` applies: ``blocks`` copies of the
        coefficients, ``cuts`` cut-points of an ordered model (which take up
        the centring), then parameters that have no units."""
        p = self.T.shape[0]
        out = np.eye(k)
        for b in range(blocks):
            out[b * p : (b + 1) * p, b * p : (b + 1) * p] = self.T
        shift = self.centre / self.size
        if self.turn is not None:
            shift = shift @ self.turn
        out[blocks * p : blocks * p + cuts, :p] += shift
        return out

    def coef(self, gamma: Any, blocks: int = 1, cuts: int = 0) -> np.ndarray:
        """Coefficients on ``X`` from those on ``Z``."""
        fitted: np.ndarray = np.asarray(gamma, dtype=float)
        if not self.changed:
            return fitted
        out: np.ndarray = self.map(fitted.shape[0], blocks, cuts) @ fitted
        return out

    def vcov(self, V: Any, blocks: int = 1, cuts: int = 0) -> np.ndarray:
        """Covariance on ``X`` from that on ``Z``."""
        fitted: np.ndarray = np.asarray(V, dtype=float)
        if not self.changed:
            return fitted
        T = self.map(fitted.shape[0], blocks, cuts)
        out: np.ndarray = T @ fitted @ T.T
        return out

    def scores(self, S: Any, blocks: int = 1, cuts: int = 0) -> np.ndarray:
        """Per-observation scores with respect to the coefficients on ``X``."""
        fitted: np.ndarray = np.asarray(S, dtype=float)
        if not self.changed:
            return fitted
        T = self.map(fitted.shape[1], blocks, cuts)
        out: np.ndarray = np.linalg.solve(T.T, fitted.T).T
        return out

    def hessian(self, H: Any, blocks: int = 1, cuts: int = 0) -> np.ndarray:
        """Hessian with respect to the coefficients on ``X``."""
        fitted: np.ndarray = np.asarray(H, dtype=float)
        if not self.changed:
            return fitted
        back = np.linalg.inv(self.map(fitted.shape[0], blocks, cuts))
        out: np.ndarray = back.T @ fitted @ back
        return out


def centred(X: Any, far: float = NARROW[2]) -> Frame:
    """Columns far from zero centred, all units kept.

    For estimators that already bring the columns to ordinary size
    (``core._units.column_scales``) but leave a calendar year beside the
    constant. Nothing is centred in a design without one. ``far=0`` centres
    every column, for a search with bounds on the constant: they are then
    bounds on the index at the mean and not at the origin.
    """
    return reframe(X, "find", (0.0, np.inf, far))


def joint_map(k: int, blocks: Sequence[Tuple[int, Frame]]) -> Optional[np.ndarray]:
    """``T`` with ``theta = T @ theta_fitted`` for several frames in one vector.

    ``blocks`` holds the position of the first coefficient of each frame.
    None when no frame changed anything.
    """
    if not any(frame.changed for _, frame in blocks):
        return None
    out = np.eye(k)
    for at, frame in blocks:
        p = frame.T.shape[0]
        out[at : at + p, at : at + p] = frame.T
    return out


def reframe(
    X: Any,
    intercept: Union[int, str, None] = None,
    limits: Tuple[float, float, float] = (_LOW, _HIGH, _FAR),
    rotate: bool = False,
) -> Frame:
    """The :class:`Frame` of a design matrix.

    Parameters
    ----------
    X : ndarray, shape (n, k)
    intercept : int, "find", "absorbed" or None
        Position of the constant column; ``"find"`` looks for one;
        ``"absorbed"`` says that the model takes up a shift of the regressors
        without a coefficient on a constant (cut-points, a partial or
        conditional likelihood). With None no column is centred.
    limits : (low, high, far)
        Columns with a root mean square between ``low`` and ``high`` and a
        mean within ``far`` standard deviations of zero keep their units. The
        defaults suit linear algebra and Newton's method, which are exact
        well beyond them. A gradient search from zero, or a stopping rule on
        the coefficients, wants :data:`NARROW`.
    rotate : bool, default False
        Make the columns uncorrelated when they are close to collinear (the
        smallest eigenvalue of their correlation matrix at most
        ``_collinear.CLOSE``). For callers that use nothing but ``Z`` and the maps.

    Examples
    --------
    >>> import numpy as np
    >>> from statspai.core._reframe import reframe
    >>> t = 1.7e9 + np.arange(5.0)
    >>> f = reframe(np.column_stack([np.ones(5), t]), intercept=0)
    >>> f.Z[:, 1].tolist()
    [-2.0, -1.0, 0.0, 1.0, 2.0]
    >>> bool(np.isclose(f.coef([3.0, 1.0])[0], 3.0 - 1.7e9 - 2.0))
    True
    """
    X = np.asarray(X, dtype=float)
    n, k = X.shape
    centre, size = np.zeros(k), np.ones(k)
    if n == 0 or k == 0 or not np.all(np.isfinite(X)):
        return Frame(X, centre, size, None)
    mean, top = X.mean(axis=0), np.abs(X).max(axis=0)
    sd = X.std(axis=0)
    constant = sd <= 1e-12 * top
    at: Optional[int] = None
    if intercept == "find":
        found = np.flatnonzero(constant & (top > 0))
        at = int(found[0]) if found.size else None
    elif isinstance(intercept, (int, np.integer)):
        at = int(intercept)
    if at is not None or intercept == "absorbed":
        far = ~constant & (np.abs(mean) > limits[2] * sd)
        centre[far] = mean[far]
    left = np.sqrt(np.mean((X - centre) ** 2, axis=0)) if np.any(centre) else None
    rms = np.sqrt(np.mean(X * X, axis=0)) if left is None else left
    odd = ~constant & ((rms < limits[0]) | (rms > limits[1]))
    size[odd] = binary_scale(rms[odd])
    if rotate and k > 1:
        free = np.flatnonzero(~constant)
        takes_shift = at is not None or intercept == "absorbed"
        origin = mean[free] if takes_shift else np.zeros(free.size)
        if _plainly_apart(X, free, origin, np.hypot(sd, mean * (not takes_shift))):
            return Frame(X, centre, size, at)
        turn = uncorrelated_basis(X[:, free] - origin)
        if turn is not None:
            centre[free] = origin
            whole = np.eye(k)
            whole[np.ix_(free, free)] = turn
            return Frame(X, centre, np.ones(k), at, whole)
    return Frame(X, centre, size, at)


def _plainly_apart(
    X: np.ndarray, free: np.ndarray, origin: np.ndarray, rms: np.ndarray
) -> bool:
    """Whether some of the rows already show that no column is close to others.

    The cross-product of all rows exceeds that of a part of them by a positive
    semi-definite matrix, so its smallest eigenvalue is at least as large.
    This spares an ordinary design the pass over every row.
    """
    n = X.shape[0]
    step = n // 4096
    if free.size < 2 or step < 2:
        return free.size < 2
    part = (X[::step][:, free] - origin) / (rms[free] * np.sqrt(n))
    gram = part.T @ part
    return bool(np.all(np.isfinite(gram)) and np.linalg.eigvalsh(gram)[0] > CLOSE)
