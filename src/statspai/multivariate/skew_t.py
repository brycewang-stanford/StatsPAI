"""Multivariate skew-t and skew-normal distributions: density, sampling, fit."""

from __future__ import annotations

from typing import Any, List, Literal, Optional, Tuple

import numpy as np
import pandas as pd

from .._dict_result import DictResult
from ..core._linalg import matrix_rank as _matrix_rank
from ..exceptions import ConvergenceWarning, DataInsufficient, MethodIncompatibility

_LOG2PI = float(np.log(2.0 * np.pi))


def _t_logcdf(z: np.ndarray, nu: float) -> np.ndarray:
    from scipy.special import gammaln, stdtr

    p = stdtr(nu, z)
    far = p < 1e-290
    out = np.log(np.where(far, 1.0, p))
    if far.any():  # leading term of the tail
        t = -z[far]
        const = gammaln(0.5 * (nu + 1)) - gammaln(0.5 * nu) - 0.5 * np.log(np.pi * nu)
        out[far] = const + 0.5 * (nu + 1) * np.log(nu) - nu * np.log(t) - np.log(nu)
    return np.asarray(out)


def _log_cdf(z: Any, dof: Any) -> Any:
    """Log distribution function of Student's t (normal for infinite ``dof``).
    Imaginary parts are complex steps and enter to first order."""
    from scipy.special import gammaln

    from .._deferred import stats

    zr, nu = np.real(z), float(np.real(dof))
    if np.isinf(nu):
        out = stats.norm.logcdf(zr)
        slope = np.exp(stats.norm.logpdf(zr) - out)
    else:
        out = _t_logcdf(zr, nu)
        const = gammaln(0.5 * (nu + 1)) - gammaln(0.5 * nu) - 0.5 * np.log(np.pi * nu)
        slope = np.exp(const - 0.5 * (nu + 1) * np.log1p(zr**2 / nu) - out)
    step: Any = 0.0
    if np.iscomplexobj(z):
        step = step + slope * np.imag(z)
    if np.iscomplexobj(dof) and np.imag(dof) != 0:
        h = 1e-3 * nu
        f = [_t_logcdf(zr, nu + k * h) for k in (-2, -1, 1, 2)]
        step = step + np.imag(dof) * (f[0] - 8 * f[1] + 8 * f[2] - f[3]) / (12 * h)
    return out + 1j * step if np.ndim(step) else out


def _logpdf(x: np.ndarray, xi: Any, omega: Any, eta: Any, dof: Any) -> Any:
    """Log density at the rows of ``x``; ``eta`` is the slant divided by the
    marginal scales. Complex-safe."""
    from scipy.special import loggamma

    d = x.shape[1]
    r = x - xi
    inv = np.linalg.inv(omega)
    q = np.sum((r @ inv) * r, axis=1)
    logdet = np.log(np.linalg.det(omega))
    s = r @ eta
    if np.isinf(np.real(dof)):
        base = -0.5 * (d * _LOG2PI + logdet + q)
        return np.log(2.0) + base + _log_cdf(s, np.inf)
    base = (
        loggamma(0.5 * (dof + d))
        - loggamma(0.5 * dof)
        - 0.5 * (d * np.log(np.pi * dof) + logdet)
        - 0.5 * (dof + d) * np.log(1.0 + q / dof)
    )
    return np.log(2.0) + base + _log_cdf(s * np.sqrt((dof + d) / (dof + q)), dof + d)


def _bvn_cdf(h: Any, k: Any, rho: float) -> np.ndarray:
    """``P(Z1 <= h, Z2 <= k)`` for standard normals with correlation ``rho``,
    ``|rho| < 1``, by Owen's T function (absolute error of order 1e-16)."""
    from scipy.special import ndtr, owens_t

    root = np.sqrt(1.0 - rho * rho)
    # the slopes are infinite at a zero limit; Owen's T is even in its first
    # argument and odd in the slope, so a zero needs a consistent sign only
    h = np.where(h == 0.0, 1e-300, h)
    k = np.where(k == 0.0, 1e-300, k)
    with np.errstate(over="ignore"):
        a = (k / h - rho) / root
        b = (h / k - rho) / root
    out = 0.5 * (ndtr(h) + ndtr(k)) - owens_t(h, a) - owens_t(k, b)
    # signs, not the product: it underflows for limits below 1e-24
    return np.asarray(np.where((h < 0.0) != (k < 0.0), out - 0.5, out))


def _chi_scale(dof: float) -> Tuple[np.ndarray, np.ndarray]:
    """Nodes and weights of ``sqrt(chi2(dof) / dof)``: the trapezoidal rule in
    the log of the scale (one node at 1 for the normal law)."""
    from scipy.special import gammainccinv, gammaincinv, gammaln

    if np.isinf(dof):
        return np.ones(1), np.ones(1)
    a = 0.5 * dof
    q = float(gammaincinv(a, 1e-17))
    # the lower quantile underflows for a small dof: the leading term of the
    # incomplete gamma function gives its logarithm
    log_q = np.log(q) if q > 1e-200 else (np.log(1e-17) + gammaln(a + 1.0)) / a
    lo, hi = (0.5 * (np.log(2.0) + v) for v in (log_q, np.log(gammainccinv(a, 1e-17))))
    s = np.linspace(lo, hi, max(241, int((hi - lo) / 0.05)))
    log_weight = dof * s - 0.5 * np.exp(2.0 * s)
    weight = np.exp(log_weight - log_weight.max())
    return np.exp(s) / np.sqrt(dof), np.asarray(weight / weight.sum())


def _half_trivariate_cdf(z: np.ndarray, corr: np.ndarray, dof: float) -> float:
    """``P(T1 <= z1, T2 <= z2, T3 <= 0)`` for a trivariate t (normal) law.

    The normal probability is one integral over the first coordinate of a
    bivariate normal probability; the t probability is its mixture over the
    chi scale, by the trapezoidal rule in the log of the scale.
    """
    from scipy.integrate import quad_vec

    scale, weight = _chi_scale(dof)
    r12, r13, r23 = float(corr[0, 1]), float(corr[0, 2]), float(corr[1, 2])
    s2, s3 = np.sqrt(1.0 - r12 * r12), np.sqrt(1.0 - r13 * r13)
    rho = (r23 - r12 * r13) / (s2 * s3)
    h, k = z[0] * scale, z[1] * scale
    # start where the density of the first coordinate has mass
    top = np.minimum(h, 9.0)

    def inner(y: float) -> np.ndarray:
        x = top - y
        phi = np.exp(-0.5 * x * x) / np.sqrt(2.0 * np.pi)
        return np.asarray(phi * _bvn_cdf((k - r12 * x) / s2, -r13 * x / s3, rho))

    value = quad_vec(
        inner, 0.0, 18.0, epsabs=1e-14, epsrel=1e-12, norm="max", limit=2000
    )[0]
    return float(weight @ value)


class SkewTModel:
    """A multivariate skew-t distribution, from :func:`skew_t` or a fit.

    Attributes ``location``, ``scale``, ``slant``, ``dof`` and ``names``.

    Examples
    --------
    >>> import statspai as sp
    >>> law = sp.skew_t([0, 0], [[1, 0.5], [0.5, 1]], slant=[2, 0], dof=5)
    >>> isinstance(law, sp.SkewTModel), law.rvs(3, seed=0).shape
    (True, (3, 2))
    """

    def __init__(
        self,
        location: np.ndarray,
        scale: np.ndarray,
        slant: np.ndarray,
        dof: float,
        names: Optional[List[str]] = None,
    ) -> None:
        self.location = location
        self.scale = scale
        self.slant = slant
        self.dof = dof
        self.dim = location.size
        self.names = names

    def __repr__(self) -> str:
        kind = "skew-normal" if np.isinf(self.dof) else f"skew-t, dof={self.dof:.4g}"
        return f"<SkewTModel: {self.dim}-variate {kind}>"

    def _omega(self) -> np.ndarray:
        return np.asarray(np.sqrt(np.diag(self.scale)))

    def _delta(self) -> np.ndarray:
        """Correlation of the latent selection variable with each component."""
        corr = self.scale / np.outer(self._omega(), self._omega())
        v = corr @ self.slant
        return np.asarray(v / np.sqrt(1.0 + self.slant @ v))

    def _rows(self, x: Any) -> Tuple[np.ndarray, bool]:
        arr = np.asarray(x, dtype=float)
        if self.dim == 1:
            return arr.reshape(-1, 1), arr.ndim == 0
        if arr.ndim > 2 or arr.shape[-1:] != (self.dim,):
            raise MethodIncompatibility(
                f"SkewTModel: expected points with {self.dim} coordinates, got "
                f"shape {arr.shape}.",
                recovery_hint="Pass one row per point.",
            )
        return np.atleast_2d(arr), arr.ndim == 1

    def logpdf(self, x: Any) -> Any:
        """Log density at the rows of ``x`` (a scalar for a single point)."""
        rows, single = self._rows(x)
        eta = self.slant / self._omega()
        out = _logpdf(rows, self.location, self.scale, eta, self.dof)
        return float(out[0]) if single else np.asarray(out)

    def pdf(self, x: Any) -> Any:
        """Density at the rows of ``x``."""
        return np.exp(self.logpdf(x))

    def cdf(self, x: Any) -> Any:
        """Distribution function at the rows of ``x``: twice a ``(d +
        1)``-variate t (normal) probability. By quadrature in one and two
        dimensions (absolute error below 1e-12), by quasi-Monte Carlo (about
        1e-5) in more."""
        from .._deferred import stats

        rows, single = self._rows(x)
        d, w, delta = self.dim, self._omega(), self._delta()
        big = np.eye(d + 1)
        big[:d, :d] = self.scale / np.outer(w, w)
        big[:d, d] = big[d, :d] = -delta
        z = np.column_stack([(rows - self.location) / w, np.zeros(rows.shape[0])])
        if d == 1:
            out = self._cdf1(z[:, 0], float(big[0, 1]))
        elif d == 2 and np.linalg.eigvalsh(big)[0] > 1e-10:
            out = np.array([self._cdf2(row, big) for row in z])
        elif np.isinf(self.dof):
            law = stats.multivariate_normal(
                np.zeros(d + 1), big, allow_singular=True, seed=0
            )
            # SciPy < 1.16 takes no tolerances in the frozen constructor;
            # its cdf reads them from these attributes in every version.
            law.abseps = law.releps = 1e-9
            law.maxpts = 200000 * (d + 1)
            out = np.array([law.cdf(row) for row in z])
        else:
            out = np.array([self._t_cdf(row, big) for row in z])
        out = np.clip(2.0 * out, 0.0, 1.0)
        return float(out[0]) if single else out

    def _cdf1(self, z: np.ndarray, rho: float) -> np.ndarray:
        """Half the univariate distribution function."""
        if 1.0 - abs(rho) < 1e-15:  # the slant is infinite: a half-t law
            rho = float(np.sign(rho)) * (1.0 - 1e-15)
        scale, weight = _chi_scale(self.dof)
        points = np.nan_to_num(z, nan=np.nan, posinf=1e300, neginf=-1e300)
        return np.asarray(_bvn_cdf(np.outer(points, scale), 0.0, rho) @ weight)

    def _cdf2(self, z: np.ndarray, corr: np.ndarray) -> float:
        """Half the bivariate distribution function, infinite limits included."""
        if np.isnan(z).any():
            return float("nan")
        if (z == -np.inf).any():
            return 0.0
        for i in (0, 1):  # no limit on one coordinate: the other's margin
            if z[i] == np.inf:
                return float(self._cdf1(z[1 - i : 2 - i], float(corr[1 - i, 2]))[0])
        return _half_trivariate_cdf(z, corr, self.dof)

    def _t_cdf(self, z: np.ndarray, corr: np.ndarray) -> float:
        """Multivariate t probability below ``z`` by scipy's quasi-Monte Carlo
        rule."""
        from .._deferred import stats

        law = stats.multivariate_t(np.zeros(z.size), corr, df=self.dof, seed=0)
        return float(law.cdf(z, maxpts=60000 * z.size))

    def rvs(self, size: int, seed: Optional[int] = None) -> np.ndarray:
        """``size`` draws, one per row.

        Parameters
        ----------
        size : int
            Number of draws.
        seed : int, optional
            Seed of the generator.

        Returns
        -------
        numpy.ndarray
        """
        rng = np.random.default_rng(seed)
        w, delta = self._omega(), self._delta()
        rest = self.scale / np.outer(w, w) - np.outer(delta, delta)
        values, vectors = np.linalg.eigh(rest)
        root = vectors * np.sqrt(np.maximum(values, 0.0))
        z = np.abs(rng.standard_normal(size))[:, None] * delta
        z = z + rng.standard_normal((size, self.dim)) @ root.T
        if np.isfinite(self.dof):
            z = z / np.sqrt(rng.chisquare(self.dof, size) / self.dof)[:, None]
        return np.asarray(self.location + z * w)

    def mean(self) -> np.ndarray:
        """Mean vector (NaN for ``dof <= 1``)."""
        return np.asarray(self.location + self._omega() * self._mu_z())

    def _mu_z(self) -> np.ndarray:
        from scipy.special import gammaln

        if np.isinf(self.dof):
            b = np.sqrt(2.0 / np.pi)
        elif self.dof > 1:
            b = np.sqrt(self.dof / np.pi) * np.exp(
                gammaln(0.5 * (self.dof - 1)) - gammaln(0.5 * self.dof)
            )
        else:
            b = np.nan
        return np.asarray(b * self._delta())

    def cov(self) -> np.ndarray:
        """Covariance matrix (NaN for ``dof <= 2``)."""
        factor = 1.0 if np.isinf(self.dof) else self.dof / (self.dof - 2.0)
        if not self.dof > 2:
            return np.full((self.dim, self.dim), np.nan)
        m = self._omega() * self._mu_z()
        return np.asarray(factor * self.scale - np.outer(m, m))

    def affine(self, weights: Any, shift: Any = 0.0) -> "SkewTModel":
        """Distribution of ``shift + weights @ X``, again skew-t.

        Parameters
        ----------
        weights : array-like
            One weight per component (a portfolio), or a matrix with one row
            per new variable.
        shift : float or array-like, default 0
            Added constant.

        Returns
        -------
        SkewTModel
        """
        A = np.atleast_2d(np.asarray(weights, dtype=float))
        if A.shape[1] != self.dim or _matrix_rank(A) < A.shape[0]:
            raise MethodIncompatibility(
                f"SkewTModel.affine: weights must have {self.dim} columns and "
                "linearly independent rows.",
                recovery_hint="Pass one weight per component.",
            )
        scale = A @ self.scale @ A.T
        w = np.sqrt(np.diag(scale))
        # the latent correlation is linear in the standardised variables
        delta = A @ (self._omega() * self._delta()) / w
        corr = scale / np.outer(w, w)
        v = np.linalg.solve(corr, delta)
        slant = v / np.sqrt(max(1.0 - float(delta @ v), 1e-300))
        location = np.ravel(A @ self.location + np.asarray(shift, dtype=float))
        return SkewTModel(location, scale, slant, self.dof)

    def ppf(self, p: Any) -> Any:
        """Quantiles of a one-dimensional law (see :meth:`affine`)."""
        from scipy.optimize import brentq

        if self.dim != 1:
            raise MethodIncompatibility(
                "SkewTModel.ppf: defined for one-dimensional laws only.",
                recovery_hint="Take a margin or portfolio first, e.g. "
                "model.affine([0.5, 0.5]).ppf(0.01).",
            )
        w, loc = float(self._omega()[0]), float(self.location[0])

        def one(v: float) -> float:
            if not 0.0 < v < 1.0:
                return {0.0: -np.inf, 1.0: np.inf}.get(v, np.nan)
            lo, hi = -1.0, 1.0
            while self.cdf(loc + w * lo) > v:
                lo *= 2.0
            while self.cdf(loc + w * hi) < v:
                hi *= 2.0
            z = brentq(lambda t: self.cdf(loc + w * t) - v, lo, hi, xtol=1e-12)
            return float(loc + w * z)

        arr = np.asarray(p, dtype=float)
        out = np.array([one(float(v)) for v in arr.ravel()]).reshape(arr.shape)
        return float(out) if arr.ndim == 0 else out


def skew_t(
    location: Any, scale: Any, slant: Any = 0.0, dof: float = float("inf")
) -> SkewTModel:
    """The multivariate skew-t distribution with given parameters.

    Parameters
    ----------
    location : float or array-like
        Location vector ``xi`` (a number in one dimension). It is not the
        mean unless ``slant`` is zero.
    scale : float or array-like
        Symmetric positive definite scale matrix ``Omega``; in one dimension
        ``omega**2``.
    slant : float or array-like, default 0
        Slant vector ``alpha``; zero gives the symmetric multivariate t.
    dof : float, default inf
        Degrees of freedom; infinite gives the skew-normal distribution.

    Returns
    -------
    SkewTModel
        With ``pdf``, ``logpdf``, ``cdf``, ``rvs``, ``mean``, ``cov``,
        ``affine`` (margins and portfolios, which are skew-t again) and, in
        one dimension, ``ppf``.

    Notes
    -----
    The density is ``2 t_d(x; xi, Omega, dof) T(alpha' omega^-1 (x - xi)
    sqrt((dof + d) / (dof + Q)); dof + d)`` with ``Q`` the Mahalanobis distance
    (Azzalini and Capitanio 2003), the parametrisation of R ``sn::dmst``.

    Examples
    --------
    >>> import statspai as sp
    >>> law = sp.skew_t([0, 0], [[1, 0.5], [0.5, 1]], slant=[-2, 0], dof=4)
    >>> loss_quantile = law.affine([0.5, 0.5]).ppf(0.01)
    >>> bool(loss_quantile < -2)
    True

    References
    ----------
    [@azzalini2003distributions]
    """
    fn = "skew_t"
    loc = np.atleast_1d(np.asarray(location, dtype=float))
    d = loc.size
    S = np.atleast_2d(np.asarray(scale, dtype=float))
    a = np.asarray(slant, dtype=float)
    a = np.full(d, float(a)) if a.ndim == 0 else a
    if loc.ndim != 1 or S.shape != (d, d) or a.shape != (d,):
        raise MethodIncompatibility(
            f"{fn}: location has {d} element(s), scale shape {S.shape} and slant "
            f"shape {a.shape}.",
            recovery_hint="Use a vector, a square matrix and a vector of the "
            "same dimension.",
        )
    ok = np.isfinite(loc).all() and np.isfinite(S).all() and np.isfinite(a).all()
    if not ok or not np.allclose(S, S.T) or np.linalg.eigvalsh(S).min() <= 0:
        raise MethodIncompatibility(
            f"{fn}: parameters must be finite and scale symmetric positive "
            "definite.",
            recovery_hint="Check the scale matrix.",
        )
    if not float(dof) > 0:
        raise MethodIncompatibility(
            f"{fn}: dof={dof} must be positive.",
            recovery_hint="dof=float('inf') is the skew-normal distribution.",
        )
    return SkewTModel(loc, 0.5 * (S + S.T), a, float(dof))


class SkewTFitResult(DictResult):
    """Result of :func:`skew_t_fit`: ``location``, ``scale``, ``slant``,
    ``dof``, ``coef`` (table with standard errors), ``vcov``, ``loglik``,
    ``aic``, ``bic``; :attr:`model` is the fitted distribution.

    Examples
    --------
    >>> import statspai as sp
    >>> law = sp.skew_t([0, 0], [[1, 0.5], [0.5, 1]], slant=[2, 0], dof=5)
    >>> fit = sp.skew_t_fit(law.rvs(200, seed=1))
    >>> isinstance(fit, sp.SkewTFitResult), fit.model.dim
    (True, 2)
    """

    _title = "Maximum-likelihood fit of a multivariate skew-t distribution"

    @property
    def model(self) -> SkewTModel:
        """The fitted distribution as a :class:`SkewTModel`."""
        return SkewTModel(
            self["location"].to_numpy(),
            self["scale"].to_numpy(),
            self["slant"].to_numpy(),
            float(self["dof"]),
            list(self["location"].index),
        )


def skew_t_fit(
    data: Any,
    family: Literal["skew_t", "skew_normal", "t"] = "skew_t",
    *,
    dof: Optional[float] = None,
) -> SkewTFitResult:
    """Fit a multivariate skew-t distribution by maximum likelihood.

    Parameters
    ----------
    data : DataFrame, Series or array-like
        One row per observation. Missing values raise.
    family : {"skew_t", "skew_normal", "t"}, default "skew_t"
        ``"skew_normal"`` has infinite degrees of freedom; ``"t"`` has no
        slant.
    dof : float, optional
        Hold the degrees of freedom at this value.

    Returns
    -------
    SkewTFitResult
        ``location``, ``scale``, ``slant``, ``dof``; ``coef`` with standard
        errors from the observed information; ``loglik``, ``aic``, ``bic``,
        ``n``, ``converged``; ``model``, the fitted :class:`SkewTModel`.

    Notes
    -----
    The parameters are those of R ``sn::selm(family="ST")`` (the "direct"
    parametrisation). At zero slant the information matrix of the skew-normal
    distribution is singular, so its standard errors are unreliable when the
    sample is nearly symmetric; compare ``loglik`` with that of a symmetric fit
    instead. The likelihood of a small sample can also increase without limit
    in the slant; the fit then warns and sets ``converged=False``.

    Examples
    --------
    >>> import statspai as sp
    >>> law = sp.skew_t([0, 0], [[1, 0.5], [0.5, 1]], slant=[3, 0], dof=5)
    >>> fit = sp.skew_t_fit(law.rvs(300, seed=1))
    >>> symmetric = sp.skew_t_fit(law.rvs(300, seed=1), family="t")
    >>> bool(fit.loglik > symmetric.loglik + 5)
    True

    References
    ----------
    [@azzalini2003distributions]
    """
    from ..regression._optim_helpers import (
        inverse_information,
        ml_fit,
        ml_scores_hessian,
        se_from_vcov,
    )

    fn = "skew_t_fit"
    if family not in ("skew_t", "skew_normal", "t"):
        raise MethodIncompatibility(
            f"{fn}: family={family!r} must be 'skew_t', 'skew_normal' or 't'.",
            recovery_hint="'skew_t' is the general case.",
        )
    if dof is not None and (family == "skew_normal" or not float(dof) > 0):
        raise MethodIncompatibility(
            f"{fn}: dof={dof} is not a positive number, or family='skew_normal' "
            "(whose dof is infinite).",
            recovery_hint="Drop dof= or use family='skew_t'.",
        )
    X, names = _read(data, fn)
    n, d = X.shape
    slanted, free_df = family != "t", family != "skew_normal" and dof is None
    n_par = d + d * (d + 1) // 2 + d * slanted + free_df
    if n <= n_par:
        raise DataInsufficient(
            f"{fn}: {n} observations cannot identify {n_par} parameters.",
            recovery_hint="Use more observations or fewer variables.",
            diagnostics={"n": n, "n_params": n_par},
        )
    centre, spread = X.mean(axis=0), X.std(axis=0)
    Y = (X - centre) / np.where(spread > 0, spread, 1.0)
    eig = np.linalg.eigvalsh(Y.T @ Y / n)
    if not (spread > 0).all() or eig[0] <= 1e-10 * eig[-1]:
        raise DataInsufficient(
            f"{fn}: a variable is constant or a linear combination of the others.",
            recovery_hint="Drop the redundant variable.",
        )
    low = np.tril_indices(d)
    held = np.inf if family == "skew_normal" else dof

    def unpack(u: Any) -> Tuple[Any, Any, Any, Any]:
        L = np.zeros((d, d), dtype=np.asarray(u).dtype)
        L[low] = u[d : d + low[0].size]
        diag = np.arange(d)
        L[diag, diag] = np.exp(L[diag, diag])
        k = d + low[0].size
        eta = u[k : k + d] if slanted else np.zeros(d)
        nu = np.exp(u[-1]) if free_df else held
        return u[:d], L @ L.T, eta, nu

    def obs(u: Any) -> Any:
        return _logpdf(Y, *unpack(u))

    best: Any = None
    for u0 in _starts(Y, slanted, free_df):
        with np.errstate(all="ignore"):
            u, _s, _h, conv, _g, _it = ml_fit(obs, u0)
            ll = float(np.sum(np.real(obs(u))))
        if np.isfinite(ll) and (
            best is None
            or ll > best[1] + 1e-7
            or (conv and not best[2] and ll > best[1] - 1e-7)
        ):
            best = (u, ll, conv)
    if best is None:
        raise MethodIncompatibility(
            f"{fn}: no starting value gave a finite likelihood.",
            recovery_hint="Check the data for extreme outliers.",
        )
    loc, omega, eta, nu = (np.real(v) for v in unpack(best[0]))
    slant = eta * np.sqrt(np.diag(omega))
    loc, omega = centre + spread * loc, omega * np.outer(spread, spread)
    nu = float(nu)
    converged = bool(best[2])
    limits = []
    if slanted and np.abs(slant).max() > 200:
        limits.append("an infinite slant")
    if free_df and nu > 1e4:
        limits.append("infinite degrees of freedom")
    if limits or not converged:
        import warnings

        why = " and ".join(limits) or "no maximum was reached"
        warnings.warn(
            f"{fn}: the likelihood has no interior maximum ({why}); standard "
            "errors are not valid (converged=False).",
            ConvergenceWarning,
            stacklevel=2,
        )
        converged = False

    # natural parameters: location, lower triangle of Omega by columns, slant, dof
    cols = [(i, j) for j in range(d) for i in range(j, d)]
    theta = np.concatenate([loc, [omega[i, j] for i, j in cols]])
    theta = np.concatenate([theta, slant if slanted else [], [nu] if free_df else []])

    def natural(t: Any) -> Any:
        S = np.zeros((d, d), dtype=np.asarray(t).dtype)
        for k, (i, j) in enumerate(cols):
            S[i, j] = S[j, i] = t[d + k]
        k = d + len(cols)
        a = t[k : k + d] if slanted else np.zeros(d)
        return _logpdf(X, t[:d], S, a / np.sqrt(np.diag(S)), t[-1] if free_df else held)

    with np.errstate(all="ignore"):
        _scores, H = ml_scores_hessian(natural, theta)
    vcov = inverse_information(H)
    labels = [f"location[{v}]" for v in names]
    labels += [f"scale[{names[i]},{names[j]}]" for i, j in cols]
    labels += [f"slant[{v}]" for v in names] if slanted else []
    labels += ["df"] if free_df else []
    ll = float(np.sum(np.real(natural(theta))))
    return SkewTFitResult(
        family=family,
        location=pd.Series(loc, index=names, name="location"),
        scale=pd.DataFrame(omega, index=names, columns=names),
        slant=pd.Series(slant, index=names, name="slant"),
        dof=nu,
        coef=pd.DataFrame(
            {"param": labels, "estimate": theta, "se": se_from_vcov(vcov)}
        ),
        vcov=pd.DataFrame(vcov, index=labels, columns=labels),
        loglik=ll,
        aic=-2.0 * ll + 2.0 * n_par,
        bic=-2.0 * ll + float(np.log(n)) * n_par,
        n=int(n),
        n_params=int(n_par),
        converged=converged,
    )


def _read(data: Any, fn: str) -> Tuple[np.ndarray, List[str]]:
    if isinstance(data, pd.Series):
        data = data.to_frame()
    if isinstance(data, pd.DataFrame):
        names = [str(c) for c in data.columns]
    else:
        data = np.asarray(data)
        data = data[:, None] if data.ndim == 1 else data
        if data.ndim != 2:
            raise MethodIncompatibility(
                f"{fn}: expected a table, got shape {data.shape}.",
                recovery_hint="Pass one row per observation.",
            )
        names = [f"x{j + 1}" for j in range(data.shape[1])]
    try:
        X = np.asarray(data, dtype=float)
    except (TypeError, ValueError):
        raise MethodIncompatibility(
            f"{fn}: data must be numeric.",
            recovery_hint="Select the numeric columns first.",
        ) from None
    bad = int((~np.isfinite(X)).any(axis=1).sum()) if X.size else 0
    if bad or X.shape[0] == 0:
        raise DataInsufficient(
            f"{fn}: {bad} of {X.shape[0]} rows have missing or infinite values.",
            recovery_hint="Drop them first, e.g. data.dropna().",
            diagnostics={"n_bad": bad},
        )
    return X, names


def _starts(Y: np.ndarray, slanted: bool, free_df: bool) -> List[np.ndarray]:
    """From the moments of a skew-normal with the sample's third moments, and
    from the symmetric law."""
    d = Y.shape[1]
    S = np.cov(Y.T, bias=True).reshape(d, d)
    skew = np.mean(Y**3, axis=0)
    b = np.sqrt(2.0 / np.pi)
    out = []
    for share in (1.0, 0.0) if slanted else (0.0,):
        g = share * np.sign(skew) * np.minimum(np.abs(skew), 0.9)
        c = np.cbrt(2.0 * g / (4.0 - np.pi))
        delta = c / (b * np.sqrt(1.0 + c**2))
        mu = b * delta
        w = 1.0 / np.sqrt(1.0 - mu**2)
        loc = -w * mu
        omega = S + np.outer(loc, loc)
        corr = omega / np.outer(w, w)
        v = np.linalg.solve(corr, delta)
        room = 1.0 - float(delta @ v)
        slant = v / np.sqrt(room) if room > 0.02 else 5.0 * v / np.linalg.norm(v)
        L = np.linalg.cholesky(omega * (0.75 if free_df else 1.0))
        L[np.arange(d), np.arange(d)] = np.log(np.diag(L))
        parts: List[Any] = [loc, L[np.tril_indices(d)]]
        if slanted:
            parts.append(slant / w + (0.0 if share else 1e-2))
        if free_df:
            parts.append([np.log(8.0)])
        out.append(np.concatenate(parts).astype(float))
    return out


__all__ = [
    "skew_t",
    "skew_t_fit",
    "SkewTModel",
    "SkewTFitResult",
]
