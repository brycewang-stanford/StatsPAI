"""
Composable Gibbs sampler for the latent-Gaussian regressions.

One sweep covers every extension of the models of
:mod:`statspai.mcmc._models` whose conditional posterior of the
coefficients is normal:

* likelihoods ``normal``, ``t`` (known or estimated degrees of freedom),
  ``skewnormal``, ``probit``, ``tobit``, ``quantile``;
* any prior of :class:`statspai.mcmc._coef_prior.CoefPrior` on the
  coefficients (normal, Student-t, Cauchy, Laplace, flat), with linear
  inequality constraints;
* for the Gaussian family, known precision weights and a variance
  function; for normal errors, AR(p) or MA(q) errors.

The sweep: degrees of freedom with the mixing variables integrated out;
latent data; mixing variances of the prior; covariance parameters with
``sigma2`` integrated out where its prior is inverse gamma; ``sigma2``;
coefficients. Each block is drawn from its full (or partly collapsed)
conditional, so the state between sweeps is the reported parameter vector
and a continued run reproduces one longer run.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import linalg, special

from .._deferred import stats
from ..core._linalg import lstsq as _lstsq
from ..core._linalg import pinv as _pinv
from ..exceptions import DataInsufficient, MethodIncompatibility
from . import _models as M
from ._coef_prior import CoefPrior
from ._core import find_mode, log_invgamma, numerical_hessian, rinvgamma, rtruncnorm
from ._error_blocks import ARMABlock, DofBlock, VarianceBlock

_LOG_2PI = float(np.log(2.0 * np.pi))
_ROOT_2_PI = float(np.sqrt(2.0 / np.pi))

#: likelihoods with a residual variance, where a variance function applies
GAUSSIAN = ("normal", "t", "skewnormal")


class CompositeModel(M._Model):
    """See the module docstring."""

    #: told apart by the predictive helpers of ``_workflow``
    composite = True
    sampler = "Gibbs"

    def __init__(
        self,
        kind: str,
        y: np.ndarray,
        X: np.ndarray,
        xnames: Sequence[str],
        prior: CoefPrior,
        *,
        sigma2_prior: Tuple[float, float] = (0.001, 0.001),
        sigma_rate: Optional[float] = None,
        weights: Optional[np.ndarray] = None,
        variance: Optional[VarianceBlock] = None,
        arma: Optional[ARMABlock] = None,
        dof: float = 5.0,
        dof_block: Optional[DofBlock] = None,
        lower: Optional[float] = None,
        upper: Optional[float] = None,
        quantile: float = 0.5,
        scale: Optional[float] = None,
        scale_prior: Tuple[float, float] = (0.001, 0.001),
    ) -> None:
        self.name = kind
        self.y = np.asarray(y, dtype=float)
        self.X = np.asarray(X, dtype=float)
        self.n, self.k = self.X.shape
        self.xnames = [str(c) for c in xnames]
        self.prior = prior
        self.b0, self.B0 = prior.b0, prior.B0
        self.kb = prior.k  # coefficients drawn jointly (with delta)
        self.offset = 0.0
        self._mode = self._mode_cov = None
        self.a0, self.d0 = (float(v) for v in sigma2_prior)
        if self.a0 <= 0 or self.d0 <= 0:
            raise MethodIncompatibility(
                "sp.bayes_regress(ar= / ma= / variance=): sigma2_prior must be two "
                "positive numbers (alpha0, delta0): "
                "sigma^2 ~ InvGamma(alpha0 / 2, delta0 / 2)."
            )
        self.sigma_rate = sigma_rate
        self.w = None if weights is None else np.asarray(weights, dtype=float)
        self.variance, self.arma, self.dof_block = variance, arma, dof_block
        self.df = float(dof)
        if kind == "t" and dof_block is None and not self.df > 0:
            raise MethodIncompatibility(f"dof must be positive; got {dof}.")
        self.fixed_scale: Optional[float] = None
        if kind == "probit":
            M._check_binary(self.y, "probit")
            self.fixed_scale = 1.0
        if kind == "tobit":
            self._init_tobit(lower, upper)
        if kind == "quantile":
            self._init_quantile(quantile, scale, scale_prior)
        if self.n - (arma.lost if arma is not None else 0) <= self.k + 1:
            raise DataInsufficient(
                "Too few observations for this error model.",
                recovery_hint="Use fewer regressors or the normal model.",
            )
        if arma is not None and self.n <= 2 * arma.dim + self.k:
            raise DataInsufficient(
                f"{self.n} observations are too few for {arma.dim} lags of the errors.",
                recovery_hint="Lower ar= or ma=.",
            )
        self.blocks: List[Any] = [b for b in (variance, arma) if b is not None]
        self.n_psi = sum(b.dim for b in self.blocks)
        names: List[str] = [] if self.fixed_scale is not None else ["sigma2"]
        if kind == "quantile" and self.fixed_scale is None:
            names = ["sigma"]
        for b in self.blocks:
            names += b.names
        if dof_block is not None:
            names += dof_block.names
        self.aux_names = names
        #: column of the draws that holds the scale
        self.sigma2_index = self.kb
        self.scaled = self.fixed_scale is None
        self._psi_prop: Optional[Tuple[np.ndarray, np.ndarray]] = None
        self._shift: Optional[np.ndarray] = None
        self._log_w = 0.0 if self.w is None else 0.5 * np.log(self.w)

    # -- set-up of the censored and quantile likelihoods -------------------
    def _init_tobit(self, lower: Any, upper: Any) -> None:
        self.lower = -np.inf if lower is None else float(lower)
        self.upper = np.inf if upper is None else float(upper)
        if not self.lower < self.upper:
            raise MethodIncompatibility(
                f"lower ({lower}) must be below upper ({upper})."
            )
        if np.isneginf(self.lower) and np.isposinf(self.upper):
            raise MethodIncompatibility(
                "model='tobit' needs a censoring point: pass lower= and / or upper=."
            )
        self.left = self.y <= self.lower
        self.right = self.y >= self.upper
        if (~(self.left | self.right)).sum() <= self.k:
            raise DataInsufficient(
                "Too few uncensored observations.",
                recovery_hint="Check the censoring points against the outcome.",
            )

    def _init_quantile(self, quantile: Any, scale: Any, scale_prior: Any) -> None:
        if not 0.0 < quantile < 1.0:
            raise MethodIncompatibility(f"quantile must be in (0, 1); got {quantile}.")
        self.p = float(quantile)
        self.theta = (1.0 - 2.0 * self.p) / (self.p * (1.0 - self.p))
        self.tau2 = 2.0 / (self.p * (1.0 - self.p))
        self.a0, self.d0 = (float(v) for v in scale_prior)
        if scale is not None:
            if not scale > 0:
                raise MethodIncompatibility(f"scale must be positive; got {scale}.")
            self.fixed_scale = float(scale)
        elif self.a0 <= 0 or self.d0 <= 0:
            raise MethodIncompatibility("scale_prior must be two positive numbers.")

    # -- names and transformations -----------------------------------------
    @property
    def names(self) -> List[str]:
        return list(self.prior.names) + self.aux_names

    @property
    def n_par(self) -> int:
        return self.kb + len(self.aux_names)

    def _split(
        self, theta: np.ndarray
    ) -> Tuple[np.ndarray, float, List[np.ndarray], float]:
        """Coefficients, scale, covariance parameters, degrees of freedom."""
        beta = theta[: self.kb]
        pos = self.kb
        s2 = self.fixed_scale if self.fixed_scale is not None else float(theta[pos])
        pos += int(self.scaled)
        psi = []
        for b in self.blocks:
            psi.append(theta[pos : pos + b.dim])
            pos += b.dim
        return beta, float(s2), psi, float(theta[pos]) if self.dof_block else self.df

    def _map(self, arr: np.ndarray, to_u: bool) -> np.ndarray:
        out = np.array(arr, dtype=float)
        pos = self.kb
        if self.scaled:
            out[..., pos] = np.log(out[..., pos]) if to_u else np.exp(out[..., pos])
            pos += 1
        blocks = self.blocks + ([self.dof_block] if self.dof_block else [])
        for b in blocks:
            sl = slice(pos, pos + b.dim)
            out[..., sl] = b.to_u(out[..., sl]) if to_u else b.from_u(out[..., sl])
            pos += b.dim
        return out

    def to_u(self, draws: np.ndarray) -> np.ndarray:
        return self._map(draws, True)

    def from_u(self, u: np.ndarray) -> np.ndarray:
        return self._map(u, False)

    def log_jac(self, u: np.ndarray) -> float:
        pos, val = self.kb, 0.0
        if self.scaled:
            val += float(u[pos])
            pos += 1
        for b in self.blocks + ([self.dof_block] if self.dof_block else []):
            val += b.log_jac(u[pos : pos + b.dim])
            pos += b.dim
        return val

    # -- densities ---------------------------------------------------------
    def _log_g(self, psi: List[np.ndarray]) -> Any:
        """Log of the known or modelled standard deviation multiplier."""
        val = -self._log_w
        if self.variance is not None:
            val = val + self.variance.log_g(psi[0])
        return val

    def _standardise(
        self, psi: List[np.ndarray], mat: np.ndarray
    ) -> Tuple[np.ndarray, float]:
        """``mat`` transformed to unit-variance independent rows, and the
        log determinant of the transformation's inverse."""
        lg = self._log_g(psi)
        logdet = 0.0
        if np.ndim(lg):
            lost = self.arma.lost if self.arma is not None else 0
            g = np.exp(-lg)
            mat = mat * (g if mat.ndim == 1 else g[:, None])
            logdet = float(lg[lost:].sum())
        if self.arma is not None:
            mat, ld = self.arma.whiten(psi[-1], mat)
            logdet += ld
        return mat, logdet

    def log_lik(self, theta: np.ndarray) -> float:
        beta, s2, psi, df = self._split(theta)
        mu = self.X @ beta[: self.k]
        if self.name == "probit":
            return float(special.log_ndtr(np.where(self.y > 0.5, mu, -mu)).sum())
        if self.name in ("tobit", "quantile"):
            return float(self._plain_logpdf(self.y, mu, s2).sum())
        if self.name == "skewnormal":
            lg = np.broadcast_to(self._log_g(psi), (self.n,))
            return float(_skew_logpdf(self.y - mu, beta[self.k], s2, lg).sum())
        e, logdet = self._standardise(psi, self.y - mu)
        s = np.sqrt(s2)
        if self.name == "t":
            return float(stats.t.logpdf(e / s, df).sum() - e.size * np.log(s) - logdet)
        return float(
            -0.5 * e.size * (_LOG_2PI + np.log(s2)) - 0.5 * float(e @ e) / s2 - logdet
        )

    def _plain_logpdf(self, y: np.ndarray, mu: np.ndarray, s2: Any) -> np.ndarray:
        """Tobit and asymmetric Laplace densities."""
        if self.name == "quantile":
            e = (y - mu) / s2
            return np.asarray(
                np.log(self.p * (1.0 - self.p)) - np.log(s2) - e * (self.p - (e < 0))
            )
        s = np.sqrt(s2)
        out = -0.5 * _LOG_2PI - np.log(s) - 0.5 * ((y - mu) / s) ** 2
        left, right = y <= self.lower, y >= self.upper
        with np.errstate(invalid="ignore"):
            lo = special.log_ndtr((self.lower - mu) / s)
            hi = special.log_ndtr((mu - self.upper) / s)
        return np.where(left, lo, np.where(right, hi, out))

    def log_prior(self, theta: np.ndarray) -> float:
        beta, s2, psi, df = self._split(theta)
        val = self.prior.log_density(beta)
        if self.scaled:
            if self.sigma_rate is not None:
                s = np.sqrt(s2)
                val += np.log(self.sigma_rate) - self.sigma_rate * s - np.log(2.0 * s)
            else:
                val += log_invgamma(s2, self.a0 / 2.0, self.d0 / 2.0)
        for b, th in zip(self.blocks, psi):
            val += b.log_prior(th)
        if self.dof_block is not None:
            val += self.dof_block.log_prior(np.array([df]))
        return float(val)

    def aux_prior_logpdf(self, name: str, value: float) -> float:
        """Log prior density of one covariance parameter (Savage-Dickey)."""
        for b in self.blocks + ([self.dof_block] if self.dof_block else []):
            if name in b.names:
                if isinstance(b, ARMABlock):
                    if b.dim > 1:
                        raise MethodIncompatibility(
                            "The prior of one of several AR or MA coefficients has "
                            "no closed form; compare marginal likelihoods instead.",
                            recovery_hint="Use log_marginal_likelihood() of both fits.",
                        )
                    return b.log_prior(np.array([value]))
                if isinstance(b, VarianceBlock):
                    return float(b.priors[b.names.index(name)].logpdf(value))
                return float(b.prior.logpdf(value))
        raise MethodIncompatibility(f"{name!r} has no stated prior density.")

    # -- starting values ---------------------------------------------------
    def _start_beta(self) -> np.ndarray:
        P, r = self.prior.surrogate()
        y = self.y
        if self.name == "probit":
            # a linear-probability start, on the probit scale
            y = 2.5 * (self.y - self.y.mean())
        X = self.X
        if self.kb > self.k:
            X = np.column_stack([X, np.full(self.n, _ROOT_2_PI)])
        s2 = max(float(np.var(y)), 1e-12)
        ridge = 1e-9 * np.eye(self.kb) if self.kb > self.k else 0.0
        beta = np.linalg.solve(X.T @ X / s2 + P + ridge, X.T @ y / s2 + r)
        if self.kb > self.k:
            beta = np.append(_lstsq(self.X, y, rcond=None)[0], 0.0)
        if self.prior.con is not None:
            beta = self.prior.con.interior(beta)
        return np.asarray(beta, dtype=float)

    def start_u(self) -> np.ndarray:
        beta = self._start_beta()
        parts = [beta]
        if self.scaled:
            e = self.y - self.X @ beta[: self.k]
            s2 = max(float(e @ e) / max(self.n - self.k, 1), 1e-12)
            parts.append(np.array([0.5 * np.log(s2) if self._ald else np.log(s2)]))
        parts.append(np.zeros(self.n_psi))
        if self.dof_block is not None:
            parts.append(np.array([np.log(10.0)]))
        return np.concatenate(parts)

    @property
    def _ald(self) -> bool:
        return self.name == "quantile"

    def mode(self) -> Tuple[np.ndarray, np.ndarray]:
        if self.name == "quantile" or not self.prior.smooth:
            raise MethodIncompatibility(
                "A Laplace approximation needs a smooth posterior with an interior "
                "mode: it is not available for model='quantile', a Laplace prior or "
                "constraints.",
                recovery_hint="Use log_marginal_likelihood(method='bridge').",
            )
        if self._mode is None:
            self._mode, self._mode_cov = find_mode(
                lambda u: -self.log_kernel(u), self.start_u(), what=f"{self.name}"
            )
        assert self._mode is not None and self._mode_cov is not None
        return self._mode, self._mode_cov

    # -- conditional density of the covariance parameters ------------------
    def _psi_target(
        self, beta_e: np.ndarray, lam: Any
    ) -> Callable[[np.ndarray], Tuple[float, float, int]]:
        """Log density of the unconstrained covariance parameters given the
        residuals with ``sigma2`` integrated out, the weighted sum of
        squares and the number of rows.

        ``sigma2`` is integrated under its inverse gamma prior, or under a
        flat prior on ``sigma`` when that prior is exponential (the factor
        ``exp(-rate sigma)`` then enters the acceptance ratio of the joint
        move of :meth:`_move_psi`)."""
        a0, d0 = (self.a0, self.d0) if self.sigma_rate is None else (-1.0, 0.0)
        bad = (-np.inf, np.nan, 0)

        def f(u: np.ndarray) -> Tuple[float, float, int]:
            psi, pos, lp = [], 0, 0.0
            for b in self.blocks:
                part = u[pos : pos + b.dim]
                th = np.asarray(b.from_u(part))
                psi.append(th)
                lp += b.log_prior(th) + b.log_jac(part)
                pos += b.dim
            if not np.isfinite(lp):
                return bad
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                try:
                    e, logdet = self._standardise(psi, beta_e)
                except (linalg.LinAlgError, ValueError):
                    return bad
                ss = float((lam * e * e).sum())
                out = lp - 0.5 * (a0 + e.size) * np.log(d0 + ss) - logdet
            return (float(out), ss, e.size) if np.isfinite(out) else bad

        return f

    def _proposal(self) -> Tuple[np.ndarray, np.ndarray]:
        """Centre and Cholesky factor for the Metropolis moves of the
        covariance parameters, from the profile posterior."""
        if self._psi_prop is None:
            P, r = self.prior.surrogate()
            P, r = P[: self.k, : self.k], r[: self.k]

            def resid(u: np.ndarray) -> np.ndarray:
                psi, pos = [], 0
                for b in self.blocks:
                    psi.append(np.asarray(b.from_u(u[pos : pos + b.dim])))
                    pos += b.dim
                Xw, _ = self._standardise(psi, self.X)
                yw, _ = self._standardise(psi, self.y)
                b_ls = _lstsq(Xw, yw, rcond=None)[0]
                e = yw - Xw @ b_ls
                s2 = max(float(e @ e) / max(e.size - self.k, 1), 1e-300)
                coef = np.linalg.solve(Xw.T @ Xw / s2 + P, Xw.T @ yw / s2 + r)
                return np.asarray(self.y - self.X @ coef)

            def neg(u: np.ndarray) -> float:
                try:
                    val = self._psi_target(resid(u), 1.0)(u)[0]
                except (linalg.LinAlgError, ValueError):
                    val = -np.inf
                return -val if np.isfinite(val) else 1e300

            from scipy import optimize

            fit = optimize.minimize(
                neg,
                np.zeros(self.n_psi),
                method="Nelder-Mead",
                options={"maxiter": 400 * self.n_psi, "xatol": 1e-6, "fatol": 1e-8},
            )
            center = np.asarray(fit.x)
            f = self._psi_target(resid(center), 1.0)
            hess = -numerical_hessian(lambda u: f(u)[0], center, 1e-3)
            vals, vecs = np.linalg.eigh(0.5 * (hess + hess.T))
            # a flat or wrongly curved direction gets a unit step
            vals = np.where(vals > 1e-2, vals, 1.0)
            self._psi_prop = (center, np.asarray(vecs / np.sqrt(vals)))
        return self._psi_prop

    def _move_psi(
        self,
        rng: np.random.Generator,
        u: np.ndarray,
        s2: float,
        target: Callable[[np.ndarray], Tuple[float, float, int]],
    ) -> Tuple[np.ndarray, float, float]:
        """Two random-walk moves and one Student-t independence move, and
        for the squared variance function a move of the length of its
        coefficient vector through infinity. Under an exponential prior on
        ``sigma`` each proposal carries its own draw of ``sigma2``."""
        center, root = self._proposal()
        p = u.size
        lp, hits = target(u)[0], 0
        inv_root = np.linalg.inv(root)
        rate = self.sigma_rate

        def log_q(v: np.ndarray) -> float:
            z = inv_root @ (v - center)
            return float(-0.5 * (5.0 + p) * np.log1p(z @ z / (5.0 * 1.44)))

        square = self.variance is not None and self.variance.link == "square"
        for move in range(4 if square else 3):
            z = rng.standard_normal(p)
            if move == 2:
                cand = center + 1.2 * (root @ z) / np.sqrt(rng.chisquare(5.0) / 5.0)
                extra = log_q(u) - log_q(cand)
            elif move == 3:
                cand, extra = self._through_infinity(rng, u)
            else:
                cand = u + (2.38, 0.8)[move] / np.sqrt(p) * (root @ z)
                extra = 0.0
            lp_c, ss, m = target(cand)
            s2_c = s2
            if rate is not None and np.isfinite(lp_c):
                s2_c = rinvgamma(rng, 0.5 * (m - 1.0), 0.5 * ss)
                extra -= rate * (np.sqrt(s2_c) - np.sqrt(s2))
            if np.log(rng.random()) < lp_c - lp + extra:
                u, lp, s2, hits = cand, lp_c, s2_c, hits + 1
        return u, s2, hits / (4.0 if square else 3.0)

    def _through_infinity(
        self, rng: np.random.Generator, u: np.ndarray
    ) -> Tuple[np.ndarray, float]:
        """``sigma2 (1 + z'a)^2`` is nearly the same function at ``a = c d``
        for c large and c large negative, so the two ends are joined: with
        ``c = tan(phi)`` the angle moves on a circle."""
        assert self.variance is not None
        dim = self.variance.dim
        a = u[:dim]
        width = 1.0 / np.maximum(np.sqrt((self.variance.Z**2).mean(axis=0)), 1e-300)
        v = a / width
        r = float(np.sqrt(v @ v))
        if not r > 0:
            return u, 0.0
        phi = np.arctan(r) + np.pi * (rng.random() - 0.5)
        c = float(np.tan(phi))
        out = u.copy()
        out[:dim] = width * (c / r) * v
        # volume element c^(dim - 1) dc, and dc = (1 + c^2) d phi
        jac = np.log1p(c * c) - np.log1p(r * r)
        return out, float(jac + (dim - 1) * (np.log(abs(c)) - np.log(r)))

    def _move_skew(
        self, rng: np.random.Generator, theta: np.ndarray
    ) -> Tuple[np.ndarray, float]:
        """Moves of the skewness coefficient with the half-normal variables
        integrated out, along the line that keeps the mean and the average
        variance of the errors. The map is a shear, so the ratio of the
        posterior densities is the acceptance ratio."""
        k, at = self.k, self.sigma2_index
        if self._shift is None:
            v = _lstsq(self.X, np.ones(self.n), rcond=None)[0]
            ok = np.allclose(self.X @ v, 1.0)
            self._shift = v if ok else np.zeros(k)
        _, s2, psi, _ = self._split(theta)
        g2 = float(np.mean(np.exp(2.0 * np.broadcast_to(self._log_g(psi), (self.n,)))))
        c = (1.0 - 2.0 / np.pi) / g2
        delta, hits = float(theta[k]), 0
        total = s2 + c * delta**2
        top = float(np.sqrt(total / c))
        lp = self.log_lik(theta) + self.log_prior(theta)
        for move in range(3):
            if move == 0:
                new = top * (2.0 * rng.random() - 1.0)
            elif move == 1:
                new = delta + 0.2 * top * rng.standard_normal()
            else:
                new = -delta
            if abs(new) >= top:
                continue
            cand = theta.copy()
            cand[:k] += (delta - new) * _ROOT_2_PI * self._shift
            cand[k], cand[at] = new, total - c * new**2
            lp_c = self.log_prior(cand)
            if np.isfinite(lp_c):
                lp_c += self.log_lik(cand)
            if np.log(rng.random()) < lp_c - lp:
                theta, delta, lp, hits = cand, new, lp_c, hits + 1
        return theta, hits / 3.0

    def _move_dof(
        self, rng: np.random.Generator, df: float, z2: np.ndarray
    ) -> Tuple[float, int]:
        """Random walks on ``log(dof)`` with the mixing variables out."""
        assert self.dof_block is not None
        n = z2.size

        def target(v: float) -> float:
            d = float(np.exp(v))
            return float(
                n
                * (
                    special.gammaln(0.5 * (d + 1.0))
                    - special.gammaln(0.5 * d)
                    - 0.5 * np.log(d)
                )
                - 0.5 * (d + 1.0) * np.log1p(z2 / d).sum()
                + float(self.dof_block.prior.logpdf(d))  # type: ignore[union-attr]
                + v
            )

        cur, hits = float(np.log(df)), 0
        lp = target(cur)
        for step in (0.3, 1.0, 2.0):
            cand = cur + step * rng.standard_normal()
            lp_c = target(cand) if abs(cand) < 50 else -np.inf
            if np.log(rng.random()) < lp_c - lp:
                cur, lp, hits = cand, lp_c, hits + 1
        return float(np.exp(cur)), hits

    # -- the sampler -------------------------------------------------------
    def sample(
        self,
        rng: np.random.Generator,
        n_iter: int,
        jitter: bool,
        start: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        theta = self.from_u(self.start_u()) if start is None else np.array(start, float)
        if start is None and self.n_psi:
            pos = self.kb + int(self.scaled)
            u0 = self.to_u(theta)
            center, root = self._proposal()
            u0[pos : pos + self.n_psi] = center
            if jitter:
                u0[pos : pos + self.n_psi] += (
                    2.0 * root @ rng.standard_normal(self.n_psi)
                )
            theta = self.from_u(u0)
        if start is None and jitter:
            sd = np.sqrt(
                np.diag(_pinv(self.X.T @ self.X))
                * max(float(np.var(self.y - self.X @ theta[: self.k])), 1e-12)
            )
            beta = theta[: self.kb].copy()
            beta[: self.k] += 2.0 * sd * rng.standard_normal(self.k)
            if self.prior.con is None or bool(self.prior.con.holds(beta)):
                theta[: self.kb] = beta
        if self.prior.con is not None and not bool(
            self.prior.con.holds(theta[: self.kb])
        ):
            raise MethodIncompatibility(
                "sp.bayes_regress(ar= / ma= / variance=): the starting values violate "
                "the constraints.",
                recovery_hint="Pass inits= inside the constraints, or none.",
            )
        first = theta.copy()
        out = np.empty((n_iter, theta.size))
        beta, s2, psi, df = self._split(theta)
        beta, psi = beta.copy(), [p.copy() for p in psi]
        hits = np.zeros(2)
        X, y, n = self.X, self.y, self.n
        lo = hi = None
        if self.name == "probit":
            lo = np.where(y > 0.5, 0.0, -np.inf)
            hi = np.where(y > 0.5, np.inf, 0.0)
        lost = self.arma.lost if self.arma is not None else 0
        for it in range(n_iter):
            if self.name == "skewnormal":
                row_in = np.concatenate([beta, [s2], *psi])
                row_in, h = self._move_skew(rng, row_in)
                hits[1] += h
                beta, s2 = row_in[: self.kb], float(row_in[self.kb])
            mu = X @ beta[: self.k]
            lam: Any = 1.0  # precision multipliers of the standardised rows
            z, D = y, X
            # 1. latent data (with the degrees of freedom collapsed)
            if self.name == "t":
                e, _ = self._standardise(psi, y - mu)
                z2 = e * e / s2
                if self.dof_block is not None:
                    df, h = self._move_dof(rng, df, z2)
                    hits[1] += h / 3.0
                lam = rng.gamma(0.5 * (df + 1.0), 2.0 / (df + z2))
            elif self.name == "skewnormal":
                # W_i ~ N(0, 1) on (0, inf); var(e_i) = s2 g_i^2
                v = s2 * np.exp(2.0 * np.broadcast_to(self._log_g(psi), (n,)))
                delta = beta[self.k]
                tot = v + delta * delta
                latent = rtruncnorm(rng, delta * (y - mu) / tot, np.sqrt(v / tot), 0.0)
                D = np.column_stack([X, latent])
            elif self.name == "probit":
                assert lo is not None and hi is not None
                z = rtruncnorm(rng, mu, 1.0, lo, hi)
            elif self.name == "tobit":
                z = y.copy()
                s = np.sqrt(s2)
                if self.left.any():
                    z[self.left] = rtruncnorm(
                        rng, mu[self.left], s, -np.inf, self.lower
                    )
                if self.right.any():
                    z[self.right] = rtruncnorm(
                        rng, mu[self.right], s, self.upper, np.inf
                    )
            elif self.name == "quantile":
                dlt = np.maximum(np.abs(y - mu) / np.sqrt(self.tau2 * s2), 1e-10)
                gam2 = 2.0 / s2 + self.theta**2 / (self.tau2 * s2)
                vq = np.maximum(1.0 / rng.wald(np.sqrt(gam2) / dlt, gam2), 1e-12)
                z = y - self.theta * vq
                lam = 1.0 / (self.tau2 * vq)
            # 2. mixing variances of the prior
            mix = self.prior.draw_mix(rng, beta)
            # 3. covariance parameters, then the scale
            resid = z - D @ beta
            if self.blocks:
                u = np.concatenate([b.to_u(p) for b, p in zip(self.blocks, psi)])
                u, s2, h = self._move_psi(rng, u, s2, self._psi_target(resid, lam))
                hits[0] += h
                pos, psi = 0, []
                for b in self.blocks:
                    psi.append(np.asarray(b.from_u(u[pos : pos + b.dim])))
                    pos += b.dim
            if self.scaled:
                e, _ = self._standardise(psi, resid)
                ss = float((lam * e * e).sum())
                s2 = self._draw_scale(rng, s2, ss, e.size, lam)
            # 4. coefficients
            if self.blocks or self.w is not None:
                Dw, _ = self._standardise(psi, D)
                zw, _ = self._standardise(psi, z)
            else:
                Dw, zw = D, z
            Dl = Dw * lam[:, None] if np.ndim(lam) else Dw
            P, r = self.prior.normal_form(mix)
            beta = self.prior.draw_beta(
                rng, P + Dl.T @ Dw / s2, r + Dl.T @ zw / s2, beta
            )
            row = [beta]
            if self.scaled:
                row.append(np.array([s2]))
            row += psi
            if self.dof_block is not None:
                row.append(np.array([df]))
            out[it] = np.concatenate(row)
        extras: Dict[str, Any] = {}
        if self.blocks:
            extras["covariance_accept"] = float(hits[0] / n_iter)
        if self.dof_block is not None:
            extras["dof_accept"] = float(hits[1] / n_iter)
        if self.name == "skewnormal":
            extras["skew_accept"] = float(hits[1] / n_iter)
        if lost:
            extras["conditioned_on"] = lost
        return {
            "draws": out,
            "accept": None,
            "extras": extras,
            "start": first,
            "state": out[-1].copy(),
        }

    def _draw_scale(
        self, rng: np.random.Generator, s2: float, ss: float, m: int, lam: Any
    ) -> float:
        if self.name == "quantile":
            # v_i is Exponential(mean sigma): sum(v) + half the weighted ss
            vq = 1.0 / (self.tau2 * lam)
            rate = self.d0 / 2.0 + float(vq.sum()) + 0.5 * ss
            return rinvgamma(rng, self.a0 / 2.0 + 1.5 * self.n, rate)
        if self.sigma_rate is None:
            return rinvgamma(rng, 0.5 * (self.a0 + m), 0.5 * (self.d0 + ss))
        # sigma ~ Exponential: independence Metropolis, flat-prior proposal
        prop = rinvgamma(rng, 0.5 * (m - 1.0), 0.5 * ss)
        ratio = -self.sigma_rate * (np.sqrt(prop) - np.sqrt(s2))
        return prop if np.log(rng.random()) < ratio else s2

    # -- prediction --------------------------------------------------------
    def linear_predictor(self, draws: np.ndarray, X: np.ndarray) -> np.ndarray:
        eta = draws[:, : self.k] @ X.T
        if self.name == "skewnormal":
            # the conditional mean: the skewed part does not average to zero
            eta = eta + _ROOT_2_PI * draws[:, [self.k]]
        return np.asarray(eta)

    def expected_value(self, eta: np.ndarray) -> np.ndarray:
        return np.asarray(special.ndtr(eta)) if self.name == "probit" else eta

    def _sd(self, draws: np.ndarray, aux: Any) -> np.ndarray:
        """Standard deviation (scale) by draw and row."""
        if self.fixed_scale is not None:
            return np.full((draws.shape[0], 1), self.fixed_scale)
        s = draws[:, [self.sigma2_index]]
        if self.name == "quantile":
            return s
        lg: Any = 0.0
        w, Z = (self.w, None) if aux is None else aux
        if w is not None:
            lg = -0.5 * np.log(np.asarray(w, dtype=float))[None, :]
        if self.variance is not None:
            pos = self.kb + 1
            gam = draws[:, pos : pos + self.variance.dim]
            lg = lg + self.variance.log_g(gam, Z).T
        return np.asarray(np.sqrt(s) * np.exp(lg))

    def pointwise(
        self, draws: np.ndarray, y: np.ndarray, X: np.ndarray, aux: Any = None
    ) -> np.ndarray:
        """Log density of every observation under every draw."""
        if self.arma is not None:
            raise MethodIncompatibility(
                "Observations with autocorrelated errors are not independent given "
                "the parameters, so a pointwise log-likelihood (sp.loo, sp.waic) is "
                "not defined.",
                recovery_hint="Compare models with log_marginal_likelihood() and "
                "sp.bayes_factor.",
            )
        eta = draws[:, : self.k] @ X.T
        if self.name == "probit":
            return np.asarray(special.log_ndtr(np.where(y > 0.5, eta, -eta)))
        sd = self._sd(draws, aux)
        if self.name == "quantile":
            return self._plain_logpdf(y, eta, sd)
        if self.name == "tobit":
            return self._plain_logpdf(y, eta, sd**2)
        if self.name == "t":
            df = draws[:, [-1]] if self.dof_block is not None else self.df
            return np.asarray(stats.t.logpdf((y - eta) / sd, df) - np.log(sd))
        if self.name == "skewnormal":
            return _skew_logpdf(y - eta, draws[:, [self.k]], 1.0, np.log(sd))
        return np.asarray(-0.5 * _LOG_2PI - np.log(sd) - 0.5 * ((y - eta) / sd) ** 2)

    def simulate(
        self, draws: np.ndarray, X: np.ndarray, rng: np.random.Generator, aux: Any
    ) -> np.ndarray:
        """One outcome per draw and row from the predictive distribution."""
        shape = (draws.shape[0], X.shape[0])
        eta = draws[:, : self.k] @ X.T
        if self.name == "probit":
            return np.asarray(rng.uniform(size=shape) < special.ndtr(eta), float)
        sd = self._sd(draws, aux)
        if self.name == "quantile":
            z = rng.exponential(size=shape)
            u = rng.standard_normal(shape)
            return np.asarray(eta + sd * (self.theta * z + np.sqrt(self.tau2 * z) * u))
        if self.arma is not None:
            if X is not self.X:
                raise MethodIncompatibility(
                    "posterior_predict() with AR or MA errors simulates paths over "
                    "the estimation sample; new rows have no place in time."
                )
            pos = self.n_par - self.arma.dim
            noise = np.vstack(
                [self.arma.simulate(rng, d[pos:], shape[1]) for d in draws]
            )
        elif self.name == "t":
            df = draws[:, [-1]] if self.dof_block is not None else self.df
            noise = rng.standard_t(np.broadcast_to(df, shape))
        else:
            noise = rng.standard_normal(shape)
        out = eta + sd * noise
        if self.name == "skewnormal":
            out = out + draws[:, [self.k]] * np.abs(rng.standard_normal(shape))
        if self.name == "tobit":
            out = np.clip(out, self.lower, self.upper)
        return np.asarray(out)

    def residual_variance(
        self, draws: np.ndarray, mu: np.ndarray
    ) -> Optional[np.ndarray]:
        """Average residual variance by draw."""
        if self.name == "probit":
            return np.asarray((mu * (1.0 - mu)).mean(axis=1))
        if self.name not in GAUSSIAN:
            return None
        var = (self._sd(draws, None) ** 2).mean(axis=1)
        if self.name == "t":
            df = draws[:, -1] if self.dof_block is not None else self.df
            if np.any(np.asarray(df) <= 2):
                return None
            var = var * df / (df - 2.0)
        if self.name == "skewnormal":
            var = var + draws[:, self.k] ** 2 * (1.0 - 2.0 / np.pi)
        if self.arma is not None:
            pos = self.n_par - self.arma.dim
            if self.arma.kind == "ma":
                var = var * (1.0 + (draws[:, pos:] ** 2).sum(axis=1))
            else:
                from ._error_blocks import ar_autocov

                var = var * np.array([ar_autocov(d[pos:])[0] for d in draws])
        return np.asarray(var)


def _skew_logpdf(e: np.ndarray, delta: Any, s2: Any, log_g: Any) -> np.ndarray:
    """Density of ``delta |Z| + N(0, s2 g^2)`` at ``e``: skew normal with
    scale ``omega^2 = s2 g^2 + delta^2`` and shape ``delta / (s g)``."""
    v = s2 * np.exp(2.0 * log_g)
    om2 = v + delta * delta
    return np.asarray(
        np.log(2.0)
        - 0.5 * (_LOG_2PI + np.log(om2))
        - 0.5 * e * e / om2
        + special.log_ndtr(delta * e / np.sqrt(v * om2))
    )
