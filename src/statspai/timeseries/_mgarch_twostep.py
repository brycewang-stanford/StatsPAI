"""Two-step estimation of :func:`statspai.mgarch`: univariate GARCH models
first, the correlations (or the copula) of their standardised residuals
second.

The correlation target is the sample covariance matrix (divisor ``T - 1``,
as in rmgarch) of the standardised residuals, or of their t or normal
scores for a copula.

Covariance of the estimates
---------------------------
The second-step likelihood takes the standardised residuals and the target
as given. Both are estimated, so the second-step Hessian alone understates
the uncertainty. ``vce='robust'`` stacks all the estimating equations (the
univariate scores, the moments behind the target and the second-step score)
and uses the sandwich of that just-identified system (Engle and Sheppard's
argument, with the target as a further set of estimated parameters).
``vce='oim'`` inverts the information matrix of each step on its own, as
Tsay's ``MTS::dccPre`` / ``dccFit`` do.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..exceptions import NumericalInstability
from . import _garch_dists as _gd
from . import _garch_numerics as _gn
from . import _mgarch_core as _mc
from . import _smooth_derivs as _sd
from ._garch_ext_filter import RUGARCH_MODELS, Layout, filter_ext
from ._mgarch_models import corr_vector, dcc_path, ll_terms, tri_index, vcc_path


class Marginal:
    """One first-step fit: the estimates of :func:`statspai.garch` and its
    likelihood as a function of the parameters."""

    def __init__(
        self,
        y: np.ndarray,
        name: str,
        X: np.ndarray,
        x_names: Sequence[str],
        mean: bool,
        p: int,
        q: int,
        presample: str,
        constraints: str,
        model: str = "garch",
        dist: str = "normal",
    ) -> None:
        from .garch import garch

        self.name = name
        self.y = np.ascontiguousarray(y, dtype=float)
        self.X = X if X.shape[1] else None
        self.model, self.dist = model, dist
        self.presample = presample if model in RUGARCH_MODELS else "stata"
        self.fit = garch(
            self.y,
            p=p,
            q=q,
            mean=mean,
            presample=self.presample,
            dist=dist,
            model=model,
            exog=self.X,
            constraints=constraints,  # type: ignore[arg-type]
        )
        self.theta = np.asarray(self.fit.coef, float)
        n_g = 0 if model in ("garch", "igarch") else q
        self.layout = Layout(
            mean, 0, 0, (), model, q, n_g, p, dist, tuple(x_names)
        )  # fmt: skip
        self.names = [f"{name}:{nm}" for nm in self.layout.names(())]
        s2 = float(np.var(self.y))
        self.scale = np.ones(self.theta.size)
        if mean:
            self.scale[0] = np.sqrt(s2)
        if self.X is not None:
            size = np.sqrt(np.mean(self.X**2, axis=0))
            self.scale[self.layout.j_x : self.layout.j_psi] = np.sqrt(s2) / size
        if model not in ("egarch", "aparch", "tgarch"):
            self.scale[self.layout.jv] = s2

    @property
    def regular(self) -> bool:
        """Whether the estimate is an interior maximum."""
        se = np.asarray(self.fit.se_vec, float)
        diag = self.fit.diagnostics or {}
        return bool(np.all(np.isfinite(se)) and not diag.get("stationarity_boundary"))

    def filter(self, theta: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Variances, residuals and log-likelihood terms at ``theta``."""
        s2, eps, _, ll = filter_ext(
            theta, self.y, self.layout, self.presample, False, None, self.X
        )
        return s2, eps, ll

    def dist_params(self, theta: np.ndarray) -> Tuple[float, ...]:
        return self.layout.dist_params(np.asarray(theta, float))

    def standardized(self, theta: np.ndarray) -> np.ndarray:
        s2, eps, _ = self.filter(theta)
        out: np.ndarray = eps / np.sqrt(s2)
        return out

    def uniform(self, theta: np.ndarray) -> np.ndarray:
        """Probability integral transform of the standardised residuals."""
        from scipy.stats import norm
        from scipy.stats import t as student

        z = self.standardized(theta)
        if self.dist == "normal":
            u = norm.cdf(z)
        elif self.dist == "t":
            nu = self.dist_params(theta)[0]
            u = student.cdf(z * np.sqrt(nu / (nu - 2.0)), nu)
        else:
            extra = self.dist_params(theta)
            u = np.array([_gd.cdf(float(v), self.dist, extra) for v in z])
        out: np.ndarray = np.clip(u, 1e-12, 1.0 - 1e-12)
        return out


def cov2cor(S: np.ndarray) -> np.ndarray:
    d = np.sqrt(np.diag(S))
    R: np.ndarray = S / np.outer(d, d)
    np.fill_diagonal(R, 1.0)
    return R


def sample_cov(z: np.ndarray) -> np.ndarray:
    c = z - z.mean(axis=0)
    out: np.ndarray = c.T @ c / (z.shape[0] - 1.0)
    return out


class CorrelationStep:
    """Second step of the CCC, DCC and VCC models: the log likelihood of
    ``z_t`` with correlation ``R_t`` (Gaussian, or a unit-variance
    multivariate t), as a function of ``(a, b, nu)`` for a given
    ``state`` (the first-step output) and ``target``. The interface is the
    one :mod:`._mgarch_fit` maximises."""

    def __init__(
        self, state: np.ndarray, kind: str, dist: str, presample: str, window: int
    ) -> None:
        self.kind, self.dist = kind, dist
        self.presample, self.window = presample, window
        self.state = np.ascontiguousarray(state)
        self.T, self.k = state.shape
        self.names = [] if kind == "ccc" else ["a", "b"]
        self.bounds: List[Any] = [(1e-8, 0.9999)] * len(self.names)
        if dist == "t":
            self.names.append("nu")
            self.bounds.append((2.01, 1e4))
        self.scale = np.ones(len(self.names))

    def data(self, theta: np.ndarray, state: np.ndarray) -> np.ndarray:
        """What the correlation recursion runs on."""
        return state

    def adjust(self, x: np.ndarray, theta: np.ndarray) -> Any:
        """Subtracted from the joint log density (copulas)."""
        return 0.0

    def path(
        self, theta: np.ndarray, x: np.ndarray, tau: np.ndarray
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """``R_t`` and the correlation state one date ahead."""
        # Engle's Q is centred on the second moments themselves
        target = np.ascontiguousarray(tau if self.kind == "dcc" else cov2cor(tau))
        if self.kind == "ccc":
            R = np.ascontiguousarray(np.broadcast_to(target, (self.T, self.k, self.k)))
            return R, None
        a, b = float(theta[0]), float(theta[1])
        if self.kind == "dcc":
            return dcc_path(x, target, a, b, self.presample)
        full = vcc_path(x, target, a, b, self.presample, self.window)
        return np.ascontiguousarray(full[:-1]), full[-1]

    def nu_of(self, theta: np.ndarray) -> Optional[float]:
        return float(theta[-1]) if self.dist == "t" else None

    def terms_at(
        self, theta: np.ndarray, state: np.ndarray, tau: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """Likelihood terms; ``tau=None`` computes the target from
        ``(theta, state)``."""
        with np.errstate(all="ignore"):
            x = self.data(theta, state)
            R, _ = self.path(theta, x, sample_cov(x) if tau is None else tau)
            logdet, quad = _mc.kernel(_mc._quad_terms_loop)(x, R)
            ll = ll_terms(logdet, quad, self.k, self.nu_of(theta))
            out: np.ndarray = ll - self.adjust(x, theta)
        return out

    def terms(self, theta: np.ndarray) -> np.ndarray:
        return self.terms_at(theta, self.state)

    def feasible(self, theta: np.ndarray) -> bool:
        if self.dist == "t" and not theta[-1] > 2.0:
            return False
        return bool(self.kind == "ccc" or theta[0] + theta[1] < 1.0)

    def starts(self) -> List[np.ndarray]:
        tail = [8.0] if self.dist == "t" else []
        if self.kind == "ccc":
            return [np.array(tail)]
        grid = ((0.02, 0.96), (0.05, 0.9), (0.1, 0.7), (0.05, 0.5))
        return [np.array([a, b] + tail) for a, b in grid]

    def normalize(self, theta: np.ndarray) -> np.ndarray:
        return theta


class CopulaStep(CorrelationStep):
    """Second step of a normal or t copula with DCC correlations. The
    state holds ``u_it = F_i(z_it)`` by the first-step distribution; the
    recursion runs on the normal or the unit-variance t(nu) quantiles
    ``x_it`` of ``u_it``, and the density is ``log f_k(x_t; R_t) - sum_i
    log f_1(x_it)``."""

    def __init__(self, state: np.ndarray, dist: str) -> None:
        # rmgarch's start of the recursion, whatever the start of the margins
        self._seen: Dict[Any, np.ndarray] = {}
        super().__init__(state, "dcc", dist, "cgarch", state.shape[1] + 1)

    def data(self, theta: np.ndarray, state: np.ndarray) -> np.ndarray:
        nu = float(theta[-1]) if self.dist == "t" else 0.0
        return np.column_stack([self._quantiles(u, nu) for u in state.T])

    def _quantiles(self, u: np.ndarray, nu: float) -> np.ndarray:
        """Quantiles of one series. The derivatives of the covariance move
        one series at a time, so the last ones computed are kept."""
        from scipy.special import ndtri, stdtrit

        key = (nu, u.tobytes())
        if key not in self._seen:
            if len(self._seen) > 256:
                self._seen.clear()
            self._seen[key] = (
                stdtrit(nu, u) * np.sqrt((nu - 2.0) / nu) if nu else ndtri(u)
            )
        return self._seen[key]

    def adjust(self, x: np.ndarray, theta: np.ndarray) -> Any:
        extra = (float(theta[-1]),) if self.dist == "t" else ()
        return _gd.log_density(x, self.dist, extra).sum(axis=1)


def first_step_state(
    marginals: Sequence[Marginal], thetas: Sequence[np.ndarray], copula: bool
) -> np.ndarray:
    cols = [
        m.uniform(th) if copula else m.standardized(th)
        for m, th in zip(marginals, thetas)
    ]
    return np.ascontiguousarray(np.column_stack(cols))


def _symmetric(v: np.ndarray, k: int) -> np.ndarray:
    ii, jj = tri_index(k)
    M = np.zeros((k, k))
    M[ii, jj] = v
    M[jj, ii] = v
    return M


def two_step_vcov(
    marginals: Sequence[Marginal],
    step: CorrelationStep,
    theta2: np.ndarray,
    vce: str,
    fixed: Sequence[int] = (),
) -> Dict[str, Any]:
    """Covariance matrix of ``(theta1, theta2)``; see the module docstring.

    Returns ``vcov`` (NaN rows for the ``fixed`` positions of ``theta2``)
    and ``decrement``; for ``kind='ccc'`` also ``rho_vcov`` and
    ``rho_cross``, the blocks of the constant correlations."""
    thetas = [m.theta for m in marginals]
    cuts = np.cumsum([0] + [t.size for t in thetas])
    K1, K2 = int(cuts[-1]), theta2.size
    T, k = step.T, step.k
    copula = isinstance(step, CopulaStep)
    ii, jj = tri_index(k)
    scale1 = np.concatenate([m.scale for m in marginals])
    theta1 = np.concatenate(thetas)

    H1 = np.zeros((K1, K1))
    S1 = np.empty((T, K1))
    for m, th, lo, hi in zip(marginals, thetas, cuts[:-1], cuts[1:]):

        def terms(r: np.ndarray, m: Marginal = m) -> np.ndarray:
            return m.filter(r)[2]

        def raw(r: np.ndarray, m: Marginal = m) -> float:
            return float(-np.sum(m.filter(r)[2]))

        H1[lo:hi, lo:hi] = _sd.information(raw, th, m.scale)
        S1[:, lo:hi] = _sd.scores(raw, terms, th, m.scale)

    seen: Dict[Any, np.ndarray] = {}

    def state_of(th1: np.ndarray) -> np.ndarray:
        # a difference step moves one univariate model: keep the others
        cols = []
        for i, m in enumerate(marginals):
            part = th1[cuts[i] : cuts[i + 1]]
            key = (i, part.tobytes())
            if key not in seen:
                if len(seen) > 256:
                    seen.clear()
                seen[key] = m.uniform(part) if copula else m.standardized(part)
            cols.append(seen[key])
        return np.column_stack(cols)

    free = [i for i in range(K2) if i not in set(fixed)]
    full = np.full((K1 + K2, K1 + K2), np.nan)
    keep = np.concatenate([np.arange(K1), K1 + np.array(free, dtype=int)]).astype(int)
    if vce == "oim":
        blocks = np.zeros((K1 + len(free), K1 + len(free)))
        blocks[:K1, :K1] = _inverse(H1, scale1)
        dec = 0.0
        if free:
            from ._mgarch_fit import covariance

            sub = covariance(step, theta2, "oim", list(fixed))
            dec = sub["decrement"]
            if sub["vcov"] is None:
                return {"vcov": None, "decrement": np.nan}
            blocks[K1:, K1:] = sub["vcov"][np.ix_(free, free)]
        full[np.ix_(keep, keep)] = blocks
        return {"vcov": full, "decrement": dec}

    def expand(r: np.ndarray) -> np.ndarray:
        th = theta2.copy()
        th[free] = r
        return th

    def target_of(th1: np.ndarray, r: np.ndarray) -> np.ndarray:
        out: np.ndarray = sample_cov(step.data(expand(r), state_of(th1)))[ii, jj]
        return out

    r2 = theta2[free]
    tau0 = target_of(theta1, r2)
    n_tau, n2 = tau0.size, len(free)
    i_tau = np.arange(K1, K1 + n_tau)
    i2 = np.arange(K1 + n_tau, K1 + n_tau + n2)
    n = K1 + n_tau + n2
    scale = np.concatenate([scale1, np.ones(n_tau), np.asarray(step.scale)[free]])
    v0 = np.concatenate([theta1, tau0, r2])

    def l2(v: np.ndarray) -> np.ndarray:
        return step.terms_at(
            expand(v[i2]), state_of(v[:K1]), _symmetric(v[i_tau], k)
        )  # fmt: skip

    J = np.zeros((n, n))
    M = np.zeros((T, n))
    J[:K1, :K1], M[:, :K1] = H1, S1
    x = step.data(theta2, state_of(theta1))
    c = x - x.mean(axis=0)
    M[:, i_tau] = c[:, ii] * c[:, jj] * T / (T - 1.0) - tau0
    J[np.ix_(i_tau, np.arange(K1))] = -T * _gn.numeric_scores(
        lambda r: target_of(r, r2), theta1, scale1
    )
    J[np.ix_(i_tau, i_tau)] = T * np.eye(n_tau)
    dec = 0.0
    if n2:
        s2 = scale[i2]
        if copula and step.dist == "t":
            J[np.ix_(i_tau, i2)] = -T * _gn.numeric_scores(
                lambda r: target_of(theta1, r), r2, s2
            )
        M[:, i2] = _gn.numeric_scores(
            lambda r: l2(np.concatenate([v0[: K1 + n_tau], r])), r2, s2
        )
        J[i2] = _cross_hessian(lambda r: float(-np.sum(l2(r))), v0, scale, i2)
        own = np.sum(
            _gn.numeric_scores(
                lambda r: step.terms_at(expand(r), step.state), r2, s2
            ),
            axis=0,
        )  # fmt: skip
        H22 = J[np.ix_(i2, i2)]
        dec = float(own @ np.linalg.solve((H22 + H22.T) / 2.0, own))
    if not (np.all(np.isfinite(J)) and np.all(np.isfinite(M))):
        raise NumericalInstability(
            "mgarch: the derivatives of the two-step likelihood are not finite "
            "at the estimates.",
            recovery_hint="Refit with estimation='ml', or check the univariate "
            "fits with sp.garch.",
        )
    D = np.outer(scale, scale)
    Ji = np.linalg.inv(J * D)
    Ms = M * scale
    V = Ji @ (Ms.T @ Ms) @ Ji.T * D
    sel = np.concatenate([np.arange(K1), i2]).astype(int)
    full[np.ix_(keep, keep)] = V[np.ix_(sel, sel)]
    out: Dict[str, Any] = {"vcov": full, "decrement": dec}
    if step.kind == "ccc":
        G = _gn.numeric_scores(
            lambda v: corr_vector(cov2cor(_symmetric(v, k))), tau0, np.ones(n_tau)
        )
        out["rho_vcov"] = G @ V[np.ix_(i_tau, i_tau)] @ G.T
        out["rho_cross"] = G @ V[np.ix_(i_tau, sel)]
    return out


def _inverse(H: np.ndarray, scale: np.ndarray) -> np.ndarray:
    D = np.outer(scale, scale)
    out: np.ndarray = np.linalg.inv(H * D) * D
    return out


def _cross_hessian(
    fun: Any, theta: np.ndarray, scale: np.ndarray, rows: np.ndarray
) -> np.ndarray:
    """Rows ``rows`` of the Hessian of ``fun``, by central differences
    extrapolated from two step sizes."""

    def at(rel: float) -> np.ndarray:
        h = _gn.steps(theta, scale, rel)
        K = theta.size
        out = np.empty((rows.size, K))
        for r, i in enumerate(rows):
            for c in range(K):
                ei, ec = np.zeros(K), np.zeros(K)
                ei[i], ec[c] = h[i], h[c]
                out[r, c] = (
                    fun(theta + ei + ec)
                    - fun(theta + ei - ec)
                    - fun(theta - ei + ec)
                    + fun(theta - ei - ec)
                ) / (4.0 * h[i] * h[c])
        return out

    out: np.ndarray = (4.0 * at(1e-4) - at(2e-4)) / 3.0
    return out
