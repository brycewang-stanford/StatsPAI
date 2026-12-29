"""Extended estimating equations: a generalized linear model whose link and
variance function are estimated with the coefficients."""

from __future__ import annotations

from typing import Any, Dict, NamedTuple, Optional, Tuple

import numpy as np
import pandas as pd

from .._input_validation import weight_rule
from ..core._call_record import records_call
from ..core._linalg import lstsq as _lstsq
from ..core._units import column_scales, unscale_matrix
from ..exceptions import ConvergenceFailure, MethodIncompatibility
from ._mean_build import designer, prepare
from ._mean_result import MeanModelResult, covariate_moves
from ._optim_helpers import require_two_clusters, se_from_vcov

_SERIES = 0.05
_TERMS = 14


def _log1p_ratio(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """``log(1 + x) / x`` and ``(x / (1 + x) - log(1 + x)) / x^2``, smooth at
    zero and complex-safe."""
    small = np.abs(x) < _SERIES
    s = np.where(small, x, 0.0)
    a, b = np.zeros_like(s), np.zeros_like(s)
    for k in range(_TERMS, 0, -1):
        sign = 1.0 if k % 2 else -1.0
        a = a * s + sign / k
        if k >= 2:
            b = b * s + sign * (1.0 - 1.0 / k)
    v = np.where(small, 1.0, x)
    lg = np.log(1.0 + v)
    return (
        np.where(small, a, lg / v),
        np.where(small, b, (v / (1.0 + v) - lg) / (v * v)),
    )


class _Moments(NamedTuple):
    mu: np.ndarray
    d_eta: np.ndarray
    d_lam: np.ndarray


def _inverse_link(eta: np.ndarray, lam: Any) -> _Moments:
    """Mean and derivatives at ``(mu^lambda - 1) / lambda = eta``."""
    x = lam * eta
    ratio, curve = _log1p_ratio(x)
    mu = np.exp(eta * ratio)
    return _Moments(mu, mu / (1.0 + x), mu * eta * eta * curve)


def _domain(eta: np.ndarray, lam: float) -> bool:
    return bool(np.all(1.0 + lam * eta > 1e-10) and np.all(np.isfinite(eta)))


class _System:
    """Estimating equations of Basu and Rathouz (2005)."""

    def __init__(
        self,
        X: np.ndarray,
        y: np.ndarray,
        w: np.ndarray,
        variance: str,
        power: Optional[float],
        link: Optional[float],
    ) -> None:
        self.X, self.y, self.w = X, y, w
        self.k = X.shape[1]
        self.variance, self.power, self.link = variance, power, link
        self.free_link = link is None
        self.n_theta = 2 if (variance == "quadratic" or power is None) else 1
        self.size = self.k + int(self.free_link) + self.n_theta

    def split(self, t: np.ndarray) -> Tuple[np.ndarray, Any, np.ndarray]:
        at = self.k + int(self.free_link)
        lam = t[self.k] if self.free_link else self.link
        return t[: self.k], lam, t[at:]

    def var(self, mu: np.ndarray, th: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """``V`` and its derivatives in the free variance parameters."""
        if self.variance == "quadratic":
            D = np.column_stack([mu, mu * mu])
            return D @ th, D
        p = th[1] if self.n_theta == 2 else self.power
        base = np.exp(p * np.log(mu))
        D = base[:, None]
        if self.n_theta == 2:
            D = np.column_stack([base, th[0] * base * np.log(mu)])
        return th[0] * base, D

    def ok(self, t: np.ndarray) -> bool:
        b, lam, th = self.split(t)
        eta = self.X @ b
        if not np.all(np.isfinite(t)) or not _domain(eta, float(lam)):
            return False
        with np.errstate(all="ignore"):
            mu = _inverse_link(eta, lam).mu
            V = self.var(mu, th)[0]
        return bool(np.all(np.isfinite(V)) and np.all(V > 0) and np.all(mu > 0))

    def phi(self, t: np.ndarray) -> np.ndarray:
        """Weighted contributions, one row per observation."""
        b, lam, th = self.split(t)
        eta = self.X @ b
        m = _inverse_link(eta, lam)
        V, D = self.var(m.mu, th)
        r = self.y - m.mu
        u = self.w * r / V
        cols = [self.X * (u * m.d_eta)[:, None]]
        if self.free_link:
            cols.append((u * m.d_lam)[:, None])
        cols.append(D * (self.w * (r * r - V) / (V * V))[:, None])
        return np.hstack(cols)

    # ------------------------------------------------------------------
    def _mean_step(self, t: np.ndarray) -> np.ndarray:
        """Gauss-Newton in the mean parameters with the variance held."""
        b, lam, th = self.split(t)
        m = _inverse_link(self.X @ b, lam)
        V = self.var(m.mu, th)[0]
        root = np.sqrt(self.w / V)
        J = self.X * m.d_eta[:, None]
        if self.free_link:
            J = np.column_stack([J, m.d_lam])
        size = np.sqrt(np.sum((J * root[:, None]) ** 2, axis=0))
        size = np.where(size > 0, size, 1.0)
        r = (self.y - m.mu) * root
        full = _lstsq(J * root[:, None] / size, r, rcond=None)[0] / size
        rss = float(r @ r)
        step = np.concatenate([full, np.zeros(self.n_theta)])
        for _ in range(40):
            new = t + step
            if self.ok(new):
                bn, ln, _ = self.split(new)
                e = (self.y - _inverse_link(self.X @ bn, ln).mu) * root
                if float(e @ e) <= rss * (1.0 + 1e-14):
                    return np.asarray(new)
            step *= 0.5
        return t

    def _variance_step(self, t: np.ndarray) -> np.ndarray:
        """Fisher scoring in the variance parameters; the equations are the
        gradient of ``-sum w (log V + r^2 / V) / 2``."""
        b, lam, th = self.split(t)
        mu = _inverse_link(self.X @ b, lam).mu
        s = (self.y - mu) ** 2

        def crit(v: np.ndarray) -> float:
            V = self.var(mu, v)[0]
            if not np.all(V > 0) or not np.all(np.isfinite(V)):
                return np.inf
            return float(self.w @ (np.log(V) + s / V))

        V, D = self.var(mu, th)
        root = np.sqrt(self.w) / V
        step = _lstsq(D * root[:, None], (s - V) * root, rcond=None)[0]
        now = crit(th)
        at = t.size - self.n_theta
        for _ in range(40):
            if crit(th + step) <= now + 1e-14 * abs(now):
                return np.concatenate([t[:at], th + step])
            step = step * 0.5
        return t

    def jacobian(self, t: np.ndarray) -> np.ndarray:
        A = np.empty((self.size, self.size))
        for j in range(self.size):
            c = t.astype(complex)
            c[j] += 1e-30j
            A[:, j] = np.imag(self.phi(c).sum(axis=0)) / 1e-30
        return A

    def expected(self, t: np.ndarray) -> np.ndarray:
        """The Jacobian with ``E(r) = 0`` and ``E(r^2) = V`` put in: Fisher
        scoring's, block triangular."""
        b, lam, th = self.split(t)
        m = _inverse_link(self.X @ b, lam)
        V, D = self.var(m.mu, th)
        J = self.X * m.d_eta[:, None]
        if self.free_link:
            J = np.column_stack([J, m.d_lam])
        c = m.mu.astype(complex) + 1e-30j
        V_mu = np.imag(self.var(c, th)[0]) / 1e-30
        q = J.shape[1]
        A = np.zeros((self.size, self.size))
        A[:q, :q] = -(J * (self.w / V)[:, None]).T @ J
        D = D * (self.w / (V * V))[:, None]
        A[q:, q:] = -D.T @ self.var(m.mu, th)[1]
        A[q:, :q] = -(D * V_mu[:, None]).T @ J
        return A

    def solve(self, t: np.ndarray, maxiter: int, who: str) -> Tuple[np.ndarray, int]:
        rounds = 0
        for rounds in range(1, int(maxiter) + 1):
            new = self._variance_step(self._mean_step(t))
            gap = np.max(np.abs(new - t) / (np.abs(t) + 0.1))
            t = new
            if gap < 1e-3:
                break
        size = float("inf")
        for extra in range(1, 101):
            g = self.phi(t).sum(axis=0)
            A = self.jacobian(t)
            d = np.sqrt(np.maximum(np.sum(A * A, axis=1), 1e-300))
            As = A / d[:, None]
            try:
                step = -np.linalg.solve(As, g / d)
            except np.linalg.LinAlgError:
                break
            size = float(np.max(np.abs(step) / (np.abs(t) + 0.1)))
            if not np.isfinite(size):
                break
            if size < 1e-11:
                return t + step if self.ok(t + step) else t, rounds + extra
            norm = float(np.sum((step / (np.abs(t) + 0.1)) ** 2))
            for _ in range(40):
                new = t + step
                if self.ok(new):
                    s = np.linalg.solve(As, self.phi(new).sum(axis=0) / d)
                    if float(np.sum((s / (np.abs(t) + 0.1)) ** 2)) < norm:
                        break
                step = step * 0.5
            else:
                break
            t = new
        if size < 1e-8:
            return t, rounds
        raise ConvergenceFailure(
            f"sp.{who}: the estimating equations were not solved in {rounds} rounds.",
            recovery_hint="The link parameter is weakly identified when the "
            "mean varies little: fix it with link_lambda=0 (log link), or the "
            "variance with power=2.",
            diagnostics={"relative_step": size, "last": t.tolist()},
        )


@records_call("pglm")
@weight_rule("pglm")
def pglm(
    formula: str,
    data: pd.DataFrame,
    *,
    variance: str = "power",
    power: Optional[float] = None,
    link_lambda: Optional[float] = None,
    vce: Optional[str] = None,
    cluster: Optional[str] = None,
    weights: Optional[str] = None,
    weights_as: Optional[str] = None,
    maxiter: int = 200,
    alpha: float = 0.05,
) -> MeanModelResult:
    """
    Generalized linear model with estimated link and variance functions: the
    extended estimating equations of Basu and Rathouz (Stata Journal
    ``pglm``).

    ::

        (mu^lambda - 1) / lambda = x'b          (log mu when lambda = 0)
        Var(y | x) = theta1 * mu^theta2         or  theta1 mu + theta2 mu^2

    A GLM for a skewed cost needs a link and a variance family, and the
    wrong link biases the marginal effects. Here both are estimated jointly
    with the coefficients, with no distribution assumed.

    Parameters
    ----------
    formula : str
        ``"cost ~ x1 + C(g)"``. The outcome may contain zeros; its mean must
        be positive.
    data : pd.DataFrame
        Estimation data.
    variance : {"power", "quadratic"}, default "power"
        ``"quadratic"`` (``vf(q)``) has the Poisson (``theta2 = 0``) and the
        negative binomial variance as special cases.
    power : float, optional
        Fix ``theta2`` of the power variance: 0 Gaussian, 1 Poisson, 2
        gamma, 3 inverse Gaussian (``family()``). Estimated when omitted.
    link_lambda : float, optional
        Fix the link parameter: 0 is the log, 1 the identity (``mu = 1 +
        x'b``), 0.5 the square root up to scale. Estimated when omitted.
    vce : {"robust", "expected", "cluster"}, optional
        Derivative matrix of the sandwich. ``"robust"`` (default, also with
        ``cluster=``): the derivative of the estimating equations at the
        data, as Stata ``gmm``. ``"expected"``: the Fisher-scoring matrix of
        the program ``pglm``, which replaces the squared residuals by the
        fitted variance, with its factor ``n / (n - 1)``. See Notes.
    cluster : str, optional
        Cluster identifier.
    weights : str, optional
        Weight column.
    weights_as : {"sampling", "frequency"}, optional
        Reading of ``weights``; sampling weights when omitted.
    maxiter : int, default 200
        Rounds of the starting iteration, before Newton's method.
    alpha : float, default 0.05
        Level of the reported intervals.

    Returns
    -------
    MeanModelResult
        Coefficients of the index, then ``"/lambda"``, ``"/theta1"`` and
        ``"/theta2"``; fixed parameters are reported without a standard
        error. ``predict(type="mean")``, ``"xb"`` or ``"variance"``;
        ``margins()`` gives average marginal effects, and incremental
        effects for ``C(x)`` (``pglmpredict, me()`` and ``ie()``).

    Notes
    -----
    The coefficients depend on ``lambda`` and have no interpretation of
    their own; report ``margins``. The covariance is the sandwich of the
    joint estimating equations, so it carries the estimation of the link
    and of the variance function; with clusters it has the factor ``G / (G -
    1)``.

    The estimates are those of the Stata Journal program ``pglm`` (SJ 5-4,
    st0092), and ``vce="expected"`` gives its standard errors. The two
    matrices agree in large samples when the model is right; ``lambda`` is
    often weakly identified and they can then differ by half. In a
    simulation with 1,000 rows both were close to the sampling spread on
    average, and on the test data the bootstrap agreed with ``"robust"``.
    With ``[pw=]`` that program returned the unweighted point estimates on
    our data; here the weighted equations are solved, and the numbers are
    those of Stata ``gmm``. The standard errors of ``pglmpredict, mu`` hold
    the coefficients fixed and count only the link parameter; those of
    ``predict(se=True)`` here count all of them.

    .. versionchanged:: 1.62.0
        Estimates and the standard errors of ``margins()`` no longer depend on
        the units of the covariates.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> x = rng.uniform(0, 4, size=3000)
    >>> mu = (1 + 0.5 * (1 + x)) ** 2
    >>> df = pd.DataFrame({"x": x, "cost": rng.gamma(2.0, mu / 2.0)})
    >>> res = sp.pglm("cost ~ x", df)
    >>> bool(abs(res.params["/lambda"] - 0.5) < 0.25)
    True
    >>> me = res.margins("x")
    >>> bool(abs(me.loc[0, "estimate"] - (1 + 0.5 * (1 + x)).mean()) < 0.15)
    True

    References
    ----------
    [@basu2005estimating; @basu2005extended]
    """
    from ..measurement_error._stacked import Glm, stacked_covariance

    who = "pglm"
    form = str(variance).lower()
    if form not in ("power", "quadratic"):
        raise MethodIncompatibility(
            f"sp.{who}: variance must be 'power' or 'quadratic'; got {variance!r}.",
            recovery_hint="'power' is theta1 * mu^theta2.",
        )
    if form == "quadratic" and power is not None:
        raise MethodIncompatibility(
            f"sp.{who}: power= belongs to variance='power'.",
            recovery_hint="Drop power=, or use variance='power'.",
        )
    key = "robust" if vce is None else str(vce).lower()
    if key == "cluster" and cluster is not None:
        key = "robust"
    if key not in ("robust", "expected"):
        raise MethodIncompatibility(
            f"sp.{who}: vce must be 'robust' or 'expected'"
            f"{', with cluster= for clusters' if key == 'cluster' else ''}; "
            f"got {vce!r}.",
            recovery_hint="The covariance is always a sandwich; pass "
            "cluster=<column> to cluster it.",
        )
    p = prepare(who, formula, [], data, cluster, weights, weights_as, alpha)
    # steps are judged against a coefficient size of 0.1: covariates of size
    # one (powers of two; 1 for ordinary data), mapped back after the fit
    x_unit = column_scales(p.X[0])
    X, y = p.X[0] / x_unit, p.y
    frequency = p.weights_read == "frequency"
    w = p.w if frequency else p.w / p.w.mean()
    scale = float(w @ y / w.sum())
    if not scale > 0 or np.any(y < 0):
        raise MethodIncompatibility(
            f"sp.{who}: {p.depvar!r} must be non-negative with a positive mean.",
            recovery_hint="Use sp.regress for an outcome of either sign.",
        )
    k = X.shape[1]
    fixed_link = None if link_lambda is None else float(link_lambda)
    fixed_power = None if power is None else float(power)
    has_const = "_cons" in p.names[0]
    unit = scale if has_const else 1.0
    system = _System(X, y / unit, w, form, fixed_power, fixed_link)
    one = p.names[0].index("_cons") if has_const else -1

    # start: the log link, carried to the fixed link if there is one
    start = Glm("poisson", 1.0, who).fit(X, y / unit)
    if fixed_link:
        mu0 = np.exp(X @ start)
        start = _lstsq(X, (mu0**fixed_link - 1) / fixed_link, rcond=None)[0]
    lam0 = [] if fixed_link is not None else [0.0]
    mu0 = np.maximum(_inverse_link(X @ start, fixed_link or 0.0).mu, 1e-8)
    s0 = float(w @ ((y / unit - mu0) ** 2) / (w @ mu0**1.5))
    tail = {
        ("power", 2): [s0, 1.5],
        ("power", 1): [s0],
        ("quadratic", 2): [0.5 * s0, 0.5 * s0],
    }[(form, system.n_theta)]
    t0 = np.concatenate([start, lam0, tail])
    if not system.ok(t0) and has_const:  # a fixed link that leaves the domain
        t0[:k] = 0.0
    with np.errstate(all="ignore"):  # rejected steps may overflow
        theta, rounds = system.solve(t0, maxiter, who)

    # back to the units of the outcome, then polish there
    if unit != 1.0:
        b, lam, th = system.split(theta)
        lam, b, th = float(lam), b.copy(), th.copy()
        b *= unit**lam
        b[one] += (
            np.log(unit) if abs(lam) < 1e-12 else np.expm1(lam * np.log(unit)) / lam
        )
        if form == "quadratic":
            th[0] *= unit
        else:
            th[0] *= unit ** (2.0 - (th[1] if system.power is None else system.power))
        theta = np.concatenate([b, [lam] if system.free_link else [], th])
        system = _System(X, y, w, form, fixed_power, fixed_link)
        theta, extra = system.solve(theta, 1, who)
        rounds += extra
    V = stacked_covariance(
        system.phi, theta, p.clusters, who, repeat=w if frequency else None
    )
    if key == "expected":
        # A_obs V A_obs' is the middle of the sandwich
        turn = np.linalg.solve(system.expected(theta), system.jacobian(theta))
        rows = float(w.sum()) if frequency else float(len(y))
        V = turn @ V @ turn.T * (rows / (rows - 1.0) if cluster is None else 1.0)
    back = np.ones(theta.size)
    back[:k] = 1.0 / x_unit
    theta, V = theta * back, unscale_matrix(V, back)
    b, lam, th = system.split(theta)
    n_clusters = (
        require_two_clusters(p.clusters, f"sp.{who}")
        if p.clusters is not None
        else None
    )

    # fixed parameters are listed with a zero row
    names = p.names[0] + ["/lambda", "/theta1", "/theta2"]
    full = np.concatenate(
        [b, [float(lam)], th, [] if th.size == 2 else [float(system.power or 0.0)]]
    )
    free = np.ones(len(names), dtype=bool)
    free[k] = system.free_link
    free[k + 2] = th.size == 2
    Vfull = np.zeros((len(names), len(names)))
    Vfull[np.ix_(free, free)] = V
    build = designer(p, who)
    report = _System(X, y, w, form, None, None)

    def mean(t: np.ndarray, frame: pd.DataFrame, what: str) -> np.ndarray:
        eta = build(frame)[0] @ t[:k]
        if what == "xb":
            return np.asarray(eta)
        with np.errstate(all="ignore"):
            mu = np.where(1.0 + t[k] * eta > 0, _inverse_link(eta, t[k]).mu, np.nan)
            if what == "variance":
                return np.asarray(report.var(mu, t[k + 1 :])[0])
        return np.asarray(mu)

    link = "(mu^lambda - 1) / lambda"
    info: Dict[str, Any] = {
        "model_type": "Extended estimating equations",
        "depvar": p.depvar,
        "link": link if fixed_link is None else f"{link}, lambda = {fixed_link:g}",
        "variance": (
            "theta1 * mu + theta2 * mu^2"
            if form == "quadratic"
            else "theta1 * mu^theta2"
        ),
        "power": fixed_power,
        "link_lambda": fixed_link,
        "cluster": cluster,
        "n_clusters": n_clusters,
        "weights": weights,
        "weights_as": p.weights_read,
    }
    return MeanModelResult(
        command=who,
        formula=formula,
        params=pd.Series(full, index=names),
        std_errors=pd.Series(se_from_vcov(Vfull), index=names),
        vcov=pd.DataFrame(Vfull, index=names, columns=names),
        n_obs=int(round(w.sum())) if frequency else len(y),
        vce=key if cluster is None else f"{key}, clustered",
        alpha=float(alpha),
        converged=True,
        iterations=rounds,
        fitted=pd.Series(
            mean(full, p.frame, "mean"), index=p.frame.index, name=p.depvar
        ),
        model_info=info,
        _mean=mean,
        _frame=p.frame,
        _weights=w,
        _moves=covariate_moves(p.texts, p.frame),
        _kinds=("mean", "xb", "variance"),
    )
