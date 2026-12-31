"""Fixed-length confidence intervals for Rambachan & Roth (2023) Delta^SD.

The native ``sp.honest_did`` path used to return a *worst-case-bias* interval,
``theta_hat ± bias_bound ± z·SE`` — the worst-case bias bolted onto an ordinary
Wald interval.  That is not the Rambachan-Roth confidence set: it ignores the
pre-period covariance structure, and on real data it comes out **narrower**
than the reference at every M, which overstates robustness.

This module implements the actual FLCI.  Following Rambachan-Roth §3 (and the
``HonestDiD`` reference implementation), the interval is built from an affine
estimator

.. math::

    \\hat\\theta(l) = l_{pre}' \\hat\\beta_{pre} + l_{post}' \\hat\\beta_{post}

whose half-length is ``q_{1-alpha}(|N(bias/h, 1)|) * h``, where ``h`` bounds the
estimator's standard deviation and ``bias`` is the worst-case bias over the
smoothness set ``Delta^SD(M)``.  For a fixed ``h`` the worst-case bias is a
convex program; the reported interval minimises the resulting half-length over
``h``.

Formulation
-----------
With ``K`` pre-periods and ``S`` post-periods, the decision variable is
``x = [u; w]`` of length ``2K``:

* objective  ``min  c + sum(u)``  with
  ``c = sum_s |<1..s, l_post[S-s:]>| - <1..S, l_post>``
* ``u >= |cumsum(w)|`` componentwise (the absolute-value constraints)
* ``sum(w) == <1..S, l_post>``
* ``x' A_q x + A_l' x + A_c <= h^2`` (the estimator's variance)

which is a convex QCQP — linear objective, linear constraints, one convex
quadratic — so it is solved with SLSQP rather than by taking on a
convex-optimisation dependency.

Accuracy note
-------------
``HonestDiD`` computes the folded-normal quantile by simulation
(``.qfoldednormal``: 10^6 draws at a fixed seed), which carries roughly 2e-3 of
Monte Carlo error — at ``mu = 0`` it returns 1.96224 where the exact value is
``z_{0.975} = 1.95996``.  :func:`_folded_normal_quantile` here inverts the
folded-normal CDF exactly, so this implementation is *more* accurate than the
reference and agrees with it to about that same 2e-3.  With ``HonestDiD``'s own
quantile replaced by the exact one, and its cone program and its search over the
standard error run to convergence, the two agree to 1e-6
(``tests/reference_parity/test_honest_did_converged_R_parity.py``).

References
----------
Rambachan, A. and Roth, J. (2023). "A More Credible Approach to Parallel
Trends." *Review of Economic Studies*, 90(5), 2555-2591. [@rambachan2023more]
"""

from __future__ import annotations

from typing import Any, Dict, List, NamedTuple, Optional

import numpy as np
from scipy import special

from .._deferred import optimize
from .._result_serialize import attach_result_protocol
from ..exceptions import ConvergenceFailure, MethodIncompatibility

__all__ = [
    "FLCIResult",
    "event_study_moments",
    "flci_delta_sd",
    "folded_normal_quantile",
]


def event_study_moments(result) -> Optional[tuple]:
    """Extract ``(betahat, sigma, event_times)`` for the event study.

    The FLCI needs the *joint* covariance of the event-study coefficients —
    that is exactly what the old worst-case-bias path threw away. A
    Callaway-Sant'Anna fit carries per-unit influence functions for each
    ATT(g, t) cell, so the event-study covariance is
    ``W (Psi' Psi / n^2) W'`` where ``W`` is the event-study aggregation
    weight matrix.

    Returns ``None`` when the covariance cannot be recovered (no influence
    functions attached), so callers can fall back rather than fabricate one.
    """
    inf_matrix = getattr(result, "_influence_funcs", None)
    detail = getattr(result, "detail", None)
    model_info = getattr(result, "model_info", None) or {}
    from ..survey.linearization import refuse_design_result

    refuse_design_result(result, "event-study covariance")

    # 1. An ``aggte(type='dynamic')`` result already carries the joint
    #    covariance of its event-time cells, built from the *corrected*
    #    per-cell influence functions (cohort-share estimation term
    #    included).  Read it directly so the FLCI sees exactly the object the
    #    reported standard errors came from.
    vcov = model_info.get("vcov")
    if (
        vcov is not None
        and model_info.get("aggregation") == "dynamic"
        and detail is not None
        and {"relative_time", "att"}.issubset(set(detail.columns))
    ):
        sigma = np.asarray(vcov, dtype=float)
        betahat = np.asarray(detail["att"], dtype=float)
        times = np.asarray(detail["relative_time"], dtype=int)
        if sigma.shape == (betahat.size, betahat.size) and betahat.size >= 2:
            return betahat, sigma, times
        return None

    # 2. A raw Callaway-Sant'Anna fit: aggregate it to the dynamic event
    #    study through ``aggte`` so the covariance carries the same
    #    weight-estimation term as the reported event-study SEs.  Building
    #    ``W Psi'Psi W'`` with fixed weights here would silently drop that
    #    term -- the omission the ``mpdta`` reconciliation flagged as a
    #    defect in the aggregate SE.
    if inf_matrix is None or detail is None:
        return _moments_from_other_estimators(result)
    required = {"group", "time", "relative_time", "att", "se"}
    if not required.issubset(set(detail.columns)):
        return None
    try:
        from .aggte import aggte as _aggte
    except ImportError:  # pragma: no cover - internal layout guard
        return None
    try:
        dyn = _aggte(result, type="dynamic", bstrap=False, cband=False)
    except Exception:  # noqa: BLE001 - caller falls back and says so
        return None
    return event_study_moments(dyn)


def _moments_from_other_estimators(result: Any) -> Optional[tuple]:
    """Joint event-study moments for estimators other than CS / aggte.

    Delegates to :func:`statspai.did.es_inference.event_study_vcov` and
    returns ``None`` unless a *joint* covariance is available: the FLCI
    with a diagonal or block-diagonal matrix would silently understate the
    correlation between pre- and post-period coefficients, so callers fall
    back to their documented approximation instead.
    """
    try:
        from .es_inference import event_study_vcov
    except ImportError:  # pragma: no cover - internal layout guard
        return None
    try:
        es = event_study_vcov(result, allow_diagonal=False)
    except Exception:  # noqa: BLE001 - no event study: caller falls back
        return None
    if not es.joint or es.beta.size < 2:
        return None
    return es.beta, es.vcov, es.times


def _se_unit(sigma: np.ndarray) -> float:
    """Power of two next to the largest standard error; 1.0 if there is none.

    The variance program stops at an absolute tolerance, so it is solved with
    coefficients and bounds in this unit.
    """
    top = float(np.max(np.diag(sigma), initial=0.0))
    if not np.isfinite(top) or top <= 0.0:
        return 1.0
    return float(2.0 ** np.floor(0.5 * np.log2(top)))


@attach_result_protocol
class FLCIResult(NamedTuple):
    """Optimal fixed-length CI and the affine estimator that attains it."""

    estimate: float
    half_length: float
    ci_lower: float
    ci_upper: float
    #: Weights on the pre-period coefficients (the extrapolation rule).
    pre_period_weights: np.ndarray
    #: The ``h`` (standard-deviation bound) that minimised the half-length.
    h: float
    worst_case_bias: float


def folded_normal_quantile(p: float, mu: float, sd: float = 1.0) -> float:
    """Exact ``p``-quantile of ``|N(mu, sd^2)|``.

    ``HonestDiD`` simulates this; inverting the CDF directly avoids ~2e-3 of
    Monte Carlo error. Sanity check: ``mu = 0`` returns ``z_{(1+p)/2}``.
    """
    if not 0.0 < p < 1.0:
        raise MethodIncompatibility(
            f"p must be in (0, 1); got {p}.",
            recovery_hint="Pass a probability such as 0.95.",
            diagnostics={"p": p},
        )
    mu = float(abs(mu))

    # special.ndtr is the standard-normal CDF stats.norm.cdf evaluates, without
    # the distribution-object overhead (this runs inside every FLCI solve).
    def _cdf_gap(q: float) -> float:
        return special.ndtr((q - mu) / sd) - special.ndtr((-q - mu) / sd) - p

    hi = mu + sd * 20.0
    return float(optimize.brentq(_cdf_gap, 0.0, hi, xtol=1e-12, rtol=1e-14))


def _variance_matrices(sigma: np.ndarray, n_pre: int, l_post: np.ndarray) -> tuple:
    """(A_quadratic, A_linear, A_constant) giving Var(theta_hat) as a
    quadratic form in ``x = [u; w]``."""
    w_to_l = np.eye(n_pre)
    for col in range(n_pre - 1):
        w_to_l[col + 1, col] = -1.0
    # u does not enter the variance; only w does.
    stack = np.hstack([np.zeros((n_pre, n_pre)), w_to_l])

    sigma_pre = sigma[:n_pre, :n_pre]
    sigma_pre_post = sigma[:n_pre, n_pre:]
    sigma_post = float(l_post @ sigma[n_pre:, n_pre:] @ l_post)

    a_quad = stack.T @ sigma_pre @ stack
    a_lin = 2.0 * stack.T @ sigma_pre_post @ l_post
    return a_quad, a_lin, sigma_post


def flci_delta_sd(
    betahat: np.ndarray,
    sigma: np.ndarray,
    n_pre: int,
    n_post: int,
    m_bar: float,
    l_post: Optional[np.ndarray] = None,
    alpha: float = 0.05,
    n_grid: int = 100,
) -> FLCIResult:
    """Optimal FLCI under the smoothness restriction ``Delta^SD(M)``.

    Parameters
    ----------
    betahat, sigma
        Event-study coefficients (pre-periods first, then post) and their
        covariance matrix.
    n_pre, n_post
        Counts of pre- and post-treatment coefficients in ``betahat``.
    m_bar
        The smoothness bound ``M``: the second difference of the underlying
        trend violation is bounded by ``M`` per period.
    l_post
        Weights picking out the post-treatment target. Defaults to the first
        post-treatment period.
    alpha
        One minus the nominal coverage.
    """
    betahat = np.asarray(betahat, dtype=float).ravel()
    sigma = np.asarray(sigma, dtype=float)
    if betahat.size != n_pre + n_post:
        raise MethodIncompatibility(
            f"betahat has {betahat.size} entries but n_pre + n_post = "
            f"{n_pre + n_post}.",
            recovery_hint="Check the event-study window.",
            diagnostics={"n_beta": int(betahat.size)},
        )
    if sigma.shape != (betahat.size, betahat.size):
        raise MethodIncompatibility(
            f"sigma must be {betahat.size}x{betahat.size}; got {sigma.shape}.",
            recovery_hint="Pass the full event-study covariance matrix.",
            diagnostics={"shape": list(sigma.shape)},
        )
    if n_pre < 1:
        raise MethodIncompatibility(
            "the FLCI needs at least one pre-treatment period.",
            recovery_hint="Use a design with pre-periods, or "
            "method='relative_magnitude'.",
            diagnostics={"n_pre": n_pre},
        )

    l_post = np.eye(n_post)[0] if l_post is None else np.asarray(l_post, dtype=float)
    unit = _se_unit(sigma)
    prog = _FLCIProgram(betahat / unit, sigma / unit**2, n_pre, n_post, l_post, n_grid)
    fit = prog.ci(m_bar / unit, alpha)
    return fit._replace(
        estimate=fit.estimate * unit,
        half_length=fit.half_length * unit,
        ci_lower=fit.ci_lower * unit,
        ci_upper=fit.ci_upper * unit,
        h=fit.h * unit,
        worst_case_bias=fit.worst_case_bias * unit,
    )


class _FLCIProgram:
    """The ``Delta^SD`` FLCI program for one ``(betahat, sigma, l_post)``.

    The worst-case bias ``b(h)`` of the best affine estimator whose standard
    deviation is at most ``h`` does not depend on ``M``; the half-length for a
    given ``M`` is ``min_h q_{1-alpha}(|N(M b(h) / h, 1)|) h``.

    The frontier is traced from the other side. ``b(h)`` is a program with
    a linear objective and one quadratic constraint, and SLSQP leaves it
    accurate to about 1e-7 only, differently in each SciPy version. The
    half-length is flat in ``h`` near its minimum, so that error moved the
    minimiser, and with it the centre of the interval, by 6e-4 of a
    confidence bound between SciPy 1.15 and 1.17 (the divorce-law event
    study of the DiD paper at ``M = 1``). Its inverse ``h(b)``, the smallest
    standard deviation of an affine estimator whose worst-case bias is at
    most ``b``, is a quadratic program with linear constraints and a
    strictly convex objective in the weights, which SLSQP solves to
    rounding. The half-length is therefore minimised over ``b``:
    ``min_b q_{1-alpha}(|N(M b / h(b), 1)|) h(b)``, the same minimum over
    the same frontier. The two SciPy versions then agree to 1e-8, and the
    bounds equal Stata ``honestdid`` to the digits it prints.

    Each ``h(b)`` solve is memoised: a sweep over many ``M`` -- which is
    what :func:`breakdown_m_sd` does -- reuses every one.

    The minimisation over ``b`` is a grid scan (``n_grid`` points between
    the bias of the minimum-bias estimator and that of the minimum-variance
    estimator) followed by a bounded Brent refinement inside the bracket
    around the best grid point. Through 1.28.0 the best grid point itself
    was reported, which left a discretisation error of order
    ``1 / n_grid`` (7e-4 relative on a CI bound of the event study in
    ``tests/reference_parity/test_did_synth_R_parity.py`` at ``M = 0.01``);
    the refinement removes it.
    """

    def __init__(
        self,
        betahat: np.ndarray,
        sigma: np.ndarray,
        n_pre: int,
        n_post: int,
        l_post: np.ndarray,
        n_grid: int = 100,
    ) -> None:
        self.betahat = betahat
        self.sigma = sigma
        self.n_pre = n_pre
        self.l_post = l_post
        a_quad, a_lin, a_const = _variance_matrices(sigma, n_pre, l_post)
        steps = np.arange(1, n_post + 1, dtype=float)
        sum_target = float(steps @ l_post)
        self.const = (
            sum(
                abs(np.arange(1, s + 1) @ l_post[n_post - s :])
                for s in range(1, n_post + 1)
            )
            - sum_target
        )
        tril = np.tril(np.ones((n_pre, n_pre)))

        def variance(x: np.ndarray) -> float:
            return float(x @ a_quad @ x + a_lin @ x + a_const)

        a_sym = a_quad + a_quad.T
        eye = np.eye(n_pre)
        jac_minus = np.hstack([eye, -tril])
        jac_plus = np.hstack([eye, tril])
        jac_sum = np.concatenate([np.zeros(n_pre), np.ones(n_pre)])
        self._variance = variance
        self._var_parts = (a_quad, a_lin, a_const)
        self._sum_target = sum_target
        self._variance_jac = lambda x: a_sym @ x + a_lin
        # Linear objective and constraints: exact Jacobians, so SLSQP does not
        # finite-difference them (and is not limited by that step's error).
        self._obj_jac = np.concatenate([np.ones(n_pre), np.zeros(n_pre)])
        self._base_cons: List[Dict[str, Any]] = [
            {
                "type": "ineq",
                "fun": lambda x: x[:n_pre] - tril @ x[n_pre:],
                "jac": lambda x: jac_minus,
            },
            {
                "type": "ineq",
                "fun": lambda x: x[:n_pre] + tril @ x[n_pre:],
                "jac": lambda x: jac_plus,
            },
            {
                "type": "eq",
                "fun": lambda x: x[n_pre:].sum() - sum_target,
                "jac": lambda x: jac_sum,
            },
        ]
        self._x0 = np.concatenate([np.ones(n_pre), np.full(n_pre, sum_target / n_pre)])

        # h ranges from the minimum attainable SD up to the SD of the
        # minimum-bias estimator.
        var_fit = optimize.minimize(
            variance,
            self._x0,
            jac=self._variance_jac,
            constraints=self._base_cons,
            method="SLSQP",
            options={"maxiter": 500, "ftol": 1e-12},
        )
        if not var_fit.success:
            raise ConvergenceFailure(
                "FLCI: could not find the minimum-variance affine estimator.",
                recovery_hint="Check sigma for near-singularity, or use "
                "backend='r'.",
                diagnostics={"message": var_fit.message},
            )
        self.h_min = float(np.sqrt(max(var_fit.fun, 0.0)))
        w_min_bias = np.concatenate([np.zeros(n_pre - 1), [sum_target]])
        self._x0_min_bias = np.concatenate([np.abs(tril @ w_min_bias), w_min_bias])
        h_max = float(
            np.sqrt(max(variance(np.concatenate([np.zeros(n_pre), w_min_bias])), 0.0))
        )
        if not np.isfinite(h_max) or h_max <= self.h_min:
            h_max = self.h_min * 1.5 + 1e-8
        self.h_max = h_max

        # The frontier in terms of the bias bound: from the minimum-bias
        # estimator (largest SD) to the minimum-variance one (smallest SD).
        # ``u`` is set to its smallest feasible value, |cumsum(w)|.
        self._tril = tril
        w_min_var = var_fit.x[n_pre:]
        self._x0_min_var = np.concatenate([np.abs(tril @ w_min_var), w_min_var])
        self.b_min = float(self.const + self._x0_min_bias[:n_pre].sum())
        self.b_max = float(self.const + self._x0_min_var[:n_pre].sum())
        if not np.isfinite(self.b_max) or self.b_max < self.b_min:
            self.b_max = self.b_min
        self.b_grid = np.linspace(self.b_min, self.b_max, int(n_grid))
        self._sd_cache: dict = {}

    def sd(self, b: float) -> tuple:
        """``(h(b), x(b))``: the smallest standard deviation of an affine
        estimator whose worst-case bias per unit of ``M`` is at most ``b``,
        and its solution.

        A quadratic program with linear constraints. The objective is
        strictly convex in the weights ``w``, so the weights are unique and
        SLSQP reaches them to rounding from any feasible start; the smallest
        variance over the converged starts is kept. (Solving for the bias
        at a given SD instead, SLSQP also stopped after one iteration at a
        start where the variance constraint was slack and reported success
        there; through 1.28.0 that froze the bias for every large SD and
        widened the interval. Hence more than one start here as well.)
        """
        key = float(b)
        hit = self._sd_cache.get(key)
        if hit is not None:
            return hit
        n_pre = self.n_pre
        budget = key - self.const
        cons = self._base_cons + [
            {
                "type": "ineq",
                "fun": lambda x: budget - x[:n_pre].sum(),
                "jac": lambda x: -self._obj_jac,
            }
        ]
        best = None
        for x0 in (self._x0_min_bias, self._x0_min_var, self._x0):
            fit = optimize.minimize(
                self._variance,
                x0,
                jac=self._variance_jac,
                constraints=cons,
                method="SLSQP",
                options={"maxiter": 1000, "ftol": 1e-12},
            )
            # Status 8 ("positive directional derivative for linesearch")
            # is what SLSQP reports when it is already at the optimum and
            # no step improves the objective to within ftol; SciPy 1.17
            # returns it where 1.15 reported success at the same point.
            if not (fit.success or fit.status == 8):
                continue
            if not np.isfinite(fit.fun):
                continue
            # SLSQP may stop a hair outside the feasible set; a start that
            # overshoots the bias budget is not a solution of this program.
            if fit.x[:n_pre].sum() - budget > 1e-9 * max(1.0, abs(budget)):
                continue
            if (
                any(
                    np.min(c["fun"](fit.x)) < -1e-9
                    for c in self._base_cons
                    if c["type"] == "ineq"
                )
                or abs(self._base_cons[2]["fun"](fit.x)) > 1e-9
            ):
                continue
            if best is None or fit.fun < best.fun:
                best = fit
        if best is None:
            out: tuple = (np.inf, None)
        else:
            out = (float(np.sqrt(max(best.fun, 0.0))), best.x)
        self._sd_cache[key] = out
        return out

    def half_length_at_bias(self, b: float, m_bar: float, alpha: float) -> float:
        """Half-length of the FLCI built on the estimator ``x(b)``."""
        h, x = self.sd(b)
        if not np.isfinite(h) or x is None:
            return np.inf
        if h <= 0.0:
            return float(m_bar * b)
        return float(folded_normal_quantile(1 - alpha, m_bar * b / h) * h)

    def _solve_stationary(
        self, v0: np.ndarray, m_bar: float, alpha: float
    ) -> Optional[tuple]:
        """Solve the first-order conditions of the half-length exactly.

        The half-length is flat at its minimum while the centre of the
        interval is not, so a minimiser stopped on the value of the
        half-length leaves the centre with half the digits (5e-6 of the
        half-length on HonestDiD's ``BCdata``). The conditions themselves
        have no such loss. In ``v = cumsum(w)``, whose last entry is fixed,
        the bias is ``c + sum |v_j|`` and the variance is quadratic, so for
        given signs and zeros of ``v`` the frontier ``v(mu)`` (``mu`` the
        multiplier of the bias) is linear in ``mu`` and the minimum of
        ``h q(M b / h)`` is the root of one equation in ``mu``:

            M q'(t) h = (q(t) - t q'(t)) mu,   t = M b / h.

        ``v0`` supplies the starting signs and zeros; they are corrected
        until every sign and every multiplier of a zero is consistent.
        Returns ``(half_length, h, bias, w)`` or ``None``.
        """
        k = self.n_pre
        p = 1.0 - alpha
        step = np.linalg.inv(self._tril)  # w = step @ v
        a_quad, a_lin, a_const = self._var_parts
        hess = step.T @ a_quad[k:, k:] @ step
        hess = 0.5 * (hess + hess.T)
        grad0 = 0.5 * step.T @ a_lin[k:]
        last = self._sum_target
        scale = max(abs(last), float(np.max(np.abs(v0))), 1e-300)
        sign = np.where(np.abs(v0[:-1]) > 1e-5 * scale, np.sign(v0[:-1]), 0.0)

        def at(mu: float, free: np.ndarray) -> tuple:
            v = np.zeros(k)
            v[-1] = last
            if free.size:
                rhs = hess[free, -1] * last + grad0[free] + mu * sign[free]
                v[free] = -np.linalg.solve(hess[np.ix_(free, free)], rhs)
            var = float(v @ hess @ v + 2.0 * grad0 @ v + a_const)
            h = float(np.sqrt(max(var, 0.0)))
            bias = self.const + abs(last) + float(sign @ v[:-1])
            return v, h, bias

        def slopes(h: float, bias: float) -> tuple:
            t = m_bar * bias / h
            q = folded_normal_quantile(p, t)
            # q'(t) = tanh(q t) from the implicit derivative of the CDF
            dq = float(np.tanh(q * t))
            return q, m_bar * dq * h, q - t * dq

        seen = set()
        for _ in range(8 * k + 8):
            key = tuple(sign)
            if key in seen:
                return None
            seen.add(key)
            free = np.flatnonzero(sign)

            def gap(mu: float) -> float:
                _, h, bias = at(mu, free)
                if h <= 0.0:
                    return -np.inf
                _, a, b = slopes(h, bias)
                return float(a - b * mu)

            try:
                if free.size == 0:
                    v, h, bias = at(0.0, free)
                    if h <= 0.0:
                        return None
                    _, a, b = slopes(h, bias)
                    mu = a / b
                else:
                    top = 1.0
                    while gap(top) > 0.0:
                        top *= 4.0
                        if top > 1e18:
                            return None
                    mu = float(optimize.brentq(gap, 0.0, top, xtol=1e-300, rtol=1e-14))
                    v, h, bias = at(mu, free)
            except (np.linalg.LinAlgError, ValueError):
                return None
            flipped = free[v[free] * sign[free] < 0.0]
            if flipped.size:
                worst = flipped[int(np.argmax(np.abs(v[flipped])))]
                sign[worst] = 0.0
                continue
            zero = np.flatnonzero(sign == 0.0)
            pull = (hess @ v + grad0)[zero]
            if zero.size and np.max(np.abs(pull)) > mu * (1.0 + 1e-9):
                worst_z = int(np.argmax(np.abs(pull)))
                sign[zero[worst_z]] = -np.sign(pull[worst_z])
                continue
            q = folded_normal_quantile(p, m_bar * bias / h)
            return q * h, h, bias, step @ v
        return None

    def ci_m0(self, alpha: float) -> Optional[FLCIResult]:
        """The FLCI at ``M = 0`` in closed form, or ``None`` if ``Sigma_pre``
        is singular.

        Under ``Delta^SD(0)`` the violation is linear through the omitted
        reference period, ``delta_t = s r_t`` (``r = -K..-1`` before, ``1..S``
        after), so the worst-case bias of ``l_pre' b_pre + l_post' b_post`` is
        zero exactly when ``l_pre' r_pre = -l_post' r_post``, and infinite
        otherwise. The half-length ``z_{1-alpha/2} sd`` is then minimised by
        the minimum-variance such estimator:

            l_pre = Sigma_pp^{-1} (lambda r_pre - Sigma_p,post l_post),

        with ``lambda`` set by the constraint. The program's SLSQP solve
        reaches the same half-length but, its flat directions unconverged,
        not the same centre: up to 1.4e-3 of the half-length on HonestDiD's
        BCdata (tests/reference_parity/test_honest_did_options_R_parity.py).
        """
        k = self.n_pre
        s_post = self.l_post.size
        r_pre = np.arange(-k, 0, dtype=float)
        r_post = np.arange(1, s_post + 1, dtype=float)
        s_pp = self.sigma[:k, :k]
        g = self.sigma[:k, k:] @ self.l_post
        try:
            si_r = np.linalg.solve(s_pp, r_pre)
            si_g = np.linalg.solve(s_pp, g)
        except np.linalg.LinAlgError:
            return None
        denom = float(r_pre @ si_r)
        if not np.isfinite(denom) or denom <= 0.0:
            return None
        lam = (-float(self.l_post @ r_post) + float(r_pre @ si_g)) / denom
        l_pre = lam * si_r - si_g
        var = float(
            l_pre @ s_pp @ l_pre
            + 2.0 * l_pre @ g
            + self.l_post @ self.sigma[k:, k:] @ self.l_post
        )
        sd = float(np.sqrt(max(var, 0.0)))
        half = float(special.ndtri(1.0 - alpha / 2.0)) * sd
        estimate = float(l_pre @ self.betahat[:k] + self.l_post @ self.betahat[k:])
        return FLCIResult(
            estimate=estimate,
            half_length=half,
            ci_lower=estimate - half,
            ci_upper=estimate + half,
            pre_period_weights=l_pre,
            h=sd,
            worst_case_bias=0.0,
        )

    def ci(self, m_bar: float, alpha: float, refine: bool = True) -> FLCIResult:
        if m_bar == 0.0:
            closed = self.ci_m0(alpha)
            if closed is not None:
                return closed
        halves = np.array(
            [self.half_length_at_bias(b, m_bar, alpha) for b in self.b_grid]
        )
        if not np.isfinite(halves).any():  # pragma: no cover - pathological sigma
            raise ConvergenceFailure(
                "FLCI: the minimum-variance program did not solve at any "
                "bias bound.",
                recovery_hint="Use backend='r', or widen the event-study window.",
                diagnostics={"b_min": self.b_min, "b_max": self.b_max},
            )
        i = int(np.argmin(halves))
        b_star = float(self.b_grid[i])
        lo = float(self.b_grid[max(i - 1, 0)])
        hi = float(self.b_grid[min(i + 1, len(self.b_grid) - 1)])
        if refine and hi > lo:
            ref = optimize.minimize_scalar(
                lambda b: self.half_length_at_bias(b, m_bar, alpha),
                bounds=(lo, hi),
                method="bounded",
                options={"xatol": 1e-12 * max(hi, 1.0)},
            )
            if np.isfinite(ref.fun) and ref.fun <= halves[i]:
                b_star = float(ref.x)
        h_star, x_star = self.sd(b_star)
        bias_star = b_star
        half_length = self.half_length_at_bias(b_star, m_bar, alpha)

        n_pre = self.n_pre
        w = x_star[n_pre:]
        if refine:
            exact = self._solve_stationary(self._tril @ w, m_bar, alpha)
            if exact is not None and exact[0] <= half_length * (1.0 + 1e-7):
                half_length, h_star, bias_star, w = exact
        w_to_l = np.eye(n_pre)
        for col in range(n_pre - 1):
            w_to_l[col + 1, col] = -1.0
        l_pre = w_to_l @ w

        # The affine estimator is the full weight vector dotted with betahat.
        # `_w_to_l` already carries the sign that turns w into the pre-period
        # extrapolation weights, so this is an addition, not a subtraction --
        # matching HonestDiD's `optimalVec = c(optimal.l, l_vec)`.
        estimate = float(
            l_pre @ self.betahat[:n_pre] + self.l_post @ self.betahat[n_pre:]
        )
        return FLCIResult(
            estimate=estimate,
            half_length=float(half_length),
            ci_lower=estimate - float(half_length),
            ci_upper=estimate + float(half_length),
            pre_period_weights=l_pre,
            h=float(h_star),
            worst_case_bias=float(m_bar * bias_star),
        )


def breakdown_m_sd(
    betahat: np.ndarray,
    sigma: np.ndarray,
    n_pre: int,
    n_post: int,
    l_post: Optional[np.ndarray] = None,
    alpha: float = 0.05,
    n_grid: int = 100,
    xtol: float = 1e-10,
) -> float:
    """Breakdown value ``M* = sup{M : 0 not in FLCI(M)}`` under ``Delta^SD(M)``.

    The Rambachan-Roth breakdown value is defined through the confidence set
    itself, so it is found by root-finding on the FLCI bound that faces zero:
    ``f(M) = max(lower(M), -upper(M))`` is positive exactly when the interval
    excludes zero. Returns ``0.0`` when ``FLCI(0)`` already covers zero.
    """
    betahat = np.asarray(betahat, dtype=float).ravel()
    sigma = np.asarray(sigma, dtype=float)
    l_post = np.eye(n_post)[0] if l_post is None else np.asarray(l_post, dtype=float)
    unit = _se_unit(sigma)
    prog = _FLCIProgram(betahat / unit, sigma / unit**2, n_pre, n_post, l_post, n_grid)

    def f(m: float, refine: bool = True) -> float:
        r = prog.ci(m, alpha, refine=refine)
        return max(r.ci_lower, -r.ci_upper)

    if f(0.0) <= 0.0:
        return 0.0
    hi = max(prog.h_min, 1e-8)
    for _ in range(200):
        if f(hi, refine=False) <= 0.0:
            break
        hi *= 2.0
    else:  # pragma: no cover - would need an unbounded worst-case bias
        raise ConvergenceFailure(
            "breakdown M: the FLCI never covers zero as M grows.",
            recovery_hint="Check the event-study inputs.",
            diagnostics={"last_M": hi},
        )
    # Stage 1: locate the crossing on the grid-scanned FLCI, whose bias
    # solves are all cached after the first evaluation (cheap).
    m0 = float(optimize.brentq(lambda m: f(m, False), 0.0, hi, xtol=1e-9 * hi))
    # Stage 2: polish on the refined FLCI inside a bracket around m0 that is
    # widened until it straddles the refined crossing.
    width = max(1e-3 * m0, 1e-10)
    lo_b, hi_b = max(m0 - width, 0.0), m0 + width
    for _ in range(60):
        f_lo, f_hi = f(lo_b), f(hi_b)
        if f_lo > 0.0 >= f_hi:
            break
        if f_lo <= 0.0:
            lo_b = max(lo_b - 2.0 * width, 0.0)
        if f_hi > 0.0:
            hi_b = hi_b + 2.0 * width
        width *= 2.0
    else:  # pragma: no cover - the refined and scanned crossings coincide
        raise ConvergenceFailure(
            "breakdown M: could not bracket the refined FLCI crossing.",
            recovery_hint="Check the event-study inputs.",
            diagnostics={"grid_root": m0},
        )
    m_star = optimize.brentq(f, lo_b, hi_b, xtol=xtol * max(m0, 1e-12), rtol=1e-14)
    return float(m_star * unit)
