"""Gauss-Hermite quadrature for random-effects binary panel models.

The engine behind ``sp.panel_logit`` / ``sp.panel_probit`` with
``method='re'`` or ``'cre'`` (``panel/panel_binary.py``): the panel
likelihood under the two quadrature rules Stata calls ``mvaghermite`` and
``ghermite``, its analytic scores and Hessian, the Newton-Raphson
maximiser and the quadrature sensitivity check.
"""

from typing import Any, Dict, Optional, Tuple

import numpy as np
from scipy import special

from .._deferred import stats

# The panel likelihood is
#
#     l_i = int phi(nu; 0, sigma_u) prod_t F(s_it (x_it b + nu)) d nu,
#
# with s_it = 2 y_it - 1. Two rules approximate it, named as in Stata:
#
# ``ghermite``     nodes sqrt(2) sigma_u a_m, the same for every panel.
# ``mvaghermite``  nodes mu_i + sqrt(2) sd_i a_m, where mu_i and sd_i are the
#                  posterior mean and standard deviation of nu in panel i,
#                  themselves computed with the rule they define (a fixed
#                  point). Stata's default, [XT] xtlogit "Methods and
#                  formulas".
#
# With large sigma_u or long panels the integrand is a narrow peak away from
# zero and the first rule misses it: on the RAND HIE panel (sigma_u = 1.85)
# twelve fixed nodes put coefficients up to 3.9% from Stata, twelve adaptive
# nodes within 1e-6.

_INTMETHODS = ("mvaghermite", "ghermite")
_SQRT2 = float(np.sqrt(2.0))
_ADAPT_FREEZE_RTOL = 1e-6  # Stata: adapt until the log likelihood moves < 1e-6
_STEP_GROWTH = 0.125  # Stata: a rising step grows by 1/8, then 1/4, 1/2, ...
_ADAPT_HALVINGS = 14  # ... and a falling one halved, then taken as it is
_QUADCHK_WARN = 1e-2  # a 1% move: the fit depends on the quadrature rule


class _REData:
    """Panel arrays stacked in panel order (panels sorted by id)."""

    def __init__(self, X: np.ndarray, y: np.ndarray, codes: np.ndarray) -> None:
        order = np.argsort(codes, kind="stable")
        self.X = np.ascontiguousarray(X[order])
        self.sign = 2.0 * y[order] - 1.0
        self.pid = codes[order]
        counts = np.bincount(codes)
        self.starts = np.concatenate([[0], np.cumsum(counts)[:-1]]).astype(np.intp)
        self.n_units = int(counts.size)
        self.n_obs = int(codes.size)


class _Rule:
    """A quadrature rule: per-panel nodes and the log of what multiplies them.

    ``tau`` is ``None`` for ``ghermite`` (nodes follow ``sigma_u``) and a
    real ``(G, Q)`` array of frozen nodes for ``mvaghermite``. With
    ``standardised`` the frozen nodes are those of ``nu / sigma_u``, so the
    derivatives let ``nu`` move with ``sigma_u``; the likelihood is the same.
    """

    def __init__(self, n_quad: int) -> None:
        self.nodes, weights = np.polynomial.hermite.hermgauss(n_quad)
        self.log_w = np.log(weights)
        self.tau: Optional[np.ndarray] = None
        self.log_jac: Optional[np.ndarray] = None
        self.standardised = False

    def freeze(self, mu: np.ndarray, sd: np.ndarray) -> None:
        self.tau = mu[:, None] + _SQRT2 * sd[:, None] * self.nodes[None, :]
        self.log_jac = (
            np.log(_SQRT2 * sd)[:, None] + self.log_w[None, :] + self.nodes**2
        )


def _log_cdf(eta: Any, link: str) -> Any:
    """``log F(eta)``; complex-step safe."""
    if link == "logit":
        if np.iscomplexobj(eta):
            return -np.log1p(np.exp(-eta))
        return -np.logaddexp(0.0, -eta)
    return special.log_ndtr(eta)


def _re_log_terms(theta: np.ndarray, d: _REData, rule: _Rule, link: str) -> Any:
    """``(G, Q)`` log of the quadrature terms whose sum is ``l_i``."""
    beta, log_s = theta[:-1], theta[-1]
    xb = d.X @ beta
    if rule.tau is None:
        tau = (_SQRT2 * np.exp(log_s)) * rule.nodes
        eta = xb[:, None] + tau[None, :]
        log_c = rule.log_w - 0.5 * np.log(np.pi)
    else:
        tau = rule.tau
        eta = xb[:, None] + tau[d.pid]
        log_c = (
            rule.log_jac
            - 0.5 * tau**2 * np.exp(-2.0 * log_s)
            - log_s
            - 0.5 * np.log(2.0 * np.pi)
        )
    ll_obs = _log_cdf(d.sign[:, None] * eta, link)
    return np.add.reduceat(ll_obs, d.starts, axis=0) + log_c


def _re_group_ll(theta: np.ndarray, d: _REData, rule: _Rule, link: str) -> Any:
    """Per-panel RE log-likelihood ``log l_i`` (complex-step safe)."""
    lq = _re_log_terms(theta, d, rule, link)
    m = np.max(np.real(lq), axis=1)
    return m + np.log(np.sum(np.exp(lq - m[:, None]), axis=1))


def _re_total_ll(theta: np.ndarray, d: _REData, rule: _Rule, link: str) -> float:
    with np.errstate(all="ignore"):
        value = float(np.sum(_re_group_ll(theta, d, rule, link)))
    return value if np.isfinite(value) else -np.inf


def _re_derivatives(
    theta: np.ndarray, d: _REData, rule: _Rule, link: str
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Log likelihood, per-panel scores ``(G, k+1)`` and Hessian, analytically.

    With ``L_im`` the log of term ``m`` of panel ``i`` and ``p_im`` its share
    of ``l_i``: ``score_i = sum_m p_im dL_im`` and ``H = sum_i [sum_m p_im
    (d2L_im + dL_im dL_im') - score_i score_i']``.
    """
    beta, log_s = theta[:-1], float(theta[-1])
    k = beta.size
    xb = d.X @ beta
    if rule.tau is None:
        tau = np.broadcast_to(
            (_SQRT2 * np.exp(log_s)) * rule.nodes, (d.n_units, rule.nodes.size)
        )
        log_c = np.broadcast_to(rule.log_w - 0.5 * np.log(np.pi), tau.shape)
        # d tau / d log sigma = tau (first and second derivative alike).
        dtau = tau
        c1 = np.zeros(tau.shape)
        c2 = c1
    else:
        tau = rule.tau
        t2 = tau**2 * np.exp(-2.0 * log_s)
        log_c = rule.log_jac - 0.5 * t2 - log_s - 0.5 * np.log(2.0 * np.pi)
        if rule.standardised:
            dtau = tau
            c1 = np.zeros(tau.shape)
            c2 = c1
        else:
            dtau = np.zeros(tau.shape)
            c1 = t2 - 1.0
            c2 = -2.0 * t2
    z = d.sign[:, None] * (xb[:, None] + tau[d.pid])
    ll_obs = _log_cdf(z, link)
    if link == "logit":
        q = special.expit(-z)
        a1 = d.sign[:, None] * q
        a2 = -q * (1.0 - q)
    else:
        r = np.exp(stats.norm.logpdf(z) - ll_obs)  # inverse Mills ratio
        a1 = d.sign[:, None] * r
        a2 = -r * (z + r)
    lq = np.add.reduceat(ll_obs, d.starts, axis=0) + log_c
    m = np.max(lq, axis=1)
    e = np.exp(lq - m[:, None])
    tot = e.sum(axis=1)
    p = e / tot[:, None]
    ll = float(np.sum(m + np.log(tot)))

    s1 = np.add.reduceat(a1, d.starts, axis=0)
    s2 = np.add.reduceat(a2, d.starts, axis=0)
    g_sig = s1 * dtau + c1  # (G, Q)
    scores = np.zeros((d.n_units, k + 1))
    outer = np.zeros((k + 1, k + 1))
    g = np.empty((d.n_units, k + 1))
    for j in range(rule.nodes.size):
        g[:, :k] = np.add.reduceat(a1[:, j, None] * d.X, d.starts, axis=0)
        g[:, k] = g_sig[:, j]
        pg = p[:, j, None] * g
        scores += pg
        outer += pg.T @ g
    H = outer - scores.T @ scores
    p_obs = p[d.pid]
    H[:k, :k] += d.X.T @ (np.sum(p_obs * a2, axis=1)[:, None] * d.X)
    cross = d.X.T @ np.sum(p_obs * a2 * dtau[d.pid], axis=1)
    H[:k, k] += cross
    H[k, :k] += cross
    H[k, k] += float(np.sum(p * (s2 * dtau**2 + s1 * dtau + c2)))
    return ll, scores, 0.5 * (H + H.T)


def _robust_pieces(
    theta: np.ndarray, d: _REData, rule: _Rule, link: str
) -> Tuple[np.ndarray, np.ndarray]:
    """Per-panel scores and Hessian behind the robust standard errors.

    Stata's ``xtlogit`` / ``xtprobit, re vce(robust)`` hands its estimates to
    ``melogit`` / ``meprobit, from(b) iterate(0)`` (``_xt_robust.ado``) and
    takes the whole sandwich from there. That engine freezes the adaptive
    nodes in units of the standardised random effect, and its information is
    the one for the variance ``sigma_u^2``. With finitely many nodes the
    scores and the Hessian differ from those of the fit by quadrature error
    (12 nodes on the RAND HIE panel: up to 2.4e-4 in the standard errors of
    the coefficients, 2.3e-3 in that of ``ln sigma_u^2``).

    Returned for ``(beta, log sigma_u)``. The information for the variance
    in these units differs from the Hessian for ``log sigma_u`` by twice the
    score, which quadrature error keeps from being exactly zero.
    """
    rule.standardised = True
    try:
        _, scores, H = _re_derivatives(theta, d, rule, link)
    finally:
        rule.standardised = False
    H[-1, -1] -= 2.0 * float(np.sum(scores[:, -1]))
    return scores, H


def _adapt_rule(
    theta: np.ndarray,
    d: _REData,
    rule: _Rule,
    link: str,
    mu: np.ndarray,
    sd: np.ndarray,
    maxiter: int = 200,
    tol: float = 1e-10,
) -> Tuple[np.ndarray, np.ndarray]:
    """Posterior mean and sd of the random effect, by fixed-point iteration.

    Each pass places the nodes at ``mu_i + sqrt(2) sd_i a_m`` and recomputes
    the two moments with that rule ([XT] xtlogit, "Methods and formulas").
    The rule is left frozen at the result.
    """
    for _ in range(maxiter):
        rule.freeze(mu, sd)
        lq = _re_log_terms(theta, d, rule, link)
        e = np.exp(lq - np.max(lq, axis=1)[:, None])
        p = e / e.sum(axis=1)[:, None]
        tau = rule.tau
        mu_new = np.sum(p * tau, axis=1)
        var_new = np.sum(p * (tau - mu_new[:, None]) ** 2, axis=1)
        ok = np.isfinite(mu_new) & np.isfinite(var_new) & (var_new > 0)
        mu_new = np.where(ok, mu_new, mu)
        sd_new = np.where(ok, np.sqrt(np.where(ok, var_new, 1.0)), sd)
        change = max(
            float(np.max(np.abs(mu_new - mu) / (1.0 + np.abs(mu)))),
            float(np.max(np.abs(sd_new - sd) / sd)),
        )
        mu, sd = mu_new, sd_new
        if change < tol:
            break
    rule.freeze(mu, sd)
    return mu, sd


def _ascent_direction(H: np.ndarray, grad: np.ndarray) -> Optional[np.ndarray]:
    """Newton direction, with negative curvature turned into ascent.

    Where ``-H`` is positive definite this is the Newton step
    ``(-H)^{-1} grad``. Where it is not -- the dynamic random-effects probit
    has a ridge between state dependence and ``sigma_u`` on which the
    likelihood is convex in one direction -- each eigenvalue of the
    diagonally scaled ``-H`` is replaced by its absolute value, so the step
    climbs along every eigenvector at a Newton-sized pace (an
    eigenvalue-modified Newton step). The previous fallback, the gradient
    cut to unit length, crawled when the regressors were on very different
    scales: 200 iterations ended 140 log-likelihood points below the maximum
    on the BHPS panel of Jones et al., Applied Health Economics, ch. 9.
    """
    try:
        np.linalg.cholesky(-H)
        return np.linalg.solve(-H, grad)
    except np.linalg.LinAlgError:
        pass
    diag = np.abs(np.diag(H))
    if not (np.all(np.isfinite(H)) and np.all(np.isfinite(grad))):
        return None
    scale = 1.0 / np.sqrt(np.where(diag > 0, diag, 1.0))
    lam, vec = np.linalg.eigh(-(scale[:, None] * H * scale[None, :]))
    top = float(np.max(np.abs(lam)))
    if not top > 0:
        return None
    lam = np.maximum(np.abs(lam), 1e-8 * top)
    return scale * (vec @ ((vec.T @ (scale * grad)) / lam))


def _newton_step(
    theta: np.ndarray,
    ll: float,
    grad: np.ndarray,
    H: np.ndarray,
    d: _REData,
    rule: _Rule,
    link: str,
) -> Tuple[np.ndarray, float, bool]:
    """One Newton step on the current rule, halved until it does not descend.

    Where the Hessian is not negative definite the step is a modified
    Newton step (``_ascent_direction``); the normalised gradient is the
    last resort. Returns ``(theta, ll, moved)``.
    """
    directions = []
    step = _ascent_direction(H, grad)
    if step is not None:
        directions.append(step)
    directions.append(grad / max(1.0, float(np.linalg.norm(grad))))
    for step in directions:
        if not np.all(np.isfinite(step)):
            continue
        for _ in range(30):
            candidate = theta + step
            ll_new = _re_total_ll(candidate, d, rule, link)
            if ll_new >= ll - 1e-12 * abs(ll):
                return candidate, ll_new, True
            step = step / 2.0
    return theta, ll, False


def _adaptive_step(
    theta: np.ndarray,
    ll: float,
    grad: np.ndarray,
    H: np.ndarray,
    d: _REData,
    rule: _Rule,
    link: str,
    mu: np.ndarray,
    sd: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """One Newton step with the nodes re-adapted at every trial point.

    This is the line search of Stata's ``xtlogit`` / ``xtprobit, re``, read
    off its iteration log: a step that raises the log likelihood is
    lengthened by 1/8, 1/4, 1/2, ... of the Newton step for as long as it
    keeps rising, a step that lowers it is halved ("backed up"). The likelihood under
    re-adapted nodes is not the function whose gradient is used, so near its
    top no step may raise it; the last, negligible one is then taken, and the
    caller freezes the nodes. Where the nodes freeze decides the last digits
    of the estimates, so the path matters. The rule is left at the returned
    ``mu`` and ``sd``. Returns ``(theta, mu, sd, moved)``.
    """
    step = _ascent_direction(H, grad)
    if step is None or not np.all(np.isfinite(step)):
        step = grad / max(1.0, float(np.linalg.norm(grad)))
    if not np.all(np.isfinite(step)):
        return theta, mu, sd, False

    def trial(size: float, m: np.ndarray, v: np.ndarray) -> Tuple[float, Any, Any]:
        m, v = _adapt_rule(theta + size * step, d, rule, link, m, v)
        return _re_total_ll(theta + size * step, d, rule, link), m, v

    size = 1.0
    ll_try, m_try, s_try = trial(size, mu, sd)
    if ll_try > ll:
        growth = _STEP_GROWTH
        for _ in range(12):
            ll_far, m_far, s_far = trial(size + growth, m_try, s_try)
            if not ll_far > ll_try:
                break
            size += growth
            growth *= 2.0
            ll_try, m_try, s_try = ll_far, m_far, s_far
    else:
        for _ in range(_ADAPT_HALVINGS):
            size /= 2.0
            ll_try, m_try, s_try = trial(size, mu, sd)
            if ll_try > ll:
                break
    if not np.isfinite(ll_try):
        rule.freeze(mu, sd)
        return theta, mu, sd, False
    rule.freeze(m_try, s_try)
    return theta + size * step, m_try, s_try, True


def _re_start(d: _REData, link: str) -> np.ndarray:
    """Pooled logit / probit coefficients with ``log sigma_u = 0`` appended."""
    k = d.X.shape[1]
    beta: np.ndarray = np.zeros(k)
    z: np.ndarray = np.zeros(d.n_obs)
    ll = float(np.sum(_log_cdf(z, link)))
    for _ in range(50):
        z = d.sign * (d.X @ beta)
        lf = _log_cdf(z, link)
        if link == "logit":
            q = special.expit(-z)
            a1, a2 = d.sign * q, -q * (1.0 - q)
        else:
            r = np.exp(stats.norm.logpdf(z) - lf)
            a1, a2 = d.sign * r, -r * (z + r)
        grad = d.X.T @ a1
        try:
            step = np.linalg.solve(-(d.X.T @ (a2[:, None] * d.X)), grad)
        except np.linalg.LinAlgError:
            break
        for _half in range(30):
            ll_new = float(np.sum(_log_cdf(d.sign * (d.X @ (beta + step)), link)))
            if np.isfinite(ll_new) and ll_new >= ll - 1e-12 * abs(ll):
                break
            step = step / 2.0
        else:
            break
        beta, done = beta + step, abs(ll_new - ll) <= 1e-10 * (1.0 + abs(ll))
        ll = ll_new
        if done:
            break
    return np.append(beta, 0.0)


def _rho_grid_start(
    theta: np.ndarray, d: _REData, n_quad: int, link: str
) -> np.ndarray:
    """Starting ``sigma_u`` by Stata's search over ``rho``.

    ``xtlogit`` / ``xtprobit, re`` keep the pooled coefficients and step
    ``sigma_u^2 / (sigma_u^2 + 1)`` through 0.1, 0.2, ..., 0.8 while the log
    likelihood rises (the "rho = 0.1" lines of the ``xtprobit`` log, "tau =
    0.1" in ``xtlogit``; the logit search does not use ``pi^2 / 3``). They
    start Newton-Raphson one step before the last value tried: the best one,
    or 0.7 when the likelihood still rises at 0.8. The search uses the
    ``ghermite`` rule whatever ``intmethod`` is. The pooled ``beta`` with
    ``sigma_u = 1`` can start Newton far down a ridge of the dynamic probit.
    """
    last = float(np.sum(_log_cdf(d.sign * (d.X @ theta[:-1]), link)))
    start = theta.copy()
    start[-1] = 0.5 * np.log(0.1 / 0.9)
    previous = start
    for rho in np.arange(1, 9) / 10.0:
        start = previous
        previous = theta.copy()
        previous[-1] = 0.5 * np.log(rho / (1.0 - rho))
        with np.errstate(all="ignore"):
            ll = _re_total_ll(previous, d, _Rule(n_quad), link)
        if not ll > last:
            break
        last = ll
    return start


def _maximise_re(
    d: _REData,
    n_quad: int,
    link: str,
    intmethod: str,
    maxiter: int,
    tol: float,
    start: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, float, np.ndarray, np.ndarray, bool, _Rule]:
    """Newton-Raphson for the RE likelihood under either quadrature rule.

    ``mvaghermite`` follows Stata: the nodes are re-adapted at every trial
    point of the line search (``_adaptive_step``) until the log likelihood
    moves by less than 1e-6 in relative terms, then held fixed while the
    iteration runs to convergence. The
    reported likelihood, scores and information are those of the fixed rule.
    ``start`` (``beta`` then ``log sigma_u``) replaces Stata's starting
    values: the pooled fit and the search over ``rho``.
    """
    rule = _Rule(n_quad)
    adaptive = intmethod == "mvaghermite"
    if start is None:
        theta = _rho_grid_start(_re_start(d, link), d, n_quad, link)
    else:
        theta = np.array(start, dtype=float)
    mu, sd = np.zeros(d.n_units), np.ones(d.n_units)
    if adaptive:
        mu, sd = _adapt_rule(theta, d, rule, link, mu, sd)
    ll, scores, H = _re_derivatives(theta, d, rule, link)
    converged = False
    for _ in range(max(int(maxiter), 1)):
        grad = scores.sum(axis=0)
        if adaptive:
            theta_new, mu, sd, moved = _adaptive_step(
                theta, ll, grad, H, d, rule, link, mu, sd
            )
        else:
            theta_new, _, moved = _newton_step(theta, ll, grad, H, d, rule, link)
        if not moved:
            break
        step_size = float(np.max(np.abs(theta_new - theta)))
        theta = theta_new
        ll_new, scores, H = _re_derivatives(theta, d, rule, link)
        if adaptive and abs(ll_new - ll) <= _ADAPT_FREEZE_RTOL * abs(ll):
            adaptive = False  # nodes stay where they are from here on
        small_step = step_size < 1e-10 * (1.0 + float(np.max(np.abs(theta))))
        ll = ll_new
        if not adaptive and small_step:
            converged = True
            break
    grad = scores.sum(axis=0)
    try:
        newton_decrement = float(grad @ np.linalg.solve(-H, grad))
        converged = converged or (0.0 <= newton_decrement < max(tol, 1e-12))
    except np.linalg.LinAlgError:
        converged = False
    return theta, ll, scores, H, converged, rule


def _quadrature_check(
    theta: np.ndarray,
    se_full: np.ndarray,
    ll: float,
    d: _REData,
    n_quad: int,
    link: str,
) -> Dict[str, Any]:
    """How far the estimates would move under a finer quadrature rule.

    One Newton step from the estimates on the adaptive rule with twice the
    nodes: the first-order answer to what Stata's ``quadchk`` asks by
    refitting. ``max_rel_change`` measures each parameter's step against
    ``max(|estimate|, standard error)``.
    """
    n_check = 2 * int(n_quad)
    out: Dict[str, Any] = {"n_quadrature": n_check, "intmethod": "mvaghermite"}
    try:
        rule = _Rule(n_check)
        with np.errstate(all="ignore"):
            _adapt_rule(theta, d, rule, link, np.zeros(d.n_units), np.ones(d.n_units))
            ll_fine, scores, H = _re_derivatives(theta, d, rule, link)
            step = np.linalg.solve(-H, scores.sum(axis=0))
        scale = np.maximum(np.abs(theta), np.where(np.isfinite(se_full), se_full, 0))
        scale[-1] = max(scale[-1], 1.0)  # log sigma_u: an absolute change
        rel = np.abs(step) / np.where(scale > 0, scale, 1.0)
        out["log_likelihood"] = float(ll_fine)
        out["ll_change"] = float(ll_fine - ll)
        out["max_rel_change"] = float(np.max(rel)) if np.all(np.isfinite(rel)) else None
    except np.linalg.LinAlgError:
        out["max_rel_change"] = None
    return out
