"""Fitting pieces of ``sp.glm`` kept out of ``glm.py``.

* ``irls``: the IRLS loop with R ``glm.fit``'s step halving. A step that
  leaves the domain of the link (a negative linear predictor under the
  square-root or ``1 / mu^2`` link) or of the family (a non-positive mean
  for a count or a positive outcome), or whose deviance is not finite, is
  halved back towards the previous coefficients. Before, the link inverse
  clipped such a predictor to zero and the fit ran away (gamma with a
  square-root link on positive costs: intercept 3e11).
* ``null_mean``: the fitted mean of the null model. With an offset it is
  the intercept-plus-offset fit (R ``glm``'s ``null.deviance``), not the
  sample mean.
* ``glm_log_likelihood``: the log-likelihood at R's dispersion estimate
  (``deviance / n``), the value R ``logLik`` reports and Stata reports for
  the Gaussian family.
* ``split_glm_vce`` / ``opg_glm_cov``: ``vce='opg'`` and
  ``vce='hac kernel L'`` (Stata grammar) for ``sp.glm``.

Families are told apart by ``family.name`` so this module does not import
``glm.py``.
"""

from __future__ import annotations

import re
import warnings
from typing import Any, Dict, Optional, Tuple

import numpy as np
from scipy import special

from ..core._linalg import lstsq as _lstsq
from ..exceptions import ConvergenceFailure, MethodIncompatibility, NumericalInstability

_POSITIVE_MEAN = (
    "poisson",
    "gamma",
    "inverse_gaussian",
    "negative_binomial",
    "tweedie",
)
_MAX_HALVINGS = 30
_SCORING_STEPS = 30  # Fisher scoring that needs more is left to Newton
# inverse links that flatten out: a diverging fit looks converged to Newton
_FLAT = ("logit", "probit", "cloglog", "loglog", "cauchit", "robit")


def _can_leave_unit(link: Any) -> bool:
    """Links whose inverse is not confined to probabilities."""
    return link.name in ("log", "identity", "power") or link.name.startswith("power(")


def _mu_in_support(family: Any, mu: np.ndarray, link: Any = None) -> bool:
    """Mean inside the family's support (R ``family$validmu``).

    A logit probability can round to 0 or 1, which the clamp below handles,
    so with those links the binomial mean always counts as inside. Under a
    log, identity or power link the predictor can leave (0, 1)."""
    if not np.all(np.isfinite(mu)):
        return False
    if hasattr(family, "mean_ok"):  # sp.custom_family(bounds=)
        return bool(family.mean_ok(mu))
    if family.name in _POSITIVE_MEAN:
        return bool(np.all(mu > 0))
    if family.name == "binomial" and link is not None:
        if _can_leave_unit(link):
            return bool(np.all((mu > 0) & (mu < 1)))
    return True


def _at_edge(family: Any, mu: np.ndarray, link: Any) -> bool:
    """A fitted mean that touches the edge of the support although the link
    does not lead there on its own: the likelihood has no interior maximum."""
    if family.name == "binomial" and _can_leave_unit(link):
        low = link.name != "log" and float(np.min(mu)) < 1e-7
        return bool(low or float(np.max(mu)) > 1 - 1e-7)
    if family.name in _POSITIVE_MEAN and (
        link.name == "identity" or link.name.startswith("power")
    ):
        return bool(float(np.min(mu)) < 1e-7 * float(np.mean(mu)))
    return False


def _clamp_mu(family: Any, mu: np.ndarray) -> np.ndarray:
    """Keep the IRLS weights, variance and deviance finite."""
    if family.name == "binomial":
        return np.clip(mu, 1e-15, 1 - 1e-15)
    if family.name == "gaussian" or hasattr(family, "mean_ok"):
        return mu
    return np.clip(mu, 1e-15, 1e15)


def irls(
    y: np.ndarray,
    X: np.ndarray,
    family: Any,
    link: Any,
    weights: np.ndarray,
    offset: np.ndarray,
    maxiter: int,
    tol: float,
    start: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """IRLS for fixed family parameters (the NB ``alpha`` is not touched).

    Returns ``params``, the clamped ``mu``, ``converged``, ``boundary`` (no
    maximum inside the support), ``n_iter``, and the last two deviances. A
    fit whose steps never leave the domain and never circle takes plain
    Fisher scoring steps, and Newton steps if it is still going after
    ``_SCORING_STEPS``: scoring can close in on a maximum near the edge by a
    few per cent a step.
    """
    if start is None:
        mu = family.initialize_mu(y)
        # the predictor of the starting mean, offset included (R glm.fit).
        # Adding the offset here made the first step fit without it: beside
        # an offset of 40 (year times 0.02) the search began far away and
        # could stop there.
        eta = link.link(mu)
        params_old: Optional[np.ndarray] = None
    else:
        params_old = np.asarray(start, dtype=float).copy()
        eta = X @ params_old + offset
        mu = _clamp_mu(family, link.inverse(eta))

    dev_old = np.inf
    dev_new = np.inf
    converged = False
    boundary = False
    params = params_old
    iteration = 0
    canonical = link.name == family.canonical_link
    last_move: Optional[np.ndarray] = None

    for iteration in range(maxiter):
        V = family.variance(mu)
        g_prime = link.deriv(mu)  # d eta / d mu
        W = weights / (V * g_prime**2)
        W = np.clip(W, 1e-20, 1e20)
        z = (eta - offset) + (y - mu) * g_prime  # working response

        sqrt_W = np.sqrt(W)
        Xw = X * sqrt_W[:, np.newaxis]
        zw = z * sqrt_W
        try:
            Q, R = np.linalg.qr(Xw, mode="reduced")
            params = np.linalg.solve(R, Q.T @ zw)
        except np.linalg.LinAlgError:
            warnings.warn("Singular matrix in IRLS; using pseudo-inverse")
            params = _lstsq(Xw, zw, rcond=None)[0]

        newton = None
        if iteration >= _SCORING_STEPS and params_old is not None and not canonical:
            newton = _newton_point(y, X, family, link, weights, offset, params_old, mu)
        if newton is not None:
            params = newton
            last_move = None
        elif params_old is not None:
            # Fisher scoring with a non-canonical link can overshoot and
            # circle the maximum for ever, each step undoing the last.
            # Halfway between the two is close to it.
            move = params - params_old
            if (
                last_move is not None
                and float(move @ last_move) < 0
                and np.linalg.norm(move) > 0.7 * np.linalg.norm(last_move)
            ):
                params = params_old + 0.5 * move
            last_move = params - params_old

        eta = X @ params + offset
        mu_raw = link.inverse(eta)
        if not (link.valid_eta(eta) and _mu_in_support(family, mu_raw, link)):
            # back towards the last valid coefficients; on the first step,
            # towards the intercept-only fit (R stops there and asks for
            # starting values; Stata's ML finds the maximum)
            anchor = params_old
            if anchor is None:
                anchor = _intercept_start(y, X, family, link, weights, offset)
            params, eta, mu_raw = _halve_inside(
                y, X, family, link, weights, offset, params, anchor
            )
            if params_old is not None and np.array_equal(params, anchor):
                # no way up from here that stays inside: the maximum is on
                # the edge of the support, and the score is not zero there
                boundary = True
                break
        mu = _clamp_mu(family, mu_raw)
        dev_new = family.deviance(y, mu, weights)
        if (
            params_old is not None
            and not np.isfinite(dev_new)
            and getattr(family, "deviance_exists", True)
        ):
            params, eta, mu_raw = _halve(
                X,
                offset,
                link,
                params,
                params_old,
                "with an infinite deviance",
                lambda e, m: bool(
                    np.isfinite(family.deviance(y, _clamp_mu(family, m), weights))
                ),
            )
            mu = _clamp_mu(family, mu_raw)
            dev_new = family.deviance(y, mu, weights)

        if np.isfinite(dev_old):
            dev_small = np.abs(dev_new - dev_old) / (np.abs(dev_old) + 0.1) < tol
            # For a canonical link IRLS is Newton's method and converges
            # quadratically, so the deviance rule leaves no visible error.
            # For any other link it is Fisher scoring, which converges
            # linearly: also require the parameter step to have collapsed.
            if dev_small and (
                canonical
                or params_old is None
                or np.max(np.abs(params - params_old))
                < 1e-10 * (1.0 + np.max(np.abs(params)))
            ):
                converged = True
                break
        elif params_old is not None:
            param_change = np.max(np.abs(params - params_old)) / (
                np.max(np.abs(params)) + 1e-10
            )
            # with no deviance at all the coefficients are the only guide
            if param_change < (
                tol if getattr(family, "deviance_exists", True) else min(tol, 1e-11)
            ):
                converged = True
                break

        dev_old = dev_new
        params_old = params.copy()

    boundary = boundary or _at_edge(family, mu, link)
    return {
        "params": params,
        "mu": mu,
        "converged": converged and not boundary,
        "boundary": boundary,
        "n_iter": iteration + 1,
        "dev_new": dev_new,
        "dev_old": dev_old,
    }


def _intercept_start(
    y: np.ndarray,
    X: np.ndarray,
    family: Any,
    link: Any,
    weights: np.ndarray,
    offset: np.ndarray,
) -> np.ndarray:
    """Coefficients of the constant-mean model, a valid point to halve
    towards when the first IRLS step leaves the domain."""
    constant = np.flatnonzero(np.all(X == 1.0, axis=0))
    if constant.size:
        level = float(
            np.asarray(link.link(np.array([np.average(y, weights=weights)])))[0]
        )
        shift = float(np.average(offset, weights=weights))
        for value in dict.fromkeys((level - shift, level)):
            start = np.zeros(X.shape[1])
            start[constant[0]] = value
            eta = X @ start + offset
            if link.valid_eta(eta) and _mu_in_support(family, link.inverse(eta), link):
                return start
    raise ConvergenceFailure(
        "glm: the first IRLS step leaves the domain of the link and there "
        "is no valid starting point to step back to.",
        recovery_hint=(
            "Add a constant to the model, try link='log', or rescale the " "regressors."
        ),
        diagnostics={"link": link.name, "family": family.name},
    )


def _newton_point(
    y: np.ndarray,
    X: np.ndarray,
    family: Any,
    link: Any,
    weights: np.ndarray,
    offset: np.ndarray,
    params: np.ndarray,
    mu: np.ndarray,
) -> Optional[np.ndarray]:
    """Newton's step from ``params`` with the observed information, or None
    when that matrix is not positive definite, the step leaves the domain or
    the deviance does not fall as the quadratic model says. A diverging fit
    is left to be reported as such."""
    if link.name.startswith(_FLAT) or not getattr(family, "deviance_exists", True):
        return None

    def h(m: np.ndarray) -> np.ndarray:
        return np.asarray(1.0 / (family.variance(m) * link.deriv(m)), dtype=float)

    gap = 1e-6 * np.maximum(np.abs(mu), 1e-8)
    slope = (h(mu + gap) - h(mu - gap)) / (2.0 * gap)
    observed = weights * (h(mu) - (y - mu) * slope) / link.deriv(mu)
    if not np.all(np.isfinite(observed)):
        return None
    try:
        root = np.linalg.cholesky(X.T @ (X * observed[:, None]))
    except np.linalg.LinAlgError:
        return None
    score = X.T @ (weights * (y - mu) * h(mu))
    step = np.linalg.solve(root.T, np.linalg.solve(root, score))
    out = np.asarray(params + step)
    eta = X @ out + offset
    mu_new = link.inverse(eta)
    if not (link.valid_eta(eta) and _mu_in_support(family, mu_new, link)):
        return None
    before = float(family.deviance(y, mu, weights))
    after = float(family.deviance(y, _clamp_mu(family, mu_new), weights))
    promised = float(score @ step)
    slack = 1e-12 * (abs(before) + 1.0)
    return out if before - after >= 0.1 * promised - slack else None


def _halve_inside(
    y: np.ndarray,
    X: np.ndarray,
    family: Any,
    link: Any,
    weights: np.ndarray,
    offset: np.ndarray,
    params: np.ndarray,
    anchor: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Halve a step that left the domain, until it is inside *and* its
    deviance is no higher than at ``anchor``.

    The first point inside can lie so close to the edge that one weight
    ``1 / mu^2`` dwarfs the others. Every later step is then a move of
    ``1e-6`` along the edge and the fit stops there, far below the maximum
    (gamma with an identity link: x1 0.350 where the maximum has 0.476).
    From a valid point Fisher scoring always has a step that lowers the
    deviance; from the intercept-only start the first step, which was
    computed elsewhere, may have none, and the start itself is returned.
    """

    def valid(e: np.ndarray, m: np.ndarray) -> bool:
        return bool(link.valid_eta(e) and _mu_in_support(family, m, link))

    def deviance(m: np.ndarray) -> float:
        return float(family.deviance(y, _clamp_mu(family, m), weights))

    eta = X @ anchor + offset
    mu = link.inverse(eta)
    limit = deviance(mu) if getattr(family, "deviance_exists", True) else np.nan
    if not (np.isfinite(limit) and valid(eta, mu)):
        return _halve(X, offset, link, params, anchor, "outside the domain", valid)
    trial = params
    for _ in range(_MAX_HALVINGS):
        trial = 0.5 * (trial + anchor)
        eta_t = X @ trial + offset
        mu_t = link.inverse(eta_t)
        if valid(eta_t, mu_t) and deviance(mu_t) <= limit:
            return trial, eta_t, mu_t
    return anchor.copy(), eta, mu


def _halve(
    X: np.ndarray,
    offset: np.ndarray,
    link: Any,
    params: np.ndarray,
    params_old: np.ndarray,
    what: str,
    ok: Any,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Halve the step towards ``params_old`` until ``ok(eta, mu)``."""
    for _ in range(_MAX_HALVINGS):
        params = 0.5 * (params + params_old)
        eta = X @ params + offset
        mu = link.inverse(eta)
        if ok(eta, mu):
            return params, eta, mu
    raise ConvergenceFailure(
        f"glm: IRLS cannot find a step that is not {what}, even after "
        f"{_MAX_HALVINGS} halvings.",
        recovery_hint=(
            "Try another link (link='log' keeps the mean positive), or "
            "rescale the regressors."
        ),
        diagnostics={"link": link.name},
    )


def null_mean(
    y: np.ndarray,
    X: np.ndarray,
    family: Any,
    link: Any,
    weights: np.ndarray,
    offset: np.ndarray,
    maxiter: int,
    tol: float,
) -> np.ndarray:
    """Fitted mean of the null model, as R ``glm`` defines it.

    The null model is the offset plus an intercept when the model has a
    constant, and the offset alone otherwise (``linkinv(offset)``, so
    ``linkinv(0)`` without an offset). With a constant and no offset the
    intercept-only maximum-likelihood mean is the weighted mean of ``y``
    for every link. Through 1.47 a model without a constant also used the
    weighted mean.
    """
    n = len(y)
    has_constant = bool(np.any(np.all(X == 1.0, axis=0)))
    if not has_constant:
        valid = getattr(link, "valid_eta", None)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            null_mu = np.asarray(link.inverse(offset), dtype=float)
        if not np.all(np.isfinite(null_mu)) or (
            valid is not None and not valid(np.asarray(offset, dtype=float))
        ):
            warnings.warn(
                f"glm: the null model of a model without a constant is "
                f"linkinv(offset), which is outside the {link.name} link's "
                "range here; the null deviance, null log-likelihood and "
                "pseudo R-squared are undefined (NaN), as in R.",
                stacklevel=3,
            )
            return np.full(n, np.nan)
        return _clamp_mu(family, null_mu) if family.name == "binomial" else null_mu
    if not np.any(offset != 0):
        null_mu = np.full(n, np.average(y, weights=weights))
        return _clamp_mu(family, null_mu) if family.name == "binomial" else null_mu
    fit = irls(y, np.ones((n, 1)), family, link, weights, offset, maxiter, tol)
    if not fit["converged"]:
        warnings.warn(
            "glm: IRLS for the intercept-plus-offset null model did not "
            "converge; the null deviance and null log-likelihood are those "
            "of its last iterate."
        )
    return np.asarray(fit["mu"], dtype=float)


def glm_log_likelihood(
    family: Any,
    y: np.ndarray,
    mu: np.ndarray,
    weights: np.ndarray,
    frequency: bool,
) -> float:
    """Log-likelihood at R's dispersion estimate.

    Gaussian: ``sigma^2 = deviance / n`` (the ML estimate; R ``logLik`` and
    Stata ``glm``), with R's ``sum(log w) / 2`` for prior weights; under
    frequency weights it is the log-likelihood of the expanded rows. Gamma
    and inverse Gaussian: dispersion ``deviance / sum(w)`` (R's ``aic``).
    Families without a dispersion: dispersion 1.
    """
    name = family.name
    if name == "gaussian":
        dev = family.deviance(y, mu, weights)
        pos = weights > 0
        if frequency:
            N = float(np.sum(weights))
            return float(-0.5 * N * (np.log(2.0 * np.pi * dev / N) + 1.0))
        n = int(np.sum(pos))
        return float(
            -0.5 * (n * (np.log(2.0 * np.pi * dev / n) + 1.0))
            + 0.5 * np.sum(np.log(weights[pos]))
        )
    if name in ("gamma", "inverse_gaussian"):
        dev = family.deviance(y, mu, weights)
        return float(family.log_likelihood(y, mu, weights, dev / np.sum(weights)))
    return float(family.log_likelihood(y, mu, weights, 1.0))


def nb_alpha_newton(
    y: np.ndarray, mu: np.ndarray, weights: np.ndarray, alpha: float
) -> float:
    """Polish a profile estimate of the NB2 ``alpha`` by Newton steps on
    ``log(1 / alpha)`` with analytic derivatives (the bounded scalar search
    stops at a relative accuracy near 1e-8)."""
    u = -np.log(alpha)
    for _ in range(50):
        r = np.exp(u)
        rm = r + mu
        d1 = np.sum(
            weights
            * (
                special.digamma(y + r)
                - special.digamma(r)
                + np.log(r)
                - np.log(rm)
                + (mu - y) / rm
            )
        )
        d2 = np.sum(
            weights
            * (
                special.polygamma(1, y + r)
                - special.polygamma(1, r)
                + 1.0 / r
                - 1.0 / rm
                - (mu - y) / rm**2
            )
        )
        hess_u = r * d1 + r * r * d2
        if not (np.isfinite(hess_u) and hess_u < 0):
            break
        step = -(r * d1) / hess_u
        u += step
        if abs(step) < 1e-13:
            break
    return float(np.exp(-u))


# --------------------------------------------------------------------------
# Variance requests
# --------------------------------------------------------------------------

_VCE_WRAPPER = re.compile(r"^\s*vce\s*\((?P<body>.*)\)\s*$", re.IGNORECASE)
_HAC = re.compile(r"^hac(?:\s+(?P<kernel>[a-z_]+))?(?:\s+(?P<lags>\S+))?$")


def _check_lags(lags: Any) -> int:
    if isinstance(lags, bool) or not isinstance(lags, (int, np.integer)):
        if isinstance(lags, float) and float(lags).is_integer():
            lags = int(lags)
        else:
            raise MethodIncompatibility(
                f"glm: lags must be a non-negative integer, got {lags!r}.",
                recovery_hint="Pass e.g. lags=4 with robust='hac'.",
            )
    if lags < 0:
        raise MethodIncompatibility(
            f"glm: lags must be a non-negative integer, got {lags!r}.",
            recovery_hint="Pass e.g. lags=4 with robust='hac'.",
        )
    return int(lags)


def split_glm_vce(
    robust: Any, cluster: Any, weights: Any, lags: Any
) -> Tuple[Any, bool, Optional[int], Optional[str]]:
    """Take ``opg`` and Stata's ``hac kernel L`` out of ``robust=``.

    Returns ``(robust, is_opg, lags, kernel)``. ``robust`` comes back in a
    form the shared parser accepts (``'nonrobust'`` for OPG, ``'hac'`` for a
    HAC request); ``kernel`` is None unless the request names one.
    """
    from ._count_vce import split_opg_request
    from ._glm_hac import hac_kernel_name

    robust, is_opg = split_opg_request(robust, cluster, weights, "glm")
    if lags is not None:
        lags = _check_lags(lags)
    if is_opg:
        if lags is not None:
            raise MethodIncompatibility(
                "glm: lags= is for robust='hac', not 'opg'.",
                recovery_hint="Drop lags= or pass robust='hac'.",
            )
        return robust, True, None, None
    if not isinstance(robust, str):
        return robust, False, lags, None
    text = robust.strip()
    wrapped = _VCE_WRAPPER.match(text)
    if wrapped is not None:
        text = wrapped.group("body").strip()
    hac = _HAC.match(text.lower().replace(",", " ").strip())
    if hac is None:
        return robust, False, lags, None
    kernel, inline = hac.group("kernel"), hac.group("lags")
    if kernel is not None and kernel.isdigit() and inline is None:
        kernel, inline = None, kernel
    if kernel is not None:
        kernel = hac_kernel_name(kernel)
    if inline is not None:
        inline_lags = _check_lags(float(inline) if _is_number(inline) else inline)
        if lags is not None and lags != inline_lags:
            raise MethodIncompatibility(
                f"glm: robust={robust!r} asks for {inline_lags} lags but "
                f"lags={lags} was also passed.",
                recovery_hint="Give the number of lags once.",
            )
        lags = inline_lags
    return "hac", False, lags, kernel


def _is_number(text: str) -> bool:
    try:
        float(text)
    except ValueError:
        return False
    return True


def opg_glm_cov(scores: np.ndarray, dispersion: float) -> np.ndarray:
    """Stata ``glm, vce(opg)``: ``(N - 1) / N * phi^2 (S'S)^{-1}``.

    ``S`` holds the unit-dispersion scores ``(y - mu) / (V g') x``; the
    scores of the likelihood carry ``1 / phi``, hence ``phi^2``. Stata's
    ``glm`` multiplies by ``(N - 1) / N`` (checked on Poisson, logit,
    log-log, Gaussian and gamma fits); ``logit, vce(opg)`` does not.
    """
    S = np.asarray(scores, dtype=float)
    n = S.shape[0]
    try:
        inv = np.linalg.inv(S.T @ S)
    except np.linalg.LinAlgError as exc:
        raise NumericalInstability(
            "glm: the outer product of the scores is singular, so the OPG "
            "variance is not defined.",
            recovery_hint="Use the model-based (OIM) or robust variance.",
        ) from exc
    return np.asarray(((n - 1.0) / n) * dispersion**2 * inv, dtype=float)
