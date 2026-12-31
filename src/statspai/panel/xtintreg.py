"""Random-effects interval regression and tobit (Stata ``xtintreg`` /
``xttobit``).

``y*_it = x_it'b + nu_i + e_it`` with ``nu_i ~ N(0, s_u^2)`` and
``e_it ~ N(0, s_e^2)``; ``y*`` is observed exactly, censored on one side, or
known to lie in an interval (the ``intreg`` coding). The panel likelihood

    l_i = int phi(nu; 0, s_u) prod_t F(y_it | x_it'b + nu, s_e) d nu

is integrated by adaptive Gauss-Hermite quadrature centred at the mode of
each panel's integrand with its curvature as scale (Stata's default
``intmethod(mvaghermite)`` adapts to the posterior mean and standard
deviation instead; both converge to the same integral). Parameters are
``(b, ln s_u, ln s_e)``; the fit is BFGS followed by Newton on analytic
scores (the complex-step scores of the shared ML path, one complex pass of
the quadrature per parameter, made MUS ``rhie`` take minutes), with the
Hessian the central difference of the total score as in
:func:`statspai.regression._optim_helpers.ml_scores_hessian`.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Optional, Sequence, Union

import numpy as np
import pandas as pd
from scipy import optimize, special

from .._aliases import accepts_aliases
from .._deferred import stats
from .._input_validation import check_columns
from ..core._call_record import records_call
from ..core._collinear import drop_collinear_names
from ..core._label_guard import refuses_label_columns
from ..core._term_names import INTERCEPT, attach_term_aliases
from ..core.results import EconometricResults
from ..exceptions import DataInsufficient, MethodIncompatibility
from ..regression._optim_helpers import (
    LocationScaleStandardiser,
    _hessian_steps,
    inverse_information,
    newton_converged,
    outcome_scale,
    se_from_vcov,
    warn_not_converged,
)

__all__ = ["xtintreg", "xttobit"]

_HALF_LOG_2PI = 0.5 * np.log(2 * np.pi)


def _log_prob_between_split(a: Any, b: Any) -> Any:
    """``ln(Phi(b) - Phi(a))`` for ``a < b``, element for element the value
    of :func:`statspai.regression.intreg._log_prob_between`.

    That function evaluates both the lower-tail and the upper-tail form on
    every element and keeps one; here each element gets only the form it
    keeps. The complex ``log_ndtr`` calls of the complex-step scores
    dominate the xtintreg fit, so this halves them without changing a bit
    of the result (each element goes through the same operations).
    """
    up = np.real(a) > 0
    out = np.empty(np.shape(a), dtype=np.result_type(a, b))
    with np.errstate(divide="ignore", invalid="ignore"):
        lo_a, lo_b = a[~up], b[~up]
        lb = special.log_ndtr(lo_b)
        out[~up] = lb + np.log1p(-np.exp(special.log_ndtr(lo_a) - lb))
        up_a, up_b = a[up], b[up]
        la = special.log_ndtr(-up_a)
        out[up] = la + np.log1p(-np.exp(special.log_ndtr(-up_b) - la))
    return out


class _Panel:
    """Row layout of an interval-coded panel."""

    def __init__(
        self, lo: np.ndarray, hi: np.ndarray, X: np.ndarray, codes: np.ndarray
    ) -> None:
        self.X, self.codes = X, codes
        self.n = int(codes.max()) + 1
        self._summer: Any = None
        self.point = lo == hi
        self.left = np.isnan(lo) & ~np.isnan(hi)
        self.right = ~np.isnan(lo) & np.isnan(hi)
        self.inter = ~self.point & ~self.left & ~self.right
        self.lo = np.where(np.isnan(lo), 0.0, lo)
        self.hi = np.where(np.isnan(hi), 0.0, hi)

    def row_loglik(self, idx: Any, ln_se: Any) -> Any:
        """``ln F(y_it | idx_it, s_e)`` for an array of indices (any shape
        whose first axis is the rows)."""
        s = np.exp(ln_se)
        shape = (-1,) + (1,) * (np.ndim(idx) - 1)
        lo, hi = self.lo.reshape(shape), self.hi.reshape(shape)
        out = np.zeros(np.shape(idx), dtype=np.result_type(idx, ln_se, float))
        p, lft, rgt, itv = self.point, self.left, self.right, self.inter
        if p.any():
            r = (lo[p] - idx[p]) / s
            out[p] = -_HALF_LOG_2PI - ln_se - 0.5 * r * r
        if lft.any():
            out[lft] = special.log_ndtr((hi[lft] - idx[lft]) / s)
        if rgt.any():
            out[rgt] = special.log_ndtr((idx[rgt] - lo[rgt]) / s)
        if itv.any():
            out[itv] = _log_prob_between_split(
                (lo[itv] - idx[itv]) / s, (hi[itv] - idx[itv]) / s
            )
        return out

    def row_derivatives(
        self, idx: np.ndarray, ln_se: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """``d ln F / d idx`` and ``d ln F / d ln s_e`` of :meth:`row_loglik`
        (real arguments; same shapes as ``idx``)."""
        s = float(np.exp(ln_se))
        shape = (-1,) + (1,) * (np.ndim(idx) - 1)
        lo, hi = self.lo.reshape(shape), self.hi.reshape(shape)
        d_idx = np.zeros(np.shape(idx))
        d_se = np.zeros(np.shape(idx))
        p, lft, rgt, itv = self.point, self.left, self.right, self.inter

        def mills(c: np.ndarray) -> np.ndarray:
            # phi(c) / Phi(c) on the log scale
            out: np.ndarray = np.exp(-0.5 * c * c - _HALF_LOG_2PI - special.log_ndtr(c))
            return out

        if p.any():
            r = (lo[p] - idx[p]) / s
            d_idx[p] = r / s
            d_se[p] = r * r - 1.0
        if lft.any():
            c = (hi[lft] - idx[lft]) / s
            lam = mills(c)
            d_idx[lft] = -lam / s
            d_se[lft] = -lam * c
        if rgt.any():
            c = (idx[rgt] - lo[rgt]) / s
            lam = mills(c)
            d_idx[rgt] = lam / s
            d_se[rgt] = -lam * c
        if itv.any():
            a = (lo[itv] - idx[itv]) / s
            b = (hi[itv] - idx[itv]) / s
            log_p = _log_prob_between_split(a, b)
            pa = np.exp(-0.5 * a * a - _HALF_LOG_2PI - log_p)
            pb = np.exp(-0.5 * b * b - _HALF_LOG_2PI - log_p)
            d_idx[itv] = (pa - pb) / s
            d_se[itv] = a * pa - b * pb
        return d_idx, d_se

    def panel_sum(self, v: Any) -> Any:
        """Sum of the rows of ``v`` within each panel (any trailing shape)."""
        if self._summer is None:
            from scipy import sparse

            N = self.codes.size
            self._summer = sparse.csr_matrix(
                (np.ones(N), (self.codes, np.arange(N))), shape=(self.n, N)
            )
        v = np.asarray(v)
        flat = v.reshape(v.shape[0], -1)
        return np.asarray(self._summer @ flat).reshape((self.n,) + v.shape[1:])


def _adapt(panel: _Panel, theta: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Mode and curvature scale of each panel's integrand in ``nu``."""
    xb = panel.X @ theta[:k]
    s_u = np.exp(theta[k])
    ln_se = theta[k + 1]
    mu = np.zeros(panel.n)
    h = 1e-4
    for _ in range(50):
        nu = mu[panel.codes]
        f0 = panel.panel_sum(panel.row_loglik(xb + nu, ln_se))
        fp = panel.panel_sum(panel.row_loglik(xb + nu + h, ln_se))
        fm = panel.panel_sum(panel.row_loglik(xb + nu - h, ln_se))
        g = (fp - fm) / (2 * h) - mu / s_u**2
        H = (fp - 2 * f0 + fm) / (h * h) - 1.0 / s_u**2
        H = np.minimum(H, -1e-8)
        step = g / H
        mu = mu - step
        if np.max(np.abs(step)) < 1e-10:
            break
    nu = mu[panel.codes]
    f0 = panel.panel_sum(panel.row_loglik(xb + nu, ln_se))
    fp = panel.panel_sum(panel.row_loglik(xb + nu + h, ln_se))
    fm = panel.panel_sum(panel.row_loglik(xb + nu - h, ln_se))
    H = np.minimum((fp - 2 * f0 + fm) / (h * h) - 1.0 / s_u**2, -1e-8)
    return mu, 1.0 / np.sqrt(-H)


def _score_hessian(
    score_fn: Callable[[np.ndarray], np.ndarray],
    theta: np.ndarray,
    *,
    extrapolate: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Scores and the Hessian (central difference of the analytic total
    score, symmetrised), with the steps and the Richardson rule of
    :func:`statspai.regression._optim_helpers.ml_scores_hessian`."""
    theta = np.asarray(theta, dtype=float)
    with np.errstate(all="ignore"):
        scores = score_fn(theta)
    h = _hessian_steps(scores, theta, 1e-5, 2e-4 if extrapolate else 1e-5)

    def column(j: int, step: float) -> np.ndarray:
        tp, tm = theta.copy(), theta.copy()
        tp[j] += step
        tm[j] -= step
        with np.errstate(all="ignore"):
            diff = score_fn(tp).sum(axis=0) - score_fn(tm).sum(axis=0)
        out: np.ndarray = diff / (tp[j] - tm[j])
        return out

    kk = theta.size
    D1 = np.column_stack([column(j, h[j]) for j in range(kk)])
    if extrapolate:
        D2 = np.column_stack([column(j, 2.0 * h[j]) for j in range(kk)])
        for j in range(kk):
            for _ in range(6):
                with np.errstate(all="ignore"):
                    scale = np.sqrt(np.abs(np.diag(D1)) * abs(D1[j, j]))
                    gap = np.abs(D2[:, j] - D1[:, j])
                    ok = bool(np.all(gap[scale > 0] <= 1e-3 * scale[scale > 0]))
                if ok and np.all(np.isfinite(D2[:, j])):
                    break
                h[j] /= 10.0
                D1[:, j] = column(j, h[j])
                D2[:, j] = column(j, 2.0 * h[j])
        D1 = (4.0 * D1 - D2) / 3.0
    return scores, 0.5 * (D1 + D1.T)


def _newton_polish(
    obs_loglik: Callable[[np.ndarray], Any],
    score_fn: Callable[[np.ndarray], np.ndarray],
    theta: np.ndarray,
    maxiter: int,
    tol: float = 1e-10,
    *,
    extrapolate: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """:func:`statspai.regression._optim_helpers.ml_newton_polish` on
    analytic scores (same step halving and stopping rule)."""
    theta = np.asarray(theta, dtype=float).copy()

    def total(t: np.ndarray) -> float:
        with np.errstate(all="ignore"):
            value = float(np.sum(np.real(obs_loglik(t))))
        return value if np.isfinite(value) else -np.inf

    scores, H = _score_hessian(score_fn, theta, extrapolate=False)
    ll = total(theta)
    steps = 0
    for _ in range(maxiter):
        try:
            step = np.linalg.solve(H, scores.sum(axis=0))
        except np.linalg.LinAlgError:
            break
        if not np.all(np.isfinite(step)):
            break
        for _halving in range(40):
            candidate = theta - step
            ll_new = total(candidate)
            if ll_new >= ll - 1e-12 * abs(ll):
                break
            step = step / 2.0
        else:
            break
        theta, ll = candidate, ll_new
        scores, H = _score_hessian(score_fn, theta, extrapolate=False)
        steps += 1
        if np.max(np.abs(step)) < tol * (1.0 + np.max(np.abs(theta))):
            break
    if extrapolate:
        scores, H = _score_hessian(score_fn, theta, extrapolate=True)
    return theta, scores, H, steps


class _Quadrature:
    """Adaptive Gauss-Hermite panel log-likelihood and its analytic scores.

    ``refresh(theta)`` centres the nodes of every panel at the mode of its
    integrand; ``loglik`` and ``scores`` then hold them there (as the
    complex-step derivative of ``loglik`` does).
    """

    def __init__(self, panel: _Panel, k: int, intpoints: int) -> None:
        self.panel, self.k = panel, k
        self.nodes, weights = np.polynomial.hermite.hermgauss(intpoints)
        self.log_w = np.log(weights) + self.nodes**2  # e^{a^2} w
        self.mu = np.zeros(panel.n)
        self.sig = np.ones(panel.n)

    def refresh(self, theta: np.ndarray) -> None:
        self.mu, self.sig = _adapt(self.panel, np.real(theta), self.k)

    def _terms(self, theta: Any) -> tuple[Any, Any, Any]:
        panel, k = self.panel, self.k
        xb = panel.X @ theta[:k]
        ln_su, ln_se = theta[k], theta[k + 1]
        s_u = np.exp(ln_su)
        # nodes (n, M); rows (N, M)
        nu = np.sqrt(2.0) * self.sig[:, None] * self.nodes[None, :] + self.mu[:, None]
        idx = xb[:, None] + nu[panel.codes]
        rows = panel.row_loglik(idx, ln_se)
        prior = -_HALF_LOG_2PI - ln_su - 0.5 * (nu / s_u) ** 2
        terms = panel.panel_sum(rows) + prior + self.log_w[None, :]
        return terms, nu, idx

    def loglik(self, theta: Any) -> Any:
        """Per-panel log-likelihood (complex-safe)."""
        terms, _, _ = self._terms(theta)
        top = np.max(np.real(terms), axis=1, keepdims=True)
        return (
            np.log(np.sqrt(2.0) * self.sig)
            + top[:, 0]
            + np.log(np.sum(np.exp(terms - top), axis=1))
        )

    def scores(self, theta: np.ndarray) -> np.ndarray:
        """Per-panel scores of :meth:`loglik` at the current nodes.

        The derivative of ``ln sum_m exp(T_im)`` is the posterior-weighted
        derivative of ``T_im``: the value the complex step returns, at the
        cost of one real pass instead of one complex pass per parameter
        (MUS rhie, 20,186 rows, 9 parameters: minutes to seconds).
        """
        panel, k = self.panel, self.k
        theta = np.asarray(theta, dtype=float)
        terms, nu, idx = self._terms(theta)
        s_u = np.exp(theta[k])
        w = np.exp(terms - np.max(terms, axis=1, keepdims=True))
        w /= w.sum(axis=1, keepdims=True)  # (n, M) posterior node weights
        d_idx, d_se = panel.row_derivatives(idx, theta[k + 1])
        w_rows = w[panel.codes]
        out = np.empty((panel.n, k + 2))
        out[:, :k] = panel.panel_sum(panel.X * np.sum(w_rows * d_idx, axis=1)[:, None])
        out[:, k] = np.sum(w * ((nu / s_u) ** 2 - 1.0), axis=1)
        out[:, k + 1] = panel.panel_sum(np.sum(w_rows * d_se, axis=1))
        return out


def _fit(panel: _Panel, k: int, theta0: np.ndarray, intpoints: int) -> Dict[str, Any]:
    quad = _Quadrature(panel, k, intpoints)
    refresh, obs_panel_loglik = quad.refresh, quad.loglik
    obs_panel_scores = quad.scores

    def neg_total(theta: np.ndarray) -> float:
        refresh(theta)
        with np.errstate(all="ignore"):
            v = -float(np.sum(obs_panel_loglik(theta)))
        return v if np.isfinite(v) else 1e300

    def neg_grad(theta: np.ndarray) -> np.ndarray:
        refresh(theta)
        with np.errstate(all="ignore"):
            grad: np.ndarray = -obs_panel_scores(theta).sum(axis=0)
        return grad

    opt = optimize.minimize(
        neg_total, theta0, jac=neg_grad, method="BFGS", options={"maxiter": 3000}
    )
    theta = np.asarray(opt.x, dtype=float)
    # Newton with the quadrature re-centred at each step
    for _ in range(3):
        refresh(theta)
        theta, scores, H, _ = _newton_polish(
            obs_panel_loglik, obs_panel_scores, theta, maxiter=10, extrapolate=False
        )
    refresh(theta)
    theta, scores, H, _ = _newton_polish(
        obs_panel_loglik, obs_panel_scores, theta, maxiter=10
    )
    grad_norm = float(np.max(np.abs(scores.sum(axis=0))))
    total = scores.sum(axis=0)
    finite = bool(np.all(np.isfinite(total)) and np.all(np.isfinite(H)))
    # a maximum: Stata's rule g'(-H)^{-1}g < 1e-5 (or a negligible score)
    # at a negative definite Hessian. The flag of the quasi-Newton run that
    # only supplied the start says nothing about the polished point.
    concave = finite and bool(np.all(np.linalg.eigvalsh(-H) > 0))
    return {
        "theta": theta,
        "scores": scores,
        "H": H,
        "loglik": float(np.sum(np.real(obs_panel_loglik(theta)))),
        "converged": bool(
            concave and (grad_norm < 1e-6 or newton_converged(scores, H))
        ),
        "gradient_norm": grad_norm if finite else float("inf"),
    }


@records_call("xtintreg")
@accepts_aliases(entity="id", covariates="x")
@refuses_label_columns("x")
def xtintreg(
    data: pd.DataFrame,
    y_lower: str,
    y_upper: str,
    x: Union[str, Sequence[str]],
    id: str,
    intpoints: int = 30,
    alpha: float = 0.05,
) -> EconometricResults:
    """
    Random-effects interval regression by maximum likelihood.

    Equivalent to Stata's ``xtintreg lo hi x``: the ``intreg`` coding of the
    outcome (equal bounds exact, a missing bound open) with a normal panel
    effect. ``sp.xttobit`` is the censored-at-limits special case.

    Parameters
    ----------
    data : pd.DataFrame
    y_lower, y_upper : str
        Bound columns (``NaN`` = unbounded on that side).
    x : str or list of str
        Regressors (a constant is added).
    id : str
        Panel identifier.
    intpoints : int, default 30
        Gauss-Hermite nodes per panel (adaptive). Stata's default is 12;
        more nodes only bring the integral closer to its exact value.
    alpha : float, default 0.05

    Returns
    -------
    EconometricResults
        ``params``: the coefficients, ``sigma_u`` and ``sigma_e``
        (delta-method standard errors from ``ln sigma``); ``model_info``:
        ``rho = s_u^2 / (s_u^2 + s_e^2)``, the log-likelihood, the
        likelihood-ratio test of ``s_u = 0`` against the pooled model and
        the counts of each kind of observation.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> ids = np.repeat(np.arange(100), 5)
    >>> df = pd.DataFrame({"id": ids, "x": rng.normal(size=500)})
    >>> y = 1 + df["x"] + rng.normal(size=100)[ids] + rng.normal(size=500)
    >>> df["lo"], df["hi"] = np.floor(y), np.floor(y) + 1
    >>> fit = sp.xtintreg(df, y_lower="lo", y_upper="hi", x="x", id="id")
    >>> round(float(fit.params["x"]), 1)  # doctest: +SKIP
    1.0
    """
    return _xtintreg(data, y_lower, y_upper, x, id, intpoints, alpha, "xtintreg")


def _xtintreg(
    data: pd.DataFrame,
    y_lower: str,
    y_upper: str,
    x: Union[str, Sequence[str]],
    id: str,
    intpoints: int,
    alpha: float,
    who: str,
) -> EconometricResults:
    """The fit behind :func:`xtintreg` and :func:`xttobit` (``who`` names
    the caller in messages)."""
    xs = [x] if isinstance(x, str) else list(x)
    check_columns(
        data,
        {"y_lower": y_lower, "y_upper": y_upper, "x": xs, "id": id},
        function=who,
    )
    if int(intpoints) < 2:
        raise MethodIncompatibility(f"{who}: intpoints must be at least 2.")
    df = data.loc[data[xs + [id]].notna().all(axis=1)]
    lo = df[y_lower].to_numpy(dtype=float)
    hi = df[y_upper].to_numpy(dtype=float)
    keep = ~(np.isnan(lo) & np.isnan(hi))
    df, lo, hi = df.loc[keep], lo[keep], hi[keep]
    bad = ~np.isnan(lo) & ~np.isnan(hi) & (lo > hi)
    if bad.any():
        raise MethodIncompatibility(
            f"{who}: {int(bad.sum())} row(s) have {y_lower} > {y_upper}.",
            diagnostics={"n_inverted": int(bad.sum())},
        )
    codes, uniq = pd.factorize(df[id], sort=True)
    if len(uniq) < 2:
        raise DataInsufficient(f"{who}: needs at least two panels.")
    # Stata: "note: x3 omitted because of collinearity" (the later member
    # of a dependent set goes; the remaining coefficients are identified)
    xs, omitted = drop_collinear_names(df, xs, who, stacklevel=4)
    N = len(df)
    X_raw = np.column_stack([df[v].to_numpy(dtype=float) for v in xs] + [np.ones(N)])
    k = X_raw.shape[1]
    names = xs + [INTERCEPT]
    # The likelihood is fitted in standardised units (bounds divided by the
    # spread of the outcome, regressors centred and scaled) and mapped back
    # exactly. On the raw scale an outcome in dollars sent the optimiser to
    # coefficients of 1e9 (MUS rhie, med): the mode search of the adaptive
    # quadrature works with absolute steps and tolerances.
    shape = _Panel(lo, hi, X_raw, codes)
    mid = np.where(
        shape.point | shape.inter,
        0.5 * (shape.lo + shape.hi),
        np.where(shape.left, shape.hi, shape.lo),
    )
    std = LocationScaleStandardiser(
        X_raw, outcome_scale(mid), intercept=k - 1, n_log_scale=2
    )
    panel = _Panel(lo / std.y_scale, hi / std.y_scale, std.X, codes)

    # pooled intreg as the start and the rho = 0 likelihood
    from ..regression.intreg import intreg

    pooled_df = pd.DataFrame(X_raw[:, :-1], columns=[f"_x{j}" for j in range(k - 1)])
    pooled_df["_lo"], pooled_df["_hi"] = lo, hi
    pooled = intreg(
        pooled_df, y_lower="_lo", y_upper="_hi", x=[f"_x{j}" for j in range(k - 1)]
    )
    pth = pooled._ml_state["theta"]  # const first, then x, ln s
    b0 = np.r_[pth[1:k], pth[0]]
    s0 = float(np.exp(pth[k]))
    theta0 = std.to_standard(
        np.r_[b0, np.log(s0 / np.sqrt(2)), np.log(s0 / np.sqrt(2))]
    )
    fit = _fit(panel, k, theta0, int(intpoints))
    if not fit["converged"]:
        warn_not_converged(who, fit["gradient_norm"], stacklevel=5)
    theta = std.to_original(fit["theta"])
    fit["loglik"] = std.loglik(fit["loglik"], float(panel.point.sum()))
    V = std.vcov(inverse_information(fit["H"]))
    se = se_from_vcov(V)
    s_u, s_e = float(np.exp(theta[k])), float(np.exp(theta[k + 1]))
    params = np.r_[theta[:k], s_u, s_e]
    ses = np.r_[se[:k], se[k] * s_u, se[k + 1] * s_e]
    # covariance of (b, s_u, s_e) by the delta method
    J = np.eye(k + 2)
    J[k, k], J[k + 1, k + 1] = s_u, s_e
    V_out = J @ V @ J.T
    ll_pooled = float(pooled.model_info["log_likelihood"])
    lr = max(2.0 * (fit["loglik"] - ll_pooled), 0.0)
    info: Dict[str, Any] = {
        "model_type": "Random-effects interval regression",
        "rho": s_u**2 / (s_u**2 + s_e**2),
        "log_likelihood": fit["loglik"],
        "lr_sigma_u0": lr,
        # the boundary test: half chi2(0) + half chi2(1)
        "lr_sigma_u0_pvalue": float(0.5 * stats.chi2.sf(lr, 1)),
        "n_groups": len(uniq),
        "n_uncensored": int(panel.point.sum()),
        "n_left_censored": int(panel.left.sum()),
        "n_right_censored": int(panel.right.sum()),
        "n_interval": int(panel.inter.sum()),
        "intpoints": int(intpoints),
        "converged": fit["converged"],
        "gradient_norm": fit["gradient_norm"],
        "ln_sigma_u": float(theta[k]),
        "ln_sigma_e": float(theta[k + 1]),
        "id": id,
        "alpha": alpha,
        "omitted": omitted,
    }
    out_names = names + ["sigma_u", "sigma_e"]
    return attach_term_aliases(
        EconometricResults(
            params=pd.Series(params, index=out_names),
            std_errors=pd.Series(ses, index=out_names),
            model_info=info,
            data_info={
                "nobs": N,
                "n_obs": N,
                "dependent_var": f"{y_lower}/{y_upper}",
                "var_cov": V_out,
                "var_names": out_names,
                "df_resid": N - k - 2,
                "inference": "z",
            },
        ),
        {"_cons": INTERCEPT},
        f"sp.{who}",
    )


@records_call("xttobit")
@accepts_aliases(entity="id", covariates="x")
def xttobit(
    data: pd.DataFrame,
    y: str,
    x: Union[str, Sequence[str]],
    id: str,
    ll: Optional[float] = None,
    ul: Optional[float] = None,
    intpoints: int = 30,
    alpha: float = 0.05,
) -> EconometricResults:
    """
    Random-effects tobit by maximum likelihood.

    Equivalent to Stata's ``xttobit y x, ll(#) ul(#)``: observations at or
    below ``ll`` are left-censored, at or above ``ul`` right-censored, with a
    normal panel effect. It is :func:`xtintreg` with that coding.

    Parameters
    ----------
    data : pd.DataFrame
    y : str
        Censored outcome.
    x : str or list of str
        Regressors (a constant is added).
    id : str
        Panel identifier.
    ll, ul : float, optional
        Censoring limits; at least one is needed.
    intpoints : int, default 30
        Adaptive Gauss-Hermite nodes per panel (Stata's default is 12).
    alpha : float, default 0.05

    Returns
    -------
    EconometricResults
        As :func:`xtintreg`.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> ids = np.repeat(np.arange(100), 5)
    >>> df = pd.DataFrame({"id": ids, "x": rng.normal(size=500)})
    >>> ystar = df["x"] + rng.normal(size=100)[ids] + rng.normal(size=500)
    >>> df["y"] = np.maximum(ystar, 0)
    >>> fit = sp.xttobit(df, y="y", x="x", id="id", ll=0)
    >>> round(float(fit.params["x"]), 1)  # doctest: +SKIP
    1.0
    """
    if ll is None and ul is None:
        raise MethodIncompatibility(
            "xttobit: give a censoring limit, ll= and/or ul=.",
            recovery_hint="Without limits the model is a random-effects "
            "linear regression: use sp.panel(method='re') or sp.mixed.",
        )
    if ll is not None and ul is not None and not float(ll) < float(ul):
        # Stata 18 runs xttobit with ll(2) ul(1) to "convergence not
        # achieved" and a meaningless table (ll(2) ul(2) stops with
        # r(504)); every observation is then censored on some side.
        raise MethodIncompatibility(
            f"xttobit: the lower limit ll={ll} must be below the upper "
            f"limit ul={ul}.",
            recovery_hint="Swap the limits, or give only the one that applies.",
            diagnostics={"ll": ll, "ul": ul},
        )
    check_columns(data, {"y": y}, function="xttobit")
    yv = data[y].to_numpy(dtype=float)
    lo, hi = yv.copy(), yv.copy()
    if ll is not None:
        cens = yv <= ll
        lo = np.where(cens, np.nan, lo)
        hi = np.where(cens, float(ll), hi)
    if ul is not None:
        cens = yv >= ul
        lo = np.where(cens, float(ul), lo)
        hi = np.where(cens, np.nan, hi)
    lo = np.where(np.isnan(yv), np.nan, lo)
    hi = np.where(np.isnan(yv), np.nan, hi)
    tmp = data.assign(_xt_lo=lo, _xt_hi=hi)
    res = _xtintreg(tmp, "_xt_lo", "_xt_hi", x, id, intpoints, alpha, "xttobit")
    res.model_info["model_type"] = "Random-effects tobit"
    res.model_info["lower_limit"] = ll
    res.model_info["upper_limit"] = ul
    res.data_info["dependent_var"] = y
    return res
