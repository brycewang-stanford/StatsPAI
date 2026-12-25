"""Firpo (2007) efficient unconditional quantile treatment effects.

Estimands
---------
QTE (population)
    ``QTE(tau) = F^{-1}_{Y(1)}(tau) - F^{-1}_{Y(0)}(tau)``
    weights ``D / p(X)`` and ``(1 - D) / (1 - p(X))``.
QTT (on the treated)
    ``QTT(tau) = F^{-1}_{Y(1)|D=1}(tau) - F^{-1}_{Y(0)|D=1}(tau)``
    weights ``D`` and ``(1 - D) p(X) / (1 - p(X))``.

Each marginal quantile is the minimiser of a *weighted check function*

.. math::

    q_j(\\tau) = \\arg\\min_q \\sum_i w_{ji}\\,\\rho_\\tau(Y_i - q),
    \\qquad \\rho_\\tau(u) = u(\\tau - \\mathbf{1}\\{u < 0\\})

which for a scalar ``q`` is exactly the weighted empirical quantile, so we
solve it in closed form via :func:`statspai.qte._core.weighted_quantile`
rather than numerically.

Relation to R's ``qte::ci.qte`` / ``ci.qtet``
---------------------------------------------
R solves the same check-function problem, but with ``stats::optimize``
(golden-section search, default tolerance ``.Machine$double.eps^0.25``)
over ``[min(Y), max(Y)]``.  The check function is piecewise linear, so
between order statistics it has *plateaus* on which every point is a
minimiser; golden section returns an arbitrary interior point of the
plateau, and its answer additionally carries the optimiser's tolerance.
On ``qte::lalonde.exp`` this makes R's reported quantiles differ from the
exact minimiser by up to ~2% at some tau.

The consequence for parity testing: **bit-agreement with R is not a
well-posed target here**, because R's own number is not a well-defined
functional of the data on a plateau.  The parity suite therefore checks the
statistically meaningful thing -- that our solution attains a weighted
check-function value no worse than R's at every tau -- rather than chasing
a golden-section artifact.  See
``tests/reference_parity/test_firpo_qte_parity.py``.

References
----------
firpo2007efficient, koenker2005quantile
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from ._core import kernel_density_at, weighted_quantile

__all__ = [
    "firpo_weights",
    "firpo_quantiles",
    "firpo_influence_matrix",
    "firpo_influence_se",
    "firpo_influence_logit",
    "firpo_ivqte_se",
    "weighted_checkfun",
    "trim_pscore",
]


def weighted_checkfun(
    q: float,
    y: np.ndarray,
    tau: float,
    weights: np.ndarray,
) -> float:
    """``sum_i w_i rho_tau(y_i - q)``, the objective both we and R minimise."""
    u = np.asarray(y, dtype=float) - float(q)
    return float(np.sum(np.asarray(weights, dtype=float) * u * (tau - (u < 0))))


def firpo_weights(
    D: np.ndarray,
    pscore: np.ndarray,
    estimand: str = "qte",
    equalize: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Firpo (2007) reweighting weights for the two potential-outcome arms.

    Parameters
    ----------
    D : ndarray
        Binary treatment.
    pscore : ndarray
        ``P(D = 1 | X)`` per observation.
    estimand : {'qte', 'qtt'}
    equalize : bool, default False
        QTE only. Subtract ``c = mean(D/p - (1-D)/(1-p))`` from the treated
        weights and add it to the control weights, so that the two arms carry
        the same total. ``c`` has mean zero; it is what Stata ``ivqte`` does
        (found from the weights it saves).

    Returns
    -------
    (w1, w0) : tuple of ndarray
        Weights putting mass on the treated arm and the control arm
        respectively. Not normalised; callers use the Hajek (self-normalised)
        form, which is what the weighted-quantile solver does implicitly.
    """
    D = np.asarray(D, dtype=float)
    p = np.asarray(pscore, dtype=float)
    if np.any((p <= 0) | (p >= 1)):
        raise ValueError(
            "Firpo weights require 0 < p(X) < 1 for every observation; "
            f"{int(np.sum((p <= 0) | (p >= 1)))} observation(s) violate this. "
            "Trim the sample or re-specify the propensity model."
        )
    estimand = estimand.lower()
    if estimand == "qte":
        w1, w0 = D / p, (1.0 - D) / (1.0 - p)
        if equalize:
            c = float(np.mean(w1 - w0))
            w1, w0 = w1 - c * D, w0 + c * (1.0 - D)
        return w1, w0
    if estimand == "qtt":
        return D, (1.0 - D) * p / (1.0 - p)
    raise ValueError(f"estimand must be 'qte' or 'qtt', got {estimand!r}")


def firpo_quantiles(
    Y: np.ndarray,
    D: np.ndarray,
    pscore: np.ndarray,
    taus: np.ndarray,
    estimand: str = "qte",
    equalize: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Reweighted marginal quantiles ``(q1, q0)`` at each level in ``taus``."""
    w1, w0 = firpo_weights(D, pscore, estimand, equalize)
    Y = np.asarray(Y, dtype=float)
    q1 = weighted_quantile(Y, taus, w1)
    q0 = weighted_quantile(Y, taus, w0)
    return q1, q0


def firpo_influence_matrix(
    Y: np.ndarray,
    D: np.ndarray,
    pscore: np.ndarray,
    taus: np.ndarray,
    q1: np.ndarray,
    q0: np.ndarray,
    estimand: str = "qte",
) -> np.ndarray:
    """Per-observation influence values, shape ``(n, len(taus))``.

    Row ``i``, column ``k`` is observation ``i``'s contribution to
    ``QTE_hat(tau_k) - QTE(tau_k)``. Feeding this to
    :func:`statspai.qte._core.uniform_band` gives a band with *simultaneous*
    coverage, and to :func:`statspai.qte._core.functional_test` gives tests
    of curve-level hypotheses.
    """
    Y = np.asarray(Y, dtype=float)
    n = len(Y)
    w1, w0 = firpo_weights(D, pscore, estimand)
    ew1, ew0 = float(np.mean(w1)), float(np.mean(w0))
    out = np.full((n, len(taus)), np.nan)
    if ew1 <= 0 or ew0 <= 0:
        return out

    f1 = kernel_density_at(Y, q1, weights=w1)
    f0 = kernel_density_at(Y, q0, weights=w0)
    for j, tau in enumerate(taus):
        if not (np.isfinite(f1[j]) and np.isfinite(f0[j])):
            continue
        psi1 = -w1 * ((Y <= q1[j]).astype(float) - tau) / (ew1 * f1[j])
        psi0 = -w0 * ((Y <= q0[j]).astype(float) - tau) / (ew0 * f0[j])
        out[:, j] = psi1 - psi0
    return out


def firpo_influence_se(
    Y: np.ndarray,
    D: np.ndarray,
    pscore: np.ndarray,
    taus: np.ndarray,
    q1: np.ndarray,
    q0: np.ndarray,
    estimand: str = "qte",
) -> np.ndarray:
    """Influence-function standard errors for the Firpo QTE/QTT.

    For a weighted quantile ``q_j(tau)`` solving the weighted check-function
    problem, the influence function is

        psi_j(tau) = -w_j (1{Y <= q_j(tau)} - tau) / (E[w_j] f_j(q_j(tau)))

    where ``f_j`` is the density of the reweighted arm-``j`` distribution, and
    ``QTE(tau) = q_1(tau) - q_0(tau)`` gives ``psi_1 - psi_0``.
    ``SE = sd(psi_1 - psi_0) / sqrt(n)``.

    .. note::

        This treats ``p(X)`` as **known**.  When ``p(X)`` is estimated, the
        estimator's asymptotic variance is *smaller* than the
        known-propensity variance (Firpo 2007), so ignoring the estimation
        correction makes these SEs **conservative**.  :func:`sp.qte` uses
        it only when the score is the constant treated share, where the
        self-normalised weights make the correction vanish; with a fitted
        logit it uses :func:`firpo_influence_logit`.
    """
    Y = np.asarray(Y, dtype=float)
    n = len(Y)
    w1, w0 = firpo_weights(D, pscore, estimand)
    ew1, ew0 = float(np.mean(w1)), float(np.mean(w0))
    if ew1 <= 0 or ew0 <= 0:
        return np.full(len(taus), np.nan)

    f1 = kernel_density_at(Y, q1, weights=w1)
    f0 = kernel_density_at(Y, q0, weights=w0)

    se = np.empty(len(taus))
    for j, tau in enumerate(taus):
        if not (np.isfinite(f1[j]) and np.isfinite(f0[j])):
            se[j] = np.nan
            continue
        psi1 = -w1 * ((Y <= q1[j]).astype(float) - tau) / (ew1 * f1[j])
        psi0 = -w0 * ((Y <= q0[j]).astype(float) - tau) / (ew0 * f0[j])
        se[j] = float(np.std(psi1 - psi0, ddof=1) / np.sqrt(n))
    return se


def firpo_influence_logit(
    Y: np.ndarray,
    D: np.ndarray,
    X: np.ndarray,
    pscore_raw: np.ndarray,
    pscore_used: np.ndarray,
    keep: np.ndarray,
    taus: np.ndarray,
    q1: np.ndarray,
    q0: np.ndarray,
    estimand: str = "qte",
    equalize: bool = False,
) -> np.ndarray:
    """Influence values of the Firpo QTE/QTT with a fitted logit ``p(X)``.

    The estimator solves, on the ``n`` input rows,

    * the logit score ``mean(Xc (D - p(Xc'g))) = 0`` for ``g``;
    * ``mean(K w_j(g) (1{Y <= q_j} - tau)) = 0`` for each arm's quantile,
      with ``K`` the rows kept by the trimming rule.

    Stacking the two (M-estimation) gives for ``q_j`` the influence value

        psi_j = -[K w_j (1{Y <= q_j} - tau) + G_j' H^{-1} Xc (D - p)]
                / (mean(K w_j) f_j(q_j))

    with ``H = mean(p (1 - p) Xc Xc')`` the logit information and
    ``G_j = mean(K dw_j/deta (1{Y <= q_j} - tau) Xc)``. The second term is
    what treating ``p(X)`` as known leaves out; it is the projection of
    the known-score influence on the logit scores, so it lowers the
    variance (Firpo 2007: an estimated score makes the reweighting
    estimator more precise, not less). ``dp/deta = p (1 - p)``, so
    ``dw/deta`` is ``-D (1-p)/p`` for ``D/p``, ``(1-D) p/(1-p)`` for
    ``(1-D)/(1-p)`` and for the QTT control weight ``(1-D) p/(1-p)``; it
    is zero for a score clipped to the trimming bound.

    Parameters
    ----------
    Y, D, X : ndarray
        Input rows (before any trimming); ``X`` without the intercept.
    pscore_raw : ndarray
        Fitted logit probabilities on the input rows (unclipped).
    pscore_used : ndarray
        Score that entered the weights, aligned with the input rows
        (clipped under ``trim_method='clip'``; dropped rows are ignored).
    keep : ndarray of bool
        Rows used by the quantiles (all True unless ``trim_method='drop'``).
    taus, q1, q0 : ndarray
        Quantile levels and the two reweighted marginal quantiles.
    estimand : {'qte', 'qtt'}
    equalize : bool, default False
        The weights carry the shift of :func:`firpo_weights`; its own
        sampling error ``c = mean(v)``, ``v = D/p - (1-D)/(1-p)``, then adds
        ``-/+ E[1{arm} (1{Y <= q_j} - tau)]`` times the influence of ``c``.

    Returns
    -------
    ndarray, shape ``(n, len(taus))``
        Row ``i``, column ``k`` is input row ``i``'s contribution to
        ``QTE_hat(tau_k) - QTE(tau_k)``; dropped rows contribute through
        the logit score only. ``sd / sqrt(n)`` is the standard error.
    """
    Y = np.asarray(Y, dtype=float)
    D = np.asarray(D, dtype=float)
    keep = np.asarray(keep, dtype=bool)
    p_raw = np.asarray(pscore_raw, dtype=float)
    n = len(Y)
    Xc = np.column_stack([np.ones(n), np.asarray(X, dtype=float).reshape(n, -1)])
    p = np.where(keep, np.asarray(pscore_used, dtype=float), 0.5)
    w1, w0 = firpo_weights(D, p, estimand)
    w1, w0 = w1 * keep, w0 * keep
    # derivative of each weight with respect to the logit index; zero where
    # the score was clipped to the bound (it no longer moves with g)
    free = keep & (p == p_raw)
    if estimand.lower() == "qte":
        dw1 = -D * (1.0 - p) / p
    else:
        dw1 = np.zeros(n)
    dw0 = (1.0 - D) * p / (1.0 - p)
    dw1, dw0 = dw1 * free, dw0 * free

    info = (Xc * (p_raw * (1.0 - p_raw))[:, None]).T @ Xc / n
    try:
        if_g = np.linalg.solve(info, (Xc * (D - p_raw)[:, None]).T).T
    except np.linalg.LinAlgError as exc:
        raise ValueError(
            "sp.qte: the propensity logit's information matrix is singular, "
            "so the estimated-score correction of the analytic standard "
            "error is undefined (collinear controls or separation). Drop "
            "the collinear controls or use se='bootstrap'."
        ) from exc

    shift_if = np.zeros(n)
    if equalize:
        # influence of the shift c, on the input rows
        v = (D - p) / (p * (1.0 - p)) * keep
        share = float(np.mean(keep))
        c = float(np.mean(v)) / share
        slope = (Xc * (dw1 - dw0)[:, None]).mean(axis=0)
        shift_if = (keep * (v - c) + if_g @ slope) / share
        w1, w0 = w1 - c * D * keep, w0 + c * (1.0 - D) * keep

    out = np.full((n, len(taus)), np.nan)
    ew1, ew0 = float(np.mean(w1)), float(np.mean(w0))
    if ew1 <= 0 or ew0 <= 0:
        return out
    Yk = Y[keep]
    f1 = kernel_density_at(Yk, q1, weights=w1[keep])
    f0 = kernel_density_at(Yk, q0, weights=w0[keep])
    for j, tau in enumerate(taus):
        if not (np.isfinite(f1[j]) and np.isfinite(f0[j])):
            continue
        u1 = (Y <= q1[j]).astype(float) - tau
        u0 = (Y <= q0[j]).astype(float) - tau
        g1 = (Xc * (dw1 * u1)[:, None]).mean(axis=0)
        g0 = (Xc * (dw0 * u0)[:, None]).mean(axis=0)
        a1 = float(np.mean(keep * D * u1)) * shift_if
        a0 = float(np.mean(keep * (1.0 - D) * u0)) * shift_if
        psi1 = -(w1 * u1 + if_g @ g1 - a1) / (ew1 * f1[j])
        psi0 = -(w0 * u0 + if_g @ g0 + a0) / (ew0 * f0[j])
        out[:, j] = psi1 - psi0
    return out


def _kdens_at(y: np.ndarray, w: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Density at ``points`` with the defaults of Stata ``kdens``.

    Epanechnikov kernel on [-1, 1] and Silverman's bandwidth
    ``0.9 min(sd, IQR / 1.349) n^(-1/5)``, carried over from the Gaussian
    kernel by the ratio of the canonical bandwidths. The weights count as
    frequencies: ``n`` is their sum and ``sd`` divides by the sum minus one.
    """
    total = float(w.sum())
    mean = float(w @ y) / total
    sd = float(np.sqrt(w @ (y - mean) ** 2 / (total - 1.0)))
    # a level that a cumulated weight hits exactly averages two order statistics
    level = np.array([0.75, 0.25])
    q75, q25 = (
        weighted_quantile(y, level, w) + weighted_quantile(y, level + 1e-11, w)
    ) / 2.0
    canonical = 15.0**0.2 * (4.0 * np.pi) ** 0.1
    h = 0.9 * min(sd, float(q75 - q25) / 1.349) * total**-0.2 * canonical
    if not h > 0:
        return np.full(len(points), np.nan)
    u = (np.asarray(points, dtype=float)[:, None] - y) / h
    kernel = np.where(np.abs(u) < 1.0, 0.75 * (1.0 - u * u), 0.0)
    return np.asarray(kernel @ w / (total * h))


def firpo_ivqte_se(
    Y: np.ndarray,
    D: np.ndarray,
    X: np.ndarray,
    pscore: np.ndarray,
    taus: np.ndarray,
    q1: np.ndarray,
    q0: np.ndarray,
) -> np.ndarray:
    """Standard errors of the Firpo QTE as Stata ``ivqte, variance`` has them.

    With ``F_d = P(Y <= q_d | X, D = d)`` from a logit in arm ``d``, ``f_d``
    the density of the reweighted arm at ``q_d`` (:func:`_kdens_at`) and
    ``m_d = (tau - F_d) / f_d``, the variance is ``1/n`` times the mean of

        F_1 (1 - F_1) / (p f_1^2) + F_0 (1 - F_0) / ((1 - p) f_0^2)
        + m_1^2 / p + m_0^2 / (1 - p)
        + p (1 - p) (m_1 / p + m_0 / (1 - p))^2.

    The first four terms are the variance with a known score. An estimated
    score lowers it by the last term (Firpo 2007); ``ivqte`` adds that term.
    ``Y``, ``D``, ``X`` and ``pscore`` are the rows left after trimming.
    """
    from ..decomposition._common import add_constant, logit_fit

    Y = np.asarray(Y, dtype=float)
    treated = np.asarray(D) == 1
    p = np.asarray(pscore, dtype=float)
    Xc = add_constant(np.asarray(X, dtype=float).reshape(len(Y), -1))
    w1, w0 = firpo_weights(D, p, "qte", equalize=True)
    total = np.zeros((len(Y), len(taus)))
    slopes = []
    for arm, w, q, share in ((treated, w1, q1, p), (~treated, w0, q0, 1.0 - p)):
        used = arm & (w > 0)
        f = _kdens_at(Y[used], w[used], q)
        m = np.empty_like(total)
        for j, tau in enumerate(taus):
            below = (Y[arm] <= q[j]).astype(float)
            beta, _ = logit_fit(below, Xc[arm], max_iter=200, tol=1e-10)
            F = 1.0 / (1.0 + np.exp(-(Xc @ beta)))
            m[:, j] = (tau - F) / f[j]
            total[:, j] += F * (1.0 - F) / (share * f[j] ** 2) + m[:, j] ** 2 / share
        slopes.append(m / share[:, None])
    total += (p * (1.0 - p))[:, None] * (slopes[0] + slopes[1]) ** 2
    return np.asarray(np.sqrt(total.mean(axis=0) / len(Y)))


def logit_pscore(
    X: Optional[np.ndarray],
    D: np.ndarray,
    trim: Optional[float] = 0.001,
) -> np.ndarray:
    """``P(D=1|X)`` by logistic regression; constant share when ``X`` is None.

    With no covariates the propensity score is the constant sample share, and
    the Firpo weights collapse to plain within-group quantiles -- which is
    exactly what ``qte::ci.qte`` does when ``xformla`` is ``NULL``.
    ``trim=None`` returns the raw logit fit (for :func:`trim_pscore`); a
    number clips the fit to ``[trim, 1 - trim]``.
    """
    D = np.asarray(D, dtype=float)
    if X is None:
        return np.full(len(D), float(np.mean(D)))
    from ._core import logit_propensity

    raw = logit_propensity(X, D)
    if trim is None:
        return np.asarray(raw)
    return np.clip(raw, trim, 1.0 - trim)


def trim_pscore(
    pscore: np.ndarray, trim: float, method: str
) -> Tuple[np.ndarray, np.ndarray, int, int]:
    """Apply the propensity-score bound ``[trim, 1 - trim]``.

    Parameters
    ----------
    pscore : ndarray
        Raw fitted ``P(D=1|X)``.
    trim : float
        Bound in ``[0, 0.5)``.
    method : {'clip', 'drop'}
        ``'clip'`` moves out-of-range scores to the bound and keeps every
        row; ``'drop'`` removes the rows whose score lies strictly below
        ``trim`` or strictly above ``1 - trim`` (Stata ``ivqte, trim()``:
        trimmed observations "are not used further"); the kept rows keep
        their original scores.

    Returns
    -------
    (pscore_used, keep, n_low, n_high)
        ``keep`` is the boolean row mask (all True under ``'clip'``);
        ``pscore_used`` is aligned with the kept rows; ``n_low`` /
        ``n_high`` count the scores below / above the bound.
    """
    p = np.asarray(pscore, dtype=float)
    low = p < trim
    high = p > 1.0 - trim
    n_low, n_high = int(low.sum()), int(high.sum())
    if method == "clip":
        return np.clip(p, trim, 1.0 - trim), np.ones(p.size, dtype=bool), n_low, n_high
    if method == "drop":
        keep = ~(low | high)
        return p[keep], keep, n_low, n_high
    raise ValueError(f"trim_method must be 'clip' or 'drop', got {method!r}")
