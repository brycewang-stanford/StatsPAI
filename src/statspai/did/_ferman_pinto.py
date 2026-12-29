"""Ferman--Pinto residual bootstrap with the heteroskedasticity correction.

The procedure of Ferman and Pinto (2019) [@ferman2019inference], section 3,
for a DiD whose treated groups all start treatment in the same period:

1. the DiD coefficient ``alphahat``;
2. the DiD regression with the null imposed, and for every group ``j`` the
   contrast of its residuals ``W_j = sum_post c_t eta_jt - sum_pre c_t eta_jt``;
3. the variance function ``var(W_j | M) = A + B q_j``, fitted by regressing
   ``W_j^2`` on a constant and ``q_j``;
4. the normalised residuals ``W_j / sqrt(var_j)``;
5. ``B`` bootstrap samples: resample the ``N`` normalised residuals with
   replacement, give the ``j``-th draw group ``j``'s standard deviation and a
   random sign, and form ``alpha_b = mean_treated - mean_controls``.

Two variants of the weights:

``'paper'``
    The aggregate model of the main text: unweighted regressions,
    ``c_t = 1 / (T - t*)`` after and ``1 / t*`` before, and
    ``q_j = sum_post c_t^2 / M_jt + sum_pre c_t^2 / M_jt`` (footnote 29;
    ``1 / M_j`` when cell sizes are constant), fitted by OLS.
``'authors'``
    The authors' Stata code for one treated group (Appendix A.4 with unit
    sampling weights): both DiD regressions weighted by the cell sizes
    ``M_jt`` (which recovers the individual-level regression), ``c_t`` the
    treated group's cell size over its total in the period block, the same
    ``q_j`` with those ``c_t``, and the variance function fitted by a
    regression weighted by each group's total size ``sum_t M_jt``.
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, Optional, Tuple

import numpy as np

from ..core._linalg import lstsq as _lstsq
from ..exceptions import DataInsufficient, MethodIncompatibility

FP_VARIANTS = ("permutation", "paper", "authors")


def _weighted_demean(
    values: np.ndarray, unit: np.ndarray, time: np.ndarray, w: np.ndarray
) -> np.ndarray:
    """Residual of the weighted projection on unit and period dummies
    (alternating weighted means)."""
    out = np.asarray(values, dtype=float).copy()
    n_u, n_t = int(unit.max()) + 1, int(time.max()) + 1
    wu = np.bincount(unit, weights=w, minlength=n_u)
    wt = np.bincount(time, weights=w, minlength=n_t)
    stop = 1e-13 * float(np.abs(out).max(initial=0.0))
    for _ in range(1000):
        prev = out.copy()
        out -= (np.bincount(unit, weights=w * out, minlength=n_u) / wu)[unit]
        out -= (np.bincount(time, weights=w * out, minlength=n_t) / wt)[time]
        if np.max(np.abs(out - prev)) <= stop:
            break
    return np.asarray(out)


def _residualise(v: np.ndarray, X: Optional[np.ndarray], w: np.ndarray) -> np.ndarray:
    if X is None or X.size == 0:
        return v
    sw = np.sqrt(w)
    coef, *_ = _lstsq(X * sw[:, None], v * sw, rcond=None)
    return np.asarray(v - X @ coef)


def fp_bootstrap(
    *,
    y: np.ndarray,
    d: np.ndarray,
    X: Optional[np.ndarray],
    unit: np.ndarray,
    time: np.ndarray,
    sizes: np.ndarray,
    treated: np.ndarray,
    control: np.ndarray,
    variant: str,
    null_value: float,
    n_boot: int,
    seed: Optional[int],
    alpha: float,
) -> Dict[str, Any]:
    """Steps 1-5 above; returns the pieces sp.did_few_treated reports."""
    n_units, n_periods = int(unit.max()) + 1, int(time.max()) + 1
    if len(y) != n_units * n_periods:
        raise MethodIncompatibility(
            f"fp_variant={variant!r} needs a balanced panel (every group in "
            "every period).",
            recovery_hint="Use fp_variant='permutation', or balance the panel.",
            diagnostics={"rows": int(len(y)), "groups": n_units, "periods": n_periods},
        )
    D = np.zeros((n_units, n_periods))
    D[unit, time] = d
    M = np.zeros((n_units, n_periods))
    M[unit, time] = sizes
    paths = D[treated]
    if np.any(D[control] != 0) or not np.all(paths == paths[0]):
        raise MethodIncompatibility(
            f"fp_variant={variant!r} implements the case in which every treated "
            "group starts treatment in the same period.",
            recovery_hint=(
                "Use fp_variant='permutation' for staggered timing, or analyse "
                "one adoption cohort at a time."
            ),
        )
    post = paths[0] > 0
    if not post.any() or post.all() or np.any(np.diff(post.astype(int)) < 0):
        raise MethodIncompatibility(
            f"fp_variant={variant!r}: the treatment must switch on once and stay "
            "on, with at least one period before and one after.",
            recovery_hint="Check the treatment column.",
        )
    if variant == "authors" and len(treated) != 1:
        raise MethodIncompatibility(
            "fp_variant='authors' follows the authors' code, which is written "
            f"for one treated group; there are {len(treated)}.",
            recovery_hint="Use fp_variant='paper' for several treated groups.",
            diagnostics={"n_treated_groups": int(len(treated))},
        )
    if np.any(M <= 0):
        raise MethodIncompatibility(
            "group_size must be positive in every cell.",
            recovery_hint="Check the cell counts.",
        )

    w = sizes.astype(float) if variant == "authors" else np.ones(len(y))
    Xt = None
    if X is not None and X.size:
        Xt = np.column_stack(
            [_weighted_demean(X[:, k], unit, time, w) for k in range(X.shape[1])]
        )
    y_t = _residualise(_weighted_demean(y, unit, time, w), Xt, w)
    d_t = _residualise(_weighted_demean(d, unit, time, w), Xt, w)
    denom = float(np.sum(w * d_t * d_t))
    if denom <= 0:
        raise DataInsufficient(
            "the treatment has no within variation left after the fixed effects.",
            recovery_hint="Check that treatment timing varies across groups.",
        )
    estimate = float(np.sum(w * d_t * y_t) / denom)

    # Step 2: residuals with the null imposed, and their contrasts.
    eta = np.zeros((n_units, n_periods))
    eta[unit, time] = _residualise(
        _weighted_demean(y - null_value * d, unit, time, w), Xt, w
    )
    if variant == "authors":
        p1 = M[treated[0]]
        c = np.where(post, p1 / p1[post].sum(), p1 / p1[~post].sum())
    else:
        c = np.where(post, 1.0 / post.sum(), 1.0 / (~post).sum())
    sign = np.where(post, 1.0, -1.0)
    W = eta @ (sign * c)
    q = (1.0 / M) @ (c * c)

    # Step 3: Var(W | M) = A + B q.
    design = np.column_stack([np.ones(n_units), q])
    fit_w = M.sum(axis=1) if variant == "authors" else np.ones(n_units)
    sw = np.sqrt(fit_w)
    coef, *_ = _lstsq(design * sw[:, None], W**2 * sw, rcond=None)
    fit_kind = "wls" if variant == "authors" else "ols"
    var_j = design @ coef
    if np.any(var_j <= 0):
        from scipy.optimize import nnls

        coef = nnls(design * sw[:, None], W**2 * sw)[0]
        var_j = design @ coef
        fit_kind += "+nnls"
        warnings.warn(
            "did_few_treated(method='ferman_pinto'): the fitted variance "
            "function A + B q was negative for some group, so it was refitted "
            "with A, B >= 0.",
            UserWarning,
            stacklevel=3,
        )
    if np.any(var_j <= 0):
        raise DataInsufficient(
            "the fitted variance function A + B q is zero for some group even "
            "under the non-negativity constraint.",
            recovery_hint="Use method='conley_taber', or check group_size.",
            diagnostics={"A": float(coef[0]), "B": float(coef[1])},
        )
    sd_j = np.sqrt(var_j)
    W_norm = W / sd_j

    # Steps 4-5: the wild residual bootstrap.
    rng = np.random.default_rng(seed)
    draws = np.empty(n_boot)
    is_treated = np.zeros(n_units, dtype=bool)
    is_treated[treated] = True
    for start in range(0, n_boot, 1000):
        k = min(1000, n_boot - start)
        idx = rng.integers(0, n_units, size=(k, n_units))
        flip = rng.choice(np.array([-1.0, 1.0]), size=(k, n_units))
        Wb = W_norm[idx] * sd_j[None, :] * flip
        draws[start : start + k] = Wb[:, is_treated].mean(axis=1) - Wb[
            :, ~is_treated
        ].mean(axis=1)

    gap = abs(estimate - float(null_value))
    pvalue = float(np.mean(np.abs(draws) >= gap))
    lo, hi = np.quantile(draws, [alpha / 2.0, 1.0 - alpha / 2.0])
    ci: Tuple[float, float] = (estimate - float(hi), estimate - float(lo))
    return dict(
        estimate=estimate,
        draws=draws,
        pvalue=pvalue,
        ci=ci,
        W=W,
        q=q,
        var=var_j,
        W_normalized=W_norm,
        coef=coef,
        fit_kind=fit_kind,
        contrast_weights=c,
    )
