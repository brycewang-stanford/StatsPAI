"""Design options of :func:`sp.ri_test`: user permutations, assignment
probabilities, inverse-probability statistics and non-zero sharp nulls.

Kept apart from ``randomization.py`` so that file stays readable; every
function here is private and called from ``ri_test`` only.

Conventions (R ``ri`` / ``ri2``):

* ``perms`` is an ``n x R`` matrix, one column per assignment, the layout of
  ``ri::genperms`` and ``randomizr::obtain_permutation_matrix``.
* Assignment probabilities default to the design's: the share of the
  supplied ``perms`` that treat each unit (``ri::genprobexact`` applied to the
  permutation matrix, ``randomizr::declare_ra(permutation_matrix=)``), or,
  without ``perms``, the treated share of the unit's stratum counted in
  clusters when ``cluster`` is given (complete randomization).
* ``stat='ipw'`` is the coefficient on the treatment in the regression of the
  outcome on the treatment (and covariates) weighted by ``d/p + (1-d)/(1-p)``
  (``ri::estate(Y, Z, X, prob)``, ``ri2::conduct_ri(IPW=TRUE)``); without
  covariates it is the difference of the inverse-probability weighted means.
* ``stat='ht'`` is the Horvitz-Thompson difference in totals divided by
  ``N``: ``(sum y d / p - sum y (1-d) / (1-p)) / N``
  (``ri::estate(..., HT=TRUE)``).
* A sharp null of a constant effect ``tau`` fills in the potential outcomes
  ``Y0 = Y - tau * x`` (``x`` the regressor) and recomputes the statistic on
  ``Y0 + tau * x_perm`` (``ri::genouts(Y, Z, ate=tau)``, ``ri2``'s
  ``sharp_hypothesis``); two-sided p-values are centred at ``tau``.
"""

from typing import Any, Callable, Optional, Tuple, Union

import numpy as np
import pandas as pd

from ..core._linalg import lstsq as _lstsq
from ..exceptions import DataInsufficient, MethodIncompatibility

#: Statistics that estimate the effect itself, so that under a constant
#: effect ``tau`` their null distribution is centred at ``tau``.
EFFECT_STATS = ("diff_means", "ols", "lin", "ipw", "ht")
#: Effect statistics with ``stat(Y0 + tau x, d) == stat(Y0, d) + tau``
#: (regression coefficients on the regressor ``x``); ``'ht'`` is not one.
EQUIVARIANT_STATS = ("diff_means", "ols", "lin", "ipw")
ALTERNATIVES = ("two-sided", "greater", "less")

_TIE_RTOL = 1e-12  # same slack as randomization._TIE_RTOL


def ri_pvalues(
    perm: np.ndarray, obs: float, center: float
) -> Tuple[float, float, float]:
    """Two-sided (about ``center``), greater and less randomization p-values.

    Ties count as extreme up to a relative slack of 1e-12. With
    ``center == 0`` the two-sided and greater values are those of
    ``randomization._share_at_least``.
    """
    perm = np.asarray(perm, dtype=float)
    obs = float(obs)
    dev_obs = abs(obs - center)
    tol2 = _TIE_RTOL * max(1.0, dev_obs)
    tol1 = _TIE_RTOL * max(1.0, abs(obs))
    p_two = float(np.mean(np.abs(perm - center) >= dev_obs - tol2))
    p_greater = float(np.mean(perm >= obs - tol1))
    p_less = float(np.mean(perm <= obs + tol1))
    return p_two, p_greater, p_less


def check_alternative(alternative: str) -> str:
    if alternative not in ALTERNATIVES:
        raise ValueError(
            f"alternative must be one of {ALTERNATIVES}, got {alternative!r}."
        )
    return alternative


def read_perms(
    perms: Any,
    n_data: int,
    keep_pos: np.ndarray,
    clusters: Optional[np.ndarray],
    binary: bool,
) -> np.ndarray:
    """Validate a user permutation matrix and return it as ``(R, n_kept)``."""
    P: np.ndarray = np.asarray(perms, dtype=float)
    if P.ndim != 2:
        raise MethodIncompatibility(
            "perms= must be a 2-D matrix with one row per row of data and one "
            "column per assignment.",
            recovery_hint="Pass an n x R array (the layout of R ri::genperms).",
        )
    if P.shape[0] != n_data:
        hint = (
            " It has one column per row of data: pass its transpose."
            if P.shape[1] == n_data
            else ""
        )
        raise MethodIncompatibility(
            f"perms= has {P.shape[0]} rows but data has {n_data}.{hint}",
            recovery_hint="Pass an n x R matrix: rows are the rows of data, "
            "columns are assignments.",
            diagnostics={"perms_shape": list(P.shape), "n_rows": n_data},
        )
    if P.shape[1] < 1:
        raise DataInsufficient(
            "perms= has no columns.",
            recovery_hint="Pass at least one assignment (column).",
        )
    if not np.all(np.isfinite(P)):
        raise MethodIncompatibility(
            "perms= contains missing or non-finite values.",
            recovery_hint="Every entry must be a treatment value.",
        )
    P = P[keep_pos].T
    if binary and not np.all(np.isin(P, (0.0, 1.0))):
        raise MethodIncompatibility(
            "perms= has values other than 0 / 1 for a binary treatment.",
            recovery_hint="Each column must be a 0/1 assignment vector.",
        )
    if clusters is not None:
        codes = pd.factorize(clusters)[0]
        first = np.full(int(codes.max()) + 1, -1)
        first[codes[::-1]] = np.arange(codes.size)[::-1]
        if not np.array_equal(P, P[:, first[codes]]):
            raise MethodIncompatibility(
                "perms= assigns different values within a cluster.",
                recovery_hint="Under cluster= every column must be constant "
                "within clusters (one assignment per cluster).",
            )
    return P


def read_prob(prob: Any, data: pd.DataFrame) -> np.ndarray:
    """Per-row assignment probabilities from a column name or an array."""
    p: np.ndarray
    if isinstance(prob, str):
        if prob not in data.columns:
            raise MethodIncompatibility(
                f"prob={prob!r} is not a column of data.",
                recovery_hint="Pass a column name or an array with one "
                "probability per row of data.",
            )
        p = data[prob].to_numpy(dtype=float)
    else:
        p = np.asarray(prob, dtype=float).ravel()
        if p.size != len(data):
            raise MethodIncompatibility(
                f"prob= has {p.size} values but data has {len(data)} rows.",
                recovery_hint="Pass one probability per row of data.",
            )
    return p


def check_prob(p: np.ndarray, source: str) -> np.ndarray:
    """Refuse probabilities outside (0, 1): the inverse weights are undefined."""
    bad = ~np.isfinite(p) | (p <= 0.0) | (p >= 1.0)
    if bad.any():
        raise MethodIncompatibility(
            f"Assignment probabilities ({source}) must lie strictly between 0 "
            f"and 1; {int(bad.sum())} rows do not.",
            recovery_hint="Units that are always (or never) treated carry no "
            "randomization information for an inverse-probability statistic: "
            "drop them or pass prob= explicitly.",
            diagnostics={"n_bad": int(bad.sum())},
        )
    return p


def design_prob(
    D: np.ndarray,
    clusters: Optional[np.ndarray],
    strata: Optional[np.ndarray],
    perm_matrix: Optional[np.ndarray],
) -> np.ndarray:
    """Probability that each unit is treated under the design.

    With a permutation matrix: the share of its assignments that treat the
    unit. Otherwise complete randomization: the treated share of the unit's
    stratum, counted in clusters when ``clusters`` is given.
    """
    out: np.ndarray
    if perm_matrix is not None:
        out = perm_matrix.mean(axis=0)
        return out
    n = D.size
    st = np.zeros(n, dtype=int) if strata is None else pd.factorize(strata)[0]
    if clusters is None:
        tr = np.bincount(st, weights=D)
        tot = np.bincount(st).astype(float)
        out = (tr / tot)[st]
        return out
    codes = pd.factorize(clusters)[0]
    G = int(codes.max()) + 1
    first = np.full(G, -1)
    first[codes[::-1]] = np.arange(n)[::-1]
    cl_st = st[first]
    cl_d = D[first]
    tr = np.bincount(cl_st, weights=cl_d)
    tot = np.bincount(cl_st).astype(float)
    out = (tr / tot)[st]
    return out


def ipw_stat_factory(
    p: np.ndarray, X: Optional[np.ndarray]
) -> Callable[[np.ndarray, np.ndarray], float]:
    """Coefficient on ``d`` in the IPW-weighted regression of y on [1, d, X]."""
    n = p.size
    ones = np.ones(n)
    Xc = np.empty((n, 0)) if X is None else np.asarray(X, dtype=float)

    def ipw(y_: np.ndarray, d_: np.ndarray) -> float:
        d_ = np.asarray(d_, dtype=float)
        w = d_ / p + (1.0 - d_) / (1.0 - p)
        if Xc.shape[1] == 0:
            w1, w0 = w * d_, w * (1.0 - d_)
            return float(w1 @ y_ / w1.sum() - w0 @ y_ / w0.sum())
        Z = np.column_stack([ones, d_, Xc])
        sw = np.sqrt(w)
        beta = _lstsq(Z * sw[:, None], y_ * sw, rcond=None)[0]
        return float(beta[1])

    return ipw


def ht_stat_factory(p: np.ndarray) -> Callable[[np.ndarray, np.ndarray], float]:
    """Horvitz-Thompson difference in totals divided by ``N``."""
    n = p.size

    def ht(y_: np.ndarray, d_: np.ndarray) -> float:
        d_ = np.asarray(d_, dtype=float)
        return float((np.sum(y_ * d_ / p) - np.sum(y_ * (1.0 - d_) / (1.0 - p))) / n)

    return ht


def resolve_prob(
    stat: Union[str, Any],
    prob: Any,
    data: pd.DataFrame,
    keep_pos: np.ndarray,
    D: np.ndarray,
    clusters: Optional[np.ndarray],
    strata: Optional[np.ndarray],
    perm_matrix: Optional[np.ndarray],
) -> Optional[np.ndarray]:
    """The probabilities used by ``stat='ipw'`` / ``'ht'`` (``None`` otherwise)."""
    uses_prob = isinstance(stat, str) and stat in ("ipw", "ht")
    if prob is not None and not uses_prob:
        raise MethodIncompatibility(
            f"prob= is used by stat='ipw' / 'ht' only, not stat={stat!r}.",
            recovery_hint="Pass stat='ipw' for the inverse-probability weighted "
            "difference in means (R ri::estate(Y, Z, prob=)) or stat='ht' for "
            "the Horvitz-Thompson estimator.",
        )
    if not uses_prob:
        return None
    if prob is not None:
        return check_prob(read_prob(prob, data)[keep_pos], "prob=")
    src = "the rows of perms=" if perm_matrix is not None else "the design"
    return check_prob(design_prob(D, clusters, strata, perm_matrix), src)


def stat_label(stat: Any) -> str:
    return stat if isinstance(stat, str) else getattr(stat, "__name__", "callable")


def describe_null(stat: Any, null_effect: float) -> Tuple[float, bool]:
    """``(center, effect_scale)`` for the two-sided p-value.

    ``effect_scale`` is True when ``observed`` and the permutation distribution
    are on the scale of the effect (null centre ``tau``); otherwise they are
    the statistic of the adjusted outcome ``y - tau x`` (null centre 0).
    """
    effect = isinstance(stat, str) and stat in EFFECT_STATS
    return (float(null_effect) if effect else 0.0), effect
