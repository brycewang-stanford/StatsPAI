"""Tests of the independence of irrelevant alternatives after ``sp.mlogit``.

Three tests of the same hypothesis (the odds between any two outcomes do not
depend on which other outcomes are available), each applied to every outcome
in turn by dropping it and refitting on the rest:

* Hausman and McFadden: the quadratic form of the coefficient differences in
  the generalised inverse of the difference of the two covariance matrices
  (Stata ``hausman r full, alleqs constant``, SPost ``mlogtest, hausman``);
* the same differences with their joint sandwich covariance (Stata ``suest``
  followed by ``test``, SPost ``mlogtest, suest``), which is a proper
  covariance matrix, so the statistic is never negative;
* Small and Hsiao: a likelihood-ratio test on a random split of the sample
  (SPost ``mlogtest, smhsiao``).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import stats

from ..exceptions import DataInsufficient, MethodIncompatibility

#: Singular values of ``V_r - V_f`` below ``p * HAUSMAN_TOL`` times the
#: largest are treated as zero, ``p`` the number of coefficients tested.
#: Measured on Stata 18's ``hausman`` with diagonal variance differences: the
#: rank switches at 2e-9, 3e-9, 4e-9, 8e-9, 21e-9 for p = 2, 3, 4, 8, 21,
#: whatever the scale of the matrix and the sign of its eigenvalues.
HAUSMAN_TOL = 1e-9


def hausman_quadratic(diff: np.ndarray, V: np.ndarray) -> Tuple[float, int, bool]:
    """``diff' V^- diff``, the rank used and whether ``V`` is p.s.d. there.

    ``V`` is a difference of two covariance matrices: it can be indefinite,
    so the statistic can be negative, which Stata prints too.
    """
    w, U = np.linalg.eigh((V + V.T) / 2.0)
    keep = np.abs(w) > len(diff) * HAUSMAN_TOL * float(np.max(np.abs(w)))
    z = U[:, keep].T @ diff
    return float(np.sum(z**2 / w[keep])), int(keep.sum()), bool(np.all(w[keep] > 0))


def wald_quadratic(diff: np.ndarray, V: np.ndarray) -> Tuple[float, int]:
    """``diff' V^- diff`` for a proper covariance matrix, and its rank.

    The rank is that of the correlation matrix, so it does not depend on the
    units of the regressors.
    """
    d = np.sqrt(np.maximum(np.diag(V), 1e-300))
    w, U = np.linalg.eigh(V / np.outer(d, d))
    keep = w > 1e-12 * len(d)
    z = U[:, keep].T @ (diff / d)
    return float(np.sum(z**2 / w[keep])), int(keep.sum())


def _fit(state: Dict[str, Any], mask: Any, cats: List[int], base: int) -> Any:
    """Multinomial logit on ``mask`` over the outcomes ``cats``."""
    from ._ml_newton import mlogit_newton

    remap = np.full(state["J"], -1)
    remap[cats] = np.arange(len(cats))
    return mlogit_newton(
        state["X"][mask],
        remap[state["y"][mask]],
        len(cats),
        int(remap[base]),
        maxiter=max(100, state["maxiter"]),
        tol=min(1e-8, state["tol"]),
    )


def rebased(
    theta: np.ndarray, J: int, k: int, old: int, new: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Coefficients against another base category, and the linear map."""
    src = [j for j in range(J) if j != old]
    dst = [j for j in range(J) if j != new]
    A = np.zeros(((J - 1) * k, (J - 1) * k))
    eye = np.eye(k)
    for r, j in enumerate(dst):
        if j != old:
            c = src.index(j)
            A[r * k : (r + 1) * k, c * k : (c + 1) * k] += eye
        if new != old:
            c = src.index(new)
            A[r * k : (r + 1) * k, c * k : (c + 1) * k] -= eye
    return A @ theta, A


def _restricted(
    state: Dict[str, Any], drop: int, min_rows: bool
) -> Optional[Tuple[np.ndarray, List[int], int, np.ndarray, Tuple[Any, ...]]]:
    """The fit without outcome ``drop``; None when it does not converge or
    the rows left are too few."""
    J, k = state["J"], state["X"].shape[1]
    cats = [j for j in range(J) if j != drop]
    # a dropped base is replaced by the first remaining category
    base = state["base"] if drop != state["base"] else cats[0]
    mask = np.asarray(state["y"] != drop)
    if min_rows and mask.sum() < k * (len(cats) - 1) + 10:
        return None
    fit = _fit(state, mask, cats, base)
    if not fit[5]:
        return None
    _, A = rebased(state["theta"], J, k, state["base"], base)
    others = [j for j in range(J) if j != base]
    rows = [
        others.index(j) * k + v for j in others if j != drop for v in range(k)
    ]  # the full model's coefficients that the restricted model has too
    return mask, cats, base, A[rows], fit


def hausman_tests(state: Dict[str, Any]) -> Tuple[Dict[Any, Dict[str, Any]], List[str]]:
    """Hausman-McFadden test for every outcome, and the outcomes skipped."""
    from ._optim_helpers import inverse_information

    out: Dict[Any, Dict[str, Any]] = {}
    skipped: List[str] = []
    if state["J"] < 3:
        # with two categories there is nothing left to drop
        return out, skipped
    for drop in range(state["J"]):
        label = state["categories"][drop]
        try:
            got = _restricted(state, drop, min_rows=True)
        except np.linalg.LinAlgError:
            got = None
            skipped.append(str(label))
            continue
        if got is None:
            # too few rows is silent, as before; a failed fit is reported
            if (state["y"] != drop).sum() >= state["X"].shape[1] * (
                state["J"] - 2
            ) + 10:
                skipped.append(str(label))
            continue
        _, _, _, M, fit = got
        V_r = inverse_information(fit[3])
        diff = fit[0] - M @ state["theta"]
        chi2, df, psd = hausman_quadratic(diff, V_r - M @ state["V_oim"] @ M.T)
        out[label] = {
            "chi2": chi2,
            "df": df,
            # a negative statistic has no chi-squared p-value (Stata prints
            # a missing one): the test's assumptions fail on these data
            "pvalue": float(stats.chi2.sf(chi2, df)) if chi2 >= 0 else np.nan,
            "v_diff_psd": psd,
        }
    return out, skipped


def suest_tests(state: Dict[str, Any]) -> Dict[Any, Dict[str, Any]]:
    """The Hausman comparison with the joint sandwich covariance."""
    n = len(state["y"])
    full_if = state["scores"] @ state["V_oim"]
    clusters = state["clusters"]
    out: Dict[Any, Dict[str, Any]] = {}
    for drop in range(state["J"]):
        got = _restricted(state, drop, min_rows=False)
        label = state["categories"][drop]
        if got is None:
            raise DataInsufficient(
                f"mlogtest: the model without outcome {label!r} could not be "
                "fitted.",
                recovery_hint="Merge sparse outcome categories.",
            )
        mask, _, _, M, fit = got
        infl = -full_if @ M.T
        infl[mask] += fit[2] @ np.linalg.inv(-fit[3])
        if clusters is None:
            G = n
        else:
            codes, uniq = np.unique(clusters, return_inverse=True)
            G = len(codes)
            summed = np.zeros((G, infl.shape[1]))
            np.add.at(summed, uniq, infl)
            infl = summed
        V = G / (G - 1.0) * infl.T @ infl
        diff = fit[0] - M @ state["theta"]
        chi2, df = wald_quadratic(diff, V)
        out[label] = {"chi2": chi2, "df": df, "pvalue": float(stats.chi2.sf(chi2, df))}
    return out


def _half(split: Any, n: int, rng: np.random.Generator) -> np.ndarray:
    """Boolean mask of the first half-sample."""
    if split is not None:
        s = np.asarray(split)
        if s.shape != (n,) or len(np.unique(s)) != 2:
            raise MethodIncompatibility(
                "mlogtest: split= must take two values, one per row of the "
                f"estimation sample ({n} rows).",
                recovery_hint="Pass a 0/1 column of the data the model was "
                "fitted on, or an array in estimation order.",
            )
        return np.asarray(s == np.unique(s)[0])
    mask = np.zeros(n, dtype=bool)
    mask[rng.permutation(n)[: n // 2]] = True
    return mask


def small_hsiao_tests(
    state: Dict[str, Any], split: Any, seed: Optional[int]
) -> Dict[Any, Dict[str, Any]]:
    """Small and Hsiao's likelihood-ratio test.

    The sample is split in two at random. The full choice set is estimated
    on each half and the coefficients are combined as ``b_0 = b_A / sqrt(2) +
    (1 - 1 / sqrt(2)) b_B``. On half B without the cases that chose the
    dropped outcome, ``2 (L(b_r) - L(b_0))`` compares the restricted model's
    maximum with the likelihood of the restricted choice set at ``b_0``.
    """
    J, k = state["J"], state["X"].shape[1]
    n = len(state["y"])
    rng = np.random.default_rng(seed)
    from ._ml_newton import mlogit_derivatives

    out: Dict[Any, Dict[str, Any]] = {}
    every = list(range(J))
    first = _half(split, n, rng)
    for drop in range(J):
        label = state["categories"][drop]
        cats = [j for j in every if j != drop]
        base = state["base"] if drop != state["base"] else cats[0]
        a = _fit(state, first, every, base)
        b = _fit(state, ~first, every, base)
        keep = ~first & (state["y"] != drop)
        r = _fit(state, keep, cats, base)
        if not (a[5] and b[5] and r[5]):
            raise DataInsufficient(
                f"mlogtest: a half-sample fit for outcome {label!r} did not "
                "converge (an outcome is probably too rare to split).",
                recovery_hint="Merge sparse outcomes, or use test='suest'.",
            )
        w = 1.0 / np.sqrt(2.0)
        mix = w * a[0] + (1.0 - w) * b[0]
        others = [j for j in every if j != base]
        rows = [others.index(j) * k + v for j in others if j != drop for v in range(k)]
        remap = np.full(J, -1)
        remap[cats] = np.arange(len(cats))
        parts, _ = mlogit_derivatives(
            state["X"][keep], remap[state["y"][keep]], len(cats), int(remap[base])
        )
        ll0 = parts(mix[rows])[0]
        chi2, df = 2.0 * (r[1] - ll0), len(rows)
        out[label] = {
            "ll_full": float(ll0),
            "ll_omit": float(r[1]),
            "chi2": float(chi2),
            "df": df,
            "pvalue": float(stats.chi2.sf(chi2, df)),
        }
    return out
