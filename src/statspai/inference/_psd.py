"""Standard errors from a covariance matrix that may not be positive definite.

Kernel-weighted HAC estimators — Conley spatial HAC above all — are *not*
guaranteed positive semi-definite in finite samples. With a uniform (indicator)
spatial kernel the weight matrix is generally not a PSD kernel, so
``S' W S`` can land with negative entries on its diagonal. This is a
substantive property of the estimator, not floating-point noise: Stata's
``acreg`` reproduces the same negative variances and reports the affected
standard errors as missing (``.``).

The repo-wide idiom ``np.sqrt(np.maximum(np.diag(V), 0))`` is fine for
sandwiches that are PSD by construction, where a ``-1e-18`` is rounding. Used
on a Conley vcov it silently converts "this estimator failed here" into
``se = 0`` — which downstream reads as an infinitely precise estimate: ``t =
inf``, ``p = 0``. That is the most dangerous possible way to fail.

So: clamp what is genuinely rounding, and return ``nan`` plus a loud warning
for anything materially negative.
"""

from __future__ import annotations

import warnings
from typing import Any, Optional, Sequence

import numpy as np

from ..exceptions import NumericalInstability

__all__ = [
    "se_from_vcov",
    "psd_diagnostics",
    "without_variance",
    "warn_multiway",
    "se_or_nan",
]

#: A diagonal entry counts as rounding noise if it is negative but smaller in
#: magnitude than ``_NOISE_TOL`` times the largest positive variance. Anything
#: bigger is reported, not hidden.
_NOISE_TOL = 1e-10


def psd_diagnostics(vcov: np.ndarray, tol: float = _NOISE_TOL) -> dict:
    """Classify the diagonal of ``vcov`` into ok / rounding-noise / negative."""
    diag = np.asarray(np.diag(np.asarray(vcov, dtype=float)), dtype=float)
    scale = float(np.max(diag)) if diag.size and np.max(diag) > 0 else 1.0
    noise = (diag < 0) & (np.abs(diag) <= tol * scale)
    negative = (diag < 0) & ~noise
    return {
        "diag": diag,
        "noise_mask": noise,
        "negative_mask": negative,
        "n_negative": int(negative.sum()),
        "scale": scale,
    }


def se_from_vcov(
    vcov: np.ndarray,
    names: Optional[Sequence[str]] = None,
    *,
    estimator: str = "HAC",
    on_negative: str = "warn",
    tol: float = _NOISE_TOL,
) -> np.ndarray:
    """Standard errors from ``vcov``, honest about non-PSD diagonals.

    Parameters
    ----------
    vcov : ndarray
        Covariance matrix.
    names : sequence of str, optional
        Coefficient names, used to say *which* terms failed.
    estimator : str
        Estimator label for the message (e.g. ``"Conley spatial HAC"``).
    on_negative : {"warn", "raise"}
        ``"warn"`` returns ``nan`` for the affected terms and warns (this is
        Stata ``acreg``'s behaviour). ``"raise"`` raises
        :class:`~statspai.exceptions.NumericalInstability`.
    tol : float
        Relative tolerance below which a negative variance is treated as
        rounding noise and clamped to zero silently.

    Returns
    -------
    ndarray
        Standard errors; ``nan`` wherever the variance was materially negative.
    """
    if on_negative not in ("warn", "raise"):
        raise ValueError(f"on_negative must be 'warn' or 'raise', got {on_negative!r}")

    diagnostics = psd_diagnostics(vcov, tol=tol)
    diag = diagnostics["diag"].copy()
    negative = diagnostics["negative_mask"]

    # Rounding-level negatives are genuinely zero; clamp them without noise.
    diag[diagnostics["noise_mask"]] = 0.0

    if not negative.any():
        return np.asarray(np.sqrt(diag))

    if names is not None and len(names) == diag.size:
        offenders = [str(names[i]) for i in np.flatnonzero(negative)]
    else:
        offenders = [f"index {i}" for i in np.flatnonzero(negative)]
    worst = float(diag[negative].min())

    message = (
        f"{estimator} produced a non-positive-definite covariance matrix: "
        f"{len(offenders)} of {diag.size} variance(s) are negative "
        f"(most negative: {worst:.3g}) for term(s) {offenders}. "
        f"Standard errors for those terms are reported as nan, not 0 — a "
        f"negative variance means the estimator has failed here, and clamping "
        f"it to 0 would imply infinite precision (t=inf, p=0).\n"
        f"This is expected behaviour for kernel-weighted HAC estimators and "
        f"Stata's acreg reports the same terms as missing. Common remedies: "
        f"widen or narrow the distance cutoff, switch to kernel='bartlett' "
        f"(tapered kernels are far better behaved than the uniform "
        f"indicator), or check whether the coordinates are collinear with the "
        f"absorbed fixed effects — if every unit in an FE group shares one "
        f"location, the spatial weights carry no within-group information."
    )

    if on_negative == "raise":
        raise NumericalInstability(message)

    warnings.warn(message, RuntimeWarning, stacklevel=3)
    se = np.full(diag.size, np.nan, dtype=float)
    ok = ~negative
    se[ok] = np.sqrt(diag[ok])
    return se


def se_or_nan(vcov: np.ndarray) -> np.ndarray:
    """Square roots of the variances, NaN for a negative one.

    For accessors that may be called many times on a fit that has already
    warned; numpy's "invalid value encountered in sqrt" explains nothing.
    """
    diag = np.diag(np.asarray(vcov, dtype=float))
    return np.asarray(np.sqrt(np.where(diag < 0, np.nan, diag)))


def without_variance(raw: np.ndarray, fixed: np.ndarray, tol: float) -> np.ndarray:
    """Which variances of a multiway covariance leave nothing to report.

    ``raw`` is the inclusion-exclusion sum, ``fixed`` the same matrix with
    its negative eigenvalues at zero. A coefficient whose raw variance is
    negative (below ``-tol``) and whose adjusted variance is zero is marked:
    the only coefficient of a model, or every coefficient of a matrix
    without a positive eigenvalue. Zero there is the bound of the
    adjustment, not a measure of precision. In a larger model the other
    directions usually leave a positive variance and nothing is marked.
    """
    before = np.diag(np.asarray(raw, dtype=float))
    after = np.diag(np.asarray(fixed, dtype=float))
    return np.asarray((before < -tol) & (after <= 1e-12 * np.abs(before)))


def warn_multiway(
    estimator: str,
    n_negative: int,
    vcov: np.ndarray,
    names: Optional[Sequence[Any]] = None,
    *,
    also: str = "",
    stacklevel: int = 3,
) -> None:
    """Say what was done to a multiway covariance with negative eigenvalues.

    ``vcov`` is the matrix :func:`~statspai.inference.jackknife.psd_adjust`
    returned: NaN marks the coefficients without a variance. ``also`` is a
    closing sentence of the caller's own.
    """
    if not n_negative:
        return
    lost = np.flatnonzero(np.isnan(np.diag(np.asarray(vcov, dtype=float))))
    if lost.size:
        if names is not None and len(names) == np.shape(vcov)[0]:
            what = f"of {[str(names[int(i)]) for i in lost]} "
        else:
            what = ""
        message = (
            f"{estimator}: the multiway clustered variance {what}is negative. "
            "It is the sum of the one-way variances minus that of their "
            "intersection, which can fall below zero when a clustering "
            "dimension has few clusters. No standard error follows from it, "
            "so the standard error, the test and the interval are NaN (Stata "
            "prints them as missing; R's fixest prints 1e-8). Cluster on one "
            "dimension instead: fit it once for each and report the larger "
            "standard error, or use sp.wild_cluster_boot with one cluster "
            "variable when it has few clusters."
        )
    else:
        message = (
            f"{estimator}: the multiway clustered covariance is not positive "
            f"semi-definite ({n_negative} negative eigenvalue"
            f"{'s' if n_negative > 1 else ''}); they were set to zero, the "
            "adjustment of Cameron, Gelbach and Miller (2011) that R's fixest "
            "applies. This happens when one clustering dimension has few "
            "clusters relative to the number of coefficients; treat joint "
            "tests with care."
        )
    warnings.warn(
        f"{message} {also}".rstrip(), RuntimeWarning, stacklevel=stacklevel + 1
    )
