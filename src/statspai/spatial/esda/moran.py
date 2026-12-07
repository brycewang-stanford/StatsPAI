"""Moran's I — global and local (LISA)."""

from __future__ import annotations

import warnings
from typing import Any, Dict, Optional, Tuple

import numpy as np
from scipy import stats as sp_stats

from ..weights.core import W
from ._base import SpatialStatistic, permutation_pvalue


def _center(y: Any) -> np.ndarray:
    arr: np.ndarray = np.asarray(y, dtype=float).ravel()
    return np.asarray(arr - arr.mean(), dtype=float)


def moran(
    y: Any,
    w: W,
    permutations: int = 999,
    two_tailed: bool = True,
    seed: Optional[int] = None,
    assumption: str = "randomisation",
) -> SpatialStatistic:
    """Global Moran's I — test for global spatial autocorrelation.

    Moran's I measures whether values of ``y`` at nearby locations (as
    encoded by the spatial weights ``w``) are more similar (positive
    autocorrelation, clustering) or more dissimilar (negative
    autocorrelation, a checkerboard pattern) than would be expected under
    spatial randomness. Inference is provided both analytically (Cliff-Ord
    randomisation variance, giving a normal-approximation z-score) and via a
    conditional permutation test.

    Parameters
    ----------
    y : array_like
        Variable of interest, length ``n`` (one value per spatial unit).
        Flattened to 1-D internally.
    w : W
        Spatial weights object. ``w.sparse`` must be an ``n x n`` matrix whose
        total sum is non-zero. Row-standardised or binary weights both work.
    permutations : int, default 999
        Number of conditional random permutations used for the pseudo
        p-value. Set to ``0`` to skip the permutation test and rely on the
        analytic z-score only.
    two_tailed : bool, default True
        If True the analytic ``p_norm`` is two-tailed; otherwise it is the
        upper-tail (positive autocorrelation) p-value.
    seed : int, optional
        Seed for the permutation RNG (``numpy.random.default_rng``) for
        reproducible pseudo p-values.
    assumption : {"randomisation", "normality"}, default "randomisation"
        Null used for the analytic variance, as ``spdep::moran.test``'s
        ``randomisation=`` argument and ``sp.geary``'s ``assumption=``.
        ``"randomisation"`` is the Cliff-Ord randomisation variance with the
        sample kurtosis term; ``"normality"`` the variance under a normal
        ``y``, ``(n^2 S1 - n S2 + 3 S0^2) / ((n^2 - 1) S0^2) - E[I]^2``.

    Returns
    -------
    SpatialStatistic
        Result object with ``value`` (Moran's I), ``expectation``
        (``-1/(n-1)``), ``variance`` (under ``assumption``), ``z_score``,
        ``p_norm`` (analytic), ``p_sim`` (permutation pseudo p-value) and the
        raw ``simulations`` array.

    Raises
    ------
    ValueError
        If the weights matrix sums to zero, or ``y`` has zero variance.

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np
    >>> coords = np.random.default_rng(0).random((50, 2))
    >>> w = sp.knn_weights(coords, k=5)
    >>> y = np.random.default_rng(1).standard_normal(50)
    >>> res = sp.moran(y, w, permutations=999, seed=0)
    >>> round(res.value, 3)  # doctest: +SKIP
    -0.041

    See Also
    --------
    moran_local : Local indicators of spatial association (LISA).
    geary : Geary's C, an alternative global autocorrelation statistic.

    References
    ----------
    Moran, P. A. P. (1950). Notes on continuous stochastic phenomena.
    *Biometrika*, 37(1-2), 17-23. [@moran1950notes]
    """
    if assumption not in ("randomisation", "normality"):
        raise ValueError(
            "assumption must be 'randomisation' or 'normality', " f"got {assumption!r}"
        )
    z = _center(y)
    n = z.size
    S = w.sparse
    S0 = float(S.sum())
    if S0 == 0:
        raise ValueError("Weights matrix has zero total — cannot compute Moran's I.")
    if float(z @ z) == 0:
        raise ValueError("Variable has zero variance.")
    I, EI, VI = _moran_moments(z, S, n, assumption)  # noqa: E741
    if np.isfinite(VI):
        z_score = (I - EI) / np.sqrt(VI)
        p_norm = (
            (2 * sp_stats.norm.sf(abs(z_score)))
            if two_tailed
            else sp_stats.norm.sf(z_score)
        )
    else:
        z_score = np.nan
        p_norm = np.nan

    sims = None
    p_sim = None
    if permutations and permutations > 0:
        rng = np.random.default_rng(seed)
        sims = np.empty(permutations)
        for k in range(permutations):
            zp = rng.permutation(z)
            sims[k] = (n / S0) * ((zp @ (S @ zp)) / (zp @ zp))
        p_sim = permutation_pvalue(I, sims)

    return SpatialStatistic(
        name="Moran's I",
        value=I,
        expectation=EI,
        variance=VI,
        z_score=z_score,
        p_norm=p_norm,
        p_sim=p_sim,
        simulations=sims,
        extras={"assumption": assumption},
    )


def _moran_moments(
    z: np.ndarray, S: Any, n_eff: int, assumption: str
) -> Tuple[float, float, float]:
    """``(I, E[I], Var[I])`` for centred ``z`` under the Cliff-Ord null.

    ``n_eff`` is the number of units entering ``n / S0`` and the weight
    constants: ``z.size`` for ``sp.moran``, the number of units with
    neighbours for the correlogram (``spdep::moran.test``'s
    ``adjust.n = TRUE`` under ``zero.policy``). The kurtosis ``b2`` always
    uses every unit, as ``spdep::moran`` does. ``Var[I]`` is ``NaN`` when
    ``n_eff < 4`` (the randomisation variance divides by ``n - 3``).
    """
    n = float(n_eff)
    S0 = float(S.sum())
    I = (n / S0) * float(z @ (S @ z)) / float(z @ z)  # noqa: E741
    EI = -1.0 / (n - 1)
    S_plus = S + S.T
    S1 = 0.5 * float(S_plus.multiply(S_plus).sum())
    row_sum = np.asarray(S.sum(axis=1)).ravel()
    col_sum = np.asarray(S.sum(axis=0)).ravel()
    S2 = float(np.sum((row_sum + col_sum) ** 2))
    if assumption == "normality":
        VI = (n * n * S1 - n * S2 + 3 * S0**2) / (S0**2 * (n * n - 1)) - EI**2
        return I, EI, float(VI)
    C = (n - 1) * (n - 2) * (n - 3) * S0**2
    if C == 0:
        return I, EI, float("nan")
    b2 = z.size * np.sum(z**4) / (np.sum(z**2) ** 2)
    A = n * ((n**2 - 3 * n + 3) * S1 - n * S2 + 3 * S0**2)
    B = b2 * ((n**2 - n) * S1 - 2 * n * S2 + 6 * S0**2)
    VI = (A - B) / C - EI**2
    return I, EI, float(max(VI, 1e-12))


def moran_local(
    y: Any,
    w: W,
    permutations: int = 999,
    seed: Optional[int] = None,
    conditional: bool = True,
    alternative: str = "two-sided",
) -> Dict[str, Any]:
    """Local Moran's I (LISA) — per-location spatial association.

    Decomposes global Moran's I into a contribution ``I_i`` for each spatial
    unit, identifying local clusters (high-high / low-low) and spatial
    outliers (high-low / low-high). Each ``I_i`` gets a conditional
    permutation pseudo p-value.

    Parameters
    ----------
    y : array_like
        Variable of interest, length ``n``.
    w : W
        Spatial weights object; ``w.sparse`` is the ``n x n`` weights matrix.
    permutations : int, default 999
        Number of conditional permutations for the per-location pseudo
        p-values. ``0`` skips the permutation test.
    seed : int, optional
        Seed for the permutation RNG for reproducibility.
    conditional : bool, default True
        Moments of the analytic null. ``True`` uses the null conditional on
        the observed ``z_i`` (``spdep::localmoran``'s default
        ``conditional = TRUE``, Sokal, Oden and Thomson 1998); ``False`` the
        unconditional randomisation moments of Anselin (1995).
    alternative : {"two-sided", "greater", "less"}, default "two-sided"
        Alternative of the analytic ``p_norm`` (``"two.sided"`` is accepted
        as well, as in ``spdep``). The permutation ``p_sim`` is unaffected.

    Returns
    -------
    dict
        ``Is`` (the ``n`` local statistics), ``E_Is``, ``Var_Is`` and
        ``Z_Is`` (their analytic expectation, variance and standard
        deviate, ``spdep::localmoran``'s ``E.Ii`` / ``Var.Ii`` / ``Z.Ii``
        with ``mlvar = TRUE``), ``p_norm`` (normal p-value of ``Z_Is``),
        ``p_sim`` (permutation pseudo p-values, ``None`` when
        ``permutations=0``) and ``simulations``.

    Raises
    ------
    ValueError
        If ``y`` has zero variance or an option is not one of the listed
        values.

    Warns
    -----
    UserWarning
        If some units have no positive analytic variance (no neighbours,
        or ``z_i = 0`` under ``conditional=True``): their ``Z_Is`` and
        ``p_norm`` are ``NaN``.

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np
    >>> coords = np.random.default_rng(0).random((40, 2))
    >>> w = sp.knn_weights(coords, k=4)
    >>> y = np.random.default_rng(2).standard_normal(40)
    >>> out = sp.moran_local(y, w, permutations=499, seed=0)
    >>> out["Is"].shape
    (40,)

    See Also
    --------
    moran : Global Moran's I.

    References
    ----------
    Anselin, L. (1995). Local indicators of spatial association---LISA.
    *Geographical Analysis*, 27(2), 93-115. [@anselin1995local]
    """
    alt = _check_alternative(alternative)
    z = _center(y)
    n = z.size
    m2 = np.sum(z**2) / n
    if m2 == 0:
        raise ValueError("Variable has zero variance.")
    S = w.sparse
    Ii = z * (S @ z) / m2
    E_I, V_I = _local_moments(z, S, conditional)
    no_var = ~(V_I > 0)
    if np.any(no_var):
        warnings.warn(
            f"moran_local: {int(no_var.sum())} unit(s) have no positive analytic "
            "variance (no neighbours, or z_i = 0 under conditional=True); "
            "their Z_Is and p_norm are NaN.",
            UserWarning,
            stacklevel=2,
        )
    Z_I = np.full(n, np.nan)
    Z_I[~no_var] = (Ii[~no_var] - E_I[~no_var]) / np.sqrt(V_I[~no_var])
    p_norm = _normal_p(Z_I, alt)
    sims = None
    p_sim = None
    if permutations and permutations > 0:
        sims = _conditional_local_sims(z, S.tocsr(), m2, int(permutations), seed)
        p_sim = np.array([permutation_pvalue(Ii[i], sims[:, i]) for i in range(n)])
    return {
        "Is": Ii,
        "E_Is": E_I,
        "Var_Is": V_I,
        "Z_Is": Z_I,
        "p_norm": p_norm,
        "p_sim": p_sim,
        "simulations": sims,
    }


def _check_alternative(alternative: str) -> str:
    """``"two-sided"`` / ``"greater"`` / ``"less"`` (``"two.sided"`` too)."""
    alt = "two-sided" if alternative == "two.sided" else alternative
    if alt not in ("two-sided", "greater", "less"):
        raise ValueError(
            "alternative must be 'two-sided', 'greater' or 'less', "
            f"got {alternative!r}"
        )
    return alt


def _normal_p(z: Any, alternative: str) -> Any:
    """Normal p-value of a standard deviate under ``alternative``."""
    if alternative == "greater":
        return sp_stats.norm.sf(z)
    if alternative == "less":
        return sp_stats.norm.cdf(z)
    return 2.0 * sp_stats.norm.sf(np.abs(z))


def _local_moments(
    z: np.ndarray, S: Any, conditional: bool
) -> Tuple[np.ndarray, np.ndarray]:
    """Analytic ``E[I_i]`` and ``Var[I_i]`` of the local Moran statistics.

    The formulas of ``spdep::localmoran`` with ``mlvar = TRUE``
    (``m2 = sum z^2 / n``, ``b2 = m4 / m2^2``), with ``W_i = sum_j w_ij``
    and ``W_i2 = sum_j w_ij^2``::

        conditional:   E = -z_i^2 W_i / ((n - 1) m2)
                       V = (z_i / m2)^2 n / (n - 2)
                           (W_i2 - W_i^2 / (n - 1)) (m2 - z_i^2 / (n - 1))
        unconditional: E = -W_i / (n - 1)
                       V = A W_i2 + B (W_i^2 - W_i2) - E^2,
                       A = (n - b2) / (n - 1),
                       B = (2 b2 - n) / ((n - 1)(n - 2))
    """
    n = z.size
    m2 = float(np.sum(z**2)) / n
    Wi = np.asarray(S.sum(axis=1)).ravel()
    Wi2 = np.asarray(S.multiply(S).sum(axis=1)).ravel()
    if conditional:
        E = -(z**2) * Wi / ((n - 1) * m2)
        V = (
            (z / m2) ** 2
            * (n / (n - 2))
            * (Wi2 - Wi**2 / (n - 1))
            * (m2 - z**2 / (n - 1))
        )
    else:
        b2 = (float(np.sum(z**4)) / n) / m2**2
        A = (n - b2) / (n - 1)
        B = (2 * b2 - n) / ((n - 1) * (n - 2))
        E = -Wi / (n - 1)
        V = A * Wi2 + B * (Wi**2 - Wi2) - E**2
    return np.asarray(E, dtype=float), np.asarray(V, dtype=float)


def _conditional_local_sims(
    z: np.ndarray, S: Any, m2: float, permutations: int, seed: Optional[int]
) -> np.ndarray:
    """Conditional-randomisation replicates of the local Moran statistics.

    Anselin (1995): ``z_i`` stays at ``i`` and the neighbours of ``i``
    receive a random draw, without replacement, from the other ``n - 1``
    values. One set of draws of ``n - 1`` indices per replicate is shared
    across locations and mapped past ``i`` (the index trick of PySAL's
    ``crand``), so each location's replicates have the right distribution.
    A self-weight ``w_ii`` keeps ``z_i``. Through 1.40.2 every replicate
    permuted all ``n`` values, ``z_i`` included, which centres the
    replicates at 0 rather than at ``-z_i^2 w_i. / ((n - 1) m2)``.
    """
    n = z.size
    indptr, indices, data = S.indptr, S.indices, S.data
    k_max = int(np.max(np.diff(indptr))) if n else 0
    rng = np.random.default_rng(seed)
    if k_max > 0 and n > 1:
        rids = np.stack(
            [rng.permutation(n - 1)[: min(k_max, n - 1)] for _ in range(permutations)]
        )
    sims = np.zeros((permutations, n))
    for i in range(n):
        cols = indices[indptr[i] : indptr[i + 1]]
        vals = data[indptr[i] : indptr[i + 1]]
        own = cols == i
        self_term = float(vals[own].sum()) * z[i]
        cols, vals = cols[~own], vals[~own]
        k_i = cols.size
        lag = np.full(permutations, self_term)
        if k_i > 0:
            idx = rids[:, :k_i]
            idx = idx + (idx >= i)
            lag = lag + z[idx] @ vals
        sims[:, i] = z[i] * lag / m2
    return sims
