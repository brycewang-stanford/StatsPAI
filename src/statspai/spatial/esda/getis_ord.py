"""Getis-Ord G — global and local hotspot statistics."""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np

from ..._deferred import stats as sp_stats
from ..weights.core import W
from ._base import SpatialStatistic, permutation_pvalue


def getis_ord_g(
    y: Any, w: W, permutations: int = 999, seed: Optional[int] = None
) -> SpatialStatistic:
    """Global Getis-Ord G — overall concentration of high (or low) values.

    The global G statistic summarises whether high values of ``y`` are
    globally concentrated among neighbouring units. It requires non-negative
    ``y``. Larger-than-expected G indicates clustering of high values; smaller
    indicates clustering of low values.

    Parameters
    ----------
    y : array_like
        Non-negative variable of interest, length ``n``.
    w : W
        Spatial weights object defining the neighbourhood structure.
    permutations : int, default 999
        Number of random permutations for the pseudo p-value ``p_sim``.
        ``0`` skips the permutation test; the analytic moments are reported
        either way.
    seed : int, optional
        Seed for the permutation RNG for reproducibility.

    Returns
    -------
    SpatialStatistic
        Result with ``value`` (G), ``expectation`` (``S0 / (n(n-1))``),
        ``variance`` (analytic, under randomisation), ``z_score`` and
        ``p_norm`` (two-sided, from the analytic variance), and ``p_sim`` /
        ``simulations``. ``extras`` holds the moments of the permutation
        draws: ``EG_sim``, ``VG_sim``, ``z_sim`` and ``p_z_sim``.

    Notes
    -----
    The variance is Getis and Ord's (1992) randomisation variance,
    ``E[G^2] - E[G]^2`` with ``E[G^2]`` from the ``B0`` ... ``B4``
    coefficients (with the erratum's 6 in ``B1``), as in R
    ``spdep::globalG.test`` and PySAL ``esda.G``. Through 1.47 the variance,
    z and normal p-value came from the permutation draws (so they moved with
    the seed and were NaN with ``permutations=0``).

    Raises
    ------
    ValueError
        If any element of ``y`` is negative, or ``y`` is degenerate.

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np
    >>> coords = np.random.default_rng(0).random((50, 2))
    >>> w = sp.knn_weights(coords, k=5)
    >>> y = np.random.default_rng(4).random(50)  # non-negative
    >>> res = sp.getis_ord_g(y, w, seed=0)
    >>> res.value > 0
    True

    See Also
    --------
    getis_ord_local : Local Gi / Gi* hotspot statistics.

    References
    ----------
    Getis, A. and Ord, J. K. (1992). The analysis of spatial association by
    use of distance statistics. *Geographical Analysis*, 24(3), 189-206.
    [@getis1992analysis]
    """
    y = np.asarray(y, dtype=float).ravel()
    if np.any(y < 0):
        raise ValueError("Getis-Ord G requires non-negative y.")
    S = w.sparse
    n = y.size
    diag = S.diagonal()
    # The statistic skips i == j, so its moments use the off-diagonal weights.
    S0 = float(S.sum() - diag.sum())
    num = float(y @ (S @ y) - np.sum(diag * y * y))
    den = float(np.sum(y) ** 2 - np.sum(y**2))
    if den == 0:
        raise ValueError("Degenerate y for Getis-Ord G.")
    G = num / den

    EG = S0 / (n * (n - 1)) if n > 1 else np.nan
    VG = _global_g_variance(S, y, EG)
    z_score = (G - EG) / np.sqrt(VG) if VG > 0 else np.nan
    p_norm = 2 * sp_stats.norm.sf(abs(z_score)) if VG > 0 else np.nan
    sims = None
    p_sim = None
    extras: Dict[str, float] = {}
    if permutations and permutations > 0:
        rng = np.random.default_rng(seed)
        sims = np.empty(permutations)
        for k in range(permutations):
            yp = rng.permutation(y)
            sims[k] = (yp @ (S @ yp) - np.sum(diag * yp * yp)) / (
                np.sum(yp) ** 2 - np.sum(yp**2)
            )
        p_sim = permutation_pvalue(G, sims)
        EG_sim = float(np.mean(sims))
        VG_sim = float(np.var(sims, ddof=1))
        z_sim = (G - EG_sim) / np.sqrt(VG_sim) if VG_sim > 0 else np.nan
        extras = {
            "EG_sim": EG_sim,
            "VG_sim": VG_sim,
            "z_sim": float(z_sim),
            "p_z_sim": float(2 * sp_stats.norm.sf(abs(z_sim))),
        }

    return SpatialStatistic(
        name="Getis-Ord G",
        value=G,
        expectation=EG,
        variance=VG,
        z_score=z_score,
        p_norm=p_norm,
        p_sim=p_sim,
        simulations=sims,
        extras=extras,
    )


def _global_g_variance(S: Any, y: np.ndarray, EG: float) -> float:
    """Randomisation variance of the global G (Getis and Ord 1992, with the
    erratum's coefficient 6 in ``B1``), on the off-diagonal weights."""
    n = y.size
    if n < 4:
        import warnings

        warnings.warn(
            f"Getis-Ord G: the analytic variance needs n >= 4 (got {n}); "
            "variance, z_score and p_norm are NaN.",
            UserWarning,
            stacklevel=3,
        )
        return float("nan")
    Wd = S.tocsr(copy=True).astype(float)
    Wd.setdiag(0.0)
    Wd.eliminate_zeros()
    S0 = float(Wd.sum())
    Ws = Wd + Wd.T
    S1 = 0.5 * float(Ws.multiply(Ws).sum())
    rc = np.asarray(Wd.sum(axis=0)).ravel() + np.asarray(Wd.sum(axis=1)).ravel()
    S2 = float(np.sum(rc**2))
    S02 = S0 * S0
    n2 = n * n
    B0 = (n2 - 3 * n + 3) * S1 - n * S2 + 3 * S02
    B1 = -((n2 - n) * S1 - 2 * n * S2 + 6 * S02)
    B2 = -(2 * n * S1 - (n + 3) * S2 + 6 * S02)
    B3 = 4 * (n - 1) * S1 - 2 * (n + 1) * S2 + 8 * S02
    B4 = S1 - S2 + S02
    m1, m2 = float(np.sum(y)), float(np.sum(y**2))
    m3, m4 = float(np.sum(y**3)), float(np.sum(y**4))
    EG2 = (B0 * m2**2 + B1 * m4 + B2 * m1**2 * m2 + B3 * m1 * m3 + B4 * m1**4) / (
        (m1**2 - m2) ** 2 * n * (n - 1) * (n - 2) * (n - 3)
    )
    return float(EG2 - EG**2)


def getis_ord_local(
    y: Any,
    w: W,
    star: bool = True,
    permutations: int = 999,
    seed: Optional[int] = None,
) -> Dict[str, np.ndarray]:
    """Local Getis-Ord Gi / Gi* — hotspot and coldspot detection.

    Computes a standardised local statistic for each unit measuring whether it
    is surrounded by high values (a hotspot, large positive z) or low values
    (a coldspot, large negative z). With ``star=True`` the focal unit is
    included in its own neighbourhood (Gi*); with ``star=False`` it is
    excluded (Gi).

    Parameters
    ----------
    y : array_like
        Variable of interest, length ``n``.
    w : W
        Spatial weights object; densified internally to an ``n x n`` matrix.
    star : bool, default True
        If True compute Gi* (self-included); otherwise Gi (self-excluded).
    permutations : int, default 999
        Accepted for API symmetry; the current implementation returns the
        analytic standardised statistic.
    seed : int, optional
        Seed placeholder for API symmetry.

    Returns
    -------
    dict
        ``"Gs"`` and ``"z"``: the ``n`` standardised statistics (the two
        coincide; ``"Gs"`` keeps its historical meaning). ``"G"``: the raw
        ratios, ``G_i = sum_j w_ij y_j / sum_{j != i} y_j`` (Gi) or
        ``G*_i = sum_j w_ij y_j / sum_j y_j`` with ``w_ii = 1`` (Gi*).
        ``"EG"`` and ``"VG"``: their means and variances under
        randomisation, so ``z = (G - EG) / sqrt(VG)``.

    Notes
    -----
    PySAL ``esda.G_Local`` calls the raw ratio ``Gs`` and the standardised
    one ``Zs``; here ``Gs`` is the standardised statistic and the ratio is
    ``G``. For Gi the ratio and its moments equal the ``internals`` of R
    ``spdep::localG(..., return_internals=TRUE)``. For Gi* spdep's internals
    divide by ``sum_{j != i} y_j`` and use ``E = W*_i / (n - 1)``; this
    function follows Getis and Ord (1992), whose denominator includes
    ``y_i`` and whose mean is ``W*_i / n``; ``z`` equals the value
    ``localG`` returns (not the ``Z(Gi)`` column of its internals).

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np
    >>> coords = np.random.default_rng(0).random((40, 2))
    >>> w = sp.knn_weights(coords, k=4)
    >>> y = np.random.default_rng(5).random(40)
    >>> out = sp.getis_ord_local(y, w, star=True)
    >>> out["Gs"].shape
    (40,)

    See Also
    --------
    getis_ord_g : Global G statistic.
    moran_local : LISA, a cross-product local statistic.

    References
    ----------
    Getis, A. and Ord, J. K. (1992). The analysis of spatial association by
    use of distance statistics. *Geographical Analysis*, 24(3), 189-206.
    [@getis1992analysis]
    """
    y = np.asarray(y, dtype=float).ravel()
    n = y.size
    S = w.sparse.toarray().copy()
    if star:
        np.fill_diagonal(S, 1.0)
    Wi = S.sum(axis=1)
    S1i = (S**2).sum(axis=1)
    if star:
        # Gi*: observation i belongs to its own neighbourhood, so the
        # standardisation uses the whole-sample moments.
        mean_i = np.full(n, y.mean())
        var_i = np.full(n, np.var(y, ddof=0))
        denom_core = np.maximum((n * S1i - Wi**2) / (n - 1), 0.0)
        ysum = np.full(n, y.sum())
        EG = Wi / n
    else:
        # Gi: the numerator excludes i, so the moments must too (Ord &
        # Getis 1995, eq. 7). Until 1.27.0 both branches used the Gi*
        # moments above, which left the two halves of the statistic
        # disagreeing about what the neighbourhood is -- a relative error
        # of ~1.5 against spdep::localG.
        mean_i = (y.sum() - y) / (n - 1)
        var_i = np.maximum((np.sum(y**2) - y**2) / (n - 1) - mean_i**2, 0.0)
        denom_core = np.maximum(((n - 1) * S1i - Wi**2) / (n - 2), 0.0)
        ysum = y.sum() - y
        EG = Wi / (n - 1)
    lag = S @ y
    num = lag - Wi * mean_i
    denom = np.sqrt(var_i) * np.sqrt(denom_core)
    denom = np.where(denom == 0, np.nan, denom)
    Gi = num / denom
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(ysum != 0, lag / ysum, np.nan)
        VG = np.where(ysum != 0, var_i * denom_core / ysum**2, np.nan)
    return {"Gs": Gi, "z": Gi, "G": ratio, "EG": EG, "VG": VG}
