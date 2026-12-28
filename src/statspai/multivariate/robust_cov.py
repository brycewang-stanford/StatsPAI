"""Robust location and covariance: MCD, MVE, OGK, S, MM, M and
Stahel-Donoho estimators."""

from __future__ import annotations

import warnings
from typing import Any, Dict, Literal, Optional, Tuple

import numpy as np
import pandas as pd

from .._dict_result import DictResult
from ..exceptions import (
    AssumptionWarning,
    ConvergenceWarning,
    DataInsufficient,
    IdentificationFailure,
    MethodIncompatibility,
)
from . import _robust_rho as rf
from ._robust_scatter import (
    _CUT,
    _consistency,
    _d2,
    _mcd_raw,
    _mm_steps,
    _mve_raw,
    _ogk,
    _reweight,
    _s_estimate,
    _sde,
    _small_sample,
    _t_scatter,
    _tbiweight,
    coverage_size,
)

Method = Literal["mcd", "mve", "ogk", "s", "mm", "m", "t", "sde"]
_METHODS = ("mcd", "mve", "ogk", "s", "mm", "m", "t", "sde")


class RobustCovResult(DictResult):
    """Result of :func:`robust_cov`.

    ``center`` and ``cov`` are the estimates, ``cor`` the correlation matrix,
    ``distances`` the robust Mahalanobis distances of the rows, ``weights``
    the weight of each row, ``outliers`` a boolean Series (distance beyond
    ``cutoff``); ``raw_center`` / ``raw_cov`` precede the reweighting step
    where there is one.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> x = np.random.default_rng(0).normal(size=(80, 2))
    >>> x[:10] += 8
    >>> fit = sp.robust_cov(x)
    >>> int(fit.outliers[:10].sum())
    10
    """

    _title = "Robust location and covariance"

    def summary(self) -> str:
        """Method, centre, covariance and number of outlying rows."""
        lines = [self._title, "=" * 50]
        for key in ("method", "n", "p", "h", "n_outliers", "cutoff", "objective"):
            if key in self and self[key] is not None:
                val = self[key]
                lines.append(
                    f"{key:<26} {val if isinstance(val, (str, int)) else f'{val:.6g}'}"
                )
        lines += ["", "center:", self["center"].to_string()]
        lines += ["", "covariance:", self["cov"].to_string()]
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Corrections
# ---------------------------------------------------------------------------


def robust_cov(
    data: Any,
    method: Method = "mcd",
    *,
    coverage: float = 0.5,
    reweight: bool = True,
    small_sample: bool = True,
    breakdown: Optional[float] = None,
    efficiency: float = 0.95,
    efficiency_of: Literal["shape", "location"] = "shape",
    dof: float = 5.0,
    n_resample: int = 500,
    n_iter: int = 2,
    seed: Optional[int] = 0,
    consistency: Literal["nominal", "kept"] = "nominal",
) -> RobustCovResult:
    """Location and covariance matrix that outlying rows cannot spoil.

    Parameters
    ----------
    data : DataFrame or array
        One column per variable. Missing values raise.
    method : str, default "mcd"
        ``"mcd"``: minimum covariance determinant [@rousseeuw1999fast], the
        mean and covariance of the ``h`` most concentrated rows, then
        reweighted. ``"mve"``: minimum volume ellipsoid covering ``h`` rows
        [@rousseeuw1985multivariate], then reweighted. ``"ogk"``: the
        orthogonalised Gnanadesikan-Kettenring estimator
        [@maronna2002robust], built from pairwise scales, fast with many
        variables. ``"s"``: S-estimator with Tukey's biweight
        [@davies1987asymptotic]. ``"mm"``: M-steps from the S-estimate with a
        loss of higher efficiency [@tatsuoka2000uniqueness]. ``"m"``: Rocke's
        constrained M-estimator with the translated biweight
        [@rocke1996robustness], started from the MVE. ``"t"``: maximum
        likelihood for a multivariate t with ``dof`` degrees of freedom, a
        monotone M-estimator whose breakdown point is at most ``1 / (p +
        1)``. ``"sde"``: Stahel-Donoho, weighted mean and covariance with
        Huber-type weights of the largest outlyingness ``|z - median| / MAD``
        over projections [@maronna1995behavior].
    coverage : float, default 0.5
        Between 0.5 (highest breakdown point) and 1: the share of rows that
        ``"mcd"`` and ``"mve"`` fit, interpolated as in R ``h.alpha.n``.
    reweight : bool, default True
        Report the reweighted estimate of ``"mcd"``, ``"mve"`` and ``"ogk"``;
        ``False`` reports the raw one.
    small_sample : bool, default True
        Finite-sample corrections of the MCD [@pison2002small].
    breakdown : float, optional
        Breakdown point: default 0.5 for ``"s"`` and ``"mm"``, 0.45 for
        ``"m"`` (as in R ``CovMest``). ``"m"`` gives weight zero to 5% of
        normal data, which only some breakdown points allow (0.32 to 0.54
        for two variables, at least 0.47 for six); outside that range the
        nearest attainable one is used, as there.
    efficiency : float, default 0.95
        Efficiency of ``"mm"`` at the normal distribution.
    efficiency_of : {"shape", "location"}, default "shape"
        Whether that is the efficiency of the covariance shape or the
        location.
    dof : float, default 5
        Degrees of freedom of ``"t"``.
    n_resample : int, default 500
        Random starting subsets (``"mcd"``, ``"mve"``, ``"s"``, ``"mm"``,
        ``"m"``) or directions (``"sde"``). With at most 20000 possible
        subsets all are used, and the result does not depend on ``seed``
        (except for the S-estimator, which always draws).
    n_iter : int, default 2
        Orthogonalisation steps of ``"ogk"``.
    seed : int, optional
        Seed of the subset search.
    consistency : {"nominal", "kept"}, default "nominal"
        Factor that makes the reweighted covariance of ``"mcd"`` and
        ``"mve"`` consistent at the normal distribution: that of the 97.5%
        ellipsoid behind the weights, as in R ``robustbase::covMcd``, or
        that of the share of rows really kept, as in Stata ``robmv mcd``.

    Returns
    -------
    RobustCovResult
        ``center``, ``cov``, ``cor``, ``distances``, ``weights``,
        ``outliers`` (distance beyond the 97.5% point of the chi
        distribution), ``raw_center``, ``raw_cov``, ``objective`` (log
        determinant for the MCD, log volume for the MVE, scale for S and MM)
        and, for the MCD and the MVE, ``h`` and ``best_subset``.

    Notes
    -----
    The numbers are those of R ``robustbase::covMcd``, ``covOGK(sigmamu =
    scaleTau2)``, ``rrcov::CovSest``, ``CovMMest``, ``CovMest`` and
    ``MASS::cov.trob`` where both searches find the same optimum. The
    covariance matrices are consistent at the normal distribution, except that
    of ``"t"``, which is the scatter matrix of the t distribution: multiply by
    ``dof / (dof - 2)`` for the covariance under that model.

    The MVE search ends with the exact smallest ellipsoid around its ``h``
    rows, so its volume is at most that of the resampling algorithms in R,
    and the estimates can differ from theirs.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> rng = np.random.default_rng(1)
    >>> x = rng.normal(size=(100, 3))
    >>> x[:15] += 10
    >>> fit = sp.robust_cov(x, "mcd")
    >>> bool(np.abs(fit.center).max() < 0.6), int(fit.outliers[:15].sum())
    (True, 15)
    >>> bool(np.abs(x.mean(axis=0)).max() > 1)
    True

    References
    ----------
    [@rousseeuw1999fast], [@rousseeuw1985multivariate], [@maronna2002robust],
    [@davies1987asymptotic], [@tatsuoka2000uniqueness],
    [@rocke1996robustness], [@maronna1995behavior], [@pison2002small]
    """
    from scipy.stats import chi2

    from ..portfolio._inputs import return_matrix

    fn = "robust_cov"
    if method not in _METHODS:
        raise MethodIncompatibility(
            f"{fn}: method={method!r} is not supported.",
            recovery_hint="Use one of " + ", ".join(map(repr, _METHODS)) + ".",
        )
    if efficiency_of not in ("shape", "location"):
        raise MethodIncompatibility(
            f"{fn}: efficiency_of={efficiency_of!r} is not supported.",
            recovery_hint="Use 'shape' or 'location'.",
        )
    if consistency not in ("nominal", "kept"):
        raise MethodIncompatibility(
            f"{fn}: consistency={consistency!r} is not supported.",
            recovery_hint="Use 'nominal' (R robustbase) or 'kept' (Stata robmv).",
        )
    if not 0.5 <= float(coverage) <= 1.0:
        raise MethodIncompatibility(
            f"{fn}: coverage={coverage} must lie in [0.5, 1].",
            recovery_hint="0.75 is a common compromise.",
        )
    if breakdown is None:
        breakdown = 0.45 if method == "m" else 0.5
    if not 0.0 < float(breakdown) <= 0.5 or not 0.5 < float(efficiency) < 1.0:
        raise MethodIncompatibility(
            f"{fn}: breakdown must lie in (0, 0.5] and efficiency in (0.5, 1).",
            recovery_hint="The default of efficiency is 0.95.",
        )
    if not float(dof) > 0 or int(n_resample) < 1 or int(n_iter) < 1:
        raise MethodIncompatibility(
            f"{fn}: dof, n_resample and n_iter must be positive.",
            recovery_hint="The defaults are 5, 500 and 2.",
        )
    X, names, index = return_matrix(data, fn)
    n, p = X.shape
    if n < 2 * (p + 1):
        raise DataInsufficient(
            f"{fn}: {n} rows are too few for {p} variables.",
            recovery_hint="At least 2 (p + 1) rows are needed, 5 p or more are "
            "advisable.",
            diagnostics={"n": int(n), "p": int(p)},
        )
    shift, unit = np.median(X, axis=0), np.std(X, axis=0)
    flat = [names[j] for j in range(p) if not unit[j] > 0]
    if flat:
        raise IdentificationFailure(
            f"{fn}: column(s) {flat} are constant.",
            recovery_hint="Drop them.",
        )
    Z = (X - shift) / unit
    rng = np.random.default_rng(seed)
    extra: Dict[str, Any] = {}
    raw: Optional[Tuple[np.ndarray, np.ndarray]] = None
    conv = True
    w = np.ones(n)
    if method in ("mcd", "mve"):
        h = coverage_size(float(coverage), n, p)
        if method == "mcd":
            rows, obj, how = _mcd_raw(Z, h, int(n_resample), rng, fn)
            m = Z[rows].mean(axis=0)
            V = np.atleast_2d(np.cov(Z[rows], rowvar=False))
            ss = h < n and small_sample and p > 0
            V = V * _consistency(p, h / n)
            if ss:
                V = V * _small_sample("raw", p, n, float(coverage))
            fix = _small_sample("reweighted", p, n, float(coverage)) if ss else None
            obj = obj + 2.0 * float(np.log(unit).sum()) + p * np.log(h / (h - 1.0))
        else:
            m, V, obj, rows, how = _mve_raw(Z, h, int(n_resample), rng, fn)
            V = V / chi2.ppf(h / n, p) if h < n else V / chi2.ppf(1 - 1 / (2 * n), p)
            if small_sample:
                V = V * (1.0 + 15.0 / (n - p)) ** 2
            fix = None
            obj = obj + float(np.log(unit).sum())
        raw = (m, V)
        extra = {
            "h": int(h),
            "best_subset": rows.tolist(),
            "objective": float(obj),
            "search": how,
        }
        if reweight:
            m, V, w = _reweight(Z, m, V, fix, consistency == "kept")
        else:
            w = np.zeros(n)
            w[rows] = 1.0
    elif method == "ogk":
        m, V, dist2 = _ogk(Z, int(n_iter), fn)
        raw = (m, V)
        if reweight:
            # Maronna and Zamar: cut at the 90% point, scaled by the median
            cut = chi2.ppf(0.9, p) * np.median(dist2) / chi2.ppf(0.5, p)
            w = (dist2 < cut).astype(float)
            m = w @ Z / w.sum()
            D = Z - m
            V = (D * w[:, None]).T @ D / w.sum()
    elif method in ("s", "mm"):
        m, V, s, c, conv = _s_estimate(Z, float(breakdown), int(n_resample), rng, fn)
        extra = {"tuning_constant": c}
        w = rf.biweight_weight(np.sqrt(_d2(Z, m, V)) / s, c)
        if method == "mm":
            raw = (m, V * s * s)
            c1 = rf.biweight_mm_constant(p, float(efficiency), efficiency_of == "shape")
            if c1 <= c:
                raise MethodIncompatibility(
                    f"{fn}: the S-estimator already has an efficiency above "
                    f"{efficiency} with {p} variables.",
                    recovery_hint="Use method='s' or a higher efficiency.",
                )
            m, V, w, conv = _mm_steps(Z, m, V, s, c1)
            extra["mm_constant"] = c1
        V = V * s * s
        extra["objective"] = float(s * np.exp(np.log(unit).mean()))
    elif method == "m":
        h = coverage_size(0.5, n, p)
        m, V, _, _, _ = _mve_raw(Z, h, int(n_resample), rng, fn)
        m, V, w, conv = _tbiweight(Z, m, V, float(breakdown), 0.05)
    elif method == "t":
        m, V, w, conv = _t_scatter(Z, float(dof))
        extra = {"dof": float(dof)}
    else:
        m, V, w, out = _sde(Z, int(n_resample), rng, fn)
        extra = {"outlyingness": pd.Series(out, index=index, name="outlyingness")}
    if not conv:
        warnings.warn(
            f"{fn}: the iterations of method={method!r} did not converge.",
            ConvergenceWarning,
            stacklevel=2,
        )
    d = np.sqrt(_d2(Z, m, V))
    cutoff = float(np.sqrt(chi2.ppf(_CUT, p)))
    flagged = d > cutoff
    if flagged.mean() > 0.4:
        warnings.warn(
            f"{fn}: {flagged.mean():.0%} of the rows are outlying. The estimate "
            "describes the largest homogeneous group only.",
            AssumptionWarning,
            stacklevel=2,
        )
    cols = pd.Index(names)

    def back(a: np.ndarray, B: np.ndarray) -> Tuple[pd.Series, pd.DataFrame]:
        return (
            pd.Series(a * unit + shift, index=cols, name="center"),
            pd.DataFrame(B * np.outer(unit, unit), index=cols, columns=cols),
        )

    center, cov = back(m, V)
    sd = np.sqrt(np.diag(cov))
    res = {
        "center": center,
        "cov": cov,
        "cor": cov / np.outer(sd, sd),
        "distances": pd.Series(d, index=index, name="distance"),
        "weights": pd.Series(w, index=index, name="weight"),
        "outliers": pd.Series(flagged, index=index, name="outlier"),
        "n_outliers": int(flagged.sum()),
        "cutoff": cutoff,
        "method": method,
        "n": int(n),
        "p": int(p),
        "converged": bool(conv),
        **extra,
    }
    if raw is not None:
        res["raw_center"], res["raw_cov"] = back(*raw)
    return RobustCovResult(**res)


__all__ = ["robust_cov", "RobustCovResult"]
