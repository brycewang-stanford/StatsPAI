"""
General-purpose bootstrap inference framework.

Works with any StatsPAI estimator — pass a fitting function and get
bootstrap confidence intervals, standard errors, and p-values.

Supports:
- **Nonparametric bootstrap** (resample rows)
- **Pairs cluster bootstrap** (resample clusters)
- **Block bootstrap** (for time-series / panel data)
- **Percentile, BCa, and normal** confidence intervals

References
----------
Efron, B. and Tibshirani, R.J. (1993).
*An Introduction to the Bootstrap*. Chapman & Hall.

Cameron, A.C., Gelbach, J.B. and Miller, D.L. (2008).
"Bootstrap-Based Improvements for Inference with Clustered Errors."
*Review of Economics and Statistics*, 90(3), 414-427. [@cameron2008bootstrap]
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from .._deferred import stats as sp_stats
from .._result_serialize import ResultProtocolMixin
from ..exceptions import DataInsufficient, MethodIncompatibility
from .basic_tests import _check_alpha

if TYPE_CHECKING:  # pragma: no cover
    from ..core.results import EconometricResults


@dataclass
class BootstrapResult(ResultProtocolMixin):
    """Container for bootstrap inference results.

    Returned by :func:`bootstrap`. Holds the point estimate, the
    bootstrap standard error, the confidence interval, the two-sided
    p-value, and the full bootstrap distribution.

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np, pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> df = pd.DataFrame({"y": rng.normal(1.0, 1.0, 200),
    ...                    "x": rng.normal(0.0, 1.0, 200)})
    >>> res = sp.bootstrap(df, lambda d: d["y"].mean() - d["x"].mean(),
    ...                    n_boot=200, seed=0)
    >>> type(res).__name__
    'BootstrapResult'
    >>> res.n_boot
    200
    >>> res.ci_method
    'percentile'
    >>> bool(res.ci_lower < res.estimate < res.ci_upper)
    True
    >>> bool(np.isclose(res.bias, res.boot_distribution.mean() - res.estimate))
    True
    """

    _citation_keys = ("cameron2008bootstrap",)

    estimate: float
    se: float
    ci_lower: float
    ci_upper: float
    pvalue: float
    alpha: float
    n_boot: int
    boot_distribution: np.ndarray
    ci_method: str
    #: row positions of each replicate in ``boot_distribution`` (one row
    #: per replicate), kept with ``return_indices=True`` or ``indices=``
    indices: Optional[np.ndarray] = None

    @property
    def bias(self) -> float:
        """Bootstrap bias, ``mean(boot_distribution) - estimate`` (R ``boot``)."""
        return float(np.mean(self.boot_distribution) - self.estimate)

    def summary(self) -> str:
        lines = [
            "Bootstrap Inference",
            f"  Estimate:   {self.estimate:.6f}",
            f"  Bias:       {self.bias:.6f}",
            f"  Std. Error: {self.se:.6f}",
            f"  CI ({100 * (1 - self.alpha):g}%):    [{self.ci_lower:.6f}, "
            f"{self.ci_upper:.6f}]  ({self.ci_method})",
            f"  p-value:    {self.pvalue:.4f}",
            f"  Replications: {self.n_boot}",
        ]
        return "\n".join(lines)

    def __repr__(self) -> str:
        return self.summary()


def _too_few_replicates(n_valid: int, n_boot: int) -> str:
    """Why a bootstrap with fewer than 10 usable replicates is refused."""
    if n_valid == n_boot:
        return (
            f"bootstrap: {n_boot} replications were requested; at least 10 "
            "are needed for a standard error. Raise the number of "
            "replications (a few hundred is usual)."
        )
    return (
        f"Only {n_valid}/{n_boot} bootstrap replications succeeded; at least "
        "10 are needed. Check that your statistic function handles "
        "resampled data."
    )


def _estimate_and_se(value: Any) -> Tuple[float, float]:
    """Read ``(estimate, se)`` from what a studentized statistic returned."""
    try:
        est, se = value
        return float(est), float(se)
    except (TypeError, ValueError):
        raise MethodIncompatibility(
            "bootstrap(ci_method='studentized'): the statistic must return "
            "the pair (estimate, standard error); got "
            f"{type(value).__name__}.",
            recovery_hint="e.g. lambda d: (fit(d).params['x'], "
            "fit(d).std_errors['x'])",
        ) from None


#: R's quantile types under their numpy names
_QUANTILE_METHOD: Dict[int, Any] = {
    2: "averaged_inverted_cdf",
    6: "weibull",
    7: "linear",
}


def _limit(draws: np.ndarray, prob: float, quantile_type: int) -> float:
    """One quantile of the replicates."""
    rule = _QUANTILE_METHOD[quantile_type]
    return float(np.percentile(draws, 100 * prob, method=rule))


def bootstrap(
    data: pd.DataFrame,
    statistic: Callable[[pd.DataFrame], float],
    n_boot: int = 1000,
    cluster: Optional[str] = None,
    block: Optional[str] = None,
    ci_method: str = "percentile",
    alpha: float = 0.05,
    seed: Optional[int] = None,
    null_value: float = 0.0,
    idcluster: Optional[str] = None,
    indices: Optional[Any] = None,
    return_indices: bool = False,
    quantile_type: int = 7,
) -> Union[BootstrapResult, "EconometricResults"]:
    """
    General-purpose bootstrap inference.

    Parameters
    ----------
    data : pd.DataFrame
        Input data.
    statistic : callable
        A function of a (possibly resampled) DataFrame returning the
        statistic: a float, a vector (array / Series), or a fitted result
        with ``.params`` -- ``lambda d: sp.regress("y ~ x", data=d)`` is
        Stata's ``bootstrap _b: regress y x``. A vector statistic returns
        an ``EconometricResults`` with bootstrap standard errors, the
        bootstrap covariance (``vcov()``), z statistics and normal-based
        intervals as Stata reports them; percentile intervals, the bias and
        the replicates are in ``model_info``.
    n_boot : int, default 1000
        Number of bootstrap replications.
    cluster : str, optional
        Column name for cluster bootstrap (resample clusters, not rows).
    block : str, optional
        Column name for block bootstrap (resample blocks, preserve
        within-block ordering). Useful for panel/time-series data.
        With ``cluster=`` or ``block=`` the BCa acceleration is a
        delete-one-group jackknife, the unit that is resampled. A grouping
        column with missing ids or a single group is refused.
    ci_method : str, default 'percentile'
        CI method: ``'percentile'``, ``'bca'``, ``'normal'`` or
        ``'studentized'``. The studentized (bootstrap-t) interval needs a
        standard error from every resample, so ``statistic`` must then
        return the pair ``(estimate, se)``. With ``t* = (est* - est) /
        se*`` over the resamples, the interval is ``[est - q(1 - alpha/2)
        se, est - q(alpha/2) se]`` with ``q`` the quantiles of ``t*``
        and ``se`` the standard error on the original data. It is
        second-order accurate where the percentile interval is first-order
        (R ``rsample::int_t``, ``boot::boot.ci(type = "stud")``).
    alpha : float, default 0.05
        Significance level.
    seed : int, optional
        Random seed.
    null_value : float, default 0.0
        Value under H0 for p-value computation.
    idcluster : str, optional
        With ``cluster=``, the name of a new column holding a distinct id
        for every resampled cluster (Stata ``idcluster()``): a cluster drawn
        twice becomes two groups, which a fixed-effects statistic must see
        to stay the cluster bootstrap. Absorb or cluster on this column
        inside ``statistic``.
    indices : array-like of int, shape (B, n), optional
        The resamples to use instead of drawing them: row ``b`` lists the
        0-based row positions of ``data`` that make up replicate ``b``
        (R ``boot.array(..., indices = TRUE) - 1``; Stata ``bsample`` with
        saved draws). ``B`` replaces ``n_boot`` and ``seed`` is not used
        for the draws. Row resampling only (not with ``cluster=`` or
        ``block=``).
    return_indices : bool, default False
        Keep the row positions of every replicate: ``result.indices`` (a
        scalar statistic) or ``model_info['indices']`` (a vector one), one
        row per replicate in ``boot_distribution``, failed replicates
        excluded. Row resampling only.
    quantile_type : {7, 6, 2}, default 7
        Quantile of the replicates behind the percentile and studentized
        limits, in R's numbering. 7 interpolates linearly, as numpy and
        ``rsample::int_pctl`` / ``int_t`` do. 6 takes the order statistic
        ``(B + 1) * p`` that ``boot::boot.ci`` reports when it is an
        integer (999 replicates at 95%). 2 takes the order statistic, or the
        mean of two when the rank is an integer, as Stata ``bootstrap`` and
        ``bstat`` do. BCa limits use 2 when asked for it and 7 otherwise.

    Returns
    -------
    BootstrapResult
        With ``bias`` (``mean(boot_distribution) - estimate``, as R
        ``boot`` prints it). A vector statistic returns
        ``EconometricResults`` with ``bias`` (one value per statistic; also
        ``model_info['bias']``) and ``replicates``.

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np, pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> df = pd.DataFrame({"y": rng.normal(1.0, 1.0, 200),
    ...                    "x": rng.normal(0.0, 1.0, 200)})
    >>> boot = sp.bootstrap(df, lambda d: d["y"].mean() - d["x"].mean(),
    ...                     n_boot=500, seed=0)
    >>> type(boot).__name__
    'BootstrapResult'
    >>> boot.n_boot
    500
    >>> bool(boot.se > 0)
    True
    """
    rng = np.random.RandomState(seed)
    _check_alpha(alpha, "bootstrap")
    if (indices is not None or return_indices) and (
        cluster is not None or block is not None
    ):
        raise MethodIncompatibility(
            "bootstrap: indices= / return_indices= describe row resamples; "
            "with cluster= or block= the resampling unit is a group.",
            recovery_hint="Drop cluster= / block=, or drop indices= / "
            "return_indices=.",
        )
    if indices is not None:
        indices = _check_indices(indices, len(data))
        n_boot = int(indices.shape[0])
    if ci_method not in ("percentile", "normal", "bca", "studentized"):
        raise MethodIncompatibility(
            f"Unknown ci_method: {ci_method}. Use 'percentile', 'normal', "
            "'bca' or 'studentized'."
        )
    if quantile_type not in _QUANTILE_METHOD:
        raise MethodIncompatibility(
            f"bootstrap: quantile_type={quantile_type!r} is not 2, 6 or 7.",
            recovery_hint="7 is numpy's default, 6 the rule of boot::boot.ci, "
            "2 that of Stata bootstrap.",
        )
    if idcluster is not None and cluster is None:
        raise MethodIncompatibility("idcluster= requires cluster=.")
    for option, column in (("cluster", cluster), ("block", block)):
        if column is None or column not in data.columns:
            continue
        ids = data[column]
        n_missing = int(ids.isna().sum())
        if n_missing:
            raise MethodIncompatibility(
                f"bootstrap: {option}={column!r} is missing (NaN) on "
                f"{n_missing} row(s), which belong to no resampling unit.",
                recovery_hint="Drop those rows or fill in the ids before "
                "calling sp.bootstrap.",
                diagnostics={"n_missing": n_missing},
            )
        if option == "block" and cluster is not None:
            continue  # cluster= decides the resampling unit
        n_units = int(ids.nunique())
        if n_units < 2:
            # every resample of one unit is the data itself
            raise DataInsufficient(
                f"bootstrap: {option}={column!r} has {n_units} distinct "
                "value(s); resampling whole units needs at least two.",
                recovery_hint=f"Drop {option}= to resample rows, or use a "
                "grouping with several units.",
                diagnostics={"n_units": n_units},
            )

    # Original estimate
    base = data
    if idcluster is not None:
        base = data.assign(**{idcluster: pd.factorize(data[cluster])[0]})
    studentized = ci_method == "studentized"
    se_hat = float("nan")
    last_se = [float("nan")]
    if studentized:
        pair_statistic = statistic

        def statistic(frame: pd.DataFrame) -> float:  # type: ignore[misc]
            est, se_b = _estimate_and_se(pair_statistic(frame))
            last_se[0] = se_b
            return est

    theta_raw = statistic(base)
    se_hat = last_se[0]
    if studentized and not (np.isfinite(se_hat) and se_hat > 0):
        raise MethodIncompatibility(
            "bootstrap(ci_method='studentized'): the statistic returned "
            f"standard error {se_hat!r} on the original data.",
        )
    names, theta_vec = _as_statistic_vector(theta_raw)
    if names is not None:
        return _bootstrap_vector(
            data,
            statistic,
            names,
            theta_vec,
            n_boot=n_boot,
            cluster=cluster,
            block=block,
            idcluster=idcluster,
            alpha=alpha,
            rng=rng,
            seed=seed,
            indices=indices,
            return_indices=return_indices,
            quantile_type=quantile_type,
        )
    theta_hat = float(theta_vec)

    # Bootstrap distribution
    boot_stats = np.empty(n_boot)
    boot_se = np.full(n_boot, np.nan)
    rows = _cluster_rows(data, cluster) if cluster is not None else None
    keep_idx = return_indices or indices is not None
    drawn: Optional[np.ndarray] = (
        np.empty((n_boot, len(data)), dtype=np.int64) if keep_idx else None
    )
    for b in range(n_boot):
        idx = _row_draw(rng, len(data), b, indices, cluster, block)
        if drawn is not None and idx is not None:
            drawn[b] = idx
        boot_data = _resample(
            data,
            rng,
            cluster=cluster,
            block=block,
            idcluster=idcluster,
            rows=rows,
            idx=idx,
        )
        try:
            boot_stats[b] = _as_statistic_vector(statistic(boot_data))[1]
            boot_se[b] = last_se[0]
        except Exception:
            boot_stats[b] = np.nan

    # Remove failed replications -- counted and reported, not dropped
    # silently.
    if studentized:
        # a resample without a usable standard error has no t statistic
        boot_stats[~(np.isfinite(boot_se) & (boot_se > 0))] = np.nan
    n_failed = int(np.isnan(boot_stats).sum())
    if drawn is not None:
        drawn = drawn[~np.isnan(boot_stats)]
    boot_se = boot_se[~np.isnan(boot_stats)]
    boot_stats = boot_stats[~np.isnan(boot_stats)]
    n_valid = len(boot_stats)
    if n_failed:
        warnings.warn(
            f"bootstrap: {n_failed}/{n_boot} replications failed or returned "
            "NaN and were excluded (Stata reports these as 'x').",
            RuntimeWarning,
            stacklevel=2,
        )

    if n_valid < 10:
        raise RuntimeError(_too_few_replicates(n_valid, n_boot))

    # Standard error
    se = float(np.std(boot_stats, ddof=1))

    # Confidence interval
    if ci_method == "percentile":
        ci_lower = _limit(boot_stats, alpha / 2, quantile_type)
        ci_upper = _limit(boot_stats, 1 - alpha / 2, quantile_type)
    elif ci_method == "normal":
        z = sp_stats.norm.ppf(1 - alpha / 2)
        ci_lower = theta_hat - z * se
        ci_upper = theta_hat + z * se
    elif ci_method == "bca":
        ci_lower, ci_upper = _bca_ci(
            theta_hat,
            boot_stats,
            data,
            statistic,
            alpha,
            rng,
            cluster,
            block,
            2 if quantile_type == 2 else 7,
        )
    elif studentized:
        t_star = (boot_stats - theta_hat) / boot_se
        q_lo = _limit(t_star, alpha / 2, quantile_type)
        q_hi = _limit(t_star, 1 - alpha / 2, quantile_type)
        ci_lower = float(theta_hat - q_hi * se_hat)
        ci_upper = float(theta_hat - q_lo * se_hat)
    else:  # pragma: no cover - ci_method is validated on entry
        raise MethodIncompatibility(f"Unknown ci_method: {ci_method}.")

    # Two-sided p-value (fraction of boot dist more extreme than null)
    centered = boot_stats - theta_hat  # center at estimate
    pvalue = float(np.mean(np.abs(centered) >= abs(theta_hat - null_value)))
    pvalue = max(pvalue, 1 / (n_valid + 1))  # minimum p-value

    _result = BootstrapResult(
        estimate=theta_hat,
        se=se,
        ci_lower=ci_lower,
        ci_upper=ci_upper,
        pvalue=pvalue,
        alpha=alpha,
        n_boot=n_valid,
        boot_distribution=boot_stats,
        ci_method=ci_method,
        indices=drawn,
    )
    try:
        from ..output._lineage import attach_provenance as _attach_prov

        _attach_prov(
            _result,
            function="sp.bootstrap",
            params={
                "statistic": getattr(statistic, "__name__", "anonymous"),
                "n_boot": n_boot,
                "cluster": cluster,
                "block": block,
                "ci_method": ci_method,
                "alpha": alpha,
                "seed": seed,
                "null_value": null_value,
            },
            data=data,
            overwrite=False,
        )
    except Exception:  # pragma: no cover
        pass
    return _result


# ====================================================================== #
#  Resampling strategies
# ====================================================================== #


def _resample(
    data: pd.DataFrame,
    rng: np.random.RandomState,
    cluster: Optional[str] = None,
    block: Optional[str] = None,
    idcluster: Optional[str] = None,
    rows: Optional[dict] = None,
    idx: Optional[np.ndarray] = None,
) -> pd.DataFrame:
    """Resample data according to the specified strategy.

    ``rows`` (``_cluster_rows``) can be passed to avoid regrouping on every
    replication; ``idx`` gives the rows of a row resample already drawn.
    """
    n = len(data)

    if cluster is not None:
        # Cluster bootstrap: resample clusters, keep all rows within
        clusters = data[cluster].unique()
        boot_clusters = rng.choice(clusters, size=len(clusters), replace=True)
        if rows is None:
            rows = _cluster_rows(data, cluster)
        idx = np.concatenate([rows[c] for c in boot_clusters])
        out = data.iloc[idx].reset_index(drop=True)
        if idcluster is not None:
            # Stata idcluster(): each draw is its own cluster.
            out[idcluster] = np.repeat(
                np.arange(len(boot_clusters)), [len(rows[c]) for c in boot_clusters]
            )
        return out

    elif block is not None:
        # Block bootstrap: resample blocks (e.g., time periods)
        blocks = data[block].unique()
        boot_blocks = rng.choice(blocks, size=len(blocks), replace=True)
        frames = [data[data[block] == b] for b in boot_blocks]
        return pd.concat(frames, ignore_index=True)

    else:
        # Nonparametric: resample rows
        if idx is None:
            idx = rng.choice(n, size=n, replace=True)
        return data.iloc[idx].reset_index(drop=True)


def _row_draw(
    rng: np.random.RandomState,
    n: int,
    b: int,
    indices: Optional[np.ndarray],
    cluster: Optional[str],
    block: Optional[str],
) -> Optional[np.ndarray]:
    """Rows of replicate ``b`` of a row bootstrap (``None`` for groups).

    The draw is the one ``_resample`` makes, from the same stream, so a
    seeded call gives the same replicates whether or not they are kept.
    """
    if cluster is not None or block is not None:
        return None
    if indices is not None:
        row: np.ndarray = indices[b]
        return row
    return rng.choice(n, size=n, replace=True)


def _check_indices(indices: Any, n: int) -> np.ndarray:
    """Validate a user ``indices=`` matrix of 0-based row positions."""
    try:
        arr = np.asarray(indices)
    except (TypeError, ValueError) as exc:  # pragma: no cover - ragged input
        raise MethodIncompatibility(
            "bootstrap: indices= must be a (B, n) array of row positions."
        ) from exc
    if arr.ndim != 2 or arr.shape[1] != n:
        raise MethodIncompatibility(
            f"bootstrap: indices= must have one row per replicate and {n} "
            f"columns (the rows of data); got shape {arr.shape}.",
            recovery_hint="Pass a (B, n) array; R's boot.array(b, indices = "
            "TRUE) - 1 has this layout.",
            diagnostics={"shape": list(arr.shape), "n": n},
        )
    if arr.size and not np.issubdtype(arr.dtype, np.integer):
        as_float = arr.astype(float)
        if not np.all(np.isfinite(as_float)) or not np.array_equal(
            as_float, np.round(as_float)
        ):
            raise MethodIncompatibility(
                "bootstrap: indices= must hold whole-number row positions.",
            )
    arr = arr.astype(np.int64)
    if arr.size and (arr.min() < 0 or arr.max() >= n):
        raise MethodIncompatibility(
            f"bootstrap: indices= are 0-based row positions in [0, {n - 1}]; "
            f"got values from {int(arr.min())} to {int(arr.max())}.",
            recovery_hint="Subtract 1 from R's 1-based boot.array indices.",
        )
    return arr


def _cluster_rows(data: pd.DataFrame, cluster: str) -> dict:
    """Row positions of each cluster, in data order."""
    return {
        c: np.asarray(ix) for c, ix in data.groupby(cluster, sort=False).indices.items()
    }


def _as_statistic_vector(value: Any) -> Tuple[Optional[List[str]], Any]:
    """``(names, values)`` for a vector statistic, ``(None, float)`` for a scalar."""
    if hasattr(value, "params") and isinstance(getattr(value, "params"), pd.Series):
        p = value.params
        return [str(k) for k in p.index], p.to_numpy(dtype=float)
    if isinstance(value, pd.Series):
        return [str(k) for k in value.index], value.to_numpy(dtype=float)
    arr = np.asarray(value, dtype=float)
    if arr.ndim == 0 or arr.size == 1:
        return None, float(arr.reshape(-1)[0])
    return [f"_b{j}" for j in range(arr.size)], arr.reshape(-1)


def _bootstrap_vector(
    data: pd.DataFrame,
    statistic: Callable,
    names: List[str],
    theta: np.ndarray,
    *,
    n_boot: int,
    cluster: Optional[str],
    block: Optional[str],
    idcluster: Optional[str],
    alpha: float,
    rng: np.random.RandomState,
    seed: Optional[int],
    indices: Optional[np.ndarray] = None,
    return_indices: bool = False,
    quantile_type: int = 7,
) -> "EconometricResults":
    """Stata ``bootstrap _b``: SEs and covariance from the replicates."""
    from ._replicate_results import ReplicateResults

    rule = _QUANTILE_METHOD[quantile_type]
    p = len(names)
    draws: np.ndarray = np.full((n_boot, p), np.nan)
    rows = _cluster_rows(data, cluster) if cluster is not None else None
    keep_idx = return_indices or indices is not None
    drawn: Optional[np.ndarray] = (
        np.empty((n_boot, len(data)), dtype=np.int64) if keep_idx else None
    )
    for b in range(n_boot):
        idx = _row_draw(rng, len(data), b, indices, cluster, block)
        if drawn is not None and idx is not None:
            drawn[b] = idx
        boot_data = _resample(
            data,
            rng,
            cluster=cluster,
            block=block,
            idcluster=idcluster,
            rows=rows,
            idx=idx,
        )
        try:
            got_names, got = _as_statistic_vector(statistic(boot_data))
        except Exception:
            continue
        if got_names is None:
            continue
        if got_names != names:
            # A replicate that drops or adds a term (collinearity in the
            # resample) is aligned by name; missing terms stay NaN.
            got = pd.Series(got, index=got_names).reindex(names).to_numpy()
        draws[b] = got
    ok = np.all(np.isfinite(draws), axis=1)
    n_failed = int((~ok).sum())
    if n_failed:
        warnings.warn(
            f"bootstrap: {n_failed}/{n_boot} replications failed or had a "
            "missing coefficient and were excluded (Stata reports these as "
            "'x').",
            RuntimeWarning,
            stacklevel=3,
        )
    draws = draws[ok]
    if drawn is not None:
        drawn = drawn[ok]
    if len(draws) < 10:
        raise DataInsufficient(_too_few_replicates(len(draws), n_boot))
    V = np.cov(draws, rowvar=False, ddof=1).reshape(p, p)
    se = np.sqrt(np.diag(V))
    pct = pd.DataFrame(
        {
            "ci_lower": np.percentile(draws, 100 * alpha / 2, axis=0, method=rule),
            "ci_upper": np.percentile(
                draws, 100 * (1 - alpha / 2), axis=0, method=rule
            ),
        },
        index=names,
    )
    res = ReplicateResults(
        params=pd.Series(theta, index=names),
        std_errors=pd.Series(se, index=names),
        model_info={
            "model_type": "Bootstrap",
            "method": "bootstrap"
            + (f", cluster({cluster})" if cluster else "")
            + (f", block({block})" if block else ""),
            "n_boot": int(len(draws)),
            "n_failed": n_failed,
            "cluster": cluster,
            "idcluster": idcluster,
            "seed": seed,
            "bias": pd.Series(draws.mean(axis=0) - theta, index=names),
            "percentile_ci": pct,
            "boot_distribution": pd.DataFrame(draws, columns=names),
            "alpha": alpha,
            **({"indices": drawn} if drawn is not None else {}),
        },
        data_info={
            "nobs": int(len(data)),
            "var_cov": V,
            "var_names": list(names),
            "inference": "z",
        },
        diagnostics={},
    )
    res.alpha = alpha
    res._compute_statistics()
    return res


# ====================================================================== #
#  BCa confidence interval
# ====================================================================== #


def _bca_ci(
    theta_hat: float,
    boot_stats: np.ndarray,
    data: pd.DataFrame,
    statistic: Callable,
    alpha: float,
    rng: np.random.RandomState,
    cluster: Optional[str],
    block: Optional[str],
    quantile_type: int = 7,
) -> tuple:
    """Bias-corrected and accelerated (BCa) confidence interval."""
    # Bias correction factor z0
    prop_less = np.mean(boot_stats < theta_hat)
    z0 = sp_stats.norm.ppf(max(min(prop_less, 0.999), 0.001))

    # Acceleration factor a (jackknife).
    #
    # The jackknife leave-one-out unit must match the *resampling* unit of
    # the bootstrap that produced ``boot_stats``: with ``cluster=`` (or
    # ``block=``) the bootstrap resamples whole groups, so the jackknife
    # deletes whole groups, not individual rows — otherwise ``a`` is
    # estimated on a different design than the interval it corrects.
    _JACK_CAP = 200
    group = cluster if cluster is not None else block
    if group is not None and group in data.columns:
        units = list(pd.unique(data[group]))

        def _delete(u: object) -> pd.DataFrame:
            return data[data[group] != u].reset_index(drop=True)

    else:
        units = list(range(len(data)))
        positions = np.arange(len(data))

        def _delete(u: object) -> pd.DataFrame:
            # by position: index labels need not be unique
            return data.iloc[positions != u].reset_index(drop=True)

    # Cap the jackknife for cost. Sample the units *at random* rather than
    # taking the first K, whose statistic is systematically biased when the
    # data are ordered (by group, time, …); warn that ``a`` is approximate.
    n_units = len(units)
    unit_name = (
        "clusters"
        if cluster is not None
        else "blocks" if group is not None else "observations"
    )
    if n_units > _JACK_CAP:
        pick = rng.choice(n_units, size=_JACK_CAP, replace=False)
        units = [units[int(k)] for k in pick]
        warnings.warn(
            f"bootstrap: BCa acceleration is estimated from a random "
            f"{_JACK_CAP}-unit jackknife subsample of {n_units} "
            f"{unit_name} "
            "(exact jackknife capped for cost); the interval endpoints are "
            "approximate.",
            RuntimeWarning,
            stacklevel=2,
        )

    jack_vals: List[float] = []
    n_failed = 0
    for u in units:
        try:
            jack_vals.append(float(statistic(_delete(u))))
        except Exception:
            # Do NOT impute theta_hat: a zeroed deviation biases the
            # acceleration toward 0 (BCa silently degrades to BC). Drop the
            # point and surface the loss instead.
            n_failed += 1
    if n_failed:
        warnings.warn(
            f"bootstrap: {n_failed}/{len(units)} BCa jackknife replicate(s) "
            "failed and were dropped from the acceleration estimate.",
            RuntimeWarning,
            stacklevel=2,
        )

    jack_stats = np.asarray(jack_vals, dtype=float)
    if jack_stats.size < 2:
        # Too few usable jackknife points to estimate acceleration.
        a = 0.0
    else:
        jack_mean = np.mean(jack_stats)
        diff = jack_mean - jack_stats
        denom = np.sum(diff**2)
        a = float(np.sum(diff**3) / (6 * denom**1.5)) if denom > 0 else 0.0

    # Adjusted quantiles
    z_alpha = sp_stats.norm.ppf(alpha / 2)
    z_1alpha = sp_stats.norm.ppf(1 - alpha / 2)

    a1 = sp_stats.norm.cdf(z0 + (z0 + z_alpha) / (1 - a * (z0 + z_alpha)))
    a2 = sp_stats.norm.cdf(z0 + (z0 + z_1alpha) / (1 - a * (z0 + z_1alpha)))

    ci_lower = _limit(boot_stats, float(np.clip(a1, 0.001, 0.999)), quantile_type)
    ci_upper = _limit(boot_stats, float(np.clip(a2, 0.001, 0.999)), quantile_type)

    return ci_lower, ci_upper
