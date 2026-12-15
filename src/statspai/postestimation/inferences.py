"""Bootstrap, simulation and conformal inference for marginal effects.

``sp.inferences`` takes a table of ``sp.predictions`` / ``comparisons`` /
``slopes`` / ``hypotheses`` and replaces its delta-method inference: the
role of R ``marginaleffects::inferences`` (GPL-3, a black-box reference).
"""

from __future__ import annotations

import warnings
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from ..exceptions import (
    ConvergenceFailure,
    MethodIncompatibility,
    StatsPAIWarning,
    warn,
)
from ._covariance import AttrArray
from ._hypotheses_core import _row_positions, equivalence_columns
from ._me_model import inference_columns
from ._me_recipe import Recipe, get_recipe
from ._resampling import (
    INTERVALS,
    Replicates,
    acceleration_from_counts,
    acceleration_from_jackknife,
    check_interval_kind,
    cluster_members,
    interval,
    replicate,
)

__all__ = ["inferences"]

_FN = "inferences"
_METHODS = {
    "simulation": "simulation",
    "bootstrap": "bootstrap",
    "boot": "bootstrap",
    "conformal_split": "conformal_split",
    "conformal_cv+": "conformal_cv+",
    "conformal_cv_plus": "conformal_cv+",
}
_INFERENCE = (
    "std_error",
    "statistic",
    "p_value",
    "conf_low",
    "conf_high",
    "statistic_noninf",
    "statistic_nonsup",
    "p_value_noninf",
    "p_value_nonsup",
    "p_value_equiv",
)
_MAX_CELLS = 50_000_000


def inferences(
    x: pd.DataFrame,
    method: str,
    *,
    R: int = 1000,
    conf_type: Optional[str] = None,
    conf_level: Optional[float] = None,
    seed: Optional[int] = None,
    cluster: Optional[str] = None,
    estimator: Optional[Callable[[pd.DataFrame], Any]] = None,
    data_train: Optional[pd.DataFrame] = None,
    data_calib: Optional[pd.DataFrame] = None,
    y: Optional[str] = None,
    conformal_score: Optional[str] = None,
    folds: int = 10,
) -> pd.DataFrame:
    """Bootstrap, simulation or conformal inference for a marginal-effects table.

    Replaces the delta-method standard errors and intervals of a table from
    :func:`predictions`, :func:`comparisons`, :func:`slopes` (and their
    ``avg_`` versions) or :func:`hypotheses`, or gives standard errors to
    the estimates of a machine-learning model, which have none. The
    counterpart of R ``marginaleffects::inferences``.

    Parameters
    ----------
    x : DataFrame
        The table, with the hypotheses already in it
        (``sp.avg_comparisons(fit, hypothesis=...)``); a subset of its rows
        is fine.
    method : {'bootstrap', 'simulation', 'conformal_split', 'conformal_cv+'}
        ``'bootstrap'`` resamples rows (or clusters), fits the model again
        and recomputes the table. ``'simulation'`` draws coefficients from
        their estimated normal distribution and recomputes the table at
        each draw [@krinsky1986approximating]: no refit, and the interval
        follows the skewness of a non-linear function.
        ``'conformal_split'`` and ``'conformal_cv+'`` turn
        :func:`predictions` into prediction intervals, or sets of classes,
        that cover a new outcome with a guaranteed probability
        [@lei2018distribution], [@barber2021predictive].
    R : int, default 1000
        Number of resamples or draws.
    conf_type : {'perc', 'norm', 'basic', 'bca'}, optional
        Interval from the draws. Default ``'perc'``, their quantiles.
        ``'norm'`` is the estimate -/+ z times the sd of the draws, for the
        bootstrap after subtracting the estimated bias. ``'basic'`` reflects
        the quantiles about the estimate and ``'bca'`` corrects them for
        bias and skewness; both need the bootstrap. The formulas are those
        of R ``boot::boot.ci`` [@davison1997bootstrap].
    conf_level : float, optional
        Default: that of the table. For the conformal methods the target
        coverage.
    seed : int, optional
        Seed of the draws, the resamples and the assignment to folds.
    cluster : str, optional
        Column of the estimation data whose groups are resampled whole.
        Default: the cluster variable of the fit, when it had one.
    estimator : callable, optional
        A function of a DataFrame that returns the fitted model, for a model
        StatsPAI cannot fit again by itself or an analysis of several steps
        (``lambda d: sp.logit('y ~ x', data=d)``).
    data_train : DataFrame, optional
        The rows the model was fitted on. Needed for a machine-learning
        model, and when the DataFrame of the fit no longer exists.
    data_calib : DataFrame, optional
        Calibration rows with the outcome, not used in the fit
        (``'conformal_split'``).
    y : str, optional
        Outcome column; needed for a machine-learning model only.
    conformal_score : {'residual_abs', 'softmax'}, optional
        ``'residual_abs'``, the absolute residual, gives intervals;
        ``'softmax'``, one minus the probability of the observed class,
        sets of classes. Default by the type of the outcome.
    folds : int, default 10
        Folds of ``'conformal_cv+'``; the model is fitted once per fold.

    Returns
    -------
    DataFrame
        The table with new ``std_error`` (the sd of the draws), ``statistic``
        and ``p_value`` (normal) and ``conf_low`` / ``conf_high``; the draws
        are in ``.attrs['draws']`` (one column per row of the table).
        A conformal method returns ``pred_low`` / ``pred_high``, or
        ``pred_set`` (a tuple of classes per row), and no standard errors.

    Notes
    -----
    An average over the estimation sample (no ``newdata=``) is recomputed on
    each resample's own rows, so the bootstrap counts the sampling of the
    covariates, which the delta method and the simulation hold fixed; with
    ``newdata=`` the rows stay as given in every replicate.

    A resample on which the model cannot be fitted is left out; the number
    is in ``.attrs['failed']`` with a warning, and more than half is an
    error. Simulation is not available after models whose predictions are
    not a function of one linear index (``sp.mlogit``, ``sp.ologit`` ...);
    the bootstrap is.

    The conformal guarantee needs calibration rows exchangeable with the new
    ones. It is ``conf_level`` for the split and about ``2 conf_level - 1``
    for CV+, whose coverage is close to ``conf_level`` in practice.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> d = pd.DataFrame({"x": rng.normal(size=300), "d": rng.integers(0, 2, 300)})
    >>> d["y"] = rng.poisson(np.exp(0.2 + 0.5 * d.d + 0.3 * d.x))
    >>> fit = sp.poisson("y ~ d + x", data=d)
    >>> rr = sp.avg_comparisons(fit, "d", comparison="ratio")
    >>> sim = sp.inferences(rr, "simulation", R=500, seed=1)
    >>> bool(sim.conf_low.iloc[0] > 1)
    True
    >>> new = pd.DataFrame({"x": [0.0, 1.0], "d": [0, 1]})
    >>> p = sp.predictions(sp.regress("y ~ d + x", data=d.head(150)), newdata=new)
    >>> out = sp.inferences(p, "conformal_split", data_calib=d.tail(150))
    >>> bool((out.pred_low < out.pred_high).all())
    True

    References
    ----------
    [@krinsky1986approximating], [@davison1997bootstrap],
    [@lei2018distribution], [@barber2021predictive],
    [@arelbundock2024marginaleffects]
    """
    key = _METHODS.get(str(method).lower())
    if key is None:
        raise MethodIncompatibility(
            f"{_FN}: method must be one of {sorted(set(_METHODS.values()))}; got "
            f"{method!r}.",
            recovery_hint="sp.inferences(table, method='bootstrap').",
        )
    recipe = get_recipe(x, _FN)
    level = _level(x, conf_level)
    if key.startswith("conformal"):
        from ._me_conformal import conformal_table

        return conformal_table(
            x,
            recipe,
            key,
            level,
            data_train=data_train,
            data_calib=data_calib,
            outcome=y,
            score=conformal_score,
            folds=folds,
            estimator=estimator,
            seed=seed,
        )
    given = {
        "data_calib": data_calib is not None,
        "conformal_score": conformal_score is not None,
    }
    if key == "simulation":
        given.update(cluster=cluster is not None, estimator=estimator is not None)
    unused = [k for k, v in given.items() if v]
    if unused:
        raise MethodIncompatibility(
            f"{_FN}: {unused} have no use with method={key!r}.",
            recovery_hint="Drop them.",
        )
    if isinstance(R, bool) or int(R) != R or R < 2:
        raise MethodIncompatibility(
            f"{_FN}: R must be a whole number of at least 2; got {R!r}.",
            recovery_hint="R=1000 is usual.",
        )
    R = int(R)
    rows = _row_positions(x)
    kept = np.arange(len(x)) if rows is None else np.asarray(rows)
    estimate = x["estimate"].to_numpy(dtype=float)
    if R * max(len(estimate), 1) > _MAX_CELLS:
        raise MethodIncompatibility(
            f"{_FN}: {R} draws of {len(estimate)} estimates do not fit in memory.",
            recovery_hint="Average first (sp.avg_comparisons, by=), or pass "
            "fewer rows in newdata=.",
        )
    rng = np.random.default_rng(seed)
    if key == "simulation":
        kind = check_interval_kind(conf_type or "perc", ("perc", "norm"), _FN)
        draws = _simulate(recipe, R, rng)[:, kept]
        extra: Dict[str, Any] = {}
        accelerate = None
    else:
        kind = check_interval_kind(conf_type or "perc", INTERVALS, _FN)
        draws, accelerate, extra = _bootstrap(
            x, recipe, kept, R, rng, cluster, estimator, data_train, y, kind
        )
    return _tabulate(x, estimate, draws, key, kind, level, accelerate, extra)


def _level(x: pd.DataFrame, conf_level: Optional[float]) -> float:
    level = x.attrs.get("conf_level", 0.95) if conf_level is None else conf_level
    if not 0.0 < float(level) < 1.0:
        raise MethodIncompatibility(
            f"{_FN}: conf_level must be between 0 and 1; got {level!r}.",
            recovery_hint="conf_level=0.95.",
        )
    return float(level)


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------


def _simulate(recipe: Recipe, R: int, rng: np.random.Generator) -> np.ndarray:
    if recipe.steps is None:
        raise MethodIncompatibility(
            f"{_FN}: method='simulation' is not available after "
            f"{type(recipe.result).__name__}: its predictions are not computed "
            "from one linear index.",
            recovery_hint="Use method='bootstrap'.",
        )
    if recipe.beta is None or recipe.V is None or recipe.beta.size == 0:
        raise MethodIncompatibility(
            f"{_FN}: a machine-learning model has no coefficients to draw.",
            recovery_hint="Use method='bootstrap' with data_train= and y=.",
        )
    if not recipe.coefficients_only:
        raise MethodIncompatibility(
            f"{_FN}: this quantity depends on absorbed fixed effects, whose "
            "sampling distribution is not in the coefficient covariance.",
            recovery_hint="Use method='bootstrap', or put the effects in the "
            "formula as C() terms.",
        )
    beta, V = recipe.beta, np.asarray(recipe.V, dtype=float)
    # a symmetric root also serves a covariance with zero rows (a
    # coefficient omitted for collinearity)
    values, vectors = np.linalg.eigh((V + V.T) / 2)
    if not np.isfinite(values).all() or values.min() < -1e-8 * max(values.max(), 0.0):
        raise MethodIncompatibility(
            f"{_FN}: the coefficient covariance is not positive semidefinite; "
            "there is no normal distribution to draw from.",
            recovery_hint="Use method='bootstrap', or another vce= in the fit.",
            diagnostics={"min_eigenvalue": float(values.min())},
        )
    root = vectors * np.sqrt(np.maximum(values, 0.0))
    normals = rng.standard_normal((R, beta.size))
    return np.vstack([recipe.at_coefficients(beta + root @ z) for z in normals])


# ---------------------------------------------------------------------------
# Bootstrap
# ---------------------------------------------------------------------------


def _mixed_group(result: Any) -> Optional[str]:
    """The (outermost) grouping column of a mixed model."""
    for attribute in ("_group_cols", "_group_col"):
        column = getattr(result, attribute, None)
        if isinstance(column, (list, tuple)) and column:
            column = column[0]
        if isinstance(column, str):
            return column
    return None


def _clusters(
    recipe: Recipe, frame: pd.DataFrame, cluster: Optional[str]
) -> Tuple[Optional[str], Optional[List[np.ndarray]]]:
    """The clusters to resample: those asked for, or those of the fit."""
    if cluster is None:
        cluster = _mixed_group(recipe.result)
    if cluster is None:
        info = getattr(recipe.result, "model_info", None) or {}
        if isinstance(info, dict):
            cluster = info.get("cluster") or info.get("clustervar")
        if isinstance(cluster, (list, tuple)) and len(cluster) == 1:
            cluster = cluster[0]
        if cluster is None:
            return None, None
        if not isinstance(cluster, str) or cluster not in frame.columns:
            raise MethodIncompatibility(
                f"{_FN}: the standard errors of the fit are clustered on "
                f"{cluster!r}, which cannot be resampled from its data.",
                recovery_hint="Pass cluster='<one column of the data>'.",
            )
    if cluster not in frame.columns:
        raise MethodIncompatibility(
            f"{_FN}: cluster column {cluster!r} is not in the estimation data.",
            recovery_hint=f"Columns: {[str(c) for c in frame.columns][:20]}.",
        )
    codes, levels = pd.factorize(frame[cluster])
    if (codes < 0).any():
        raise MethodIncompatibility(
            f"{_FN}: cluster column {cluster!r} has missing values.",
            recovery_hint="Fill or drop them before the fit.",
        )
    if len(levels) < 2:
        raise MethodIncompatibility(
            f"{_FN}: cluster column {cluster!r} has one group; there is nothing "
            "to resample.",
            recovery_hint="Choose a variable with more groups.",
        )
    return cluster, cluster_members(np.asarray(codes))


def _evaluation_rows(recipe: Recipe) -> Optional[pd.DataFrame]:
    """The rows to evaluate a replicate on, None for its own sample."""
    wts = recipe.settings.get("wts")
    if recipe.newdata is not None:
        return recipe.newdata
    if not recipe.base_unit_level:
        if wts is not None and not isinstance(wts, (bool, str)):
            raise MethodIncompatibility(
                f"{_FN}: wts= was an array, which does not follow the rows when "
                "they are resampled.",
                recovery_hint="Put the weights in a column of the data and pass "
                "its name.",
            )
        return None
    if recipe.rows is not None:
        return recipe.rows
    from ._me_model import _fitted_frame

    return _fitted_frame(recipe.result)


def _bootstrap(
    x: pd.DataFrame,
    recipe: Recipe,
    kept: np.ndarray,
    R: int,
    rng: np.random.Generator,
    cluster: Optional[str],
    estimator: Any,
    data_train: Optional[pd.DataFrame],
    outcome: Optional[str],
    kind: str,
) -> Tuple[np.ndarray, Optional[Callable[[np.ndarray], np.ndarray]], Dict[str, Any]]:
    from ._refit import Refitter

    refit = Refitter(recipe, estimator, data_train, outcome, _FN)
    cluster, members = _clusters(recipe, refit.frame, cluster)
    newdata = _evaluation_rows(recipe)
    size = len(refit.frame)
    # a group of a mixed model drawn twice is two groups
    relabel = cluster if cluster == _mixed_group(recipe.result) else None

    def estimate(rows: np.ndarray, draw: np.ndarray) -> np.ndarray:
        frame = refit.frame.iloc[rows].reset_index(drop=True)
        if relabel is not None:
            frame[relabel] = draw
        return np.asarray(recipe.from_fit(refit(frame), newdata)[kept])

    # first on the original rows: whatever is wrong with the call itself
    # surfaces here, not as R failed replicates
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        again = recipe.from_fit(refit(refit.frame), newdata)[kept]
    refit.check(again, x["estimate"].to_numpy(dtype=float))
    out = replicate(estimate, size, members, R, len(kept), rng, kind == "bca")
    _report(out, R)
    units = size if members is None else len(members)

    def accelerate(valid: np.ndarray) -> np.ndarray:
        if valid.sum() > units + 1:
            return acceleration_from_counts(out.draws[valid], out.counts[valid])
        left_out = []
        for u in range(units):
            gone = np.array([u]) if members is None else members[u]
            rows = np.delete(np.arange(size), gone)
            left_out.append(estimate(rows, rows))
        return acceleration_from_jackknife(np.vstack(left_out))

    extra = {
        "failed": out.failed,
        "cluster": cluster,
        "n_resampled": units,
        "replicate_warnings": dict(out.warnings),
    }
    return out.draws, accelerate if kind == "bca" else None, extra


def _report(out: Replicates, R: int) -> None:
    if out.failed == 0:
        return
    top = max(out.errors, key=lambda k: out.errors[k])
    if out.failed > R / 2:
        raise ConvergenceFailure(
            f"{_FN}: the model could not be fitted on {out.failed} of {R} "
            f"resamples (most often {top}).",
            recovery_hint="A rare factor level or an event that few rows have is "
            "missing from many resamples; merge levels, or use "
            "method='simulation'.",
            diagnostics={"errors": out.errors},
        )
    warn(
        StatsPAIWarning,
        f"{_FN}: the model could not be fitted on {out.failed} of {R} resamples, "
        f"which are left out (most often {top}).",
        stacklevel=4,
    )


# ---------------------------------------------------------------------------
# The table
# ---------------------------------------------------------------------------


def _tabulate(
    x: pd.DataFrame,
    estimate: np.ndarray,
    draws: np.ndarray,
    method: str,
    kind: str,
    level: float,
    accelerate: Optional[Callable[[np.ndarray], np.ndarray]],
    extra: Dict[str, Any],
) -> pd.DataFrame:
    m = len(estimate)
    valid = np.isfinite(draws)
    a = np.zeros(m)
    if accelerate is not None:
        a = accelerate(valid.all(axis=1))
    se, low, high = (np.full(m, np.nan) for _ in range(3))
    for j in range(m):
        t = draws[valid[:, j], j]
        if len(t) < 2 or not np.isfinite(estimate[j]):
            continue
        se[j] = np.std(t, ddof=1)
        if kind == "norm" and method == "simulation":
            continue  # the draws are centred on the estimate: no bias
        low[j], high[j] = interval(estimate[j], t, level, kind, float(a[j]))
    partial = len(draws) - int(extra.get("failed", 0)) - valid.sum(axis=0)
    if np.any((partial > 0) & np.isfinite(estimate)):
        warn(
            StatsPAIWarning,
            f"{_FN}: {int((partial > 0).sum())} of {m} estimates do not exist in "
            f"some draws (up to {int(partial.max())} of {len(draws)}, for instance "
            "a factor level absent from a resample); their inference uses the "
            "other draws.",
            stacklevel=3,
        )
    null = float(x.attrs.get("null", 0.0))
    columns = inference_columns(estimate, se, np.inf, level, null)
    if not (kind == "norm" and method == "simulation"):
        columns["conf_low"], columns["conf_high"] = low, high
    out = x.drop(columns=[c for c in _INFERENCE if c in x.columns])
    for name, column in columns.items():
        out[name] = column
    keep = {
        k: v
        for k, v in x.attrs.items()
        if k not in ("jacobian", "vcov_coefficients", "recipe", "jacobian_index")
    }
    out.attrs = keep
    out.attrs.update(
        {
            "df": np.inf,
            "conf_level": level,
            "inference": method,
            "conf_type": kind,
            "R": int(len(draws)),
            "draws": AttrArray(draws),
            **extra,
        }
    )
    if "equivalence" in x.attrs:
        out = equivalence_columns(out, x.attrs["equivalence"], _FN)
    return out
