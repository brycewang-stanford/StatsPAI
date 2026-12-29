"""Fixed-effects tobit by trimming (Honore 1992).

A dummy per unit makes the tobit likelihood inconsistent in short panels,
and differencing does not remove a unit effect from a censored outcome.
Honore's estimators compare two periods of a unit only where the latent
difference is visible in both; the objectives are in ``_trimmed.py``.
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .._input_validation import check_columns
from ..core._call_record import records_call
from ..core._collinear import independent_columns, warn_omitted
from ..core._label_guard import refuses_label_columns
from ..core._linalg import matrix_rank as _matrix_rank
from ..core.results import EconometricResults
from ..exceptions import (
    ConvergenceFailure,
    DataInsufficient,
    IdentificationFailure,
    MethodIncompatibility,
)
from ._trimmed import Pairs, minimise, objective, sandwich_parts

__all__ = ["xttobit_fe"]

_FN = "sp.xttobit_fe"


def _pairs(rows_of: List[np.ndarray], which: str) -> Tuple[np.ndarray, np.ndarray]:
    first, second = [], []
    later: np.ndarray
    earlier: np.ndarray
    for rows in rows_of:
        m = len(rows)
        if which == "adjacent":
            later, earlier = np.arange(1, m), np.arange(m - 1)
        else:
            earlier, later = np.triu_indices(m, 1)
        first.append(rows[later])
        second.append(rows[earlier])
    if not first:
        return np.empty(0, dtype=int), np.empty(0, dtype=int)
    return np.concatenate(first), np.concatenate(second)


@records_call("xttobit_fe")
@refuses_label_columns("xttobit_fe", "y", "x")
def xttobit_fe(
    data: pd.DataFrame,
    y: str,
    x: Union[str, Sequence[str]],
    *,
    id: str,
    time: Optional[str] = None,
    ll: Optional[float] = None,
    ul: Optional[float] = None,
    sample: Literal["censored", "truncated"] = "censored",
    loss: Literal["lsq", "lad"] = "lsq",
    pairs: Literal["all", "adjacent"] = "all",
    vce: Optional[Literal["robust", "bootstrap"]] = None,
    reps: int = 200,
    seed: Optional[int] = None,
    alpha: float = 0.05,
) -> EconometricResults:
    """
    Fixed-effects tobit by trimmed least squares or trimmed LAD.

    ``y* = x'b + a_i + e`` with ``y`` observed as ``max(y*, ll)``
    (censored), or only when ``y* > ll`` (truncated). The unit effect is
    left free and the distribution of ``e`` unspecified: given the
    regressors and ``a_i`` it has to be the same in every period
    [@honore1992trimmed]. R has the estimator as ``pder::pldv(model =
    "fd")`` / ``plm::pldv``, and Stata as Honore's ado file ``pantob``.

    Parameters
    ----------
    data : pandas.DataFrame
        Long panel.
    y : str
        Outcome, with the censored rows recorded at the limit.
    x : str or list of str
        Regressors that vary over time. Those that do not, and those that
        depend within units on the ones before them, are omitted with a note
        and listed in ``model_info['omitted']``. There is no constant; put the
        time variable in ``x`` for a common trend.
    id : str
        Unit identifier.
    time : str, optional
        Period; orders the observations, needed for ``pairs='adjacent'``.
    ll, ul : float, optional
        The limit: ``ll`` from below or ``ul`` from above, not both.
    sample : {'censored', 'truncated'}, default 'censored'
        ``'truncated'`` uses the observations inside the limit only and
        drops any recorded at it.
    loss : {'lsq', 'lad'}, default 'lsq'
        Trimmed least squares, or trimmed least absolute deviations, which
        needs fewer moments of ``e``.
    pairs : {'all', 'adjacent'}, default 'all'
        Every pair of periods of a unit, or successive observations only
        (as ``pldv``).
    vce : {None, 'robust', 'bootstrap'}, optional
        ``'robust'``: the sandwich of the censored least squares estimator
        with scores summed within units, its default. ``'bootstrap'``:
        resamples units; the default of the other three, whose variance
        involves densities at the trimming points.
    reps : int, default 200
        Bootstrap replications.
    seed : int, optional
        Seed of the bootstrap.
    alpha : float, default 0.05

    Returns
    -------
    EconometricResults
        Coefficients of the latent equation with z inference.
        ``model_info`` has ``n_units``, ``n_pairs``, ``n_inside`` (pairs
        with both latent differences visible at the estimate),
        ``n_censored``, ``objective``, ``omitted``.

    Notes
    -----
    Coefficients are marginal effects on the latent ``y*``. The unit
    effects are not estimated, so there are no predictions of ``y``.

    The point estimates of ``sample='censored', loss='lsq',
    pairs='adjacent'`` with the period in ``x`` are those of ``pldv(model =
    "fd", method = "bfgs")``, its intercept being the trend
    (``tests/reference_parity/test_xttobit_fe_parity.py``); pldv's default
    Newton search can stop short of the minimum. Its standard errors are not
    followed: on the test panel they are 0.35 to 0.6 times the sandwich,
    which agrees with the spread of the estimates over simulated samples.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> i = np.repeat(np.arange(300), 4)
    >>> a = rng.normal(size=300)[i]
    >>> df = pd.DataFrame({"id": i, "x": a + rng.normal(size=1200)})
    >>> df["y"] = np.maximum(df["x"] + a + rng.normal(size=1200), 0)
    >>> fit = sp.xttobit_fe(df, y="y", x="x", id="id", ll=0)
    >>> bool(abs(fit.params["x"] - 1) < 0.15)
    True

    References
    ----------
    [@honore1992trimmed]
    """
    for value, allowed, name in (
        (sample, ("censored", "truncated"), "sample"),
        (loss, ("lsq", "lad"), "loss"),
        (pairs, ("all", "adjacent"), "pairs"),
        (vce, (None, "robust", "bootstrap"), "vce"),
    ):
        if value not in allowed:
            raise MethodIncompatibility(
                f"{_FN}: {name} must be one of {list(allowed)}, got {value!r}.",
            )
    if (ll is None) == (ul is None):
        raise MethodIncompatibility(
            f"{_FN}: give one censoring limit, ll= (from below) or ul= (from above).",
            recovery_hint="ll=0 is the usual tobit. With two limits use "
            "sp.xttobit, which assumes normal random effects.",
        )
    if pairs == "adjacent" and time is None:
        raise MethodIncompatibility(
            f"{_FN}: pairs='adjacent' needs time= to order the observations.",
            recovery_hint="Pass time='<time column>'.",
        )
    analytic = sample == "censored" and loss == "lsq"
    rule = vce or ("robust" if analytic else "bootstrap")
    if rule == "robust" and not analytic:
        raise MethodIncompatibility(
            f"{_FN}: vce='robust' is available for sample='censored', "
            "loss='lsq' only; the variance of the others depends on densities "
            "at the trimming points.",
            recovery_hint="Use vce='bootstrap'.",
        )
    xs = [x] if isinstance(x, str) else list(x)
    check_columns(data, {"y": y, "x": xs, "id": id, "time": time}, function=_FN)
    cols = [y] + xs + [id] + ([time] if time is not None else [])
    frame = data[list(dict.fromkeys(cols))].dropna()
    if time is not None and frame.duplicated([id, time]).any():
        raise MethodIncompatibility(
            f"{_FN}: a unit has several rows in one period ({id!r}, {time!r}).",
            recovery_hint="Aggregate or drop the duplicated rows.",
        )
    sign = 1.0 if ll is not None else -1.0
    limit = float(ll if ll is not None else ul)  # type: ignore[arg-type]
    yv = sign * (frame[y].to_numpy(dtype=float) - limit)
    if np.any(yv < 0):
        raise MethodIncompatibility(
            f"{_FN}: {int((yv < 0).sum())} values of {y!r} lie beyond the limit "
            f"{limit:g}.",
            recovery_hint="Censored rows must be recorded at the limit, e.g. "
            "y.clip(lower=ll); a wrong ll= / ul= gives the same message.",
        )
    n_censored = int((yv == 0).sum())
    if sample == "truncated":
        frame, yv = frame.loc[yv > 0], yv[yv > 0]
    elif n_censored == 0:
        warnings.warn(
            f"{_FN}: no observation is at the limit {limit:g}; nothing is "
            "censored and the within estimator (sp.panel(method='fe')) is "
            "more efficient.",
            UserWarning,
            stacklevel=2,
        )
    unit, _ = pd.factorize(frame[id], sort=True)
    if time is not None:
        order = np.lexsort((pd.factorize(frame[time], sort=True)[0], unit))
    else:
        order = np.argsort(unit, kind="stable")
    X = sign * frame[xs].to_numpy(dtype=float)
    starts: np.ndarray = np.zeros(0, dtype=int)
    if len(order):
        starts = np.flatnonzero(np.r_[True, np.diff(unit[order]) != 0])
    rows_of = [r for r in np.split(order, starts[1:]) if len(r) > 1]
    i1, i2 = _pairs(rows_of, pairs)
    if not len(i1):
        raise DataInsufficient(
            f"{_FN}: no unit has two usable observations.",
            recovery_hint="Check id= and the missing values.",
        )
    # a pair with both outcomes at the limit says nothing about b
    informative = (yv[i1] > 0) | (yv[i2] > 0)
    i1, i2 = i1[informative], i2[informative]
    dx = X[i1] - X[i2]
    size = np.abs(X).max(axis=0)
    varies = np.abs(dx).max(axis=0, initial=0.0) > 1e-10 * np.where(size > 0, size, 1)
    omitted = [v for v, k in zip(xs, varies) if not k]
    names = [v for v, k in zip(xs, varies) if k]
    if not names:
        raise IdentificationFailure(
            f"{_FN}: no regressor varies within units.",
            recovery_hint="sp.xttobit (random effects) estimates the effect of "
            "time-invariant regressors.",
        )
    dx = dx[:, varies]
    dropped = [{"variable": v, "reason": "no within-unit variation"} for v in omitted]
    kept, dependent = independent_columns(dx, names)
    if dependent:
        dropped += dependent
        dx, names = dx[:, kept], [names[j] for j in kept]
        omitted += [o["variable"] for o in dependent]
    if dropped:
        warn_omitted(_FN, dropped, stacklevel=5)
    scale = np.sqrt(np.mean(dx**2, axis=0))
    p = Pairs(yv[i1], yv[i2], dx / scale, np.ones(len(i1)))
    b = minimise(p, sample, loss)

    codes, labels = pd.factorize(unit[i1])
    n_units = len(labels)
    u = p.dx @ b
    inside = int(np.sum((u > -p.y2) & (u < p.y1)))
    if n_units < 2:
        raise DataInsufficient(
            f"{_FN}: one informative unit; inference needs several.",
        )
    if rule == "robust":
        score, H = sandwich_parts(p, b)
        if _matrix_rank(H) < len(b):
            raise IdentificationFailure(
                f"{_FN}: only {inside} pairs show both latent differences; "
                f"they do not identify {len(b)} coefficients.",
                recovery_hint="Use fewer regressors or pairs='all'.",
            )
        sums = np.zeros((n_units, len(b)))
        np.add.at(sums, codes, score)
        Hi = np.linalg.inv(H)
        V = Hi @ (sums.T @ sums) @ Hi * n_units / (n_units - 1)
        failed = 0
    else:
        V, failed = _bootstrap(p, codes, n_units, b, sample, loss, int(reps), seed)
    unscale = 1.0 / scale
    b_out = b * unscale
    V = V * np.outer(unscale, unscale)
    se = np.sqrt(np.diag(V))
    info: Dict[str, Any] = {
        "model_type": "Fixed-effects tobit (trimmed)",
        "method": f"Honore trimmed {'LAD' if loss == 'lad' else 'least squares'}",
        "sample": sample,
        "loss": loss,
        "pairs": pairs,
        "lower_limit": ll,
        "upper_limit": ul,
        "n_units": n_units,
        "n_groups": n_units,
        "n_pairs": len(i1),
        "n_inside": inside,
        "n_censored": n_censored,
        "objective": objective(p, b, sample, loss),
        "omitted": omitted,
        "vce": rule,
        "robust": rule,
        "cluster": id,
        "n_clusters": n_units,
        "alpha": alpha,
        "id": id,
        "time": time,
        "citation_key": "honore1992trimmed",
    }
    if rule == "bootstrap":
        info.update(reps=int(reps), reps_failed=failed, seed=seed)
    return EconometricResults(
        params=pd.Series(b_out, index=names),
        std_errors=pd.Series(se, index=names),
        model_info=info,
        data_info={
            "nobs": len(frame),
            "n_obs": len(frame),
            "dependent_var": y,
            "var_cov": V,
            "var_names": names,
            "df_resid": n_units - len(names),
            "inference": "z",
        },
        diagnostics={
            "N units": n_units,
            "N pairs": len(i1),
            "N pairs inside": inside,
            "N censored": n_censored,
        },
    )


def _bootstrap(
    p: Pairs,
    codes: np.ndarray,
    n_units: int,
    b: np.ndarray,
    sample: str,
    loss: str,
    reps: int,
    seed: Optional[int],
) -> Tuple[np.ndarray, int]:
    """Covariance over resamples of units, started at the estimate."""
    if reps < 2:
        raise MethodIncompatibility(f"{_FN}: reps must be at least 2, got {reps}.")
    rng = np.random.default_rng(seed)
    draws, failed = [], 0
    for _ in range(reps):
        count = np.bincount(rng.integers(0, n_units, n_units), minlength=n_units)
        w = count[codes].astype(float)
        use = w > 0
        sub = Pairs(p.y1[use], p.y2[use], p.dx[use], w[use])
        try:
            draws.append(minimise(sub, sample, loss, start=b))
        except (ConvergenceFailure, IdentificationFailure, np.linalg.LinAlgError):
            failed += 1
    if failed > reps // 10:
        warnings.warn(
            f"{_FN}: {failed} of {reps} bootstrap samples gave no estimate and "
            "are left out of the standard errors.",
            UserWarning,
            stacklevel=3,
        )
    if len(draws) < 2:
        raise IdentificationFailure(
            f"{_FN}: the bootstrap samples do not identify the coefficients.",
            recovery_hint="Use fewer regressors or more units.",
        )
    return np.atleast_2d(np.cov(np.array(draws), rowvar=False)), failed
