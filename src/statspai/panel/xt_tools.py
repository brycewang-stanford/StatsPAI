"""Small panel-data tools that sit around the estimators.

- :func:`xtsum`: overall, between and within variation of each variable;
- :func:`xtserial`: Wooldridge's test for first-order serial correlation;
- :func:`xtoverid`: the cluster-robust test of random against fixed
  effects (a Hausman test that stays valid under heteroskedasticity and
  within-panel correlation);
- :func:`xt_statistics`: the variance components and the three R-squared
  that Stata's ``xtreg`` reports next to a fixed- or random-effects fit.
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from .._deferred import stats
from .._input_validation import check_columns
from ..core._call_record import records_call
from ..core._collinear import independent_columns
from ..core._joint_wald import wald_or_drop
from ..core._linalg import lstsq as _lstsq
from ..core._linalg import matrix_rank as _matrix_rank
from ..core._validate import require_numeric_columns
from ..core._vcov_spec import accepts_vce
from ..exceptions import DataInsufficient, MethodIncompatibility

__all__ = ["xtsum", "xtserial", "xtoverid", "xt_statistics"]


def _columns(
    data: pd.DataFrame, names: Sequence[str], what: str, label: str = "x"
) -> List[str]:
    given = names
    names = [names] if isinstance(names, str) else list(names)
    if not names:
        raise MethodIncompatibility(
            f"{what}: no variables given.",
            recovery_hint="Check the variable names.",
        )
    check_columns(
        data, {label: given if isinstance(given, str) else names}, function=what
    )
    return names


# relative size below which a standard deviation is rounding noise: a
# variable constant within (or across) panels gives |sd| ~ T * eps * |x|
_SD_ZERO_RTOL = 1e-12


def _snap_sd(sd: float, scale: float) -> float:
    """Return 0 for a standard deviation that is rounding noise relative to
    ``scale`` (the largest absolute value it is computed from)."""
    if np.isfinite(sd) and sd <= _SD_ZERO_RTOL * scale:
        return 0.0
    return sd


def _group_mean(values: np.ndarray, codes: np.ndarray, n: int) -> np.ndarray:
    total = np.zeros((n,) + values.shape[1:])
    np.add.at(total, codes, values)
    counts = np.bincount(codes, minlength=n).astype(float)
    return total / counts.reshape((-1,) + (1,) * (values.ndim - 1))


# ---------------------------------------------------------------- xtsum
def xtsum(
    data: pd.DataFrame,
    variables: Optional[Sequence[str]] = None,
    *,
    id: str,
) -> pd.DataFrame:
    """Overall, between and within summary statistics of panel variables.

    Parameters
    ----------
    data : pandas.DataFrame
        Panel data in long format.
    variables : sequence of str, optional
        Variables to describe. Default: every numeric column except ``id``.
    id : str
        Panel identifier.

    Returns
    -------
    pandas.DataFrame
        Indexed by ``(variable, component)`` with ``component`` in
        ``overall`` / ``between`` / ``within`` and columns ``mean``, ``sd``,
        ``min``, ``max``, ``obs``. ``obs`` is the number of observations
        (overall), of panels (between) and the average number of periods
        per panel (within).

    Notes
    -----
    The between statistics describe the panel means ``xbar_i``. The within
    statistics describe ``x_it - xbar_i + xbar``, the deviation from the
    panel mean with the grand mean added back so that it is on the scale of
    ``x``; its standard deviation uses the divisor ``N - 1``. This is Stata's
    ``xtsum``. A between or within standard deviation below ``1e-12``
    times the largest absolute value it is computed from is rounding noise
    (a variable identical in every panel, or constant within each panel)
    and is reported as exactly 0, as Stata does.

    A variable with almost no within variation (a small within ``sd``) is
    barely identified in a fixed-effects regression, whatever its overall
    variation.

    Examples
    --------
    >>> import statspai as sp
    >>> df = sp.dgp_panel(n_units=30, n_periods=6, seed=0)
    >>> table = sp.xtsum(df, ["y", "x"], id="unit")
    >>> list(table.columns)
    ['mean', 'sd', 'min', 'max', 'obs']
    >>> float(table.loc[("y", "between"), "obs"])
    30.0
    """
    check_columns(data, {"id": id}, function="sp.xtsum")
    if variables is None:
        variables = [
            c for c in data.select_dtypes(include=[np.number]).columns if c != id
        ]
    names = _columns(data, variables, "sp.xtsum", label="variables")
    require_numeric_columns(data, names, function="sp.xtsum", argument="variables")
    rows: Dict[Any, Dict[str, float]] = {}
    for name in names:
        # the panel id itself may be listed (Stata's xtsum allows it: its
        # within sd is 0), so the two columns are taken separately
        frame = pd.DataFrame(
            {"_id": data[id].to_numpy(), "_x": data[name].to_numpy()},
            index=data.index,
        ).dropna()
        x = frame["_x"].to_numpy(dtype=float)
        if x.size == 0:
            raise DataInsufficient(
                f"sp.xtsum: {name!r} has no observed value.",
                recovery_hint="Drop the variable.",
            )
        codes, _ = pd.factorize(frame["_id"], sort=True)
        n = int(codes.max()) + 1
        means = _group_mean(x, codes, n)
        within = x - means[codes] + x.mean()
        rows[(name, "overall")] = {
            "mean": float(x.mean()),
            "sd": float(x.std(ddof=1)) if x.size > 1 else np.nan,
            "min": float(x.min()),
            "max": float(x.max()),
            "obs": float(x.size),
        }
        rows[(name, "between")] = {
            "mean": np.nan,
            "sd": (
                _snap_sd(float(means.std(ddof=1)), float(np.abs(means).max()))
                if n > 1
                else np.nan
            ),
            "min": float(means.min()),
            "max": float(means.max()),
            "obs": float(n),
        }
        rows[(name, "within")] = {
            "mean": np.nan,
            "sd": (
                _snap_sd(
                    float(np.sqrt(((within - x.mean()) ** 2).sum() / (x.size - 1))),
                    float(np.abs(x).max()),
                )
                if x.size > 1
                else np.nan
            ),
            "min": float(within.min()),
            "max": float(within.max()),
            "obs": float(x.size / n),
        }
    table = pd.DataFrame.from_dict(rows, orient="index")
    table.index = pd.MultiIndex.from_tuples(
        table.index, names=["variable", "component"]
    )
    return table[["mean", "sd", "min", "max", "obs"]]


# ------------------------------------------------------------ xtserial
def xtserial(
    data: pd.DataFrame,
    y: str,
    x: Sequence[str],
    *,
    id: str,
    time: str,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Wooldridge test for first-order serial correlation in panel errors.

    The model is estimated in first differences, which removes the unit
    effect. If the level errors are serially uncorrelated, the differenced
    errors have first-order autocorrelation ``-0.5``; the test regresses the
    differenced residuals on their lag and tests that coefficient against
    ``-0.5`` with a panel-clustered variance.

    Parameters
    ----------
    data : pandas.DataFrame
        Panel data in long format.
    y : str
        Outcome.
    x : sequence of str
        Regressors (time-varying; a time-invariant one differences to zero).
    id, time : str
        Panel and time identifiers. ``time`` must count periods (integers):
        a difference is taken only between consecutive periods.
    alpha : float, default 0.05
        Level used in the interpretation.

    Returns
    -------
    dict
        ``statistic`` (F), ``df`` ``(1, G - 1)``, ``pvalue``, ``rho`` (the
        coefficient of the residual on its lag), ``n_obs`` and ``params`` /
        ``std_errors`` of the first-difference regression.

    Notes
    -----
    Rejection means the usual fixed- or random-effects standard errors are
    wrong (clustering on the panel repairs them) and that a dynamic model
    may be called for. The test needs at least three consecutive periods
    per panel and works with unbalanced panels and gaps.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> rows = []
    >>> for firm in range(80):
    ...     e = 0.0
    ...     for year in range(8):
    ...         e = 0.7 * e + rng.normal()  # AR(1) errors
    ...         x = rng.normal()
    ...         rows.append((firm, year, 1 + x + e, x))
    >>> df = pd.DataFrame(rows, columns=["firm", "year", "y", "x"])
    >>> out = sp.xtserial(df, "y", ["x"], id="firm", time="year")
    >>> out["df"], bool(out["pvalue"] < 0.01)
    ((1, 79), True)

    References
    ----------
    wooldridge2010econometric; drukker2003testing
    """
    xs = _columns(data, x, "sp.xtserial")
    check_columns(data, {"y": y, "id": id, "time": time}, function="sp.xtserial")
    require_numeric_columns(data, [y] + xs, function="sp.xtserial", argument="y / x")
    frame = data[[id, time, y] + xs].dropna().sort_values([id, time], kind="stable")
    t = frame[time].to_numpy(dtype=float)
    if not np.all(t == np.round(t)):
        raise MethodIncompatibility(
            f"sp.xtserial: time={time!r} must count periods (integers).",
            recovery_hint="Convert dates to a period index first.",
        )
    codes, _ = pd.factorize(frame[id], sort=True)
    values = frame[[y] + xs].to_numpy(dtype=float)

    def difference(a: np.ndarray, codes_: np.ndarray, t_: np.ndarray) -> tuple:
        ok = (codes_[1:] == codes_[:-1]) & (t_[1:] - t_[:-1] == 1)
        return a[1:][ok] - a[:-1][ok], codes_[1:][ok], t_[1:][ok]

    d, d_codes, d_time = difference(values, codes, t)
    if d.shape[0] <= len(xs):
        raise DataInsufficient(
            "sp.xtserial: too few consecutive observations to difference.",
            recovery_hint="The test needs at least three consecutive periods "
            "per panel.",
        )
    dy, dX = d[:, 0], d[:, 1:]
    # A regressor that never changes within a panel differences to a column
    # of exact zeros: it has no coefficient in the first-difference
    # regression and no effect on its residuals, so it is omitted (inverting
    # D.X'D.X with it raised LinAlgError).
    moving = np.any(dX != 0.0, axis=0)
    omitted = [v for v, keep in zip(xs, moving) if not keep]
    if omitted:
        warnings.warn(
            f"sp.xtserial: {omitted} omitted from the first-difference "
            "regression (no change within any panel).",
            UserWarning,
            stacklevel=2,
        )
        xs = [v for v, keep in zip(xs, moving) if keep]
        dX = dX[:, moving]
    # Likewise a regressor whose first difference is a linear combination
    # of the others': the residuals, and so the test, do not depend on it.
    kept, dependent = independent_columns(dX, xs)
    if dependent:
        warnings.warn(
            "sp.xtserial: "
            + "; ".join(
                f"note: {o['variable']} omitted because of collinearity "
                f"({o['reason']})"
                for o in dependent
            )
            + " in the first-difference regression. The test is the one "
            "without the omitted regressor(s).",
            UserWarning,
            stacklevel=2,
        )
        xs = [xs[j] for j in kept]
        dX = dX[:, kept]
    if not xs:
        raise MethodIncompatibility(
            "sp.xtserial: no regressor changes within panels.",
            recovery_hint="The first-difference regression needs at least "
            "one time-varying regressor.",
        )
    beta = _lstsq(dX, dy, rcond=None)[0]
    resid = dy - dX @ beta
    # lag of the differenced residual, within panel and at consecutive periods
    ok = (d_codes[1:] == d_codes[:-1]) & (d_time[1:] - d_time[:-1] == 1)
    e, e_lag, g = resid[1:][ok], resid[:-1][ok], d_codes[1:][ok]
    groups = np.unique(g)
    if e.size < 2 or groups.size < 2:
        raise DataInsufficient(
            "sp.xtserial: no panel has three consecutive periods.",
            recovery_hint="The test cannot be computed on this panel.",
        )
    sxx = float(e_lag @ e_lag)
    rho = float(e_lag @ e) / sxx
    u = e - rho * e_lag
    scores = np.zeros(int(g.max()) + 1)
    np.add.at(scores, g, e_lag * u)
    G = groups.size
    # one regressor and no constant: Stata's (N-1)/(N-K) factor is one
    var = (scores @ scores) / sxx**2 * (G / (G - 1.0))
    stat = (rho + 0.5) ** 2 / var
    pvalue = float(stats.f.sf(stat, 1, G - 1))

    # first-difference regression with panel-clustered standard errors
    k = dX.shape[1]
    bread = np.linalg.inv(dX.T @ dX)
    panel_scores = np.zeros((int(d_codes.max()) + 1, k))
    np.add.at(panel_scores, d_codes, dX * resid[:, None])
    Gd = np.unique(d_codes).size
    n_d = dX.shape[0]
    cov = (
        bread
        @ (panel_scores.T @ panel_scores)
        @ bread
        * (Gd / (Gd - 1.0))
        * ((n_d - 1.0) / (n_d - k))
    )
    reject = pvalue < alpha
    return {
        "test": "Wooldridge test for autocorrelation in panel data",
        "H0": "no first-order autocorrelation",
        "statistic": float(stat),
        "df": (1, int(G - 1)),
        "pvalue": pvalue,
        "rho": rho,
        "n_obs": int(n_d),
        "params": pd.Series(beta, index=[f"D.{v}" for v in xs]),
        "std_errors": pd.Series(np.sqrt(np.diag(cov)), index=[f"D.{v}" for v in xs]),
        "interpretation": (
            f"F(1, {G - 1}) = {stat:.3f}, p = {pvalue:.4f}. "
            + (
                "Reject H0: the errors are serially correlated; cluster the "
                "standard errors on the panel."
                if reject
                else "Cannot reject H0: no evidence of first-order serial "
                "correlation."
            )
        ),
    }


# ----------------------------------------------------- variance components
def _complete(data: pd.DataFrame, y: str, xs: List[str], id: str) -> tuple:
    frame = data[[id, y] + xs].dropna()
    codes, _ = pd.factorize(frame[id], sort=True)
    return (
        frame[y].to_numpy(dtype=float),
        frame[xs].to_numpy(dtype=float),
        codes,
        int(codes.max()) + 1,
    )


def _scaled_rank(part: np.ndarray, whole: np.ndarray) -> int:
    """Rank of ``part`` with each column measured against the size of the
    same column of ``whole``, so that a column a transformation reduced to
    rounding noise counts as zero."""
    scale = np.sqrt((np.asarray(whole, dtype=float) ** 2).sum(axis=0))
    scale[scale == 0] = 1.0
    return int(_matrix_rank(part / scale))


def _swamy_arora(
    y: np.ndarray, X: np.ndarray, codes: np.ndarray, n: int, components: bool = True
) -> dict:
    N, K = X.shape
    Ti = np.bincount(codes, minlength=n).astype(float)
    yb, Xb = _group_mean(y, codes, n), _group_mean(X, codes, n)
    yw, Xw = y - yb[codes], X - Xb[codes]
    bw = _lstsq(Xw, yw, rcond=None)[0]
    ew = yw - Xw @ bw
    if not components:
        # the fixed-effects statistics need the two transforms only; the
        # between regression behind sigma_u of the random-effects model
        # does not exist with more regressors than panels (year dummies
        # on a short list of firms)
        return {"Ti": Ti, "yb": yb, "Xb": Xb, "yw": yw, "Xw": Xw, "bw": bw, "ew": ew}
    # Degrees of freedom count ranks, not columns: a regressor that is
    # constant within panel is swept out of the within regression and
    # costs it nothing (Stata's xtreg, re and R's plm do the same).
    Zb = np.column_stack([np.ones(n), Xb])
    # Both ranks measure each column against the raw regressor: a column
    # whose panel means are rounding noise (a deviation from the panel
    # mean, x - xbar_i) is absent from the between regression and must not
    # count in its degrees of freedom, as in Stata's xtreg, re.
    rank_w = _scaled_rank(Xw, X)
    rank_b = _scaled_rank(Zb, np.column_stack([np.ones(N), X]))
    if N - n - rank_w <= 0 or n - rank_b <= 0:
        raise DataInsufficient(
            "Too few panels or periods for the variance components.",
            recovery_hint="Use fewer regressors.",
        )
    s2e = float(ew @ ew) / (N - n - rank_w)
    eb = yb - Zb @ _lstsq(Zb, yb, rcond=None)[0]
    t_harmonic = n / float(np.sum(1.0 / Ti))
    s2u = max(0.0, float(eb @ eb) / (n - rank_b) - s2e / t_harmonic)
    theta = 1.0 - np.sqrt(s2e / (Ti * s2u + s2e))
    return {
        "s2e": s2e, "s2u": s2u, "theta": theta, "Ti": Ti,
        "yb": yb, "Xb": Xb, "yw": yw, "Xw": Xw, "bw": bw, "ew": ew,
    }  # fmt: skip


def _corr2(a: np.ndarray, b: np.ndarray) -> float:
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1] ** 2)


def _xtreg_rsquared(
    data: pd.DataFrame, y: str, xs: Sequence[str], id: str, b: np.ndarray
) -> Dict[str, float]:
    """Stata ``xtreg``'s within / between / overall R-squared of the slopes
    ``b`` on ``xs``: squared correlations of the within-deviated, panel-mean
    and raw outcome with the corresponding linear prediction. They are the
    same formulas after ``fe``, ``re`` and ``be``; only ``b`` changes."""
    yv, X, codes, n = _complete(data, y, list(xs), id)
    b = np.asarray(b, dtype=float)
    yb, Xb = _group_mean(yv, codes, n), _group_mean(X, codes, n)
    return {
        "r2_within": _corr2((X - Xb[codes]) @ b, yv - yb[codes]),
        "r2_between": _corr2(Xb @ b, yb),
        "r2_overall": _corr2(X @ b, yv),
    }


def xt_statistics(
    data: pd.DataFrame,
    y: str,
    x: Sequence[str],
    *,
    id: str,
    params: Any,
    method: str,
    cov: Optional[Any] = None,
) -> Dict[str, Any]:
    """Variance components and R-squared of a static panel fit, as Stata's
    ``xtreg`` reports them.

    ``params`` are the slopes of the fit (a mapping from regressor name to
    coefficient; a constant is ignored), ``method`` is ``'fe'``, ``'re'`` or
    ``'be'`` and ``cov`` the covariance of the slopes (used for the standard
    error of the fixed-effects constant).

    Returns ``r2_within`` / ``r2_between`` / ``r2_overall`` (squared
    correlations of the within-deviated, panel-mean and raw outcome with the
    corresponding linear prediction), and

    - ``'fe'``: ``sigma_e`` (within residuals, ``N - n - K`` degrees of
      freedom), ``sigma_u`` (standard deviation of the estimated unit
      effects), ``rho``, ``corr_u_xb``, and the constant ``cons`` -- the
      average unit effect, ``ybar - xbar'b`` -- with ``cons_se`` and its
      covariance with the slopes ``cons_cov``;
    - ``'re'``: the Swamy-Arora ``sigma_e``, ``sigma_u``, ``rho`` and
      ``theta`` (the share of the panel mean removed by the GLS transform;
      ``theta_min`` / ``theta_max`` differ in an unbalanced panel).
    """
    xs = _columns(data, x, "xt_statistics")
    yv, X, codes, n = _complete(data, y, xs, id)
    b = np.array([float(dict(params)[name]) for name in xs])
    parts = _swamy_arora(yv, X, codes, n, components=method != "fe")
    out: Dict[str, Any] = {
        **_xtreg_rsquared(data, y, xs, id, b),
        "n_obs": int(yv.size),
        "n_groups": int(n),
    }
    if method == "fe":
        N, K = X.shape
        xbar = X.mean(axis=0)
        cons = float(yv.mean() - xbar @ b)
        resid = parts["yw"] - parts["Xw"] @ b
        s2e = float(resid @ resid) / (N - n - K)
        u = parts["yb"] - parts["Xb"] @ b - cons
        s2u = float(u.var(ddof=1)) if n > 1 else float("nan")
        out.update(
            sigma_e=float(np.sqrt(s2e)),
            sigma_u=float(np.sqrt(s2u)),
            rho=s2u / (s2u + s2e),
            corr_u_xb=float(np.corrcoef(u[codes], X @ b)[0, 1]),
            cons=cons,
        )
        if cov is not None:
            V = np.asarray(cov, dtype=float)
            if V.shape == (K, K):
                # classical: the mean residual adds sigma_e^2 / N; with a
                # panel-clustered variance the within residuals sum to zero
                # in every cluster and that term vanishes
                classical = np.allclose(
                    V, s2e * np.linalg.inv(parts["Xw"].T @ parts["Xw"]), rtol=1e-6
                )
                extra = s2e / N if classical else 0.0
                out["cons_se"] = float(np.sqrt(xbar @ V @ xbar + extra))
                out["cons_cov"] = pd.Series(-(V @ xbar), index=xs)
    elif method == "re":
        s2e, s2u = parts["s2e"], parts["s2u"]
        theta = parts["theta"]
        out.update(
            sigma_e=float(np.sqrt(s2e)),
            sigma_u=float(np.sqrt(s2u)),
            rho=s2u / (s2u + s2e) if s2u + s2e > 0 else float("nan"),
            theta=float(np.median(theta)),
            theta_min=float(theta.min()),
            theta_max=float(theta.max()),
        )
    return out


# ------------------------------------------------------------- xtoverid
@records_call("xtoverid")
@accepts_vce(default="cluster")
def xtoverid(
    data: pd.DataFrame,
    y: str,
    x: Sequence[str],
    *,
    id: str,
    cluster: Optional[str] = None,
    alpha: float = 0.05,
    small_sample: bool = True,
) -> Dict[str, Any]:
    """Robust test of random effects against fixed effects.

    Random effects assumes the regressors are uncorrelated with the unit
    effect; those are over-identifying restrictions that fixed effects does
    not impose. The random-effects equation is re-estimated with the
    regressors in deviation-from-panel-mean form added, and the test is the
    Wald statistic that the added terms are zero, with a cluster-robust
    variance. Unlike the classical Hausman test it remains valid under
    heteroskedasticity and serial correlation, and it is never negative.

    Parameters
    ----------
    data : pandas.DataFrame
        Panel data in long format.
    y : str
        Outcome.
    x : sequence of str
        Regressors. Time-invariant ones are kept in the model but cannot be
        tested (their deviation is zero) and do not count as restrictions.
    id : str
        Panel identifier.
    cluster : str, optional
        Cluster variable. Default: the panel identifier.
    alpha : float, default 0.05
        Level used in the interpretation.
    small_sample : bool, default True
        Multiply the clustered variance by ``G/(G-1) * (N-1)/(N-K)``, as
        Stata ``xtoverid`` does. ``False`` leaves the factor out, as R
        ``plm::phtest(method = "aux")`` with ``vcovHC(type = "HC0")``.

    Returns
    -------
    dict
        ``statistic`` (chi-squared), ``df``, ``pvalue``, ``tested`` (the
        regressors that vary within panels) and ``interpretation``.

    Notes
    -----
    The cluster-robust variance carries the factor ``G/(G-1) *
    (N-1)/(N-K)`` (``small_sample``) and the statistic is referred to the chi-squared
    distribution, which reproduces the Stata command ``xtoverid`` after
    ``xtreg, re vce(cluster)``. The same hypothesis is tested by the
    Mundlak regression, ``sp.panel(method='mundlak')``.

    Examples
    --------
    >>> import statspai as sp
    >>> df = sp.dgp_panel(n_units=80, n_periods=6, seed=1)
    >>> out = sp.xtoverid(df, "y", ["x"], id="unit")
    >>> int(out["df"])
    1

    References
    ----------
    arellano1993testing; wooldridge2010econometric
    """
    if not isinstance(small_sample, (bool, np.bool_)):
        raise MethodIncompatibility(
            f"sp.xtoverid: small_sample must be True or False, got "
            f"{small_sample!r}.",
            recovery_hint="False gives the statistic of R plm::phtest.",
        )
    xs = _columns(data, x, "sp.xtoverid")
    cols = [id, y] + xs + ([cluster] if cluster and cluster != id else [])
    check_columns(data, {"id": id, "y": y, "cluster": cluster}, function="sp.xtoverid")
    require_numeric_columns(data, [y] + xs, function="sp.xtoverid", argument="y / x")
    frame = data[cols].dropna()
    yv = frame[y].to_numpy(dtype=float)
    X = frame[xs].to_numpy(dtype=float)
    if len(frame) == 0:
        raise DataInsufficient("sp.xtoverid: no complete rows.")
    _, dependent = independent_columns(
        np.column_stack([np.ones(len(X)), X]), ["_cons"] + xs
    )
    if dependent:
        raise MethodIncompatibility(
            "sp.xtoverid: the regressors are linearly dependent: "
            + "; ".join(f"{o['variable']} ({o['reason']})" for o in dependent)
            + ". The random-effects fit the test starts from is not unique.",
            recovery_hint="Drop the redundant regressor(s) from x.",
            diagnostics={"omitted": dependent},
        )
    codes, _ = pd.factorize(frame[id], sort=True)
    n = int(codes.max()) + 1
    parts = _swamy_arora(yv, X, codes, n)
    theta = parts["theta"][codes]
    ys = yv - theta * parts["yb"][codes]
    Xs = np.column_stack([1.0 - theta, X - theta[:, None] * parts["Xb"][codes]])
    Xw = parts["Xw"]
    varying = [j for j in range(X.shape[1]) if np.abs(Xw[:, j]).max() > 1e-10]
    if not varying:
        raise MethodIncompatibility(
            "sp.xtoverid: no regressor varies within panels.",
            recovery_hint="The test compares within and between variation.",
        )
    Z = np.column_stack([Xs, Xw[:, varying]])
    coef = _lstsq(Z, ys, rcond=None)[0]
    resid = ys - Z @ coef
    bread = np.linalg.inv(Z.T @ Z)
    g_codes = codes
    if cluster and cluster != id:
        g_codes, _ = pd.factorize(frame[cluster], sort=True)
    G = int(g_codes.max()) + 1
    if G < 2:
        raise DataInsufficient(
            f"sp.xtoverid: {G} cluster cannot test {len(varying)} "
            "restriction(s): the cluster-robust covariance is zero.",
            recovery_hint="Cluster on a finer level (the default is the "
            "panel identifier), or test fewer regressors.",
            diagnostics={"n_clusters": G, "df": len(varying)},
        )
    scores = np.zeros((G, Z.shape[1]))
    np.add.at(scores, g_codes, Z * resid[:, None])
    n_obs, n_coef = Z.shape
    cov = bread @ (scores.T @ scores) @ bread
    if small_sample:
        cov *= (G / (G - 1.0)) * ((n_obs - 1.0) / (n_obs - n_coef))
    idx = list(range(Xs.shape[1], Z.shape[1]))
    tested = coef[idx]
    stat, df, _ = wald_or_drop(
        tested,
        cov[np.ix_(idx, idx)],
        "sp.xtoverid",
        names=[xs[j] for j in varying],
    )
    pvalue = float(stats.chi2.sf(stat, df))
    return {
        "test": "Test of overidentifying restrictions: fixed vs random effects",
        "H0": "the regressors are uncorrelated with the unit effect (RE is "
        "consistent)",
        "statistic": stat,
        "df": df,
        "pvalue": pvalue,
        "tested": [xs[j] for j in varying],
        "n_clusters": G,
        "interpretation": (
            f"chi2({df}) = {stat:.3f}, p = {pvalue:.4f}. "
            + (
                "Reject H0: use fixed effects."
                if pvalue < alpha
                else "Cannot reject H0: random effects is admissible."
            )
        ),
    }
