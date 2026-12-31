"""Chamberlain's projection of the unit effect, by GLS and minimum distance.

Chamberlain [@chamberlain1982multivariate] replaces the unit effect of

    y_it = x_it'b + c_i + u_it

by its linear projection on the regressors of *every* period,
``c_i = a + x_i1'l_1 + ... + x_iT'l_T + v_i``. Two estimators use it:

* ``cre_estimator='gls'``: random-effects GLS of ``y_it`` on ``x_it`` and the
  time-invariant block ``x_i1 ... x_iT`` (Stata ``xtreg, re`` with these
  columns added). On a balanced panel ``b`` is the within estimate.
* ``cre_estimator='minimum_distance'``: the regressions of ``y_i1 ... y_iT``
  on ``(1, x_i1 ... x_iT)`` give the T x KT matrix Pi, and ``b`` and ``l`` are
  the values whose implied ``Pi_ts = 1[t = s] b + l_s`` is closest to it in
  the metric of the inverse of its asymptotic variance ``Omega``. The
  minimised distance is a chi-square test of the restrictions.

``Omega`` is ``Sigma (x) Phi^-1`` (``robust='nonrobust'``: errors
homoskedastic across units with any covariance over time) or
``E[e e' (x) Phi^-1 x x' Phi^-1]`` (``robust='robust'``), from the residuals
of the unrestricted regressions, with divisor N. For the standard errors and
the test ``Omega`` is evaluated again at the restricted residuals. This is R
``plm::piest``. ``ssc='stata'`` keeps the first ``Omega`` throughout, as a
Stata ``gmm`` fit does.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from .._deferred import stats
from ..core._linalg import lstsq as _lstsq
from ..exceptions import DataInsufficient, MethodIncompatibility

PREFIX = "_lambda_"
CRE_ESTIMATORS = ("gls", "minimum_distance")
_ALTERNATIVES = ["sp.panel(method='mundlak')", "sp.panel(method='fe')"]


def period_label(value: Any) -> str:
    if isinstance(value, (pd.Timestamp, np.datetime64)):
        stamp = pd.Timestamp(value)
        return str(stamp.date() if stamp == stamp.normalize() else stamp)
    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        return str(int(value))
    return str(value)


def lambda_name(var: str, period: Any) -> str:
    """Coefficient name of ``var`` observed in ``period``."""
    return f"{PREFIX}{var}_t{period_label(period)}"


@dataclass
class BalancedPanel:
    """Row positions of a balanced panel: ``rows[i, t]``."""

    rows: np.ndarray
    unit: np.ndarray
    periods: List[Any]

    @property
    def n_units(self) -> int:
        return int(self.rows.shape[0])

    @property
    def n_periods(self) -> int:
        return int(self.rows.shape[1])


def balanced_layout(df: pd.DataFrame, entity: str, time: str) -> BalancedPanel:
    """The unit x period layout of ``df``, which must be balanced.

    The regressors of a period in which a unit is not observed are unknown,
    so the projection is not defined for that unit. R ``plm::piest`` refuses
    unbalanced data for the same reason.
    """
    unit, units = pd.factorize(df[entity])
    period, periods = pd.factorize(df[time], sort=True)
    n, t = len(units), len(periods)
    counts = np.zeros((n, t), dtype=int)
    np.add.at(counts, (unit, period), 1)
    if (counts > 1).any():
        i, p = np.argwhere(counts > 1)[0]
        raise MethodIncompatibility(
            "sp.panel(method='chamberlain'): each unit can appear only once "
            f"in a period; {entity}={units[i]!r} has {counts[i, p]} rows in "
            f"{time}={periods[p]!r}.",
            recovery_hint="Aggregate or drop the repeated rows first.",
            diagnostics={"n_repeated_cells": int((counts > 1).sum())},
        )
    complete = int((counts == 1).all(axis=1).sum())
    if complete < n:
        raise MethodIncompatibility(
            "sp.panel(method='chamberlain') needs a balanced panel: the "
            "projection uses the regressors of every period, and "
            f"{n - complete} of {n} units miss at least one of the {t} "
            "periods (rows with missing values are not used).",
            recovery_hint="Pass balance=True to keep the "
            f"{complete} complete units, or use method='mundlak', whose "
            "slopes are the within estimates on an unbalanced panel too.",
            diagnostics={
                "n_units": n,
                "n_periods": t,
                "n_complete_units": complete,
            },
            alternative_functions=_ALTERNATIVES,
        )
    if t < 2:
        raise DataInsufficient(
            "sp.panel(method='chamberlain') needs at least two periods.",
            recovery_hint="A single cross-section is sp.regress.",
            diagnostics={"n_periods": t},
        )
    rows = np.empty((n, t), dtype=int)
    rows[unit, period] = np.arange(len(df))
    return BalancedPanel(rows, unit, list(periods))


def wide_columns(
    df: pd.DataFrame, indep_vars: List[str], layout: BalancedPanel
) -> Tuple[np.ndarray, List[str]]:
    """``x_i1 ... x_iT`` of every regressor (one row per unit) and names."""
    blocks, names = [], []
    for var in indep_vars:
        try:
            blocks.append(df[var].to_numpy(dtype=float)[layout.rows])
        except (TypeError, ValueError) as exc:
            raise MethodIncompatibility(
                f"sp.panel(method='chamberlain'): regressor {var!r} is not " "numeric.",
                recovery_hint=f"Write C({var}) in the formula for a factor.",
                diagnostics={"regressor": var, "dtype": str(df[var].dtype)},
            ) from exc
        names += [lambda_name(var, p) for p in layout.periods]
    return np.hstack(blocks), names


def between_rank(columns: np.ndarray) -> int:
    """Rank of unit-level ``columns`` once a constant is removed."""
    from .xt_tools import _scaled_rank

    return int(_scaled_rank(columns - columns.mean(axis=0), columns))


def require_between_df(n_units: int, rank: int) -> None:
    """The between regression on the projection columns and a constant needs
    a residual degree of freedom."""
    if n_units <= rank + 1:
        raise DataInsufficient(
            f"sp.panel(method='chamberlain'): {n_units} units are too few for "
            "a projection on the regressors of every period.",
            recovery_hint="Use method='mundlak' (one column per regressor), "
            "fewer regressors or fewer periods.",
            diagnostics={"n_units": n_units, "projection_rank": rank},
            alternative_functions=_ALTERNATIVES,
        )


def _omega(resid: np.ndarray, w: np.ndarray, robust: bool) -> np.ndarray:
    """Asymptotic variance of the reduced form, ordered period by period."""
    n = len(resid)
    phi_inv = np.linalg.inv(w.T @ w / n)
    if robust:
        scores = np.einsum("it,ip->itp", resid, w @ phi_inv).reshape(n, -1)
        return np.asarray(scores.T @ scores / n)
    return np.asarray(np.kron(resid.T @ resid / n, phi_inv))


def _whitener(omega: np.ndarray, robust: bool, n: int) -> np.ndarray:
    """Inverse Cholesky factor of ``omega``; refuses a singular one."""
    d = np.sqrt(np.diag(omega))
    ok = bool(np.all(np.isfinite(d)) and np.all(d > 0))
    if ok:
        eigen = np.linalg.eigvalsh(omega / np.outer(d, d))
        ok = bool(eigen[0] > 1e-11 * eigen[-1])
    if not ok:
        raise DataInsufficient(
            "sp.panel(method='chamberlain', cre_estimator='minimum_distance'): "
            f"the variance of the {len(omega)} reduced-form coefficients is "
            f"singular with {n} units.",
            recovery_hint=(
                "robust='nonrobust' needs far fewer units (its weight matrix "
                "has one free block of periods x periods); otherwise use "
                "cre_estimator='gls' or fewer regressors / periods."
                if robust
                else "Use cre_estimator='gls', or fewer regressors / periods."
            ),
            diagnostics={"n_units": n, "n_moments": len(omega)},
            alternative_functions=_ALTERNATIVES,
        )
    return np.asarray(np.linalg.inv(np.linalg.cholesky(omega)))


def fit_minimum_distance(
    y: np.ndarray,
    x: np.ndarray,
    x_names: List[str],
    w: np.ndarray,
    w_names: List[str],
    robust: bool,
    restricted_omega: bool,
    independent: Any,
) -> Dict[str, Any]:
    """Optimal minimum distance fit.

    ``y`` is N x T, ``x`` N x T x K and ``w`` the N x p block of linearly
    independent projection columns (with the constant). ``independent`` is
    ``panel_reg._independent_columns``.
    """
    n, t = y.shape
    p = w.shape[1]
    # an intercept for each period: everything in deviations from it
    y_mean, x_mean, w_mean = y.mean(axis=0), x.mean(axis=0), w.mean(axis=0)
    yc, xc = y - y_mean, x - x_mean
    scale = np.sqrt(((w - w_mean) ** 2).mean(axis=0))
    wc = (w - w_mean) / scale

    pi = _lstsq(wc, yc, rcond=None)[0].T  # T x p
    resid = yc - wc @ pi.T
    # x_it = C_t w_i exactly: the regressors are columns of w
    coef_x = _lstsq(wc, xc.reshape(n, -1), rcond=None)[0]
    coef_x = coef_x.reshape(p, t, -1).transpose(1, 0, 2)  # T x p x K
    largest = np.abs(coef_x).max(axis=(0, 1), keepdims=True)
    coef_x = np.where(np.abs(coef_x) < 1e-12 * largest, 0.0, coef_x)
    restrict = np.hstack([coef_x.reshape(t * p, -1), np.tile(np.eye(p), (t, 1))])
    names = [*x_names, *w_names]
    kept = independent(restrict, names)
    restrict = restrict[:, [names.index(k) for k in kept]]

    white = _whitener(_omega(resid, wc, robust), robust, n)
    q, r = np.linalg.qr(white @ restrict)
    theta = np.linalg.solve(r, q.T @ (white @ pi.ravel()))
    gap = pi.ravel() - restrict @ theta
    # The intercepts are free, so they do not move theta; but under the
    # heteroskedastic weight their moments are correlated with the slopes'
    # and take up part of the gap (as in a gmm with the constants in it).
    level = y_mean
    if robust:
        z = wc @ np.linalg.inv(wc.T @ wc / n)
        cross = np.einsum("is,it,ip->stp", resid, resid, z).reshape(t, -1) / n
        level = y_mean - cross @ white.T @ (white @ gap)
    if restricted_omega:
        implied = (restrict @ theta).reshape(t, p)
        white = _whitener(_omega(yc - wc @ implied.T, wc, robust), robust, n)
        r = np.linalg.qr(white @ restrict)[1]
    r_inv = np.linalg.inv(r)
    cov = r_inv @ r_inv.T / n
    distance = float(n * np.sum((white @ gap) ** 2))

    fitted = level + wc @ (restrict @ theta).reshape(t, p).T
    # back to the units of the projection columns
    unit = np.array(
        [1.0 if k in x_names else 1.0 / scale[w_names.index(k)] for k in kept]
    )
    theta = theta * unit
    cov = cov * np.outer(unit, unit)
    is_x = np.array([k in x_names for k in kept])
    x_at = [x_names.index(k) for k in kept if k in x_names]
    w_at = [w_names.index(k) for k in kept if k not in x_names]
    intercepts = (
        level - x_mean[:, x_at] @ theta[is_x] - float(w_mean[w_at] @ theta[~is_x])
    )
    return {
        "names": kept,
        "theta": theta,
        "cov": cov,
        "pi": pi / scale,
        "fitted": fitted,
        "residuals": y - fitted,
        "intercepts": intercepts,
        "chi2": distance,
        "df": int(t * p - len(kept)),
    }


def few_units_messages(
    n: int, t: int, p: int, df: int, robust: bool, restricted_omega: bool
) -> List[str]:
    """What an estimated weight does to the inference with few units.

    ``p`` projection columns, ``t`` periods, ``df`` restrictions. The weight
    has a ``t x t`` block (``robust=False``) or ``t * p`` moments. In
    simulations of a true model with normal errors (400 to 1,000 samples, 24
    designs) the ratio of the standard error to the standard deviation was
    close to ``1 - (t - 1) / (n - p - 1)`` for the former; for the latter
    it passed 0.9 at about ten units per moment. The size of the test with
    the variance of the weight followed ``chi2(df)`` inflated by
    ``n / (n - m - 1)``, ``m`` being ``p + t`` or ``t * p``; with the
    variance at the restricted residuals it stayed at or below 6%.
    """
    who = "sp.panel(cre_estimator='minimum_distance')"
    out = []
    left = n - p - 1
    few_for_plain = left < 10 * (t - 1)
    if robust and n < 10 * t * p:
        other = "" if few_for_plain else "robust='nonrobust' or "
        out.append(
            f"{who}, robust='robust': the weight matrix estimates the variance "
            f"of {t * p} coefficients from {n} units. With fewer than ten units "
            "per coefficient the standard errors are too small (coverage of 95% "
            "intervals was 78% with 3 units per coefficient in simulations). "
            f"Prefer {other}cre_estimator='gls'."
        )
    elif not robust and few_for_plain:
        out.append(
            f"{who}: {n} units leave {left} degrees of freedom to estimate the "
            f"{t} x {t} weight matrix after {p} projection columns. With fewer "
            f"than {10 * (t - 1)} the standard errors are too small, here by "
            f"about {min(100.0 * (t - 1) / left, 99.0):.0f}%. "
            "Prefer cre_estimator='gls'."
        )
    if not restricted_omega:
        spare = n - (t * p if robust else p + t) - 1
        size = 1.0
        if spare > 0:
            size = float(stats.chi2.sf(stats.chi2.ppf(0.95, df) * spare / n, df))
        if size > 0.10:
            out.append(
                f"{who}, ssc='stata': with {n} units the chi-square test of the "
                f"{df} restrictions rejects a true model in about "
                f"{100 * size:.0f}% of samples at the 5% level, because it uses "
                "the variance at the unrestricted residuals. Omit ssc= for the "
                "test of R plm::piest, which keeps its size."
            )
    return out


def projection_predict(result: Any, new: pd.DataFrame, what: str) -> np.ndarray:
    """``x'b`` on new data, with the projection columns built from the rows
    of each unit in the periods of the fit."""
    if what not in ("mean", "link"):
        raise MethodIncompatibility(
            f"predict(what={what!r}) on new data is not available after "
            "method='chamberlain'.",
            recovery_hint="Use what='mean', or sp.lincom for the standard "
            "error of a linear combination.",
            diagnostics={"what": what},
        )
    slopes = list(result._indep_vars)
    entity, time = result._entity, result._time
    missing = [c for c in (entity, time, *slopes) if c not in new.columns]
    if missing:
        raise MethodIncompatibility(
            f"Prediction data missing column(s): {missing}",
            recovery_hint="Pass the entity and time columns and every "
            "regressor. For a transformed term (np.log(x), C(g)) build the "
            "column first and refit on it.",
            diagnostics={"missing_columns": missing},
        )
    params = {str(k): float(v) for k, v in zip(result.params.index, result.params)}
    labels = np.array([period_label(p) for p in new[time]], dtype=object)
    if pd.DataFrame({"i": new[entity].to_numpy(), "t": labels}).duplicated().any():
        raise MethodIncompatibility(
            "predict(): a unit has more than one row in a period.",
            recovery_hint="Aggregate or drop the repeated rows first.",
        )
    out = np.full(len(new), params.get("Intercept", params.get("const", 0.0)))
    for var in slopes:
        x = new[var].to_numpy(dtype=float)
        out = out + params.get(var, 0.0) * x
        for period in result.model_info["projection_periods"]:
            name = lambda_name(var, period)
            if name not in params:  # collinear with the others
                continue
            at = labels == period
            source = pd.Series(x[at], index=pd.Index(new[entity].to_numpy()[at]))
            value = source.reindex(new[entity].to_numpy()).to_numpy()
            if np.isnan(value).any():
                n_units = int(new[entity][np.isnan(value)].nunique())
                raise MethodIncompatibility(
                    f"predict(): {n_units} unit(s) have no value of {var!r} in "
                    f"period {period}, which the projection uses.",
                    recovery_hint="Pass every period of the fit for each unit.",
                    diagnostics={"regressor": var, "n_units": n_units},
                )
            out = out + params[name] * value
    intercepts = result.model_info.get("period_intercepts")
    if intercepts is not None:
        unknown = sorted(set(labels) - set(intercepts))
        if unknown:
            raise MethodIncompatibility(
                f"predict(): the fit has no intercept for period(s) {unknown}.",
                recovery_hint="Predict within the periods of the fit, or use "
                "cre_estimator='gls'.",
                diagnostics={"periods": unknown},
            )
        out = out + np.array([intercepts[k] for k in labels])
    return np.asarray(out, dtype=float)
