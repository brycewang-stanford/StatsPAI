"""
Inverse Probability of Censoring Weights (IPCW).

IPCW re-weights non-censored observations to recover the distribution
that would have been observed without informative censoring. Combined
with standard estimators (Cox, pooled logistic, g-computation) it
restores consistency under the assumption of *conditional independent
censoring* given measured covariates.

References
----------
* Robins & Finkelstein (2000). "Correcting for Noncompliance and
  Dependent Censoring in an AIDS Clinical Trial with IPCW Log-Rank
  Tests."
* Hernan & Robins. *Causal Inference: What If* (Chapter 17). [@robins2000correcting]
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import pandas as pd

from .._input_validation import check_columns
from .._result_serialize import ResultProtocolMixin
from ..core._linalg import lstsq as _lstsq
from ..exceptions import DataInsufficient, MethodIncompatibility


@dataclass
class IPCWResult(ResultProtocolMixin):
    """Result of an IPCW fit.

    Attributes
    ----------
    weights : np.ndarray
        Per-observation IPC weights, one per input row (uncensored obs only;
        censored rows receive weight 0 by convention but are returned for
        alignment). Rows dropped for a missing value carry NaN.
    stabilized : bool
        Whether stabilized weights are reported.
    summary_stats : dict
        Basic diagnostics — mean, max, share above common thresholds.
    method : str
        Nuisance model used for the censoring hazard.
    n_dropped_missing : int
        Rows left out of the fit because the time, the event indicator or a
        covariate it uses is missing.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> n = 200
    >>> age = rng.normal(50, 10, n)
    >>> biomarker = rng.normal(0, 1, n)
    >>> p = 1.0 / (1.0 + np.exp(-(0.5 - 0.5 * biomarker)))
    >>> df = pd.DataFrame({
    ...     "time": rng.exponential(5, n),
    ...     "event": rng.binomial(1, p),
    ...     "age": age,
    ...     "biomarker": biomarker,
    ... })
    >>> res = sp.ipcw(df, time="time", event="event",
    ...               censor_covariates=["age", "biomarker"])
    >>> isinstance(res, sp.IPCWResult)
    True
    >>> diag = res.diagnose()        # weight diagnostics table
    >>> list(diag.columns)
    ['metric', 'value']
    """

    weights: np.ndarray
    stabilized: bool
    summary_stats: dict
    method: str
    fitted_hazards: np.ndarray = field(default_factory=lambda: np.empty(0))
    n_dropped_missing: int = 0

    def diagnose(self) -> pd.DataFrame:
        """Common weight diagnostics — flags extreme IPCW values."""
        w = self.weights
        w = w[np.isfinite(w) & (w > 0)]
        out = pd.DataFrame(
            {
                "metric": [
                    "n_obs",
                    "mean",
                    "sd",
                    "min",
                    "max",
                    "share > 10",
                    "share > 20",
                    "effective_sample_size",
                ],
                "value": [
                    int(w.size),
                    float(w.mean()) if w.size else np.nan,
                    float(w.std(ddof=1)) if w.size > 1 else np.nan,
                    float(w.min()) if w.size else np.nan,
                    float(w.max()) if w.size else np.nan,
                    float((w > 10).mean()) if w.size else np.nan,
                    float((w > 20).mean()) if w.size else np.nan,
                    float(w.sum() ** 2 / (w**2).sum()) if w.size else np.nan,
                ],
            }
        )
        return out


def ipcw(
    data: pd.DataFrame,
    time: str,
    event: str,
    censor_covariates: Sequence[str],
    treatment_covariates: Sequence[str] | None = None,
    stabilize: bool = True,
    method: str = "pooled_logistic",
    truncate: tuple[float, float] | None = (0.01, 0.99),
) -> IPCWResult:
    """Compute inverse probability of censoring weights.

    Parameters
    ----------
    data : pd.DataFrame
        Long-format (person-time) or wide-format (one row per subject)
        dataframe. For pooled logistic pathway use long format with
        columns ``(id, t, time, event, ...)``.
    time : str
        Follow-up time column.
    event : str
        Event indicator — 1 if event, 0 if censored (administrative or
        informative), right-censored at ``time``. Must be 0/1 (integer,
        float or boolean); any other value raises ``MethodIncompatibility``
        (until 1.42 it was truncated to an integer silently).
    censor_covariates : list[str]
        Covariates predicting censoring.
    treatment_covariates : list[str], optional
        Extra covariates used for the numerator of stabilized weights
        (usually baseline / pre-treatment only).
    stabilize : bool, default True
        Return stabilized weights
        :math:`sw_i = \\hat P(C=0 \\mid V) / \\hat P(C=0 \\mid V, L)`.
    method : {"pooled_logistic", "cox_ph"}, default "pooled_logistic"
        Nuisance model for being uncensored.

        * ``"pooled_logistic"``: a logistic regression of the observed
          indicator ``event == 1`` on the covariates, row by row. It uses
          no time information, so it is the inverse probability of an
          *observed outcome* (complete-case IPW), not a hazard model; for
          person-time data with a per-interval censoring indicator build
          the cumulative product yourself or use ``sp.target_trial``.
        * ``"cox_ph"``: one row per subject. A Cox model (Breslow ties) is
          fitted to the censoring times (``event == 0`` as the "event")
          and each subject gets ``1 / S_C(T_i- | X_i)`` with the Breslow
          baseline cumulative hazard -- the standard IPCW. With
          ``stabilize=True`` the numerator is the same Cox model on
          ``treatment_covariates`` (the Nelson-Aalen marginal ``S_C`` when
          none are given). Matches ``survival::coxph(ties = "breslow")``
          with ``basehaz(centered = FALSE)``.
    truncate : tuple[float, float] | None, default (0.01, 0.99)
        Truncate the uncensored rows' weights at these quantiles to curb
        extreme values (Cole & Hernan 2008). ``None`` disables truncation.

    Returns
    -------
    IPCWResult
        Censored rows (``event == 0``) carry weight 0; the summary
        statistics are over the uncensored rows. Rows with a missing time,
        event or covariate (``treatment_covariates`` only when
        ``stabilize=True``) are left out of the fit with a warning, carry a
        NaN weight, and are counted in ``n_dropped_missing``, as
        ``sp.cox`` and the other survival estimators drop them. (Before 1.41
        one missing covariate made every weight NaN.) (Before 1.29 censored
        rows received the same nonzero weight formula as uncensored ones,
        contrary to this documented convention, and ``method="cox_ph"``
        raised a broadcasting error for more than one covariate and
        accumulated the baseline hazard in data order rather than time
        order.)

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> n = 200
    >>> biomarker = rng.normal(0, 1, n)
    >>> p = 1.0 / (1.0 + np.exp(-(0.5 - 0.5 * biomarker)))
    >>> df = pd.DataFrame({
    ...     "time": rng.exponential(5, n),
    ...     "event": rng.binomial(1, p),
    ...     "age": rng.normal(50, 10, n),
    ...     "biomarker": biomarker,
    ... })
    >>> res = sp.ipcw(df, time="time", event="event",
    ...               censor_covariates=["age", "biomarker"])
    >>> bool(res.stabilized)
    True
    >>> sorted(res.summary_stats)
    ['effective_sample_size', 'max', 'mean', 'min']
    """
    numerator_cols = list(treatment_covariates) if treatment_covariates else []
    check_columns(
        data,
        {
            "time": time,
            "event": event,
            "censor_covariates": list(censor_covariates),
            "treatment_covariates": numerator_cols or None,
        },
        function="sp.ipcw",
    )

    # Listwise deletion over the columns this fit uses, as sp.cox does. One
    # missing covariate used to turn the logit / Cox fit, and so every
    # weight, into NaN. Dropped rows keep their place with a NaN weight.
    used = [time, event] + list(censor_covariates)
    if stabilize:
        used += numerator_cols
    used = list(dict.fromkeys(used))
    complete = data[used].notna().all(axis=1).to_numpy()
    data_in = data
    n_input = len(data)
    n_dropped = int(n_input - complete.sum())
    if n_dropped:
        if n_dropped == n_input:
            raise DataInsufficient(
                f"sp.ipcw: every row has a missing value in {used}.",
                recovery_hint="Impute or drop the missing values first.",
                diagnostics={"n_rows": n_input, "columns": used},
            )
        warnings.warn(
            f"sp.ipcw: dropped {n_dropped} row(s) with a missing value in "
            f"{used}; their weights are NaN.",
            UserWarning,
            stacklevel=2,
        )
        data = data.iloc[np.flatnonzero(complete)]

    n = len(data)
    t = data[time].to_numpy(dtype=float)
    ev = data[event].to_numpy()
    try:
        ev_f = ev.astype(float)
    except (TypeError, ValueError) as exc:
        raise MethodIncompatibility(
            f"sp.ipcw: event column {event!r} must be 0/1 or boolean.",
            recovery_hint="Code the event indicator as 1 (event) / 0 " "(censored).",
            diagnostics={"event": event, "dtype": str(data[event].dtype)},
        ) from exc
    bad = ~np.isin(ev_f, (0.0, 1.0))
    if bad.any():
        # astype(int) used to truncate silently: 2.0 -> 2 (neither event nor
        # censored), 0.5 -> 0 (censored).
        raise MethodIncompatibility(
            f"sp.ipcw: event column {event!r} must be 0/1 or boolean; "
            f"{int(bad.sum())} row(s) hold other values, e.g. "
            f"{sorted(set(ev_f[bad].tolist()))[:5]}.",
            recovery_hint="Code the event indicator as 1 (event) / 0 "
            "(censored); competing or multi-state codes need to be collapsed "
            "to this binary indicator first.",
            diagnostics={"event": event, "n_invalid": int(bad.sum())},
        )
    d = ev_f.astype(int)
    X = data[list(censor_covariates)].to_numpy(dtype=float)
    X = np.column_stack([np.ones(n), X])

    if method == "pooled_logistic":
        beta = _fit_logit(_censor_indicator(d), X)
        eta = X @ beta
        p_uncensored_cond = _sigmoid(eta)
    elif method == "cox_ph":
        p_uncensored_cond = _cox_uncensored_survival(t, d, X[:, 1:])
    else:
        raise ValueError(
            "method must be 'pooled_logistic' or 'cox_ph', got " f"{method!r}."
        )

    p_uncensored_cond = np.clip(p_uncensored_cond, 1e-8, 1.0)

    if stabilize:
        if treatment_covariates:
            V_raw = data[list(treatment_covariates)].to_numpy(dtype=float)
        else:
            V_raw = np.zeros((n, 0))
        if method == "cox_ph":
            p_uncensored_marg = _cox_uncensored_survival(t, d, V_raw)
        else:
            V = np.column_stack([np.ones(n), V_raw])
            beta_num = _fit_logit(_censor_indicator(d), V)
            p_uncensored_marg = _sigmoid(V @ beta_num)
        p_uncensored_marg = np.clip(p_uncensored_marg, 1e-8, 1.0)
        w = p_uncensored_marg / p_uncensored_cond
    else:
        w = 1.0 / p_uncensored_cond

    # Censored rows contribute nothing to the weighted (complete-case)
    # analysis. The line here used to read ``np.where(d == 1, w, w)``.
    observed = d == 1
    w = np.where(observed, w, 0.0)

    if truncate is not None and observed.any():
        lo, hi = np.quantile(w[observed], list(truncate))
        w = np.where(observed, np.clip(w, lo, hi), 0.0)

    wo = w[observed]
    summary = {
        "mean": float(np.mean(wo)) if wo.size else float("nan"),
        "max": float(np.max(wo)) if wo.size else float("nan"),
        "min": float(np.min(wo)) if wo.size else float("nan"),
        "effective_sample_size": (
            float(wo.sum() ** 2 / (wo**2).sum()) if wo.size else float("nan")
        ),
    }

    hazards = 1.0 - p_uncensored_cond
    if n_dropped:
        w_full = np.full(n_input, np.nan)
        w_full[complete] = w
        h_full = np.full(n_input, np.nan)
        h_full[complete] = hazards
        w, hazards = w_full, h_full

    _result = IPCWResult(
        weights=w,
        stabilized=stabilize,
        summary_stats=summary,
        method=method,
        fitted_hazards=hazards,
        n_dropped_missing=n_dropped,
    )
    try:
        from ..output._lineage import attach_provenance as _attach_prov

        _attach_prov(
            _result,
            function="sp.censoring.ipcw",
            params={
                "time": time,
                "event": event,
                "censor_covariates": list(censor_covariates),
                "treatment_covariates": (
                    list(treatment_covariates) if treatment_covariates else None
                ),
                "stabilize": stabilize,
                "method": method,
                "truncate": list(truncate) if truncate else None,
            },
            data=data_in,
            overwrite=False,
        )
    except Exception:  # pragma: no cover
        pass
    return _result


def _censor_indicator(event: np.ndarray) -> np.ndarray:
    """Return 1 if NOT censored (event or still at risk), 0 if censored."""
    return np.asarray((event == 1).astype(float))


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -35, 35)
    return np.asarray(1.0 / (1.0 + np.exp(-z)))


def _fit_logit(
    y: np.ndarray, X: np.ndarray, max_iter: int = 50, tol: float = 1e-8
) -> np.ndarray:
    """Plain Newton-Raphson IRLS logistic regression; no external deps."""
    from ..core._units import column_sizes

    size = column_sizes(X)  # the stopping rule is absolute
    X = X / size
    n, p = X.shape
    beta = np.zeros(p)
    for _ in range(max_iter):
        eta = X @ beta
        mu = _sigmoid(eta)
        W = mu * (1.0 - mu) + 1e-8
        gradient = X.T @ (y - mu)
        H = -(X.T * W) @ X
        try:
            step = np.linalg.solve(H, gradient)
        except np.linalg.LinAlgError:
            step = _lstsq(H, gradient, rcond=None)[0]
        beta_new = beta - step
        if np.max(np.abs(beta_new - beta)) < tol:
            beta = beta_new
            break
        beta = beta_new
    return np.asarray(beta / size)


def _cox_uncensored_survival(t: np.ndarray, d: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Cox model for the censoring time; returns ``S_C(t_i- | x_i)``.

    Censoring (``d == 0``) is the event. Coefficients maximise the Breslow
    partial likelihood (Newton-Raphson); the baseline cumulative hazard is
    Breslow's ``H0(s) = sum_{censoring times u <= s} 1 / sum_{t_l >= u}
    exp(x_l b)`` and the survival is taken just before ``t_i``, so a
    subject's own censoring does not enter its weight. With no covariates
    this is the Nelson-Aalen estimator of the censoring distribution.
    """
    t = np.asarray(t, dtype=float)
    X = np.asarray(X, dtype=float).reshape(len(t), -1)
    n, p = X.shape
    ce = (np.asarray(d) == 0).astype(float)

    order = np.argsort(t, kind="mergesort")
    ts, Xs, ces = t[order], X[order], ce[order]
    # Risk sets: rows with t_l >= t_i. With ties, all tied rows share the
    # risk set that starts at the first of them (Breslow).
    first_at = np.searchsorted(ts, ts, side="left")

    beta = np.zeros(p)
    if p:
        for _ in range(100):
            r = np.exp(np.clip(Xs @ beta, -700, 700))
            S0 = np.cumsum(r[::-1])[::-1][first_at]
            S1 = np.cumsum((Xs * r[:, None])[::-1], axis=0)[::-1][first_at]
            S2 = np.cumsum(
                (Xs[:, :, None] * Xs[:, None, :] * r[:, None, None])[::-1], axis=0
            )[::-1][first_at]
            ev = ces == 1
            xbar = S1[ev] / S0[ev, None]
            score = (Xs[ev] - xbar).sum(axis=0)
            info = (S2[ev] / S0[ev, None, None]).sum(axis=0) - np.einsum(
                "ij,ik->jk", xbar, xbar
            )
            step = np.linalg.solve(info, score)
            beta = beta + step
            if np.max(np.abs(step)) < 1e-12:
                break

    r = np.exp(np.clip(Xs @ beta, -700, 700))
    S0 = np.cumsum(r[::-1])[::-1][first_at]
    # Breslow increments at censoring times, then H0 just before each t_i.
    inc = np.where(ces == 1, 1.0 / S0, 0.0)
    H_cum = np.cumsum(inc)
    # H0(t_i-) = sum of increments at censoring times strictly below t_i.
    H_before = np.concatenate([[0.0], H_cum])[first_at]
    surv_sorted = np.exp(-H_before * np.exp(np.clip(Xs @ beta, -700, 700)))
    out = np.empty(n)
    out[order] = surv_sorted
    return np.asarray(out)
