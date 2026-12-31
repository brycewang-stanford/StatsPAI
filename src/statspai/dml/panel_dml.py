"""
Long-panel Double/Debiased ML for static panel models with fixed effects
(Clarke & Polselli 2025, simplified).

Estimates the causal effect of a (continuous or binary) treatment on an
outcome from panel data while (i) absorbing unit and optional time
fixed effects, (ii) debiasing high-dimensional covariate controls via
cross-fit ML nuisance learners, and (iii) reporting cluster-robust
standard errors at the unit level.

Use this when:

- Your dataset is panel (repeated observations per unit).
- You want unit (and optionally time) FE to absorb time-invariant
  unobservables — but also have high-dimensional covariates X_it whose
  confounding you would not trust a linear control to remove.
- Assumption: *homogeneous* causal effect β (PLR) within the FE
  demeaned outcome.

This does NOT do:

- Time-varying confounders in the Robins 1986 sense — when the treatment
  moves the state that drives later treatment, this estimator is not
  merely inefficient but wrong. Use :func:`sp.dynamic_dml`
  (Lewis & Syrgkanis 2021: per-period sequence effects with a joint
  covariance and optional heterogeneity), or :func:`sp.msm` /
  :func:`sp.gformula` / :func:`sp.ltmle` for the population-average
  regime contrasts.
- Heterogeneous CATE in panels — see :func:`sp.causal_forest` with unit
  FE pre-residualisation, or :func:`sp.dynamic_dml` when the treatment is
  a sequence.

Model
-----
.. math::

   Y_{it} &= \\alpha_i + \\lambda_t + \\beta D_{it} + g(X_{it}) + \\varepsilon_{it} \\\\
   D_{it} &= \\alpha_i^D + \\lambda_t^D + m(X_{it}) + v_{it}

Within-transform :math:`\\tilde Y, \\tilde D, \\tilde X` (subtract unit
means; optionally also time means), then run cross-fit PLR on the
within-transformed data with folds that **split units** (not
observations) so that no unit appears in both a nuisance-training set
and the corresponding scoring set.

Standard error: cluster-robust at the unit level (Liang-Zeger 1986)
using the DML score residuals.

References
----------
Clarke, P. S. & Polselli, A. (2025).
"Double Machine Learning for Static Panel Models with Fixed Effects."
*The Econometrics Journal*, 29(1), 69-86. DOI 10.1093/ectj/utaf011
(arXiv:2312.08174). [@clarke2025double]

Chernozhukov, V., Chetverikov, D., Demirer, M., Duflo, E., Hansen, C.,
Newey, W. & Robins, J. (2018).
"Double/Debiased Machine Learning for Treatment and Structural
Parameters." *Econometrics Journal*, 21(1), C1-C68. [@chernozhukov2018double]

Cameron, A.C. & Miller, D.L. (2015).
"A Practitioner's Guide to Cluster-Robust Inference."
*Journal of Human Resources*, 50(2), 317-372. [@cameron2015practitioner]
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, List, Optional

import numpy as np
import pandas as pd

from .._aliases import accepts_aliases
from .._deferred import stats
from .._input_validation import missing_named_columns, without_zero_weights
from .._result_serialize import ResultProtocolMixin
from ..core._covariates import expands_categorical_covariates as _expands_categorical
from ..core._learners import learner_class_name
from ..exceptions import (
    ColumnNotFound,
    DataInsufficient,
    MethodIncompatibility,
    NumericalInstability,
)

__all__ = ["DMLPanelResult", "dml_panel"]


def _column_list(columns: Any, label: str) -> list[str]:
    if isinstance(columns, str):
        out = [columns]
    else:
        try:
            out = list(columns)
        except TypeError as exc:
            raise MethodIncompatibility(
                f"`{label}` must be a column name or a sequence of column names.",
                recovery_hint=f"Pass {label}='x' or {label}=['x1', 'x2'].",
                diagnostics={"argument": label, "type": type(columns).__name__},
            ) from exc
    bad = [c for c in out if not isinstance(c, str) or not c]
    if bad:
        raise MethodIncompatibility(
            f"`{label}` must contain non-empty column-name strings.",
            recovery_hint=f"Check `{label}` before calling dml_panel.",
            diagnostics={"argument": label, "bad_values": [repr(c) for c in bad]},
        )
    return out


def _require_column_name(name: Any, label: str) -> None:
    if not isinstance(name, str) or not name:
        raise MethodIncompatibility(
            f"`{label}` must be a non-empty column-name string.",
            recovery_hint=(
                f"Pass the name of an existing DataFrame column for `{label}`."
            ),
            diagnostics={"argument": label, "value": repr(name)},
        )


@dataclass
class DMLPanelResult(ResultProtocolMixin):
    """Output of :func:`dml_panel`.

    Attributes
    ----------
    estimate : float
        Debiased treatment effect β̂.
    se : float
        Cluster-robust SE at the unit level.
    ci_lower, ci_upper : float
    p_value : float
    t_stat : float
    n_units : int
    n_obs : int
    n_folds : int
    include_time_fe : bool
    ml_g_name : str
        Short name of the outcome nuisance learner.
    ml_m_name : str
        Short name of the treatment nuisance learner.
    method : str
        Always ``"dml_panel"``.
    diagnostics : dict
        Populated with ``{'y_resid_std', 'd_resid_std', 'corr_yd_resid',
        'within_r2', 'omega_cluster'}``.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> rows = []
    >>> for i in range(50):
    ...     alpha_i = rng.normal()
    ...     for t in range(5):
    ...         x1, x2 = rng.normal(), rng.normal()
    ...         union = 0.4 * x1 + alpha_i + rng.normal()
    ...         lw = (0.8 * union + x1 + 0.5 * x2 + alpha_i
    ...               + 0.1 * t + rng.normal())
    ...         rows.append({'pid': i, 'year': t, 'log_wage': lw,
    ...                      'union': union, 'exper': x1, 'educ': x2})
    >>> df = pd.DataFrame(rows)
    >>> res = sp.dml_panel(df, y='log_wage', treat='union',
    ...                    covariates=['exper', 'educ'], unit='pid',
    ...                    time='year', include_time_fe=True, n_folds=3)
    >>> isinstance(res, sp.DMLPanelResult)
    True
    >>> res.method
    'dml_panel'
    """

    estimate: float
    se: float
    ci_lower: float
    ci_upper: float
    p_value: float
    t_stat: float
    n_units: int
    n_obs: int
    n_folds: int
    include_time_fe: bool
    ml_g_name: str
    ml_m_name: str
    method: str = "dml_panel"
    diagnostics: dict = field(default_factory=dict)
    alpha: float = 0.05

    def summary(self) -> str:
        from ..core._critical import level_label

        label = f"{level_label(self.alpha)} CI"
        ci = f"[{self.ci_lower:+.4f}, {self.ci_upper:+.4f}]"
        tfe = "Y" if self.include_time_fe else "N"
        return (
            "Long-panel Double/Debiased ML\n" + "=" * 62 + "\n"
            f"  n units      : {self.n_units}\n"
            f"  n obs        : {self.n_obs}\n"
            f"  n folds      : {self.n_folds}\n"
            f"  unit FE      : Y        time FE: {tfe}\n"
            f"  ml_g (outcome): {self.ml_g_name}\n"
            f"  ml_m (treat)  : {self.ml_m_name}\n"
            "\n"
            f"  β (causal)   : {self.estimate:+.4f}   "
            f"cluster-SE = {self.se:.4f}\n"
            f"  t-stat       : {self.t_stat:+.3f}\n"
            f"  {label:<13}: {ci}\n"
            f"  p-value      : {self.p_value:.4g}"
        )


def _default_outcome_learner() -> Any:
    """Gradient boosting for g(X) — same convention as sp.dml PLR."""
    from sklearn.ensemble import GradientBoostingRegressor

    from ..core._unit_learners import tree_units

    return tree_units(
        GradientBoostingRegressor(
            n_estimators=200,
            max_depth=3,
            learning_rate=0.05,
            random_state=0,
        )
    )


def _default_treatment_learner() -> Any:
    """Gradient boosting regressor for m(X̃) ≈ E[D̃ | X̃].

    PLR-with-FE residualises D against the within-transformed covariates,
    so the nuisance is **always** a regressor — even when raw D is
    binary, the within transform produces a continuous D̃ ∈ ℝ. Fitting
    a classifier on (X̃, raw-D) mixes scales (classifier on demeaned
    features, raw {0,1} target) and produces a propensity that has no
    well-defined relationship to E[D̃ | X̃]; this used to be the
    ``binary_treatment=True`` path and was incorrect.
    """
    from sklearn.ensemble import GradientBoostingRegressor

    from ..core._unit_learners import tree_units

    return tree_units(
        GradientBoostingRegressor(
            n_estimators=200,
            max_depth=3,
            learning_rate=0.05,
            random_state=0,
        )
    )


def _group_mean(v: np.ndarray, idx: np.ndarray, w: Optional[np.ndarray]) -> np.ndarray:
    if w is None:
        _ret: np.ndarray = pd.Series(v).groupby(idx).transform("mean").to_numpy()
        return _ret
    num = pd.Series(v * w).groupby(idx).transform("sum").to_numpy()
    den = pd.Series(w).groupby(idx).transform("sum").to_numpy()
    _ret = num / den
    return _ret


def _within_transform(
    values: np.ndarray,
    unit_idx: np.ndarray,
    time_idx: Optional[np.ndarray] = None,
    sample_weight: Optional[np.ndarray] = None,
    tol: float = 1e-13,
    max_iter: int = 10_000,
) -> np.ndarray:
    """Residual of ``values`` after absorbing unit (and time) effects.

    One-way: subtract the (weighted) unit mean. Two-way: the residual of
    the (weighted) least-squares projection on unit and time dummies,
    computed by alternating unit / time demeaning until the largest
    update is below ``tol`` times the scale of ``values`` (the method of
    alternating projections, as in ``fixest::demean``). On a balanced,
    unweighted panel one sweep is exact (``y - y_i. - y_.t + y_..``); on
    an unbalanced or weighted panel it is not.

    .. versionchanged:: 1.30.0
       The two-way transform previously stopped after one sweep, which
       leaves unit and time means in the residual on unbalanced panels.
    """
    v = values.astype(float).copy()
    w = None if sample_weight is None else np.asarray(sample_weight, dtype=float)
    v = v - _group_mean(v, unit_idx, w)
    if time_idx is None:
        return np.asarray(v)
    scale = max(float(np.max(np.abs(values))), 1.0)
    for _ in range(max_iter):
        step_t = _group_mean(v, time_idx, w)
        v = v - step_t
        step_u = _group_mean(v, unit_idx, w)
        v = v - step_u
        if max(np.max(np.abs(step_t)), np.max(np.abs(step_u))) < tol * scale:
            return np.asarray(v)
    raise NumericalInstability(
        "dml_panel: the two-way within transform did not converge.",
        recovery_hint="Check for units or periods with a single observation.",
        diagnostics={"max_iter": max_iter},
    )


def _cluster_se_from_psi(
    psi: np.ndarray,
    J: float,
    unit_ids: np.ndarray,
    sample_weight: Optional[np.ndarray] = None,
) -> tuple:
    """Cluster-robust SE for the (possibly weighted) DML orthogonal score.

    Unweighted formulation:
        ψ_{it} = (Ỹ_{it} - θ D̃_{it}) D̃_{it}
        Var(θ̂) ≈ J^{-2} · (1/n) · Σ_g (Σ_{i∈g} ψ_{it})²

    Weighted formulation (Liang-Zeger with weights w_{it}):
        Z-equation: Σ_{it} w_{it} ψ_{it}(θ̂) = 0
        J = Σ w_{it} ψ̇_{it} = -Σ w_{it} D̃²_{it}
        Var(θ̂) ≈ Σ_g (Σ_{i∈g} w_{it} ψ_{it})² / J²
    """
    n = len(psi)
    if sample_weight is None:
        s = pd.Series(psi).groupby(unit_ids).sum().to_numpy()
        omega = float(np.sum(s**2) / n)
        if abs(J) < 1e-12:
            return float("nan"), omega  # pragma: no cover
        var_theta = omega / (n * J**2)
        return float(np.sqrt(var_theta)), omega
    # Weighted version: J is now the *sum* (not mean) of w·d², and
    # the cluster sum aggregates w·ψ within unit.
    w = np.asarray(sample_weight, dtype=float)
    s = pd.Series(w * psi).groupby(unit_ids).sum().to_numpy()
    omega = float(np.sum(s**2))
    if abs(J) < 1e-12:
        return float("nan"), omega  # pragma: no cover
    var_theta = omega / (J**2)
    return float(np.sqrt(var_theta)), omega


@accepts_aliases(id="unit", weights="sample_weight")
@_expands_categorical("covariates")
def dml_panel(
    data: pd.DataFrame,
    y: str,
    treat: str,
    covariates: List[str],
    *,
    unit: str,
    time: Optional[str] = None,
    ml_g: Optional[Any] = None,
    ml_m: Optional[Any] = None,
    n_folds: int = 5,
    alpha: float = 0.05,
    include_time_fe: bool = False,
    binary_treatment: bool = False,
    seed: int = 0,
    sample_weight: Optional[Any] = None,
    fold_indices: Optional[Any] = None,
    small: bool = False,
) -> DMLPanelResult:
    """Long-panel Double/Debiased ML with unit FE and cluster-robust SE.

    Estimates β in

    .. math::

       Y_{it} = \\alpha_i + \\lambda_t + \\beta D_{it} + g(X_{it}) + \\varepsilon_{it}

    by (1) within-transforming ``y``, ``treat`` and ``covariates`` to
    absorb unit (and optionally time) fixed effects; (2) running
    cross-fit PLR on the demeaned data with folds that split *units*;
    (3) computing the Neyman-orthogonal score and cluster-robust SE at
    the unit level.

    Parameters
    ----------
    data : pd.DataFrame
        Long-format panel; must contain ``y``, ``treat``, all
        ``covariates``, ``unit``, and ``time`` (if given).
    y, treat : str
        Column names.
    covariates : list of str
        High-dimensional controls X_it.  Pass ``[]`` to fit a pure
        FE model with ML-free residuals.
    unit : str
        Unit identifier column.  Used both for FE absorption and
        cross-fit fold assignment.
    time : str, optional
        Time identifier column; required when ``include_time_fe=True``.
    ml_g, ml_m : sklearn-style estimators, optional
        Nuisance learners.  Default: GradientBoosting with 200 trees,
        depth 3, lr 0.05 — same convention as :func:`sp.dml` PLR.
    n_folds : int, default 5
        Cross-fit folds over units.  Must be >= 2 and <= n_units.
    alpha : float, default 0.05
    include_time_fe : bool, default False
        If True, also subtract time means (two-way within transform).
    binary_treatment : bool, default False
        **Deprecated.** Previously routed binary D through a classifier
        path that mixed within-demeaned features with raw {0,1} labels —
        the resulting propensity had no clean interpretation as
        :math:`E[\\tilde D_{it} \\mid \\tilde X_{it}]`. The flag is now
        ignored: :func:`dml_panel` always residualises the
        within-transformed D̃ with a regressor (PLR is agnostic to D's
        type, and within-transformed binary D is no longer binary). For
        DR-style ATE on binary D in panels, use
        :func:`sp.dml(..., model='irm')` with unit dummies in the
        covariate set, :func:`sp.etwfe`, or :func:`sp.callaway_santanna`.
        A :class:`DeprecationWarning` is emitted when this argument is
        passed; passing ``D ∈ {0,1}`` while ``binary_treatment=True`` is
        validated to catch incidental misuse.
    seed : int, default 0
        RNG seed for fold assignment.
    sample_weight : np.ndarray | pd.Series | str, optional
        Per-observation weights (e.g., survey/probability weights). Pass
        either a 1-D array of length ``len(data)`` or a column name in
        ``data``. The within transform becomes a *weighted* within
        transform (subtract weighted unit / time means), and the PLR
        moment + cluster-robust SE use weighted sums. Required if your
        survey design carries informative sampling probabilities.
    fold_indices : array-like or str, optional
        Explicit cross-fitting fold per row (a column name or a length-
        ``len(data)`` array), constant within unit. Overrides ``n_folds``
        and ``seed``; with a shared partition the estimate is reproducible
        across implementations (e.g. ``DoubleMLPLR`` with cluster splits).
    small : bool, default False
        Multiply the variance by ``G / (G - 1) (n - 1) / (n - 2)``, the factor
        of a regression of the residualised outcome on the residualised
        treatment and a constant with clustered errors. This is Stata's
        ``ddml estimate, vce(cluster unit)``; without it no finite-sample
        factor is applied.

        .. versionadded:: 1.62.0

    Returns
    -------
    :class:`DMLPanelResult`

    Notes
    -----
    The cluster-robust SE follows Liang-Zeger 1986 at the unit level
    (the coarser of the two dimensions): stacked scores are summed
    within unit before squaring.  This is the appropriate clustering
    level when shocks at higher frequencies than the unit are
    plausibly correlated (cf. Cameron-Miller 2015 §3.2).

    Identification requires *no* unobserved time-varying confounders —
    only time-invariant unit heterogeneity + high-dim observed X_it.
    Violations of strict exogeneity of D (e.g. dynamic-feedback) are
    not handled here; use :func:`sp.msm` or :func:`sp.gformula_ice`.

    .. versionchanged:: 1.62.0
        The learners built from ``None`` or a string do not depend on the units
        of the covariates (see :func:`dml`).

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> rows = []
    >>> for i in range(50):
    ...     alpha_i = rng.normal()  # time-invariant unit heterogeneity
    ...     for t in range(5):
    ...         x1, x2 = rng.normal(), rng.normal()
    ...         union = 0.4 * x1 + alpha_i + rng.normal()
    ...         lw = (0.8 * union + x1 + 0.5 * x2 + alpha_i
    ...               + 0.1 * t + rng.normal())
    ...         rows.append({'pid': i, 'year': t, 'log_wage': lw,
    ...                      'union': union, 'exper': x1, 'educ': x2})
    >>> df = pd.DataFrame(rows)
    >>> res = sp.dml_panel(
    ...     df, y='log_wage', treat='union',
    ...     covariates=['exper', 'educ'],
    ...     unit='pid', time='year', include_time_fe=True, n_folds=3,
    ... )
    >>> res.method
    'dml_panel'
    >>> print(res.summary())  # doctest: +SKIP
    """
    # ---- Input validation & bookkeeping --------------------------------
    if not isinstance(data, pd.DataFrame):
        raise MethodIncompatibility(
            "sp.dml_panel: `data` must be a pandas DataFrame",
            recovery_hint="Pass a long-format panel DataFrame.",
            diagnostics={"type": type(data).__name__},
        )
    for label, col in (("y", y), ("treat", treat), ("unit", unit)):
        _require_column_name(col, label)
    covariates = _column_list(covariates, "covariates")
    if not isinstance(n_folds, int) or isinstance(n_folds, bool) or n_folds < 2:
        raise MethodIncompatibility(
            f"n_folds must be >= 2; got {n_folds}",
            recovery_hint="Use at least two cross-fit folds.",
            diagnostics={"n_folds": n_folds},
        )
    if not np.isfinite(alpha) or not 0 < alpha < 1:
        raise MethodIncompatibility(
            f"sp.dml_panel: alpha must be between 0 and 1; got {alpha!r}.",
            recovery_hint="Pass a significance level such as alpha=0.05.",
            diagnostics={"alpha": alpha},
        )
    if not isinstance(small, bool):
        raise MethodIncompatibility(
            "small must be True or False",
            recovery_hint="Pass a boolean for `small`.",
            diagnostics={"small": small},
        )
    if not isinstance(include_time_fe, bool):
        raise MethodIncompatibility(
            "include_time_fe must be True or False",
            recovery_hint="Pass a boolean for `include_time_fe`.",
            diagnostics={"include_time_fe": include_time_fe},
        )
    if not isinstance(binary_treatment, bool):
        raise MethodIncompatibility(
            "binary_treatment must be True or False",
            recovery_hint="Pass a boolean for `binary_treatment`.",
            diagnostics={"binary_treatment": binary_treatment},
        )
    required = [y, treat, unit] + covariates
    if include_time_fe and time is None:
        raise MethodIncompatibility(
            "time must be provided when include_time_fe=True",
            recovery_hint="Pass `time='period_column'` or set include_time_fe=False.",
            diagnostics={"include_time_fe": include_time_fe},
        )
    if time is not None:
        _require_column_name(time, "time")
        required.append(time)
    missing = missing_named_columns(
        {
            "y": y,
            "treat": treat,
            "unit": unit,
            "time": time,
            "covariates": covariates,
        },
        data.columns,
    )
    if missing:
        raise ColumnNotFound.from_missing(missing, data.columns, context="dml_panel")
    if binary_treatment:
        import warnings  # pragma: no cover

        d_unique = pd.unique(data[treat].dropna())
        if not set(d_unique.tolist()).issubset({0, 1, 0.0, 1.0}):
            raise MethodIncompatibility(  # pragma: no cover
                "binary_treatment=True requires D ∈ {0, 1}; "
                f"saw {len(d_unique)} unique values: "
                f"{sorted(map(float, d_unique))[:10]}",
                recovery_hint="Set binary_treatment=False for continuous treatments.",
                diagnostics={"n_unique": int(len(d_unique))},
            )
        warnings.warn(  # pragma: no cover
            "dml_panel(binary_treatment=True) is deprecated and now a "
            "no-op: the previous classifier path on within-demeaned "
            "covariates was incorrect. The estimator now always uses a "
            "regressor on D̃ (PLR-with-FE; agnostic to D type). For "
            "DR-style ATE on binary D in panels, prefer "
            "sp.dml(..., model='irm') with unit dummies, sp.etwfe, or "
            "sp.callaway_santanna.",
            DeprecationWarning,
            stacklevel=2,
        )

    # Build the working frame including ``sample_weight`` so the dropna
    # mask aligns across (Y, D, X, unit, time, w).
    work = data[required].copy()
    if sample_weight is not None:
        if isinstance(sample_weight, str):
            if sample_weight not in data.columns:
                raise ColumnNotFound.from_missing(  # pragma: no cover
                    {"sample_weight": sample_weight},
                    data.columns,
                    context="dml_panel",
                    extra_hint="Or pass a weight array.",
                    extra_diagnostics={"sample_weight": sample_weight},
                )
            work["__sw__"] = data[sample_weight].astype(float).values
        else:
            arr = np.asarray(sample_weight, dtype=float)
            if arr.ndim != 1 or len(arr) != len(data):
                raise MethodIncompatibility(  # pragma: no cover
                    f"sample_weight must be 1-D of length {len(data)}; "
                    f"got shape {arr.shape}",
                    recovery_hint="Pass one numeric weight per row in `data`.",
                    diagnostics={
                        "expected_length": int(len(data)),
                        "shape": tuple(arr.shape),
                    },
                )
            work["__sw__"] = arr
        work["__sw__"] = without_zero_weights(
            work["__sw__"],
            function="dml_panel",
            label="sample_weight",
            say_missing=True,
        )
    if fold_indices is not None:
        if isinstance(fold_indices, str):
            if fold_indices not in data.columns:
                raise ColumnNotFound.from_missing(
                    {"fold_indices": fold_indices},
                    data.columns,
                    message=f"fold_indices column '{fold_indices}' not in data",
                    extra_hint="Or pass an array of fold labels.",
                )
            work["__fold__"] = data[fold_indices].to_numpy()
        else:
            fi_arr = np.asarray(fold_indices)
            if fi_arr.ndim != 1 or len(fi_arr) != len(data):
                raise MethodIncompatibility(
                    f"fold_indices must be 1-D of length {len(data)}",
                    recovery_hint="Pass one fold label per row of data.",
                )
            work["__fold__"] = fi_arr
    df = work.dropna().reset_index(drop=True)
    n = len(df)
    if n == 0:
        raise DataInsufficient(
            "sp.dml_panel: "
            "No complete observations remain after dropping missing values",
            recovery_hint="Impute or remove missing values before calling dml_panel.",
            diagnostics={"required_columns": required},
        )
    unit_ids = df[unit].to_numpy()
    time_ids = df[time].to_numpy() if time is not None else None
    Y = df[y].to_numpy(dtype=float)
    D = df[treat].to_numpy(dtype=float)
    if not np.isfinite(Y).all():
        raise DataInsufficient(
            "Outcome contains non-finite values",
            recovery_hint="Drop or impute non-finite outcome rows.",
            diagnostics={"column": y},
        )
    if not np.isfinite(D).all():
        raise DataInsufficient(
            "Treatment contains non-finite values",
            recovery_hint="Drop or impute non-finite treatment rows.",
            diagnostics={"column": treat},
        )
    if "__sw__" in df.columns:
        w_full = df["__sw__"].to_numpy(dtype=float)
        if np.any(w_full < 0):
            raise MethodIncompatibility(  # pragma: no cover
                "sample_weight must be non-negative",
                recovery_hint="Use non-negative survey or probability weights.",
                diagnostics={"min_weight": float(np.min(w_full))},
            )
        if not np.isfinite(w_full).all():
            raise MethodIncompatibility(  # pragma: no cover
                "sample_weight contains non-finite values",
                recovery_hint="Drop or replace non-finite weights.",
                diagnostics={"n_weights": int(len(w_full))},
            )
        if w_full.sum() <= 0:
            raise DataInsufficient(  # pragma: no cover
                "sample_weight has zero total mass",
                recovery_hint="Provide at least one positive sample weight.",
                diagnostics={"n_weights": int(len(w_full))},
            )
        w_full = w_full * (len(w_full) / w_full.sum())  # scale-free penalised fits
    else:
        w_full = None
    if covariates:
        X = df[list(covariates)].to_numpy(dtype=float)
        if not np.isfinite(X).all():
            raise DataInsufficient(
                "Covariates contain non-finite values",
                recovery_hint="Drop or impute non-finite covariate rows.",
                diagnostics={"covariates": list(covariates)},
            )
    else:
        # No covariates: X is a column of zeros so nuisance learners
        # return the mean; equivalent to pure FE-OLS within-transform.
        X = np.zeros((n, 1))

    unique_units = pd.unique(unit_ids)
    n_units = len(unique_units)
    if n_folds > n_units:
        raise DataInsufficient(
            f"n_folds ({n_folds}) cannot exceed n_units ({n_units})",
            recovery_hint="Use fewer folds or provide more panel units.",
            diagnostics={"n_folds": int(n_folds), "n_units": int(n_units)},
        )

    # ---- Within transform (absorb FE) ----------------------------------
    # When ``sample_weight`` is supplied the within transform absorbs FE
    # via *weighted* unit (and time) means — see ``_within_transform``.
    time_idx_for_within = time_ids if include_time_fe else None
    Y_tilde = _within_transform(Y, unit_ids, time_idx_for_within, sample_weight=w_full)
    D_tilde = _within_transform(D, unit_ids, time_idx_for_within, sample_weight=w_full)
    # Covariates demeaned the same way so the nuisance learners work on
    # within-variation only — matches Clarke & Polselli (2025) §3.
    if covariates:
        X_tilde = np.column_stack(
            [
                _within_transform(
                    X[:, j],
                    unit_ids,
                    time_idx_for_within,
                    sample_weight=w_full,
                )
                for j in range(X.shape[1])
            ]
        )
    else:
        X_tilde = X

    # ---- Cross-fit at the unit level -----------------------------------
    # Accept the same short learner aliases sp.dml() takes ('linear',
    # 'lasso', ...). Without this, sp.dml(ml_g='linear') worked while
    # sp.dml_panel(ml_g='linear') failed inside sklearn's clone() with a
    # message that named neither the parameter nor the accepted values.
    from ._learners import resolve_learner

    if ml_g is None:
        ml_g = _default_outcome_learner()
    elif isinstance(ml_g, str):
        ml_g = resolve_learner(ml_g, kind="regressor", role="ml_g")
    if ml_m is None:
        ml_m = _default_treatment_learner()
    elif isinstance(ml_m, str):
        # A regressor for a 0/1 treatment as well: its within transform is
        # continuous (see _default_treatment_learner).
        ml_m = resolve_learner(ml_m, kind="regressor", role="ml_m")

    if fold_indices is None:
        rng = np.random.default_rng(seed)
        unit_perm = rng.permutation(unique_units)
        unit_folds = np.array_split(unit_perm, n_folds)
        # Map each observation to its fold via its unit
        obs_fold = np.empty(n, dtype=int)
        for k, fold_units in enumerate(unit_folds):
            mask = np.isin(unit_ids, fold_units)
            obs_fold[mask] = k
    else:
        fi = df["__fold__"].to_numpy()
        codes, obs_fold = np.unique(fi, return_inverse=True)
        n_folds = len(codes)
        if n_folds < 2:
            raise MethodIncompatibility(
                "sp.dml_panel: fold_indices must define at least two folds.",
                recovery_hint="Pass a fold label per row with >= 2 distinct values.",
            )
        if pd.Series(obs_fold).groupby(unit_ids).nunique().max() > 1:
            raise MethodIncompatibility(
                "fold_indices must be constant within unit: cross-fitting "
                "splits units, not observations.",
                recovery_hint="Assign folds at the unit level.",
            )

    y_resid = np.zeros(n)
    d_resid = np.zeros(n)

    # Track per-nuisance within-R² for diagnostics
    within_r2 = 0.0

    from sklearn.base import clone

    def _maybe_weighted_fit(learner: Any, Xfit: Any, yfit: Any, wfit: Any) -> Any:
        clf = clone(learner)
        if wfit is None:
            clf.fit(Xfit, yfit)
            return clf
        try:
            clf.fit(Xfit, yfit, sample_weight=wfit)
        except TypeError:  # pragma: no cover
            import warnings  # pragma: no cover

            warnings.warn(  # pragma: no cover
                f"{learner_class_name(learner)}.fit does not accept "
                f"sample_weight; falling back to unweighted nuisance "
                f"fit. The weighted moment + cluster SE still apply.",
                RuntimeWarning,
                stacklevel=3,
            )
            clf.fit(Xfit, yfit)
        return clf

    for k in range(n_folds):
        train = obs_fold != k
        test = obs_fold == k
        if not test.any() or not train.any():
            continue  # pragma: no cover
        w_train = w_full[train] if w_full is not None else None

        g_k = _maybe_weighted_fit(ml_g, X_tilde[train], Y_tilde[train], w_train)
        y_resid[test] = Y_tilde[test] - g_k.predict(X_tilde[test])

        m_k = _maybe_weighted_fit(ml_m, X_tilde[train], D_tilde[train], w_train)
        d_resid[test] = D_tilde[test] - m_k.predict(X_tilde[test])

    # ---- PLR moment equation -------------------------------------------
    if w_full is None:
        denom = float(np.sum(d_resid * d_resid))
    else:
        denom = float(np.sum(w_full * d_resid * d_resid))
    if denom < 1e-12:
        raise NumericalInstability(  # pragma: no cover
            "dml_panel: Σ d_tilde² ≈ 0 after within + nuisance residualisation. "
            "Treatment has no residual within-variation — try a lower-"
            "capacity ml_m, drop time FE, or check for multicollinearity.",
            recovery_hint=(
                "Use a lower-capacity treatment nuisance model, drop time FE, "
                "or verify residual treatment variation."
            ),
            diagnostics={"denom": denom},
        )
    if w_full is None:
        theta = float(np.sum(d_resid * y_resid) / denom)
    else:
        theta = float(np.sum(w_full * d_resid * y_resid) / denom)

    # ---- Cluster-robust SE ---------------------------------------------
    psi = (y_resid - theta * d_resid) * d_resid  # Neyman-orthogonal score
    if w_full is None:
        J = -float(np.mean(d_resid**2))
    else:
        # Weighted version of J: minus the *sum* of w·d² (matches the
        # weighted Liang-Zeger derivation in ``_cluster_se_from_psi``).
        J = -float(np.sum(w_full * d_resid**2))
    se, omega = _cluster_se_from_psi(psi, J, unit_ids, sample_weight=w_full)
    if small:
        se *= float(np.sqrt(n_units / (n_units - 1) * (n - 1) / (n - 2)))

    z_crit = stats.norm.ppf(1 - alpha / 2)
    if np.isfinite(se) and se > 0:
        t_stat = theta / se
        p_value = float(2.0 * stats.norm.sf(abs(t_stat)))
        lo = theta - z_crit * se
        hi = theta + z_crit * se
    else:
        t_stat = float("nan")  # pragma: no cover
        p_value = float("nan")  # pragma: no cover
        lo = hi = float("nan")  # pragma: no cover

    # Within-R² of the outcome nuisance
    y_var = float(np.var(Y_tilde))
    if y_var > 0:
        within_r2 = 1.0 - float(np.var(y_resid) / y_var)

    diagnostics = {
        "y_resid_std": float(np.std(y_resid)),
        "d_resid_std": float(np.std(d_resid)),
        "corr_yd_resid": (
            float(np.corrcoef(y_resid, d_resid)[0, 1])
            if np.std(y_resid) > 0 and np.std(d_resid) > 0
            else 0.0
        ),
        "within_r2_outcome": within_r2,
        "omega_cluster": omega,
        "weighted": w_full is not None,
        "small": bool(small),
    }

    return DMLPanelResult(
        estimate=theta,
        se=se,
        ci_lower=lo,
        ci_upper=hi,
        p_value=p_value,
        t_stat=t_stat if np.isfinite(t_stat) else 0.0,
        n_units=n_units,
        n_obs=n,
        n_folds=n_folds,
        include_time_fe=include_time_fe,
        ml_g_name=learner_class_name(ml_g),
        ml_m_name=learner_class_name(ml_m),
        diagnostics=diagnostics,
        alpha=alpha,
    )
