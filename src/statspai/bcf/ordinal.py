"""
Bayesian Causal Forest for *ordered* (multi-level) treatments.

Extends Hahn-Murray-Carvalho (2020) BCF from a binary treatment
``D ∈ {0, 1}`` to an ordered treatment ``T ∈ {0, 1, ..., K}`` (e.g. dose
levels, exposure intensities).  The identification target is the
heterogeneous dose-response curve

    tau_k(x) = E[Y(k) − Y(0) | X = x],     k = 1, ..., K.

We estimate ``tau_k(x)`` as the cumulative sum of incremental effects

    delta_k(x) = E[Y(k) − Y(k-1) | X = x]

each of which is estimated by a single-level BCF between doses ``k`` and
``k-1`` using the standard two-forest (mu, tau) decomposition.

The chaining of adjacent-level fits is StatsPAI's own construction, not the
estimator of a published paper.

References
----------
Hahn, Murray, Carvalho (2020). Bayesian Analysis, 15(3). [@hahn2020bayesian]
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Sequence, Union

import numpy as np
import pandas as pd

from .._aliases import accepts_aliases
from .._input_validation import check_columns
from .._result_serialize import ResultProtocolMixin
from ..core._covariates import expands_categorical_covariates as _expands_categorical
from ..core._critical import level_label
from ..exceptions import DataInsufficient, MethodIncompatibility
from .bcf import _bcf_fit as _bcf_binary

__all__ = ["bcf_ordinal", "BCFOrdinalResult"]

CovariatesArg = Union[Sequence[str], str]

_BCF_ORDINAL_ALTERNATIVES = [
    "sp.bcf_ordinal",
    "sp.bcf",
    "sp.multi_treatment",
]


def _bcf_ordinal_error(
    message: str,
    *,
    diagnostics: Dict[str, Any] | None = None,
    recovery_hint: str = "Check bcf_ordinal inputs and ordered-treatment levels.",
) -> MethodIncompatibility:
    return MethodIncompatibility(
        message,
        recovery_hint=recovery_hint,
        diagnostics=diagnostics,
        alternative_functions=_BCF_ORDINAL_ALTERNATIVES,
    )


def _normalize_covariates(raw: CovariatesArg) -> List[str]:
    if isinstance(raw, str):
        return [raw]
    try:
        covariates = list(raw)
    except TypeError as err:
        raise _bcf_ordinal_error(
            "covariates must be a column name or sequence of column names.",
            diagnostics={"covariates": repr(raw)},
            recovery_hint="Pass covariates=['x1', 'x2'] or a single column name.",
        ) from err
    if not covariates:
        raise DataInsufficient(
            "bcf_ordinal requires at least one covariate.",
            recovery_hint="Pass one or more pre-treatment covariate columns.",
            diagnostics={"n_covariates": 0},
            alternative_functions=_BCF_ORDINAL_ALTERNATIVES,
        )
    for idx, covariate in enumerate(covariates):
        if not isinstance(covariate, str) or not covariate:
            raise _bcf_ordinal_error(
                "covariates must contain non-empty column-name strings.",
                diagnostics={"index": idx, "value": repr(covariate)},
                recovery_hint="Pass covariates as column-name strings.",
            )
    return covariates


@dataclass
class BCFOrdinalResult(ResultProtocolMixin):
    """Output of :func:`bcf_ordinal`.

    Attributes
    ----------
    cate : pd.DataFrame
        Per-unit CATE estimates ``tau_k(x_i)`` for each dose level
        ``k = 1..K`` (one column per level).
    cate_se : pd.DataFrame
        Bootstrap standard errors with the same shape.
    ate : pd.Series
        Aggregate ATE(k) = E_i[tau_k(X_i)].
    ate_se : pd.Series
        Standard error of ``ate[k]``: the root of the summed variances of
        the adjacent-level ATEs up to ``k`` (conservative, since adjacent
        steps share an arm).
    ate_ci : pd.DataFrame
        Lower/upper 95% CI per dose level.
    levels : list
        Sorted unique dose levels actually observed.
    method : str
    diagnostics : dict

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np, pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> n = 400
    >>> X = rng.normal(size=(n, 3))
    >>> T = rng.integers(0, 4, size=n)  # 4 ordered dose levels
    >>> Y = X[:, 0] + 0.5 * T + rng.normal(0, 0.3, n)
    >>> df = pd.DataFrame(
    ...     {"Y": Y, "T": T, "X0": X[:, 0], "X1": X[:, 1], "X2": X[:, 2]}
    ... )
    >>> res = sp.bcf_ordinal(  # doctest: +SKIP
    ...     df, y="Y", treat="T", covariates=["X0", "X1", "X2"],
    ...     n_bootstrap=50, random_state=0,
    ... )
    >>> res.ate  # ATE(k) vs baseline k=0, one row per dose  # doctest: +SKIP
    >>> res.levels  # sorted dose levels observed  # doctest: +SKIP
    """

    _citation_keys = ("hahn2020bayesian",)

    cate: pd.DataFrame
    cate_se: pd.DataFrame
    ate: pd.Series
    ate_se: pd.Series
    ate_ci: pd.DataFrame
    levels: List[Any]
    method: str = "bcf_ordinal"
    diagnostics: Dict[str, Any] = field(default_factory=dict)
    #: the intervals have level ``1 - alpha``
    alpha: float = 0.05

    def to_dict(self) -> dict:
        """JSON-safe dict of every field (agent-native serialization)."""
        from .._result_serialize import result_to_dict

        return result_to_dict(self)

    def summary(self) -> str:
        lines = [
            "Bayesian Causal Forest — Ordered treatment",
            "-" * 68,
            f"  Dose levels           : {self.levels}",
            f"  Units                 : {len(self.cate)}",
            "  ATE(k)  [vs baseline k=0]:",
        ]
        for k in self.ate.index:
            lo = self.ate_ci.loc[k, "lower"]
            hi = self.ate_ci.loc[k, "upper"]
            lines.append(
                f"    k = {k}: {self.ate[k]:+.4f}  (SE {self.ate_se[k]:.4f}, "
                f"{level_label(self.alpha)} CI [{lo:+.4f}, {hi:+.4f}])"
            )
        return "\n".join(lines)


@accepts_aliases(seed="random_state")
@_expands_categorical("covariates")
def bcf_ordinal(
    data: pd.DataFrame,
    *,
    y: str,
    treat: str,
    covariates: CovariatesArg,
    baseline: Any = None,
    n_trees_mu: int = 200,
    n_trees_tau: int = 50,
    n_bootstrap: int = 100,
    n_folds: int = 5,
    alpha: float = 0.05,
    random_state: int = 42,
) -> BCFOrdinalResult:
    """BCF for an ordered multi-level treatment.

    Parameters
    ----------
    data : DataFrame
    y : str
        Outcome column.
    treat : str
        Integer/ordered-categorical treatment column with values
        ``0, 1, ..., K``.
    covariates : sequence of str
        Pre-treatment covariate columns.
    baseline : any, optional
        Dose level used as the reference ``k=0``.  Defaults to the
        smallest observed value of ``treat``.
    n_trees_mu, n_trees_tau, n_bootstrap, n_folds, alpha, random_state
        Forwarded to the BCF-style ensemble fit
        (``sp.BayesianCausalForest``) for each incremental fit.

    Returns
    -------
    BCFOrdinalResult

    Notes
    -----
    The cumulative decomposition assumes *monotone-increasing exposure*
    — i.e. the dose-response is well defined through a single ordering.
    For unordered multi-valued treatments, use
    :func:`sp.multi_treatment`.

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np, pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> n = 800
    >>> X = rng.normal(size=(n, 3))
    >>> T = rng.integers(0, 4, size=n)  # 4 dose levels
    >>> tau = 0.5 * T + 0.3 * X[:, 0] * T   # heterogeneous dose response
    >>> Y = X[:, 0] + tau + rng.normal(0, 0.3, n)
    >>> df = pd.DataFrame({'Y': Y, 'T': T, 'X0': X[:, 0], 'X1': X[:, 1], 'X2': X[:, 2]})
    >>> res = sp.bcf_ordinal(df, y='Y', treat='T',
    ...                     covariates=['X0', 'X1', 'X2'],
    ...                     n_bootstrap=50, random_state=0)
    >>> sorted(res.levels) == [0, 1, 2, 3]
    True
    """
    # --- Validation --------------------------------------------------------
    if not isinstance(data, pd.DataFrame):
        raise _bcf_ordinal_error(
            "sp.bcf_ordinal: data must be a pandas DataFrame.",
            diagnostics={"type": type(data).__name__},
            recovery_hint=(
                "Pass a pandas DataFrame with outcome, treatment, and " "covariates."
            ),
        )
    if data.empty:
        raise DataInsufficient(
            "bcf_ordinal requires non-empty data.",
            recovery_hint="Provide rows before fitting ordered-treatment BCF.",
            diagnostics={"n_rows": 0},
            alternative_functions=_BCF_ORDINAL_ALTERNATIVES,
        )
    covariate_list = _normalize_covariates(covariates)
    check_columns(
        data,
        {"y": y, "treat": treat, "covariates": covariate_list},
        function="sp.bcf_ordinal",
    )
    if int(pd.Series(data[y]).notna().sum()) < 2:
        # Otherwise the inner BCF's dropna empties each pair and the failure
        # surfaces as a misleading "Treatment must be binary" error.
        raise DataInsufficient(
            f"bcf_ordinal: outcome '{y}' has fewer than 2 non-missing values.",
            recovery_hint="Provide a non-missing outcome column.",
            diagnostics={"n_nonmissing_outcome": int(pd.Series(data[y]).notna().sum())},
            alternative_functions=_BCF_ORDINAL_ALTERNATIVES,
        )
    t_vals = np.asarray(data[treat])
    levels = sorted([lv for lv in pd.unique(t_vals) if pd.notna(lv)])
    if len(levels) < 2:
        raise DataInsufficient(
            f"ordinal BCF needs >=2 levels; found {levels}.",
            recovery_hint="Provide at least two ordered treatment levels.",
            diagnostics={"levels": levels},
            alternative_functions=_BCF_ORDINAL_ALTERNATIVES,
        )
    if baseline is None:
        baseline = levels[0]
    if baseline not in levels:
        raise _bcf_ordinal_error(
            f"baseline {baseline!r} not in levels {levels}",
            diagnostics={"baseline": baseline, "levels": levels},
            recovery_hint="Choose a baseline level observed in the treatment column.",
        )
    non_base = [lv for lv in levels if lv != baseline]

    # --- Cumulative increments --------------------------------------------
    # For level k (k > baseline), fit BCF between consecutive levels along
    # the ordering from baseline upward. tau_k(x) = sum of increments.
    ordered_non_base = sorted(non_base)
    cate_cols = pd.DataFrame(index=data.index)
    cate_se_cols = pd.DataFrame(index=data.index)
    ate_values: Dict[Any, float] = {}
    ate_ses: Dict[Any, float] = {}
    ate_lower: Dict[Any, float] = {}
    ate_upper: Dict[Any, float] = {}
    cum_cate: np.ndarray = np.zeros(len(data), dtype=float)
    cum_var: np.ndarray = np.zeros(len(data), dtype=float)
    cum_ate_var = 0.0
    prev = baseline
    step_results = []
    for k in ordered_non_base:
        pair_mask = (t_vals == prev) | (t_vals == k)
        sub = data[pair_mask].copy().reset_index(drop=True)
        sub["__T_bin__"] = (np.asarray(sub[treat]) == k).astype(int)
        if sub["__T_bin__"].sum() == 0 or (sub["__T_bin__"] == 0).sum() == 0:
            raise DataInsufficient(
                f"Level {k!r} or baseline {prev!r} has zero observations.",
                recovery_hint="Provide observations at each adjacent dose level.",
                diagnostics={"level": k, "previous_level": prev},
                alternative_functions=_BCF_ORDINAL_ALTERNATIVES,
            )
        step = _bcf_binary(
            sub,
            y=y,
            treat="__T_bin__",
            covariates=covariate_list,
            n_trees_mu=n_trees_mu,
            n_trees_tau=n_trees_tau,
            n_bootstrap=n_bootstrap,
            n_folds=n_folds,
            alpha=alpha,
            random_state=random_state,
        )
        step_results.append((prev, k, step))
        # Project per-unit CATE back to the FULL dataset.
        try:
            cate_pair = step.model_info.get("cate")
            se_pair = step.model_info.get("cate_se")
        except AttributeError:
            cate_pair = None
            se_pair = None
        # If not exposed, fall back to aggregate ATT replicated per unit.
        if cate_pair is None:
            cate_on_sub: np.ndarray = np.full(len(sub), step.estimate)
            se_on_sub: np.ndarray = np.full(len(sub), step.se)
        else:
            cate_on_sub = np.asarray(cate_pair, dtype=float)
            se_on_sub = (
                np.asarray(se_pair, dtype=float)
                if se_pair is not None
                else np.full(len(sub), step.se)
            )
        full: np.ndarray = np.full(len(data), np.nan)
        full_se: np.ndarray = np.full(len(data), np.nan)
        full[pair_mask] = cate_on_sub
        full_se[pair_mask] = se_on_sub
        # Impute out-of-pair units with conditional mean (overall ATT).
        if np.isnan(full).any():
            m = np.nanmean(cate_on_sub)
            s = float(step.se)
            full = np.where(np.isnan(full), m, full)
            full_se = np.where(np.isnan(full_se), s, full_se)

        cum_cate = cum_cate + full
        cum_var = cum_var + full_se**2
        cate_cols[k] = cum_cate.copy()
        cate_se_cols[k] = np.sqrt(np.maximum(cum_var, 0.0))
        ate_values[k] = float(cum_cate.mean())
        # SE of the cumulative ATE: the adjacent-level ATEs add up, and so
        # do their variances, up to the covariance between two steps that
        # share an arm. That covariance is negative (the shared level's
        # mean enters one step with a plus and the next with a minus), so
        # the sum of the step variances is conservative.
        #
        # correctness fix (2026-10): this was sqrt(mean(cate_var) / n),
        # which averages the per-unit CATE variances as if the units'
        # estimation errors were independent. They come from one fitted
        # model and move together; the reported SE was 0.001 where the
        # sampling standard deviation is 0.03 to 0.05.
        step_se = float(step.se)
        cum_ate_var = cum_ate_var + (step_se**2 if np.isfinite(step_se) else np.nan)
        ate_ses[k] = float(np.sqrt(cum_ate_var))
        from scipy.stats import norm as _norm

        z = _norm.ppf(1 - alpha / 2)
        ate_lower[k] = ate_values[k] - z * ate_ses[k]
        ate_upper[k] = ate_values[k] + z * ate_ses[k]
        prev = k

    ate_series = pd.Series(ate_values, name="ATE", dtype=float)
    ate_se_series = pd.Series(ate_ses, name="SE", dtype=float)
    ate_ci_df = pd.DataFrame({"lower": ate_lower, "upper": ate_upper}, dtype=float)

    return BCFOrdinalResult(
        cate=cate_cols,
        cate_se=cate_se_cols,
        ate=ate_series,
        ate_se=ate_se_series,
        ate_ci=ate_ci_df,
        levels=levels,
        method="bcf_ordinal",
        diagnostics={
            "baseline": baseline,
            "n_levels": len(levels),
            "pairs": [(p, k) for p, k, _ in step_results],
            "n_obs": int(len(data)),
            "covariates": covariate_list,
        },
        alpha=float(alpha),
    )
