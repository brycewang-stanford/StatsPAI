"""Bayesian Difference-in-Differences via PyMC.

Supports both 2×2 (no unit / time structure) and panel DID with
hierarchical Gaussian random effects on unit and/or time. The causal
parameter is the ATT coefficient ``tau`` on ``treat * post``.
"""

from __future__ import annotations

import warnings
from typing import Any, List, Optional, Sequence, Tuple, Type

import numpy as np
import pandas as pd

from .._aliases import accepts_aliases
from ..exceptions import (
    ColumnNotFound,
    DataInsufficient,
    MethodIncompatibility,
    NumericalInstability,
    StatsPAIError,
    StatsPAIWarning,
)
from ._base import (
    BayesianDIDResult,
    _az_hdi_compat,
    _require_pymc,
    _sample_model,
    _summarise_posterior,
    _warn_convergence,
)

_DID_ALTERNATIVES = ["sp.did", "sp.wooldridge_did"]


def _available_columns(data: pd.DataFrame) -> List[str]:
    return [str(column) for column in data.columns]


def _require_dataframe(data: Any) -> pd.DataFrame:
    if not isinstance(data, pd.DataFrame):
        raise MethodIncompatibility(
            "bayes_did data must be a pandas DataFrame.",
            recovery_hint="Pass a DataFrame with y, treat, post, and optional "
            "panel/covariate columns.",
            diagnostics={"type": type(data).__name__},
            alternative_functions=_DID_ALTERNATIVES,
        )
    if data.empty:
        raise DataInsufficient(
            "bayes_did data has no rows.",
            recovery_hint="Provide at least one pre/post observation for each "
            "comparison group.",
            diagnostics={"n_rows": 0, "n_columns": int(data.shape[1])},
            alternative_functions=_DID_ALTERNATIVES,
        )
    return data


def _require_column_name(name: Any, role: str) -> str:
    if not isinstance(name, str) or not name:
        raise MethodIncompatibility(
            f"{role} must be a non-empty column-name string.",
            recovery_hint="Pass column names as strings, not Series or arrays.",
            diagnostics={"role": role, "value": repr(name)},
            alternative_functions=_DID_ALTERNATIVES,
        )
    return name


def _require_column(data: pd.DataFrame, name: Any, role: str, label: str) -> str:
    column = _require_column_name(name, role)
    if column not in data.columns:
        raise ColumnNotFound.from_missing(
            {label: column},
            _available_columns(data),
            context="sp.bayes_did",
            extra_diagnostics={"role": role, "column": column},
        )
    return column


def _normalize_covariates(covariates: Optional[Sequence[str]]) -> List[str]:
    if covariates is None:
        return []
    if isinstance(covariates, str):
        values: List[Any] = [covariates]
    else:
        try:
            values = list(covariates)
        except TypeError as exc:
            raise MethodIncompatibility(
                "covariates must be a sequence of column-name strings.",
                recovery_hint="Pass covariates=['x1', 'x2'] or a single "
                "column name such as covariates='x1'.",
                diagnostics={"type": type(covariates).__name__},
                alternative_functions=_DID_ALTERNATIVES,
            ) from exc
    return [
        _require_column_name(column, f"covariate[{idx}]")
        for idx, column in enumerate(values)
    ]


def _ensure_distinct_roles(role_columns: Sequence[Tuple[str, str]]) -> None:
    seen: dict[str, str] = {}
    duplicates: List[dict[str, str]] = []
    for role, column in role_columns:
        if column in seen:
            duplicates.append(
                {"column": column, "first_role": seen[column], "role": role}
            )
        else:
            seen[column] = role
    if duplicates:
        raise MethodIncompatibility(
            "bayes_did requires distinct columns for each model role.",
            recovery_hint="Use separate columns for outcome, treatment, post, "
            "panel identifiers, cohort labels, and covariates.",
            diagnostics={"duplicates": duplicates},
            alternative_functions=_DID_ALTERNATIVES,
        )


def _numeric_vector(
    clean: pd.DataFrame,
    column: str,
    role: str,
    *,
    nonfinite_error: Type[StatsPAIError],
) -> np.ndarray:
    try:
        values = pd.to_numeric(clean[column], errors="raise")
    except (TypeError, ValueError) as exc:
        raise MethodIncompatibility(
            f"{role} column '{column}' must be numeric.",
            recovery_hint="Convert the column to numeric values before fitting "
            "the Bayesian DID model.",
            diagnostics={"role": role, "column": column},
            alternative_functions=_DID_ALTERNATIVES,
        ) from exc

    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1:
        raise MethodIncompatibility(
            f"{role} column '{column}' must be one-dimensional.",
            recovery_hint="Pass a single DataFrame column for each model role.",
            diagnostics={"role": role, "column": column, "shape": arr.shape},
            alternative_functions=_DID_ALTERNATIVES,
        )
    if not np.all(np.isfinite(arr)):
        bad_count = int((~np.isfinite(arr)).sum())
        raise nonfinite_error(
            f"{role} column '{column}' contains NaN or infinite values "
            "after row filtering.",
            recovery_hint="Drop, impute, or recode non-finite values before "
            "fitting the Bayesian DID model.",
            diagnostics={
                "role": role,
                "column": column,
                "nonfinite_count": bad_count,
            },
            alternative_functions=_DID_ALTERNATIVES,
        )
    return arr


def _binary_vector(clean: pd.DataFrame, column: str, role: str) -> np.ndarray:
    arr = _numeric_vector(
        clean,
        column,
        role,
        nonfinite_error=MethodIncompatibility,
    )
    uniq = np.unique(arr)
    if not np.all(np.isin(uniq, [0.0, 1.0])):
        raise MethodIncompatibility(
            f"'{role}' must be binary 0/1; got unique values " f"{uniq[:10].tolist()}.",
            recovery_hint="Recode the treatment and post indicators to 0/1 "
            "before calling sp.bayes_did().",
            diagnostics={
                "role": role,
                "column": column,
                "unique_values": uniq[:10].tolist(),
            },
            alternative_functions=_DID_ALTERNATIVES,
        )
    return arr


def _prepare_did_frame(
    data: pd.DataFrame,
    y: str,
    treat: str,
    post: str,
    unit: Optional[str],
    time: Optional[str],
    covariates: Optional[Sequence[str]],
    cohort: Optional[str] = None,
) -> dict:
    """Validate, drop NA, and extract arrays for DID.

    ``cohort`` is threaded through here (rather than being handled
    separately in ``bayes_did``) so its NaN rows get dropped in the
    same pass as ``y / treat / post / unit / time / covariates``.
    Using two independent ``dropna`` calls — which is what v0.9.16's
    first draft did — caused a silent row-alignment bug whenever
    ``cohort`` had NaN rows that the other columns did not: the
    cohort-codes array and ``DID`` array ended up with different
    lengths (or same length but different rows).
    """
    frame = _require_dataframe(data)
    y_col = _require_column(frame, y, "outcome", "y")
    treat_col = _require_column(frame, treat, "treatment indicator", "treat")
    post_col = _require_column(frame, post, "post indicator", "post")
    covariate_cols = _normalize_covariates(covariates)

    cols = [y_col, treat_col, post_col]
    role_columns = [
        ("outcome", y_col),
        ("treatment indicator", treat_col),
        ("post indicator", post_col),
    ]
    if unit is not None:
        unit = _require_column(frame, unit, "unit", "unit")
        cols.append(unit)
        role_columns.append(("unit", unit))
    if time is not None:
        time = _require_column(frame, time, "time", "time")
        cols.append(time)
        role_columns.append(("time", time))
    if covariate_cols:
        for i, covariate in enumerate(covariate_cols):
            _require_column(frame, covariate, "covariate", f"covariates[{i}]")
            role_columns.append((f"covariate {covariate}", covariate))
        cols.extend(covariate_cols)
    if cohort is not None:
        cohort = _require_column(frame, cohort, "cohort", "cohort")
        cols.append(cohort)
        role_columns.append(("cohort", cohort))
    _ensure_distinct_roles(role_columns)

    if cohort is not None:
        # A missing cohort is the usual code for never-treated units; those
        # rows are the comparison group and should not vanish unannounced.
        others = [c for c in cols if c != cohort]
        only_cohort = frame[cohort].isna() & frame[others].notna().all(axis=1)
        n_lost = int(only_cohort.sum())
        if n_lost:
            warnings.warn(
                f"{n_lost} rows have a missing cohort ('{cohort}') and are "
                "dropped. If they are never-treated units, give them a "
                "sentinel cohort (e.g. -1 or 'never') to keep them as the "
                "comparison group.",
                StatsPAIWarning,
                stacklevel=3,
            )

    clean = frame[cols].dropna().reset_index(drop=True)
    n = len(clean)
    if n < 4:
        raise DataInsufficient(
            f"DID needs at least 4 observations after dropping NA, got {n}.",
            recovery_hint="Provide a larger complete-case DID sample or reduce "
            "optional covariates/cohort columns that introduce missingness.",
            diagnostics={"n_complete": n, "columns": cols},
            alternative_functions=_DID_ALTERNATIVES,
        )

    Y = _numeric_vector(
        clean,
        y_col,
        "outcome",
        nonfinite_error=NumericalInstability,
    )
    T = _binary_vector(clean, treat_col, "treat")
    P = _binary_vector(clean, post_col, "post")

    unit_idx: Optional[np.ndarray] = None
    n_units: int = 0
    if unit is not None:
        codes, uniques = pd.factorize(clean[unit], sort=True)
        unit_idx = np.asarray(codes, dtype=np.int64)
        n_units = int(len(uniques))
        if n_units < 2:
            raise DataInsufficient(
                f"Unit column '{unit}' has < 2 distinct values; cannot fit "
                "panel random effect.",
                recovery_hint="Use at least two units or omit unit= for a 2x2 "
                "Bayesian DID specification.",
                diagnostics={"column": unit, "n_units": n_units},
                alternative_functions=_DID_ALTERNATIVES,
            )

    time_idx: Optional[np.ndarray] = None
    n_times: int = 0
    if time is not None:
        codes, uniques = pd.factorize(clean[time], sort=True)
        time_idx = np.asarray(codes, dtype=np.int64)
        n_times = int(len(uniques))
        if n_times < 2:
            raise DataInsufficient(
                f"Time column '{time}' has < 2 distinct values; cannot fit "
                "time random effect.",
                recovery_hint="Use at least two time periods or omit time= for "
                "a 2x2 Bayesian DID specification.",
                diagnostics={"column": time, "n_times": n_times},
                alternative_functions=_DID_ALTERNATIVES,
            )

    cohort_codes: Optional[np.ndarray] = None
    cohort_labels: list = []
    if cohort is not None:
        codes, uniques = pd.factorize(clean[cohort], sort=True)
        cohort_codes = np.asarray(codes, dtype=np.int64)
        cohort_labels = list(uniques)
        if len(cohort_labels) < 2:
            raise DataInsufficient(
                f"cohort column '{cohort}' has < 2 distinct values; "
                "per-cohort ATT requires at least 2 cohorts.",
                recovery_hint="Provide at least two cohort labels or omit "
                "cohort= to fit a pooled ATT.",
                diagnostics={
                    "column": cohort,
                    "n_cohorts": len(cohort_labels),
                },
                alternative_functions=_DID_ALTERNATIVES,
            )

    X: Optional[np.ndarray] = None
    if covariate_cols:
        X = np.column_stack(
            [
                _numeric_vector(
                    clean,
                    covariate,
                    f"covariate '{covariate}'",
                    nonfinite_error=NumericalInstability,
                )
                for covariate in covariate_cols
            ]
        )

    return {
        "n": n,
        "Y": Y,
        "T": T,
        "P": P,
        "DID": T * P,
        "unit_idx": unit_idx,
        "n_units": n_units,
        "time_idx": time_idx,
        "n_times": n_times,
        "cohort_idx": cohort_codes,
        "cohort_labels": cohort_labels,
        "X": X,
        "covariates": covariate_cols,
    }


@accepts_aliases(id="unit", seed="random_state")
def bayes_did(
    data: pd.DataFrame,
    y: str,
    treat: str,
    post: str,
    unit: Optional[str] = None,
    time: Optional[str] = None,
    covariates: Optional[Sequence[str]] = None,
    *,
    cohort: Optional[str] = None,
    prior_ate: Tuple[float, float] = (0.0, 10.0),
    prior_unit_sigma: float = 5.0,
    prior_time_sigma: float = 5.0,
    prior_noise: float = 5.0,
    prior_covariate_sigma: float = 10.0,
    rope: Optional[Tuple[float, float]] = None,
    hdi_prob: float = 0.95,
    inference: str = "nuts",
    advi_iterations: int = 20000,
    draws: int = 2000,
    tune: int = 1000,
    chains: int = 4,
    target_accept: float = 0.9,
    random_state: int = 42,
    progressbar: bool = False,
) -> BayesianDIDResult:
    """Bayesian difference-in-differences via PyMC.

    Two model shapes:

    - **2×2** (no ``unit``/``time``):
      ``y = a + b1*treat + b2*post + tau*treat*post + X*beta + eps``.
      Both group effects are Normal(0, ``prior_covariate_sigma``).

    - **Panel** (``unit`` or ``time`` supplied): Gaussian random effects
      with standard deviations ``sigma_unit`` and ``sigma_time``. The
      time effects replace ``b2*post``; ``b1*treat`` stays in the model
      next to the unit effects. ATT is the coefficient on
      ``treat * post``.

    Parameters
    ----------
    data : pd.DataFrame
    y : str
        Outcome column.
    treat : str
        Binary 0/1 indicator for "ever-treated".
    post : str
        Binary 0/1 indicator for the post-treatment period.
    unit, time : str, optional
        Panel indices. ``unit`` adds a Gaussian random effect per unit,
        ``time`` a Gaussian random effect per period in place of the
        ``post`` main effect. Omit for the 2×2 model.
    covariates : list of str, optional
        Additional time-varying regressors, used as given (they are not
        standardised), with Normal(0, ``prior_covariate_sigma``) priors
        on their coefficients.
    cohort : str, optional
        Column name identifying each treated unit's cohort (typically
        the first-treatment period in a staggered design). When
        supplied, the coefficient on ``treat*post`` is replaced by a
        per-cohort vector ``tau_c`` with a shared ``Normal(prior_ate)``
        prior; the result populates
        :attr:`BayesianDIDResult.cohort_summaries` so
        ``tidy(terms='per_cohort')`` returns one row per cohort.
        Untreated / never-treated units should carry a sentinel
        cohort value (e.g. ``-1``, ``'never'``) — they are grouped
        into a single cohort whose τ keeps its prior, because their
        ``treat*post`` is identically zero. The top-level posterior ATT
        is the mean of the cohort τ's weighted by their number of
        **treated post-period rows**.
    prior_ate : (float, float), default ``(0.0, 10.0)``
        Mean and SD of the Normal prior on ``tau``.
    prior_unit_sigma, prior_time_sigma : float
        Half-Normal scale on the random-effect SDs. They need ``unit=``
        and ``time=``; without them a value other than the default is
        refused.
    prior_noise : float
        Half-Normal scale on the residual SD.
    prior_covariate_sigma : float
        Normal SD on fixed effects and covariate slopes.
    rope : (float, float), optional
        Region of practical equivalence for the ATT. If supplied the
        result includes ``prob_rope = P(lo < tau < hi | data)``.
    hdi_prob : float, default 0.95
    draws, tune, chains : int
    target_accept : float, default 0.9
        Higher value if you see divergences.
    random_state : int, default 42
    progressbar : bool, default False
        PyMC progress bar — off by default because this is often
        called inside notebooks / scripts and noise hurts readability.

    Returns
    -------
    BayesianCausalResult
        Posterior summary of the ATT.

    Examples
    --------
    >>> import statspai as sp
    >>> import pandas as pd
    >>> # Bayesian DiD with NUTS (requires the `bayes` extra:
    >>> #   pip install 'statspai[bayes]'). draws/tune reduced here for
    >>> # illustration; defaults are draws=2000, tune=1000, chains=4.
    >>> res = sp.bayes_did(df, y='y', treat='treat', post='post',
    ...                    unit='id', time='t',
    ...                    draws=500, tune=500, chains=2)  # doctest: +SKIP
    >>> print(res.summary())  # posterior ATT + R-hat / ESS  # doctest: +SKIP
    >>> res.tidy()  # doctest: +SKIP
    """
    from ..mcmc._core import refuse_idle

    refuse_idle(
        "bayes_did",
        {
            "prior_unit_sigma": (prior_unit_sigma != 5.0 and unit is None, "unit="),
            "prior_time_sigma": (prior_time_sigma != 5.0 and time is None, "time="),
        },
    )
    # Thread `cohort` into `_prepare_did_frame` so every NaN gets
    # dropped in a single pass and `cohort_codes` is guaranteed to
    # align row-for-row with `DID`. A prior implementation did two
    # independent dropna() calls and silently mis-aligned the two
    # arrays whenever `cohort` had NaN rows the other columns did
    # not (not caught by synthetic-data tests that have no NaN).
    prep = _prepare_did_frame(
        data,
        y,
        treat,
        post,
        unit,
        time,
        covariates,
        cohort=cohort,
    )
    pm, _ = _require_pymc()
    n = prep["n"]
    Y = prep["Y"]
    T = prep["T"]
    P = prep["P"]
    DID = prep["DID"]
    X = prep["X"]

    use_unit_re = prep["unit_idx"] is not None
    use_time_re = prep["time_idx"] is not None

    cohort_codes = prep["cohort_idx"]
    cohort_labels = prep["cohort_labels"]

    mu_ate, sigma_ate = prior_ate

    with pm.Model() as model:
        intercept = pm.Normal("intercept", mu=0.0, sigma=prior_covariate_sigma)

        # Main effects: use dummy coefficients when no random effect is used
        if use_unit_re:
            sigma_unit = pm.HalfNormal("sigma_unit", sigma=prior_unit_sigma)
            alpha_unit = pm.Normal(
                "alpha_unit",
                mu=0.0,
                sigma=sigma_unit,
                shape=prep["n_units"],
            )
            unit_effect = alpha_unit[prep["unit_idx"]]
            treat_main = 0.0  # absorbed by unit FE for static treat
            beta_treat = pm.Normal(
                "beta_treat",
                mu=0.0,
                sigma=prior_covariate_sigma,
            )
            # Keep beta_treat for models where treat varies within unit (rare);
            # if treat is fully collinear with unit, the posterior concentrates
            # on the prior — documented behaviour.
            treat_main = beta_treat * T
        else:
            beta_treat = pm.Normal(
                "beta_treat",
                mu=0.0,
                sigma=prior_covariate_sigma,
            )
            treat_main = beta_treat * T
            unit_effect = 0.0

        if use_time_re:
            sigma_time = pm.HalfNormal("sigma_time", sigma=prior_time_sigma)
            gamma_time = pm.Normal(
                "gamma_time",
                mu=0.0,
                sigma=sigma_time,
                shape=prep["n_times"],
            )
            time_effect = gamma_time[prep["time_idx"]]
            post_main = 0.0  # absorbed by time FE
        else:
            beta_post = pm.Normal(
                "beta_post",
                mu=0.0,
                sigma=prior_covariate_sigma,
            )
            post_main = beta_post * P
            time_effect = 0.0

        # The causal parameter. Two parameterisations:
        #   - scalar `tau` (single-τ model, v0.9.15 behaviour)
        #   - vector `tau_cohort` of length n_cohorts when `cohort` is
        #     supplied; per-unit contribution is tau_cohort[c_i] * DID_i
        if cohort_codes is None:
            tau = pm.Normal("tau", mu=mu_ate, sigma=sigma_ate)
            did_contribution = tau * DID
        else:
            tau_cohort = pm.Normal(
                "tau_cohort",
                mu=mu_ate,
                sigma=sigma_ate,
                shape=len(cohort_labels),
            )
            # Row i's DID contribution uses its cohort's τ. Casting to
            # PyMC via fancy-indexing on a numpy int64 array is the
            # idiomatic pattern in this module (cf. `alpha_unit[unit_idx]`).
            did_contribution = tau_cohort[cohort_codes] * DID

        linpred = (
            intercept
            + treat_main
            + post_main
            + unit_effect
            + time_effect
            + did_contribution
        )

        if X is not None:
            beta_cov = pm.Normal(
                "beta_cov",
                mu=0.0,
                sigma=prior_covariate_sigma,
                shape=X.shape[1],
            )
            linpred = linpred + pm.math.dot(X, beta_cov)

        sigma = pm.HalfNormal("sigma", sigma=prior_noise)
        pm.Normal("y_obs", mu=linpred, sigma=sigma, observed=Y)

    trace = _sample_model(
        model,
        inference=inference,
        draws=draws,
        tune=tune,
        chains=chains,
        target_accept=target_accept,
        random_state=random_state,
        progressbar=progressbar,
        advi_iterations=advi_iterations,
    )

    shape_label = "panel" if (use_unit_re or use_time_re) else "2x2"
    model_info = {
        "inference": inference,
        "draws": draws,
        "tune": tune,
        "chains": chains,
        "target_accept": target_accept,
        "prior_ate": prior_ate,
        "prior_unit_sigma": prior_unit_sigma,
        "prior_time_sigma": prior_time_sigma,
        "prior_noise": prior_noise,
        "prior_covariate_sigma": prior_covariate_sigma,
        "use_unit_re": use_unit_re,
        "use_time_re": use_time_re,
        "n_units": prep["n_units"],
        "n_times": prep["n_times"],
        "covariates": prep["covariates"],
    }

    # Single-τ model: identical to v0.9.15 output.
    if cohort_codes is None:
        summary = _summarise_posterior(trace, "tau", hdi_prob=hdi_prob, rope=rope)
        method = f"Bayesian DID ({shape_label})"
        return BayesianDIDResult(
            method=method,
            estimand="ATT",
            posterior_mean=summary["posterior_mean"],
            posterior_median=summary["posterior_median"],
            posterior_sd=summary["posterior_sd"],
            hdi_lower=summary["hdi_lower"],
            hdi_upper=summary["hdi_upper"],
            prob_positive=summary["prob_positive"],
            prob_rope=summary.get("prob_rope"),
            rhat=summary["rhat"],
            ess=summary["ess"],
            n_obs=n,
            hdi_prob=hdi_prob,
            trace=trace,
            model_info=model_info,
        )

    # Per-cohort model: walk the posterior of `tau_cohort` (chains,
    # draws, n_cohorts) to build per-cohort summaries AND a
    # treated-size-weighted average as the top-level ATT.
    _, az = _require_pymc()
    tau_post = trace.posterior["tau_cohort"].values  # (chains, draws, n_c)
    tau_flat = tau_post.reshape(-1, tau_post.shape[-1])  # (S, n_c)

    # Per-cohort summaries keyed by str(label) so tidy() can match a
    # 'cohort:2019' style label without caring about int vs. str.
    cohort_summaries: dict = {}
    treated_mask = prep["T"] * prep["P"] > 0  # DID==1 indicates treated-post
    treated_counts_per_cohort = np.zeros(len(cohort_labels), dtype=float)
    for idx, label in enumerate(cohort_labels):
        col = tau_flat[:, idx]
        hdi = _az_hdi_compat(col, hdi_prob=hdi_prob)
        cohort_summaries[str(label)] = {
            "posterior_mean": float(col.mean()),
            "posterior_median": float(np.median(col)),
            "posterior_sd": float(col.std(ddof=1)),
            "hdi_lower": float(hdi[0]),
            "hdi_upper": float(hdi[1]),
            "prob_positive": float(np.mean(col > 0)),
        }
        # Count units in cohort idx that are treated-post. Gives the
        # treated-unit weighting used for the pooled ATT below.
        in_cohort = cohort_codes == idx
        treated_counts_per_cohort[idx] = float((in_cohort & treated_mask).sum())

    # Size-weighted pooled ATT posterior. When no treated-post rows
    # exist (e.g. all cohorts are pure controls), fall back to equal
    # weights so the pooled row is defined.
    total_treated = float(treated_counts_per_cohort.sum())
    if total_treated > 0:
        w = treated_counts_per_cohort / total_treated
    else:
        w = np.full(len(cohort_labels), 1.0 / len(cohort_labels))
    pooled_samples = tau_flat @ w  # (S,)
    pooled_hdi = _az_hdi_compat(pooled_samples, hdi_prob=hdi_prob)
    pooled_mean = float(pooled_samples.mean())
    pooled_median = float(np.median(pooled_samples))
    pooled_sd = float(pooled_samples.std(ddof=1))
    prob_positive = float(np.mean(pooled_samples > 0))
    prob_rope = None
    if rope is not None:
        lo, hi = rope
        prob_rope = float(np.mean((pooled_samples > lo) & (pooled_samples < hi)))

    # rhat/ess on the vector of per-cohort τ's; report the worst case.
    try:
        rhat_series = az.rhat(trace, var_names=["tau_cohort"])["tau_cohort"].values
        rhat = float(np.nanmax(rhat_series))
    except Exception as exc:
        from ..core._fallback import warn_fallback
        from ..exceptions import ConvergenceWarning

        warn_fallback(
            "R-hat computation",
            exc,
            "chain convergence could not be verified for this fit",
            category=ConvergenceWarning,
        )
        rhat = float("nan")
    try:
        ess_series = az.ess(trace, var_names=["tau_cohort"])["tau_cohort"].values
        ess = float(np.nanmin(ess_series))
    except Exception as exc:
        from ..core._fallback import warn_fallback
        from ..exceptions import ConvergenceWarning

        warn_fallback(
            "effective-sample-size computation",
            exc,
            "the effective sample size is unknown for this fit",
            category=ConvergenceWarning,
        )
        ess = float("nan")
    _warn_convergence(trace, rhat, ess)

    model_info["cohort_column"] = cohort
    model_info["n_cohorts"] = len(cohort_labels)
    model_info["cohort_weights"] = w.tolist()
    method = f"Bayesian DID ({shape_label}, {len(cohort_labels)} cohorts)"
    return BayesianDIDResult(
        method=method,
        estimand="ATT",
        posterior_mean=pooled_mean,
        posterior_median=pooled_median,
        posterior_sd=pooled_sd,
        hdi_lower=float(pooled_hdi[0]),
        hdi_upper=float(pooled_hdi[1]),
        prob_positive=prob_positive,
        prob_rope=prob_rope,
        rhat=rhat,
        ess=ess,
        n_obs=n,
        hdi_prob=hdi_prob,
        trace=trace,
        model_info=model_info,
        cohort_summaries=cohort_summaries,
        cohort_labels=list(cohort_labels),
    )
