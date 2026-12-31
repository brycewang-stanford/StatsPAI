"""
Adapter to convert pyfixest result objects into StatsPAI EconometricResults.
"""

import warnings
from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd

from ..core.results import EconometricResults
from ..core.utils import evaluate_formula_expression
from ._pyfixest_compat import pf_get


def _pyfixest_version() -> Any:
    try:
        from importlib.metadata import version

        return version("pyfixest")
    except Exception:  # noqa: BLE001 — metadata only; never block the fit
        return None


def _fitted_values(fit: Any, residuals: Any) -> Any:
    """In-sample fitted values, ``y - residual`` for an IV fit.

    pyfixest 0.70 refuses ``predict()`` after instruments, and StatsPAI then
    warned on every IV fit and left the fitted values out. A structural
    residual is ``y - x'b`` (plus the effects), so they follow from it.
    """
    if not pf_get(fit, "_is_iv", False) or residuals is None:
        return fit.predict()
    frame, outcome = getattr(fit, "_data", None), getattr(fit, "_depvar", None)
    if not isinstance(frame, pd.DataFrame) or not isinstance(outcome, str):
        return fit.predict()
    if outcome in frame.columns:
        y = np.asarray(frame[outcome], dtype=float)
    else:  # a transformed outcome, np.log(y)
        y = np.asarray(evaluate_formula_expression(outcome, frame), dtype=float)
    res = np.asarray(residuals, dtype=float).ravel()
    return y - res if y.shape == res.shape else fit.predict()


def _pyfixest_to_econometric_results(
    fit: Any,
    vcov: Optional[Union[str, Dict[str, str]]] = None,
) -> EconometricResults:
    """
    Convert a single pyfixest Feols/Fepois/Feglm fit into an EconometricResults.

    Parameters
    ----------
    fit : pyfixest model object
        A fitted pyfixest model (e.g. from ``feols``, ``fepois``).
    vcov : str or dict, optional
        If provided, update the variance-covariance estimator before
        extracting results (e.g. ``"HC1"``, ``{"CRV1": "firm"}``).

    Returns
    -------
    EconometricResults
    """
    if vcov is not None:
        fit.vcov(vcov)

    # --- coefficients & standard errors ---
    params = fit.coef()
    std_errors = fit.se()

    # Ensure pd.Series with matching index
    if not isinstance(params, pd.Series):
        params = pd.Series(params)
    if not isinstance(std_errors, pd.Series):
        std_errors = pd.Series(std_errors, index=params.index)

    # --- t-stats & p-values ---
    tstat = fit.tstat() if hasattr(fit, "tstat") else params / std_errors
    pval = fit.pvalue() if hasattr(fit, "pvalue") else None
    if not isinstance(tstat, pd.Series):
        tstat = pd.Series(tstat, index=params.index)
    if pval is not None and not isinstance(pval, pd.Series):
        pval = pd.Series(pval, index=params.index)
    if pval is not None:
        pval = _tail_pvalues(tstat, pval, pf_get(fit, "_df_t"), type(fit).__name__)

    # --- nobs / degrees of freedom ---
    nobs = int(fit._N) if hasattr(fit, "_N") else len(params)
    k = len(params)
    # Residual df counts the absorbed fixed-effect levels too (pyfixest's
    # ``_df_k`` = regressors + FE parameters), as R fixest's t(N - K). Using
    # N - k (regressors only) made every feols interval slightly too narrow
    # and handed downstream users (sp.test, mi_estimate) the wrong df.
    k_total = pf_get(fit, "_df_k")
    try:
        k_total = int(k_total) if k_total is not None else k
    except (TypeError, ValueError):
        k_total = k
    df_resid = nobs - max(k, k_total)

    # --- R-squared ---
    diagnostics: Dict[str, Any] = {}
    if hasattr(fit, "_r2"):
        diagnostics["R-squared"] = fit._r2
    if hasattr(fit, "_adj_r2"):
        diagnostics["Adj. R-squared"] = fit._adj_r2
    if hasattr(fit, "_r2_within"):
        diagnostics["R-squared (within)"] = fit._r2_within
    if hasattr(fit, "_adj_r2_within"):
        diagnostics["Adj. R-squared (within)"] = fit._adj_r2_within
    if hasattr(fit, "_rmse"):
        diagnostics["RMSE"] = fit._rmse

    # --- fixed effects info ---
    fe_info = ""
    if hasattr(fit, "_fixef"):
        fe_info = str(fit._fixef) if fit._fixef else "None"

    # --- vcov type ---
    vcov_type = ""
    if hasattr(fit, "_vcov_type"):
        vcov_type = str(fit._vcov_type)

    # --- formula ---
    fml_str = str(fit._fml) if hasattr(fit, "_fml") else ""

    # --- model type ---
    model_type_map = {
        "Feols": "OLS (pyfixest)",
        "Fepois": "Poisson (pyfixest)",
        "Feglm": "GLM (pyfixest)",
    }
    class_name = type(fit).__name__
    model_type = model_type_map.get(class_name, f"{class_name} (pyfixest)")
    # without the link sp.margins read these fits as linear and reported the
    # index coefficient as dy/dx
    link = {"Fepois": "log", "Felogit": "logit", "Feprobit": "probit"}.get(class_name)

    # --- estimation method label ---
    method = (
        "High-Dimensional Fixed Effects" if fe_info and fe_info != "None" else "OLS"
    )

    model_info: Dict[str, Any] = {
        "model_type": model_type,
        "method": method,
        "formula": fml_str,
        "vcov_type": vcov_type,
        "fixed_effects": fe_info,
        # Which implementation produced the numbers (review 2026-09: the
        # top-level sp.feols delegates to pyfixest; sp.fast.feols is the
        # native kernel with a different feature set). Surfaced by
        # sp.result_card and describable without reading the source.
        "backend": "pyfixest",
        "backend_version": _pyfixest_version(),
        "implementation": "delegate",
    }

    if link is not None:
        model_info["link"] = link

    # Regressors pyfixest dropped as collinear (fixest's rule: the later
    # column goes). Recorded under the key sp.regress / sp.panel use.
    _check = getattr(fit, "collinearity", None) or getattr(fit, "_collinearity", None)
    _dropped = getattr(_check, "dropped_coef_names", None)
    if _dropped is None:
        _dropped = getattr(fit, "_collin_vars", None)
    if _dropped:
        model_info["omitted"] = [str(v) for v in _dropped]

    # --- cluster count (for few-clusters diagnostic) ---
    # pyfixest exposes ``_G`` as a list of cluster counts (one entry per
    # clustering dimension) when CRV standard errors are used. The smallest
    # entry drives finite-sample cluster-robust inference, so store the min so
    # ``result.violations()`` can flag few-cluster CRV inference just like the
    # native regress/panel/ivreg paths. Wrapped defensively — ``_G`` is a
    # pyfixest internal that can shift by version.
    try:
        if str(vcov_type).upper().startswith("CRV"):
            g_list = getattr(fit, "_G", None)
            if g_list is not None:
                g_vals = [int(g) for g in np.atleast_1d(g_list)]
                if g_vals:
                    model_info["n_clusters"] = min(g_vals)
    except (AttributeError, TypeError, ValueError):  # pragma: no cover
        pass
    # The clustering columns, under the key the native engine uses. Without
    # it sp.regtable printed no "Cluster SE" row for a fit that pyfixest
    # ran, and one for the same call on the native engine.
    if str(vcov_type).upper().startswith("CRV"):
        cl_vars = pf_get(fit, "_clustervar", None)
        if isinstance(cl_vars, str):
            cl_vars = [cl_vars]
        if isinstance(cl_vars, (list, tuple)) and all(
            isinstance(c, str) for c in cl_vars
        ):
            model_info["clustervar"] = list(cl_vars)

    data_info: Dict[str, Any] = {
        "nobs": nobs,
        "df_resid": df_resid,
        "n_params": k,
    }
    # The full coefficient covariance pyfixest computed. Without it every
    # multi-coefficient postestimation (sp.test, lincom, margins) refused a
    # feols fit for want of the off-diagonal terms. Stored only when its
    # diagonal reproduces the reported SEs.
    V = pf_get(fit, "_vcov")
    if V is not None:
        V = np.asarray(V, dtype=float)
        se_arr = np.asarray(std_errors, dtype=float)
        if V.shape == (len(se_arr), len(se_arr)) and np.allclose(
            np.sqrt(np.clip(np.diag(V), 0, None)), se_arr, rtol=1e-8, atol=1e-14
        ):
            data_info["var_cov"] = V
    # Clustered (CRV) inference uses t(G - 1), as pyfixest / fixest and
    # Stata do. Without this the intervals (and sp.test's F denominator)
    # used the residual df: a clustered CI came out too narrow.
    if model_info.get("n_clusters") and str(vcov_type).upper().startswith("CRV"):
        data_info["df_inference"] = int(model_info["n_clusters"]) - 1
    if class_name not in ("Feols", "Feiv", "Fegaussian") and df_resid > 0:
        from ._native import use_normal_reference

        use_normal_reference(data_info)

    # Try to attach residuals and fitted values. A failure here silently
    # disables the standalone SE menu (`cr2_se`, `wild_cluster_boot`, ...)
    # downstream, so it must leave a trace (§7).
    try:
        resids = fit.resid()
        if resids is not None:
            data_info["residuals"] = np.asarray(resids)
    except Exception as exc:
        warnings.warn(
            f"pyfixest fit.resid() raised {type(exc).__name__}: {exc}; "
            "residuals are not attached to the result, so standalone "
            "re-inference helpers (cr2_se, wild_cluster_boot, conley) "
            "will not work on it.",
            RuntimeWarning,
            stacklevel=3,
        )

    try:
        fv = _fitted_values(fit, data_info.get("residuals"))
        if fv is not None:
            data_info["fitted_values"] = np.asarray(fv)
    except Exception as exc:
        warnings.warn(
            f"pyfixest fit.predict() raised {type(exc).__name__}: {exc}; "
            "fitted values are not attached to the result.",
            RuntimeWarning,
            stacklevel=3,
        )

    # Attach the within-transformed (FE-absorbed) design + outcome + coef names
    # so the standalone SE menu (`cr2_se`, `wild_cluster_boot`, `twoway_cluster`,
    # `conley`) can operate on the *partialled-out* model instead of re-parsing
    # the formula and refitting plain OLS (which would mishandle the absorbed
    # fixed effects). pyfixest stores the demeaned design as ``_X`` / ``_Y`` and
    # the (FE-excluded) coefficient names as ``_coefnames``; within-OLS on those
    # reproduces the feols coefficients exactly. This is purely additive — it
    # adds ``data_info`` keys and changes no reported feols numerics. Wrapped
    # defensively because these are pyfixest internals that can shift by version.
    try:
        within_x = pf_get(fit, "_X")
        within_y = pf_get(fit, "_Y")
        coefnames = getattr(fit, "_coefnames", None)
        if (
            within_x is not None
            and within_y is not None
            and coefnames is not None
            and not getattr(fit, "_X_is_empty", False)
        ):
            within_x = np.asarray(within_x, dtype=float)
            within_y = np.asarray(within_y, dtype=float).ravel()
            names = [str(c) for c in coefnames]
            if (
                within_x.ndim == 2
                and within_x.shape[0] == within_y.shape[0]
                and within_x.shape[1] == len(names)
            ):
                data_info["X"] = within_x
                data_info["y"] = within_y
                data_info["var_names"] = names

                # NOTE: we deliberately do *not* record `fit._data.index` as
                # the estimation sample's row labels. pyfixest does not
                # guarantee it: for a shifted-integer or string index it comes
                # back as a positional RangeIndex, and for a shuffled integer
                # index those positional labels still *look* like a valid
                # subset of the caller's index while pointing at entirely
                # different rows. Aligning per-row data (Conley coordinates,
                # cluster ids) on that would mis-pair observations silently —
                # worse than refusing. Callers that need row alignment must
                # drop incomplete rows before estimating; see
                # inference/jackknife.py::_align_to_fitted_sample.
    except (AttributeError, TypeError, ValueError, IndexError):
        # pyfixest internals (`_X`/`_Y`/`_coefnames`) can shift by version;
        # if their shape/type differs, skip the optional within-design storage
        # (the standalone SE menu then falls back to its formula re-parse).
        pass

    # Store the original pyfixest object for advanced users
    result = EconometricResults(
        params=params,
        std_errors=std_errors,
        model_info=model_info,
        data_info=data_info,
        diagnostics=diagnostics,
    )

    # Attach pyfixest-native t-stats and p-values (more accurate)
    if pval is not None:
        result.tvalues = tstat
        result.pvalues = pval

    # Keep reference to original fit for power users
    setattr(result, "_pyfixest_fit", fit)

    return result


def _tail_pvalues(tstat: pd.Series, pval: pd.Series, df_t: Any, kind: str) -> pd.Series:
    """The same p-values from the upper tail.

    pyfixest takes them as ``2 (1 - F(|t|))``, which is rounding noise below
    1e-12 and exactly 0 from 1e-16 down, where fixest still prints a number.
    """
    if not isinstance(df_t, (int, float, np.integer, np.floating)) or not df_t > 0:
        return pval
    from .._deferred import stats

    t = np.abs(np.asarray(tstat, dtype=float))
    least_squares = kind in ("Feols", "Feiv", "FeolsCompressed")
    tail = 2.0 * (stats.t.sf(t, df_t) if least_squares else stats.norm.sf(t))
    given = np.asarray(pval, dtype=float)
    if not np.allclose(tail, given, rtol=0.0, atol=1e-9, equal_nan=True):
        return pval  # another reference distribution: keep pyfixest's
    return pd.Series(tail, index=pval.index)


def _multi_fit_to_results(
    multi_fit: Any,
    vcov: Optional[Union[str, Dict[str, str]]] = None,
) -> List[EconometricResults]:
    """
    Convert a pyfixest FixestMulti object into a list of EconometricResults.

    Parameters
    ----------
    multi_fit : pyfixest FixestMulti
        Result from multiple estimation (e.g. ``feols("Y ~ X | csw0(f1, f2)", ...)``).
    vcov : str or dict, optional
        Override the variance-covariance estimator for all models.

    Returns
    -------
    list of EconometricResults
    """
    results = []

    if vcov is not None:
        multi_fit.vcov(vcov)

    # FixestMulti: iterate by integer index
    all_models = multi_fit.all_fitted_models
    if callable(all_models):
        all_models = all_models()

    n_models = len(all_models)
    for i in range(n_models):
        fit = multi_fit.fetch_model(i, print_fml=False)
        results.append(_pyfixest_to_econometric_results(fit))

    return results
