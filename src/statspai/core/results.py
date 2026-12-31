"""
Unified results class for all econometric models
"""

import re
import warnings
from html import escape as _html_escape
from typing import (
    TYPE_CHECKING,
    Any,
    Dict,
    List,
    Optional,
    Sequence,
    Tuple,
    Union,
    cast,
)

import numpy as np
import pandas as pd

from .._export_path import checks_export_path
from .._frame_input import accepts_frames
from .._frame_output import BoundaryFrame, boundary_method, wrap_table_methods
from ..exceptions import MethodIncompatibility
from ._critical import level_label
from ._diag_keys import with_key_synonyms
from ._method_access import array_method
from ._result_access import DiDAccessorsMixin

if TYPE_CHECKING:
    from ..dml.oof import OOFBundle
    from ._decision import DecisionSummary
else:
    OOFBundle = Any


def _scipy_stats() -> Any:
    """``scipy.stats``, loaded only for what ``scipy.special`` lacks."""
    from .._deferred import stats as _stats

    return _stats


def _report_after_headline(payload: Dict[str, Any], rep: Any) -> Dict[str, Any]:
    """Insert ``report`` after the headline block of an agent payload."""
    anchor = next(
        (k for k in ("alpha", "ci", "pvalue", "se", "estimate") if k in payload), None
    )
    if anchor is None:
        return {"report": rep, **payload}
    out: Dict[str, Any] = {}
    for k, v in payload.items():
        out[k] = v
        if k == anchor:
            out["report"] = rep
    return out


class SummaryText(str):
    """``str`` subclass that renders formatted summaries in Jupyter / IPython.

    ``CausalResult.summary()`` and ``EconometricResults.summary()`` produce
    multi-line text. Returning a plain ``str`` as the last expression of a
    notebook cell triggers Python's ``repr()`` — the user sees an escaped
    one-liner with literal ``\\n``. Wrapping the same text in
    :class:`SummaryText` keeps every ``str`` operation intact (slicing,
    ``.split``, ``in`` membership, ``isinstance(x, str)``) and adds the
    IPython display hooks so the cell renders the formatted block directly,
    without requiring ``print()``.
    """

    __slots__ = ()

    def _repr_pretty_(self, p: Any, cycle: Any) -> None:  # IPython terminal & notebook
        p.text(str(self))

    def _repr_html_(self) -> str:  # Jupyter HTML rendering
        return (
            "<pre style=\"font-family: 'SFMono-Regular', Menlo, Consolas, "
            'monospace; line-height: 1.35; white-space: pre;">'
            f"{_html_escape(str(self))}"
            "</pre>"
        )


class ScalarEffect(float):
    """``float`` subclass carrying inference alongside a point effect.

    Returned by scalar-effect accessors such as
    :meth:`CausalForest.ate` / :meth:`CausalForest.att`.  The float
    value is unchanged from the historical return (so arithmetic,
    ``float(x)``, and ``f"{x:.3f}"`` all behave identically), but the
    object additionally exposes ``se`` / ``ci`` / ``pvalue`` /
    ``estimand`` and prints with its inference instead of as a bare
    number.

    When the attached inference uses a different aggregation than the
    float value (e.g. the value is the plug-in mean CATE while the SE
    comes from the doubly-robust AIPW score), ``detail['estimate']``
    holds the inference-native point estimate and the repr shows both.

    Examples
    --------
    >>> import statspai as sp
    >>> e = sp.ScalarEffect(1.25, estimand="ATE", se=0.5,
    ...                     ci=(0.27, 2.23), pvalue=0.012)
    >>> float(e)
    1.25
    >>> e + 1
    2.25
    >>> f"{e:.2f}"
    '1.25'
    >>> print(e)
    ATE = 1.2500 (SE = 0.5000, 95% CI [0.2700, 2.2300], p = 0.0120)
    """

    estimand: str
    se: Optional[float]
    ci: Optional[tuple]
    pvalue: Optional[float]
    detail: Dict[str, Any]
    inference_error: Optional[str]

    def __new__(
        cls,
        value: float,
        *,
        estimand: str = "effect",
        se: Optional[float] = None,
        ci: Optional[tuple] = None,
        pvalue: Optional[float] = None,
        detail: Optional[Dict[str, Any]] = None,
        inference_error: Optional[str] = None,
    ) -> "ScalarEffect":
        obj = super().__new__(cls, float(value))
        obj.estimand = str(estimand)
        obj.se = None if se is None else float(se)
        obj.ci = None if ci is None else (float(ci[0]), float(ci[1]))
        obj.pvalue = None if pvalue is None else float(pvalue)
        obj.detail = dict(detail or {})
        obj.inference_error = inference_error
        return obj

    def __str__(self) -> str:
        base = f"{self.estimand} = {float(self):.4f}"
        if self.se is None:
            if self.inference_error:
                return f"{base} (inference unavailable: {self.inference_error})"
            return base
        level = 100 * (1 - float(self.detail.get("alpha", 0.05)))
        inf_point = self.detail.get("estimate")
        parts = []
        if inf_point is not None and abs(float(inf_point) - float(self)) > 1e-10:
            method = str(self.detail.get("method", "inference"))
            method = {"aipw": "AIPW", "plug_in": "plug-in"}.get(method, method)
            parts.append(f"{method} estimate = {float(inf_point):.4f}")
        # A plug-in aggregation's SE is the dispersion of the fitted
        # effects, not a doubly-robust influence-function SE, and the two
        # are not interchangeable for inference. Say which one is printed:
        # an unlabelled "SE = 0.0026, p = 0.0000" reads as the strong one.
        se_label = (
            "descriptive SE" if str(self.detail.get("method")) == "plug_in" else "SE"
        )
        parts.append(f"{se_label} = {self.se:.4f}")
        if self.ci is not None:
            parts.append(f"{level:g}% CI [{self.ci[0]:.4f}, {self.ci[1]:.4f}]")
        if self.pvalue is not None:
            parts.append(f"p = {self.pvalue:.4f}")
        return f"{base} ({', '.join(parts)})"

    def __repr__(self) -> str:
        return self.__str__()

    def __format__(self, spec: str) -> str:
        if spec:
            return float.__format__(self, spec)
        return self.__str__()

    def to_dict(self) -> Dict[str, Any]:
        """JSON-safe payload (agent-native accessor)."""
        return {
            "estimand": self.estimand,
            "estimate": float(self),
            "se": self.se,
            "ci": list(self.ci) if self.ci is not None else None,
            "pvalue": self.pvalue,
            "detail": _to_jsonable(self.detail),
            "inference_error": self.inference_error,
        }


# ----------------------------------------------------------------------
# JSON-safe coercion used by to_dict() / for_agent() on the result
# classes below.  Agents consume these methods; the output MUST round-trip
# through json.dumps without raising — numpy scalars, pandas objects,
# tuples, and numpy arrays all need primitive-form conversion.
# ----------------------------------------------------------------------


def _to_jsonable(value: Any, *, _depth: int = 0, _max_depth: int = 6) -> Any:
    """Return a JSON-safe representation of ``value``.

    Handles numpy scalars/arrays, pandas Series/DataFrame, tuples/lists,
    dicts, NaN/Inf (converted to None) and bails out gracefully on
    anything exotic by falling back to ``str(value)``.
    """
    if _depth > _max_depth:
        return str(value)
    if value is None or value is pd.NaT or value is pd.NA:
        return None
    if isinstance(value, (bool, np.bool_)):
        # ``np.bool_`` is not a ``bool``: without this branch it fell
        # through to ``str()`` and a test verdict arrived as "True".
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        v = float(value)
        if np.isnan(v) or np.isinf(v):
            return None
        return v
    if isinstance(value, str):
        return value
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(v, _depth=_depth + 1) for v in value]
    if isinstance(value, dict):
        return {str(k): _to_jsonable(v, _depth=_depth + 1) for k, v in value.items()}
    if isinstance(value, np.ndarray):
        return _to_jsonable(value.tolist(), _depth=_depth + 1)
    if isinstance(value, pd.Series):
        return _to_jsonable(value.to_dict(), _depth=_depth + 1)
    if isinstance(value, pd.DataFrame):
        # Keep the payload bounded — agents don't need full detail tables.
        head = value.head(20)
        return _to_jsonable(head.to_dict(orient="records"), _depth=_depth + 1)
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, np.datetime64):
        return None if np.isnat(value) else pd.Timestamp(value).isoformat()
    # Last resort: stringify so json.dumps doesn't blow up.
    try:
        return str(value)
    except Exception:
        return None


def _label_value(value: Any) -> Any:
    """``2004.0`` -> ``2004`` for labels built from float-typed id columns."""
    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        return int(value)
    return value


def _att_detail_title(cols: Sequence[str]) -> str:
    """Heading of the ATT detail table, by what indexes its rows.

    Only a table with both a ``group`` and a ``time`` column holds
    group-time ATTs; an event-study, per-cohort or per-period table is
    named for what it is.
    """
    if "group" in cols and "time" in cols:
        return "Group-Time ATT Estimates"
    if "relative_time" in cols:
        return "Event-Time ATT Estimates"
    if "group" in cols:
        return "Group ATT Estimates"
    if "time" in cols:
        return "Calendar-Time ATT Estimates"
    return "ATT Estimates"


def _event_study_columns(es: Any) -> Optional[Tuple[str, str]]:
    """``(relative-time column, estimate column)`` of an event-study frame.

    Two conventions are in use: ``(relative_time, att)`` from
    did_imputation / callaway_santanna and ``(rel_time, estimate)`` from
    wooldridge_did / etwfe. ``None`` when ``es`` is not a frame with an
    ``se`` column and one of each.
    """
    if not isinstance(es, pd.DataFrame) or "se" not in es.columns:
        return None
    time_col = next((c for c in ("relative_time", "rel_time") if c in es.columns), None)
    est_col = next((c for c in ("att", "estimate") if c in es.columns), None)
    if time_col is None or est_col is None:
        return None
    return time_col, est_col


def _filter_jsonable_scalars(d: Dict[str, Any]) -> Dict[str, Any]:
    """Return the subset of ``d`` whose values round-trip as JSON scalars.

    Used for ``diagnostics`` payloads where agents want simple key/value
    pairs — not nested frames. One level of nesting is kept when the
    nested dict itself holds scalars: diagnostics such as
    ``model_info['mccrary'] = {'pvalue': 0.69}`` or
    ``model_info['pretrend_test'] = {'statistic': ..., 'pvalue': ...}``
    are the tests an agent needs to see, and dropping them made a test
    that *ran* indistinguishable from one that never did.

    Keys starting with ``_`` are the estimator's working state
    (``_cluster_ids``, ``_y_resid``, ``_benchmark_refit``) and are left
    out: an unset one is ``None`` and an object's repr is a string, so
    both used to pass as scalars.
    """
    out: Dict[str, Any] = {}
    for k, v in (d or {}).items():
        if str(k).startswith("_"):
            continue
        j = _to_jsonable(v)
        if isinstance(j, (int, float, str, bool)) or j is None:
            out[str(k)] = j
        elif isinstance(v, dict) and v:
            sub: Dict[str, Any] = {}
            for kk, vv in v.items():
                jj = _to_jsonable(vv)
                if isinstance(jj, (int, float, str, bool)) or jj is None:
                    sub[str(kk)] = jj
            if sub:
                out[str(k)] = sub
    return out


#: Labels estimators give the constant (``sp.liml`` uses Stata's ``_cons``).
_INTERCEPT_NAMES = frozenset({"Intercept", "_cons", "const"})


def _no_focal_term_note(params: Any, short: bool = False) -> Optional[str]:
    """One line for a regression payload whose headline is ``None``.

    With several regressors and no recorded treatment the envelope names
    no coefficient (picking one would be a guess). The note says so and
    where the estimates are, so a reader of ``estimate: null`` does not
    take the fit for a failed one.
    """
    try:
        slopes = [str(t) for t in params.index if str(t) not in _INTERCEPT_NAMES]
    except (AttributeError, TypeError):
        return None
    if len(slopes) < 2:
        return None
    if short:
        # the minimal payload has a character budget
        return f"no focal term ({len(slopes)} regressors): see coef_head"
    shown = ", ".join(slopes[:4]) + (", ..." if len(slopes) > 4 else "")
    return (
        f"No focal coefficient: the fit has {len(slopes)} regressors "
        f"({shown}) and records no treatment, so estimate / se / pvalue / ci "
        "are null. Read the term you report from `coefficients` "
        "(`coef_head` at detail='minimal')."
    )


def _validate_probability(value: Any, *, name: str) -> float:
    """Validate probabilities such as alpha or confidence level."""
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise MethodIncompatibility(
            f"{name} must be a finite number in the open interval (0, 1)"
        ) from exc
    if not np.isfinite(parsed) or not (0.0 < parsed < 1.0):
        raise MethodIncompatibility(
            f"{name} must be a finite number in the open interval (0, 1)"
        )
    return parsed


def _params_vcov(result: Any) -> pd.DataFrame:
    """Covariance matrix of ``result.params``, labelled by parameter.

    The stored full matrix is used when its diagonal reproduces the
    reported standard errors (``coefficient_covariance``); a single
    parameter needs no more than its squared SE.  Several parameters
    without a consistent stored matrix raise instead of returning a
    diagonal matrix, which would silently claim the estimates are
    uncorrelated.
    """
    from ..postestimation._covariance import coefficient_covariance

    params = result.params
    names = list(params.index) if isinstance(params, pd.Series) else None
    V, se = coefficient_covariance(result)
    if V is None:
        if len(se) != 1:
            raise MethodIncompatibility(
                "This result stores no covariance matrix consistent with its "
                f"{len(se)} standard errors, so vcov() cannot report the "
                "covariances between the estimates.",
                recovery_hint=(
                    "Use result.std_errors for the variances alone, or refit "
                    "with an estimator that stores data_info['var_cov']."
                ),
                diagnostics={"n_params": int(len(se))},
            )
        V = np.array([[float(se[0]) ** 2]])
    # a retired label (``vcov().loc["_cons", "_cons"]``) keeps answering
    # for as long as ``params["_cons"]`` does
    from ._term_names import aliased_frame

    return aliased_frame(
        pd.DataFrame(V, index=names, columns=names),
        getattr(params, "_term_aliases", None)
        or getattr(result, "_term_aliases", None),
        getattr(result, "_term_owner", None),
        getattr(result, "_term_renamed_in", None),
    )


def _event_study_with_ci(es: pd.DataFrame, alpha: float) -> pd.DataFrame:
    """Return ``es`` with pointwise ``ci_lower`` / ``ci_upper`` columns.

    Most estimators store their event-study table with the interval
    already in it; ``sp.etwfe`` keeps the historical table without one
    (``att`` / ``se`` only).  The plots used to index ``ci_lower``
    unconditionally and raised ``KeyError`` on such a table.  A missing
    interval is rebuilt as ``att -/+ z_{1-alpha/2} * se`` -- the normal
    interval ``etwfe_emfx`` reports for the same rows -- and an existing
    one is left untouched.
    """
    if {"ci_lower", "ci_upper"}.issubset(es.columns):
        return es
    if "se" not in es.columns or "att" not in es.columns:
        raise MethodIncompatibility(
            "The event-study table has neither ci_lower/ci_upper nor "
            "att/se columns, so no interval can be drawn.",
            recovery_hint="Add ci_lower/ci_upper columns to the table.",
            diagnostics={"columns": list(es.columns)},
        )
    out = es.copy()
    z = float(
        _scipy_stats().norm.ppf(1 - _validate_probability(alpha, name="alpha") / 2)
    )
    att = out["att"].to_numpy(dtype=float)
    se = out["se"].to_numpy(dtype=float)
    out["ci_lower"] = att - z * se
    out["ci_upper"] = att + z * se
    return out


#: Estimand labels that are the overall ATT, so ``CausalResult.att`` may
#: answer with ``.estimate``: ``ATT`` / ``ATET``, ``ATT (avg post)``,
#: ``Overall ATT (...)``. ``ATT(g) per cohort`` and ``ATT(d) ...`` are not.
_ATT_LABEL = re.compile(r"^(?:overall )?(?:att|atet)(?: \(.*\))?$", re.IGNORECASE)


def _is_att_label(label: str) -> bool:
    return bool(_ATT_LABEL.match(label))


#: Names a statsmodels / linearmodels result uses, and where the same thing
#: is on :class:`EconometricResults`. Read by ``__getattr__`` to say so.
_FOREIGN_RESULT_NAMES: Dict[str, str] = {
    "bse": "standard errors are `.std_errors`",
    "HC0_se": "refit with robust='hc0' and read `.std_errors`",
    "HC1_se": "refit with robust='hc1' and read `.std_errors`",
    "HC2_se": "refit with robust='hc2' and read `.std_errors`",
    "HC3_se": "refit with robust='hc3' and read `.std_errors`",
    "get_robustcov_results": "refit with robust= / cluster= instead",
    "rsquared": "R-squared is `.r2`",
    "rsquared_adj": "adjusted R-squared is `.r2_adj`",
    "prsquared": "it is `.diagnostics['Pseudo R-squared']`",
    "resid": "residuals are `.residuals()`",
    "resids": "residuals are `.residuals()`",
    "fittedvalues": "fitted values are `.fitted_values()`",
    "fitted": "fitted values are `.fitted_values()`",
    "llf": "it is `.log_likelihood`",
    "loglik": "it is `.log_likelihood`",
    "aic": "it is `.diagnostics['AIC']`; see `.glance()`",
    "bic": "it is `.diagnostics['BIC']`; see `.glance()`",
    "fvalue": "it is `.diagnostics['F-statistic']`",
    "f_pvalue": "it is `.diagnostics['Prob (F-statistic)']`",
    "f_statistic": "it is `.diagnostics['F-statistic']`",
    "mse_resid": "it is `.data_info['rss'] / .data_info['df_resid']`",
    "scale": "it is `.data_info['rss'] / .data_info['df_resid']`",
    "ssr": "it is `.data_info['rss']`",
    "f_test": "use `.test('x1 = 0, x2 = 0')` or `sp.test(result, ...)`",
    "wald_test": "use `.test('x1 = 0, x2 = 0')` or `sp.test(result, ...)`",
    "t_test": "use `.lincom('x1 - x2')` or `sp.lincom(result, ...)`",
    "get_margeff": "use `sp.margins(result, data, method='ame')`",
    "get_influence": "use `sp.influence_measures(result)`",
    "outlier_test": "use `sp.influence_measures(result)` and read `rstudent`",
    "get_prediction": "use `.predict(data, what='confidence')`",
    "summary2": "use `.summary()` or `sp.regtable(result)`",
    "cov": "the covariance matrix is `.vcov()`",
}


#: Where likelihood estimators record the maximised log-likelihood, in
#: the order :func:`lookup_log_likelihood` reads them.
_LOG_LIKELIHOOD_KEYS = (
    ("diagnostics", "Log-Likelihood"),
    ("diagnostics", "log_likelihood"),
    ("model_info", "ll"),
    ("model_info", "log_likelihood"),
)


def lookup_log_likelihood(result: Any) -> float:
    """The maximised log-likelihood a fit recorded (Stata ``e(ll)``).

    Likelihood estimators store it under ``diagnostics['Log-Likelihood']``
    (most), ``diagnostics['log_likelihood']`` (``truncreg``, ``tobit``) or
    ``model_info['ll']``; this reads whichever the fit has. A fit that is
    not estimated by likelihood raises ``AttributeError``, so
    ``hasattr(result, "log_likelihood")`` reads as "it is known".
    """
    for store, key in _LOG_LIKELIHOOD_KEYS:
        value = (getattr(result, store, None) or {}).get(key)
        if isinstance(value, (int, float, np.integer, np.floating)):
            return float(value)
    raise AttributeError(
        "log_likelihood: this fit recorded no log-likelihood (it is not "
        "estimated by maximum likelihood)"
    )


class EconometricResults:
    """
    Unified results class for econometric models

    This class provides a consistent interface for accessing results
    from different econometric estimators, similar to R's broom package.

    Notes
    -----
    Estimates and their summaries are attributes: ``params``,
    ``std_errors``, ``tvalues``, ``pvalues``, ``nobs``, ``r2``,
    ``diagnostics``. Quantities that take options are methods and must be
    called: ``residuals()``, ``fitted_values()`` (both with
    ``as_series=True`` for a Series on the rows the fit used), ``vcov()``,
    ``conf_int()``, ``predict()``. statsmodels' ``resid``,
    ``fittedvalues`` and ``cov_params`` are not attributes here; reading
    one says where the value lives. Using an uncalled method as data
    (``np.asarray(fit.vcov)``, ``df["e"] = fit.residuals``,
    ``fit.residuals ** 2``) raises ``TypeError`` naming the call.
    Time-series results such as ARIMA, GARCH and VAR keep ``residuals`` as
    an array attribute.

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np
    >>> import pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> x = rng.normal(size=50)
    >>> df = pd.DataFrame({"y": 2.0 * x + rng.normal(size=50), "x": x})
    >>> res = sp.regress("y ~ x", data=df)
    >>> type(res).__name__
    'EconometricResults'
    >>> round(float(res.params["x"]), 1)
    1.9
    """

    #: Fit-time significance level; class default keeps results that were
    #: pickled before the attribute existed (or built via ``__new__``) valid.
    alpha: float = 0.05

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        # A subclass's own tidy() / glance() also hand polars to user code
        # after sp.set_frame_output("polars").
        wrap_table_methods(cls)

    def __getattr__(self, name: str) -> Any:
        # Reached only when normal lookup fails. A name statsmodels or
        # linearmodels uses for something this result does hold is answered
        # with where it lives here; the attribute stays absent, so
        # ``hasattr`` checks read as before.
        hint = None if name.startswith("_") else _FOREIGN_RESULT_NAMES.get(name)
        message = f"{type(self).__name__!r} object has no attribute {name!r}"
        if hint is not None:
            message += f"; {hint}"
        raise AttributeError(message)

    @property
    def nobs(self) -> Optional[int]:
        """Estimation sample size (``data_info['nobs']``), ``None`` if unrecorded."""
        n = (getattr(self, "data_info", None) or {}).get("nobs")
        return None if n is None else int(n)

    @property
    def log_likelihood(self) -> float:
        """Maximised log-likelihood (Stata ``e(ll)``), wherever the fit
        recorded it; ``AttributeError`` for a fit not estimated by
        likelihood. See :func:`statspai.core.results.lookup_log_likelihood`.
        """
        return lookup_log_likelihood(self)

    @log_likelihood.setter
    def log_likelihood(self, value: float) -> None:
        self.diagnostics["Log-Likelihood"] = float(value)

    @property
    def df_resid(self) -> float:
        """Residual degrees of freedom (``data_info['df_resid']``).

        statsmodels' name. A fit that recorded none has no ``df_resid``
        (``AttributeError``), so ``hasattr`` reads as "it is known".
        """
        df = (getattr(self, "data_info", None) or {}).get("df_resid")
        if df is None:
            raise AttributeError(
                "df_resid: this fit recorded no residual degrees of freedom"
            )
        return df

    @property
    def n_obs(self) -> int:
        """Alias of :attr:`nobs`, the name :class:`CausalResult` uses.

        A fit that recorded no sample size has no ``n_obs`` (the attribute
        raises ``AttributeError``), so ``hasattr(result, "n_obs")`` keeps
        meaning "the sample size is known".
        """
        n = self.nobs
        if n is None:
            raise AttributeError("n_obs: this fit recorded no sample size")
        return n

    @n_obs.setter
    def n_obs(self, value: Any) -> None:
        self.data_info["nobs"] = value

    @array_method
    def vcov(self) -> pd.DataFrame:
        """Covariance matrix of :attr:`params`, labelled by coefficient.

        The matrix behind the reported standard errors (its diagonal equals
        ``std_errors ** 2``).  Raises when the fit stores no such matrix --
        e.g. standard errors replaced after the fit by a bootstrap -- rather
        than returning a diagonal matrix that would claim the estimates are
        uncorrelated.

        Examples
        --------
        >>> import statspai as sp, numpy as np, pandas as pd
        >>> rng = np.random.default_rng(0)
        >>> x = rng.normal(size=50)
        >>> df = pd.DataFrame({"y": 2.0 * x + rng.normal(size=50), "x": x})
        >>> res = sp.regress("y ~ x", data=df)
        >>> V = res.vcov()
        >>> bool(np.allclose(np.sqrt(np.diag(V)), res.std_errors))
        True
        """
        return _params_vcov(self)

    @property
    def r2(self) -> Optional[float]:
        """R-squared as recorded in ``diagnostics``, ``None`` if the fit has none."""
        v = (getattr(self, "diagnostics", None) or {}).get("R-squared")
        return None if v is None else float(v)

    @property
    def r2_adj(self) -> Optional[float]:
        """Adjusted R-squared (``e(r2_a)``), ``None`` if the fit has none."""
        v = (getattr(self, "diagnostics", None) or {}).get("Adj. R-squared")
        return None if v is None else float(v)

    def cov_params(self) -> pd.DataFrame:
        """Labelled coefficient covariance; the same matrix as ``vcov()``."""
        return self.vcov()

    def __init__(
        self,
        params: pd.Series,
        std_errors: pd.Series,
        model_info: Dict[str, Any],
        data_info: Optional[Dict[str, Any]] = None,
        diagnostics: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        Initialize results object

        Parameters
        ----------
        params : pd.Series
            Parameter estimates with variable names as index
        std_errors : pd.Series
            Standard errors with variable names as index
        model_info : Dict[str, Any]
            Model metadata (model type, estimation method, etc.)
        data_info : Dict[str, Any], optional
            Data metadata (sample size, variable names, etc.)
        diagnostics : Dict[str, Any], optional
            Model diagnostics (R-squared, F-statistics, etc.)
        """
        self.params = params
        self.std_errors = std_errors
        self.model_info = model_info
        self.data_info = data_info or {}
        # Some estimators record the sample size as ``n_obs``. Everything
        # on this class reads ``nobs`` (the property, the summary footer,
        # ``to_dict``), so those fits reported no sample size at all.
        if (
            self.data_info.get("nobs") is None
            and self.data_info.get("n_obs") is not None
        ):
            self.data_info["nobs"] = self.data_info["n_obs"]
        self.diagnostics = with_key_synonyms(diagnostics)
        # The significance level requested at fit time (``sp.logit(...,
        # alpha=0.1)``) is the default for every interval this object
        # reports. It used to be ignored: the stored bounds were always 95%.
        _alpha = (model_info or {}).get("alpha")
        self.alpha = (
            0.05 if _alpha is None else _validate_probability(_alpha, name="alpha")
        )

        # Compute derived statistics
        self._compute_statistics()
        self._flag_nonfinite_se()

    def _flag_nonfinite_se(self) -> None:
        """Warn when a reported standard error is NaN / inf.

        A singular information matrix (a parameter on the boundary, e.g.
        NB dispersion -> 0; separation; an unidentified term) used to leave
        NaN in the SE column with no signal. Terms the estimator deliberately
        omitted (``model_info['omitted']``) are not flagged.
        """
        try:
            se = self.std_errors.to_numpy(dtype=float, copy=False)
        except (TypeError, ValueError):  # pragma: no cover - exotic SE types
            return
        bad = ~np.isfinite(se)
        if not bad.any():
            return
        if (self.model_info or {}).get("inference") == "unavailable":
            return  # coef_only=True: NaN by request, not a singular variance
        # entries are ``{'variable', 'reason'}`` records (regress, the
        # likelihood estimators) or bare names (older result classes)
        omitted = {
            str(o.get("variable")) if isinstance(o, dict) else str(o)
            for o in ((self.model_info or {}).get("omitted", ()) or ())
        }
        from ..exceptions import ConvergenceWarning, StatsPAIWarning

        # ``{term: what to do}``: the estimator has no standard error for it
        unavailable = dict((self.model_info or {}).get("se_unavailable") or {})
        if unavailable:
            omitted |= set(unavailable)
            warnings.warn(
                StatsPAIWarning(
                    f"This estimator has no standard error for "
                    f"{sorted(unavailable)}; it is reported as NaN.",
                    recovery_hint=" ".join(dict.fromkeys(unavailable.values())),
                    diagnostics={"terms": sorted(unavailable)},
                ),
                stacklevel=3,
            )
        terms = [
            str(t)
            for t, b in zip(self.params.index, bad)
            if b and str(t) not in omitted
        ]
        if not terms:
            return
        if isinstance(self.model_info, dict):
            self.model_info["nonfinite_se_terms"] = terms
        warnings.warn(
            ConvergenceWarning(
                f"Standard errors are not finite for {terms}: the variance "
                "matrix is singular there or has a negative variance, so no "
                "test or interval is reported for these terms.",
                recovery_hint=(
                    "Typical causes: a parameter at its boundary (e.g. NB "
                    "overdispersion -> 0; refit the Poisson counterpart), "
                    "perfect separation, or a term not identified by the data."
                ),
                diagnostics={"terms": terms},
            ),
            stacklevel=3,
        )

    def _compute_statistics(self) -> None:
        """Compute t-statistics, p-values, and confidence intervals"""
        stats = _scipy_stats()
        index = self.params.index
        params = self.params.to_numpy(dtype=float, copy=False)
        std_errors = self.std_errors.to_numpy(dtype=float, copy=False)
        with np.errstate(divide="ignore", invalid="ignore"):
            tvalues = params / std_errors
        # t(df) or z, by the fit's own convention: data_info['inference'] ==
        # 'z' for likelihood-based fits, data_info['df_inference'] for G - 1
        # under clustering, else df_resid (see postestimation._covariance).
        df_resid = self._coefficient_df()
        self.tvalues = pd.Series(tvalues, index=index)
        # Labelled like params / std_errors / tvalues; a bare ndarray here
        # made ``r.pvalues['x']`` fail on sp.regress results (UCT replication).
        self.pvalues = pd.Series(2 * stats.t.sf(np.abs(tvalues), df_resid), index=index)

        # Intervals at the fit-time level (95% unless ``alpha`` was given).
        t_crit = stats.t.ppf(1 - self.alpha / 2, df_resid)
        self.conf_int_lower = pd.Series(params - t_crit * std_errors, index=index)
        self.conf_int_upper = pd.Series(params + t_crit * std_errors, index=index)

    def _inference_df(self) -> float:
        """Reference-distribution degrees of freedom (``inf`` means z).

        Reads only ``data_info``, so fits that record nothing keep the
        long-standing ``df_resid`` rule.
        """
        from ..postestimation._covariance import inference_df

        return inference_df(self, stores=("data_info",))

    def _coefficient_df(self) -> Any:
        """Degrees of freedom for each coefficient's t distribution.

        The scalar of :meth:`_inference_df` unless the fit recorded
        ``data_info['df_by_coefficient']`` (a mapping from coefficient name
        to df, as the Bell-McCaffrey correction gives), in which case an
        array aligned with ``params``; names it does not cover fall back to
        the scalar.
        """
        scalar = self._inference_df()
        per = self.data_info.get("df_by_coefficient")
        if per is None:
            return scalar
        aligned = pd.Series(per, dtype=float).reindex(self.params.index)
        return aligned.fillna(scalar).to_numpy(dtype=float)

    def summary(self, alpha: Optional[float] = None) -> str:
        """
        Generate a summary table of results

        Parameters
        ----------
        alpha : float, optional
            Significance level for confidence intervals. Defaults to the
            level requested at fit time (0.05 unless the estimator was
            called with ``alpha=``).

        Returns
        -------
        str
            Formatted summary table
        """
        alpha = self.alpha if alpha is None else alpha
        alpha = _validate_probability(alpha, name="alpha")
        # Label by the reference distribution the p-values actually use:
        # likelihood-based fits (and fits with no residual df) report z.
        stat = "z" if not np.isfinite(self._inference_df()) else "t"
        # Recompute the bounds at the requested level: the stored
        # ``conf_int_lower/upper`` are at the fit-time level, and printing
        # them under a different alpha's column labels mislabelled the table.
        ci = self.conf_int(alpha)
        coef_table = pd.DataFrame(
            {
                "Coefficient": self.params,
                "Std. Error": self.std_errors,
                f"{stat}-statistic": self.tvalues,
                f"P>|{stat}|": self.pvalues,
                f"[{alpha / 2:.3f}": ci.iloc[:, 0],
                f"{1 - alpha / 2:.3f}]": ci.iloc[:, 1],
            }
        )

        if (self.model_info or {}).get("inference") == "unavailable":
            # coef_only=True: no standard errors exist, so the statistic,
            # p-value and interval columns would be NaN under a z label.
            coef_table = coef_table[["Coefficient"]]

        # Format the output
        output = []
        output.append("=" * 80)
        output.append(f"Model: {self.model_info.get('model_type', 'Unknown')}")
        output.append(f"Method: {self.model_info.get('method', 'Unknown')}")
        if "dependent_var" in self.data_info:
            output.append(f"Dependent Variable: {self.data_info['dependent_var']}")
        output.append("=" * 80)

        # Add coefficient table
        output.append(coef_table.to_string(float_format="%.4f"))

        # The variance and reference distribution behind the t / p columns:
        # identical SEs give different p-values under t(N-K), t(G-1) and z.
        try:
            from ._inference_rule import inference_lines

            output.append("")
            output.extend(inference_lines(self.inference_rule()))
        except Exception as exc:  # the table must print regardless
            output.append(f"(inference rule unavailable: {type(exc).__name__})")

        stored_ci = self.data_info.get("stored_ci")
        if stored_ci:
            covered = stored_ci.get("coefficients")
            which = "" if not covered else f" ({', '.join(map(str, covered))})"
            output.append(f"Intervals{which}: {stored_ci.get('method')}")

        # Add model diagnostics
        if self.diagnostics:
            output.append("")
            output.append("Model Diagnostics:")
            output.append("-" * 20)
            width = max(20, *(len(str(k)) for k in self.diagnostics))
            for key, value in self.diagnostics.items():
                if isinstance(value, (float, np.floating)) and np.isnan(value):
                    # A statistic the model does not define (R-squared of
                    # a Poisson fit): a row reading "nan" says nothing.
                    continue
                if isinstance(value, (bool, np.bool_)) or value is None:
                    text = str(value)
                elif isinstance(value, (int, np.integer)):
                    text = f"{int(value):d}"
                elif isinstance(value, (float, np.floating)):
                    text = f"{value:.4f}"
                else:
                    text = str(value)
                output.append(f"{key:{width}s}: {text}")

        output.append("=" * 80)
        from ._report import summary_block

        output = list(output) + summary_block(self)
        return SummaryText("\n".join(output))

    def inference_rule(self) -> Dict[str, Any]:
        """The variance, reference distribution and small-sample convention.

        Coefficients and standard errors can agree with another program
        while t / F / p values do not, because the statistics are referred
        to a different distribution (t(N-K), t(G-1) or z) or the variance
        carries a different finite-sample factor. This states the rule the
        fit used, as recorded by the estimator; ``summary()`` prints it.

        Returns
        -------
        dict
            ``vcov``, ``distribution`` (``'t'`` / ``'z'``), ``df``,
            ``joint_test``, ``n_obs``, and when recorded ``n_clusters``,
            ``small``, ``ssc``, ``n_rows``, ``n_groups``, ``notes``.

        Examples
        --------
        >>> import numpy as np, pandas as pd
        >>> import statspai as sp
        >>> rng = np.random.default_rng(0)
        >>> df = pd.DataFrame({"x": rng.normal(size=60), "g": np.repeat(range(12), 5)})
        >>> df["y"] = df.x + rng.normal(size=60)
        >>> sp.regress("y ~ x", data=df, cluster="g").inference_rule()["df"]
        11
        """
        from ._inference_rule import inference_rule

        return inference_rule(self)

    def normal_reference(self) -> "EconometricResults":
        """A copy of the fit whose tests and intervals use the standard normal.

        ``sp.regress`` refers a coefficient to Student's t (with the
        residual degrees of freedom, or G - 1 under clustering), as Stata
        ``regress`` and R ``lm`` / ``fixest`` do. Some published tables
        report normal-reference p-values instead (statsmodels
        ``use_t=False``, Stata ``ivreg2`` without ``small``). This returns
        the same estimates and standard errors with p-values, confidence
        intervals, ``sp.test`` and ``sp.regtable`` stars on z; the fit it
        is called on is left as it was.

        Returns
        -------
        EconometricResults
            ``inference_rule()["distribution"]`` is ``"z"`` on the copy.

        Examples
        --------
        >>> import numpy as np, pandas as pd
        >>> import statspai as sp
        >>> rng = np.random.default_rng(0)
        >>> df = pd.DataFrame({"x": rng.normal(size=12)})
        >>> df["y"] = df["x"] + rng.normal(size=12)
        >>> fit = sp.regress("y ~ x", data=df)
        >>> z = fit.normal_reference()
        >>> bool(z.pvalues["x"] < fit.pvalues["x"])   # z tails are thinner
        True
        >>> bool(np.isclose(z.std_errors["x"], fit.std_errors["x"]))
        True
        """
        import copy as _copy

        from ..exceptions import MethodIncompatibility

        if (self.model_info or {}).get("inference") == "unavailable":
            raise MethodIncompatibility(
                "normal_reference(): this fit has no variance, so there is "
                "no test to refer to a distribution.",
                recovery_hint="Refit without coef_only=True.",
            )
        if "stored_ci" in (self.data_info or {}):
            raise MethodIncompatibility(
                "normal_reference(): this fit carries intervals from its own "
                f"method ({self.data_info['stored_ci'].get('method')}), which a "
                "normal reference would overwrite.",
                recovery_hint="Use the intervals the fit reports.",
            )
        out = _copy.copy(self)
        out.model_info = dict(self.model_info or {})
        out.data_info = {
            k: v
            for k, v in (self.data_info or {}).items()
            if k not in ("df_by_coefficient", "df_joint_test")
        }
        out.data_info["inference"] = "z"
        out._compute_statistics()
        return out

    def conf_int(
        self, alpha: Optional[float] = None, method: str = "wald"
    ) -> pd.DataFrame:
        """
        Return confidence intervals for parameters

        Parameters
        ----------
        alpha : float, optional
            Significance level. Defaults to the fit-time level (0.05 unless
            the estimator was called with ``alpha=``).
        method : {"wald", "profile"}, default "wald"
            ``"profile"`` gives the profile-likelihood intervals of
            ``sp.profile_ci`` (R ``confint(glm(...))``), for logit, probit,
            cloglog, Poisson, negative binomial and GLM fits.

        Returns
        -------
        pd.DataFrame
            Confidence intervals
        """
        if method == "profile":
            from ..postestimation.profile_ci import profile_ci

            return profile_ci(self, alpha=alpha)
        if method != "wald":
            raise MethodIncompatibility(
                f"conf_int: method={method!r} is not one of 'wald', 'profile'.",
                recovery_hint="method='profile' for profile-likelihood intervals.",
            )
        alpha = self.alpha if alpha is None else alpha
        alpha = _validate_probability(alpha, name="alpha")
        stats = _scipy_stats()
        t_crit = stats.t.ppf(1 - alpha / 2, self._coefficient_df())
        lower = self.params - t_crit * self.std_errors
        upper = self.params + t_crit * self.std_errors
        stored = self.data_info.get("stored_ci")
        if stored:
            # Intervals that are not estimate +/- critical value x SE (a
            # bootstrap confidence set): they exist only at the level they
            # were computed at, and are what the fit reports.
            level = float(stored.get("alpha", self.alpha))
            if abs(alpha - level) > 1e-12:
                raise MethodIncompatibility(
                    f"The intervals of this fit are {stored.get('method')}, "
                    f"computed at alpha={level:g}; they cannot be rescaled "
                    f"to alpha={alpha:g}.",
                    recovery_hint=(
                        "Refit with the level you want, or build the "
                        "interval for one coefficient with "
                        "sp.wild_cluster_boot(..., alpha=, "
                        "confidence_set=True)."
                    ),
                    diagnostics={"alpha": alpha, "stored_alpha": level},
                )
            lo = pd.Series(self.conf_int_lower, index=self.params.index)
            hi = pd.Series(self.conf_int_upper, index=self.params.index)
            have = lo.notna() & hi.notna()
            lower = lower.where(~have, lo)
            upper = upper.where(~have, hi)

        return pd.DataFrame(
            {f"{alpha / 2:.3f}": lower, f"{1 - alpha / 2:.3f}": upper},
            index=self.params.index,
        )

    # ------------------------------------------------------------------
    # NOTE on cross-estimator tidy surface
    # ------------------------------------------------------------------
    # We intentionally do NOT add ``.estimate`` / ``.se`` / ``.pvalue`` /
    # ``.ci`` aliases to ``EconometricResults``: those names mean "the
    # single treatment effect" on :class:`CausalResult` (scalar) but would
    # have to mean "the coefficient vector" on multi-coef estimators
    # (Series) — and downstream code like ``if hasattr(r, 'estimate'):
    # est = r.estimate`` (workflow dispatch, agent serialisers) relies on
    # their absence to distinguish the two result types.  Adding the
    # aliases broke that dispatch in round-1 and is not worth the
    # ambiguity.
    #
    # The correct cross-estimator tidy surface is :meth:`tidy` (defined
    # below), which returns a long-format DataFrame on BOTH result types.
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Broom-style tidy interface (EconometricResults)
    # ------------------------------------------------------------------

    @boundary_method
    def tidy(self, conf_level: Optional[float] = None) -> pd.DataFrame:
        """Return a long-format DataFrame of coefficients, broom-style.

        Parameters
        ----------
        conf_level : float, optional
            Confidence level of the interval columns. Defaults to the
            fit-time level (0.95 unless the estimator was called with
            ``alpha=``).

        Columns
        -------
        term : str
            Variable / coefficient name.
        estimate : float
        std_error : float
        statistic : float
            t-statistic.
        p_value : float
        conf_low, conf_high : float
            Two-sided conf_level CI.

        Examples
        --------
        >>> import numpy as np, pandas as pd
        >>> import statspai as sp
        >>> rng = np.random.default_rng(0)
        >>> df = pd.DataFrame({"x1": rng.normal(size=100), "x2": rng.normal(size=100)})
        >>> df["y"] = 1 + df.x1 - df.x2 + rng.normal(size=100)
        >>> result = sp.regress("y ~ x1 + x2", data=df)
        >>> result.tidy().columns[:3].tolist()
        ['term', 'estimate', 'std_error']

        See Also
        --------
        glance : 1-row model-level summary (R^2, F, N, AIC, BIC).
        """
        if conf_level is None:
            conf_level = 1 - self.alpha
        conf_level = _validate_probability(conf_level, name="conf_level")
        alpha = 1 - conf_level
        # conf_int() knows when the fit stores its own intervals (a
        # bootstrap confidence set) instead of estimate +/- crit x SE.
        bounds = self.conf_int(alpha)
        lo, hi = bounds.iloc[:, 0], bounds.iloc[:, 1]

        def _arr(x: Any) -> np.ndarray:
            return np.asarray(x.values if hasattr(x, "values") else x)

        return pd.DataFrame(
            {
                "term": list(self.params.index),
                "estimate": _arr(self.params),
                "std_error": _arr(self.std_errors),
                "statistic": _arr(self.tvalues),
                "p_value": _arr(self.pvalues),
                "conf_low": _arr(lo),
                "conf_high": _arr(hi),
            }
        )

    def coef(self, term: str, conf_level: Optional[float] = None) -> pd.Series:
        """One coefficient's full inference row as a named Series.

        Shorthand for ``result.tidy().set_index("term").loc[term]`` —
        the estimate, standard error, t-statistic, p-value, and CI for
        a single term without the indexing dance.

        Parameters
        ----------
        term : str
            Coefficient name as it appears in ``params`` / ``tidy()``.
        conf_level : float, optional
            CI level for ``conf_low`` / ``conf_high``. Defaults to the
            fit-time level, as :meth:`tidy` does (0.95 unless the
            estimator was called with ``alpha=``).

        Returns
        -------
        pd.Series
            Index: ``estimate``, ``std_error``, ``statistic``,
            ``p_value``, ``conf_low``, ``conf_high``; name = ``term``.

        Examples
        --------
        >>> import numpy as np, pandas as pd
        >>> import statspai as sp
        >>> rng = np.random.default_rng(0)
        >>> x = rng.normal(size=200)
        >>> df = pd.DataFrame({"y": 2.0 * x + rng.normal(size=200), "x": x})
        >>> row = sp.regress("y ~ x", data=df).coef("x")
        >>> bool(abs(row["estimate"] - 2.0) < 0.2)
        True
        >>> bool(row["p_value"] < 0.01)
        True
        """
        table = self.tidy(conf_level=conf_level).set_index("term")
        if term not in table.index:
            raise MethodIncompatibility(
                f"Unknown coefficient {term!r}.",
                recovery_hint=(f"Available terms: {list(table.index)}."),
            )
        row = table.loc[term]
        row.name = term
        return row

    def test(self, hypothesis: str) -> Dict[str, Any]:
        """Wald test of linear restrictions -- Stata's ``test`` after a fit.

        Shorthand for :func:`statspai.test` ``(result, hypothesis)``.

        Parameters
        ----------
        hypothesis : str
            ``"x1 = 0"``, ``"x1 = x2"``, ``"x1 = x2 = 0"`` (joint) or
            ``"x1 + x2 = 1"``.

        Returns
        -------
        dict
            ``statistic`` (F), ``pvalue``, ``df``, ``chi2``, ``hypothesis``.

        Examples
        --------
        >>> import numpy as np, pandas as pd
        >>> import statspai as sp
        >>> rng = np.random.default_rng(0)
        >>> x1, x2 = rng.normal(size=200), rng.normal(size=200)
        >>> df = pd.DataFrame({"y": x1 + x2 + rng.normal(size=200),
        ...                    "x1": x1, "x2": x2})
        >>> out = sp.regress("y ~ x1 + x2", data=df).test("x1 = x2")
        >>> bool(out["pvalue"] > 0.01)
        True
        """
        from ..postestimation.hypothesis import test as _test

        return _test(self, hypothesis)

    def lincom(self, expression: str, alpha: float = 0.05) -> Dict[str, Any]:
        """Linear combination of coefficients -- Stata's ``lincom``.

        Shorthand for :func:`statspai.lincom` ``(result, expression, alpha)``.

        Parameters
        ----------
        expression : str
            ``"x1 + x2"``, ``"x1 - x2"``, ``"2*x1 + 3*x2"``.
        alpha : float, default 0.05
            Significance level for the confidence interval.

        Returns
        -------
        dict
            Estimate, standard error, test statistic, p-value and CI.

        Examples
        --------
        >>> import numpy as np, pandas as pd
        >>> import statspai as sp
        >>> rng = np.random.default_rng(0)
        >>> x1, x2 = rng.normal(size=200), rng.normal(size=200)
        >>> df = pd.DataFrame({"y": x1 + x2 + rng.normal(size=200),
        ...                    "x1": x1, "x2": x2})
        >>> out = sp.regress("y ~ x1 + x2", data=df).lincom("x1 + x2")
        >>> sorted(out)  # doctest: +NORMALIZE_WHITESPACE
        ['ci', 'df', 'distribution', 'estimate', 'expression', 'pvalue', 'se',
         'statistic', 'z']
        """
        from ..postestimation.hypothesis import lincom as _lincom

        return _lincom(self, expression, alpha=alpha)

    @boundary_method
    def glance(self) -> pd.DataFrame:
        """Return a 1-row DataFrame of model-level statistics, broom-style.

        Columns (present subset depends on the model type)
        --------------------------------------------------
        nobs : int
        r_squared : float
        adj_r_squared : float
        f_statistic : float
        f_p_value : float
        aic, bic : float
        df_resid, df_model : int
        method : str
            Estimation method label.

        See Also
        --------
        tidy : long-format coefficient table.
        """
        g: Dict[str, Any] = {}
        g["method"] = self.model_info.get(
            "method", self.model_info.get("model_type", "")
        )
        if "nobs" in self.data_info:
            g["nobs"] = int(self.data_info["nobs"])
        key_map = {
            "R-squared": "r_squared",
            "Adj R-squared": "adj_r_squared",
            "F-statistic": "f_statistic",
            "F p-value": "f_p_value",
            "Prob (F-statistic)": "f_p_value",
            "AIC": "aic",
            "BIC": "bic",
            "Log-Likelihood": "log_likelihood",
            "Root MSE": "rmse",
        }
        for src, dst in key_map.items():
            if src in self.diagnostics and dst not in g:
                v = self.diagnostics[src]
                if isinstance(v, (int, float, np.integer, np.floating)):
                    g[dst] = float(v)
        if "df_resid" in self.data_info:
            dr = self.data_info["df_resid"]
            # Cox / parametric-survival results store df_resid = inf to flag a
            # large-sample (normal) reference distribution; int(inf) raises
            # OverflowError, so pass non-finite degrees of freedom through.
            g["df_resid"] = int(dr) if np.isfinite(dr) else float(dr)
        if "df_model" in self.data_info:
            dm = self.data_info["df_model"]
            g["df_model"] = int(dm) if np.isfinite(dm) else float(dm)
        return pd.DataFrame([g])

    def fixef(self) -> Dict[str, pd.Series]:
        """Estimated fixed effects of a ``sp.feols`` / ``fepois`` / ``feglm`` fit.

        R ``fixest::fixef`` / Stata ``reghdfe, savefe``: one Series per
        absorbed effect, indexed by its levels, on the scale of the linear
        index. Effects are identified up to one constant per connected set
        of levels (per additional effect); the normalisation is fixest's
        (see :mod:`statspai.fixest._fixef`). Sums of effects, and so
        predictions, do not depend on it.

        Returns
        -------
        dict of str to pd.Series

        Examples
        --------
        >>> import numpy as np, pandas as pd
        >>> import statspai as sp
        >>> rng = np.random.default_rng(0)
        >>> d = pd.DataFrame({"g": rng.integers(0, 5, 200), "x": rng.normal(size=200)})
        >>> d["y"] = d.g + 0.5 * d.x + rng.normal(size=200)
        >>> fit = sp.feols("y ~ x | g", d)
        >>> fe = fit.fixef()["g"]
        >>> len(fe)
        5
        """
        from ..fixest._fixef import fixef as _fixef

        return _fixef(self)

    @accepts_frames
    def predict(
        self,
        data: Optional[pd.DataFrame] = None,
        what: str = "mean",
        alpha: float = 0.05,
        *,
        newdata: Optional[pd.DataFrame] = None,
        as_series: bool = False,
    ) -> Union[np.ndarray, pd.Series, pd.DataFrame]:
        """
        Generate predictions from the fitted model.

        Parameters
        ----------
        data : pd.DataFrame, optional
            New data for out-of-sample prediction, holding the variables of
            the formula (the design -- ``I(x**2)``, ``np.log(x)``, ``C(g)``,
            interactions -- is rebuilt from them). If None, the estimation
            sample is used. After a fit with absorbed fixed effects
            (``sp.feols`` / ``fepois`` / ``feglm`` with ``| fe``) the
            prediction adds the estimated effects of each row's levels, as
            R ``fixest``'s ``predict`` does; a level the fit never saw
            gives NaN, with a warning.
        what : {"mean", "link", "confidence", "prediction"}, default "mean"
            - ``"mean"`` -- the predicted mean of the outcome. For a model
              with a link function (``sp.glm``, ``sp.poisson``, ``sp.nbreg``)
              this is on the scale of the outcome, in and out of sample.
            - ``"link"`` -- the linear index ``x'b``.
            - ``"confidence"`` -- the predicted mean with its standard error
              and a ``1 - alpha`` confidence interval for ``E[y | x]``. With
              a link function the interval is built for the linear index and
              mapped to the scale of the outcome.
            - ``"prediction"`` -- a ``1 - alpha`` prediction interval for a
              new observation of a linear model, which adds the error
              variance ``s^2`` to the variance of the estimated mean. It
              assumes homoskedastic errors whatever covariance estimator the
              fit used, and is not defined after a weighted fit.
        alpha : float, default 0.05
            One minus the coverage of the interval.
        newdata : pd.DataFrame, optional
            Alias of ``data`` (the R spelling).
        as_series : bool, default False
            ``True`` returns the point predictions as a ``pd.Series`` on the
            row labels of ``data``, or of the rows the fit used when
            ``data`` is None (:attr:`sample_index`), so that
            ``df["yhat"] = fit.predict(as_series=True)`` also works when
            rows were dropped for missing values.

        Returns
        -------
        np.ndarray, pd.Series or pd.DataFrame
            The predictions (``"mean"``, ``"link"``), or a DataFrame with
            columns ``yhat``, ``se``, ``lower``, ``upper``.

        Examples
        --------
        >>> import numpy as np, pandas as pd
        >>> import statspai as sp
        >>> rng = np.random.default_rng(0)
        >>> df = pd.DataFrame({"x": rng.normal(size=200)})
        >>> df["y"] = 1.0 + 0.5 * df["x"] + rng.normal(size=200)
        >>> fit = sp.regress("y ~ x + I(x**2)", data=df)
        >>> new = pd.DataFrame({"x": [0.0, 1.0]})
        >>> fit.predict(new).shape
        (2,)
        >>> list(fit.predict(new, what="prediction").columns)
        ['yhat', 'se', 'lower', 'upper']
        """
        from .._deferred import stats as _stats

        valid = ("mean", "link", "confidence", "prediction")
        if what not in valid:
            raise MethodIncompatibility(
                f"`what` must be one of {valid}; got {what!r}.",
                recovery_hint="Use what='mean', 'link', 'confidence' or "
                "'prediction'.",
                diagnostics={"what": repr(what)},
            )
        if newdata is not None:
            if data is not None:
                raise MethodIncompatibility(
                    "predict(): pass the new data once, as data= or newdata=.",
                    recovery_hint="Drop one of data= / newdata=.",
                )
            data = newdata
        if as_series and what in ("mean", "link"):
            from ._fitted_series import sample_series

            values = self.predict(data, what=what, alpha=alpha)
            return sample_series(
                values,
                self.sample_index if data is None else data.index,
                "predictions",
                "predict()",
            )
        inverse = self._inverse_link()
        from ..fixest._fixef import has_fixed_effects

        absorbed = has_fixed_effects(self)

        # In-sample point predictions: the stored fitted values
        if data is None and what == "mean":
            fv = self.data_info.get("fitted_values")
            if fv is not None:
                return np.asarray(fv)
            raise NotImplementedError(
                "In-sample fitted values not stored. "
                "Pass data= for out-of-sample prediction."
            )
        if self.params is None or not isinstance(self.params, pd.Series):
            raise NotImplementedError("Prediction not available for this model type.")

        index: Any = None
        if data is None and absorbed:
            # the stored design is the within-transformed one
            raise MethodIncompatibility(
                "predict(): the fit absorbed fixed effects, so its stored "
                f"design is demeaned; what={what!r} needs the data.",
                recovery_hint="Pass the estimation data as data=.",
            )
        if data is None:
            X = self.data_info.get("X")
            if X is None:
                raise MethodIncompatibility(
                    "The design matrix of the estimation sample is not stored "
                    "on this result.",
                    recovery_hint="Pass the estimation data as data=.",
                )
            X = np.asarray(X, dtype=float)
            offset = self._prediction_offset(None, X.shape[0])
        else:
            if not isinstance(data, pd.DataFrame):
                raise MethodIncompatibility(
                    "Out-of-sample prediction requires a pandas DataFrame.",
                    recovery_hint=(
                        "Pass a DataFrame containing the variables of the "
                        "fitted formula."
                    ),
                    diagnostics={"data_type": data.__class__.__name__},
                )
            X = self._prediction_design(data)
            offset = self._prediction_offset(data, X.shape[0])
            index = data.index
        from ..postestimation._covariance import coefficient_scale

        # irr=True reports exp(b); the linear index uses b (Stata e(b)).
        on_b = coefficient_scale(self)
        beta = np.asarray(on_b.params, dtype=float)
        if X.shape[1] != beta.shape[0]:
            raise MethodIncompatibility(
                f"The prediction design has {X.shape[1]} columns but the model "
                f"has {beta.shape[0]} coefficients.",
                recovery_hint="Pass data with the variables of the fitted formula.",
            )
        eta = X @ beta + offset
        if what == "link":
            return np.asarray(eta)
        if what == "mean":
            return np.asarray(inverse(eta) if inverse is not None else eta)

        if not 0.0 < float(alpha) < 1.0:
            raise MethodIncompatibility(
                f"alpha must lie strictly between 0 and 1; got {alpha!r}.",
                recovery_hint="Use alpha=0.05 for 95% intervals.",
            )
        cov = (getattr(on_b, "data_info", None) or {}).get("var_cov")
        if cov is None and on_b is self:
            cov = getattr(self, "_var_cov", None)
        if cov is None:
            raise MethodIncompatibility(
                "This result carries no coefficient covariance matrix, so the "
                "standard error of a prediction is not available.",
                recovery_hint="Use what='mean' for point predictions.",
            )
        cov = np.asarray(cov, dtype=float)
        var_mean = np.maximum(np.einsum("ij,jk,ik->i", X, cov, X), 0.0)
        df_resid = self.data_info.get("df_resid", np.inf)
        # The interval of the mean uses the reference distribution of the
        # coefficients' own intervals: t(G - 1) under clustering, z for
        # likelihood fits (Stata margins after regress, vce(cluster) / glm).
        # The residual df gave a prediction at x = 0 a different interval
        # from the intercept's. A prediction interval is dominated by the
        # error variance s^2 and keeps t(N - K), as R predict.lm.
        df_ref = (
            self._inference_df()
            if what == "confidence"
            else (np.inf if df_resid is None else float(df_resid))
        )
        if inverse is not None or not np.isfinite(df_ref):
            crit = float(_stats.norm.ppf(1.0 - alpha / 2.0))
        else:
            crit = float(_stats.t.ppf(1.0 - alpha / 2.0, df_ref))

        if what == "prediction":
            if inverse is not None:
                raise MethodIncompatibility(
                    "A prediction interval for a new observation is defined "
                    "here for linear models only.",
                    recovery_hint="Use what='confidence' for the interval of "
                    "the conditional mean.",
                )
            weighted = any(
                self.data_info.get(key) is not None
                for key in ("analytic_weights", "weights")
            )
            resid = self.data_info.get("residuals")
            if weighted or resid is None or not np.isfinite(df_resid):
                raise MethodIncompatibility(
                    "A prediction interval needs the error variance of a new "
                    "observation, which this fit does not define"
                    + (
                        " (after a weighted fit it depends on the weight of "
                        "the new observation)."
                        if weighted
                        else "."
                    ),
                    recovery_hint="Use what='confidence' for the interval of "
                    "the conditional mean.",
                )
            resid = np.asarray(resid, dtype=float)
            sigma2 = float(resid @ resid) / float(df_resid)
            se = np.sqrt(var_mean + sigma2)
        else:
            se = np.sqrt(var_mean)

        lower, upper = eta - crit * se, eta + crit * se
        yhat = eta
        if inverse is not None:
            # delta-method standard error on the scale of the outcome; the
            # interval is the mapped interval of the index, which stays
            # inside the range of the outcome
            step = 1e-6 * np.maximum(1.0, np.abs(eta))
            slope = (inverse(eta + step) - inverse(eta - step)) / (2.0 * step)
            yhat, se = inverse(eta), np.abs(slope) * se
            lo, hi = inverse(lower), inverse(upper)
            lower, upper = np.minimum(lo, hi), np.maximum(lo, hi)
        return pd.DataFrame(
            {"yhat": yhat, "se": se, "lower": lower, "upper": upper}, index=index
        )

    def _inverse_link(self) -> Any:
        """Inverse link of the model, or None for a linear model."""
        link_obj = self.data_info.get("link_obj")
        if link_obj is not None and hasattr(link_obj, "inverse"):
            name = str(getattr(link_obj, "name", "")).lower()
            return None if name == "identity" else link_obj.inverse
        name = str((self.model_info or {}).get("link") or "identity").lower()
        if name in ("identity", "none", ""):
            return None
        from scipy import special as _special

        from .._deferred import stats as _stats

        known = {
            "log": np.exp,
            "logit": _special.expit,
            "probit": _stats.norm.cdf,
            "cloglog": lambda eta: -np.expm1(-np.exp(eta)),
            "inverse": lambda eta: 1.0 / eta,
        }
        if name not in known:
            raise MethodIncompatibility(
                f"predict() does not know the inverse of the {name!r} link "
                "of this model.",
                recovery_hint="Use what='link' for the linear index.",
            )
        return known[name]

    def _prediction_design(self, data: pd.DataFrame) -> np.ndarray:
        """The model's design matrix evaluated on ``data``."""
        from ..postestimation._design import (
            _INTERCEPT_TOKENS,
            design_for,
            reject_unseen_levels,
        )

        # coefficients named after a column: the column has to be there,
        # and numeric
        plain = [
            str(name)
            for name in self.params.index
            if str(name) not in _INTERCEPT_TOKENS and str(name).isidentifier()
        ]
        missing = [name for name in plain if name not in data.columns]
        if missing:
            raise MethodIncompatibility(
                f"Prediction data missing column(s): {missing}",
                recovery_hint=("Add the missing columns to the prediction DataFrame."),
                diagnostics={"missing_columns": missing},
            )
        text = [name for name in plain if not pd.api.types.is_numeric_dtype(data[name])]
        if text:
            raise MethodIncompatibility(
                f"Prediction columns must be numeric: {text}.",
                recovery_hint=(
                    "Coerce prediction data columns to numeric values "
                    "before calling predict()."
                ),
                diagnostics={"columns": text},
            )
        # a level the fit never saw has zeros in every dummy of its factor
        # and would be predicted as the reference level
        reject_unseen_levels(self.data_info.get("factor_levels"), data)
        try:
            return np.asarray(design_for(self, data).build(data), dtype=float)
        except MethodIncompatibility as exc:
            # New rows need not show every level of a factor (a forecast
            # for one region). The dummies of the model name the levels it
            # was fitted with: add one scratch row per missing level so the
            # coding is rebuilt as at fit time, then keep the real rows.
            padded = self._with_fitted_levels(data)
            if padded is not None:
                try:
                    X = design_for(self, padded).build(padded)
                    return np.asarray(X, dtype=float)[: len(data)]
                except MethodIncompatibility as retry:
                    # the coding still cannot be rebuilt (the reference
                    # level is unknown): report that
                    exc = retry
            message = str(exc).split("\n")[0].replace("margins: ", "")
            raise MethodIncompatibility(
                f"predict(): {message}",
                recovery_hint=(
                    "Pass a DataFrame with every variable of the fitted "
                    "formula; a factor needs the levels it had at fit time."
                ),
            ) from exc
        except Exception as exc:  # patsy and pandas raise many types
            raise MethodIncompatibility(
                "predict(): could not build the design matrix on the new data "
                f"({type(exc).__name__}: {exc}).",
                recovery_hint=(
                    "Pass a DataFrame with every variable of the fitted "
                    "formula, numeric and without missing values."
                ),
            ) from exc

    def _with_fitted_levels(self, data: pd.DataFrame) -> Optional[pd.DataFrame]:
        """``data`` followed by one row per factor level the model has a
        dummy for and ``data`` lacks; None when there is nothing to add."""
        from ..postestimation._design import CAT_TERM_RE

        if len(data) == 0:
            return None
        wanted: Dict[str, List[str]] = {}
        for term in map(str, self.params.index):
            for part in term.split(":"):
                match = CAT_TERM_RE.match(part.strip())
                if match and match.group(1) in data.columns:
                    wanted.setdefault(match.group(1), []).append(match.group(2))
        rows = []
        for var, levels in wanted.items():
            column = data[var]
            present = {str(v) for v in column.dropna().unique()}
            numeric = pd.api.types.is_numeric_dtype(column)
            for level in dict.fromkeys(levels):
                value: Any = level
                if numeric:
                    try:
                        value = float(level)
                    except ValueError:
                        return None
                    if any(float(p) == value for p in present):
                        continue
                elif level in present:
                    continue
                row = data.iloc[[0]].copy()
                row[var] = value
                rows.append(row)
        if not rows:
            return None
        return pd.concat([data] + rows, ignore_index=True)

    def _prediction_offset(self, data: Optional[pd.DataFrame], n: int) -> np.ndarray:
        """Offset of the linear index (``offset=``, log of ``exposure=``)."""
        from ..postestimation._design import model_setting

        total = np.zeros(n)
        for key, transform in (("offset", None), ("exposure", np.log)):
            setting = model_setting(self, key)
            if setting is None:
                continue
            if data is None or not isinstance(setting, str):
                values = np.asarray(setting, dtype=float)
                if isinstance(setting, str) or values.shape != (n,):
                    raise MethodIncompatibility(
                        f"predict(): the model has an {key}; pass data= with "
                        "that column to predict.",
                        recovery_hint=f"Include the {key} column in data=.",
                    )
            else:
                if setting not in data.columns:
                    raise MethodIncompatibility(
                        f"predict(): the model's {key} column {setting!r} is "
                        "not in the new data.",
                        recovery_hint=f"Add {setting!r} to the DataFrame.",
                    )
                values = data[setting].to_numpy(dtype=float)
            total = total + (transform(values) if transform is not None else values)
        if data is not None:
            from ..fixest._fixef import fe_offset

            # absorbed fixed effects enter the index like an offset
            total = total + fe_offset(self, data, unseen="nan")
        return total

    @property
    def sample_index(self) -> Optional[pd.Index]:
        """Labels of the data rows the fit used (``e(sample)``).

        In the order of :meth:`fitted_values` and :meth:`residuals`; rows
        dropped for missing values (or as singletons) are absent. ``None``
        when the fit did not record its sample (array input).
        """
        idx = (getattr(self, "data_info", None) or {}).get("sample_index")
        return None if idx is None else pd.Index(idx)

    @array_method(hint=", or result.residuals(as_series=True) for a Series")
    def residuals(self, as_series: bool = False) -> Any:
        """
        Residuals on the estimation sample.

        Response residuals ``y - fitted_values()`` (for a model with a link,
        on the scale of the outcome); ``sp.glm`` also stores Pearson and
        deviance residuals in ``data_info``. After ``sp.feols`` with
        absorbed effects they are net of the estimated effects (the fitted
        values include them). After ``sp.panel(method='fe' | 'twoway' |
        'fd')`` they are the residuals of the transformed (within or
        first-differenced) model, so ``y`` is not ``fitted + residual``
        there; a first difference sits on the row of the later period.

        The array has one value per row the fit used. After rows with
        missing values were dropped it is shorter than the data, and
        ``df["u"] = fit.residuals()`` stops in pandas ("Length of values
        ... does not match length of index"). Write ``df["u"] =
        fit.residuals(as_series=True)``: the dropped rows get NaN.

        Parameters
        ----------
        as_series : bool, default False
            ``False`` returns the stored array, as before. ``True`` returns
            a ``pd.Series`` indexed by :attr:`sample_index`, the labels of
            the rows the fit used, so the residuals line up with the data
            after listwise deletion (dates for a date-indexed frame).

        Returns
        -------
        np.ndarray, pd.Series or None
            ``None`` if the fit stores no residuals and ``as_series`` is
            False.

        Examples
        --------
        >>> import numpy as np, pandas as pd, statspai as sp
        >>> df = pd.DataFrame({"x": [1.0, 2.0, np.nan, 4.0, 5.0],
        ...                    "y": [1.1, 1.9, 3.2, 4.1, 4.8]})
        >>> r = sp.regress("y ~ x", data=df).residuals(as_series=True)
        >>> list(r.index)
        [0, 1, 3, 4]
        """
        if isinstance(as_series, str):
            raise MethodIncompatibility(
                f"residuals({as_series!r}): this result has response "
                "residuals only; the argument is as_series (True / False).",
                recovery_hint=(
                    "Pearson, deviance, Anscombe and working residuals are "
                    "sp.glm(...).residuals(type=...)."
                ),
            )
        values = self.data_info.get("residuals")
        if not as_series:
            return values
        from ._fitted_series import sample_series

        return sample_series(values, self.sample_index, "residuals", "residuals()")

    @array_method(hint=", or result.fitted_values(as_series=True) for a Series")
    def fitted_values(self, as_series: bool = False) -> Any:
        """
        Fitted values on the estimation sample.

        The predicted mean of the outcome (for a model with a link, on the
        scale of the outcome); the same numbers as ``predict()``. To add
        them to the data use ``df["yhat"] =
        fit.fitted_values(as_series=True)``, which also works after rows
        with missing values were dropped.

        Parameters
        ----------
        as_series : bool, default False
            ``False`` returns the stored array, as before. ``True`` returns
            a ``pd.Series`` indexed by :attr:`sample_index`.

        Returns
        -------
        np.ndarray, pd.Series or None
            ``None`` if the fit stores no fitted values and ``as_series``
            is False.
        """
        values = self.data_info.get("fitted_values")
        if not as_series:
            return values
        from ._fitted_series import sample_series

        return sample_series(
            values, self.sample_index, "fitted_values", "fitted_values()"
        )

    def next_steps(self, print_result: bool = False) -> List[Dict[str, str]]:
        """
        Agent-native workflow guidance: what to do after fitting this model.

        Returns a list of recommended next steps — diagnostics, robustness
        checks, sensitivity analysis, and export options — tailored to the
        model type (OLS, IV, panel, etc.).

        Parameters
        ----------
        print_result : bool, default False
            Also print the formatted recommendations to stdout. Off by
            default so calling ``next_steps()`` from an MCP
            stdio server, a CLI pipe or a batch job never writes a banner
            into the output stream; the return value is identical.

        Returns
        -------
        list of dict
            Each dict has keys: ``action``, ``reason``, ``priority``, ``category``.

        Examples
        --------
        >>> import numpy as np, pandas as pd
        >>> import statspai as sp
        >>> rng = np.random.default_rng(0)
        >>> df = pd.DataFrame({"x1": rng.normal(size=100), "x2": rng.normal(size=100)})
        >>> df["y"] = 1 + df.x1 - df.x2 + rng.normal(size=100)
        >>> result = sp.regress("y ~ x1 + x2", data=df)
        >>> steps = result.next_steps(print_result=False)
        >>> steps[0]["action"]
        "sp.estat(result, 'all')"
        """
        from .next_steps import _format_steps, econometric_next_steps

        steps = econometric_next_steps(self)
        if print_result:
            print(_format_steps(steps))
        return [s.to_dict() for s in steps]

    def _next_steps_html(self) -> str:
        from .next_steps import _steps_repr_html, econometric_next_steps

        return _steps_repr_html(econometric_next_steps(self))

    def violations(self) -> List[Dict[str, Any]]:
        """
        Agent-native structured list of assumption / diagnostic issues.

        Inspects stored diagnostics (first-stage F, standard error
        finiteness, …) and returns any flagged concerns as dicts with
        keys ``kind``, ``severity``, ``test``, ``value``, ``threshold``,
        ``message``, ``recovery_hint``, ``alternatives``.

        Returns
        -------
        list of dict
            Empty list if nothing flagged.

        Examples
        --------
        >>> import numpy as np, pandas as pd
        >>> import statspai as sp
        >>> rng = np.random.default_rng(0)
        >>> df = pd.DataFrame({"z": rng.normal(size=300), "c": rng.normal(size=300)})
        >>> df["x"] = df.z + rng.normal(size=300)
        >>> df["y"] = 1 + 0.5 * df.x + df.c + rng.normal(size=300)
        >>> result = sp.iv("y ~ (x ~ z) + c", data=df)
        >>> for v in result.violations():
        ...     if v['severity'] == 'error':
        ...         print(v['recovery_hint'])
        """
        from ._agent_summary import econometric_violations

        return econometric_violations(self)

    def report(self, data: Optional[pd.DataFrame] = None) -> Optional[Dict[str, Any]]:
        """
        The estimate and interval to report, given this fit's diagnostics.

        The conventional interval when no diagnostic fires; a robust
        interval when one does (for example the Anderson-Rubin set under a
        weak first stage); a refusal when no defensible interval exists.
        The fit's own numbers are unchanged and repeated under
        ``conventional``.

        Parameters
        ----------
        data : DataFrame, optional
            The estimation data, for reports that resample it (the wild
            cluster bootstrap interval under few clusters).

        Returns
        -------
        dict or None
            ``None`` when no reporting rule covers this result. Otherwise
            keys ``status`` (``'conventional'``, ``'adjusted'``,
            ``'caution'`` or ``'refuse'``), ``estimate``, ``ci``, ``level``,
            ``ci_method``, ``basis``, ``refuse``, ``conventional`` and
            ``alternatives``. See :func:`statspai.core._report.recommended_report`.

        Examples
        --------
        >>> import numpy as np, pandas as pd
        >>> import statspai as sp
        >>> rng = np.random.default_rng(0)
        >>> df = pd.DataFrame({"z": rng.normal(size=500)})
        >>> u = rng.normal(size=500)
        >>> df["x"] = 0.1 * df.z + u + rng.normal(size=500)
        >>> df["y"] = 0.5 * df.x + u + rng.normal(size=500)
        >>> rep = sp.iv("y ~ (x ~ z)", data=df).report()
        >>> rep["status"] in ("adjusted", "refuse")
        True
        """
        from ._report import recommended_report

        return recommended_report(self, data=data)

    def to_agent_summary(self) -> Dict[str, Any]:
        """
        JSON-ready *nested* summary for agent consumption.

        Unlike ``summary()`` (prose for humans) and ``tidy()`` (long-form
        DataFrame), this returns a plain ``dict`` with coefficients,
        scalar diagnostics, violations, and recommended next steps —
        suitable for feeding into an LLM tool loop or logging.

        Returns
        -------
        dict
            Keys: ``kind``, ``model_type``, ``robust``, ``n_obs``,
            ``df_resid``, ``dependent_var``, ``coefficients``,
            ``diagnostics``, ``violations``, ``next_steps``.

        See Also
        --------
        to_dict :
            Canonical *flat* agent payload — prefer
            ``to_dict(detail="agent")`` for new code.
            ``to_agent_summary`` is kept because it surfaces a richer
            ``kind`` / ``model_type`` / ``robust`` triplet that ``to_dict``
            collapses into a single ``method`` field; two methods, two
            intentionally different shapes.

        Examples
        --------
        >>> import numpy as np, pandas as pd
        >>> import statspai as sp
        >>> rng = np.random.default_rng(0)
        >>> df = pd.DataFrame({"x1": rng.normal(size=100), "x2": rng.normal(size=100)})
        >>> df["y"] = 1 + df.x1 - df.x2 + rng.normal(size=100)
        >>> result = sp.regress("y ~ x1", data=df)
        >>> import json
        >>> agent_payload = json.dumps(result.to_agent_summary(), default=str)
        >>> agent_payload.startswith("{")
        True
        """
        from ._agent_summary import econometric_agent_summary

        return econometric_agent_summary(self)

    @checks_export_path("word")
    def to_docx(self, filename: str, title: Optional[str] = None) -> None:
        """
        Export results to a Word (.docx) document.

        Parameters
        ----------
        filename : str
            Output path (.docx).
        title : str, optional
            Table title. Defaults to model type.
        """
        _result_to_docx(self, filename, title)

    # ------------------------------------------------------------------
    # Publication-quality table export (delegates to regtable)
    # ------------------------------------------------------------------
    #
    # Historically ``EconometricResults`` only exposed ``.to_docx()`` while
    # the richer LaTeX / HTML / Markdown / Excel / Word surface lived only
    # on :class:`CausalResult`.  That asymmetry meant ``sp.did(...).to_latex()``
    # worked but ``sp.regress(...).to_latex()`` raised ``AttributeError`` —
    # a confusing inconsistency for the same import.  We close the gap by
    # delegating to the canonical :func:`~statspai.output.regtable` renderer,
    # which already accepts a single ``EconometricResults`` and produces every
    # format with significance stars, SE-in-parentheses cells, fixed-effect
    # indicators and journal templates.  Every ``regtable()`` keyword argument
    # (``coef_labels``, ``keep``, ``drop``, ``order``, ``stats``, ``se_type``,
    # ``stars``, ``fmt``, ``template``, ``notes`` …) passes straight through,
    # so a single-model export gets the full power of the multi-model builder.

    def _as_regtable(self, *, title: Optional[str] = None, **kwargs: Any) -> Any:
        """Build a one-column ``RegtableResult`` wrapping this result.

        The import is local because :mod:`statspai.output` imports the
        result classes from :mod:`statspai.core` at module load — a
        module-level import here would create a circular import.
        """
        from ..output import regtable

        if title is None:
            title = kwargs.pop("title", None)
        else:
            kwargs.pop("title", None)
        return regtable(self, title=title, **kwargs)

    @staticmethod
    def _inject_latex_label(latex: str, label: str) -> str:
        """Insert ``\\label{...}`` after ``\\caption`` (or ``\\centering``)."""
        lines = latex.split("\n")
        anchor = None
        for i, ln in enumerate(lines):
            if ln.lstrip().startswith("\\caption"):
                anchor = i
                break
        if anchor is None:
            for i, ln in enumerate(lines):
                if ln.lstrip().startswith("\\centering"):
                    anchor = i
                    break
        if anchor is None:
            return latex
        lines.insert(anchor + 1, f"\\label{{{label}}}")
        return "\n".join(lines)

    @checks_export_path("latex")
    def to_latex(
        self,
        path: Optional[str] = None,
        *,
        caption: Optional[str] = None,
        label: Optional[str] = None,
        siunitx: bool = False,
        threeparttable: bool = False,
        siunitx_preamble: bool = False,
        booktabs: bool = False,
        **kwargs: Any,
    ) -> str:
        """Render the regression result as a publication-quality LaTeX table.

        A thin wrapper over :func:`~statspai.output.regtable` (single
        column).  Produces a ``\\begin{table}`` float with significance
        stars and standard errors in parentheses; ``booktabs=True`` draws
        ``\\toprule`` / ``\\midrule`` / ``\\bottomrule`` rules.

        Parameters
        ----------
        path : str, optional
            If given, the LaTeX source is also written to this file
            (UTF-8).  The string is always returned.
        caption : str, optional
            ``\\caption{...}`` text (maps to ``regtable(title=...)``).
        label : str, optional
            ``\\label{...}`` cross-reference id, injected after the caption.
        siunitx : bool, default False
            Decimal-align numeric columns with ``siunitx`` ``S`` columns
            (journal style; requires ``\\usepackage{siunitx}`` v3).
        threeparttable : bool, default False
            Wrap the table in ``threeparttable`` with a ``tablenotes`` block
            (requires ``\\usepackage{threeparttable}``).
        siunitx_preamble : bool, default False
            Prepend a comment listing the required ``\\usepackage`` lines.
        booktabs : bool, default False
            ``booktabs`` rules instead of ``\\hline`` (requires
            ``\\usepackage{booktabs}``).
        **kwargs
            Forwarded to :func:`~statspai.output.regtable` — e.g.
            ``coef_labels``, ``keep``, ``drop``, ``order``, ``stats``,
            ``se_type``, ``stars``, ``star_levels``, ``fmt``, ``template``,
            ``notes``.

        Returns
        -------
        str
            LaTeX source.

        Examples
        --------
        >>> import numpy as np, pandas as pd
        >>> import statspai as sp
        >>> rng = np.random.default_rng(0)
        >>> df = pd.DataFrame({"z": rng.normal(size=300), "c": rng.normal(size=300)})
        >>> df["x"] = df.z + rng.normal(size=300)
        >>> df["y"] = 1 + 0.5 * df.x + df.c + rng.normal(size=300)
        >>> r = sp.regress("y ~ x + z", data=df)
        >>> tex = r.to_latex(caption="Main results", label="tab:main",
        ...                  coef_labels={"x": "Treatment"}, template="aer")
        >>> tex = r.to_latex(siunitx=True, threeparttable=True)  # journal style
        """
        latex = cast(
            str,
            self._as_regtable(title=caption, **kwargs).to_latex(
                siunitx=siunitx,
                threeparttable=threeparttable,
                siunitx_preamble=siunitx_preamble,
                booktabs=booktabs,
            ),
        )
        if label:
            latex = self._inject_latex_label(latex, label)
        if path is not None:
            from pathlib import Path

            Path(path).write_text(latex, encoding="utf-8")
        return latex

    def to_html(self, path: Optional[str] = None, **kwargs: Any) -> str:
        """Render the regression result as an HTML table.

        A thin wrapper over :func:`~statspai.output.regtable`.  Returns the
        HTML string; also writes it to ``path`` when given.  See
        :meth:`to_latex` for the forwarded ``**kwargs``.
        """
        html = cast(str, self._as_regtable(**kwargs).to_html())
        if path is not None:
            from pathlib import Path

            Path(path).write_text(html, encoding="utf-8")
        return html

    def to_markdown(
        self,
        path: Optional[str] = None,
        *,
        quarto: bool = False,
        **kwargs: Any,
    ) -> str:
        """Render the regression result as a Markdown table.

        A thin wrapper over :func:`~statspai.output.regtable`.  Set
        ``quarto=True`` for Quarto-flavoured output.  Returns the Markdown
        string; also writes it to ``path`` when given.  See :meth:`to_latex`
        for the forwarded ``**kwargs``.
        """
        md = cast(str, self._as_regtable(**kwargs).to_markdown(quarto=quarto))
        if path is not None:
            from pathlib import Path

            Path(path).write_text(md, encoding="utf-8")
        return md

    @checks_export_path("excel")
    def to_excel(self, path: str, **kwargs: Any) -> str:
        """Write the regression result to a styled ``.xlsx`` workbook.

        A thin wrapper over :func:`~statspai.output.regtable` with
        ``booktabs``-style cell borders (requires ``openpyxl``).  Returns
        ``path``.  See :meth:`to_latex` for the forwarded ``**kwargs``.
        """
        self._as_regtable(**kwargs).to_excel(path)
        return path

    @checks_export_path("word")
    def to_word(
        self,
        path: str,
        *,
        caption: Optional[str] = None,
        **kwargs: Any,
    ) -> str:
        """Write the regression result to a publication-quality ``.docx``.

        A thin wrapper over :func:`~statspai.output.regtable` with AER/QJE
        ``booktabs`` rules and Times New Roman typography (requires
        ``python-docx``).  Returns ``path``.  Unlike :meth:`to_docx` (which
        renders the broom-style coefficient grid), this routes through the
        same publication table builder used for multi-model exports, so the
        single-model output matches a one-column ``regtable``.  See
        :meth:`to_latex` for the forwarded ``**kwargs``.
        """
        self._as_regtable(title=caption, **kwargs).to_word(path)
        return path

    def plot(self, type: str = "auto", **kwargs: Any) -> Any:
        """Coefficient plot of this fit, or its fitted values.

        ``type='auto'`` or ``'coefplot'`` (the default) draws the
        coefficients with their intervals (``sp.coefplot``); ``**kwargs``
        go to :func:`statspai.coefplot` (``variables=``,
        ``drop=["Intercept"]``, ``alpha=``, ``ax=`` ...). The coefficient
        plot stays the default because the coefficients are what a
        regression in this package reports first.

        ``type='fitted'`` draws the observed values of the estimation
        sample with the fitted values and a pointwise interval for them
        (``interval='confidence'`` for the mean, ``'prediction'`` for a
        new observation of a linear model, or ``'none'``; ``alpha=``;
        ``data=`` after a fit with absorbed fixed effects; ``ax=``). The
        observations are ordered by fitted value, or by date on a
        date-indexed sample. Returns ``(fig, ax)``.

        Examples
        --------
        >>> import numpy as np, pandas as pd, statspai as sp
        >>> rng = np.random.default_rng(0)
        >>> df = pd.DataFrame({"x": rng.normal(size=60)})
        >>> df["y"] = 1 + df["x"] + rng.normal(size=60)
        >>> fig, ax = sp.regress("y ~ x", data=df).plot(type="fitted")
        >>> ax.get_xlabel()
        'observation, ordered by fitted value'
        """
        if type not in ("auto", "coefplot", "fitted"):
            raise MethodIncompatibility(
                f"plot(type={type!r}) is not a plot this result can draw.",
                recovery_hint="Use type='auto', 'coefplot' or 'fitted'.",
                diagnostics={"type": type},
            )
        if type == "fitted":
            from ._fitted_plot import fitted_plot

            return fitted_plot(self, **kwargs)
        from ..output.modelsummary import coefplot

        return coefplot(self, **kwargs)

    # ------------------------------------------------------------------
    # Agent-native serialisation
    # ------------------------------------------------------------------

    def _focal_term(self) -> Tuple[Optional[str], Optional[str]]:
        """The coefficient that is the point of the regression, and why.

        In order: the single endogenous regressor of an IV fit; a
        treatment the fit recorded (``model_info['treatment' | 'treat' |
        'focal_term']``); the only regressor besides the intercept.
        ``(None, None)`` otherwise: with several regressors and nothing
        recorded, picking one would be a guess.
        """
        try:
            terms = [str(t) for t in self.params.index]
        except AttributeError:
            return None, None
        iv = self.data_info.get("iv") if isinstance(self.data_info, dict) else None
        endog = (
            list((iv or {}).get("endog_names") or []) if isinstance(iv, dict) else []
        )
        if not endog:
            # sp.liml records its endogenous regressors in model_info
            recorded = self.model_info.get("endog_vars")
            if isinstance(recorded, (list, tuple)):
                endog = list(recorded)
        if len(endog) == 1 and str(endog[0]) in terms:
            return str(endog[0]), "endogenous regressor"
        for key in ("focal_term", "treatment", "treat"):
            value = self.model_info.get(key)
            if isinstance(value, str) and value in terms:
                return value, f"model_info[{key!r}]"
        slopes = [t for t in terms if t not in _INTERCEPT_NAMES]
        if len(slopes) == 1:
            return slopes[0], "only regressor"
        return None, None

    def _headline_envelope(self) -> Dict[str, Any]:
        """``estimand`` / ``estimate`` / ``se`` / ``pvalue`` / ``ci`` / ``alpha``."""
        alpha = self.model_info.get("alpha", 0.05)
        out: Dict[str, Any] = {
            "estimand": None,
            "estimate": None,
            "se": None,
            "pvalue": None,
            "ci": None,
            "alpha": _to_jsonable(alpha),
            "citation_key": None,
            "focal_term": None,
        }
        term, rule = self._focal_term()
        if term is None:
            note = _no_focal_term_note(getattr(self, "params", None))
            if note:
                out["headline_note"] = note
            return out
        try:
            pos = [str(t) for t in self.params.index].index(term)
            pvals = self.pvalues
            pv = pvals.iloc[pos] if isinstance(pvals, pd.Series) else pvals[pos]
            out.update(
                {
                    "estimand": f"coefficient on {term}",
                    "estimate": _to_jsonable(self.params.iloc[pos]),
                    "se": _to_jsonable(self.std_errors.iloc[pos]),
                    "pvalue": _to_jsonable(pv),
                    "ci": _to_jsonable(
                        [self.conf_int_lower.iloc[pos], self.conf_int_upper.iloc[pos]]
                    ),
                    "focal_term": term,
                    "focal_term_rule": rule,
                }
            )
        except (AttributeError, IndexError, KeyError, TypeError, ValueError):
            return out
        return out

    def to_dict(self, *, detail: str = "standard") -> Dict[str, Any]:
        """Return a JSON-safe dict representation of the regression result.

        Parameters
        ----------
        detail : {"minimal", "standard", "agent"}, default ``"standard"``
            Payload depth, bounded by approximate token budget:

            - ``"minimal"`` (~ < 600 chars / < 150 tokens) — identity
              only: ``method``, ``model_type``, ``dependent_var``,
              ``n_obs``, plus ``fit_stats`` (R², F, AIC, BIC) when
              available.  No coefficient table.
            - ``"standard"`` (variable, ~ 50 chars × n_terms) — full
              coefficient table + diagnostics + glance row.  Matches
              the legacy ``to_dict()`` shape.
            - ``"agent"`` — standard + ``violations`` + ``warnings`` +
              ``next_steps`` + ``suggested_functions``.  Equivalent to
              legacy :meth:`for_agent` and the form returned by
              ``sp.agent.execute_tool`` and the MCP server.

        Returns
        -------
        dict
            JSON-safe and bounded — round-trips through ``json.dumps``.

        Notes
        -----
        Used by ``sp.agent.execute_tool`` to send results back to an
        LLM, and useful for caching / pickling-free persistence.
        """
        if detail not in ("minimal", "standard", "agent"):
            raise ValueError(
                "detail must be 'minimal', 'standard', or 'agent'; " f"got {detail!r}"
            )

        try:
            glance_row = self.glance().iloc[0].to_dict()
        except Exception:
            glance_row = {}

        base: Dict[str, Any] = {
            "method": str(
                self.model_info.get("method", self.model_info.get("model_type", ""))
            ),
            "model_type": str(self.model_info.get("model_type", "")),
            "dependent_var": _to_jsonable(self.data_info.get("dependent_var")),
            "n_obs": _to_jsonable(self.data_info.get("nobs")),
        }
        # The shared envelope (estimate / se / pvalue / ci / alpha) read
        # off one coefficient, when the fit says which one is the point of
        # the regression; otherwise None, never a guess.
        base.update(self._headline_envelope())

        if detail == "minimal":
            # Compact subset of glance fit stats so agents can decide
            # whether to drill in (low R² → call diagnostics).
            fit_keys = (
                "r_squared",
                "r.squared",
                "r2",
                "adj_r_squared",
                "adj.r.squared",
                "f_statistic",
                "f.statistic",
                "aic",
                "AIC",
                "bic",
                "BIC",
                "log_likelihood",
                "logLik",
            )
            fit_stats: Dict[str, Any] = {}
            for k in fit_keys:
                if k in glance_row:
                    fit_stats[k] = _to_jsonable(glance_row[k])
            if fit_stats:
                base["fit_stats"] = fit_stats
            if base.get("focal_term") is None:
                if "headline_note" in base:
                    base["headline_note"] = _no_focal_term_note(self.params, short=True)
                # No designated coefficient: carry a few so the numbers an
                # agent asked for are not dropped at this level.
                terms = [t for t in self.params.index if str(t) not in _INTERCEPT_NAMES]
                se = self.std_errors
                base["coef_head"] = {
                    str(t): [
                        _to_jsonable(float(f"{float(self.params[t]):.6g}")),
                        _to_jsonable(float(f"{float(se[t]):.6g}")),
                    ]
                    for t in terms[:4]
                    if t in se.index
                }
                if len(terms) > 4:
                    base["n_terms"] = len(terms)
            return base

        # standard: + full coefficient table + diagnostics + glance
        coefs: Dict[str, Dict[str, Any]] = {}
        try:
            terms = list(self.params.index)

            def _iget(x: Any, i: int) -> Any:
                """Positional get for Series or numpy array."""
                if x is None:
                    return None
                if isinstance(x, pd.Series):
                    return x.iloc[i]
                try:
                    return x[i]
                except (TypeError, IndexError, KeyError):
                    return None

            for i, term in enumerate(terms):
                coefs[str(term)] = {
                    "estimate": _to_jsonable(self.params.iloc[i]),
                    "std_error": _to_jsonable(self.std_errors.iloc[i]),
                    "t_statistic": _to_jsonable(_iget(self.tvalues, i)),
                    "p_value": _to_jsonable(_iget(self.pvalues, i)),
                    "conf_low": _to_jsonable(self.conf_int_lower.iloc[i]),
                    "conf_high": _to_jsonable(self.conf_int_upper.iloc[i]),
                }
        except Exception as exc:
            from ._fallback import warn_fallback

            warn_fallback(
                "serialising the coefficient table in to_dict()",
                exc,
                "the 'coefficients' block is empty in this payload",
            )
            coefs = {}

        base.update(
            {
                "coefficients": coefs,
                "diagnostics": _filter_jsonable_scalars(self.diagnostics),
                "glance": _to_jsonable(glance_row),
            }
        )

        if detail == "standard":
            return base

        # agent: + violations + warnings + next_steps + suggested_functions
        #
        # A bug inside a diagnostic must not masquerade as a clean bill of
        # health: an empty ``violations`` list used to mean either "no
        # violation" or "the violation detector crashed". Failures are
        # now recorded under ``degradations`` (and warned about) so the
        # agent can tell the two apart (CLAUDE.md §3.7).
        from ..workflow._degradation import record_degradation

        degradations: List[Dict[str, Any]] = []
        try:
            viols = self.violations() or []
        except Exception as exc:
            viols = []
            record_degradation(degradations, section="violations", exc=exc)
        warns: List[str] = [v.get("message", "") for v in viols if v.get("message")]

        try:
            steps = self.next_steps(print_result=False) or []
        except Exception as exc:
            steps = []
            record_degradation(degradations, section="next_steps", exc=exc)

        suggested: List[str] = []
        for s in steps:
            fn = s.get("suggest_function") or s.get("function")
            if fn and fn not in suggested:
                suggested.append(fn)
        for v in viols:
            for alt in v.get("alternatives", []) or []:
                if alt and alt not in suggested:
                    suggested.append(alt)

        try:
            rep = self.report()
        except Exception as exc:
            rep = None
            record_degradation(degradations, section="report", exc=exc)
        if rep is not None:
            # Right after the headline, so a reader that stops early (or a
            # client that truncates) still sees what to report.
            base = _report_after_headline(base, _to_jsonable(rep))

        base.update(
            {
                "violations": _to_jsonable(viols),
                "warnings": warns,
                "next_steps": steps[:8],
                "suggested_functions": suggested,
                "degradations": degradations,
            }
        )
        return base

    def result_card(self) -> Any:
        """Auditable card: estimand, sample, specification, inference,
        provenance, configuration-level evidence, assumptions, limitations.

        See :func:`statspai.result_card`.
        """
        from ..result_card import result_card as _result_card

        return _result_card(self)

    def cite(self, format: str = "bibtex") -> Any:
        """Return the canonical citation for this estimator, if registered.

        Mirrors :meth:`CausalResult.cite` so an agent can call ``.cite()`` on
        *any* fitted result uniformly — and ``sp.bib_for(result)`` (which
        duck-types on ``.cite``) now works for regression results too.

        Parameters
        ----------
        format : {"bibtex", "apa", "json"}, default ``"bibtex"``
            Same semantics as :meth:`CausalResult.cite`. ``"bibtex"`` /
            ``"apa"`` return ``str``; ``"json"`` returns a structured ``dict``.

        Returns
        -------
        str | dict

        Notes
        -----
        Zero-hallucination (CLAUDE.md §10): BibTeX comes from the single source
        of truth ``CausalResult._CITATIONS`` (mirroring :file:`paper.bib`); APA /
        JSON forms are *derived* from that string, never generated. Resolution is
        **exact** on ``model_info['citation_key']`` → ``model_type`` → ``method``
        (normalised), so a textbook estimator with no canonical paper (OLS /
        logit / probit / poisson) honestly returns a placeholder rather than a
        fuzzy — and possibly wrong — match. Estimators that do have a canonical
        reference (e.g. tobit, heckman) should set ``model_info['citation_key']``
        or carry a matching ``model_type``.
        """
        if format not in ("bibtex", "apa", "json"):
            raise ValueError(
                f"format must be 'bibtex', 'apa' or 'json'; got {format!r}"
            )

        raw_key = (
            self.model_info.get("citation_key")
            or self.model_info.get("model_type")
            or self.model_info.get("method")
            or ""
        )
        key = str(raw_key).strip().lower().replace(" ", "_")
        # CausalResult is defined later in this module but is in module globals
        # by the time any instance method runs; _CITATIONS is the shared table.
        citations = CausalResult._CITATIONS
        bibtex = citations.get(key) if key else None

        if bibtex is None:
            label = (
                self.model_info.get("model_type")
                or self.model_info.get("method")
                or "this model"
            )
            placeholder = f"% No citation registered for method: {label}"
            if format == "json":
                return {
                    "type": None,
                    "key": None,
                    "authors": [],
                    "fields": {},
                    "raw": placeholder,
                    "note": "no citation registered",
                }
            return placeholder

        from ..smart.citations import render_citation

        return render_citation(bibtex, fmt=format)

    def to_appendix(
        self,
        format: str = "latex",
        *,
        include_assumptions: bool = True,
        include_diagnostics: bool = True,
        include_citation: bool = True,
        include_provenance: bool = True,
    ) -> str:
        """Generate a *Methods and Formulas* appendix for this model.

        Shares the curated, zero-hallucination methods table with
        :class:`CausalResult` (CLAUDE.md §10). IV / 2SLS regressions resolve
        to the instrumental-variables entry; other regression families that
        are not in the causal methods table degrade to an explicit placeholder
        plus the inference actually used and a provenance trace — never an
        invented formula.

        Parameters
        ----------
        format : {"latex", "markdown", "text"}, default ``"latex"``
            Output format.
        include_assumptions : bool, default True
            Include the identifying-assumptions list (when registered).
        include_diagnostics : bool, default True
            Include the inference block read off ``model_info``.
        include_citation : bool, default True
            Append the APA-style reference from :meth:`cite`.
        include_provenance : bool, default True
            Append a one-line provenance trace (StatsPAI version + estimator
            identity + methods-spec key).

        Returns
        -------
        str
            The assembled appendix.

        Examples
        --------
        >>> import numpy as np, pandas as pd
        >>> import statspai as sp
        >>> rng = np.random.default_rng(0)
        >>> df = pd.DataFrame({"z": rng.normal(size=300), "c": rng.normal(size=300)})
        >>> df["x"] = df.z + rng.normal(size=300)
        >>> df["y"] = 1 + 0.5 * df.x + df.c + rng.normal(size=300)
        >>> res = sp.ivreg("y ~ c + (x ~ z)", data=df)
        >>> md = res.to_appendix(format="markdown")
        >>> isinstance(md, str) and len(md) > 0
        True
        """
        from ..smart.methods_appendix import methods_appendix

        return methods_appendix(
            self,
            format=format,
            include_assumptions=include_assumptions,
            include_diagnostics=include_diagnostics,
            include_citation=include_citation,
            include_provenance=include_provenance,
        )

    def for_agent(self) -> Dict[str, Any]:
        """Agent-ready payload — alias for ``to_dict(detail="agent")``.

        Kept for backward compatibility with code written before the
        unified ``detail`` parameter.  New code should prefer
        ``to_dict(detail="agent")`` for explicit semantics.
        """
        return self.to_dict(detail="agent")

    def brief(self) -> str:
        """One-line dashboard status string (≤ ~120 chars).

        Surfaces the most-significant non-intercept coefficient so
        agents scanning a list of regressions can spot the active
        finding without paying a full ``to_dict`` round-trip.
        """
        from ..smart.brief import brief as _brief

        return _brief(self)

    def to_json(self, indent: Optional[int] = None, detail: str = "standard") -> str:
        """Serialise :meth:`to_dict` via ``json.dumps``.

        ``detail`` is forwarded to :meth:`to_dict`; pass ``"agent"`` to
        include violations / next_steps / degradations in the JSON.
        """
        import json

        return json.dumps(
            self.to_dict(detail=detail), indent=indent, default=_to_jsonable
        )

    def _repr_html_(self) -> str:
        """Rich HTML display for Jupyter notebooks."""
        model_type = self.model_info.get("model_type", "Unknown")
        method = self.model_info.get("method", "")
        dep_var = self.data_info.get("dependent_var", "")
        n_obs = self.data_info.get("nobs", "?")
        r2 = self.diagnostics.get("R-squared", None)
        f_stat = self.diagnostics.get("F-statistic", None)

        def _safe(v: Any) -> str:
            return _html_escape(str(v))

        def _fmt(v: Any, spec: str = "") -> str:
            if isinstance(v, (int, float, np.integer, np.floating)) and not pd.isna(v):
                return format(v, spec)
            return _safe(v)

        def _s(pv: Any) -> str:
            if pd.isna(pv):
                return ""
            if pv < 0.01:
                return '<span style="color:#E74C3C;">***</span>'
            if pv < 0.05:
                return '<span style="color:#E67E22;">**</span>'
            if pv < 0.1:
                return '<span style="color:#F39C12;">*</span>'
            return ""

        def _val(v: Any) -> str:
            if isinstance(v, (int, float, np.integer, np.floating)) and not pd.isna(v):
                return f"{v:.4f}"
            return _safe(v)

        # CSS
        S = (
            "<style scoped>"
            '.sp-box{font-family:"Helvetica Neue",Arial,sans-serif;max-width:720px;border:1px solid #E5E7EB;border-radius:8px;overflow:hidden;margin:6px 0}'
            ".sp-hdr{background:linear-gradient(135deg,#1a1a2e 0%,#16213e 100%);"
            "color:#fff;padding:12px 16px}"
            ".sp-hdr h3{margin:0;font-size:15px;font-weight:600;letter-spacing:0.3px}"
            ".sp-hdr .sp-sub{font-size:11px;color:#94A3B8;margin-top:2px}"
            ".sp-metrics{display:flex;gap:0;border-bottom:1px solid #E5E7EB}"
            ".sp-metric{flex:1;padding:10px 14px;text-align:center;border-right:1px "
            "solid #E5E7EB}"
            ".sp-metric:last-child{border-right:none}"
            ".sp-metric .sp-val{font-size:18px;font-weight:700;color:#1a1a2e}"
            ".sp-metric .sp-lab{font-size:10px;color:#94A3B8;text-transform:uppercase;"
            "letter-spacing:0.5px;margin-top:2px}"
            "table.sp-coef{width:100%;border-collapse:collapse;font-size:12px}"
            "table.sp-coef th{padding:6px 10px;text-align:right;font-weight:600;"
            "color:#64748B;border-bottom:2px solid #E5E7EB;font-size:11px}"
            "table.sp-coef th:first-child{text-align:left}"
            "table.sp-coef td{padding:5px 10px;text-align:right;border-bottom:1px "
            "solid #F1F5F9}"
            "table.sp-coef td:first-child{text-align:left;font-weight:500;"
            "color:#1a1a2e}"
            "table.sp-coef tr:hover{background:#F8FAFC}"
            ".sp-diag{display:grid;grid-template-columns:1fr 1fr;gap:0;border-top:1px "
            "solid #E5E7EB;font-size:11px}"
            ".sp-diag-item{padding:4px 14px;display:flex;justify-content:space-between;"
            "border-bottom:1px solid #F8FAFC}"
            ".sp-diag-item:nth-child(odd){border-right:1px solid #F1F5F9}"
            ".sp-diag-k{color:#94A3B8}.sp-diag-v{color:#334155;font-weight:500}"
            ".sp-foot{padding:6px 14px;font-size:10px;color:#94A3B8;border-top:1px "
            "solid #E5E7EB;display:flex;justify-content:space-between}"
            "</style>"
        )

        h = [S, '<div class="sp-box">']

        # --- Header ---
        sub_parts = []
        if dep_var:
            sub_parts.append(f"Y = {_safe(dep_var)}")
        if method:
            sub_parts.append(_safe(method))
        h.append(f'<div class="sp-hdr"><h3>{_safe(model_type)}</h3>')
        if sub_parts:
            h.append(f'<div class="sp-sub">{" · ".join(sub_parts)}</div>')
        h.append("</div>")

        # --- Key Metrics Bar ---
        h.append('<div class="sp-metrics">')
        if r2 is not None:
            h.append(
                f'<div class="sp-metric"><div class="sp-val">{_fmt(r2, ".4f")}</div><div class="sp-lab">R-squared</div></div>'
            )
        if f_stat is not None:
            h.append(
                f'<div class="sp-metric"><div class="sp-val">{_fmt(f_stat, ".1f")}</div><div class="sp-lab">F-statistic</div></div>'
            )
        h.append(
            f'<div class="sp-metric"><div class="sp-val">{_fmt(n_obs, ",")}</div><div class="sp-lab">Observations</div></div>'
        )
        h.append(
            f'<div class="sp-metric"><div class="sp-val">{len(self.params)}</div><div class="sp-lab">Parameters</div></div>'
        )
        h.append("</div>")

        # --- Coefficient Table ---
        h.append('<table class="sp-coef"><tr>')
        ci_head = f"{100.0 * (1.0 - self.alpha):g}% CI"
        for col in ["", "Coefficient", "Std. Error", "t-stat", "P&gt;|t|", ci_head]:
            h.append(f"<th>{col}</th>")
        h.append("</tr>")

        for i, var in enumerate(self.params.index):
            coef = self.params.iloc[i]
            se = self.std_errors.iloc[i]
            t = (
                self.tvalues.iloc[i]
                if isinstance(self.tvalues, pd.Series)
                else self.tvalues[i]
            )
            pv = (
                self.pvalues.iloc[i]
                if isinstance(self.pvalues, pd.Series)
                else self.pvalues[i]
            )
            lo = (
                self.conf_int_lower.iloc[i]
                if isinstance(self.conf_int_lower, pd.Series)
                else self.conf_int_lower[i]
            )
            hi = (
                self.conf_int_upper.iloc[i]
                if isinstance(self.conf_int_upper, pd.Series)
                else self.conf_int_upper[i]
            )
            pv_color = (
                "#DC2626"
                if pv < 0.01
                else (
                    "#EA580C" if pv < 0.05 else ("#D97706" if pv < 0.1 else "#64748B")
                )
            )
            h.append(f"<tr><td>{_safe(var)}</td>")
            h.append(f"<td>{coef:.4f} {_s(pv)}</td>")
            h.append(f'<td style="color:#94A3B8;">({se:.4f})</td>')
            h.append(f"<td>{t:.2f}</td>")
            h.append(f'<td style="color:{pv_color};font-weight:600;">{pv:.4f}</td>')
            h.append(f'<td style="color:#94A3B8;">[{lo:.3f}, {hi:.3f}]</td></tr>')
        h.append("</table>")

        # --- Diagnostics Grid ---
        diag_items = [
            (k, v)
            for k, v in self.diagnostics.items()
            if isinstance(v, (int, float, str))
            and k not in ("R-squared", "F-statistic", "F p-value", "Prob (F-statistic)")
        ]
        if diag_items:
            h.append('<div class="sp-diag">')
            for k, v in diag_items:
                h.append(
                    f'<div class="sp-diag-item"><span class="sp-diag-k">{_safe(k)}</span><span class="sp-diag-v">{_val(v)}</span></div>'
                )
            h.append("</div>")

        # --- IV-specific: First-stage diagnostics ---
        iv_keys = [
            k
            for k in self.diagnostics
            if "First-stage" in k or "Hausman" in k or "Partial" in k or "Sargan" in k
        ]
        if iv_keys:
            h.append(
                '<details open style="border-top:1px solid #E5E7EB;">'
                '<summary style="padding:6px 14px;font-size:12px;'
                'font-weight:600;color:#1a1a2e;cursor:pointer;">'
                "IV Diagnostics</summary>"
            )
            h.append('<div class="sp-diag">')
            for k in iv_keys:
                v = self.diagnostics[k]
                h.append(
                    f'<div class="sp-diag-item"><span class="sp-diag-k">{_safe(k)}</span><span class="sp-diag-v">{_val(v)}</span></div>'
                )
            h.append("</div></details>")

        # --- Footer ---
        h.append(
            f'<div class="sp-foot"><span>N = {_fmt(n_obs, ",")}</span><span>* p&lt;0.1 &nbsp; ** p&lt;0.05 &nbsp; *** p&lt;0.01</span></div>'
        )
        h.append("</div>")
        return "\n".join(h)

    def __repr__(self) -> str:
        """String representation of results"""
        model_type = self.model_info.get("model_type", "Unknown")
        n_params = len(self.params)
        n_obs = self.data_info.get("nobs", "Unknown")
        return f"<EconometricResults: {model_type}, {n_params} parameters, {n_obs} observations>"

    def sensitivity(self, **kwargs: Any) -> Any:
        """Run the unified sensitivity dashboard on this result.

        See :func:`statspai.robustness.unified_sensitivity`.
        """
        from ..robustness.unified_sensitivity import unified_sensitivity

        # Pass the result straight through. This used to build a "1-entry
        # view" whose estimate/se/ci were all params.iloc[0] — the intercept
        # for any formula fit — and presenting that as a scalar `estimate`
        # made it look unambiguous, so the dashboard analysed the intercept
        # without ever reaching the coefficient-selection logic. Handing over
        # the real result lets unified_sensitivity honour `term=` and refuse
        # to guess when the fit has several candidate coefficients.
        return unified_sensitivity(self, **kwargs)


def _format_frame(frame: Any, fmt: Any) -> Any:
    """Display-format a tidy/glance frame (lazy import keeps ``core`` light)."""
    from ..output._format import format_frame

    return format_frame(frame, fmt)


def _resolve_digits(fmt: Any, digits: Optional[int], *, default: Any) -> Any:
    from ..output._format import resolve_digits

    return resolve_digits(fmt, digits, default=default)


def _format_pair(*values: Any, fmt: Any) -> Tuple[str, ...]:
    """Render related scalars at one shared precision (lazy import)."""
    from ..output._format import format_pair

    return format_pair(*values, fmt=fmt)


def _unbounded_label(value: Any, text: str) -> str:
    """``-inf`` / ``inf`` for an infinite bound, else ``text`` unchanged."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return text
    if np.isinf(v):
        return "-inf" if v < 0 else "inf"
    return text


def _all_nan(*values: Any) -> bool:
    """True when every value is missing (None or NaN)."""
    for value in values:
        if value is None:
            continue
        try:
            if not np.isnan(float(value)):
                return False
        except (TypeError, ValueError):
            return False
    return True


def _latex_escape(value: Any) -> str:
    """Escape LaTeX specials in a data cell (lazy import)."""
    from ..output._format import latex_escape

    return latex_escape(value)


def _format_pvalue(value: Any) -> str:
    """Render a p-value, flooring at ``<0.001`` (lazy import)."""
    from ..output._format import format_pvalue

    return format_pvalue(value)


_AUTO = "auto"


def _balance_stage(table: Any) -> Optional[str]:
    """``attrs['stage']`` of a covariate-balance table, else ``None``.

    ``sp.match`` labels the balance table it stores as ``detail`` with
    ``'before matching'`` and the matched sample's table
    (``model_info['balance_after']``) with ``'after matching'``.
    """
    if not isinstance(table, pd.DataFrame) or "smd" not in table.columns:
        return None
    stage = table.attrs.get("stage")
    return str(stage) if stage else None


def _balance_footnote(table: pd.DataFrame) -> List[str]:
    """One line naming the SMD denominator, when the table records it."""
    denom = table.attrs.get("smd_denominator")
    return [f"  smd = difference in means / {denom}"] if denom else []


class CausalResult(DiDAccessorsMixin):
    """
    Unified result object for all causal inference methods in StatsPAI.

    All causal inference estimators (DID, RD, SCM, matching, etc.) return
    this object, providing a consistent interface for summaries, plots,
    and publication-quality output.

    Parameters
    ----------
    method : str
        Name of the estimation method (displayed in summary).
    estimand : str
        What is being estimated ('ATT', 'ATE', 'LATE').
    estimate : float
        Point estimate of the main treatment effect.
    se : float
        Standard error.
    pvalue : float
        Two-sided p-value for H0: effect = 0.
    ci : tuple of (float, float)
        Confidence interval (lower, upper).
    alpha : float
        Significance level used for CI.
    n_obs : int
        Number of observations.
    detail : pd.DataFrame, optional
        Detailed estimates (e.g., group-time ATTs).
    model_info : dict, optional
        Model metadata and aggregated results.
    _influence_funcs : np.ndarray, optional
        Influence function matrix (n_units, n_estimates) for joint inference.
    _citation_key : str, optional
        Key into the citation registry.

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np
    >>> import pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> ids = np.repeat(np.arange(20), 2)
    >>> time = np.tile([0, 1], 20)
    >>> treat = (ids >= 10).astype(int)
    >>> y = 1.0 + 2.0 * treat * time + rng.normal(size=len(ids))
    >>> df = pd.DataFrame({"id": ids, "time": time, "treat": treat, "y": y})
    >>> res = sp.did(df, y="y", treat="treat", time="time", id="id")
    >>> isinstance(res, sp.CausalResult)
    True
    >>> type(res).__name__
    'CausalResult'
    """

    _CITATIONS: Dict[str, str] = {
        "ppi": (
            "@article{angelopoulos2023prediction,\n"
            "  title={Prediction-powered inference},\n"
            "  author={Angelopoulos, Anastasios N. and Bates, Stephen "
            "and Fannjiang, Clara and Jordan, Michael I. and Zrnic, "
            "Tijana},\n"
            "  journal={Science},\n"
            "  volume={382},\n"
            "  number={6671},\n"
            "  pages={669--674},\n"
            "  year={2023},\n"
            "  doi={10.1126/science.adi6000}\n"
            "}"
        ),
        "did_2x2": (
            "@book{angrist2009mostly,\n"
            "  title={Mostly Harmless Econometrics: An Empiricist's Companion},\n"
            '  author={Angrist, Joshua D and Pischke, J{\\"o}rn-Steffen},\n'
            "  year={2009},\n"
            "  publisher={Princeton University Press}\n"
            "}"
        ),
        "callaway_santanna": (
            "@article{callaway2021difference,\n"
            "  title={Difference-in-differences with multiple time periods},\n"
            "  author={Callaway, Brantly and Sant'Anna, Pedro H.C.},\n"
            "  journal={Journal of Econometrics},\n"
            "  volume={225},\n"
            "  number={2},\n"
            "  pages={200--230},\n"
            "  year={2021},\n"
            "  publisher={Elsevier}\n"
            "}"
        ),
        "cs_jackknife": (
            "@misc{karim2026improved,\n"
            "  title={Improved Inference for {CSDID} Using the Cluster "
            "Jackknife},\n"
            "  author={Karim, Sunny R. and Nielsen, Morten {\\O}rregaard "
            "and MacKinnon, James G. and Webb, Matthew D.},\n"
            "  year={2026},\n"
            "  eprint={2602.12043},\n"
            "  archivePrefix={arXiv},\n"
            "  primaryClass={econ.EM},\n"
            "  note={arXiv preprint, first posted 2026-02-12}\n"
            "}"
        ),
        "sun_abraham": (
            "@article{sun2021estimating,\n"
            "  title={Estimating dynamic treatment effects in event studies "
            "with heterogeneous treatment effects},\n"
            "  author={Sun, Liyang and Abraham, Sarah},\n"
            "  journal={Journal of Econometrics},\n"
            "  volume={225},\n"
            "  number={2},\n"
            "  pages={175--199},\n"
            "  year={2021},\n"
            "  publisher={Elsevier}\n"
            "}"
        ),
        "rdrobust": (
            "@article{calonico2014robust,\n"
            "  title={Robust nonparametric confidence intervals for "
            "regression-discontinuity designs},\n"
            "  author={Calonico, Sebastian and Cattaneo, Matias D "
            "and Titiunik, Rocio},\n"
            "  journal={Econometrica},\n"
            "  volume={82},\n"
            "  number={6},\n"
            "  pages={2295--2326},\n"
            "  year={2014},\n"
            "  publisher={Wiley}\n"
            "}"
        ),
        "zubizarreta_2015_sbw": (
            "@article{zubizarreta2015stable,\n"
            "  title={Stable weights that balance covariates for "
            "estimation with incomplete outcome data},\n"
            "  author={Zubizarreta, Jos{\\'e} R},\n"
            "  journal={Journal of the American Statistical "
            "Association},\n"
            "  volume={110},\n"
            "  number={511},\n"
            "  pages={910--922},\n"
            "  year={2015},\n"
            "  publisher={Taylor \\& Francis}\n"
            "}"
        ),
        "bacon_decomposition": (
            "@article{goodmanbacon2021difference,\n"
            "  title={Difference-in-differences with variation in treatment timing},\n"
            "  author={Goodman-Bacon, Andrew},\n"
            "  journal={Journal of Econometrics},\n"
            "  volume={225},\n"
            "  number={2},\n"
            "  pages={254--277},\n"
            "  year={2021},\n"
            "  publisher={Elsevier}\n"
            "}"
        ),
        "did_multiplegt": (
            "@article{dechaisemartin2020two,\n"
            "  title={Two-Way Fixed Effects Estimators with "
            "Heterogeneous Treatment Effects},\n"
            "  author={de Chaisemartin, Cl{\\'e}ment and "
            "D'Haultf{\\oe}uille, Xavier},\n"
            "  journal={American Economic Review},\n"
            "  volume={110},\n"
            "  number={9},\n"
            "  pages={2964--2996},\n"
            "  year={2020}\n"
            "}"
        ),
        "stacked_did": (
            "@article{cengiz2019effect,\n"
            "  title={The Effect of Minimum Wages on Low-Wage Jobs},\n"
            "  author={Cengiz, Doruk and Dube, Arindrajit and "
            "Lindner, Attila and Zipperer, Ben},\n"
            "  journal={Quarterly Journal of Economics},\n"
            "  volume={134},\n"
            "  number={3},\n"
            "  pages={1405--1454},\n"
            "  year={2019},\n"
            "  publisher={Oxford University Press}\n"
            "}"
        ),
        "wooldridge_twfe": (
            "@unpublished{wooldridge2021two,\n"
            "  title={Two-Way Fixed Effects, the Two-Way Mundlak Regression, "
            "and Difference-in-Differences Estimators},\n"
            "  author={Wooldridge, Jeffrey M.},\n"
            "  year={2021},\n"
            "  note={Working paper, Michigan State University}\n"
            "}"
        ),
        "drdid": (
            "@article{santanna2020doubly,\n"
            "  title={Doubly Robust Difference-in-Differences Estimators},\n"
            "  author={Sant'Anna, Pedro H.C. and Zhao, Jun},\n"
            "  journal={Journal of Econometrics},\n"
            "  volume={219},\n"
            "  number={1},\n"
            "  pages={101--122},\n"
            "  year={2020},\n"
            "  publisher={Elsevier}\n"
            "}"
        ),
        "twfe_decomposition": (
            "@article{goodmanbacon2021difference,\n"
            "  title={Difference-in-differences with variation in treatment timing},\n"
            "  author={Goodman-Bacon, Andrew},\n"
            "  journal={Journal of Econometrics},\n"
            "  volume={225},\n"
            "  number={2},\n"
            "  pages={254--277},\n"
            "  year={2021},\n"
            "  publisher={Elsevier}\n"
            "}\n"
            "@article{dechaisemartin2020two,\n"
            "  title={Two-Way Fixed Effects Estimators with "
            "Heterogeneous Treatment Effects},\n"
            "  author={de Chaisemartin, Cl{\\'e}ment and "
            "D'Haultf{\\oe}uille, Xavier},\n"
            "  journal={American Economic Review},\n"
            "  volume={110},\n"
            "  number={9},\n"
            "  pages={2964--2996},\n"
            "  year={2020}\n"
            "}"
        ),
        # --- methods-and-formulas appendix coverage (verified via paper.bib /
        #     Crossref; see CLAUDE.md §10). Keyed by the methods_appendix spec
        #     key so result.cite() resolves for these estimator families. ---
        "twfe_did": (
            "@article{goodmanbacon2021difference,\n"
            "  title={Difference-in-differences with variation in "
            "treatment timing},\n"
            "  author={Goodman-Bacon, Andrew},\n"
            "  journal={Journal of Econometrics},\n"
            "  year={2021},\n"
            "  doi={10.1016/j.jeconom.2021.03.014}\n"
            "}"
        ),
        "psm": (
            "@article{rosenbaum1983central,\n"
            "  title={The central role of the propensity score in "
            "observational studies for causal effects},\n"
            "  author={Rosenbaum, Paul R. and Rubin, Donald B.},\n"
            "  journal={Biometrika},\n"
            "  volume={70},\n"
            "  number={1},\n"
            "  pages={41--55},\n"
            "  year={1983},\n"
            "  publisher={Oxford University Press},\n"
            "  doi={10.1093/biomet/70.1.41}\n"
            "}"
        ),
        "event_study": (
            "@article{roth2023whats,\n"
            "  title={What's trending in difference-in-differences? "
            "A synthesis of the recent econometrics literature},\n"
            "  author={Roth, Jonathan and Sant'Anna, Pedro H. C. and "
            "Bilinski, Alyssa and Poe, John},\n"
            "  journal={Journal of Econometrics},\n"
            "  volume={235},\n"
            "  number={2},\n"
            "  pages={2218--2244},\n"
            "  year={2023},\n"
            "  doi={10.1016/j.jeconom.2023.03.008}\n"
            "}"
        ),
        "ddd": (
            "@article{olden2022triple,\n"
            "  title={The triple difference estimator},\n"
            "  author={Olden, Andreas and M{\\o}en, Jarle},\n"
            "  journal={The Econometrics Journal},\n"
            "  year={2022},\n"
            "  doi={10.1093/ectj/utac010}\n"
            "}"
        ),
        "cic": (
            "@article{athey2006identification,\n"
            "  title={Identification and Inference in Nonlinear "
            "Difference-in-Differences Models},\n"
            "  author={Athey, Susan and Imbens, Guido W.},\n"
            "  journal={Econometrica},\n"
            "  year={2006},\n"
            "  doi={10.1111/j.1468-0262.2006.00668.x}\n"
            "}"
        ),
        "lp_did": (
            "@article{dube2025local,\n"
            "  title={A Local Projections Approach to "
            "Difference-in-Differences},\n"
            "  author={Dube, Arindrajit and Girardi, Daniele and "
            "Jord{\\`a}, {\\`O}scar and Taylor, Alan M.},\n"
            "  journal={Journal of Applied Econometrics},\n"
            "  volume={40},\n"
            "  number={7},\n"
            "  pages={741--758},\n"
            "  year={2025},\n"
            "  doi={10.1002/jae.70000}\n"
            "}"
        ),
        "ols": (
            "@book{wooldridge2010econometric,\n"
            "  title={Econometric Analysis of Cross Section and "
            "Panel Data},\n"
            "  author={Wooldridge, Jeffrey M.},\n"
            "  publisher={MIT Press},\n"
            "  edition={2nd},\n"
            "  year={2010},\n"
            "  isbn={978-0-262-23258-6}\n"
            "}"
        ),
        "poisson": (
            "@article{santosilva2006log,\n"
            "  title={The Log of Gravity},\n"
            "  author={Santos Silva, J. M. C. and Tenreyro, "
            "Silvana},\n"
            "  journal={Review of Economics and Statistics},\n"
            "  volume={88},\n"
            "  number={4},\n"
            "  pages={641--658},\n"
            "  year={2006},\n"
            "  doi={10.1162/rest.88.4.641}\n"
            "}"
        ),
        "probit": (
            "@book{wooldridge2010econometric,\n"
            "  title={Econometric Analysis of Cross Section and "
            "Panel Data},\n"
            "  author={Wooldridge, Jeffrey M.},\n"
            "  publisher={MIT Press},\n"
            "  edition={2nd},\n"
            "  year={2010},\n"
            "  isbn={978-0-262-23258-6}\n"
            "}"
        ),
        "qte": (
            "@article{firpo2007efficient,\n"
            "  title={Efficient Semiparametric Estimation of "
            "Quantile Treatment Effects},\n"
            "  author={Firpo, Sergio},\n"
            "  journal={Econometrica},\n"
            "  year={2007},\n"
            "  doi={10.1111/j.1468-0262.2007.00738.x}\n"
            "}"
        ),
        "manski_bounds": (
            "@article{manski1990nonparametric,\n"
            "  title={Nonparametric bounds on treatment effects},\n"
            "  author={Manski, Charles F.},\n"
            "  journal={American Economic Review},\n"
            "  volume={80},\n"
            "  number={2},\n"
            "  pages={319--323},\n"
            "  year={1990},\n"
            "  publisher={American Economic Association}\n"
            "}"
        ),
        "continuous_did": (
            "@techreport{callaway2024difference,\n"
            "  title={Difference-in-differences with a Continuous "
            "Treatment},\n"
            "  author={Callaway, Brantly and Goodman-Bacon, Andrew "
            "and Sant'Anna, Pedro H.},\n"
            "  year={2024},\n"
            "  doi={10.3386/w32117}\n"
            "}"
        ),
        # --- batch 2 methods-appendix coverage (verified via paper.bib /
        #     Crossref; CLAUDE.md §10) ---
        "rkd": (
            "@article{card2015inference,\n"
            "  title={Inference on Causal Effects in a Generalized "
            "Regression Kink Design},\n"
            "  author={Card, David and Lee, David S. and Pei, Zhuan "
            "and Weber, Andrea},\n"
            "  journal={Econometrica},\n"
            "  volume={83},\n"
            "  number={6},\n"
            "  pages={2453--2483},\n"
            "  year={2015},\n"
            "  doi={10.3982/ECTA11224}\n"
            "}"
        ),
        "bunching": (
            "@article{saez2010taxpayers,\n"
            "  title={Do Taxpayers Bunch at Kink Points?},\n"
            "  author={Saez, Emmanuel},\n"
            "  journal={American Economic Journal: Economic Policy},\n"
            "  volume={2},\n"
            "  number={3},\n"
            "  pages={180--212},\n"
            "  year={2010},\n"
            "  doi={10.1257/pol.2.3.180}\n"
            "}"
        ),
        "augsynth": (
            "@article{benmichael2021augmented,\n"
            "  title={The Augmented Synthetic Control Method},\n"
            "  author={Ben-Michael, Eli and Feller, Avi and "
            "Rothstein, Jesse},\n"
            "  journal={Journal of the American Statistical "
            "Association},\n"
            "  volume={116},\n"
            "  number={536},\n"
            "  pages={1789--1803},\n"
            "  year={2021},\n"
            "  publisher={Taylor \\& Francis},\n"
            "  doi={10.1080/01621459.2021.1929245}\n"
            "}"
        ),
        "mc_panel": (
            "@article{athey2021matrix,\n"
            "  title={Matrix completion methods for causal panel "
            "data models},\n"
            "  author={Athey, Susan and Bayati, Mohsen and "
            "Doudchenko, Nikolay and Imbens, Guido and Khosravi, "
            "Khashayar},\n"
            "  journal={Journal of the American Statistical "
            "Association},\n"
            "  volume={116},\n"
            "  number={536},\n"
            "  pages={1716--1730},\n"
            "  year={2021},\n"
            "  publisher={Taylor \\& Francis},\n"
            "  doi={10.1080/01621459.2021.1891924}\n"
            "}"
        ),
        "ivqr": (
            "@article{chernozhukov2006instrumental,\n"
            "  title={Instrumental quantile regression inference for "
            "structural and treatment effect models},\n"
            "  author={Chernozhukov, Victor and Hansen, Christian},\n"
            "  journal={Journal of Econometrics},\n"
            "  year={2006},\n"
            "  doi={10.1016/j.jeconom.2005.02.009}\n"
            "}"
        ),
        "gmm": (
            "@article{hansen1982large,\n"
            "  title={Large Sample Properties of Generalized Method "
            "of Moments Estimators},\n"
            "  author={Hansen, Lars Peter},\n"
            "  journal={Econometrica},\n"
            "  year={1982},\n"
            "  doi={10.2307/1912775}\n"
            "}"
        ),
        # --- batch 3 methods-appendix coverage (HTE / genetics-IV /
        #     dose-response / survival; verified via paper.bib / Crossref) ---
        "causal_forest": (
            "@article{wager2018estimation,\n"
            "  title={Estimation and inference of heterogeneous "
            "treatment effects using random forests},\n"
            "  author={Wager, Stefan and Athey, Susan},\n"
            "  journal={Journal of the American Statistical "
            "Association},\n"
            "  volume={113},\n"
            "  number={523},\n"
            "  pages={1228--1242},\n"
            "  year={2018},\n"
            "  publisher={Taylor \\& Francis},\n"
            "  doi={10.1080/01621459.2017.1319839}\n"
            "}"
        ),
        "metalearner": (
            "@article{kunzel2019metalearners,\n"
            "  title={Metalearners for estimating heterogeneous "
            "treatment effects using machine learning},\n"
            '  author={K{\\"u}nzel, S{\\"o}ren R. and Sekhon, '
            "Jasjeet S. and Bickel, Peter J. and Yu, Bin},\n"
            "  journal={Proceedings of the National Academy of "
            "Sciences},\n"
            "  volume={116},\n"
            "  number={10},\n"
            "  pages={4156--4165},\n"
            "  year={2019},\n"
            "  doi={10.1073/pnas.1804597116}\n"
            "}"
        ),
        "r_learner": (
            "@article{nie2021quasi,\n"
            "  title={Quasi-oracle estimation of heterogeneous "
            "treatment effects},\n"
            "  author={Nie, Xinkun and Wager, Stefan},\n"
            "  journal={Biometrika},\n"
            "  volume={108},\n"
            "  number={2},\n"
            "  pages={299--319},\n"
            "  year={2021},\n"
            "  publisher={Oxford University Press},\n"
            "  doi={10.1093/biomet/asaa076}\n"
            "}"
        ),
        "mr": (
            "@article{burgess2013mendelian,\n"
            "  title={Mendelian Randomization Analysis With Multiple "
            "Genetic Variants Using Summarized Data},\n"
            "  author={Burgess, Stephen and Butterworth, Adam and "
            "Thompson, Simon G.},\n"
            "  journal={Genetic Epidemiology},\n"
            "  year={2013},\n"
            "  doi={10.1002/gepi.21758}\n"
            "}"
        ),
        "dose_response": (
            "@incollection{hirano2004propensity,\n"
            "  title={The propensity score with continuous "
            "treatments},\n"
            "  author={Hirano, Keisuke and Imbens, Guido W.},\n"
            "  booktitle={Applied Bayesian Modeling and Causal "
            "Inference from Incomplete-Data Perspectives},\n"
            "  pages={73--84},\n"
            "  year={2004},\n"
            "  publisher={Wiley},\n"
            "  doi={10.1002/0470090456.ch7}\n"
            "}"
        ),
        "cox": (
            "@article{cox1972regression,\n"
            "  title={Regression Models and Life-Tables},\n"
            "  author={Cox, David R.},\n"
            "  journal={Journal of the Royal Statistical Society: "
            "Series B (Methodological)},\n"
            "  volume={34},\n"
            "  number={2},\n"
            "  pages={187--202},\n"
            "  year={1972},\n"
            "  doi={10.1111/j.2517-6161.1972.tb00899.x}\n"
            "}"
        ),
        # --- batch 4 methods-appendix coverage (survival / partial-ID /
        #     policy learning / sensitivity / inference; verified via
        #     paper.bib / Crossref) ---
        "kaplan_meier": (
            "@article{kaplan1958nonparametric,\n"
            "  title={Nonparametric Estimation from Incomplete "
            "Observations},\n"
            "  author={Kaplan, E. L. and Meier, Paul},\n"
            "  journal={Journal of the American Statistical "
            "Association},\n"
            "  volume={53},\n"
            "  number={282},\n"
            "  pages={457--481},\n"
            "  year={1958},\n"
            "  doi={10.1080/01621459.1958.10501452}\n"
            "}"
        ),
        "lee_bounds": (
            "@article{lee2009training,\n"
            "  title={Training, wages, and sample selection: "
            "Estimating sharp bounds on treatment effects},\n"
            "  author={Lee, David S.},\n"
            "  journal={Review of Economic Studies},\n"
            "  volume={76},\n"
            "  number={3},\n"
            "  pages={1071--1102},\n"
            "  year={2009},\n"
            "  publisher={Oxford University Press},\n"
            "  doi={10.1111/j.1467-937X.2009.00536.x}\n"
            "}"
        ),
        "policy_tree": (
            "@article{athey2021policy,\n"
            "  title={Policy learning with observational data},\n"
            "  author={Athey, Susan and Wager, Stefan},\n"
            "  journal={Econometrica},\n"
            "  volume={89},\n"
            "  number={1},\n"
            "  pages={133--161},\n"
            "  year={2021},\n"
            "  publisher={Wiley},\n"
            "  doi={10.3982/ECTA15732}\n"
            "}"
        ),
        "honest_did": (
            "@article{rambachan2023more,\n"
            "  title={A more credible approach to parallel trends},\n"
            "  author={Rambachan, Ashesh and Roth, Jonathan},\n"
            "  journal={Review of Economic Studies},\n"
            "  volume={90},\n"
            "  number={5},\n"
            "  pages={2555--2591},\n"
            "  year={2023},\n"
            "  publisher={Oxford University Press},\n"
            "  doi={10.1093/restud/rdad018}\n"
            "}"
        ),
        "oster": (
            "@article{oster2019unobservable,\n"
            "  title={Unobservable selection and coefficient "
            "stability: Theory and evidence},\n"
            "  author={Oster, Emily},\n"
            "  journal={Journal of Business \\& Economic "
            "Statistics},\n"
            "  volume={37},\n"
            "  number={2},\n"
            "  pages={187--204},\n"
            "  year={2019},\n"
            "  publisher={Taylor \\& Francis},\n"
            "  doi={10.1080/07350015.2016.1227711}\n"
            "}"
        ),
        "wild_cluster_bootstrap": (
            "@article{cameron2008bootstrap,\n"
            "  title={Bootstrap-Based Improvements for Inference "
            "with Clustered Errors},\n"
            "  author={Cameron, A. Colin and Gelbach, Jonah B. and "
            "Miller, Douglas L.},\n"
            "  journal={Review of Economics and Statistics},\n"
            "  year={2008},\n"
            "  doi={10.1162/rest.90.3.414}\n"
            "}"
        ),
        # --- batch 5 methods-appendix coverage (neural IV / interference /
        #     time-varying confounding / stacked DiD / surrogate; verified
        #     via paper.bib) ---
        "deepiv": (
            "@inproceedings{hartford2017deep,\n"
            "  title={Deep {IV}: A flexible approach for counterfactual prediction},\n"
            "  author={Hartford, Jason and Lewis, Greg and Leyton-Brown, Kevin "
            "and Taddy, Matt},\n"
            "  booktitle={Proceedings of the 34th International Conference on "
            "Machine Learning},\n"
            "  editor={Precup, Doina and Teh, Yee Whye},\n"
            "  series={Proceedings of Machine Learning Research},\n"
            "  volume={70},\n"
            "  pages={1414--1423},\n"
            "  year={2017},\n"
            "  publisher={PMLR},\n"
            "  url={https://proceedings.mlr.press/v70/hartford17a.html},\n"
            "  eprint={1612.09596},\n"
            "  archivePrefix={arXiv}\n"
            "}"
        ),
        "interference": (
            "@article{hudgens2008toward,\n"
            "  title={Toward causal inference with interference},\n"
            "  author={Hudgens, Michael G. and Halloran, "
            "M. Elizabeth},\n"
            "  journal={Journal of the American Statistical "
            "Association},\n"
            "  volume={103},\n"
            "  number={482},\n"
            "  pages={832--842},\n"
            "  year={2008},\n"
            "  publisher={Taylor \\& Francis},\n"
            "  doi={10.1198/016214508000000292}\n"
            "}"
        ),
        "msm": (
            "@article{robins2000marginal,\n"
            "  title={Marginal Structural Models and Causal "
            "Inference in Epidemiology},\n"
            "  author={Robins, James M. and Hernán, "
            "Miguel Ángel and Brumback, Babette},\n"
            "  journal={Epidemiology},\n"
            "  year={2000},\n"
            "  doi={10.1097/00001648-200009000-00011}\n"
            "}"
        ),
        "network_exposure": (
            "@article{aronow2017estimating,\n"
            "  title={Estimating average causal effects under "
            "general interference, with application to a social "
            "network experiment},\n"
            "  author={Aronow, Peter M. and Samii, Cyrus},\n"
            "  journal={The Annals of Applied Statistics},\n"
            "  year={2017},\n"
            "  doi={10.1214/16-aoas1005}\n"
            "}"
        ),
        "surrogate": (
            "@techreport{athey2019surrogate,\n"
            "  title={The Surrogate Index: Combining Short-Term "
            "Proxies to Estimate Long-Term Treatment Effects More "
            "Rapidly and Precisely},\n"
            "  author={Athey, Susan and Chetty, Raj and Imbens, "
            "Guido and Kang, Hyunseung},\n"
            "  year={2019},\n"
            "  doi={10.3386/w26463}\n"
            "}"
        ),
        # --- batch 6 methods-appendix coverage (decomposition family +
        #     multiway clustering; verified via paper.bib) ---
        "oaxaca": (
            "@article{oaxaca1973male,\n"
            "  title={Male-Female Wage Differentials in Urban Labor "
            "Markets},\n"
            "  author={Oaxaca, Ronald},\n"
            "  journal={International Economic Review},\n"
            "  volume={14},\n"
            "  number={3},\n"
            "  pages={693--709},\n"
            "  year={1973},\n"
            "  doi={10.2307/2525981}\n"
            "}"
        ),
        "rif_decomposition": (
            "@article{firpo2009unconditional,\n"
            "  title={Unconditional Quantile Regressions},\n"
            "  author={Firpo, Sergio and Fortin, Nicole M. and "
            "Lemieux, Thomas},\n"
            "  journal={Econometrica},\n"
            "  volume={77},\n"
            "  number={3},\n"
            "  pages={953--973},\n"
            "  year={2009},\n"
            "  doi={10.3982/ECTA6822}\n"
            "}"
        ),
        "dfl_decompose": (
            "@article{dinardo1996labor,\n"
            "  title={Labor Market Institutions and the Distribution "
            "of Wages, 1973-1992: A Semiparametric Approach},\n"
            "  author={DiNardo, John and Fortin, Nicole M. and "
            "Lemieux, Thomas},\n"
            "  journal={Econometrica},\n"
            "  year={1996},\n"
            "  doi={10.2307/2171954}\n"
            "}"
        ),
        "gelbach": (
            "@article{gelbach2016covariates,\n"
            "  title={When Do Covariates Matter? And Which Ones, "
            "and How Much?},\n"
            "  author={Gelbach, Jonah B.},\n"
            "  journal={Journal of Labor Economics},\n"
            "  volume={34},\n"
            "  number={2},\n"
            "  pages={509--543},\n"
            "  year={2016},\n"
            "  doi={10.1086/683668}\n"
            "}"
        ),
        "twoway_cluster": (
            "@article{cameron2011robust,\n"
            "  title={Robust Inference With Multiway Clustering},\n"
            "  author={Cameron, A. Colin and Gelbach, Jonah B. and "
            "Miller, Douglas L.},\n"
            "  journal={Journal of Business \\& Economic "
            "Statistics},\n"
            "  year={2011},\n"
            "  doi={10.1198/jbes.2010.07136}\n"
            "}"
        ),
        "kitagawa": (
            "@article{kitagawa1955components,\n"
            "  title={Components of a Difference Between Two "
            "Rates},\n"
            "  author={Kitagawa, Evelyn M.},\n"
            "  journal={Journal of the American Statistical "
            "Association},\n"
            "  year={1955},\n"
            "  doi={10.2307/2281213}\n"
            "}"
        ),
        # --- batch 7 methods-appendix coverage (RCT adjustment / conformal /
        #     frontier / quantile decomposition / kernel & two-stage; verified
        #     via paper.bib / Crossref / arXiv) ---
        "lin": (
            "@article{lin2013agnostic,\n"
            "  title={Agnostic notes on regression adjustments to "
            "experimental data: Reexamining Freedman's critique},\n"
            "  author={Lin, Winston},\n"
            "  journal={The Annals of Applied Statistics},\n"
            "  volume={7},\n"
            "  number={1},\n"
            "  pages={295--318},\n"
            "  year={2013},\n"
            "  doi={10.1214/12-AOAS583}\n"
            "}"
        ),
        "conformal": (
            "@article{lei2021conformal,\n"
            "  title={Conformal inference of counterfactuals and "
            "individual treatment effects},\n"
            "  author={Lei, Lihua and Cand{\\`e}s, "
            "Emmanuel J.},\n"
            "  journal={Journal of the Royal Statistical Society: "
            "Series B (Statistical Methodology)},\n"
            "  volume={83},\n"
            "  number={5},\n"
            "  pages={911--938},\n"
            "  year={2021},\n"
            "  publisher={Wiley},\n"
            "  doi={10.1111/rssb.12445}\n"
            "}"
        ),
        "frontier": (
            "@article{aigner1977formulation,\n"
            "  title={Formulation and estimation of stochastic "
            "frontier production function models},\n"
            "  author={Aigner, Dennis and Lovell, C.A.Knox and "
            "Schmidt, Peter},\n"
            "  journal={Journal of Econometrics},\n"
            "  year={1977},\n"
            "  doi={10.1016/0304-4076(77)90052-5}\n"
            "}"
        ),
        "machado_mata": (
            "@article{machado2005counterfactual,\n"
            "  title={Counterfactual decomposition of changes in "
            "wage distributions using quantile regression},\n"
            "  author={Machado, José A. F. and Mata, José},\n"
            "  journal={Journal of Applied Econometrics},\n"
            "  year={2005},\n"
            "  doi={10.1002/jae.788}\n"
            "}"
        ),
        "kernel_iv": (
            "@inproceedings{singh2019kernel,\n"
            "  title={Kernel Instrumental Variable Regression},\n"
            "  author={Singh, Rahul and Sahani, Maneesh and "
            "Gretton, Arthur},\n"
            "  booktitle={Advances in Neural Information Processing "
            "Systems},\n"
            "  volume={32},\n"
            "  pages={4595--4607},\n"
            "  year={2019}\n"
            "}"
        ),
        "gardner_did": (
            "@article{gardner2022twostage,\n"
            "  title={Two-stage differences in differences},\n"
            "  author={Gardner, John},\n"
            "  journal={arXiv preprint arXiv:2207.05943},\n"
            "  year={2022}\n"
            "}"
        ),
        # --- batch 8 methods-appendix coverage (randomization inference /
        #     Bayesian causal forest / MTE / DR-learner / nonparametric IV /
        #     sensitivity; verified via paper.bib) ---
        "ri": (
            "@book{fisher1935design,\n"
            "  title={The Design of Experiments},\n"
            "  author={Fisher, Ronald A.},\n"
            "  publisher={Oliver and Boyd, Edinburgh},\n"
            "  year={1935}\n"
            "}"
        ),
        "bcf": (
            "@article{hahn2020bayesian,\n"
            "  title={Bayesian regression tree models for causal "
            "inference: Regularization, confounding, and "
            "heterogeneous effects (with discussion)},\n"
            "  author={Hahn, P. Richard and Murray, Jared S. and "
            "Carvalho, Carlos M.},\n"
            "  journal={Bayesian Analysis},\n"
            "  volume={15},\n"
            "  number={3},\n"
            "  pages={965--1056},\n"
            "  year={2020},\n"
            "  doi={10.1214/19-BA1195}\n"
            "}"
        ),
        "mte": (
            "@techreport{heckman2005structural,\n"
            "  title={Structural Equations, Treatment Effects and "
            "Econometric Policy Evaluation},\n"
            "  author={Heckman, James and Vytlacil, Edward},\n"
            "  year={2005},\n"
            "  doi={10.3386/w11259}\n"
            "}"
        ),
        "dr_learner": (
            "@article{kennedy2023towards,\n"
            "  title={Towards optimal doubly robust estimation of "
            "heterogeneous causal effects},\n"
            "  author={Kennedy, Edward H.},\n"
            "  journal={Electronic Journal of Statistics},\n"
            "  volume={17},\n"
            "  number={2},\n"
            "  pages={3008--3049},\n"
            "  year={2023},\n"
            "  doi={10.1214/23-EJS2157}\n"
            "}"
        ),
        "npiv": (
            "@article{newey2003instrumental,\n"
            "  title={Instrumental Variable Estimation of "
            "Nonparametric Models},\n"
            "  author={Newey, Whitney K. and Powell, James L.},\n"
            "  journal={Econometrica},\n"
            "  year={2003},\n"
            "  doi={10.1111/1468-0262.00459}\n"
            "}"
        ),
        "sensemakr": (
            "@article{cinelli2020making,\n"
            "  title={Making sense of sensitivity: Extending omitted "
            "variable bias},\n"
            "  author={Cinelli, Carlos and Hazlett, Chad},\n"
            "  journal={Journal of the Royal Statistical Society: "
            "Series B (Statistical Methodology)},\n"
            "  volume={82},\n"
            "  number={1},\n"
            "  pages={39--67},\n"
            "  year={2020},\n"
            "  publisher={Wiley},\n"
            "  doi={10.1111/rssb.12348}\n"
            "}"
        ),
        # --- batch 9 methods-appendix coverage (balancing weights / matching /
        #     selection / IV / ensembles; verified via paper.bib) ---
        "ebalance": (
            "@article{hainmueller2012entropy,\n"
            "  title={Entropy Balancing for Causal Effects: A "
            "Multivariate Reweighting Method to Produce Balanced "
            "Samples in Observational Studies},\n"
            "  author={Hainmueller, Jens},\n"
            "  journal={Political Analysis},\n"
            "  year={2012},\n"
            "  doi={10.1093/pan/mpr025}\n"
            "}"
        ),
        "cbps": (
            "@article{imai2014covariate,\n"
            "  title={Covariate Balancing Propensity Score},\n"
            "  author={Imai, Kosuke and Ratkovic, Marc},\n"
            "  journal={Journal of the Royal Statistical Society "
            "Series B},\n"
            "  volume={76},\n"
            "  number={1},\n"
            "  pages={243--263},\n"
            "  year={2014},\n"
            "  doi={10.1111/rssb.12027}\n"
            "}"
        ),
        "sbw": (
            "@article{zubizarreta2015stable,\n"
            "  title={Stable Weights that Balance Covariates for "
            "Estimation With Incomplete Outcome Data},\n"
            "  author={Zubizarreta, José R.},\n"
            "  journal={Journal of the American Statistical "
            "Association},\n"
            "  year={2015},\n"
            "  doi={10.1080/01621459.2015.1023805}\n"
            "}"
        ),
        "heckman": (
            "@article{heckman1979sample,\n"
            "  title={Sample Selection Bias as a Specification "
            "Error},\n"
            "  author={Heckman, James J.},\n"
            "  journal={Econometrica},\n"
            "  year={1979},\n"
            "  doi={10.2307/1912352}\n"
            "}"
        ),
        "jive": (
            "@article{angrist1999jackknife,\n"
            "  title={Jackknife instrumental variables "
            "estimation},\n"
            "  author={Angrist, J. D. and Imbens, G. W. and "
            "Krueger, A. B.},\n"
            "  journal={Journal of Applied Econometrics},\n"
            "  year={1999},\n"
            "  doi={10.1002/(sici)1099-1255(199901/02)14:1<57::aid-jae501>3.3.co;2-7}\n"
            "}"
        ),
        "super_learner": (
            "@article{vanderlaan2007super,\n"
            "  title={Super Learner},\n"
            "  author={van der Laan, Mark J. and Polley, Eric C "
            "and Hubbard, Alan E.},\n"
            "  journal={Statistical Applications in Genetics and "
            "Molecular Biology},\n"
            "  year={2007},\n"
            "  doi={10.2202/1544-6115.1309}\n"
            "}"
        ),
        # --- batch 10 methods-appendix coverage (bounds / time-series /
        #     spatial / structure learning / extended TWFE; verified via
        #     paper.bib) ---
        "balke_pearl": (
            "@article{balke1997bounds,\n"
            "  title={Bounds on Treatment Effects From Studies With "
            "Imperfect Compliance},\n"
            "  author={Balke, Alexander and Pearl, Judea},\n"
            "  journal={Journal of the American Statistical "
            "Association},\n"
            "  year={1997},\n"
            "  doi={10.2307/2965583}\n"
            "}"
        ),
        "horowitz_manski": (
            "@article{horowitz2000nonparametric,\n"
            "  title={Nonparametric Analysis of Randomized "
            "Experiments with Missing Covariate and Outcome "
            "Data},\n"
            "  author={Horowitz, Joel L. and Manski, "
            "Charles F.},\n"
            "  journal={Journal of the American Statistical "
            "Association},\n"
            "  year={2000},\n"
            "  doi={10.1080/01621459.2000.10473902}\n"
            "}"
        ),
        "causal_impact": (
            "@article{brodersen2015inferring,\n"
            "  title={Inferring causal impact using Bayesian "
            "structural time-series models},\n"
            "  author={Brodersen, Kay H. and Gallusser, Fabian and "
            "Koehler, Jim and Remy, Nicolas and Scott, "
            "Steven L.},\n"
            "  journal={The Annals of Applied Statistics},\n"
            "  year={2015},\n"
            "  doi={10.1214/14-aoas788}\n"
            "}"
        ),
        "conley": (
            "@article{conley1999estimation,\n"
            "  title={GMM estimation with cross sectional "
            "dependence},\n"
            "  author={Conley, T.G.},\n"
            "  journal={Journal of Econometrics},\n"
            "  year={1999},\n"
            "  doi={10.1016/s0304-4076(98)00084-0}\n"
            "}"
        ),
        "notears": (
            "@inproceedings{zheng2018dags,\n"
            "  title={DAGs with NO TEARS: Continuous optimization "
            "for structure learning},\n"
            "  author={Zheng, Xun and Aragam, Bryon and Ravikumar, "
            "Pradeep K. and Xing, Eric P.},\n"
            "  booktitle={Advances in Neural Information Processing "
            "Systems},\n"
            "  volume={31},\n"
            "  year={2018}\n"
            "}"
        ),
        "etwfe": (
            "@misc{wooldridge2021two,\n"
            "  title={Two-Way Fixed Effects, the Two-Way Mundlak "
            "Regression, and Difference-in-Differences "
            "Estimators},\n"
            "  author={Wooldridge, Jeffrey M.},\n"
            "  journal={SSRN Electronic Journal},\n"
            "  year={2021},\n"
            "  doi={10.2139/ssrn.3906345}\n"
            "}"
        ),
        # --- batch 11 methods-appendix coverage (causal discovery + weak-IV
        #     robust inference + local projections; verified via paper.bib /
        #     Crossref / JMLR) ---
        "pc_algorithm": (
            "@book{spirtes2000causation,\n"
            "  title={Causation, Prediction, and Search},\n"
            "  author={Spirtes, Peter and Glymour, Clark and "
            "Scheines, Richard},\n"
            "  year={2000},\n"
            "  edition={2nd},\n"
            "  publisher={MIT Press},\n"
            "  doi={10.7551/mitpress/1754.001.0001}\n"
            "}"
        ),
        "fci": (
            "@book{spirtes2000causation,\n"
            "  title={Causation, Prediction, and Search},\n"
            "  author={Spirtes, Peter and Glymour, Clark and "
            "Scheines, Richard},\n"
            "  year={2000},\n"
            "  edition={2nd},\n"
            "  publisher={MIT Press},\n"
            "  doi={10.7551/mitpress/1754.001.0001}\n"
            "}"
        ),
        "lingam": (
            "@article{shimizu2006linear,\n"
            "  title={A Linear Non-Gaussian Acyclic Model for "
            "Causal Discovery},\n"
            "  author={Shimizu, Shohei and Hoyer, Patrik O. and "
            'Hyv{\\"a}rinen, Aapo and Kerminen, Antti},\n'
            "  journal={Journal of Machine Learning Research},\n"
            "  volume={7},\n"
            "  pages={2003--2030},\n"
            "  year={2006}\n"
            "}"
        ),
        "ges": (
            "@article{chickering2002optimal,\n"
            "  title={Optimal Structure Identification With Greedy "
            "Search},\n"
            "  author={Chickering, David Maxwell},\n"
            "  journal={Journal of Machine Learning Research},\n"
            "  volume={3},\n"
            "  pages={507--554},\n"
            "  year={2002},\n"
            "  doi={10.1162/153244303321897717}\n"
            "}"
        ),
        "anderson_rubin": (
            "@article{anderson1949estimation,\n"
            "  title={Estimation of the Parameters of a Single "
            "Equation in a Complete System of Stochastic "
            "Equations},\n"
            "  author={Anderson, T. W. and Rubin, Herman},\n"
            "  journal={The Annals of Mathematical Statistics},\n"
            "  year={1949},\n"
            "  doi={10.1214/aoms/1177730090}\n"
            "}"
        ),
        "local_projections": (
            "@article{jorda2005estimation,\n"
            "  title={Estimation and Inference of Impulse Responses "
            "by Local Projections},\n"
            "  author={Jord{\\`a}, {\\`O}scar},\n"
            "  journal={American Economic Review},\n"
            "  volume={95},\n"
            "  number={1},\n"
            "  pages={161--182},\n"
            "  year={2005},\n"
            "  doi={10.1257/0002828053828518}\n"
            "}"
        ),
        # --- batch 12 methods-appendix coverage (principal stratification /
        #     target trial / VAR / transportability / overlap weights; verified
        #     via paper.bib / Crossref) ---
        "principal_strat": (
            "@article{frangakis2002principal,\n"
            "  title={Principal Stratification in Causal "
            "Inference},\n"
            "  author={Frangakis, Constantine E. and Rubin, "
            "Donald B.},\n"
            "  journal={Biometrics},\n"
            "  year={2002},\n"
            "  doi={10.1111/j.0006-341x.2002.00021.x}\n"
            "}"
        ),
        "target_trial": (
            "@article{hernan2016using,\n"
            "  title={Using Big Data to Emulate a Target Trial When "
            "a Randomized Trial Is Not Available},\n"
            "  author={Hern{\\'a}n, Miguel A. and Robins, "
            "James M.},\n"
            "  journal={American Journal of Epidemiology},\n"
            "  volume={183},\n"
            "  number={8},\n"
            "  pages={758--764},\n"
            "  year={2016},\n"
            "  doi={10.1093/aje/kwv254}\n"
            "}"
        ),
        "var": (
            "@article{sims1980macroeconomics,\n"
            "  title={Macroeconomics and Reality},\n"
            "  author={Sims, Christopher A.},\n"
            "  journal={Econometrica},\n"
            "  volume={48},\n"
            "  number={1},\n"
            "  pages={1--48},\n"
            "  year={1980},\n"
            "  doi={10.2307/1912017}\n"
            "}"
        ),
        "transport": (
            "@article{bareinboim2016causal,\n"
            "  title={Causal inference and the data-fusion "
            "problem},\n"
            "  author={Bareinboim, Elias and Pearl, Judea},\n"
            "  journal={Proceedings of the National Academy of "
            "Sciences},\n"
            "  volume={113},\n"
            "  number={27},\n"
            "  pages={7345--7352},\n"
            "  year={2016},\n"
            "  doi={10.1073/pnas.1510507113}\n"
            "}"
        ),
        "overlap_weights": (
            "@article{li2018balancing,\n"
            "  title={Balancing Covariates via Propensity Score "
            "Weighting},\n"
            "  author={Li, Fan and Morgan, Kari Lock and "
            "Zaslavsky, Alan M.},\n"
            "  journal={Journal of the American Statistical "
            "Association},\n"
            "  volume={113},\n"
            "  number={521},\n"
            "  pages={390--400},\n"
            "  year={2018},\n"
            "  doi={10.1080/01621459.2016.1260466}\n"
            "}"
        ),
    }

    #: The matched sample after sp.match (set on the instance); polars for
    #: user code after sp.set_frame_output("polars").
    matched_data = BoundaryFrame()

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        # A subclass's own tidy() / glance() also hand polars to user code
        # after sp.set_frame_output("polars").
        wrap_table_methods(cls)

    def __init__(
        self,
        method: str,
        estimand: str,
        estimate: float,
        se: float,
        pvalue: float,
        ci: tuple,
        alpha: float,
        n_obs: int,
        detail: Optional[pd.DataFrame] = None,
        model_info: Optional[Dict[str, Any]] = None,
        _influence_funcs: Optional[np.ndarray] = None,
        _citation_key: Optional[str] = None,
    ):
        self.method = method
        self.estimand = estimand
        self.estimate = estimate
        self.se = se
        self.pvalue = pvalue
        self.ci = ci
        self.alpha = alpha
        self.n_obs = n_obs
        self.detail = detail
        self.model_info = model_info or {}
        self._influence_funcs = _influence_funcs
        self._citation_key = _citation_key

    def get_oof(self) -> "OOFBundle":
        """Return an independent snapshot of retained repeated-cross-fit OOF data.

        Returns
        -------
        OOFBundle
            All retained repeats, row identities, predictions and scores.
            Requires an unweighted IRM ATE fit with ``store_oof=True``;
            otherwise raises ValueError. A PLR or PLIV fit with
            ``store_oof=True`` keeps a residual table instead, and this
            method raises and points to :meth:`get_residuals`. Ordinary
            result serialization omits this individual-level snapshot; use
            its explicit JSON exporter.

        Examples
        --------
        >>> import statspai as sp
        >>> callable(sp.CausalResult.get_oof)
        True

        References
        ----------
        See ``docs/dml_oof_audit.md`` for the versioned data contract.
        """
        from ..dml.oof import _get_result_oof

        return _get_result_oof(self)

    def get_residuals(self, rep: Optional[int] = None) -> pd.DataFrame:
        """Return retained DML residual/score rows, optionally for one repeat.

        Parameters
        ----------
        rep : int or None, default None
            Zero-based repeat selector; None returns every repeat. Booleans
            and nonintegers are rejected, as are out-of-range repeats.

        Returns
        -------
        pandas.DataFrame
            For an IRM ATE fit: fresh row/fold identities, centered score
            ``psi``, outcome residual ``y_minus_gd``, and treatment residual
            ``d_minus_ps_raw``. For a PLR fit (``sp.dml(model='plr',
            store_oof=True)``): ``rep``, ``row_id``, ``input_position``,
            ``fold_id``, ``y``, ``d``, the out-of-fold predictions ``l_hat``
            and ``m_hat``, the residuals ``y_resid`` and ``d_resid``, and
            the score ``psi``. A PLIV fit adds ``z``, ``r_hat`` and
            ``z_resid``; the IV-type score adds ``g_hat``. Requires a fit
            with ``store_oof=True``.

        Examples
        --------
        >>> import statspai as sp
        >>> callable(sp.CausalResult.get_residuals)
        True

        References
        ----------
        See ``docs/dml_oof_audit.md`` for residual definitions.
        """
        from ..dml.oof import _get_result_residuals

        return _get_result_residuals(self, rep=rep)

    # ------------------------------------------------------------------
    # Backward compatibility with EconometricResults
    # ------------------------------------------------------------------

    @property
    def att(self) -> float:
        """The headline estimate, when the estimand is the ATT.

        R ``did`` and Stata ``csdid`` users (and code written from their
        habits) read the overall effect as ``.att``. The name is answered
        only when it is true: for an ATT (``'ATT'``, ``'ATET'``,
        ``'Overall ATT ...'``, ``'ATT (avg post)'``) it is
        :attr:`estimate`. Any other estimand (ATE, LATE, a per-cohort or
        dose-response label) raises ``AttributeError`` naming the estimand
        and pointing to ``.estimate``, so ``hasattr(result, 'att')`` reads
        as "this number is an ATT".
        """
        label = str(getattr(self, "estimand", "") or "").strip()
        if _is_att_label(label):
            return self.estimate
        raise AttributeError(
            f"'att': this result's estimand is {label!r}, not the ATT; "
            "the headline number is `.estimate`"
        )

    @property
    def params(self) -> pd.Series:
        """Treatment effect as a params Series (for outreg2 compatibility)."""
        return pd.Series({self.estimand: self.estimate})

    @property
    def std_errors(self) -> pd.Series:
        return pd.Series({self.estimand: self.se})

    @property
    def tvalues(self) -> pd.Series:
        """The statistic behind :attr:`pvalue`: ``estimate / se``, or
        ``log(estimate) / se_log`` for a ratio tested on the log scale."""
        return pd.Series({self.estimand: self._headline_statistic()})

    @property
    def pvalues(self) -> pd.Series:
        return pd.Series({self.estimand: self.pvalue})

    @property
    def diagnostics(self) -> Dict[str, Any]:
        return self.model_info

    @property
    def data_info(self) -> Dict[str, Any]:
        return {"nobs": self.n_obs}

    @property
    def nobs(self) -> Optional[int]:
        """Alias of ``n_obs``, the name :class:`EconometricResults` uses."""
        n = self.n_obs
        try:
            return None if n is None else int(n)
        except (TypeError, ValueError):
            return None

    @nobs.setter
    def nobs(self, value: Any) -> None:
        self.n_obs = value

    @array_method
    def vcov(self) -> pd.DataFrame:
        """Covariance matrix of :attr:`params`, labelled like ``params``.

        For the usual single headline effect this is the 1 x 1 matrix
        ``se ** 2``; results whose ``params`` hold several estimates use the
        stored matrix behind their standard errors.  The event-study
        covariance of a DID fit is ``model_info['event_study_vcov']`` (see
        :func:`sp.event_study_vcov`).

        Examples
        --------
        >>> import statspai as sp
        >>> callable(sp.CausalResult.vcov)
        True
        """
        return _params_vcov(self)

    def conf_int(self, alpha: Optional[float] = None) -> pd.DataFrame:
        """Confidence intervals for :attr:`params`, as ``EconometricResults.conf_int``.

        At the fit-time ``alpha`` the headline row is the interval the
        estimator reported (``result.ci`` -- a bootstrap or t interval stays
        what it was).  Any other ``alpha`` gives the pointwise interval
        ``estimate -/+ crit * se`` on the fit's own reference distribution,
        the one behind ``pvalue`` and ``ci`` (t(G - 1) for a clustered event
        study, say; before 1.62 the normal unless the fit recorded
        ``model_info['df_resid']``). This is the interval
        :meth:`tidy` (``conf_level=1 - alpha``) and :meth:`summary`
        (``alpha=``) report; before 1.42 this method always used the
        normal. A warning says so when the interval of the fit is of
        another kind (percentiles, bias-corrected, an inverted test), and
        bounds on a partially identified effect are refused: refit with
        ``alpha=`` for those.

        Parameters
        ----------
        alpha : float, optional
            Significance level; defaults to the fit-time ``alpha``.

        Returns
        -------
        pd.DataFrame
            One row per parameter; columns ``f"{alpha/2:.3f}"`` and
            ``f"{1-alpha/2:.3f}"``.

        Examples
        --------
        >>> import statspai as sp
        >>> callable(sp.CausalResult.conf_int)
        True
        """
        fit_alpha = 0.05 if self.alpha is None else float(self.alpha)
        a = fit_alpha if alpha is None else _validate_probability(alpha, name="alpha")
        params = self.params
        se = self.std_errors
        crit = self._interval_crit(a)
        lower = params - crit * se
        upper = params + crit * se
        ci = self.ci
        if (
            len(params) == 1
            and np.isclose(a, fit_alpha)
            and isinstance(ci, (tuple, list, np.ndarray))
            and len(ci) == 2
        ):
            lower = pd.Series([float(ci[0])], index=params.index)
            upper = pd.Series([float(ci[1])], index=params.index)
        elif len(params) == 1 and self._log_scale() is not None:
            lo, hi = self._headline_interval(a)
            lower = pd.Series([lo], index=params.index)
            upper = pd.Series([hi], index=params.index)
        elif len(params) == 1:
            self._warn_other_interval(a)
        return pd.DataFrame(
            {f"{a / 2:.3f}": lower, f"{1 - a / 2:.3f}": upper},
            index=params.index,
        )

    # ------------------------------------------------------------------
    # Uniform CATE access (shared vocabulary with CausalForest.effect)
    # ------------------------------------------------------------------

    @property
    def cate(self) -> np.ndarray:
        """Per-unit conditional treatment effects, when the estimator
        produced them (``metalearner`` / ``tarnet`` / ``dml`` IRM …).

        Uniform accessor mirroring ``CausalForest.effect()`` so CATE
        estimators share one vocabulary: ``result.cate`` instead of
        digging through ``result.model_info['cate']``.
        """
        if "_cate_attr" in self.__dict__:
            return self.__dict__["_cate_attr"]
        for key in ("cate", "ite"):
            if key in self.model_info:
                return np.asarray(self.model_info[key], dtype=float).ravel()
        raise MethodIncompatibility(
            f"{self.method!r} result does not carry per-unit effects.",
            recovery_hint=(
                "Use a CATE estimator (sp.metalearner, sp.tarnet, "
                "sp.causal_forest) to get individual-level effects."
            ),
        )

    @cate.setter
    def cate(self, value: Any) -> None:
        # Subclasses may assign per-unit effects directly; stored
        # verbatim and preferred by the getter.
        self.__dict__["_cate_attr"] = value

    def effect(self, X: Optional[Any] = None) -> np.ndarray:
        """Conditional treatment effects — estimation-sample by default.

        With ``X=None`` returns the stored per-unit effects (same as
        :attr:`cate`).  With new covariates ``X``, delegates to the
        fitted model when the producing estimator attached one
        (``tarnet`` / ``cfrnet`` / ``dragonnet`` do); otherwise raises
        with a pointer to an estimator that supports out-of-sample
        prediction.
        """
        if X is None:
            return self.cate
        effect_fn = getattr(self, "_effect_fn", None)
        if effect_fn is not None:
            return np.asarray(effect_fn(np.asarray(X)), dtype=float).ravel()
        raise MethodIncompatibility(
            f"{self.method!r} result cannot predict effects for new X: "
            "no fitted model is attached.",
            recovery_hint=(
                "Refit with sp.causal_forest / sp.tarnet, which support "
                "out-of-sample effect prediction."
            ),
        )

    @property
    def coef(self) -> "ScalarEffect":
        """The headline effect with its inference, as a float-compatible
        :class:`ScalarEffect`.

        ``float(result.coef)`` (and duck-typing probes like
        ``float(getattr(res, "coef", res.estimate))``) equal
        ``result.estimate``; printing shows the SE / CI / p-value, and
        ``.se`` / ``.ci`` / ``.pvalue`` are attributes.  The
        multi-coefficient counterpart is
        :meth:`EconometricResults.coef`, which takes a term name.
        """
        return ScalarEffect(
            self.estimate,
            estimand=self.estimand,
            se=self.se,
            ci=self.ci,
            pvalue=self.pvalue,
            detail={"alpha": self.alpha},
        )

    def test(self, hypothesis: str) -> Dict[str, Any]:
        """Wald test on the reported effect(s) -- Stata's ``test``.

        Shorthand for :func:`statspai.test` ``(result, hypothesis)``; terms
        are the names in ``result.params`` (e.g. ``"ATT = 0"``).
        """
        from ..postestimation.hypothesis import test as _test

        return _test(self, hypothesis)

    def lincom(self, expression: str, alpha: float = 0.05) -> Dict[str, Any]:
        """Linear combination of the reported effect(s) -- Stata's ``lincom``.

        Shorthand for :func:`statspai.lincom` ``(result, expression, alpha)``.
        """
        from ..postestimation.hypothesis import lincom as _lincom

        return _lincom(self, expression, alpha=alpha)

    # ------------------------------------------------------------------
    # Panel-counterfactual conveniences (synth / matrix completion / …)
    # ------------------------------------------------------------------

    @property
    def weights(self) -> Any:
        """Unit weights, when the estimator solves for them.

        Estimator subclasses that assign ``self.weights`` directly
        (e.g. ``sp.sbw``) get their stored value back verbatim.
        Otherwise, synthetic-control-family results return their donor
        weights from ``model_info`` coerced to a tidy DataFrame, and a
        ``sp.match`` result returns the matched-sample weight of each row
        of the data (``model_info['matched_data']['_weight']``, 0 when
        unmatched).
        """
        if "_weights_attr" in self.__dict__:
            return self.__dict__["_weights_attr"]
        w = self.model_info.get("weights")
        if w is None:
            matched = self.model_info.get("matched_data")
            if isinstance(matched, pd.DataFrame) and "_weight" in matched.columns:
                # a matching result: the weight of each row of the data in
                # the matched sample (0 for an unmatched row)
                return matched["_weight"].fillna(0.0).rename("weight")
            raise MethodIncompatibility(
                f"{self.method!r} result has no unit weights.",
                recovery_hint=(
                    "Weights are produced by the synthetic-control family "
                    "(sp.synth and friends: donor weights), by the "
                    "balancing estimators (sp.ebalance, sp.sbw) and by "
                    "sp.match (model_info['matched_data']['_weight'])."
                ),
            )
        if isinstance(w, pd.DataFrame):
            return w
        if isinstance(w, pd.Series):
            return w.rename("weight").rename_axis("unit").reset_index()
        if isinstance(w, dict):
            return pd.DataFrame({"unit": list(w.keys()), "weight": list(w.values())})
        return pd.DataFrame({"weight": np.asarray(w).ravel()})

    @weights.setter
    def weights(self, value: Any) -> None:
        # Estimators like sp.sbw assign per-unit weight vectors on the
        # result instance; stored verbatim and preferred by the getter.
        self.__dict__["_weights_attr"] = value

    def counterfactual(self) -> Any:
        """Counterfactual (untreated) outcome path for the treated
        unit(s).

        Uniform accessor across the "fill in the table" estimators:
        synthetic control results return the synthetic series (a
        ``pd.Series`` indexed by time when the time index is stored);
        matrix-completion results return the completed row(s) for the
        treated unit(s) — a Series for a single treated unit, a
        DataFrame for several.
        """
        mi = self.model_info
        if "Y_synth" in mi:
            y_synth = np.asarray(mi["Y_synth"], dtype=float).ravel()
            times = mi.get("times")
            if times is not None and len(times) == len(y_synth):
                return pd.Series(y_synth, index=list(times), name="counterfactual")
            return pd.Series(y_synth, name="counterfactual")
        cf = mi.get("counterfactual")
        if cf is not None:
            if isinstance(cf, pd.DataFrame) and len(cf) == 1:
                series = cf.iloc[0].copy()
                series.name = cf.index[0]
                return series
            return cf
        raise MethodIncompatibility(
            f"{self.method!r} result has no stored counterfactual path.",
            recovery_hint=(
                "Counterfactual series are produced by sp.synth and "
                "sp.matrix_completion / sp.mc_panel."
            ),
        )

    @property
    def gaps(self) -> Any:
        """Treated-minus-counterfactual gap path (same shape/index as
        :meth:`counterfactual`)."""
        if "_gaps_attr" in self.__dict__:
            return self.__dict__["_gaps_attr"]
        mi = self.model_info
        if "Y_synth" in mi and "Y_treated" in mi:
            cf = self.counterfactual()
            observed = np.asarray(mi["Y_treated"], dtype=float).ravel()
            return pd.Series(observed - cf.to_numpy(), index=cf.index, name="gap")
        if "counterfactual" in mi and "observed_df" in mi:
            cf_frame = mi["counterfactual"]
            observed = mi["observed_df"].loc[cf_frame.index]
            gap = observed - cf_frame
            if len(gap) == 1:
                series = gap.iloc[0].copy()
                series.name = gap.index[0]
                return series
            return gap
        raise MethodIncompatibility(
            f"{self.method!r} result has no stored counterfactual path.",
            recovery_hint=(
                "Gap paths are produced by sp.synth and "
                "sp.matrix_completion / sp.mc_panel."
            ),
        )

    @gaps.setter
    def gaps(self, value: Any) -> None:
        self.__dict__["_gaps_attr"] = value

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _stars(pvalue: float) -> str:
        """Significance stars."""
        if pd.isna(pvalue):
            return ""
        if pvalue < 0.01:
            return "***"
        if pvalue < 0.05:
            return "**"
        if pvalue < 0.1:
            return "*"
        return ""

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------

    def summary(
        self,
        alpha: Optional[float] = None,
        digits: Optional[int] = None,
        fmt: Union[str, int, None] = None,
    ) -> str:
        """
        Generate a formatted text summary of the causal estimation results.

        Parameters
        ----------
        alpha : float, optional
            Override significance level for display.
        digits : int, optional
            Decimal places. Shorthand for ``fmt="%.3f"``; passing both raises.
        fmt : str or int, optional
            Numeric format, defaulting to ``"auto"`` — the same precision
            the export methods use, so what you read on screen is what
            :meth:`to_latex` / :meth:`to_markdown` will write. Previously
            this block was pinned at six decimals and could not agree with
            any exported table.

        Returns
        -------
        str
        """
        alpha = self.alpha if alpha is None else alpha
        alpha = _validate_probability(alpha, name="alpha")
        fmt = _resolve_digits(fmt, digits, default=_AUTO)
        lines: List[str] = []

        lines.append("=" * 78)
        lines.append(f"  {self.method}")
        lines.append("=" * 78)
        lines.append("")

        stars = self._stars(self.pvalue)
        # The interval at the requested level. The stored ``ci`` is at the
        # fit-time level; printing it under another level's label (as this
        # did until 2026-10) misstated the coverage. A stored interval of
        # the form estimate -/+ crit * se is rescaled, as tidy() does;
        # any other (bootstrap, bias-corrected, test inversion) cannot be,
        # and is printed at its own level with a note.
        asked = alpha
        fit_alpha = self._fit_alpha()
        fit_se, _, ci_lo, ci_hi = self._inference_or_nan()
        level_note: Optional[str] = None
        if abs(alpha - fit_alpha) > 1e-9:
            if self._log_scale() is not None or self._ci_is_symmetric(fit_alpha):
                ci_lo, ci_hi = self._headline_interval(alpha)
            else:
                level_note = (
                    f"  (alpha={alpha:g} not applied: this interval is not "
                    "estimate -/+ crit * se and is shown at the fit-time "
                    "level; refit with alpha= for another level.)"
                )
                alpha = fit_alpha
        # One precision for the estimate, its SE and the interval it implies.
        point, se, lo, hi = _format_pair(self.estimate, fit_se, ci_lo, ci_hi, fmt=fmt)
        # An unbounded end (test-inversion intervals can have one) is an
        # answer, not a missing value: print it rather than a blank.
        lo = _unbounded_label(ci_lo, lo)
        hi = _unbounded_label(ci_hi, hi)
        # Keep the sign column that " .6f" used to provide.
        signed = point if point.startswith("-") else f" {point}"
        lines.append(f"  {self.estimand}:      {signed} {stars}")
        # A headline with no standard error (a test statistic, e.g. the
        # rddensity T) prints no empty "Std. Error: ()" / "[, ]" lines.
        pct = f"{100 * (1 - alpha):g}"
        if not _all_nan(self.se, ci_lo, ci_hi):
            lines.append(f"  Std. Error:  ({se})")
            lines.append(f"  [{pct}% CI]:    [{lo},  {hi}]")
        if level_note is not None:
            lines.append(level_note)
        lines.append(f"  P-value:     {_format_pvalue(self.pvalue)}")
        lines.append("")

        # Identifying assumption, stated rather than implied.
        #
        # Baker et al. (2026, §5.2.2) ask practitioners to say which
        # parallel-trends assumption they impose, because in a staggered
        # design the comparison-group option *is* an assumption choice
        # and readers cannot otherwise tell which one was made. The
        # estimators record it in model_info['parallel_trends']; print it
        # next to the estimate so it travels with the number.
        pt = self.model_info.get("parallel_trends")
        if isinstance(pt, dict) and pt.get("label"):
            lines.append(
                f"  Identifying assumption: {pt['label']} — {pt.get('name', '')}"
            )
            if pt.get("comparison"):
                lines.append(f"    comparison group:   {pt['comparison']}")
            if pt.get("restricts_pretrends") is not None:
                lines.append(f"    restricts pre-trends: {pt['restricts_pretrends']}")
            if pt.get("conditional"):
                lines.append(
                    "    conditional on covariates; also requires strong "
                    "overlap (SO)"
                )
            lines.append("")

        # ω weights change the estimand, so say so where the number is read.
        #
        # Gated on the parallel-trends record, not on ``weighted`` alone:
        # several DML modules also set ``model_info['weighted']`` for
        # ``sample_weight``, and this paragraph is specifically about the
        # DiD estimand ("the population the treated units represent"),
        # which would be wrong there.
        if isinstance(pt, dict) and pt.get("label") and self.model_info.get("weighted"):
            lines.append(
                f"  Weighted by '{self.model_info.get('weights')}' — this is "
                "the omega-weighted ATT"
            )
            lines.append(
                "    (the average over the population the treated units "
                "represent, not over"
            )
            lines.append(
                "     the treated units themselves). A different estimand, "
                "not a robustness check."
            )
            lines.append("")

        # Event study coefficients — accept either the (relative_time, att)
        # convention emitted by did_imputation / callaway_santanna or the
        # (rel_time, estimate) convention emitted by wooldridge_did /
        # etwfe. Skip the block silently when neither pair is present so a
        # bare-minimum result object still summarises cleanly.
        # The key can be present with a None value (gardner_did without an
        # event window), so test the value, not the key.
        es = self.model_info.get("event_study")
        es_cols = _event_study_columns(es)
        if es_cols is not None:
            time_col, est_col = es_cols
            es = cast(pd.DataFrame, es)
            lines.append("-" * 78)
            lines.append("  Event Study Coefficients")
            lines.append("-" * 78)
            for _, row in es.iterrows():
                e = int(row[time_col])
                att = row[est_col]
                se_v = row["se"]
                pv = row.get("pvalue", np.nan)
                s = self._stars(pv)
                lines.append(f"  e = {e:>3d}  |  {att:>10.4f}  ({se_v:.4f}) {s}")
            lines.append("")

        # Detailed estimates
        if self.detail is not None and len(self.detail) > 0:
            if "att" in self.detail.columns:
                # Causal inference format (group-time ATTs)
                cols = [
                    c
                    for c in [
                        "group",
                        "time",
                        "relative_time",
                        "att",
                        "se",
                        "ci_lower",
                        "ci_upper",
                        "pvalue",
                    ]
                    if c in self.detail.columns
                ]
                title_str = _att_detail_title(cols)
            elif "method" in self.detail.columns and "estimate" in self.detail.columns:
                # RD-style inference table
                cols = [
                    c
                    for c in [
                        "method",
                        "estimate",
                        "se",
                        "z",
                        "pvalue",
                        "ci_lower",
                        "ci_upper",
                    ]
                    if c in self.detail.columns
                ]
                title_str = "Inference"
            elif "coefficient" in self.detail.columns:
                # Regression format (variable / coefficient / se)
                cols = [
                    c
                    for c in ["variable", "coefficient", "se", "tstat", "z", "pvalue"]
                    if c in self.detail.columns
                ]
                title_str = "Regression Coefficients"
            else:
                cols = list(self.detail.columns)
                title_str = "Detailed Estimates"
            # A balance table says which sample it describes
            # (``detail.attrs['stage']``, set by sp.match): the table under
            # an unlabelled heading was read as the balance after matching
            # when it is the balance before.
            stage = _balance_stage(self.detail)
            if stage is not None:
                title_str = f"Covariate Balance, {stage}"
            lines.append("-" * 78)
            lines.append(f"  {title_str}")
            lines.append("-" * 78)
            lines.append(self.detail[cols].to_string(index=False, float_format="%.4f"))
            lines.extend(_balance_footnote(self.detail))
            if asked != fit_alpha and {"ci_lower", "ci_low"} & set(cols):
                lines.append(
                    f"  (intervals of this table: {level_label(fit_alpha)}, the "
                    "level of the fit)"
                )
            lines.append("")
            after = self.model_info.get("balance_after")
            after_stage = _balance_stage(after)
            if (
                stage is not None
                and after_stage is not None
                and isinstance(after, pd.DataFrame)
                and len(after) > 0
            ):
                lines.append("-" * 78)
                lines.append(f"  Covariate Balance, {after_stage}")
                lines.append("-" * 78)
                lines.append(after.to_string(index=False, float_format="%.4f"))
                lines.extend(_balance_footnote(after))
                lines.append("")

        # Pre-trend test
        # ``None`` when no test was run (``pretest='none'``, or an event
        # window without leads); summary() used to crash subscripting it.
        pt = self.model_info.get("pretrend_test")
        if isinstance(pt, dict) and "statistic" in pt and "pvalue" in pt:
            dof = pt.get("df")
            if dof is not None and pt.get("df_denom") is not None:
                # An F test (the event-study regression's clustered Wald
                # test divided by its number of restrictions).
                label = f"F({dof}, {int(pt['df_denom'])})"
            else:
                label = f"chi2({dof})" if dof is not None else "chi2"
            lines.append("-" * 78)
            p_f, p_chi2 = pt.get("pvalue_f"), pt.get("pvalue_chi2")
            if p_f is not None and p_chi2 is not None:
                # Callaway-Sant'Anna reports both: the Hotelling-F p-value
                # by default, the chi2 one that R did / csdid print.
                both = [
                    f"p (Hotelling F) = {float(p_f):.4f}",
                    f"p (chi2, R did / csdid) = {float(p_chi2):.4f}",
                ]
                if pt.get("pvalue_method") == "chi2":
                    both.reverse()
                p_text = "; ".join(both)
            else:
                p_text = f"p-value = {float(pt['pvalue']):.4f}"
            lines.append(
                f"  Pre-trend Test: {label} = {float(pt['statistic']):.4f}, "
                f"{p_text}"
            )
            lines.append("")

        # One line per convention that differs from the reference programs
        # (e.g. callaway_santanna's base period), when the estimator says so.
        for note in self.model_info.get("convention_notes") or ():
            lines.append(f"  Note: {note}")

        # Model info footer
        lines.append("-" * 78)
        lines.append(f"  Observations:    {self.n_obs:,}")
        _skip = {
            "event_study",
            "pretrend_test",
            "aggregations",
            "cohort_sizes",
            "influence_funcs_matrix",
            "conventional",
            "robust",
        }
        # Internal solver telemetry: kept in ``model_info`` for auditing
        # (non-uniqueness disclosures, restart diagnostics) but not worth
        # a dozen footer lines in a printed summary. The headline
        # non-uniqueness flag stays visible.
        _telemetry_prefixes = ("solver_",)
        _telemetry_keys = {
            "n_starts",
            "v_method",
            "converged",
            "weight_hhi",
            "crit_val_uniform",
            "cct_delegation",
            "reference_backend",
        }
        # Friendly labels for keys whose title-cased form is cryptic
        # ("Ml G", "Dml Model", …); private "_"-prefixed keys are
        # internal state and stay out of the summary.
        _labels = {
            "dml_model": "DML model",
            "ml_g": "ML model for g(X) — outcome",
            "ml_m": "ML model for m(X) — treatment",
            "ml_l": "ML model for l(X) — reduced form",
            "ml_r": "ML model for r(X) — instrument",
            "pscore": "Propensity score",
        }
        n_telemetry = 0
        for key, val in self.model_info.items():
            if key in _skip or isinstance(
                val, (pd.DataFrame, np.ndarray, dict, list, tuple, pd.Series)
            ):
                # Vector-valued entries (donor weights, time weights,
                # observed/synthetic paths) belong in ``model_info`` for
                # programmatic access, not printed row-by-row in the
                # footer — a single SDID summary was dumping three whole
                # Series and ran to 110 lines. Show shape instead.
                if isinstance(val, pd.Series) and key not in _skip:
                    label = _labels.get(key, key.replace("_", " ").title())
                    lines.append(
                        f"  {label}:    <{len(val)} values; "
                        f'see .model_info["{key}"]>'
                    )
                continue
            if key.startswith("_") or val is None:
                continue
            if key.startswith(_telemetry_prefixes) or key in _telemetry_keys:
                n_telemetry += 1
                continue
            label = _labels.get(key, key.replace("_", " ").title())
            if isinstance(val, (float, np.floating)) and not isinstance(val, bool):
                val = f"{float(val):.6g}"
            lines.append(f"  {label}:    {val}")
        if n_telemetry:
            lines.append(
                f"  ({n_telemetry} solver/diagnostic entries hidden; "
                "see .model_info)"
            )
        lines.append("=" * 78)
        lines.append("  * p<0.1, ** p<0.05, *** p<0.01")

        from ._report import summary_block

        lines = list(lines) + summary_block(self)
        return SummaryText("\n".join(lines))

    # ------------------------------------------------------------------
    # Broom-style tidy interface (CausalResult)
    # ------------------------------------------------------------------

    def _fit_alpha(self) -> float:
        """Significance level the stored interval ``ci`` was built at."""
        return (
            0.05
            if self.alpha is None
            else _validate_probability(self.alpha, name="alpha")
        )

    def _inference_or_nan(self) -> Tuple[Any, Any, Any, Any]:
        """``(se, pvalue, ci_lo, ci_hi)`` with NaN for what was not computed.

        An estimator that ran no inference (``sp.fect`` without ``vce``)
        stores ``None``; the displays and tables need a missing number.
        """
        nan = float("nan")
        lo, hi = (nan, nan) if self.ci is None else (self.ci[0], self.ci[1])
        se, p, lo, hi = (
            nan if v is None else v for v in (self.se, self.pvalue, lo, hi)
        )
        return se, p, lo, hi

    def _ci_is_symmetric(self, alpha: float) -> bool:
        """Whether the stored ``ci`` is ``estimate -/+ crit * se`` at ``alpha``."""
        try:
            est, se = float(self.estimate), float(self.se)
            lo, hi = float(self.ci[0]), float(self.ci[1])
        except (TypeError, ValueError, IndexError):
            return False
        if not (np.isfinite([est, se, lo, hi]).all() and se > 0):
            return False
        half = self._interval_crit(alpha) * se
        return bool(
            abs(lo - (est - half)) <= 1e-6 * half
            and abs(hi - (est + half)) <= 1e-6 * half
        )

    def _reference_df(self) -> float:
        """Degrees of freedom behind the reported p-value and interval.

        ``inf`` is the normal. Read off the fit's own ``pvalue`` and ``ci``
        when they determine it, else the recorded
        ``model_info['conventions']['crit_df']`` or ``model_info['df_resid']``,
        else the normal.
        """
        from ._reference_dist import recorded_dfs, reference_df

        recorded = recorded_dfs(self)
        ci = self.ci
        lo, hi = (
            (ci[0], ci[1])
            if isinstance(ci, (tuple, list, np.ndarray)) and len(ci) == 2
            else (None, None)
        )
        df = reference_df(
            self.estimate, self.se, self.pvalue, lo, hi, self._fit_alpha(), recorded
        )
        if df is not None:
            return df
        conventions = self.model_info.get("conventions")
        if isinstance(conventions, dict) and "crit_dist" in conventions:
            if conventions.get("crit_dist") == "normal":
                return float("inf")
            crit_df = conventions.get("crit_df")
            if crit_df is not None:
                return float(crit_df)
        df_resid = self.model_info.get("df_resid", None)
        try:
            if df_resid is not None and np.isfinite(df_resid) and df_resid > 0:
                return float(df_resid)
        except TypeError:
            pass
        return float("inf")

    def _log_scale(self) -> Optional[Tuple[float, float]]:
        """``(se_log, df)`` when the headline is a ratio whose p-value and
        interval are built on the log scale, else ``None``."""
        from ._reference_dist import log_scale_fit

        ci = self.ci
        if not (isinstance(ci, (tuple, list, np.ndarray)) and len(ci) == 2):
            return None
        return log_scale_fit(
            self.estimate, self.se, self.pvalue, ci[0], ci[1], self._fit_alpha()
        )

    def _headline_statistic(self) -> float:
        """``estimate / se``, on the log scale for a ratio tested there."""
        on_log = self._log_scale()
        if on_log is not None:
            return float(np.log(self.estimate) / on_log[0])
        se = self._inference_or_nan()[0]
        return self.estimate / se if se > 0 else float("nan")

    def _headline_interval(self, alpha: float) -> Tuple[float, float]:
        """Pointwise interval of the headline at a level other than the
        fit-time one, on the scale the fit-time interval was built on."""
        from ._reference_dist import log_scale_interval

        on_log = self._log_scale()
        if on_log is not None:
            return log_scale_interval(float(self.estimate), *on_log, alpha)
        half = self._interval_crit(alpha) * self._inference_or_nan()[0]
        return self.estimate - half, self.estimate + half

    def _warn_other_interval(self, alpha: float) -> None:
        """Say that the interval at ``alpha`` is not the kind ``ci`` is."""
        ci = self.ci
        stored = isinstance(ci, (tuple, list, np.ndarray)) and len(ci) == 2
        se, _, lo, hi = self._inference_or_nan()
        # An infinite limit is an interval of another kind; only NaN is none.
        if not stored or np.isnan(np.asarray([lo, hi], dtype=float)).any():
            return
        fit_alpha = self._fit_alpha()
        if not np.isfinite(se):  # nothing to build another interval from
            from .._result_tidy import check_stored_level

            hint = "Refit with alpha={:.6g}."
            if "e_alpha" in self.model_info:  # scpi adds two bounds
                hint = "Refit with u_alpha= and e_alpha= that add up to {:.6g}."
            check_stored_level(1 - alpha, 1 - fit_alpha, hint)
            return
        if self._log_scale() is None and not self._ci_is_symmetric(fit_alpha):
            from .._result_tidy import check_stored_level, warn_wald_instead

            if {"lower_bound", "upper_bound"} <= set(self.model_info):
                # ``estimate`` is the middle of the identified set
                check_stored_level(1 - alpha, 1 - fit_alpha)
            warn_wald_instead(alpha, fit_alpha)

    def _interval_crit(self, alpha: float) -> float:
        """Critical value of a ``1 - alpha`` pointwise interval of this fit."""
        from ._reference_dist import critical_value

        return critical_value(alpha, self._reference_df())

    @boundary_method
    def tidy(self, conf_level: Optional[float] = None) -> pd.DataFrame:
        """Long-format coefficient table, broom-compatible.

        Primary row is the overall estimand (ATT / ATE / LATE).  If the
        result carries ``detail`` with group-time ATTs (CS/SA) or event
        study coefficients, those rows are appended with a ``type``
        column distinguishing ``'main'``, ``'group_time'``, or
        ``'event_study'``.

        Parameters
        ----------
        conf_level : float, optional
            Interval level; defaults to the fit-time level, at which the
            stored intervals are reported as they are. At any other level
            every row is the pointwise ``estimate -/+ crit * se``, with
            ``crit`` from the distribution the row's own p-value and
            interval use, t or normal (uniform bands and bootstrap
            intervals exist only at the fit-time level; a warning says
            when the headline is one, and bounds are refused).

        Columns
        -------
        term, estimate, std_error, statistic, p_value,
        conf_low, conf_high, type

        Examples
        --------
        >>> import statspai as sp
        >>> df = sp.dgp_did(n_units=60, n_periods=6, staggered=True, seed=1)
        >>> df["g"] = df["first_treat"].fillna(0).astype(int)
        >>> r = sp.callaway_santanna(df, y="y", g="g", t="time", i="unit")
        >>> sorted(r.tidy()["type"].unique())  # overall, event-time, group-time
        ['event_study', 'group_time', 'main']
        >>> len(r.tidy().query("type == 'main'"))
        1
        """
        # Main row
        fit_alpha = self._fit_alpha()
        if conf_level is not None:
            conf_level = _validate_probability(conf_level, name="conf_level")
            alpha = 1 - conf_level
        else:
            alpha = fit_alpha
        # At a level other than the fit-time one every row is recomputed as
        # the pointwise interval ``estimate -/+ crit * se``; the stored
        # bounds (which may be uniform bands or bootstrap intervals) belong
        # to the fit-time level only. Until 2026-10 only the headline row
        # was recomputed and the event-study / group-time rows kept their
        # 95% bounds under the requested label.
        rescale = abs(alpha - fit_alpha) > 1e-9
        crit = self._interval_crit(alpha)
        se_main, p_main, lo, hi = self._inference_or_nan()
        if rescale:
            lo, hi = self._headline_interval(alpha)
            self._warn_other_interval(alpha)

        from ._reference_dist import critical_value, reference_df, two_sided_p

        headline_df = self._reference_df()

        def _bounds(r: "pd.Series", est: Any, se: Any) -> Tuple[Any, Any]:
            """Interval of one table row at the requested level."""
            row_df = reference_df(
                est,
                se,
                r.get("pvalue"),
                r.get("ci_lower"),
                r.get("ci_upper"),
                fit_alpha,
                (headline_df,),
            )
            row_crit = crit if row_df is None else critical_value(alpha, row_df)
            fallback = (
                (est - row_crit * se, est + row_crit * se)
                if pd.notna(est) and pd.notna(se)
                else (np.nan, np.nan)
            )
            if rescale:
                return fallback
            return (r.get("ci_lower", fallback[0]), r.get("ci_upper", fallback[1]))

        main_row = {
            "term": self.estimand,
            "estimate": self.estimate,
            "std_error": se_main,
            "statistic": self._headline_statistic(),
            "p_value": p_main,
            "conf_low": lo,
            "conf_high": hi,
            "type": "main",
        }
        rows = [main_row]

        # Event study coefficients
        es = self.model_info.get("event_study")
        es_cols = _event_study_columns(es)
        frame = cast(pd.DataFrame, es)
        if es_cols is not None and len(frame) > 0:
            time_col, est_col = es_cols
            # etwfe publishes cohort x relative-time cells; name the cohort
            # so every term is unique.
            by_cohort = "cohort" in frame.columns
            for _, r in frame.iterrows():
                e = r.get(time_col)
                att = r.get(est_col)
                se = r.get("se")
                pv = r.get("pvalue", np.nan)
                if pd.isna(pv) and pd.notna(att) and pd.notna(se) and se > 0:
                    pv = two_sided_p(float(att / se), headline_df)
                lo_r, hi_r = _bounds(r, att, se)
                term = f"event_{int(e):+d}" if pd.notna(e) else "event"
                if by_cohort and pd.notna(r.get("cohort")):
                    term += f"_cohort_{_label_value(r.get('cohort'))}"
                rows.append(
                    {
                        "term": term,
                        "estimate": att,
                        "std_error": se,
                        "statistic": att / se if pd.notna(se) and se > 0 else np.nan,
                        "p_value": pv,
                        "conf_low": lo_r,
                        "conf_high": hi_r,
                        "type": "event_study",
                    }
                )

        # Per-cell ATTs from ``detail``. The label is built from whichever
        # index columns the detail frame actually carries: group-time
        # aggregations have group/time, dynamic (event-study) ones have
        # relative_time, calendar ones have time, group ones have group.
        # Hard-coding group/time produced a useless ``att(g=,t=)`` for
        # every row of an event study, discarding the event time.
        detail_cols = list(getattr(self.detail, "columns", []))
        # aggte(type='dynamic') publishes its detail frame as the event study
        # too; its rows are already in the table.
        if self.detail is not None and "att" in detail_cols and self.detail is not es:
            has_group = "group" in detail_cols
            has_time = "time" in detail_cols
            has_rel = "relative_time" in detail_cols
            if has_rel and not (has_group and has_time):
                row_type = "event_study"
            else:
                row_type = "group_time"

            def _label(r: "pd.Series") -> str:
                if has_group and has_time:
                    return f"att(g={r.get('group')},t={r.get('time')})"
                if has_rel:
                    e = r.get("relative_time")
                    return f"event_{int(e):+d}" if pd.notna(e) else "event"
                if has_group:
                    return f"att(g={r.get('group')})"
                if "cohort" in detail_cols:
                    return f"att(g={_label_value(r.get('cohort'))})"
                if has_time:
                    return f"att(t={r.get('time')})"
                return "att"

            for _, r in self.detail.iterrows():
                low, high = _bounds(r, r.get("att"), r.get("se"))
                if not rescale and not {"ci_lower", "ci_upper"} <= set(detail_cols):
                    low, high = r.get("ci_lower", np.nan), r.get("ci_upper", np.nan)
                rows.append(
                    {
                        "term": _label(r),
                        "estimate": r.get("att"),
                        "std_error": r.get("se"),
                        "statistic": (
                            r.get("att") / r.get("se")
                            if pd.notna(r.get("se")) and r.get("se", 0) > 0
                            else np.nan
                        ),
                        "p_value": r.get("pvalue", np.nan),
                        "conf_low": low,
                        "conf_high": high,
                        "type": row_type,
                    }
                )

        return pd.DataFrame(rows)

    @boundary_method
    def glance(self) -> pd.DataFrame:
        """1-row model-level summary, broom-compatible.

        Columns
        -------
        method, estimand, estimate, std_error, p_value, nobs,
        conf_low, conf_high, alpha, n_groups (if applicable),
        n_periods (if applicable), pretrend_pvalue (if applicable).
        """
        se, pvalue, ci_lo, ci_hi = self._inference_or_nan()
        g: Dict[str, Any] = {
            "method": self.method,
            "estimand": self.estimand,
            "estimate": self.estimate,
            "std_error": se,
            "p_value": pvalue,
            "conf_low": ci_lo,
            "conf_high": ci_hi,
            "nobs": int(self.n_obs) if pd.notna(self.n_obs) else np.nan,
            "alpha": self.alpha,
        }
        # Method-specific extras
        if "n_groups" in self.model_info:
            g["n_groups"] = int(self.model_info["n_groups"])
        if "n_periods" in self.model_info:
            g["n_periods"] = int(self.model_info["n_periods"])
        pt = self.model_info.get("pretrend_test")
        if isinstance(pt, dict) and "pvalue" in pt:
            g["pretrend_pvalue"] = float(pt["pvalue"])
        # SC-specific
        if "pre_treatment_rmse" in self.model_info:
            g["pre_treatment_rmse"] = float(self.model_info["pre_treatment_rmse"])
        # RD-specific
        if "bandwidth_h" in self.model_info:
            try:
                g["bandwidth"] = float(self.model_info["bandwidth_h"])
            except (TypeError, ValueError):
                pass
        return pd.DataFrame([g])

    # ------------------------------------------------------------------
    # Plotting
    # ------------------------------------------------------------------

    def event_study_plot(
        self,
        ax: Any = None,
        title: Optional[str] = None,
        color: str = "#2C3E50",
        ci_alpha: float = 0.15,
        figsize: tuple[float, float] = (10, 6),
        **kwargs: Any,
    ) -> Any:
        """
        Plot event study coefficients with confidence intervals.

        Parameters
        ----------
        ax : matplotlib.axes.Axes, optional
        title : str, optional
        color : str
        ci_alpha : float
        figsize : tuple

        Returns
        -------
        (fig, ax)
        """
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            raise ImportError(
                "matplotlib required for plotting. " "Install: pip install matplotlib"
            )

        if "event_study" not in self.model_info:
            raise ValueError("No event study estimates. Use a staggered DID method.")

        es = _event_study_with_ci(self.model_info["event_study"], self.alpha or 0.05)

        if ax is None:
            fig, ax = plt.subplots(figsize=figsize)
        else:
            fig = ax.get_figure()

        e = es["relative_time"].values
        att = es["att"].values
        lo = es["ci_lower"].values
        hi = es["ci_upper"].values

        ax.fill_between(e, lo, hi, alpha=ci_alpha, color=color)
        ax.scatter(e, att, color=color, s=40, zorder=5)
        ax.plot(e, att, color=color, linewidth=1, alpha=0.7, zorder=4)
        ax.errorbar(
            e,
            att,
            yerr=[att - lo, hi - att],
            fmt="none",
            color=color,
            capsize=3,
            linewidth=1,
            zorder=3,
        )

        ax.axhline(y=0, color="gray", linestyle="--", linewidth=0.8)
        ax.axvline(
            x=-0.5,
            color="#E74C3C",
            linestyle=":",
            linewidth=1,
            alpha=0.5,
            label="Treatment onset",
        )

        ax.set_xlabel("Periods Relative to Treatment", fontsize=11)
        ax.set_ylabel("Estimated Effect", fontsize=11)
        ax.set_title(title or f"Event Study: {self.method}", fontsize=13)
        ax.tick_params(labelsize=10)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(fontsize=9, frameon=False)
        fig.tight_layout()
        return fig, ax

    def plot(self, type: str = "auto", **kwargs: Any) -> Any:
        """
        Generate appropriate visualisation based on model type.

        Parameters
        ----------
        type : str
            'auto' (recommended), 'event_study', 'coefplot',
            'trajectory', 'gap', 'both' (alias 'synth'), 'weights',
            'placebo', 'placebo_gap', 'placebo_dist', 'conformal',
            'staggered', 'factors', 'loadings', 'compare', 'balance',
            'density' (``sp.rddensity``), 'original', 'pointwise',
            'cumulative', 'all', and for neural estimators 'cate', 'ite',
            'effects', 'propensity', 'overlap', 'loss'. Any other value
            raises ``MethodIncompatibility`` (it used to draw a coefplot).

        Returns
        -------
        (fig, ax) or (fig, axes)

        Notes
        -----
        In 'auto' mode, the plot type is selected by method:

        - DID/event study → event study plot
        - Synthetic Control (all variants) → trajectory + gap (both)
        - Conformal SCM → conformal period-level CI plot
        - Staggered SCM → cohort-level ATT comparison
        - Causal Impact → 3-panel (original + pointwise + cumulative)
        - Matching → Love plot (covariate balance)
        - Neural causal estimators → CATE distribution
        - RD → coefplot (use ``rdplot()`` for binned scatter)
        - ``sp.rddensity`` → the two boundary densities with their
          intervals (use ``sp.rdplotdensity(data, x)`` for the curves)
        - Other → coefplot
        """
        method_lower = self.method.lower()
        if type == "synth":
            type = "both"
        _impact_types = {"original", "pointwise", "cumulative", "all"}
        _neural_types = {"cate", "ite", "effects", "propensity", "overlap", "loss"}

        # All synth-related plot types handled by unified synthplot
        _synth_types = {
            "trajectory",
            "gap",
            "both",
            "weights",
            "placebo",
            "placebo_gap",
            "placebo_dist",
            "conformal",
            "staggered",
            "factors",
            "loadings",
            "compare",
        }

        _valid = (
            {"auto", "event_study", "coefplot", "balance", "density"}
            | _synth_types
            | _impact_types
            | _neural_types
        )
        if type not in _valid:
            raise MethodIncompatibility(
                f"plot(type={type!r}) is not a plot this result can draw.",
                recovery_hint=(
                    "Use type='auto' or one of: " + ", ".join(sorted(_valid)) + "."
                ),
                diagnostics={"type": type},
            )
        if type == "density" or (type == "auto" and self._is_density_test()):
            return self._density_test_plot(**kwargs)

        if type == "auto":
            # Event study (DID)
            if "event_study" in self.model_info:
                return self.event_study_plot(**kwargs)

            # Synthetic Control — detect ALL variants
            if self._is_synth_result():
                from ..synth.plots import synthplot

                # Pick best auto type based on variant
                if "period_results" in self.model_info:
                    return synthplot(self, type="conformal", **kwargs)
                if "cohort_effects" in self.model_info:
                    return synthplot(self, type="staggered", **kwargs)
                return synthplot(self, type="both", **kwargs)

            # Causal Impact
            if (
                "causal impact" in method_lower
                or "intervention_time" in self.model_info
            ):
                from ..causal_impact.impact import impactplot

                return impactplot(self, type="all", **kwargs)

            # Matching (has balance/SMD table)
            if self.detail is not None and "smd" in getattr(self.detail, "columns", []):
                from ..matching.match import balanceplot

                return balanceplot(self, **kwargs)

            if self.model_info.get("neural_causal"):
                from ..neural_causal.plots import neural_causal_plot

                return neural_causal_plot(self, type="cate", **kwargs)

            return self._coefplot(**kwargs)

        # Explicit type overrides
        if type == "event_study":
            return self.event_study_plot(**kwargs)
        if type in _synth_types:
            from ..synth.plots import synthplot

            return synthplot(self, type=type, **kwargs)
        if type in _impact_types:
            from ..causal_impact.impact import impactplot

            return impactplot(self, type=type, **kwargs)
        if type == "balance":
            from ..matching.match import balanceplot

            return balanceplot(self, **kwargs)
        if type in _neural_types:
            from ..neural_causal.plots import neural_causal_plot

            return neural_causal_plot(self, type=type, **kwargs)
        return self._coefplot(**kwargs)

    def _is_density_test(self) -> bool:
        mi = self.model_info
        return all(
            k in mi for k in ("density_left", "density_right", "se_left", "se_right")
        )

    def _density_test_plot(
        self,
        ax: Any = None,
        figsize: tuple[float, float] = (6, 5),
        **kwargs: Any,
    ) -> Any:
        """Boundary densities of a manipulation test, each with its interval.

        The headline of ``sp.rddensity`` is a T statistic with no SE or
        interval of its own (before 1.43.1 its ``ci`` was on the density-
        difference scale, and the generic coefplot drew an error bar from a
        point outside its own interval). Plot the two boundary densities.
        """
        if not self._is_density_test():
            raise MethodIncompatibility(
                "plot(type='density') needs a density-test result " "(sp.rddensity).",
                recovery_hint="Use type='auto' for this result.",
            )
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            raise ImportError("matplotlib required for plotting")

        mi = self.model_info
        crit = float(_scipy_stats().norm.ppf(1 - self.alpha / 2))
        if ax is None:
            fig, ax = plt.subplots(figsize=figsize)
        else:
            fig = ax.get_figure()
        for pos, side in ((-0.5, "left"), (0.5, "right")):
            f = float(mi[f"density_{side}"])
            se = float(mi[f"se_{side}"])
            ax.errorbar(
                pos,
                f,
                yerr=crit * se if np.isfinite(se) and se >= 0 else None,
                fmt="o",
                color="#2C3E50",
                capsize=5,
                markersize=8,
            )
        ax.set_xlim(-1.2, 1.2)
        ax.set_xticks([-0.5, 0.5])
        ax.set_xticklabels(["below cutoff", "above cutoff"])
        ax.set_ylabel("Density at the cutoff")
        ax.set_title(f"{self.method}: T = {self.estimate:.3f}, p = {self.pvalue:.3f}")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        fig.tight_layout()
        return fig, ax

    def _is_synth_result(self) -> bool:
        """Check if this result is from any synthetic control variant."""
        mi = self.model_info
        # Direct markers from various synth variants
        synth_keys = {
            "gap_table",  # classic, demeaned, robust
            "Y_obs",  # sdid
            "trajectory",  # gsynth
            "factors_pre",  # gsynth
            "cohort_effects",  # staggered
            "period_results",  # conformal
        }
        if synth_keys & set(mi.keys()):
            return True
        # Augmented SCM
        if mi.get("model_type", "").startswith("Synthetic"):
            return True
        # Method name check
        m = self.method.lower()
        return any(
            kw in m
            for kw in (
                "synthetic",
                "synth",
                "sdid",
                "gsynth",
                "staggered",
                "conformal",
                "augmented",
                "ascm",
                "demeaned",
                "de-meaned",
                "de-trended",
                "unconstrained",
                "factor",
            )
        )

    def _coefplot(
        self,
        ax: Any = None,
        figsize: tuple[float, float] = (8, 5),
        **kwargs: Any,
    ) -> Any:
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            raise ImportError("matplotlib required for plotting")

        if ax is None:
            fig, ax = plt.subplots(figsize=figsize)
        else:
            fig = ax.get_figure()

        lo, hi = (float(v) for v in self._inference_or_nan()[2:])
        est = float(self.estimate)
        if np.isfinite(lo) and np.isfinite(hi) and lo <= est <= hi:
            ax.errorbar(
                0,
                est,
                yerr=[[est - lo], [hi - est]],
                fmt="o",
                color="#2C3E50",
                capsize=5,
                markersize=8,
            )
        else:
            # An interval that does not contain the estimate (a different
            # scale, or a set-valued CI) cannot be drawn as an error bar.
            ax.plot([0], [est], "o", color="#2C3E50", markersize=8)
            if np.isfinite(lo) and np.isfinite(hi):
                ax.vlines(0, lo, hi, color="#2C3E50")
        ax.axhline(y=0, color="gray", linestyle="--", linewidth=0.8)
        ax.set_xlim(-1, 1)
        ax.set_xticks([0])
        ax.set_xticklabels([self.estimand])
        ax.set_ylabel("Estimated Effect")
        ax.set_title(f"{self.method}: {self.estimand}")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        fig.tight_layout()
        return fig, ax

    # ------------------------------------------------------------------
    # Export
    # ------------------------------------------------------------------

    def to_markdown(
        self,
        path: Optional[str] = None,
        digits: Optional[int] = None,
        fmt: Union[str, int, None] = None,
    ) -> str:
        """Render the causal result as Markdown.

        Neural causal results delegate to the richer neural exporter,
        which includes unit-level effects and training diagnostics.
        Other causal results render the broom-style tidy table plus
        scalar diagnostics.
        """
        if self.model_info.get("neural_causal"):
            from ..neural_causal.exports import neural_causal_to_markdown

            return neural_causal_to_markdown(self, path=path, digits=digits)

        fmt = _resolve_digits(fmt, digits, default=_AUTO)
        tidy = _format_frame(self.tidy(), fmt)
        glance = _format_frame(self.glance(), fmt)
        parts = [
            f"# {self.method}",
            "",
            "## Estimates",
            tidy.to_markdown(index=False, disable_numparse=True),
            "",
            "## Summary",
            glance.to_markdown(index=False, disable_numparse=True),
        ]
        if self.detail is not None and len(self.detail) > 0:
            parts.extend(
                [
                    "",
                    "## Detail",
                    _format_frame(self.detail, fmt).to_markdown(
                        index=False, disable_numparse=True
                    ),
                ]
            )
        text = "\n".join(parts) + "\n"
        if path is not None:
            from pathlib import Path

            Path(path).write_text(text, encoding="utf-8")
        return text

    def to_html(
        self,
        path: Optional[str] = None,
        digits: Optional[int] = None,
        fmt: Union[str, int, None] = None,
    ) -> str:
        """Render the causal result as an HTML report."""
        if self.model_info.get("neural_causal"):
            from ..neural_causal.exports import neural_causal_to_html

            return neural_causal_to_html(self, path=path, digits=digits)

        fmt = _resolve_digits(fmt, digits, default=_AUTO)
        tidy = _format_frame(self.tidy(), fmt)
        glance = _format_frame(self.glance(), fmt)
        blocks = [
            "<html><body>",
            f"<h1>{_html_escape(self.method)}</h1>",
            "<h2>Estimates</h2>",
            tidy.to_html(index=False),
            "<h2>Summary</h2>",
            glance.to_html(index=False),
        ]
        if self.detail is not None and len(self.detail) > 0:
            blocks.extend(
                [
                    "<h2>Detail</h2>",
                    _format_frame(self.detail, fmt).to_html(index=False),
                ]
            )
        blocks.append("</body></html>")
        html = "\n".join(blocks)
        if path is not None:
            from pathlib import Path

            Path(path).write_text(html, encoding="utf-8")
        return html

    @checks_export_path("excel")
    def to_excel(self, path: str, digits: int = 6) -> str:
        """Write the result to ``.xlsx``.

        Unlike the presentation exports, this keeps **numeric** cells rounded
        to *digits* places rather than display strings: a spreadsheet is a
        data-interchange target that gets sorted, charted and recomputed, so
        six decimals of headroom beats a pretty ``1,556``.
        """
        """Write a multi-sheet Excel workbook for the causal result."""
        if self.model_info.get("neural_causal"):
            from ..neural_causal.exports import neural_causal_to_excel

            return neural_causal_to_excel(self, path, digits=digits)

        with pd.ExcelWriter(path) as writer:
            self.tidy().round(digits).to_excel(
                writer, sheet_name="Estimates", index=False
            )
            self.glance().round(digits).to_excel(
                writer, sheet_name="Summary", index=False
            )
            if self.detail is not None and len(self.detail) > 0:
                self.detail.round(digits).to_excel(
                    writer, sheet_name="Detail", index=False
                )
            diagnostics = _filter_jsonable_scalars(self.model_info)
            if diagnostics:
                pd.DataFrame([diagnostics]).to_excel(
                    writer, sheet_name="Diagnostics", index=False
                )
        return path

    @checks_export_path("word")
    def to_word(
        self,
        path: str,
        digits: Optional[int] = None,
        fmt: Union[str, int, None] = None,
        caption: Optional[str] = None,
    ) -> str:
        """Write a Word (``.docx``) report for the causal result.

        Produces a publication-style three-block document:

        1. Title (``caption`` or ``"<method> Results"``).
        2. Estimates table (variables × coefficient/SE/t/p/CI), formatted
           with stars (``* p<0.1, ** p<0.05, *** p<0.01``) and Times New
           Roman 9-10pt typography matching :file:`output/_aer_style.py`.
        3. Detail table (group/time/ATT or estimator-specific) if
           ``self.detail`` is non-empty.
        4. Trailing notes paragraph: ``"Standard errors in parentheses.
           Observations: N. Method: <method>."``.

        ``digits`` / ``fmt`` follow :meth:`to_latex`: the default is the
        journal-adaptive ``"auto"`` precision every other export uses.

        Requires ``python-docx``.
        """
        try:
            from docx import Document
            from docx.enum.table import WD_TABLE_ALIGNMENT
            from docx.enum.text import WD_ALIGN_PARAGRAPH
            from docx.shared import Pt
        except ImportError as e:  # pragma: no cover
            raise ImportError(
                "python-docx required for to_word(). "
                "Install: pip install python-docx"
            ) from e
        from ..output._aer_style import (
            add_word_notes_paragraph,
            apply_word_booktab_rules,
            style_word_table_typography,
        )

        # ``digits=None`` (the default) used to reach ``DataFrame.round(None)``
        # and crash; resolve it the way to_latex / to_markdown do.
        fmt = _resolve_digits(fmt, digits, default=_AUTO)

        doc = Document()
        title = caption or f"{self.method} — {self.estimand} Estimates"
        p = doc.add_paragraph()
        run = p.add_run(title)
        run.bold = True
        run.font.size = Pt(12)
        run.font.name = "Times New Roman"
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER

        def _write_df_to_table(df: pd.DataFrame) -> None:
            n_rows = len(df) + 1
            n_cols = len(df.columns) + 1
            table = doc.add_table(rows=n_rows, cols=n_cols)
            table.alignment = WD_TABLE_ALIGNMENT.CENTER
            table.autofit = True
            table.rows[0].cells[0].text = ""
            for j, col in enumerate(df.columns, 1):
                table.rows[0].cells[j].text = str(col)
            for i, (idx, row) in enumerate(df.iterrows()):
                table.rows[i + 1].cells[0].text = str(idx)
                for j, val in enumerate(row, 1):
                    if isinstance(val, (float, np.floating)) and not np.isfinite(val):
                        cell_text = ""
                    elif not isinstance(val, str) and pd.isna(val):
                        cell_text = ""
                    else:
                        cell_text = str(val)
                    table.rows[i + 1].cells[j].text = cell_text
            style_word_table_typography(
                table,
                header_rows=(0,),
                header_pt=10,
                body_pt=9,
                align_first_col="left",
                align_data_cols="center",
            )
            apply_word_booktab_rules(table, header_top_idx=0, header_bot_idx=0)

        # Estimates block — always present
        raw_tidy = self.tidy()
        tidy = _format_frame(raw_tidy, fmt)
        if "term" in raw_tidy.columns or "estimand" in raw_tidy.columns:
            tidy = tidy.set_index(tidy.columns[0])
        _write_df_to_table(tidy)

        # Detail block — group/time ATTs, etc.
        if self.detail is not None and len(self.detail) > 0:
            doc.add_paragraph().add_run("Detail").bold = True
            detail_view = self.detail
            if not detail_view.index.is_unique or detail_view.index.equals(
                pd.RangeIndex(len(detail_view))
            ):
                detail_view = detail_view.reset_index(drop=True)
            _write_df_to_table(_format_frame(detail_view, fmt))

        notes = (
            "Standard errors in parentheses. "
            "* p<0.1, ** p<0.05, *** p<0.01. "
            f"Observations: {self.n_obs:,}. Method: {self.method}."
        )
        add_word_notes_paragraph(doc, notes)
        doc.save(path)
        return path

    @checks_export_path("latex")
    def to_latex(
        self,
        path: Optional[str] = None,
        *,
        caption: Optional[str] = None,
        label: Optional[str] = None,
        digits: Optional[int] = None,
        fmt: Union[str, int, None] = None,
        booktabs: bool = False,
    ) -> str:
        """Generate a LaTeX table of the results.

        Parameters
        ----------
        path : str, optional
            If given, the LaTeX source is also written to this file
            (UTF-8). The string is always returned.
        caption : str, optional
            ``\\caption{...}`` text.
        label : str, optional
            ``\\label{...}`` cross-reference id.
        digits : int, optional
            Decimal places, e.g. ``digits=3``. Shorthand for
            ``fmt="%.3f"``; passing both raises.
        fmt : str or int, optional
            Numeric format, defaulting to ``"auto"`` — the same
            journal-adaptive precision :meth:`to_markdown`, :meth:`to_html`
            and ``sp.regtable`` use, so a result exports at one precision
            whichever surface it leaves by. Accepts ``"%.3f"`` (printf),
            ``3`` (decimals), ``"r3"`` / ``"s3"`` (fixest spellings).

        booktabs : bool, default False
            ``\\toprule`` / ``\\midrule`` / ``\\bottomrule`` instead of the
            default plain ``\\hline`` rules (requires
            ``\\usepackage{booktabs}``).

        Notes
        -----
        The table body is wrapped in a ``threeparttable`` environment so the
        ``tablenotes`` block below the tabular is valid LaTeX; the rendered
        source therefore requires ``\\usepackage{threeparttable}`` (and,
        by default, not ``booktabs`` — plain ``\\hline`` rules are used).
        """
        # A caller-supplied caption passes through verbatim — it may hold
        # deliberate LaTeX ($\beta$, \citet{...}). Only the auto-generated
        # fallback is escaped, since ``self.method`` is estimator metadata
        # that can carry an underscore.
        caption = caption or f"{_latex_escape(self.method)} Results"
        label = label or "tab:causal_result"
        fmt = _resolve_digits(fmt, digits, default=_AUTO)

        lines = [
            "\\begin{table}[htbp]",
            "\\centering",
            "\\begin{threeparttable}",
            f"\\caption{{{caption}}}",
            f"\\label{{{label}}}",
        ]

        if self.detail is not None and len(self.detail) > 0:
            # Detect table format: causal (group/time/att) vs regression
            # (variable/coefficient)
            if "att" in self.detail.columns:
                cols = [
                    c
                    for c in ["group", "time", "att", "se", "pvalue"]
                    if c in self.detail.columns
                ]
                star_col = "att"
            elif "method" in self.detail.columns and "estimate" in self.detail.columns:
                cols = [
                    c
                    for c in ["method", "estimate", "se", "pvalue"]
                    if c in self.detail.columns
                ]
                star_col = "estimate"
            elif "coefficient" in self.detail.columns:
                cols = [
                    c
                    for c in ["variable", "coefficient", "se", "pvalue"]
                    if c in self.detail.columns
                ]
                star_col = "coefficient"
            else:
                cols = list(self.detail.columns)
                star_col = None

            n_cols = len(cols)
            spec = "l" + "c" * (n_cols - 1)
            lines.append(f"\\begin{{tabular}}{{{spec}}}")
            lines.append("\\hline\\hline")
            hdr = {
                "group": "Group",
                "time": "Time",
                "att": "ATT",
                "se": "Std.\\ Error",
                "pvalue": "P-value",
                "variable": "Variable",
                "coefficient": "Coefficient",
                "tstat": "t-stat",
            }
            # ``hdr`` values are hand-written LaTeX ("Std.\\ Error"); anything
            # falling through to the raw column name is user data and must be
            # escaped, or a column called ``mean_treated`` fails to compile.
            lines.append(
                " & ".join(hdr[c] if c in hdr else _latex_escape(c) for c in cols)
                + " \\\\"
            )
            lines.append("\\hline")
            # Render through the shared formatter so the LaTeX table agrees
            # with to_markdown()/to_html() cell for cell: one precision per
            # estimate/SE row, p-values floored at <0.001, counts as ints.
            rendered = _format_frame(self.detail[cols], fmt)
            pvals = (
                list(self.detail["pvalue"])
                if "pvalue" in self.detail.columns
                else [np.nan] * len(self.detail)
            )
            for i in range(len(rendered)):
                vals = []
                for c in cols:
                    cell = _latex_escape(rendered[c].iloc[i])
                    if c == star_col:
                        cell += self._stars(pvals[i])
                    vals.append(cell)
                lines.append(" & ".join(vals) + " \\\\")
        else:
            lines.append("\\begin{tabular}{lc}")
            lines.append("\\hline\\hline")
            point, se = _format_pair(self.estimate, self.se, fmt=fmt)
            lines.append(
                f"{_latex_escape(self.estimand)} & "
                f"{point}{self._stars(self.pvalue)} \\\\"
            )
            lines.append(f"& ({se}) \\\\")

        lines += [
            "\\hline",
            f"Observations & {self.n_obs:,} \\\\",
            "\\hline\\hline",
            "\\end{tabular}",
            "\\begin{tablenotes}",
            "\\footnotesize",
            "\\item Standard errors in parentheses.",
            "\\item * p\\textless{}0.1, ** p\\textless{}0.05, " "*** p\\textless{}0.01",
            "\\end{tablenotes}",
            "\\end{threeparttable}",
            "\\end{table}",
        ]
        latex = "\n".join(lines)
        if booktabs:
            from ..output._format import booktabs_rules

            latex = booktabs_rules(latex)
        if path is not None:
            from pathlib import Path

            Path(path).write_text(latex, encoding="utf-8")
        return latex

    def result_card(self) -> Any:
        """Auditable card: estimand, sample, specification, inference,
        provenance, configuration-level evidence, assumptions, limitations.

        See :func:`statspai.result_card`.
        """
        from ..result_card import result_card as _result_card

        return _result_card(self)

    def cite(self, format: str = "bibtex") -> Any:
        """Return the canonical citation for this estimator.

        Parameters
        ----------
        format : {"bibtex", "apa", "json"}, default ``"bibtex"``
            - ``"bibtex"`` — full ``@article{...}`` / ``@book{...}``
              entry (the form used in :file:`paper.bib`).
            - ``"apa"`` — APA-style prose for inline use:
              ``"Callaway, B., & Sant'Anna, P. H. C. (2021). Title.
              Journal, vol(num), pages."``.
            - ``"json"`` — structured payload with parsed
              ``authors`` / ``year`` / ``title`` / ``journal`` / ...
              for agent consumption.

        Returns
        -------
        str | dict
            ``"bibtex"`` / ``"apa"`` → ``str``; ``"json"`` → ``dict``.

        Notes
        -----
        Citations are zero-hallucination per the project's policy
        (CLAUDE.md §10): every entry comes from the hand-curated
        ``_CITATIONS`` table on the result class, which mirrors
        :file:`paper.bib`. APA / JSON forms are derived by parsing
        that single source — never by generating new bibliographic
        facts.
        """
        key = self._citation_key or self.method.lower().replace(" ", "_")
        bibtex: Optional[str] = None
        if key in self._CITATIONS:
            bibtex = self._CITATIONS[key]
        else:
            for k, v in self._CITATIONS.items():
                if k in key or key in k:
                    bibtex = v
                    break
        if bibtex is None:
            placeholder = f"% No citation registered for method: {self.method}"
            if format == "bibtex":
                return placeholder
            if format == "apa":
                return placeholder
            if format == "json":
                return {
                    "type": None,
                    "key": None,
                    "authors": [],
                    "fields": {},
                    "raw": placeholder,
                    "note": "no citation registered",
                }
            raise ValueError(
                f"format must be 'bibtex', 'apa' or 'json'; " f"got {format!r}"
            )
        from ..smart.citations import render_citation

        return render_citation(bibtex, fmt=format)

    def to_appendix(
        self,
        format: str = "latex",
        *,
        include_assumptions: bool = True,
        include_diagnostics: bool = True,
        include_citation: bool = True,
        include_provenance: bool = True,
    ) -> str:
        """Generate a *Methods and Formulas* appendix for this result.

        Emits the estimand / estimator definitions (verified LaTeX from the
        cited source), identifying assumptions, the inference actually used
        (read off this result), the canonical citation, and a provenance
        trace — a referee-grade methodological disclosure that ties every
        reported number back to a formula, a verified reference, and the
        exact code path.

        Parameters
        ----------
        format : {"latex", "markdown", "text"}, default ``"latex"``
            Output format.
        include_assumptions : bool, default True
            Include the identifying-assumptions list.
        include_diagnostics : bool, default True
            Include the inference block (SE method, clustering, CI, ...).
        include_citation : bool, default True
            Append the APA-style reference from :meth:`cite`.
        include_provenance : bool, default True
            Append a one-line provenance trace (StatsPAI version + estimator
            identity + methods-spec key).

        Returns
        -------
        str
            The assembled appendix. Methods text comes from the curated,
            zero-hallucination table (CLAUDE.md §10); an unregistered method
            degrades to an explicit placeholder rather than an invented
            formula.

        Examples
        --------
        >>> import statspai as sp
        >>> df = sp.dgp_did(n_units=200, n_periods=2, seed=0)
        >>> df["treat"] = df["first_treat"].notna().astype(int)
        >>> df["post"] = (df["time"] >= 1).astype(int)
        >>> result = sp.did(df, y="y", treat="treat", time="post")
        >>> md = result.to_appendix(format="markdown")
        >>> isinstance(md, str) and len(md) > 0
        True
        """
        from ..smart.methods_appendix import methods_appendix

        return methods_appendix(
            self,
            format=format,
            include_assumptions=include_assumptions,
            include_diagnostics=include_diagnostics,
            include_citation=include_citation,
            include_provenance=include_provenance,
        )

    def pretrend_test(
        self,
        window: Optional[Tuple[float, float]] = None,
        type: str = "auto",
        alpha: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Joint pre-trend test of this DID / event-study result.

        With no arguments, returns the test the estimator stored at fit
        time (``model_info['pretrend_test']``) when there is one.
        Otherwise -- a ``window``, a non-default ``type`` or ``alpha``, or
        an estimator that stores no test, such as ``sp.etwfe`` -- it runs
        :func:`sp.pretrends_test` on this result, so ``result.pretrend_test()``
        and ``sp.pretrends_test(result)`` agree.

        Parameters
        ----------
        window : tuple of (lo, hi), optional
            Pre-periods to test, e.g. ``(-5, -2)`` for Stata ``estat event,
            window(-5 5) pretrend``.
        type : ``'auto'``, ``'wald'`` or ``'f'``, default ``'auto'``
            See :func:`sp.pretrends_test`.
        alpha : float, optional
            Significance level; defaults to the fit-time ``alpha``.

        Returns
        -------
        dict
            ``statistic``, ``pvalue``, ``df``, ``type``, ``reject`` and more.

        Examples
        --------
        >>> import statspai as sp
        >>> callable(sp.CausalResult.pretrend_test)
        True
        """
        stored = self.model_info.get("pretrend_test")
        if stored is not None and window is None and type == "auto" and alpha is None:
            return cast(Dict[str, Any], stored)
        if "event_study" not in self.model_info:
            raise ValueError(
                "Pre-trend test not available for this method: the result has "
                "no event-study estimates (model_info['event_study'])."
            )
        from ..did.pretrends import pretrends_test

        return pretrends_test(
            self,
            type=type,
            alpha=(self.alpha or 0.05) if alpha is None else alpha,
            window=window,
        )

    def next_steps(self, print_result: bool = False) -> List[Dict[str, str]]:
        """
        Agent-native workflow guidance: what to do after this causal analysis.

        Returns method-specific recommendations — pre-trend tests for DID,
        McCrary test for RD, balance checks for matching, etc.

        Parameters
        ----------
        print_result : bool, default False
            Also print the formatted recommendations to stdout. Off by
            default so calling ``next_steps()`` from an MCP
            stdio server, a CLI pipe or a batch job never writes a banner
            into the output stream; the return value is identical.

        Returns
        -------
        list of dict
            Each dict has keys: ``action``, ``reason``, ``priority``, ``category``.

        Examples
        --------
        >>> import statspai as sp
        >>> df = sp.dgp_did(n_units=200, n_periods=2, seed=0)
        >>> df["treat"] = df["first_treat"].notna().astype(int)
        >>> df["post"] = (df["time"] >= 1).astype(int)
        >>> result = sp.did(df, y="y", treat="treat", time="post")
        >>> steps = result.next_steps(print_result=False)
        >>> steps[0]["action"].startswith("sp.event_study(data=df")
        True
        """
        from .next_steps import _format_steps, causal_next_steps

        steps = causal_next_steps(self)
        if print_result:
            print(_format_steps(steps))
        return [s.to_dict() for s in steps]

    def _next_steps_html(self) -> str:
        from .next_steps import _steps_repr_html, causal_next_steps

        return _steps_repr_html(causal_next_steps(self))

    def violations(self) -> List[Dict[str, Any]]:
        """
        Agent-native structured list of assumption / diagnostic issues.

        Inspects the diagnostics the estimator already stored on
        ``model_info`` (pre-trend p-value, first-stage F, McCrary,
        rhat / ESS / divergences, overlap, balance, …) and returns
        flagged items as dicts with ``kind`` / ``severity`` / ``test``
        / ``value`` / ``threshold`` / ``message`` / ``recovery_hint``
        / ``alternatives``.

        Returns
        -------
        list of dict
            Empty list if nothing flagged. ``severity`` is one of
            ``"error"`` / ``"warning"`` / ``"info"``.

        Examples
        --------
        >>> import statspai as sp
        >>> df = sp.dgp_did(n_units=200, n_periods=2, seed=0)
        >>> df["treat"] = df["first_treat"].notna().astype(int)
        >>> df["post"] = (df["time"] >= 1).astype(int)
        >>> r = sp.did(df, y="y", treat="treat", time="post")
        >>> [v["test"] for v in r.violations() if v["severity"] == "error"]
        []
        """
        from ._agent_summary import causal_violations

        return causal_violations(self)

    def report(self, data: Optional[pd.DataFrame] = None) -> Optional[Dict[str, Any]]:
        """
        The estimate and interval to report, given this fit's diagnostics.

        The conventional interval when no diagnostic fires; a robust
        interval when one does (for example the Anderson-Rubin set under a
        weak first stage); a refusal when no defensible interval exists.
        The fit's own numbers are unchanged and repeated under
        ``conventional``.

        Parameters
        ----------
        data : DataFrame, optional
            The estimation data, for reports that resample it (the wild
            cluster bootstrap interval under few clusters).

        Returns
        -------
        dict or None
            ``None`` when no reporting rule covers this result. Otherwise
            keys ``status`` (``'conventional'``, ``'adjusted'``,
            ``'caution'`` or ``'refuse'``), ``estimate``, ``ci``, ``level``,
            ``ci_method``, ``basis``, ``refuse``, ``conventional`` and
            ``alternatives``. See :func:`statspai.core._report.recommended_report`.

        Examples
        --------
        >>> import numpy as np, pandas as pd
        >>> import statspai as sp
        >>> rng = np.random.default_rng(0)
        >>> df = pd.DataFrame({"z": rng.normal(size=500)})
        >>> u = rng.normal(size=500)
        >>> df["x"] = 0.1 * df.z + u + rng.normal(size=500)
        >>> df["y"] = 0.5 * df.x + u + rng.normal(size=500)
        >>> rep = sp.iv("y ~ (x ~ z)", data=df).report()
        >>> rep["status"] in ("adjusted", "refuse")
        True
        """
        from ._report import recommended_report

        return recommended_report(self, data=data)

    def to_agent_summary(self) -> Dict[str, Any]:
        """
        JSON-ready *nested* summary for agent consumption.

        Returns a plain dict with point estimate, CI, scalar diagnostics,
        violations (via :meth:`violations`), and recommended next steps
        (via :meth:`next_steps`) — everything an agent needs to decide
        the next action without re-reading the prose summary.

        Returns
        -------
        dict
            Keys: ``kind``, ``method``, ``method_family``, ``estimand``,
            ``point`` (``estimate``/``se``/``pvalue``/``ci``/``alpha``),
            ``n_obs``, ``diagnostics``, ``violations``, ``next_steps``,
            ``citation_key``.

        See Also
        --------
        to_dict :
            Canonical *flat* agent payload — prefer
            ``to_dict(detail="agent")`` for new code.
            ``to_agent_summary`` is kept because it groups the point
            estimate under a ``point`` sub-dict (handy for templating
            tables) and surfaces a ``method_family`` field that ``to_dict``
            does not. Two methods, two intentionally different shapes.

        Examples
        --------
        >>> import statspai as sp
        >>> df = sp.dgp_did(n_units=200, n_periods=2, seed=0)
        >>> df["treat"] = df["first_treat"].notna().astype(int)
        >>> df["post"] = (df["time"] >= 1).astype(int)
        >>> r = sp.did(df, y="y", treat="treat", time="post")
        >>> payload = r.to_agent_summary()
        >>> sorted(payload)[:3]
        ['citation_key', 'diagnostics', 'estimand']
        """
        from ._agent_summary import causal_agent_summary

        return causal_agent_summary(self)

    def decision_summary(
        self,
        *,
        rope: Any = None,
        sesoi: Optional[float] = None,
        alpha: Optional[float] = None,
    ) -> "DecisionSummary":
        """Judge the effect's statistical *and* practical significance.

        Statistical tests answer "is the effect distinguishable from
        zero?".  This method also answers "is it large enough to
        matter?" by comparing the confidence interval to a *region of
        practical equivalence* (ROPE) — the band of effect sizes too
        small to be meaningful — using the frequentist equivalence-test
        logic of Lakens (2018).

        Parameters
        ----------
        rope : float or (float, float), optional
            The ROPE.  A positive scalar ``r`` means the band
            ``(-r, r)``; a tuple gives an asymmetric band.  When omitted,
            only statistical significance is reported (practical
            significance is *not* guessed).
        sesoi : float, optional
            Smallest effect size of interest — convenience alias for
            ``rope=sesoi``.  Mutually exclusive with ``rope``.
        alpha : float, optional
            Interval level; defaults to the estimator's own
            ``self.alpha``.  A different value recomputes a
            normal-approximation CI from the standard error.

        Returns
        -------
        DecisionSummary
            Object exposing ``.table`` (one-row DataFrame), ``.text``
            (prose verdict), ``.verdict`` (stable code), and
            ``.to_dict()`` (agent payload).

        Examples
        --------
        >>> import statspai as sp
        >>> df = sp.dgp_did(n_units=200, n_periods=2, seed=0)
        >>> df["treat"] = df["first_treat"].notna().astype(int)
        >>> df["post"] = (df["time"] >= 1).astype(int)
        >>> r = sp.did(df, y="y", treat="treat", time="post")
        >>> s = r.decision_summary(rope=0.5)
        >>> s.verdict
        'significant_uncertain_magnitude'
        """
        from ._decision import decision_summary

        return decision_summary(self, rope=rope, sesoi=sesoi, alpha=alpha)

    def effect_summary(
        self,
        *,
        rope: Any = None,
        sesoi: Optional[float] = None,
        alpha: Optional[float] = None,
        direction: str = "two-sided",
    ) -> Any:
        """Return a table-plus-text causal effect summary.

        This is the stable cross-estimator summary surface for agents and
        reports.  For frequentist ``CausalResult`` objects it delegates to
        :meth:`decision_summary`, so ROPE / SESOI semantics and verdict codes
        stay in one place.  ``direction`` is accepted for API parity with
        Bayesian results and currently ignored.
        """
        from .effect_summary import causal_effect_summary

        return causal_effect_summary(self, rope=rope, sesoi=sesoi, alpha=alpha)

    def to_dict(
        self, *, detail_head: int = 5, detail: str = "standard"
    ) -> Dict[str, Any]:
        """Return a JSON-safe flat dict representation of the causal result.

        Parameters
        ----------
        detail_head : int, default 5
            Rows of ``self.detail`` to include in the ``"standard"`` and
            ``"agent"`` levels (0 to omit). Ignored when
            ``detail="minimal"``.
        detail : {"minimal", "standard", "agent"}, default ``"standard"``
            Payload depth, bounded by approximate token budget so agents
            running on token-metered APIs can pick the right level:

            - ``"minimal"`` (~ < 600 chars / < 150 tokens) — bare answer:
              ``method``, ``estimand``, ``estimate``, ``se``, ``pvalue``,
              ``ci``, ``alpha``, ``n_obs``, ``citation_key``.  No
              diagnostics, no detail rows.  For sub-step calls where
              the agent only needs the point estimate to decide what
              to do next.
            - ``"standard"`` (~ < 4 000 chars / < 1 000 tokens) — the
              legacy default: minimal + scalar diagnostics +
              ``detail_head`` rows.
            - ``"agent"`` (~ < 8 000 chars / < 2 000 tokens) — standard
              + ``violations`` + ``warnings`` + ``next_steps`` +
              ``suggested_functions``.  This is what
              ``sp.agent.execute_tool`` and the MCP server emit by
              default so a tool-using agent gets violations + workflow
              hints in one round-trip.  Equivalent to legacy
              :meth:`for_agent`.

        Returns
        -------
        dict
            JSON-safe and bounded — round-trips through ``json.dumps``.

        Notes
        -----
        :meth:`to_agent_summary` returns a *nested* payload (``point`` /
        ``violations`` / …).  ``to_dict`` is the flat form used by the
        agent / MCP layer.
        """
        if detail not in ("minimal", "standard", "agent"):
            raise ValueError(
                "detail must be 'minimal', 'standard', or 'agent'; " f"got {detail!r}"
            )

        ci = self.ci
        if (
            ci is not None
            and not isinstance(ci, (pd.Series, pd.DataFrame))
            and hasattr(ci, "__len__")
            and len(ci) == 2
        ):
            ci_out: Optional[List[Optional[float]]] = [
                _to_jsonable(ci[0]),
                _to_jsonable(ci[1]),
            ]
        else:
            ci_out = None

        out: Dict[str, Any] = {
            "method": str(self.method),
            "estimand": str(self.estimand),
            "estimate": _to_jsonable(self.estimate),
            "se": _to_jsonable(self.se),
            "pvalue": _to_jsonable(self.pvalue),
            "ci": ci_out,
            "alpha": _to_jsonable(self.alpha),
            "n_obs": _to_jsonable(self.n_obs),
            "citation_key": _to_jsonable(self._citation_key),
        }
        # A result whose headline needs a companion quantity to be read
        # (rddensity: T, and the density difference with its SE / CI)
        # names it in model_info['minimal_fields']; it never overrides
        # the envelope keys above.
        extra = self.model_info.get("minimal_fields")
        if isinstance(extra, dict):
            for key, value in extra.items():
                out.setdefault(str(key), _to_jsonable(value))

        if detail == "minimal":
            return out

        # standard: + scalar diagnostics + detail_head rows
        out["diagnostics"] = _filter_jsonable_scalars(self.model_info)
        if detail_head and self.detail is not None:
            try:
                head = self.detail.head(int(detail_head))
                out["detail_head"] = _to_jsonable(head.to_dict(orient="records"))
            except Exception:
                pass

        if detail == "standard":
            return out

        # agent: + violations + warnings + next_steps + suggested_functions
        #
        # A bug inside a diagnostic must not masquerade as a clean bill of
        # health: an empty ``violations`` list used to mean either "no
        # violation" or "the violation detector crashed". Failures are
        # now recorded under ``degradations`` (and warned about) so the
        # agent can tell the two apart (CLAUDE.md §3.7).
        from ..workflow._degradation import record_degradation

        degradations: List[Dict[str, Any]] = []
        try:
            viols = self.violations() or []
        except Exception as exc:
            viols = []
            record_degradation(degradations, section="violations", exc=exc)
        warns: List[str] = [v.get("message", "") for v in viols if v.get("message")]

        try:
            steps = self.next_steps(print_result=False) or []
        except Exception as exc:
            steps = []
            record_degradation(degradations, section="next_steps", exc=exc)

        suggested: List[str] = []
        for s in steps:
            fn = s.get("suggest_function") or s.get("function")
            if fn and fn not in suggested:
                suggested.append(fn)
        for v in viols:
            for alt in v.get("alternatives", []) or []:
                if alt and alt not in suggested:
                    suggested.append(alt)

        try:
            rep = self.report()
        except Exception as exc:
            rep = None
            record_degradation(degradations, section="report", exc=exc)
        if rep is not None:
            # Right after the headline, so a reader that stops early (or a
            # client that truncates) still sees what to report.
            out = _report_after_headline(out, _to_jsonable(rep))

        out.update(
            {
                "violations": _to_jsonable(viols),
                "warnings": warns,
                "next_steps": steps[:8],
                "suggested_functions": suggested,
                "degradations": degradations,
            }
        )
        return out

    def for_agent(self, detail_head: int = 5) -> Dict[str, Any]:
        """Agent-ready payload — alias for ``to_dict(detail="agent")``.

        Kept for backward compatibility with code written before the
        unified ``detail`` parameter.  New code should prefer
        ``to_dict(detail="agent")`` for explicit semantics.
        """
        return self.to_dict(detail_head=detail_head, detail="agent")

    def brief(self) -> str:
        """One-line dashboard status string (≤ ~120 chars).

        Cheaper than ``summary()`` (multi-line prose) and
        ``to_dict(detail="minimal")`` (JSON ~ 300 chars). Use in
        agent dashboards or ``for r in results: print(r.brief())``.
        """
        from ..smart.brief import brief as _brief

        return _brief(self)

    def to_json(
        self,
        indent: Optional[int] = None,
        detail_head: int = 5,
        detail: str = "standard",
    ) -> str:
        """Serialise :meth:`to_dict` via ``json.dumps``.

        ``detail`` is forwarded to :meth:`to_dict`; pass ``"agent"`` to
        include violations / next_steps / degradations in the JSON.
        """
        import json

        return json.dumps(
            self.to_dict(detail_head=detail_head, detail=detail),
            indent=indent,
            default=_to_jsonable,
        )

    @checks_export_path("word")
    def to_docx(self, filename: str, title: Optional[str] = None) -> None:
        """
        Export results to a Word (.docx) document.

        Parameters
        ----------
        filename : str
            Output path (.docx).
        title : str, optional
            Table title. Defaults to method name.
        """
        _result_to_docx(self, filename, title)

    def _repr_html_(self) -> str:
        """Rich HTML display for Jupyter notebooks — model-specific layouts."""
        mi = self.model_info
        pct = f"{100 * (1 - self.alpha):g}"
        stars_raw = self._stars(self.pvalue)
        se, pvalue, ci_lo, ci_hi = self._inference_or_nan()

        def _safe(v: Any) -> str:
            return _html_escape(str(v))

        def _fmt(v: Any, spec: str = "") -> str:
            if isinstance(v, (int, float, np.integer, np.floating)) and not pd.isna(v):
                return format(v, spec)
            return _safe(v)

        def _td(v: Any) -> str:
            if isinstance(v, (int, float, np.integer, np.floating)) and not pd.isna(v):
                return f"<td>{v:.4f}</td>"
            return f"<td>{_safe(v)}</td>"

        def _s(pv: Any) -> str:
            if pd.isna(pv):
                return ""
            if pv < 0.01:
                return '<span style="color:#DC2626">***</span>'
            if pv < 0.05:
                return '<span style="color:#EA580C">**</span>'
            if pv < 0.1:
                return '<span style="color:#D97706">*</span>'
            return ""

        # Significance-based accent color
        if pvalue < 0.01:
            accent, accent_bg = "#059669", "#ECFDF5"  # green
        elif pvalue < 0.05:
            accent, accent_bg = "#2563EB", "#EFF6FF"  # blue
        elif pvalue < 0.1:
            accent, accent_bg = "#D97706", "#FFFBEB"  # amber
        else:
            accent, accent_bg = "#64748B", "#F8FAFC"  # gray

        # Shared CSS (scoped)
        S = (
            "<style scoped>"
            '.sp-box{font-family:"Helvetica Neue",Arial,sans-serif;max-width:720px;'
            "border:1px solid #E5E7EB;border-radius:8px;overflow:hidden;margin:6px 0}"
            ".sp-hdr{background:linear-gradient(135deg,#1a1a2e 0%,#16213e 100%);"
            "color:#fff;padding:12px 16px}"
            ".sp-hdr h3{margin:0;font-size:15px;font-weight:600;letter-spacing:0.3px}"
            ".sp-hdr .sp-sub{font-size:11px;color:#94A3B8;margin-top:2px}"
            ".sp-effect{display:flex;align-items:center;gap:16px;padding:14px 16px;"
            "border-bottom:1px solid #E5E7EB}"
            ".sp-effect-num{font-size:28px;font-weight:700;letter-spacing:-0.5px}"
            ".sp-effect-meta{font-size:12px;color:#64748B;line-height:1.6}"
            ".sp-effect-badge{display:inline-block;padding:2px 8px;border-radius:10px;"
            "font-size:10px;font-weight:600;letter-spacing:0.3px}"
            ".sp-metrics{display:flex;gap:0;border-bottom:1px solid #E5E7EB}"
            ".sp-metric{flex:1;padding:8px 12px;text-align:center;border-right:1px "
            "solid #E5E7EB}"
            ".sp-metric:last-child{border-right:none}"
            ".sp-metric .sp-val{font-size:15px;font-weight:700;color:#1a1a2e}"
            ".sp-metric .sp-lab{font-size:9px;color:#94A3B8;text-transform:uppercase;"
            "letter-spacing:0.5px;margin-top:1px}"
            ".sp-section{border-top:1px solid #E5E7EB}"
            ".sp-section summary{padding:8px 14px;font-size:12px;font-weight:600;"
            "color:#1a1a2e;cursor:pointer;"
            "list-style:none;display:flex;align-items:center;gap:6px}"
            '.sp-section summary::before{content:"\\25B6";font-size:8px;color:#94A3B8;transition:transform 0.2s}'
            ".sp-section[open] summary::before{transform:rotate(90deg)}"
            "table.sp-tbl{width:100%;border-collapse:collapse;font-size:11px}"
            "table.sp-tbl th{padding:4px 10px;text-align:right;font-weight:600;"
            "color:#64748B;border-bottom:1px solid #E5E7EB;font-size:10px}"
            "table.sp-tbl th:first-child{text-align:left}"
            "table.sp-tbl td{padding:4px 10px;text-align:right;border-bottom:1px solid "
            "#F8FAFC}"
            "table.sp-tbl td:first-child{text-align:left;font-weight:500;color:#334155}"
            "table.sp-tbl tr:hover{background:#F8FAFC}"
            ".sp-grid{display:grid;grid-template-columns:1fr 1fr;gap:0;font-size:11px}"
            ".sp-grid-item{padding:4px 14px;display:flex;justify-content:space-between;"
            "border-bottom:1px solid #F8FAFC}"
            ".sp-grid-item:nth-child(odd){border-right:1px solid #F1F5F9}"
            ".sp-gk{color:#94A3B8}.sp-gv{color:#334155;font-weight:500}"
            ".sp-bar{height:6px;border-radius:3px;margin-top:2px}"
            ".sp-foot{padding:6px 14px;font-size:10px;color:#94A3B8;border-top:1px "
            "solid #E5E7EB;display:flex;justify-content:space-between}"
            "</style>"
        )

        h = [S, '<div class="sp-box">']

        # ── Header ──
        h.append(f'<div class="sp-hdr"><h3>{_safe(self.method)}</h3>')
        sub_parts = [self.estimand]
        if mi.get("rd_type"):
            sub_parts.append(f'{mi["rd_type"]} RD')
        elif mi.get("distance"):
            sub_parts.append(f'{mi["distance"]} {mi.get("method", "")}')
        sub = _safe(" · ".join(str(p) for p in sub_parts if p is not None))
        h.append(f'<div class="sp-sub">{sub}</div></div>')

        # ── Main Effect Card ──
        sig_label = (
            "< 0.01"
            if pvalue < 0.01
            else (
                "< 0.05"
                if pvalue < 0.05
                else ("< 0.10" if pvalue < 0.1 else f"= {pvalue:.3f}")
            )
        )
        h.append(f'<div class="sp-effect" style="background:{accent_bg};">')
        h.append(
            f'<div class="sp-effect-num" style="color:{accent};">{self.estimate:.4f}</div>'
        )
        h.append('<div class="sp-effect-meta">')
        h.append(
            f'<span class="sp-effect-badge" style="background:{accent};color:white;">{stars_raw or "n.s."}</span> &nbsp; p {sig_label}<br>'
        )
        h.append(f"SE = {se:.4f} &nbsp;&nbsp; {pct}% CI [{ci_lo:.4f}, {ci_hi:.4f}]")
        h.append("</div></div>")

        # ── Model-Specific Metric Bars ──
        h.append('<div class="sp-metrics">')
        h.append(
            f'<div class="sp-metric"><div class="sp-val">{_fmt(self.n_obs, ",")}</div><div class="sp-lab">Observations</div></div>'
        )

        if self._is_synth_result():
            # SC metrics
            for key, label in [
                ("n_donors", "Donors"),
                ("n_pre_periods", "Pre-periods"),
                ("n_post_periods", "Post-periods"),
            ]:
                if key in mi:
                    h.append(
                        f'<div class="sp-metric"><div class="sp-val">{_fmt(mi[key])}</div><div class="sp-lab">{label}</div></div>'
                    )
            if "pre_treatment_rmse" in mi:
                h.append(
                    f'<div class="sp-metric"><div class="sp-val">{_fmt(mi["pre_treatment_rmse"], ".3f")}</div><div class="sp-lab">Pre-RMSE</div></div>'
                )
        elif mi.get("rd_type") is not None:
            # RD metrics
            for key, label in [
                ("n_effective_left", "N Left (eff.)"),
                ("n_effective_right", "N Right (eff.)"),
                ("bandwidth_h", "Bandwidth"),
            ]:
                if key in mi:
                    v = mi[key]
                    vs = _fmt(v, ".3f")
                    h.append(
                        f'<div class="sp-metric"><div class="sp-val">{vs}</div><div class="sp-lab">{label}</div></div>'
                    )
        elif self.detail is not None and "smd" in getattr(self.detail, "columns", []):
            # Matching metrics
            for key, label in [
                ("n_treated", "Treated"),
                ("n_control", "Control"),
                ("n_matches", "Matches"),
            ]:
                if key in mi:
                    h.append(
                        f'<div class="sp-metric"><div class="sp-val">{_fmt(mi[key])}</div><div class="sp-lab">{label}</div></div>'
                    )
        h.append("</div>")

        # ── SC: Donor Weights ──
        if (
            self._is_synth_result()
            and self.detail is not None
            and "weight" in getattr(self.detail, "columns", [])
        ):
            weights_df = self.detail[self.detail["weight"] > 0.001].sort_values(
                "weight", ascending=False
            )
            if len(weights_df) > 0:
                max_w = weights_df["weight"].max()
                h.append(
                    '<details class="sp-section" open><summary>Donor Weights</summary>'
                )
                h.append('<div style="padding:4px 14px 8px;">')
                for _, row in weights_df.iterrows():
                    unit_name = row.get("unit", row.iloc[0])
                    w = row["weight"]
                    pct_w = (w / max_w) * 100
                    h.append(
                        f'<div style="display:flex;align-items:center;gap:8px;margin:3px 0;font-size:11px;">'
                        f'<span style="width:60px;color:#334155;font-weight:500;">Unit {_safe(unit_name)}</span>'
                        f'<div style="flex:1;background:#F1F5F9;border-radius:3px;height:8px;">'
                        f'<div class="sp-bar" style="width:{pct_w:.0f}%;background:{accent};"></div></div>'
                        f'<span style="width:50px;text-align:right;color:#64748B;">{w:.3f}</span></div>'
                    )
                h.append("</div></details>")

        # ── SC: Gap Table ──
        if "gap_table" in mi and isinstance(mi["gap_table"], pd.DataFrame):
            gap = mi["gap_table"]
            h.append(
                '<details class="sp-section"><summary>Period-by-Period Effects</summary>'
            )
            h.append('<table class="sp-tbl"><tr>')
            for c in gap.columns:
                h.append(f"<th>{_safe(c)}</th>")
            h.append("</tr>")
            for _, row in gap.iterrows():
                h.append("<tr>")
                for c in gap.columns:
                    h.append(_td(row[c]))
                h.append("</tr>")
            h.append("</table></details>")

        # ── RD: Conventional vs Robust Inference ──
        if (
            self.detail is not None
            and "method" in getattr(self.detail, "columns", [])
            and "estimate" in getattr(self.detail, "columns", [])
        ):
            h.append(
                '<details class="sp-section" open><summary>Inference Comparison</summary>'
            )
            h.append('<table class="sp-tbl"><tr>')
            for col in ["Method", "Estimate", "Std. Err.", "z", "p-value", "CI"]:
                h.append(f"<th>{col}</th>")
            h.append("</tr>")
            for _, row in self.detail.iterrows():
                meth = row.get("method", "")
                est = row.get("estimate", np.nan)
                se_v = row.get("se", np.nan)
                z_v = row.get("z", np.nan)
                pv = row.get("pvalue", np.nan)
                lo = row.get("ci_lower", np.nan)
                hi = row.get("ci_upper", np.nan)
                pvc = (
                    "#DC2626"
                    if pv < 0.01
                    else (
                        "#EA580C"
                        if pv < 0.05
                        else ("#D97706" if pv < 0.1 else "#64748B")
                    )
                )
                bold = "font-weight:600;" if "Robust" in str(meth) else ""
                h.append(f'<tr style="{bold}">')
                h.append(f"<td>{_safe(meth)}</td><td>{est:.4f} {_s(pv)}</td>")
                h.append(
                    f'<td style="color:#94A3B8;">({se_v:.4f})</td><td>{z_v:.2f}</td>'
                )
                h.append(f'<td style="color:{pvc};font-weight:600;">{pv:.4f}</td>')
                h.append(f'<td style="color:#94A3B8;">[{lo:.4f}, {hi:.4f}]</td></tr>')
            h.append("</table></details>")

        # ── RD: Design Parameters ──
        if mi.get("rd_type") is not None:
            h.append(
                '<details class="sp-section"><summary>Design Parameters</summary><div class="sp-grid">'
            )
            rd_params = [
                ("cutoff", "Cutoff"),
                ("polynomial_p", "Poly Order (p)"),
                ("polynomial_q", "Bias Poly (q)"),
                ("kernel", "Kernel"),
                ("bwselect", "BW Selection"),
                ("bandwidth_h", "Bandwidth (h)"),
                ("bandwidth_b", "Bias BW (b)"),
                ("n_left", "N Left"),
                ("n_right", "N Right"),
                ("n_effective_left", "N Eff. Left"),
                ("n_effective_right", "N Eff. Right"),
            ]
            for key, label in rd_params:
                if key in mi:
                    v = mi[key]
                    vs = _fmt(v, ".4f")
                    h.append(
                        f'<div class="sp-grid-item"><span class="sp-gk">{label}</span><span class="sp-gv">{vs}</span></div>'
                    )
            h.append("</div></details>")

        # ── Matching: Covariate Balance ──
        if self.detail is not None and "smd" in getattr(self.detail, "columns", []):
            h.append(
                '<details class="sp-section" open><summary>Covariate Balance</summary>'
            )
            h.append('<table class="sp-tbl"><tr>')
            for col in ["Variable", "Treated", "Control", "SMD", ""]:
                h.append(f"<th>{col}</th>")
            h.append("</tr>")
            for _, row in self.detail.iterrows():
                var = row.get("variable", row.iloc[0])
                mt = row.get("mean_treated", np.nan)
                mc = row.get("mean_control", np.nan)
                smd = row.get("smd", np.nan)
                smd_abs = abs(smd) if not pd.isna(smd) else 0
                bar_color = (
                    "#059669"
                    if smd_abs < 0.1
                    else ("#D97706" if smd_abs < 0.25 else "#DC2626")
                )
                bar_w = min(smd_abs / 0.5 * 100, 100)
                h.append(f"<tr><td>{_safe(var)}</td>")
                h.append(f"<td>{mt:.2f}</td><td>{mc:.2f}</td>")
                h.append(
                    f'<td style="color:{bar_color};font-weight:600;">{smd:.3f}</td>'
                )
                h.append(
                    f'<td style="width:80px;"><div style="background:#F1F5F9;border-radius:3px;height:6px;">'
                    f'<div style="width:{bar_w:.0f}%;height:6px;border-radius:3px;background:{bar_color};"></div>'
                    f"</div></td></tr>"
                )
            h.append("</table>")
            # Balance threshold annotation
            h.append(
                '<div style="padding:4px 10px;font-size:10px;color:#94A3B8;">'
                'SMD: <span style="color:#059669">|d|&lt;0.1 balanced</span> · '
                '<span style="color:#D97706">0.1-0.25 borderline</span> · '
                '<span style="color:#DC2626">&gt;0.25 imbalanced</span></div>'
            )
            h.append("</details>")

        # ── Matching: Design info ──
        if (
            mi.get("distance") and "smd" in getattr(self.detail, "columns", [])
            if self.detail is not None
            else False
        ):
            h.append(
                '<details class="sp-section"><summary>Matching Parameters</summary><div class="sp-grid">'
            )
            match_params = [
                ("distance", "Distance"),
                ("method", "Method"),
                ("estimand", "Estimand"),
                ("n_treated", "N Treated"),
                ("n_control", "N Control"),
                ("n_matches", "Matches"),
                ("caliper", "Caliper"),
                ("replace", "With Replacement"),
                ("bias_correction", "Bias Correction"),
            ]
            for key, label in match_params:
                if key in mi:
                    v = mi[key]
                    vs = _fmt(v, ".4f")
                    h.append(
                        f'<div class="sp-grid-item"><span class="sp-gk">{label}</span><span class="sp-gv">{vs}</span></div>'
                    )
            h.append("</div></details>")

        # ── Event study coefficients ──
        if "event_study" in mi:
            es = mi["event_study"]
            h.append(
                '<details class="sp-section" open><summary>Event Study Coefficients</summary>'
            )
            h.append('<table class="sp-tbl"><tr>')
            for col in ["Period", "ATT", "Std. Err.", "CI", "p-value"]:
                h.append(f"<th>{col}</th>")
            h.append("</tr>")
            for _, row in es.iterrows():
                e = int(row["relative_time"])
                att = row["att"]
                se_v = row["se"]
                pv = row.get("pvalue", np.nan)
                lo = row.get("ci_lower", np.nan)
                hi = row.get("ci_upper", np.nan)
                pvc = (
                    "#DC2626"
                    if pv < 0.01
                    else (
                        "#EA580C"
                        if pv < 0.05
                        else ("#D97706" if pv < 0.1 else "#64748B")
                    )
                )
                bg = "background:#FFFBEB;" if e == 0 else ""
                h.append(f'<tr style="{bg}">')
                h.append(f'<td style="font-weight:600;">e = {e}</td>')
                h.append(f"<td>{att:.4f} {_s(pv)}</td>")
                h.append(f'<td style="color:#94A3B8;">({se_v:.4f})</td>')
                ci_str = f"[{lo:.4f}, {hi:.4f}]" if not pd.isna(lo) else ""
                h.append(f'<td style="color:#94A3B8;">{ci_str}</td>')
                pv_str = f"{pv:.4f}" if not pd.isna(pv) else ""
                h.append(f'<td style="color:{pvc};font-weight:600;">{pv_str}</td></tr>')
            h.append("</table></details>")

        # ── Generic detail table (group-time ATTs, etc.) ──
        if (
            self.detail is not None
            and len(self.detail) > 0
            and "event_study" not in mi
            and "smd" not in getattr(self.detail, "columns", [])
            and not (
                "method" in getattr(self.detail, "columns", [])
                and "estimate" in getattr(self.detail, "columns", [])
            )
            and not (
                "weight" in getattr(self.detail, "columns", [])
                and self._is_synth_result()
            )
        ):
            if "att" in self.detail.columns:
                cols = [
                    c
                    for c in ["group", "time", "relative_time", "att", "se", "pvalue"]
                    if c in self.detail.columns
                ]
                title_str = _att_detail_title(cols)
            else:
                cols = list(self.detail.columns)
                title_str = "Detail"
            h.append(
                f'<details class="sp-section"><summary>{_safe(title_str)}</summary>'
            )
            h.append('<table class="sp-tbl"><tr>')
            for c in cols:
                h.append(f"<th>{_safe(c)}</th>")
            h.append("</tr>")
            max_rows = 20
            for _, row in self.detail[cols].head(max_rows).iterrows():
                h.append("<tr>")
                for c in cols:
                    h.append(_td(row[c]))
                h.append("</tr>")
            if len(self.detail) > max_rows:
                h.append(
                    f'<tr><td colspan="{len(cols)}" style="text-align:center;color:#94A3B8;">... {len(self.detail) - max_rows} more</td></tr>'
                )
            h.append("</table></details>")

        # ── SC: Model metadata ──
        if self._is_synth_result():
            h.append(
                '<details class="sp-section"><summary>Model Parameters</summary><div class="sp-grid">'
            )
            sc_params = [
                ("treatment_time", "Treatment Time"),
                ("treated_unit", "Treated Unit"),
                ("penalization", "Penalization"),
                ("pre_treatment_mspe", "Pre-MSPE"),
                ("pre_treatment_rmse", "Pre-RMSE"),
                ("n_placebos", "Placebo Tests"),
            ]
            for key, label in sc_params:
                if key in mi:
                    v = mi[key]
                    vs = _fmt(v, ".4f")
                    h.append(
                        f'<div class="sp-grid-item"><span class="sp-gk">{label}</span><span class="sp-gv">{vs}</span></div>'
                    )
            h.append("</div></details>")

        # ── Footer ──
        h.append(
            f'<div class="sp-foot"><span>N = {_fmt(self.n_obs, ",")}</span><span>* p&lt;0.1 &nbsp; ** p&lt;0.05 &nbsp; *** p&lt;0.01</span></div>'
        )
        h.append("</div>")
        return "\n".join(h)

    def __repr__(self) -> str:
        s = self._stars(self.pvalue)
        se = self._inference_or_nan()[0]
        return (
            f"<CausalResult: {self.method}, {self.estimand} = "
            f"{self.estimate:.4f}{s}, SE = {se:.4f}, n = {self.n_obs:,}>"
        )

    def __str__(self) -> str:
        return self.summary()

    def sensitivity(self, **kwargs: Any) -> Any:
        """Run the unified sensitivity dashboard on this result.

        See :func:`statspai.robustness.unified_sensitivity`.
        """
        from ..robustness.unified_sensitivity import unified_sensitivity

        return unified_sensitivity(self, **kwargs)


# ======================================================================
# Shared Word export helper
# ======================================================================


def _result_to_docx(
    result: Any,
    filename: str,
    title: Optional[str] = None,
) -> None:
    """
    Export a single EconometricResults or CausalResult to Word (.docx).

    Produces a one-model table with coefficients, SEs, stars, and
    diagnostics in APA format.
    """
    try:
        from docx import Document
        from docx.enum.table import WD_TABLE_ALIGNMENT
        from docx.enum.text import WD_ALIGN_PARAGRAPH
        from docx.shared import Pt
    except ImportError:
        raise ImportError(
            "python-docx required for Word export. " "Install: pip install python-docx"
        )

    if not filename.endswith(".docx"):
        filename += ".docx"

    doc = Document()

    # Title
    if title is None:
        title = getattr(result, "method", None) or result.model_info.get(
            "model_type", "Results"
        )
    p = doc.add_paragraph()
    run = p.add_run(str(title))
    run.bold = True
    run.font.size = Pt(12)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER

    # Build rows from result
    params = result.params
    std_errors = result.std_errors
    pvalues = result.pvalues if hasattr(result, "pvalues") else None

    def _stars(pv: Any) -> str:
        if pv is None or (isinstance(pv, float) and np.isnan(pv)):
            return ""
        if pv < 0.01:
            return "***"
        if pv < 0.05:
            return "**"
        if pv < 0.1:
            return "*"
        return ""

    # Table: Variable | Coefficient | SE
    rows_data = []
    if isinstance(params, pd.Series):
        for var in params.index:
            coef = params[var]
            se = std_errors[var] if var in std_errors.index else np.nan
            if (
                pvalues is not None
                and isinstance(pvalues, pd.Series)
                and var in pvalues.index
            ):
                pv = float(pvalues[var])
            else:
                pv = np.nan
            rows_data.append((str(var), f"{coef:.4f}{_stars(pv)}", f"({se:.4f})"))

    # Actually: each variable gets 2 rows (coef, SE)
    table = doc.add_table(rows=1 + len(rows_data) * 2, cols=2)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER

    # Header
    table.rows[0].cells[0].text = ""
    table.rows[0].cells[1].text = title
    for cell in table.rows[0].cells:
        for para in cell.paragraphs:
            para.alignment = WD_ALIGN_PARAGRAPH.CENTER
            for run in para.runs:
                run.bold = True
                run.font.size = Pt(10)

    # Data
    row_idx = 1
    for var, coef_str, se_str in rows_data:
        # Coefficient row
        table.rows[row_idx].cells[0].text = var
        table.rows[row_idx].cells[1].text = coef_str
        for cell in table.rows[row_idx].cells:
            for para in cell.paragraphs:
                para.alignment = (
                    WD_ALIGN_PARAGRAPH.CENTER
                    if cell == table.rows[row_idx].cells[1]
                    else WD_ALIGN_PARAGRAPH.LEFT
                )
                for run in para.runs:
                    run.font.size = Pt(9)
        row_idx += 1

        # SE row
        table.rows[row_idx].cells[0].text = ""
        table.rows[row_idx].cells[1].text = se_str
        for para in table.rows[row_idx].cells[1].paragraphs:
            para.alignment = WD_ALIGN_PARAGRAPH.CENTER
            for run in para.runs:
                run.font.size = Pt(9)
        row_idx += 1

    # Diagnostics as additional paragraph
    diag = getattr(result, "diagnostics", {})
    n_obs = None
    if hasattr(result, "data_info") and isinstance(result.data_info, dict):
        n_obs = result.data_info.get("nobs")
    if hasattr(result, "n_obs"):
        n_obs = result.n_obs

    diag_lines = []
    if n_obs is not None:
        diag_lines.append(f"Observations: {n_obs:,}")
    if isinstance(diag, dict):
        for k, v in diag.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                diag_lines.append(
                    f"{k}: {v:.4f}" if isinstance(v, float) else f"{k}: {v:,}"
                )

    if diag_lines:
        dp = doc.add_paragraph()
        for line in diag_lines:
            run = dp.add_run(line + "\n")
            run.font.size = Pt(8)

    # Significance note
    np_ = doc.add_paragraph()
    run = np_.add_run("* p<0.1, ** p<0.05, *** p<0.01")
    run.italic = True
    run.font.size = Pt(8)

    doc.save(filename)
