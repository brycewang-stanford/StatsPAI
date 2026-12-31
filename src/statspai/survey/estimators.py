"""
Survey estimation routines: means, totals, and GLM with design-corrected
variance estimation (linearisation / Taylor series).

The variances are the standard design-based (linearisation) ones; the
parity tests compare them with the outputs of R ``survey::svymean``,
``survey::svytotal`` and ``survey::svyglm``.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from .._deferred import stats as sp_stats
from .._input_validation import check_columns
from .._result_serialize import ResultProtocolMixin
from ..core._linalg import lstsq as _lstsq
from ..exceptions import ConvergenceFailure, DataInsufficient, MethodIncompatibility

if TYPE_CHECKING:
    from .design import SurveyDesign


# ====================================================================== #
#  Result container
# ====================================================================== #


@dataclass
class SurveyResult(ResultProtocolMixin):
    """Container for survey estimation results."""

    estimate: pd.Series
    std_error: pd.Series
    ci_lower: pd.Series
    ci_upper: pd.Series
    deff: pd.Series  # design effect
    dof: float  # degrees of freedom
    alpha: float = 0.05
    #: design-based covariance matrix of ``estimate`` (rows in its order)
    var_cov: Optional[np.ndarray] = None
    #: number of rows that enter the estimate (the domain rows under
    #: ``subpop``, Stata ``e(N_sub)``; ``None`` for results of replicate
    #: designs)
    nobs: Optional[int] = None
    #: number of rows of the design whose strata and PSUs enter the
    #: variance (Stata ``e(N)``; under ``subpop`` every row of the strata
    #: with domain members); equals ``nobs`` without a domain and with
    #: complete data
    nobs_design: Optional[int] = None
    #: what post-estimation needs to re-evaluate a :func:`svyglm` fit:
    #: ``family``, ``link`` (the default prediction ``sp.margins`` uses),
    #: ``formula``, ``dependent_var`` and the sampling ``weights`` it
    #: averages with (as Stata ``margins`` after ``svy:``); empty for
    #: means and totals
    model_info: Dict[str, Any] = field(default_factory=dict)

    @property
    def params(self) -> pd.Series:
        """The estimates, under the name every other result uses."""
        return self.estimate

    def vcov(self) -> pd.DataFrame:
        """Design-based covariance matrix of the estimates, labelled.

        The linearised (or replicate) variance behind :attr:`std_error`,
        Stata ``e(V)`` after ``svy:``; ``sp.lincom`` / ``sp.test`` /
        ``sp.nlcom`` read it.
        """
        names = list(self.estimate.index)
        if self.var_cov is None or np.shape(self.var_cov) != (len(names), len(names)):
            raise MethodIncompatibility(
                "this survey result stores no covariance matrix of its estimates.",
                recovery_hint="Refit with the current StatsPAI version.",
            )
        return pd.DataFrame(
            np.asarray(self.var_cov, dtype=float), index=names, columns=names
        )

    @property
    def data_info(self) -> dict:
        """What post-estimation reads: the covariance and the design df
        (Stata reports t with the design degrees of freedom after ``svy:``)."""
        info = {"var_cov": self.var_cov, "df_inference": self.dof}
        if self.model_info:  # an svyglm fit: what margins re-evaluates it with
            info["dependent_var"] = self.model_info.get("dependent_var")
            info["nobs"] = self.model_info.get("nobs", self.nobs)
        return info

    @property
    def std_errors(self) -> pd.Series:
        """The standard errors, under the name every other result uses."""
        return self.std_error

    @property
    def t_values(self) -> pd.Series:
        return self.estimate / self.std_error

    @property
    def p_values(self) -> pd.Series:
        return 2 * sp_stats.t.sf(np.abs(self.t_values), df=self.dof)

    @property
    def pvalues(self) -> pd.Series:
        """:attr:`p_values`, under the name every other result uses."""
        return pd.Series(self.p_values, index=self.estimate.index)

    @property
    def conf_int_lower(self) -> pd.Series:
        """Lower limits at the level of the fit (read by :meth:`tidy`)."""
        return self.ci_lower

    @property
    def conf_int_upper(self) -> pd.Series:
        """Upper limits at the level of the fit (read by :meth:`tidy`)."""
        return self.ci_upper

    def conf_int(self, alpha: Optional[float] = None) -> pd.DataFrame:
        """Confidence limits at level ``1 - alpha`` (default: of the fit).

        Another level is the Wald interval under t with :attr:`dof` degrees
        of freedom.
        """
        lower, upper = self.ci_lower, self.ci_upper
        if alpha is not None and abs(alpha - self.alpha) > 1e-12:
            half = float(sp_stats.t.ppf(1 - alpha / 2, self.dof)) * self.std_error
            lower, upper = self.estimate - half, self.estimate + half
        return pd.DataFrame({"lower": lower, "upper": upper})

    def summary(self) -> pd.DataFrame:
        """Pretty summary table."""
        tbl = pd.DataFrame(
            {
                "Estimate": self.estimate,
                "Std.Err": self.std_error,
                "t": self.t_values,
                "p": self.p_values,
                f"CI({100 * (1 - self.alpha):g}%) lo": self.ci_lower,
                f"CI({100 * (1 - self.alpha):g}%) hi": self.ci_upper,
                "DEFF": self.deff,
            }
        )
        # regression fits and replicate designs carry no design effect
        if bool(np.all(pd.isna(np.asarray(self.deff, dtype=float)))):
            tbl = tbl.drop(columns="DEFF")
        return tbl

    def __repr__(self) -> str:
        return str(self.summary().to_string())


# ====================================================================== #
#  Internal helpers
# ====================================================================== #


def _resolve_vars(
    variables: Union[str, List[str]],
    data: pd.DataFrame,
    function: Optional[str] = None,
) -> tuple[List[str], np.ndarray]:
    """Return (var_names, values_matrix)."""
    if isinstance(variables, str):
        variables = [variables]
    check_columns(data, {"variables": list(variables)}, function=function)
    vals = data[variables].values.astype(np.float64)
    return variables, vals


def _refuse_missing(
    vals: np.ndarray, names: List[str], dom: Optional[np.ndarray], function: str
) -> None:
    """A missing value inside the domain would make the estimate NaN."""
    inside = vals if dom is None else vals[dom]
    bad = ~np.isfinite(inside)
    if bad.any():
        cols = [n for n, b in zip(names, bad.any(axis=0)) if b]
        raise MethodIncompatibility(
            f"{function}: {int(bad.any(axis=1).sum())} row(s) have a missing "
            f"value in {cols}; the estimate would be NaN.",
            recovery_hint="Pass missing='drop' to use the complete cases (the "
            "default of Stata svy:, which leaves the rows out of the estimation "
            "sample and counts strata and PSUs on the rest), or treat them as "
            "outside the domain with subpop=data[col].notna() (keeps their "
            "strata and PSUs in the variance, as R svymean(na.rm=TRUE)).",
            diagnostics={"columns": cols},
        )


def _complete_case_design(
    design: "SurveyDesign",
    vals: np.ndarray,
    subpop: Any,
    missing: str,
    function: str,
) -> Tuple["SurveyDesign", Any]:
    """``missing='drop'``: the design restricted to rows with every variable."""
    if missing not in ("error", "drop"):
        raise MethodIncompatibility(
            f"{function}: missing must be 'error' or 'drop', got {missing!r}.",
            recovery_hint="Pass missing='drop' for Stata's complete cases.",
        )
    ok = np.isfinite(vals).all(axis=1)
    if missing == "error" or ok.all():
        return design, subpop
    if getattr(design, "_calibration", None) is not None:
        raise MethodIncompatibility(
            f"{function}: missing='drop' is not available on a calibrated "
            "design: the calibration was to the totals of all its rows.",
            recovery_hint="Drop the incomplete rows before building and "
            "calibrating the design.",
        )
    if not ok.any():
        raise MethodIncompatibility(
            f"{function}: no row has every variable observed.",
            recovery_hint="Check the variables.",
        )
    from .design import SurveyDesign

    base = design.data.drop(columns=["__weight__"], errors="ignore")
    kw: Dict[str, Any] = dict(design._init_kwargs)
    sub = SurveyDesign(base.loc[ok], weights=design.weights[ok], **kw)
    if subpop is not None and not isinstance(subpop, str):
        subpop = np.asarray(subpop)[ok]
    return sub, subpop


def _design_vcov(scores: np.ndarray, design: "SurveyDesign") -> np.ndarray:
    """
    First-stage Taylor-linearisation (ultimate-cluster) covariance.

    The with-replacement ultimate-cluster estimator (the default variance
    of R ``survey::svydesign`` and Stata ``svy``, which the parity tests
    compare against): within stratum *h* with ``n_h`` sampled PSUs, PSU
    score totals
    ``t_hj`` are centred at their stratum mean and

        V = sum_h (1 - f_hj) * n_h / (n_h - 1) * sum_j d_hj d_hj'

    with ``f_hj`` the sampling fraction (0 without fpc).  Strata with a
    single PSU follow ``design.lonely_psu`` (see :class:`SurveyDesign`).

    Parameters
    ----------
    scores : (n, p) linearised score contributions per observation
    design : SurveyDesign

    Returns
    -------
    (p, p) covariance matrix
    """
    scores = np.asarray(scores, dtype=np.float64)
    if scores.ndim == 1:
        scores = scores[:, None]
    cal = getattr(design, "_calibration", None)
    if cal is not None:
        scores = _calibration_residuals(scores, design.weights, cal)
    p = scores.shape[1]
    strata = design._strata_codes
    psu = design._psu_codes
    fpc = design.fpc_values
    rule = design.lonely_psu

    n_strata = int(strata.max()) + 1
    # PSU totals, the PSU's stratum and its first-row sampling fraction
    n_psu_total = int(psu.max()) + 1
    t = np.zeros((n_psu_total, p))
    np.add.at(t, psu, scores)
    first = np.unique(psu, return_index=True)[1]
    psu_stratum = strata[first]
    psu_f = np.zeros(n_psu_total) if fpc is None else np.asarray(fpc)[first]

    recentre = scores.sum(axis=0) / n_psu_total if rule == "adjust" else None

    vcov = np.zeros((p, p))
    lonely = []
    n_ok = 0
    for h in range(n_strata):
        idx = np.flatnonzero(psu_stratum == h)
        n_h = idx.size
        one_minus_f = 1.0 - psu_f[idx]
        if n_h > 1:
            n_ok += 1
            if np.all(one_minus_f < 1e-7):
                continue  # certainty stratum
            d = t[idx] - t[idx].mean(axis=0)
            scale = one_minus_f * n_h / (n_h - 1)
            vcov += (d * scale[:, None]).T @ d
            continue
        lonely.append(h)
        if rule == "fail":
            raise DataInsufficient(
                "Stratum with a single sampled PSU (lonely PSU); choose "
                "svydesign(lonely_psu='remove'|'certainty'|'adjust'|'average')",
                recovery_hint="Set lonely_psu= in svydesign(...).",
            )
        if rule == "adjust" and not np.all(one_minus_f < 1e-7):
            d = t[idx] - recentre
            vcov += (d * one_minus_f[:, None]).T @ d
        # "remove" / "certainty": zero; "average": rescaled below
    if lonely and rule == "average":
        if n_ok == 0:
            raise DataInsufficient("lonely_psu='average': every stratum has one PSU")
        vcov *= n_strata / n_ok
    if lonely and not design._lonely_psu_explicit:
        warnings.warn(
            f"{len(lonely)} stratum/strata with a single sampled PSU; they "
            "contribute zero variance (lonely_psu='remove'). R survey fails "
            "and Stata reports a missing SE by default -- set "
            "svydesign(lonely_psu=...) explicitly to choose the rule.",
            UserWarning,
            stacklevel=3,
        )
    return vcov


def _calibration_residuals(scores: np.ndarray, w: np.ndarray, cal: dict) -> np.ndarray:
    """Replace ``w_i a_i`` by ``w_i (a_i - x_i'b)`` for a calibrated design.

    ``b`` is the regression of the per-unit influence ``a = score / w`` on
    the calibration variables, weighted by ``cal['reg_weights']`` (design
    weights for the GREG convention of R ``survey::calibrate``; calibrated
    weights for Stata ``svyset, rake()``). Residualising is invariant to how
    the auxiliary columns are parametrised, so rank-deficient raking dummies
    are handled by least squares.
    """
    X = cal["X"]
    rw = np.sqrt(cal["reg_weights"])
    # zero-weight rows have zero scores; their influence is zero as well
    with np.errstate(divide="ignore", invalid="ignore"):
        a = np.where(w[:, None] > 0, scores / w[:, None], 0.0)
    coef, *_ = _lstsq(X * rw[:, None], a * rw[:, None], rcond=None)
    resid: np.ndarray = w[:, None] * (a - X @ coef)
    return resid


def _domain_mask(design: "SurveyDesign", subpop: Any) -> Optional[np.ndarray]:
    """Boolean domain indicator (``None`` = whole population).

    ``subpop`` is a column name (non-zero, non-missing = in the domain, as
    Stata ``svy, subpop()``), or a boolean array / Series of length ``n``.
    """
    if subpop is None:
        return None
    if isinstance(subpop, str):
        check_columns(design.data, {"subpop": subpop})
        col = design.data[subpop]
    else:
        if isinstance(subpop, pd.Series):
            col = subpop.reset_index(drop=True)
        else:
            arr = np.asarray(subpop)
            if arr.shape != (design.n,):
                raise MethodIncompatibility(
                    f"subpop has shape {arr.shape}; expected ({design.n},)"
                )
            col = pd.Series(arr)
        if col.shape != (design.n,):
            raise MethodIncompatibility(
                f"subpop has shape {col.shape}; expected ({design.n},)"
            )
    # Stata svy, subpop(): non-zero = in the domain, zero or missing = out.
    # Only numbers and booleans carry that meaning; "yes" != 0 would put
    # every row in the domain.
    kind = pd.api.types.infer_dtype(col, skipna=True)
    if kind not in ("boolean", "integer", "floating", "mixed-integer-float", "empty"):
        raise MethodIncompatibility(
            f"subpop must be numeric or boolean (non-zero = in the domain); "
            f"got values of type {kind!r}.",
            recovery_hint="Pass a 0/1 or boolean indicator, e.g. "
            "subpop=(df['group'] == 'yes').",
            diagnostics={"inferred_type": kind},
        )
    num = col.to_numpy(dtype=float, na_value=np.nan)
    out: np.ndarray = np.isfinite(num) & (num != 0)
    if not out.any():
        raise DataInsufficient("subpop selects no observations")
    return out


def _design_dof(
    design: "SurveyDesign", dom: Optional[np.ndarray] = None, rule: str = "stata"
) -> float:
    """Design degrees of freedom = (# PSUs) - (# strata), PSUs within strata.

    Same as R ``survey::degf`` (with ``nest=TRUE``) and Stata ``e(df_r)``.
    For a domain (``dom``) only strata with domain members count; the two
    references then differ on PSUs: Stata counts every PSU of such a
    stratum (``rule="stata"``), R ``degf(subset(...))`` only PSUs with a
    domain member (``rule="r"``).
    """
    if dom is None:
        n_psu = int(design._psu_codes.max()) + 1
        n_strata = int(design._strata_codes.max()) + 1
        return max(float(n_psu - n_strata), 1.0)
    strata_in = np.unique(design._strata_codes[dom])
    if rule == "r":
        n_psu = np.unique(design._psu_codes[dom]).size
    elif rule == "stata":
        n_psu = np.unique(
            design._psu_codes[np.isin(design._strata_codes, strata_in)]
        ).size
    else:
        raise MethodIncompatibility(f"subpop_df must be 'stata' or 'r'; got {rule!r}")
    return max(float(n_psu - strata_in.size), 1.0)


def _design_nobs(design: "SurveyDesign", dom: Optional[np.ndarray] = None) -> int:
    """Rows of the design behind the variance: Stata ``e(N)`` after ``svy:``.

    For a domain Stata omits the strata without domain members (as the
    design df does, :func:`_design_dof`) and counts every row of the rest.
    """
    if dom is None:
        return int(design.n)
    strata_in = np.unique(design._strata_codes[dom])
    return int(np.isin(design._strata_codes, strata_in).sum())


def _deff_denominator(
    values: np.ndarray, weights: np.ndarray, mode: str, total: bool
) -> np.ndarray:
    """SRS variance used as DEFF denominator, as in R ``svymean(deff=)``.

    ``svyvar`` = sum w (y - ybar)^2 / sum w * n / (n - 1).  Without
    replacement (``mode="wor"``, R ``deff=TRUE``; Stata ``estat effects``
    when an fpc is declared): ``svyvar * (N - n) / (N n)`` with N = sum w;
    with replacement (``mode="replace"``, R ``deff="replace"``; Stata
    ``estat effects`` without fpc): ``svyvar / n``.  Totals multiply by N^2.
    """
    n = float(np.sum(weights != 0))
    N = float(weights.sum())
    wbar = values.T @ weights / N
    svyvar = ((values - wbar) ** 2).T @ weights / N * n / (n - 1)
    if mode == "replace":
        v = svyvar / n
    elif mode == "wor":
        if N < n:
            warnings.warn(
                "Sample size greater than population size (sum of weights): "
                "are weights correctly scaled? DEFF set to NaN.",
                UserWarning,
                stacklevel=3,
            )
            return np.full(values.shape[1], np.nan)
        v = svyvar * (N - n) / (N * n)
    else:
        raise MethodIncompatibility(f"deff must be 'wor' or 'replace'; got {mode!r}")
    out: np.ndarray = v * N**2 if total else v
    return out


# ====================================================================== #
#  Public API
# ====================================================================== #


def svymean(
    variables: Union[str, List[str]],
    design: "SurveyDesign",
    alpha: float = 0.05,
    deff: str = "wor",
    subpop: Any = None,
    subpop_df: str = "stata",
    missing: str = "error",
) -> SurveyResult:
    """
    Survey-weighted mean with design-corrected standard errors.

    Uses Taylor-series linearisation; matches R ``survey::svymean`` output.

    Parameters
    ----------
    variables : str or list of str
        Column name(s) in the design's data.
    design : SurveyDesign or ReplicateDesign
        The design from :func:`sp.svydesign` (linearisation) or
        :func:`sp.svrepdesign` / :func:`sp.as_svrepdesign` (replicate
        weights: the statistic is recomputed with every replicate's
        weights, as R ``svymean`` on a ``svrepdesign``; DEFF is then not
        computed).
    alpha : float
        CIs use the t distribution with the design df (#PSU - #strata), as
        Stata ``svy:`` and R ``confint(..., df = degf(design))``; R's
        ``confint.svystat`` default is the normal quantile.
    deff : {"wor", "replace"}
        Denominator of the design effect: SRS without replacement with
        N = sum of weights (R ``deff=TRUE``; Stata ``estat effects`` when an
        fpc is declared) or with replacement (R ``deff="replace"``; Stata
        ``estat effects`` without fpc).

    subpop : str or bool array, optional
        Domain (subpopulation) estimation, as Stata ``svy, subpop()`` and R
        ``subset(design, ...)``: the estimate uses the domain rows, the
        variance the *whole* design (scores are zero outside the domain), so
        strata and PSUs without domain members still count. Filtering the
        data first would drop them and understate the variance.
        DEFF is not computed for domains (NaN).

    subpop_df : {"stata", "r"}, default "stata"
        Design df for a domain: strata without domain members are dropped;
        Stata then counts every PSU of the remaining strata, R
        ``degf(subset(...))`` only PSUs with a domain member.

    missing : {"error", "drop"}, default "error"
        Rows with a missing value in ``variables``. ``"error"`` refuses
        them. ``"drop"`` uses the complete cases, the default of Stata
        ``svy:``: the design is rebuilt on those rows, so strata and PSUs
        are counted on them (``subpop=data[col].notna()`` instead keeps the
        incomplete rows' strata and PSUs in the variance, as R
        ``svymean(na.rm=TRUE)``). Linearisation designs only.

    Returns
    -------
    SurveyResult
        ``nobs`` is the number of rows that enter the estimate (Stata
        ``e(N_sub)`` under ``subpop``); ``nobs_design`` the number of rows
        of the design behind the variance, Stata ``e(N)`` (under
        ``subpop`` the rows of the strata with domain members).

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> n = 200
    >>> df = pd.DataFrame({
    ...     "income": rng.normal(50, 10, n),
    ...     "region": rng.integers(0, 4, n),   # strata
    ...     "psu_id": rng.integers(0, 20, n),  # clusters
    ...     "pw": rng.uniform(1.0, 3.0, n),    # sampling weights
    ... })
    >>> design = sp.svydesign(data=df, weights="pw", strata="region",
    ...                       cluster="psu_id", nest=True)
    >>> res = sp.svymean("income", design)
    >>> list(res.estimate.index)
    ['income']
    """
    if getattr(design, "is_replicate_design", False):
        from ._replicate_stats import rep_mean_total

        if missing != "error":
            raise MethodIncompatibility(
                "missing='drop' is available on linearisation designs only.",
                recovery_hint="Drop the incomplete rows before building the "
                "replicate design.",
            )
        return rep_mean_total(variables, design, alpha, subpop, total=False)
    var_names, vals = _resolve_vars(variables, design.data, "sp.svymean")
    design, subpop = _complete_case_design(design, vals, subpop, missing, "sp.svymean")
    var_names, vals = _resolve_vars(variables, design.data, "sp.svymean")
    dom = _domain_mask(design, subpop)
    _refuse_missing(vals, var_names, dom, "sp.svymean")
    w = design.weights if dom is None else design.weights * dom
    vals_d = vals if dom is None else np.where(dom[:, None], vals, 0.0)
    w_sum = w.sum()

    # Point estimates (domain rows only when subpop is given)
    means = np.array([np.sum(w * vals_d[:, j]) / w_sum for j in range(len(var_names))])

    # Linearised scores for the mean: z_i = w_i * (y_i - mean) / sum(w),
    # zero outside the domain
    scores = w[:, None] * (vals_d - means[None, :]) / w_sum

    V_full = _design_vcov(scores, design)
    design_var = np.diag(V_full)
    se = np.sqrt(design_var)

    if dom is None:
        deff_v = design_var / _deff_denominator(vals, w, deff, total=False)
    else:
        deff_v = np.full(len(var_names), np.nan)

    dof = _design_dof(design, dom, subpop_df)
    t_crit = sp_stats.t.ppf(1 - alpha / 2, df=dof)

    return SurveyResult(
        estimate=pd.Series(means, index=var_names),
        std_error=pd.Series(se, index=var_names),
        ci_lower=pd.Series(means - t_crit * se, index=var_names),
        ci_upper=pd.Series(means + t_crit * se, index=var_names),
        deff=pd.Series(deff_v, index=var_names),
        dof=dof,
        alpha=alpha,
        var_cov=V_full,
        nobs=int(design.n if dom is None else np.sum(dom)),
        nobs_design=_design_nobs(design, dom),
    )


def svytotal(
    variables: Union[str, List[str]],
    design: "SurveyDesign",
    alpha: float = 0.05,
    deff: str = "wor",
    subpop: Any = None,
    subpop_df: str = "stata",
    missing: str = "error",
) -> SurveyResult:
    """
    Survey-weighted total with design-corrected standard errors.

    Parameters
    ----------
    variables : str or list of str
    design : SurveyDesign or ReplicateDesign
        The design from :func:`sp.svydesign` (linearisation) or
        :func:`sp.svrepdesign` / :func:`sp.as_svrepdesign` (replicate
        weights: the statistic is recomputed with every replicate's
        weights, as R ``svymean`` on a ``svrepdesign``; DEFF is then not
        computed).
    alpha : float
        CIs use the t distribution with the design df (#PSU - #strata), as
        Stata ``svy:`` and R ``confint(..., df = degf(design))``; R's
        ``confint.svystat`` default is the normal quantile.
    deff : {"wor", "replace"}
        Denominator of the design effect: SRS without replacement with
        N = sum of weights (R ``deff=TRUE``; Stata ``estat effects`` when an
        fpc is declared) or with replacement (R ``deff="replace"``; Stata
        ``estat effects`` without fpc).

    subpop : str or bool array, optional
        Domain (subpopulation) estimation, as Stata ``svy, subpop()`` and R
        ``subset(design, ...)``: the estimate uses the domain rows, the
        variance the *whole* design (scores are zero outside the domain), so
        strata and PSUs without domain members still count. Filtering the
        data first would drop them and understate the variance.
        DEFF is not computed for domains (NaN).

    subpop_df : {"stata", "r"}, default "stata"
        Design df for a domain: strata without domain members are dropped;
        Stata then counts every PSU of the remaining strata, R
        ``degf(subset(...))`` only PSUs with a domain member.

    missing : {"error", "drop"}, default "error"
        Rows with a missing value in ``variables``. ``"error"`` refuses
        them. ``"drop"`` uses the complete cases, the default of Stata
        ``svy:``: the design is rebuilt on those rows, so strata and PSUs
        are counted on them (``subpop=data[col].notna()`` instead keeps the
        incomplete rows' strata and PSUs in the variance, as R
        ``svymean(na.rm=TRUE)``). Linearisation designs only.

    Returns
    -------
    SurveyResult
        ``nobs`` is the number of rows that enter the estimate (Stata
        ``e(N_sub)`` under ``subpop``); ``nobs_design`` the number of rows
        of the design behind the variance, Stata ``e(N)`` (under
        ``subpop`` the rows of the strata with domain members).

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> n = 200
    >>> df = pd.DataFrame({
    ...     "income": rng.normal(50, 10, n),
    ...     "region": rng.integers(0, 4, n),   # strata
    ...     "psu_id": rng.integers(0, 20, n),  # clusters
    ...     "pw": rng.uniform(1.0, 3.0, n),    # sampling weights
    ... })
    >>> design = sp.svydesign(data=df, weights="pw", strata="region",
    ...                       cluster="psu_id", nest=True)
    >>> res = sp.svytotal("income", design)
    >>> list(res.estimate.index)
    ['income']
    """
    if getattr(design, "is_replicate_design", False):
        from ._replicate_stats import rep_mean_total

        if missing != "error":
            raise MethodIncompatibility(
                "missing='drop' is available on linearisation designs only.",
                recovery_hint="Drop the incomplete rows before building the "
                "replicate design.",
            )
        return rep_mean_total(variables, design, alpha, subpop, total=True)
    var_names, vals = _resolve_vars(variables, design.data, "sp.svytotal")
    design, subpop = _complete_case_design(design, vals, subpop, missing, "sp.svytotal")
    var_names, vals = _resolve_vars(variables, design.data, "sp.svytotal")
    dom = _domain_mask(design, subpop)
    _refuse_missing(vals, var_names, dom, "sp.svytotal")
    w = design.weights if dom is None else design.weights * dom
    vals_d = vals if dom is None else np.where(dom[:, None], vals, 0.0)

    totals = np.array([(w * vals_d[:, j]).sum() for j in range(len(var_names))])

    # Linearised scores for total: z_i = w_i * y_i (zero outside the domain)
    scores = w[:, None] * vals_d

    V_full = _design_vcov(scores, design)
    design_var = np.diag(V_full)
    se = np.sqrt(design_var)

    if dom is None:
        deff_v = design_var / _deff_denominator(vals, w, deff, total=True)
    else:
        deff_v = np.full(len(var_names), np.nan)

    dof = _design_dof(design, dom, subpop_df)
    t_crit = sp_stats.t.ppf(1 - alpha / 2, df=dof)

    return SurveyResult(
        estimate=pd.Series(totals, index=var_names),
        std_error=pd.Series(se, index=var_names),
        ci_lower=pd.Series(totals - t_crit * se, index=var_names),
        ci_upper=pd.Series(totals + t_crit * se, index=var_names),
        deff=pd.Series(deff_v, index=var_names),
        dof=dof,
        alpha=alpha,
        var_cov=V_full,
        nobs=int(design.n if dom is None else np.sum(dom)),
        nobs_design=_design_nobs(design, dom),
    )


def svyglm(
    formula: str,
    design: "SurveyDesign",
    family: str = "gaussian",
    alpha: float = 0.05,
    dof: str = "design",
    subpop: Any = None,
    subpop_df: str = "stata",
) -> SurveyResult:
    """
    Survey-weighted generalised linear model.

    Fits WLS (for gaussian family) or weighted IRLS (for binomial/poisson)
    and computes design-corrected standard errors via the sandwich estimator.

    Parameters
    ----------
    formula : str
        ``"y ~ x1 + x2"`` style formula.
    design : SurveyDesign or ReplicateDesign
        The design from :func:`sp.svydesign` (sandwich over strata / PSUs)
        or :func:`sp.svrepdesign` / :func:`sp.as_svrepdesign` (the model is
        refitted with every replicate's weights, as R ``svyglm`` on a
        ``svrepdesign``; df are the design's, the rank of the replicate
        weights minus one).
    family : str
        ``"gaussian"``, ``"binomial"`` (logistic), or ``"poisson"``.
        Canonical links; the sandwich is ``A^{-1} B A^{-1}`` with
        ``A = X' diag(w V(mu)) X`` and ``B`` the design covariance of the
        score totals ``w (y - mu) x`` (the linearisation sandwich of a
        design-weighted estimating equation).
    alpha : float
    dof : {"design", "residual"}
        Degrees of freedom for t statistics, p-values and CIs.
        ``"design"`` (default): #PSU - #strata, as Stata ``svy:``.
        ``"residual"``: #PSU - #strata + 1 - #coefficients, as R
        ``summary.svyglm`` / ``confint.svyglm``.

    subpop : str or bool array, optional
        Domain (subpopulation) estimation, as Stata ``svy, subpop()`` and R
        ``subset(design, ...)``: the estimate uses the domain rows, the
        variance the *whole* design (scores are zero outside the domain), so
        strata and PSUs without domain members still count. Filtering the
        data first would drop them and understate the variance.
        Rows with a missing formula variable are treated the same way
        (outside the domain), as R ``svyglm``'s ``na.action`` does.

    subpop_df : {"stata", "r"}, default "stata"
        Design df for a domain: strata without domain members are dropped;
        Stata then counts every PSU of the remaining strata, R
        ``degf(subset(...))`` only PSUs with a domain member.

    Returns
    -------
    SurveyResult
        The regression coefficients. ``nobs`` is the number of rows that enter the estimate: the complete
        cases in the domain, Stata ``e(N_sub)`` under ``subpop``.
        ``nobs_design`` is the number of rows of the design behind the
        variance (under ``subpop`` every row of the strata with domain
        members): Stata ``e(N)`` when no formula variable is missing
        (Stata drops rows with a missing variable from ``e(N)``; here they
        stay in the design with zero scores, as in R).

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> n = 200
    >>> df = pd.DataFrame({
    ...     "income": rng.normal(50, 10, n),
    ...     "age": rng.integers(20, 65, n),
    ...     "region": rng.integers(0, 4, n),   # strata
    ...     "psu_id": rng.integers(0, 20, n),  # clusters
    ...     "pw": rng.uniform(1.0, 3.0, n),    # sampling weights
    ... })
    >>> design = sp.svydesign(data=df, weights="pw", strata="region",
    ...                       cluster="psu_id", nest=True)
    >>> res = sp.svyglm("income ~ age", design)
    >>> list(res.estimate.index)
    ['Intercept', 'age']
    """
    from patsy import dmatrices

    # pandas >= 3.0 string columns are StringDtype, which patsy cannot sniff.
    from ..core._formula_dtypes import formula_factor_codes
    from ..core._formula_missing import undecided_rows
    from ..core.utils import (
        _coerce_string_extension_dtypes,
        formula_eval_env,
        r_formula_idioms,
    )

    _text = r_formula_idioms(formula)
    _data = _coerce_string_extension_dtypes(design.data, _text, undecided="keep")
    # Positions, not labels: a repeated index label (pd.concat without
    # ignore_index) cannot be looked up, and the design is positional.
    _data = _data.reset_index(drop=True)
    y_df, X_df = dmatrices(
        r_formula_idioms(formula),
        data=_data,
        eval_env=formula_eval_env(),
        return_type="dataframe",
    )
    # Rows patsy kept (complete cases), intersected with the domain; the
    # rest of the design contributes zero scores but keeps its PSUs.
    pos = np.asarray(X_df.index, dtype=np.intp)
    undecided = undecided_rows(_data, formula_factor_codes(_text))
    if undecided is not None:  # I(x > 0) with x missing
        known = ~undecided[pos]
        pos = pos[known]
        y_df, X_df = y_df.iloc[known], X_df.iloc[known]
    dom = _domain_mask(design, subpop)
    if dom is not None:
        keep = dom[pos]
        pos = pos[keep]
        y_df, X_df = y_df.iloc[keep], X_df.iloc[keep]
    y = y_df.values.ravel()
    X = X_df.values
    w = design.weights[pos]
    var_names = list(X_df.columns)
    # A dependent regressor (all the dummies of a category next to the
    # constant) made the bread singular: least squares picked the minimum
    # norm solution and the sandwich returned nan or a wrong standard error.
    from ..core._collinear import drop_collinear

    X, var_names, _omitted, _ = drop_collinear(
        np.asarray(X, dtype=float),
        var_names,
        "svyglm",
        formula=r_formula_idioms(formula),
        design_info=getattr(X_df, "design_info", None),
    )
    n, k = X.shape
    if family == "binomial" and not np.all((y >= 0) & (y <= 1)):
        raise MethodIncompatibility(
            "svyglm(family='binomial'): the outcome must lie in [0, 1] (a 0/1 "
            f"indicator or a proportion); it ranges over [{y.min():g}, "
            f"{y.max():g}].",
            recovery_hint="Recode the outcome to 0/1 (e.g. y - 1 for 1/2 coding).",
        )
    if family == "poisson" and np.any(y < 0):
        raise MethodIncompatibility(
            "svyglm(family='poisson'): the outcome has negative values.",
            recovery_hint="Use family='gaussian', or check the outcome.",
            diagnostics={"n_negative": int((y < 0).sum())},
        )
    model_info = _glm_model_info(formula, family, y_df, design, pos)
    if getattr(design, "is_replicate_design", False):
        from ._replicate_stats import rep_glm

        rep = rep_glm(y, X, var_names, pos, design, family, alpha, dof, dom)
        rep.model_info = model_info
        return rep

    if family == "gaussian":
        params, working_residuals = _wls_fit(y, X, w)
        var_mu = np.ones(n)
    elif family in ("binomial", "poisson"):
        params, working_residuals, var_mu = _irls_fit(y, X, w, family=family)
    else:
        raise ValueError(
            f"Unknown family: {family}. Use 'gaussian', 'binomial', or 'poisson'."
        )

    # Linearisation sandwich: bread = (X' diag(w V(mu)) X)^{-1},
    # score contributions z_i = w_i (y_i - mu_i) x_i (canonical link).
    scores_used = w[:, None] * working_residuals[:, None] * X
    scores = np.zeros((design.n, k))
    scores[pos] = scores_used
    bread = np.linalg.inv((X * (w * var_mu)[:, None]).T @ X)
    vcov = bread @ _design_vcov(scores, design) @ bread
    se = np.sqrt(np.diag(vcov))

    # Design effect of each coefficient: the design variance over the
    # model-based variance of the same weighted fit, ``bread * phi`` with
    # the Pearson dispersion ``phi = sum w (y - mu)^2 / V(mu) / (n - k)``
    # (R ``svyglm(deff = TRUE)``). Not defined for a domain fit, whose
    # model-based variance would be that of the subsample.
    deff_v = np.full(k, np.nan)
    if dom is None and n > k:
        with np.errstate(divide="ignore", invalid="ignore"):
            phi = float(np.sum(w * working_residuals**2 / var_mu) / (n - k))
            deff_v = np.diag(vcov) / (np.diag(bread) * phi)
        deff_v = np.where(np.isfinite(deff_v), deff_v, np.nan)

    dof_v = _design_dof(design, dom, subpop_df)
    if dof == "residual":
        dof_v = dof_v + 1 - k
    elif dof != "design":
        raise MethodIncompatibility(f"dof must be 'design' or 'residual'; got {dof!r}")
    t_crit = sp_stats.t.ppf(1 - alpha / 2, df=dof_v)
    estimates = pd.Series(params, index=var_names)
    se_s = pd.Series(se, index=var_names)

    return SurveyResult(
        estimate=estimates,
        std_error=se_s,
        ci_lower=estimates - t_crit * se_s,
        ci_upper=estimates + t_crit * se_s,
        deff=pd.Series(deff_v, index=var_names),
        dof=dof_v,
        alpha=alpha,
        var_cov=vcov,
        nobs=int(len(pos)),
        nobs_design=_design_nobs(design, dom),
        model_info=model_info,
    )


_GLM_LINKS = {"gaussian": "identity", "binomial": "logit", "poisson": "log"}


def _glm_model_info(
    formula: str, family: str, y_df: pd.DataFrame, design: Any, pos: np.ndarray
) -> Dict[str, Any]:
    """The record ``sp.margins`` reads off an svyglm fit.

    Without the link, margins after a binomial fit differentiated the
    linear index (the logit coefficient, 0.037, for Stata's 0.0084).
    """
    if family not in _GLM_LINKS:
        raise ValueError(
            f"Unknown family: {family}. Use 'gaussian', 'binomial', or 'poisson'."
        )
    wcol = getattr(design, "_weight_col", None)
    weights: Any = (
        wcol
        if isinstance(wcol, str) and wcol != "__weight__"
        else np.asarray(design.weights, dtype=float)[pos]
    )
    dep = y_df.columns[0] if y_df.shape[1] == 1 else None
    replicate = bool(getattr(design, "is_replicate_design", False))
    return {
        "family": family,
        "link": _GLM_LINKS[family],
        "formula": formula,
        "dependent_var": dep if isinstance(dep, str) else None,
        "weights": weights,
        "nobs": int(len(pos)),
        "survey_design": {
            "variance": "replicate" if replicate else "linearized",
            "weights": wcol,
        },
    }


# ====================================================================== #
#  Internal fitting helpers
# ====================================================================== #


def _wls_fit(
    y: np.ndarray,
    X: np.ndarray,
    w: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Weighted least squares.  Returns (params, residuals)."""
    W = np.sqrt(w)
    Xw = X * W[:, None]
    yw = y * W
    params = _lstsq(Xw, yw, rcond=None)[0]
    residuals = y - X @ params
    return params, residuals


def _irls_fit(
    y: np.ndarray,
    X: np.ndarray,
    w: np.ndarray,
    family: str,
    max_iter: int = 100,
    tol: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Iteratively Re-weighted Least Squares for canonical-link GLM families.

    Returns ``(params, y - mu, V(mu))`` at the solution; ``V(mu)`` is the
    variance function, which for a canonical link is also d mu / d eta.
    Converges on the relative change in the weighted deviance (R
    ``glm.control`` criterion) at a tighter default tolerance.
    """
    n, k = X.shape
    beta = np.zeros(k)

    def _mu_var(eta: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if family == "binomial":
            mu = 1 / (1 + np.exp(-eta))
            mu = np.clip(mu, 1e-10, 1 - 1e-10)
            return mu, mu * (1 - mu)
        if family == "poisson":
            mu = np.exp(np.clip(eta, -20, 20))
            return mu, mu
        raise ValueError(f"Unknown family: {family}")

    def _dev(mu: np.ndarray) -> float:
        if family == "binomial":
            return float(-2 * np.sum(w * (y * np.log(mu) + (1 - y) * np.log(1 - mu))))
        with np.errstate(divide="ignore", invalid="ignore"):
            ylog = np.where(y > 0, y * np.log(y / mu), 0.0)
        return float(2 * np.sum(w * (ylog - (y - mu))))

    # The estimates do not depend on the scale of the weights; normalise
    # them to mean one so the starting values and the deviance criterion
    # do not either.  With raw sampling weights in the thousands, the old
    # start ``(w y + 0.5) / (w + 1)`` put every mu within 1e-4 of 0 or 1,
    # |eta| ~ 10, and the first step diverged to |beta| ~ 1e10 with only
    # an overflow warning (Mitchell, NHANES II ``svy: logit``).
    w = np.asarray(w, dtype=float)
    w_mean = float(np.mean(w)) if w.size else 1.0
    w = w / w_mean if w_mean > 0 else w
    if family == "binomial":
        mu = (w * y + 0.5) / (w + 1)
        eta = np.log(mu / (1 - mu))
    else:
        mu = y + 0.1
        eta = np.log(mu)
    dev_old = np.inf
    converged = False
    for _ in range(max_iter):
        mu, var_mu = _mu_var(eta)
        z = eta + (y - mu) / var_mu
        W = np.sqrt(w * var_mu)
        beta = _lstsq(X * W[:, None], z * W, rcond=None)[0]
        eta = X @ beta
        dev = _dev(_mu_var(eta)[0])
        if abs(dev - dev_old) / (abs(dev) + 0.1) < tol:
            converged = True
            break
        dev_old = dev
    eta_hat = X @ beta
    if family == "binomial" and np.all(np.isfinite(eta_hat)):
        # A fitted probability at the clip (1e-10 from 0 or 1) means the
        # likelihood has no finite maximum: complete or quasi-complete
        # separation.  The relative-deviance rule then "converges" with
        # the coefficients drifting off to infinity.
        if np.any(np.abs(eta_hat) > -np.log(1e-10) - 1e-9):
            raise ConvergenceFailure(
                "svyglm(family='binomial'): some fitted probabilities are 0 or "
                "1 (complete or quasi-complete separation); the estimates do "
                "not exist.",
                recovery_hint="Find the regressor that predicts the outcome "
                "perfectly and drop it, or drop the observations it predicts "
                "(Stata's logit does the latter).",
            )
    if not converged or not np.all(np.isfinite(beta)):
        raise ConvergenceFailure(
            f"svyglm(family={family!r}): IRLS did not converge in {max_iter} "
            "iterations (the estimates may be infinite: complete separation, "
            "or a category with no variation in the outcome).",
            recovery_hint="Check for separation (a regressor that predicts the "
            "outcome perfectly) and drop or merge the offending categories.",
        )

    mu, var_mu = _mu_var(X @ beta)
    return beta, y - mu, var_mu
