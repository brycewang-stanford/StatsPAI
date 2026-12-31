"""
Local polynomial RD estimation with robust bias-corrected inference.

Implements the methodology of Calonico, Cattaneo, and Titiunik (2014) for
sharp and fuzzy regression discontinuity designs, with MSE-optimal bandwidth
selection and robust bias-corrected confidence intervals.

References
----------
Calonico, S., Cattaneo, M.D. and Titiunik, R. (2014).
"Robust Nonparametric Confidence Intervals for Regression-Discontinuity
Designs." *Econometrica*, 82(6), 2295-2326. [@calonico2014robust]

Imbens, G. and Kalyanaraman, K. (2012).
"Optimal Bandwidth Choice for the Regression Discontinuity Estimator."
*Review of Economic Studies*, 79(3), 933-959. [@imbens2012optimal]
"""

import warnings
from math import factorial
from typing import Any, Dict, List, Literal, Optional, Tuple, Union

import numpy as np
import pandas as pd

from .._aliases import accepts_aliases
from .._deferred import stats
from .._input_validation import (
    MissingPolicy,
    check_columns,
    checks_input,
    missing_named_columns,
    require_finite,
    weight_rule,
)
from ..core._call_record import records_call
from ..core._linalg import lstsq as _lstsq
from ..core._linalg import pinv as _pinv
from ..core.results import CausalResult
from ..exceptions import (
    AssumptionWarning,
    ColumnNotFound,
    ConvergenceFailure,
    DataInsufficient,
    IdentificationFailure,
    MethodIncompatibility,
    NumericalInstability,
)

Bandwidth = Union[float, Tuple[float, float]]


def _check_rd_columns(
    data: pd.DataFrame, columns: Dict[str, Any], function: str = "sp.rdrobust"
) -> None:
    """Raise ``ColumnNotFound`` (with did-you-mean) for absent columns."""
    missing = missing_named_columns(columns, data.columns)
    if missing:
        raise ColumnNotFound.from_missing(
            missing,
            list(data.columns),
            context=function,
            extra_diagnostics={"missing_column": next(iter(missing.values()))},
        )


def _require_dataframe(value: Any, name: str) -> pd.DataFrame:
    if not isinstance(value, pd.DataFrame):
        raise MethodIncompatibility(
            f"`{name}` must be a pandas DataFrame.",
            diagnostics={name: value.__class__.__name__},
        )
    if value.empty:
        raise DataInsufficient(f"`{name}` is empty.", diagnostics={name: len(value)})
    return value


def _require_column_name(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise MethodIncompatibility(
            f"`{name}` must be a non-empty column name.",
            diagnostics={name: repr(value)},
        )
    return value


def _require_string_option(value: Any, name: str) -> str:
    if not isinstance(value, str):
        raise MethodIncompatibility(
            f"`{name}` must be a string option.",
            diagnostics={name: repr(value)},
        )
    out = value.lower().strip()
    if not out:
        raise MethodIncompatibility(
            f"`{name}` must be a non-empty string option.",
            diagnostics={name: repr(value)},
        )
    return out


def _require_finite_float(value: Any, name: str) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise MethodIncompatibility(
            f"`{name}` must be a finite number.",
            diagnostics={name: repr(value)},
        )
    try:
        out = float(value)
    except (TypeError, ValueError) as exc:
        raise MethodIncompatibility(
            f"`{name}` must be a finite number.",
            diagnostics={name: repr(value)},
        ) from exc
    if not np.isfinite(out):
        raise MethodIncompatibility(
            f"`{name}` must be finite.",
            diagnostics={name: out},
        )
    return out


def _require_open_unit_float(value: Any, name: str) -> float:
    out = _require_finite_float(value, name)
    if not 0.0 < out < 1.0:
        raise MethodIncompatibility(
            f"`{name}` must be in (0, 1).",
            diagnostics={name: out},
        )
    return out


def _require_nonnegative_float(value: Any, name: str) -> float:
    out = _require_finite_float(value, name)
    if out < 0.0:
        raise MethodIncompatibility(
            f"`{name}` must be non-negative.",
            diagnostics={name: out},
        )
    return out


def _require_positive_float(value: Any, name: str) -> float:
    out = _require_finite_float(value, name)
    if out <= 0.0:
        raise MethodIncompatibility(
            f"`{name}` must be strictly positive.",
            diagnostics={name: out},
        )
    return out


def _require_bandwidth(value: Any, name: str) -> Any:
    """A positive bandwidth, or a ``(left, right)`` pair of them.

    The signature (and the estimator below) accept asymmetric bandwidths,
    e.g. ``h`` and ``b`` from ``rdbwselect(bwselect='msetwo')``; the scalar
    check used to reject every tuple.
    """
    if isinstance(value, (tuple, list, np.ndarray)) and not isinstance(value, str):
        vals = list(np.asarray(value, dtype=object).ravel())
        if len(vals) != 2:
            raise MethodIncompatibility(
                f"`{name}` must be a positive number or a (left, right) pair.",
                diagnostics={name: repr(value)},
            )
        left = _require_positive_float(vals[0], f"{name}[0]")
        right = _require_positive_float(vals[1], f"{name}[1]")
        return (left, right)
    return _require_positive_float(value, name)


def _require_int_at_least(value: Any, name: str, minimum: int) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise MethodIncompatibility(
            f"`{name}` must be an integer >= {minimum}.",
            diagnostics={name: repr(value), "minimum": minimum},
        )
    try:
        out = int(value)
    except (TypeError, ValueError) as exc:
        raise MethodIncompatibility(
            f"`{name}` must be an integer >= {minimum}.",
            diagnostics={name: repr(value), "minimum": minimum},
        ) from exc
    if out != value or out < minimum:
        raise MethodIncompatibility(
            f"`{name}` must be an integer >= {minimum}.",
            diagnostics={name: repr(value), "minimum": minimum},
        )
    return out


def _coerce_column_list(
    value: Any, name: str, *, allow_empty: bool = False
) -> List[str]:
    if isinstance(value, str):
        out = [value]
    else:
        try:
            out = list(value)
        except TypeError as exc:
            raise MethodIncompatibility(
                f"`{name}` must be a column name or list of column names.",
                diagnostics={name: repr(value)},
            ) from exc
    if not allow_empty and not out:
        raise MethodIncompatibility(
            f"`{name}` must contain at least one column name.",
            diagnostics={name: out},
        )
    bad = [c for c in out if not isinstance(c, str) or not c]
    if bad:
        raise MethodIncompatibility(
            f"`{name}` must contain only non-empty string column names.",
            diagnostics={name: out, "invalid_columns": bad},
        )
    return out


def _coerce_optional_column_list(value: Any, name: str) -> Optional[List[str]]:
    if value is None:
        return None
    return _coerce_column_list(value, name, allow_empty=True)


def _rdrobust_bayes_engine(
    data: pd.DataFrame,
    *,
    y: str,
    x: str,
    c: float,
    fuzzy: Optional[str],
    deriv: int,
    p: int,
    q: Optional[int],
    kernel: str,
    bwselect: str,
    h: Optional[Bandwidth],
    b: Optional[Bandwidth],
    rho: Optional[float],
    covs: Optional[List[str]],
    cluster: Optional[str],
    donut: float,
    weights: Optional[str],
    bootstrap: Optional[str],
    alpha: float,
    random_state: Optional[int],
) -> "CausalResult":
    """Route ``rdrobust(..., engine='bayes')`` to the Bayesian sharp-RD path.

    The Bayesian estimator (:func:`statspai.bayes.bayes_rd`) is a sharp-RD
    local-polynomial model with priors on the jump; it has no analogue for the
    bias-correction / kernel / bandwidth-selection machinery, fuzzy IV, RKD,
    covariates, clustering, weights, or bootstrap. Rather than silently drop
    those options we fail loud and point to the right tool, then forward the
    shared arguments with sensible NUTS defaults. For full prior / sampler
    control, call ``sp.bayes_rd`` directly.
    """
    _unsupported = []
    if fuzzy is not None:
        _unsupported.append("fuzzy (use sp.bayes_fuzzy_rd)")
    if deriv != 0:
        _unsupported.append("deriv!=0 / RKD (use engine='ols')")
    if q is not None:
        _unsupported.append("q (bias-correction order)")
    if b is not None:
        _unsupported.append("b (bias bandwidth)")
    if rho is not None:
        _unsupported.append("rho")
    if covs is not None:
        _unsupported.append("covs")
    if cluster is not None:
        _unsupported.append("cluster")
    if weights is not None:
        _unsupported.append("weights")
    if bootstrap is not None:
        _unsupported.append("bootstrap")
    if donut:
        _unsupported.append("donut")
    if kernel != "triangular":
        _unsupported.append("kernel (bayes_rd uses a uniform-window prior fit)")
    if bwselect != "mserd":
        _unsupported.append("bwselect (bayes_rd takes a fixed bandwidth=)")
    if _unsupported:
        raise ValueError(
            "engine='bayes' does not support these rdrobust options: "
            + ", ".join(_unsupported)
            + ". Drop them, or use engine='ols' / call sp.bayes_rd directly."
        )

    # Bandwidth: bayes_rd accepts a fixed numeric window only. A string here
    # (a bwselect alias passed via h=) has no Bayesian analogue.
    bandwidth: Optional[float]
    if h is None:
        bandwidth = None
    elif isinstance(h, (int, float)) and not isinstance(h, bool):
        bandwidth = float(h)
    else:
        raise ValueError(
            "engine='bayes' needs a numeric h= (fixed bandwidth) or h=None; "
            f"got h={h!r}. Data-driven bandwidth selection is OLS-only."
        )

    from ..bayes import bayes_rd

    kwargs = {
        "data": data,
        "y": y,
        "running": x,
        "cutoff": float(c),
        "poly": int(p),
        "hdi_prob": 1.0 - float(alpha),
    }
    if bandwidth is not None:
        kwargs["bandwidth"] = bandwidth
    if random_state is not None:
        kwargs["random_state"] = int(random_state)
    return bayes_rd(**kwargs)


# ======================================================================
# Public API
# ======================================================================


@records_call("rdrobust")
@accepts_aliases(
    _strict=True,
    running="x",
    cutoff="c",
    covariates="covs",
    controls="covs",
    seed="random_state",
)
@checks_input("rdrobust", outcome=("y",))
def rdrobust(
    data: pd.DataFrame,
    y: str,
    x: str,
    c: float = 0,
    fuzzy: Optional[str] = None,
    deriv: int = 0,
    p: Optional[int] = None,
    q: Optional[int] = None,
    kernel: str = "triangular",
    bwselect: str = "mserd",
    h: Optional[Bandwidth] = None,
    b: Optional[Bandwidth] = None,
    rho: Optional[float] = None,
    covs: Optional[List[str]] = None,
    cluster: Optional[str] = None,
    vce: str = "nn",
    donut: float = 0,
    weights: Optional[str] = None,
    alpha: float = 0.05,
    bootstrap: Optional[str] = None,
    n_boot: int = 999,
    random_state: Optional[int] = None,
    warn_mass_points: bool = True,
    warn_weak_first_stage: bool = True,
    manipulation_test: bool = True,
    engine: str = "ols",
    masspoints: str = "adjust",
    scalepar: float = 1.0,
    *,
    missing: MissingPolicy = "drop",
    nnmatch: int = 3,
    scaleregul: float = 1.0,
    bwcheck: Optional[int] = None,
    bwrestrict: bool = True,
    stdvars: bool = False,
    rdrobust_version: Optional[str] = None,
) -> CausalResult:
    """
    Local polynomial RD estimation with robust bias-corrected inference.

    Supports sharp RD, fuzzy RD, regression kink design (RKD), and
    donut-hole RD through a unified interface.

    Parameters
    ----------
    data : pd.DataFrame
        Input dataset.
    y : str
        Outcome variable name.
    x : str
        Running variable name.
    c : float, default 0
        RD cutoff value.
    fuzzy : str, optional
        Treatment variable for fuzzy RD (IV at the cutoff).
    deriv : int, default 0
        Derivative of the regression function to estimate.
        0 = standard RD (jump in level), 1 = regression kink design
        (change in slope). See Card & Lee (2008).
    p : int, optional
        Polynomial order for point estimation. Defaults to 1 (local
        linear) for ``deriv=0`` and to ``deriv + 1`` otherwise -- R
        ``rdrobust``'s rule. An explicit ``p`` is used as given and must
        satisfy ``p >= deriv``.
    q : int, optional
        Polynomial order for bias correction (default p + 1).
    kernel : str, default 'triangular'
        Kernel function: 'triangular', 'uniform', or 'epanechnikov'.
    bwselect : str, default 'mserd'
        Bandwidth selection method:
        - 'mserd'    : MSE-optimal, common bandwidth (default)
        - 'msetwo'   : MSE-optimal, separate left/right
        - 'cerrd'    : CER-optimal, common (Calonico-Cattaneo-Farrell 2020)
        - 'certwo'   : CER-optimal, separate left/right
        - 'msesum'   : MSE-optimal, common, for the sum of the two sides
        - 'msecomb1' : min(mserd, msesum)
        - 'msecomb2' : median(msetwo, mserd, msesum), side by side
        - 'cersum', 'cercomb1', 'cercomb2' : the CER-optimal counterparts
          (``sp.rdbwselect`` documents the full menu)
        - 'cct'      : delegate to the official ``rdrobust`` Python port
                       (the method authors' code); requires the optional
                       ``statspai[rd-cct]`` extra. The native default
                       already matches R ``rdrobust``.
    h : float, optional
        Manual bandwidth for estimation (overrides bwselect).
    b : float, optional
        Manual bandwidth for bias correction (default = ``h``, i.e.
        ``rho = 1``).  When supplied alongside ``rho``, raises an
        error.
    rho : float, optional
        Ratio ``h/b`` for the bias-correction bandwidth, following
        Calonico, Cattaneo & Farrell (2018, *Journal of the American
        Statistical Association* 113(522), 767-779).  When supplied,
        ``b = h / rho``.  Common choices: ``rho=1`` (default, no
        oversmoothing), ``rho=0.5–1`` (mild oversmoothing reduces CI
        length).  Mutually exclusive with explicit ``b``.

        .. note::
           The "Robust" row is ``μ̂_p(h) − bias(b)`` with its robust
           variance for any ``h`` and ``b``, as in R ``rdrobust(h=, b=)``;
           with ``b = h`` it equals the order-``(p+1)`` fit at ``h``.
    covs : list of str, optional
        Covariate names for covariate-adjusted RD estimation.
        Covariates are included in the local polynomial regression
        (not just partialled out), following Calonico et al. (2019).
    cluster : str, optional
        Cluster variable for standard errors.  Note that clustering is not
        confined to inference: it enters the ``V`` term of the bandwidth
        cascade, so ``h`` and ``b`` move as well.
    vce : {'nn', 'hc0', 'hc1', 'hc2', 'hc3', 'cr1', 'cr2', 'cr3'}, default 'nn'
        Variance estimator, matching R ``rdrobust``'s argument of the same
        name.  ``'nn'`` uses nearest-neighbour residuals (``nnmatch=3``);
        the ``hc*`` family uses regression residuals with the usual
        heteroskedasticity corrections.

        Supplying ``cluster`` promotes ``'nn'``/``'hc0'``/``'hc1'`` to R's
        ``'cr1'``, whose residuals are ``hc1``'s -- nearest-neighbour
        differencing removes exactly the within-cluster correlation a
        clustered variance exists to capture, and pairing the two
        understates the SE by roughly 10x.  This mirrors R, which makes the
        same substitution.  With ``cluster``, ``'hc2'`` / ``'hc3'`` are R
        4.0.0's ``'cr2'`` / ``'cr3'`` (Bell-McCaffrey and jackknife
        leverage corrections of each cluster's residuals, no small-sample
        factor; a warning says so), and ``'cr1'`` / ``'cr2'`` / ``'cr3'``
        may be named directly; without ``cluster`` they fall back to
        ``'hc1'`` / ``'hc2'`` / ``'hc3'`` with a warning, as in R.
        Stata's spellings ``'cluster v'`` and ``'nncluster v'`` (also
        inside ``'vce(...)'``) are read as ``cluster='v'`` with that
        variance.
    donut : float, default 0
        Donut-hole radius: observations with |x - c| <= donut are
        excluded. Useful when manipulation near the cutoff is suspected.
    weights : str, optional
        Column of non-negative observation weights, as R
        ``rdrobust(weights=)``: they multiply the kernel weights in every
        local regression -- all three stages of the bandwidth selector,
        the conventional and bias-corrected fits, and the sandwich
        variance. Rows with zero weight drop out of the windows, but they
        stay in the steps of the bandwidth selector that do not use the
        weights, as in R. Stata removes them first: pass the rows with
        a positive weight for its bandwidths and N. Rows with a
        missing weight are removed with the other incomplete cases.
        Supported on the default CCT path and on ``bwselect='cct'``; not
        with ``bootstrap='rbc'``.
    alpha : float, default 0.05
        Significance level for confidence intervals.
    bootstrap : {'rbc', None}, default None
        If ``'rbc'``, augment the output with a robust-bias-corrected
        percentile bootstrap CI following
        Cavaliere, Gonçalves, Nielsen & Zanelli (arXiv:2512.00566, 2025).  The rbc
        bootstrap studentises the bias-corrected statistic using the
        robust variance and resamples observations within the estimation
        bandwidth.  Empirically produces CIs ~15–20% shorter than the
        analytic robust CI at the same coverage (Table 3, Cavaliere et
        al. 2025).
    n_boot : int, default 999
        Number of bootstrap replicates when ``bootstrap='rbc'``.
    random_state : int, optional
        Seed for the rbc bootstrap.
    warn_mass_points : bool, default True
        If ``True``, emit a ``UserWarning`` when the running variable
        has fewer than 30 distinct values, recommending
        :func:`rd_discrete` (Kolesár & Rothe 2018) for honest inference.
    masspoints : {'adjust', 'check', 'off'}, default 'adjust'
        R ``rdrobust(masspoints=)``, for the data-driven bandwidth. When 20%
        or more of either side's observations are tied, ``'adjust'`` uses
        the count of unique running-variable values in the reference
        bandwidth and floors the pilot bandwidth at the 10th unique value
        from the cutoff; ``'check'`` only warns; ``'off'`` treats the data
        as continuous. The shares are in ``model_info['masspoints']``.
    scalepar : float, default 1.0
        Multiply the estimate, its standard errors and its confidence
        limits by this constant (``rdrobust``'s ``scalepar``). The use is
        the sharp regression kink design: with ``deriv=1`` the estimate is
        the change in the slope of the outcome, and dividing it by the
        known change in the slope of the policy rule gives the effect of
        the policy variable, so pass ``scalepar = 1 / (kink in the rule)``.
        Not available with ``bwselect='cct'``, ``engine='bayes'`` or
        ``bootstrap=``.
    warn_weak_first_stage : bool, default True
        If ``True`` and ``fuzzy`` is set, emit a ``UserWarning`` when
        the first-stage discontinuity F-statistic is below 10,
        recommending the bias-aware fuzzy CI of Noack & Rothe (2024)
        and the ITT report of Kaliski-Keane-Neal (2025).
    engine : {'ols', 'bayes'}, default 'ols'
        Inference backend for the same sharp-RD design. ``'ols'`` (default)
        is the frequentist CCT local-polynomial estimator described above.
        ``'bayes'`` routes to :func:`statspai.bayes.bayes_rd` (priors on the
        jump, full posterior + HDI; requires the ``bayes`` extra) and returns
        a :class:`~statspai.bayes.BayesianCausalResult`. Bias-correction,
        kernel / bandwidth-selection, fuzzy, RKD, covariate, cluster, weight
        and bootstrap options are OLS-only — setting them with
        ``engine='bayes'`` raises. For full prior / sampler control call
        ``sp.bayes_rd`` directly.
    missing : {'drop', 'raise'} or dict, default 'drop'
        Rows with a missing value in a column the call uses (outcome,
        regressors, weights, cluster). ``'drop'`` deletes them listwise and
        reports the count; ``'raise'`` refuses the data with a
        ``DataInsufficient`` that names each column and its count.
        A dict sets the rule per role, e.g. ``{'response': 'raise',
        'predictors': 'drop'}``: ``'response'`` is the outcome,
        ``'predictors'`` every other column the call uses (weights and
        cluster included), and a role left out is ``'drop'``.
    nnmatch : int, default 3
        Minimum number of neighbours for the nearest-neighbour variance
        (``vce='nn'``), in the bandwidth selector and in the standard
        errors; ``rdrobust``'s ``nnmatch`` (Stata: ``vce(nn #)``). Ties at
        the last neighbour's distance are all used.
    scaleregul : float, default 1.0
        Scale of the regularisation term in the denominator of the
        bandwidth selectors; ``0`` removes the term (wider bandwidths).
    bwcheck : int, optional
        Widen the preliminary bandwidths of the selector so that they hold
        at least this many distinct values of the running variable on each
        side. ``masspoints='adjust'`` sets 10 by itself when it detects mass
        points. A bandwidth passed as ``h=`` is not changed.
    bwrestrict : bool, default True
        Cap the selected bandwidths at the range of the running variable.
    stdvars : bool, default False
        Divide the outcome and the centred running variable by their
        standard deviations before selecting the bandwidth and scale the
        bandwidth back. The selectors are scale equivariant, so this
        guards against overflow and underflow with a score of very large or
        very small magnitude. On a score with ties it also decides which
        neighbours are tied in the nearest-neighbour variance: under
        ``rdrobust_version='4.0.0'`` the distances are measured on the score
        divided by R's ``sd()`` of the sorted score, and the estimate is
        computed on that quotient multiplied back, as R does. Mass-point
        counts stay on the original score. ``False`` is the default of R
        ``rdrobust`` 4.0.0; from 4.1.1 / Stata 11.1.1 the reference
        packages default to on.
    rdrobust_version : {'4.0.0', '4.1.1', '4.1.4'}, optional
        Release of the reference package whose numerical conventions are
        followed. Not given, it is ``'4.0.0'``; StatsPAI 2.0 changes that to
        ``'4.1.4'``, the current release, and until then a call that relies
        on the default warns when the score has repeated values. ``'4.0.0'`` (R; Stata 10.0.0, Python 2.0.0) is today's default.
        Track A modules 06 / 88 / 89 follow ``'4.1.1'`` against R rdrobust
        4.1.3 and Stata 11.1.1 since 2026-12-16. ``'4.1.1'`` (R; Stata
        11.1.1, Python 2.1.1, October 2026; those numbers are accepted too)
        pads the first preliminary bandwidth and the ``bwcheck`` bound by
        ``1 + sqrt(machine epsilon)``, so that the observation that sets
        them keeps a positive kernel weight, and treats nearest-neighbour
        distances within that relative tolerance as tied. On a continuous
        score, selected bandwidths move by about 1e-7 to 1e-5 in relative
        terms, more when the estimate is close to zero. On a score with
        mass points (many observations at the same value, so many tied
        nearest-neighbour distances) the change is of order 1e-3: on the
        U.S. House elections vote-margin data (6,558 races, 4,689 distinct
        margins), h moves from 0.1356263 to 0.1352985 (2.4e-3 relative),
        the bias-corrected estimate by 1e-3 and, with
        ``h=`` fixed, the ``vce='nn'`` standard error by 1.9e-3. With
        ``h=`` given only ``vce='nn'`` on a score with ties or near-ties is
        affected. Pick the release that matches the reference you compare
        with; neither is more correct.

        ``'4.1.4'`` (R; Python 2.1.3 and later, December 2026) is
        ``'4.1.1'`` with one change: the small-sample factor of the
        *conventional* standard error under ``vce='hc1'`` or ``cluster=``
        counts the observations within ``h``, not within the larger of
        ``h`` and ``b``. On the U.S. Senate data it moves that standard
        error by 0.08%; the robust one never changes.

        Under ``'4.0.0'`` the nearest-neighbour distances are measured on
        ``x`` as supplied, as R 4.0.0 does. On a score with ties or on a
        grid, ``c=c`` and the same call on ``x - c`` with ``c=0`` can
        therefore differ (bandwidths by up to about 3e-3 in relative
        terms): the two subtractions round differently, and the last bit
        decides whether two neighbours are equally far. Under ``'4.1.1'``
        the tolerance removes the difference.

    Returns
    -------
    CausalResult
        Results with conventional and robust inference, bandwidth info,
        and all standard CausalResult methods.

        The headline fields are the **robust bias-corrected** ones:
        ``.estimate`` is the bias-corrected point estimate and ``.se``,
        ``.ci`` and ``.pvalue`` its robust inference. This is *not* the
        ``Conventional`` coefficient that R / Stata ``rdrobust`` print in
        the first row; that one is ``model_info['conventional']``
        (``estimate``, ``se``, ``pvalue``, ``ci``), and ``.detail`` lists
        the Conventional and Robust rows side by side
        (``model_info['robust']`` repeats the headline). To report the
        usual "conventional point estimate with robust CI", take
        ``model_info['conventional']['estimate']`` together with ``.ci``.

        When ``bootstrap='rbc'``
        the ``model_info`` dict contains a ``'rbc_bootstrap'`` block with
        the studentised CI and length-ratio vs the analytic robust CI.

    Examples
    --------
    Sharp RD:

    >>> import statspai as sp
    >>> import numpy as np, pandas as pd
    >>> rng = np.random.default_rng(42)
    >>> n = 2000
    >>> X = rng.uniform(-1, 1, n)
    >>> Y = 0.5 * X + 3.0 * (X >= 0) + rng.normal(0, 0.3, n)
    >>> df = pd.DataFrame({'y': Y, 'x': X})
    >>> result = sp.rdrobust(df, y='y', x='x', c=0)
    >>> bool(abs(result.estimate - 3.0) < 0.5)
    True

    Donut-hole RD (exclude observations within 0.05 of cutoff):

    >>> result = sp.rdrobust(df, y='y', x='x', c=0, donut=0.05)
    >>> bool(np.isfinite(result.estimate))
    True

    Regression Kink Design (estimate change in slope):

    >>> result = sp.rdrobust(df, y='y', x='x', c=0, deriv=1)
    >>> bool(np.isfinite(result.estimate))
    True

    References
    ----------
    Calonico, S., Cattaneo, M. D. and Titiunik, R. (2014). Robust
    nonparametric confidence intervals for regression-discontinuity designs.
    *Econometrica*. [@calonico2014robust]
    """
    from ._cct_bandwidth import _split_rd_vce

    vce, cluster = _split_rd_vce(vce, cluster, "rdrobust")
    if engine not in ("ols", "bayes"):
        raise ValueError(f"engine must be 'ols' or 'bayes'; got {engine!r}.")

    try:
        scalepar = float(scalepar)
    except (TypeError, ValueError) as exc:
        raise MethodIncompatibility(
            f"rdrobust: scalepar must be a number, got {scalepar!r}."
        ) from exc
    if not np.isfinite(scalepar) or scalepar == 0:
        raise MethodIncompatibility(
            f"rdrobust: scalepar must be finite and non-zero, got {scalepar!r}."
        )
    if scalepar != 1.0 and (
        engine == "bayes" or bwselect == "cct" or bootstrap is not None
    ):
        raise MethodIncompatibility(
            "rdrobust: scalepar is applied by the native estimator only, not "
            "with engine='bayes', bwselect='cct' or bootstrap=.",
            recovery_hint="Drop the option and rescale the result yourself.",
            diagnostics={
                "engine": engine,
                "bwselect": bwselect,
                "bootstrap": bootstrap,
            },
        )
    from ._cct_bandwidth import announce_release_change, release_conventions

    nnmatch = _require_int_at_least(nnmatch, "nnmatch", 1)
    scaleregul = _require_nonnegative_float(scaleregul, "scaleregul")
    if bwcheck is not None:
        bwcheck = _require_int_at_least(bwcheck, "bwcheck", 1)
    for _name, _flag in (("bwrestrict", bwrestrict), ("stdvars", stdvars)):
        if not isinstance(_flag, (bool, np.bool_)):
            raise MethodIncompatibility(
                f"rdrobust: {_name} must be True or False, got {_flag!r}.",
                diagnostics={_name: repr(_flag)},
            )
    bwrestrict, stdvars = bool(bwrestrict), bool(stdvars)
    _release = release_conventions(rdrobust_version)["release"]
    _selector_options = {
        "nnmatch": nnmatch != 3,
        "scaleregul": scaleregul != 1.0,
        "bwcheck": bwcheck is not None,
        "bwrestrict": not bwrestrict,
        "stdvars": stdvars,
        "rdrobust_version": _release != "4.0.0",
    }
    _selector_set = sorted(k for k, v in _selector_options.items() if v)
    if _selector_set and (engine == "bayes" or bwselect == "cct"):
        raise MethodIncompatibility(
            f"rdrobust: {', '.join(_selector_set)} belong to the native "
            "estimator and are not passed on with engine='bayes' or "
            "bwselect='cct'.",
            recovery_hint="Drop the option(s), or use the default engine and "
            "a native bwselect such as 'mserd'.",
            diagnostics={"options": _selector_set},
        )
    p_given = p is not None
    if engine == "bayes":
        return _rdrobust_bayes_engine(
            data,
            y=y,
            x=x,
            c=c,
            fuzzy=fuzzy,
            deriv=deriv,
            p=(
                p
                if p_given
                else (int(deriv) + 1 if isinstance(deriv, int) and deriv > 0 else 1)
            ),
            q=q,
            kernel=kernel,
            bwselect=bwselect,
            h=h,
            b=b,
            rho=rho,
            covs=covs,
            cluster=cluster,
            donut=donut,
            weights=weights,
            bootstrap=bootstrap,
            alpha=alpha,
            random_state=random_state,
        )

    _VALID_BW = {
        "mserd",
        "msetwo",
        # R's rdrobust exposes six MSE/CER variants; 'msesum' / 'cersum'
        # were missing here, so an R script using them raised instead of
        # porting across (defect D of the RD audit).
        "msesum",
        "cersum",
        "cerrd",
        "certwo",
        "msecomb1",
        "msecomb2",
        "cercomb1",
        "cercomb2",
        # ``'cct'`` delegates the entire estimation to the official
        # rdrobust Python port (Calonico-Cattaneo-Titiunik 2014) for
        # bit-equal R `rdrobust::rdrobust` parity. Opt-in; requires
        # ``pip install statspai[rd-cct]``.  Added 2026-05-06.
        "cct",
    }
    data = _require_dataframe(data, "data")
    y = _require_column_name(y, "y")
    x = _require_column_name(x, "x")
    c = _require_finite_float(c, "c")
    if fuzzy is not None:
        fuzzy = _require_column_name(fuzzy, "fuzzy")
    covs = _coerce_optional_column_list(covs, "covs")
    if cluster is not None:
        cluster = _require_column_name(cluster, "cluster")
        _check_rd_columns(data, {"cluster": cluster})
    if weights is not None:
        weights = _require_column_name(weights, "weights")
        _check_rd_columns(data, {"weights": weights})
    kernel = _require_string_option(kernel, "kernel")
    bwselect = _require_string_option(bwselect, "bwselect")
    deriv = _require_int_at_least(deriv, "deriv", 0)
    if not p_given:
        # R rdrobust: p <- deriv + 1 when p is not supplied (1 for deriv = 0).
        p = 1 if deriv == 0 else deriv + 1
    p = _require_int_at_least(p, "p", 0)
    if q is not None:
        q = _require_int_at_least(q, "q", 0)
    donut = _require_nonnegative_float(donut, "donut")
    alpha = _require_open_unit_float(alpha, "alpha")
    n_boot = _require_int_at_least(n_boot, "n_boot", 0)
    if h is not None:
        h = _require_bandwidth(h, "h")
    if b is not None:
        b = _require_bandwidth(b, "b")
    if rho is not None:
        rho = _require_positive_float(rho, "rho")

    if kernel not in ("triangular", "uniform", "epanechnikov"):
        raise MethodIncompatibility(
            f"kernel must be 'triangular', 'uniform', or "
            f"'epanechnikov', got '{kernel}'",
            diagnostics={"kernel": kernel},
        )
    if bwselect not in _VALID_BW:
        raise MethodIncompatibility(
            f"bwselect must be one of {_VALID_BW}, got '{bwselect}'",
            diagnostics={"bwselect": bwselect},
        )

    # ── R-parity delegation: bwselect='cct' ─────────────────────────────
    # Route the entire call through the official ``rdrobust`` Python
    # package (Calonico, Cattaneo, Titiunik 2014). This guarantees
    # bit-equal alignment with R `rdrobust::rdrobust` on bandwidth
    # selection AND on the bias-corrected estimator/inference, which
    # matter for replication of CCT 2014 published numbers (e.g.
    # Senate data Conv ≈ 7.41, Robust ≈ 7.51). Our internal ``mserd``
    # path uses an independent MSE-optimal recipe that can drift from
    # R by 60-70% on certain datasets — see CHANGELOG v1.16 / MIGRATION.md.
    if bwselect == "cct":
        return _delegate_to_cct_rdrobust(
            data=data,
            y=y,
            x=x,
            c=c,
            fuzzy=fuzzy,
            deriv=deriv,
            p=p,
            q=q,
            kernel=kernel,
            h=h,
            b=b,
            rho=rho,
            covs=covs,
            cluster=cluster,
            donut=donut,
            alpha=alpha,
            weights=weights,
        )
    if bootstrap is not None and bootstrap not in ("rbc",):
        bootstrap = _require_string_option(bootstrap, "bootstrap")
    if bootstrap is not None and bootstrap not in ("rbc",):
        raise MethodIncompatibility(
            f"bootstrap must be None or 'rbc', got {bootstrap!r}. "
            "See Cavaliere, Gonçalves, Nielsen & Zanelli (arXiv:2512.00566, 2025).",
            diagnostics={"bootstrap": bootstrap},
        )
    if bootstrap is not None and weights is not None:
        raise MethodIncompatibility(
            "bootstrap='rbc' does not support observation weights: the "
            "bootstrap resamples the unweighted local fits.",
            recovery_hint="Drop weights= or bootstrap=; the analytic robust "
            "bias-corrected SE supports weights.",
            diagnostics={"bootstrap": bootstrap, "weights": weights},
        )
    if bootstrap is not None and n_boot < 99:
        raise MethodIncompatibility(
            "rbc bootstrap needs n_boot >= 99 (recommended 999).",
            diagnostics={"n_boot": n_boot},
        )
    # R rdrobust requires deriv <= p. Through 1.28.0 an explicit p <= deriv
    # was silently raised to deriv + 1, so rdrobust(deriv=1, p=1) -- a
    # local-linear kink estimate, legal in R -- returned the local-quadratic
    # one without saying so.
    if deriv > p:
        raise MethodIncompatibility(
            f"deriv ({deriv}) must not exceed the polynomial order p ({p}).",
            diagnostics={"deriv": deriv, "p": p},
        )
    if q is None:
        q = p + 1

    if rho is not None and b is not None:
        raise MethodIncompatibility(
            "Pass at most one of `b` or `rho` — they are mutually exclusive.",
            diagnostics={"b": b, "rho": rho},
        )

    # --- Parse and prepare data ---
    _extra = [col for col in (cluster, weights) if col is not None]
    Y, X_c, D, Z, _valid = _parse_data(
        data, y, x, c, fuzzy, covs, extra=_extra, return_mask=True
    )
    # The score as supplied, row for row with ``X_c``: rdrobust 4.0.0
    # measures nearest-neighbour distances on it (``_cct_bandwidth._RELEASES``).
    _X_score = data[x].values.astype(float)[_valid]
    if rdrobust_version is None and (h is None or vce == "nn"):
        from .._default_change import called_directly

        if called_directly("rdrobust"):
            announce_release_change("rdrobust", _X_score)
    W_obs: Optional[np.ndarray] = None
    if weights is not None:
        W_obs = data[weights].to_numpy(dtype=float)[_valid]
        if not np.all(np.isfinite(W_obs)):
            raise MethodIncompatibility(
                f"weights column '{weights}' must be finite.",
                diagnostics={"weights": weights},
            )
        if np.any(W_obs < 0):
            raise MethodIncompatibility(
                f"weights column '{weights}' has {int((W_obs < 0).sum())} "
                "negative value(s); observation weights must be >= 0.",
                recovery_hint="R rdrobust silently drops such rows; drop or "
                "recode them explicitly.",
                diagnostics={"weights": weights},
            )

    # --- Mass-points diagnostic (Kolesár-Rothe 2018) -----------------
    from ._cct_bandwidth import masspoint_shares

    mass_info = masspoint_shares(X_c, masspoints, "rdrobust")
    n_unique = int(np.unique(X_c).size)
    if warn_mass_points and n_unique < 30 and len(X_c) >= 100:
        warnings.warn(
            f"rdrobust: running variable has only {n_unique} distinct values. "
            "Local-polynomial inference can have poor coverage when the "
            "running variable is discrete; consider sp.rd.rd_discrete "
            "(Kolesár & Rothe 2018, AER) for honest CIs in this regime. In "
            "tests/reliability/rd_mass_points.py the robust 95% interval "
            "covered 94% at 10 support points a side (n = 1000 and 4000), but "
            "at 5 a side 97% of the fits were refused as not identified.",
            UserWarning,
            stacklevel=2,
        )

    # --- Observation-level weights ---
    # As R rdrobust(weights=): they multiply the kernel weights in every
    # local regression -- bandwidth cascade, conventional and bias-corrected
    # fits, leverages and sandwich meat -- so they run through the CCT path
    # only (the legacy fallback below is refused for a weighted fit).
    _donut_keep: Optional[np.ndarray] = None

    # --- Donut hole: exclude observations within donut radius ---
    if donut > 0:
        keep = np.abs(X_c) > donut
        _donut_keep = keep
        if keep.sum() < 10:
            raise DataInsufficient(
                f"donut={donut} excludes too many observations "
                f"({(~keep).sum()} dropped, {keep.sum()} remain).",
                recovery_hint="Use a smaller donut radius or add observations.",
                diagnostics={"donut": donut, "n_remaining": int(keep.sum())},
            )
        Y, X_c = Y[keep], X_c[keep]
        _X_score = _X_score[keep]
        if D is not None:
            D = D[keep]
        if Z is not None:
            Z = Z[keep]
        if W_obs is not None:
            W_obs = W_obs[keep]

    n = len(Y)
    left = X_c < 0
    right = X_c >= 0
    n_left_total = int(left.sum())
    n_right_total = int(right.sum())

    if n_left_total < p + 2 or n_right_total < p + 2:
        raise DataInsufficient(
            f"Not enough observations on each side of the cutoff "
            f"(left={n_left_total}, right={n_right_total}, need ≥{p + 2}).",
            recovery_hint="Add observations around the cutoff or lower p.",
            diagnostics={
                "left": n_left_total,
                "right": n_right_total,
                "minimum_per_side": p + 2,
            },
        )

    # A degree-p polynomial needs p + 1 distinct values of the running
    # variable on each side. With fewer the design is singular whatever the
    # sample size, and the fit below would return an arbitrary number.
    support_left = int(np.unique(X_c[left]).size)
    support_right = int(np.unique(X_c[right]).size)
    if support_left < p + 1 or support_right < p + 1:
        raise DataInsufficient(
            "The running variable takes too few distinct values next to the "
            f"cutoff for a local polynomial of order p={p} "
            f"(left={support_left}, right={support_right}, need >= {p + 1} "
            "a side).",
            recovery_hint=(
                "With a running variable this coarse use sp.rd_discrete, or "
                "compare the two cells next to the cutoff directly."
            ),
            diagnostics={
                "support_left": support_left,
                "support_right": support_right,
                "minimum_support_per_side": p + 1,
            },
        )

    # --- Bandwidth selection ---
    #
    # h AND b both come from the CCT three-stage cascade (rd/_cct_bandwidth.py).
    # Before 1.21 this called a single-step rule of thumb whose 1/5 exponent is
    # CCT's 1/(2p+3) only at p=1, and then set ``b = h``. Both were wrong: on
    # rdrobust_RDsenate that produced h = 4.633 for every p (R: 17.75 at p=1,
    # 22.26 at p=2) and drove the headline effect to 12.39 against R's 7.41.
    # Validate vce HERE, not inside the CCT helpers: the calls below wrap
    # them in `except ValueError` to fall back to the legacy selector on
    # degenerate data, which would turn a typo'd vce into a silent switch
    # to a different variance estimator.
    from ._cct_bandwidth import _VCE_KINDS, _cluster_vce_note

    if str(vce).lower() not in _VCE_KINDS:
        raise ValueError(f"vce must be one of {sorted(_VCE_KINDS)}, got {vce!r}.")
    vce = _cluster_vce_note(str(vce).lower(), cluster, "rdrobust")

    # --- Cluster values (handle donut filtering) ---
    # Aligned with Y / X_c: the complete-case mask first, then the donut.
    # (Taking data[cluster] whole crashed with an IndexError whenever any
    # row had a missing y or x.)
    if cluster:
        cl_vals_all = data[cluster].values[_valid]
        if _donut_keep is not None:
            cl_vals_all = cl_vals_all[_donut_keep]
    else:
        cl_vals_all = None
    if cl_vals_all is not None and len(cl_vals_all) == len(X_c):
        _per_cluster = pd.Series(X_c).groupby(pd.Series(cl_vals_all).to_numpy())
        _n_cl = int(_per_cluster.ngroups)
        if _n_cl < len(X_c) and int(_per_cluster.nunique().max()) == 1:
            # One cluster per support point of the running variable. In
            # tests/reliability/rd_mass_points.py the robust interval then
            # covers 84-86% at 50 support points a side, 61-66% at 20 and
            # 41-47% at 10, against 93-96% without the clustering.
            warnings.warn(
                AssumptionWarning(
                    f"rdrobust: cluster='{cluster}' has one value of the "
                    "running variable per cluster. Clustering on the support "
                    "points of a discrete running variable makes the "
                    "interval too short, not more honest.",
                    recovery_hint=(
                        "Drop cluster= (the heteroskedasticity-robust interval "
                        "held its coverage down to 10 support points a side), "
                        "or use sp.rd_discrete for honest intervals with a "
                        "discrete running variable. See "
                        "tests/reliability/rd_mass_points_results.json."
                    ),
                    diagnostics={"n_clusters": _n_cl, "n_obs": int(len(X_c))},
                    alternative_functions=["sp.rd_discrete"],
                ),
                stacklevel=2,
            )

    # A covariate collinear with the polynomial basis leaves the covariate
    # adjustment unidentified, and NumPy's Cholesky accepts the singular
    # design where R's refuses, so nothing downstream signals it.
    from ._core import _check_covariate_rank as _check_rank

    _check_rank(X_c, Z, p, names=covs, where="rdrobust")

    h_auto = h is None
    _cct: Optional[dict] = None
    #: steps that fell back to the legacy implementation (warned, recorded)
    _fallbacks: List[str] = []
    if h_auto:
        try:
            from ._cct_bandwidth import cct_bandwidth

            _cct = cct_bandwidth(
                Y,
                _X_score,  # the selector centres it: the same X_c, bit for bit
                c=c,
                p=p,
                q=q,
                deriv=deriv,
                kernel=kernel,
                bwselect=bwselect,
                covs=Z,
                vce=vce,
                cluster=cl_vals_all,
                fuzzy=D,
                weights=W_obs,
                masspoints=masspoints,
                nnmatch=nnmatch,
                scaleregul=scaleregul,
                bwcheck=bwcheck,
                bwrestrict=bwrestrict,
                stdvars=stdvars,
                release=_release,
            )
        except NumericalInstability:
            # The selector says the bandwidth is undefined on this sample;
            # another selector's number would not be rdrobust's.
            raise
        except (
            ValueError,
            IndexError,
            ZeroDivisionError,
            np.linalg.LinAlgError,
        ) as exc:
            # Degenerate data (empty side, singular design, kernel/bwselect
            # rejected): fall back to the legacy selector rather than failing
            # the whole estimate -- except for a weighted fit, which the
            # legacy selector would silently treat as unweighted.
            if W_obs is not None:
                raise
            from ..core._fallback import warn_fallback

            warn_fallback(
                "rdrobust bandwidth selector",
                exc,
                "using the legacy plug-in selector, whose bandwidth is not "
                "the one R / Stata rdrobust would report",
            )
            _cct = None
            _fallbacks.append("bandwidth_selector")

    if h is None:
        if _cct is not None:
            hl, hr = _cct["h_left"], _cct["h_right"]
            h = (
                float(hl)
                if abs(hl - hr) <= 1e-12 * max(hl, hr)
                else (float(hl), float(hr))
            )
        else:
            h = _select_bandwidth(Y, X_c, left, right, p, kernel, bwselect, n)
    if b is None:
        if rho is not None:
            # CCT 2018 JASA: b = h / rho.  rho=1 reproduces default.
            if isinstance(h, tuple):
                b = (float(h[0]) / float(rho), float(h[1]) / float(rho))
            else:
                b = float(h) / float(rho)
        elif _cct is not None:
            # Only when h was ALSO auto-selected. R's rdrobust sets b = h when
            # the user supplies h and leaves b unset -- verified against
            # rdrobust 4.0.0: rdrobust(h=0.10) reports b=0.10, h=0.20 -> b=0.20.
            # Taking b from the selector regardless would make the reported
            # effect insensitive to a user-supplied h, which is what
            # sp.rdbwsensitivity revealed when its grid returned a constant.
            bl, br = _cct["b_left"], _cct["b_right"]
            b = (
                float(bl)
                if abs(bl - br) <= 1e-12 * max(bl, br)
                else (float(bl), float(br))
            )
        else:
            b = h

    # Each local fit needs more observations inside its window than it has
    # coefficients. Through 1.28.0 nothing checked this after bandwidth
    # selection: rdrobust(h=1e-4) with zero observations in the window
    # returned an "estimate" of 5e-06 with SE 6e-22 and p = 0.0. R's
    # rdrobust stops with an error in the same situation.
    _hl_chk, _hr_chk = h if isinstance(h, tuple) else (h, h)
    _bl_chk, _br_chk = b if isinstance(b, tuple) else (b, b)
    _need = {
        "h_left": (int(np.sum(left & (X_c >= -_hl_chk))), p + 1),
        "h_right": (int(np.sum(right & (X_c <= _hr_chk))), p + 1),
        "b_left": (int(np.sum(left & (X_c >= -_bl_chk))), q + 1),
        "b_right": (int(np.sum(right & (X_c <= _br_chk))), q + 1),
    }
    _short = {k: v for k, v in _need.items() if v[0] <= v[1]}
    if _short:
        raise DataInsufficient(
            "Insufficient observations inside the bandwidth for the local fit: "
            + ", ".join(f"{k}: {v[0]} (need > {v[1]})" for k, v in _short.items())
            + f". h = {h}, b = {b}.",
            recovery_hint=(
                "Use a larger bandwidth or a lower polynomial order. If the "
                "running variable takes few distinct values (a bandwidth "
                "narrower than the spacing of its support points), use a "
                "method built for a discrete running variable "
                "(sp.rd_discrete, or local randomization with sp.rdrandinf)."
            ),
            diagnostics={k: v[0] for k, v in _need.items()},
            alternative_functions=["sp.rd_discrete", "sp.rdrandinf"],
        )

    # --- Conventional estimate: order p, bandwidth h ---
    tau_conv, se_conv, n_eff_l, n_eff_r = _rd_estimate(
        Y,
        X_c,
        left,
        right,
        h,
        p,
        kernel,
        cluster,
        cl_vals_all,
        deriv=deriv,
        covs=Z,
    )

    # --- Bias-corrected estimate ---
    #
    # CCT's tau_bc is the p-order fit on h with the design weights replaced by
    # an operator that subtracts a (p+1)-order curvature term measured on the
    # b window -- NOT a q-order refit on b, which is what this used to do and
    # which is a different estimand (defect E of the RD audit). The refit path
    # below still supplies the robust SE; only the point estimate is replaced.
    _tau_bc_cct = None
    if _cct is not None or (h is not None and b is not None):
        try:
            from ._cct_bandwidth import cct_bias_corrected

            _hl, _hr = h if isinstance(h, tuple) else (h, h)
            _bl, _br = b if isinstance(b, tuple) else (b, b)
            # rdrobust 4.0.0 with stdvars = TRUE estimates, after selecting
            # the bandwidths, on the score divided by its sd and multiplied
            # back. On a gridded score that changes which neighbours are tied
            # in the nearest-neighbour variance [BB: R rdrobust 4.0.0, 240
            # samples on four grids, robust SE equal only with x / s * s;
            # with a bandwidth given, stdvars changes nothing].
            _x_est = _X_score
            _s_std = None if _cct is None else _cct.get("score_scale")
            if _s_std:
                _x_est = (_X_score / _s_std) * _s_std
            _cctvals = cct_bias_corrected(
                Y,
                _x_est,
                c,
                float(_hl),
                float(_hr),
                float(_bl),
                float(_br),
                p,
                q,
                deriv,
                kernel,
                covs=Z,
                vce=vce,
                cluster=cl_vals_all,
                fuzzy=D,
                weights=W_obs,
                nnmatch=nnmatch,
                release=_release,
            )
            # (tau_conv, tau_bc, se_conv, se_robust)
            _tau_bc_cct = _cctvals
        except NumericalInstability:
            raise
        except (
            ValueError,
            IndexError,
            ZeroDivisionError,
            np.linalg.LinAlgError,
        ) as exc:
            if W_obs is not None:
                raise
            from ..core._fallback import warn_fallback

            warn_fallback(
                "rdrobust bias-corrected fit",
                exc,
                "using the legacy local-polynomial estimate and variance",
            )
            _tau_bc_cct = None
            _fallbacks.append("bias_corrected_fit")

    tau_bc, se_robust, _, _ = _rd_estimate(
        Y,
        X_c,
        left,
        right,
        b,
        q,
        kernel,
        cluster,
        cl_vals_all,
        deriv=deriv,
        covs=Z,
    )

    # --- Fuzzy RD: Wald / IV at cutoff ---
    fs_F = None
    if D is not None:
        fs_conv, fs_se, _, _ = _rd_estimate(
            D,
            X_c,
            left,
            right,
            h,
            p,
            kernel,
            None,
            None,
            deriv=deriv,
            covs=Z,
        )
        fs_bc, _, _, _ = _rd_estimate(
            D,
            X_c,
            left,
            right,
            b,
            q,
            kernel,
            None,
            None,
            deriv=deriv,
            covs=Z,
        )
        # First-stage F (for weak-IV diagnostic, KKN 2025). Legacy value;
        # replaced below by the one on the reported variance whenever the
        # CCT path supplied the estimate.
        fs_F = float((fs_conv / fs_se) ** 2) if fs_se and fs_se > 0 else float("inf")
        if _tau_bc_cct is None:
            # Legacy fallback only. The CCT path forms the Wald ratio itself,
            # by the delta method, and rescaling its output here would divide
            # by the first stage twice.
            if abs(fs_conv) > 1e-10:
                tau_conv /= fs_conv
                se_conv /= abs(fs_conv)
            if abs(fs_bc) > 1e-10:
                tau_bc /= fs_bc
                se_robust /= abs(fs_bc)

    # Substitute CCT's four values. The CCT path now covers sharp RD and
    # fuzzy RD with covs, cluster and all five vce kinds end to end --
    # bandwidth, point estimate and both variances.
    #
    # This gate has been wrong twice, in the same way both times, and each
    # time the symptom was a quantity that matched R to exactly 1.000x --
    # the adjustment had been computed and then thrown away. Anything added
    # to the CCT path in future must be added here in the same commit.
    if _tau_bc_cct is not None:
        # Both rows come from the CCT operator: the conventional SE also uses
        # nn residuals whose tie runs are measured on the whole side, which
        # the legacy path did not do.
        tau_conv, tau_bc, se_conv, se_robust = _tau_bc_cct

    if W_obs is not None:
        # Diagnostics that the legacy helpers compute unweighted.
        _hl_w, _hr_w = h if isinstance(h, tuple) else (h, h)
        pos = W_obs > 0
        n_eff_l = int(np.sum(left & pos & (X_c >= -_hl_w)))
        n_eff_r = int(np.sum(right & pos & (X_c <= _hr_w)))

    if D is not None and (_tau_bc_cct is not None or W_obs is not None):
        # The first stage is the sharp RD of the treatment on the same
        # bandwidths, so its F is (jump / se)^2 with the variance the fit
        # reports: the chosen ``vce`` (nearest-neighbour by default), the
        # clusters and the weights. The legacy helper above knows none of
        # the three, and its F disagreed with ``sp.rdrobust(y=<treatment>,
        # h=, b=)`` on the same data (and with R's ``tau_T / se_T``).
        from ._cct_bandwidth import cct_bias_corrected as _cbc

        _hl_f, _hr_f = h if isinstance(h, tuple) else (h, h)
        _bl_f, _br_f = b if isinstance(b, tuple) else (b, b)
        fs_c, _, fs_s, _ = _cbc(
            D,
            X_c,
            0.0,
            float(_hl_f),
            float(_hr_f),
            float(_bl_f),
            float(_br_f),
            p,
            q,
            deriv,
            kernel,
            covs=Z,
            vce=vce,
            cluster=cl_vals_all,
            weights=W_obs,
            nnmatch=nnmatch,
            release=_release,
        )
        fs_F = float((fs_c / fs_s) ** 2) if fs_s > 0 else float("inf")

    if D is not None:
        # No jump in the treatment: the Wald ratio divides by a rounding
        # zero (4.5e14 on a treatment that is constant on both sides).
        _jump = float(fs_c if _tau_bc_cct is not None or W_obs is not None else fs_conv)
        _hl_z, _hr_z = h if isinstance(h, tuple) else (h, h)
        _near = (X_c >= -_hl_z) & (X_c <= _hr_z)
        _scale = float(np.max(np.abs(D[_near]), initial=0.0))
        if abs(_jump) * max(_hl_z, _hr_z) ** deriv <= 1e-10 * _scale or _scale == 0:
            raise IdentificationFailure(
                f"rdrobust: the treatment {fuzzy!r} does not change at the "
                "cutoff inside the bandwidth, so the fuzzy effect is not "
                "identified.",
                recovery_hint=(
                    "Check that fuzzy= is the treatment received and that some "
                    "units near the cutoff change status, or widen h=. Without "
                    "fuzzy= the call estimates the intention-to-treat effect."
                ),
                diagnostics={"first_stage": _jump, "bandwidth": h},
            )

    if (
        D is not None
        and warn_weak_first_stage
        and fs_F is not None
        and np.isfinite(fs_F)
        and fs_F < 10
    ):
        warnings.warn(
            f"rdrobust (fuzzy): first-stage F = {fs_F:.2f} < 10. "
            "Conventional fuzzy-RD t-tests have a power asymmetry "
            "(Kaliski-Keane-Neal 2025, NBER 33972); also report the ITT "
            "(sharp RD on the outcome) and consider sp.rd.rd_bias_aware_fuzzy "
            "(Noack & Rothe 2024, ECTA) for bias-aware CIs.",
            UserWarning,
            stacklevel=2,
        )

    if scalepar != 1.0:
        tau_conv, tau_bc = tau_conv * scalepar, tau_bc * scalepar
        se_conv, se_robust = se_conv * abs(scalepar), se_robust * abs(scalepar)

    if not (np.isfinite(se_conv) and np.isfinite(se_robust)):
        # A NaN standard error used to be returned with a NaN interval.
        raise NumericalInstability(
            "rdrobust: the standard error is not finite on this sample (too "
            "few distinct values of the running variable inside the "
            "bandwidth for the polynomial order).",
            recovery_hint=(
                "Use a larger bandwidth or a lower polynomial order, or a "
                "method built for a discrete running variable "
                "(sp.rd_discrete, sp.rdrandinf)."
            ),
            diagnostics={
                "se_conventional": float(se_conv),
                "se_robust": float(se_robust),
                "fallbacks": list(_fallbacks),
            },
            alternative_functions=["sp.rd_discrete", "sp.rdrandinf"],
        )

    # --- Inference ---
    z_crit = stats.norm.ppf(1 - alpha / 2)

    z_conv = tau_conv / se_conv if se_conv > 0 else 0
    pv_conv = float(2 * stats.norm.sf(abs(z_conv)))
    ci_conv = (tau_conv - z_crit * se_conv, tau_conv + z_crit * se_conv)

    z_robust = tau_bc / se_robust if se_robust > 0 else 0
    pv_robust = float(2 * stats.norm.sf(abs(z_robust)))
    ci_robust = (tau_bc - z_crit * se_robust, tau_bc + z_crit * se_robust)

    # --- Detail table (matches rdrobust R output) ---
    detail = pd.DataFrame(
        {
            "method": ["Conventional", "Robust"],
            "estimate": [tau_conv, tau_bc],
            "se": [se_conv, se_robust],
            "z": [z_conv, z_robust],
            "pvalue": [pv_conv, pv_robust],
            "ci_lower": [ci_conv[0], ci_robust[0]],
            "ci_upper": [ci_conv[1], ci_robust[1]],
        }
    )

    if deriv >= 1:
        rd_type = "Kink"
    elif fuzzy:
        rd_type = "Fuzzy"
    else:
        rd_type = "Sharp"

    model_info: Dict[str, Any] = {
        "rd_type": rd_type,
        "deriv": deriv,
        "donut": donut,
        "polynomial_p": p,
        "polynomial_q": q,
        "kernel": kernel,
        # Reported at full precision. This used to round to six
        # decimals, which was invisible until you noticed that the
        # `cct` spelling of the same selector did not -- and that
        # rd/diagnostics.py, rd/dashboard.py and this module all read
        # `bandwidth_h` back out and re-fit at it. A rounded bandwidth
        # fed into the next estimate is the F3 defect from
        # sp.rdbwselect, one layer down.
        "bandwidth_h": h,
        "legacy_fallbacks": list(_fallbacks),
        "bandwidth_b": b,
        "bwselect": bwselect if h_auto else "manual",
        "masspoints": mass_info,
        "cutoff": c,
        "n_left": n_left_total,
        "n_right": n_right_total,
        "n_effective_left": n_eff_l,
        "n_effective_right": n_eff_r,
        "conventional": {
            "estimate": tau_conv,
            "se": se_conv,
            "pvalue": pv_conv,
            "ci": ci_conv,
        },
        "robust": {
            "estimate": tau_bc,
            "se": se_robust,
            "pvalue": pv_robust,
            "ci": ci_robust,
        },
        "rho": float(rho) if rho is not None else None,
        "scalepar": scalepar,
        "first_stage_F": fs_F,
        "n_unique_running": n_unique,
        # Options that change the computation, recorded for
        # sp.validation_scope (which reads, never infers, the configuration).
        "vce": vce,
        "covariates": list(covs) if covs else None,
        "cluster": (
            cluster
            if isinstance(cluster, str)
            else (None if cluster is None else "set")
        ),
        "weighted": weights is not None,
        "cct_delegation": False,
        "reference_backend": "statspai",
        "nnmatch": nnmatch,
        "rdrobust_version": _release,
        "bandwidth_options": {
            "scaleregul": scaleregul,
            "bwcheck": bwcheck,
            "bwrestrict": bwrestrict,
            "stdvars": stdvars,
        },
    }

    # --- rbc bootstrap (Cattaneo-Jansson-Ma 2026) -----------------------
    if bootstrap == "rbc":
        rbc = _rbc_bootstrap(
            Y=Y,
            X_c=X_c,
            D=D,
            Z=Z,
            left=left,
            right=right,
            h=h,
            b=b,
            p=p,
            q=q,
            kernel=kernel,
            deriv=deriv,
            cluster_vals=cl_vals_all,
            alpha=alpha,
            n_boot=n_boot,
            random_state=random_state,
            tau_bc=tau_bc,
            se_robust=se_robust,
        )
        ci_robust_len = ci_robust[1] - ci_robust[0]
        rbc_len = rbc["ci"][1] - rbc["ci"][0]
        rbc["length_ratio"] = (
            float(rbc_len / ci_robust_len) if ci_robust_len > 0 else float("nan")
        )
        rbc["n_boot_effective"] = int(rbc.pop("_n_ok"))
    else:
        rbc = None

    if deriv >= 1:
        estimand_str = "RKD Effect (change in slope)"
    elif fuzzy:
        estimand_str = "LATE"
    else:
        estimand_str = "RD Effect"

    if rbc is not None:
        model_info["rbc_bootstrap"] = rbc

    # Manipulation check — sorting around the cutoff is the canonical threat
    # to RD identification. Run the density test best-effort so a significant
    # discontinuity surfaces loudly here and in ``result.violations()``; a
    # failure of the *test* never breaks the point estimate. Skipped by
    # internal callers that loop over placebo cutoffs
    # (manipulation_test=False), where a warning would be spurious.
    #
    # The test is sp.rddensity (Cattaneo, Jansson and Ma). It used to be
    # McCrary's binned test, which is not built for a score with mass
    # points: on the academic-probation data of Lindo, Sanders and
    # Oreopoulos (429 GPA values) it rejects at 43% of placebo cutoffs where
    # nothing is manipulated, against 5% for rddensity, and it reported
    # p = 6e-11 at the true cutoff where rddensity gives 0.082. The key
    # stays ``model_info['mccrary']`` because the audit rules and agent
    # summaries read it; ``'test'`` says which test filled it.
    if manipulation_test:
        try:
            from ..diagnostics.rddensity import rddensity as _rddensity

            _mc = _rddensity(data, x=x, c=c)
            _mc_p = float(_mc.pvalue)
        except (
            DataInsufficient,
            ConvergenceFailure,
            MethodIncompatibility,
            ValueError,
            RuntimeError,
            np.linalg.LinAlgError,
            ZeroDivisionError,
        ) as _exc:
            model_info["mccrary"] = {
                "pvalue": None,
                "error": type(_exc).__name__,
                "test": "rddensity",
            }
        else:
            model_info["mccrary"] = {"pvalue": _mc_p, "test": "rddensity"}
            if _mc_p < 0.05:
                warnings.warn(
                    AssumptionWarning(
                        f"Density manipulation at the cutoff: the rddensity "
                        f"test gives p = {_mc_p:.3g} < 0.05 — units may be "
                        "sorting across the threshold, which breaks RD "
                        "identification.",
                        recovery_hint=(
                            "Inspect sp.rddensity / sp.rdplotdensity; a donut "
                            "hole (donut=) can probe robustness, but confirmed "
                            "sorting makes the RD estimate suspect."
                        ),
                        diagnostics={
                            "mccrary_pvalue": _mc_p,
                            "density_pvalue": _mc_p,
                            "density_test": "rddensity",
                            "cutoff": c,
                        },
                        alternative_functions=[
                            "sp.rddensity",
                            "sp.rdplotdensity",
                            "sp.rdrandinf",
                        ],
                    ),
                    stacklevel=2,
                )

    _result = CausalResult(
        method=f"{rd_type} RD Estimation",
        estimand=estimand_str,
        estimate=tau_bc,
        se=se_robust,
        pvalue=pv_robust,
        ci=ci_robust,
        alpha=alpha,
        n_obs=n,
        detail=detail,
        model_info=model_info,
        _citation_key="rdrobust",
    )
    try:
        from ..output._lineage import attach_provenance as _attach_prov

        _attach_prov(
            _result,
            function="sp.rd.rdrobust",
            params={
                "y": y,
                "x": x,
                "c": c,
                "fuzzy": fuzzy,
                "deriv": deriv,
                "p": p,
                "q": q,
                "kernel": kernel,
                "bwselect": bwselect,
                "h": h,
                "b": b,
                "rho": rho,
                "covs": covs,
                "cluster": cluster,
                "donut": donut,
                "weights": weights,
                "alpha": alpha,
                "bootstrap": bootstrap,
                "n_boot": n_boot,
                "random_state": random_state,
            },
            data=data,
            overwrite=False,
        )
    except Exception:  # pragma: no cover
        pass  # pragma: no cover
    return _result


# ======================================================================
# R-parity delegation for ``bwselect='cct'``
# ======================================================================


def _delegate_to_cct_rdrobust(
    data: pd.DataFrame,
    y: str,
    x: str,
    c: float,
    fuzzy: Optional[str],
    deriv: int,
    p: int,
    q: Optional[int],
    kernel: str,
    h: Optional[float],
    b: Optional[float],
    rho: Optional[float],
    covs: Optional[List[str]],
    cluster: Optional[str],
    donut: float,
    alpha: float,
    weights: Optional[str] = None,
) -> CausalResult:
    """Delegate to the official ``rdrobust`` Python port (Calonico-
    Cattaneo-Titiunik 2014) and adapt the result to ``CausalResult``.

    Why
    ---
    For users who want the method authors' own code. The native default
    (``bwselect='mserd'``) implements the CCT bandwidth cascade and robust
    bias-corrected inference in StatsPAI itself and already returns R
    ``rdrobust::rdrobust``'s bandwidth and estimates on the RDsenate
    extract to ~1e-13 (Track A module ``06_rd``; original-data module
    ``05_lee_original``). This path is therefore a convergence check,
    never a parity row: comparing the port with R compares the authors'
    code with itself.

    See Also
    --------
    sp.rdrobust : native default ``bwselect='mserd'``.

    References
    ----------
    Calonico, S., Cattaneo, M.D. and Titiunik, R. (2014). [@calonico2014robust]
    """
    try:
        import rdrobust as _r  # noqa: WPS433 — opt-in soft dependency
    except ImportError as exc:  # pragma: no cover — guarded path
        raise ImportError(  # pragma: no cover
            "bwselect='cct' delegates to the official rdrobust package "
            "for bit-equal R parity. Install with: "
            "`pip install statspai[rd-cct]`  (or `pip install rdrobust>=1.3`)."
        ) from exc

    # --- Parse data the same way our internal path does ---
    _extra = [col for col in (cluster, weights) if col is not None]
    Y_arr, X_c, D, Z, _valid = _parse_data(
        data, y, x, c, fuzzy, covs, extra=_extra, return_mask=True
    )
    cluster_vals = None if cluster is None else data[cluster].values[_valid]
    W_obs = None if weights is None else data[weights].to_numpy(float)[_valid]

    # Apply donut filter (rdrobust does not support donut natively).
    if donut > 0:
        keep = np.abs(X_c) > donut
        if keep.sum() < 10:
            raise DataInsufficient(
                f"donut={donut} excludes too many observations "
                f"({(~keep).sum()} dropped, {keep.sum()} remain).",
                recovery_hint="Use a smaller donut radius or add observations.",
                diagnostics={"donut": donut, "n_remaining": int(keep.sum())},
            )
        Y_arr, X_c = Y_arr[keep], X_c[keep]
        if D is not None:
            D = D[keep]
        if Z is not None:
            Z = Z[keep]
        if cluster_vals is not None:
            cluster_vals = cluster_vals[keep]
        if W_obs is not None:
            W_obs = W_obs[keep]

    # rdrobust expects raw (uncentered) X — re-add cutoff.
    X_raw = X_c + c

    if q is None:
        q = p + 1

    n_left_total = int((X_c < 0).sum())
    n_right_total = int((X_c >= 0).sum())
    n_obs = len(Y_arr)

    # --- Call official rdrobust ---
    kw: Dict[str, Any] = dict(
        y=Y_arr,
        x=X_raw,
        c=c,
        p=p,
        q=q,
        deriv=deriv,
        kernel=kernel,
        level=(1 - alpha) * 100,
    )
    if fuzzy is not None:
        kw["fuzzy"] = D
    if covs is not None and Z is not None:
        kw["covs"] = pd.DataFrame(Z, columns=list(covs))
    if cluster_vals is not None:
        kw["cluster"] = cluster_vals
    if W_obs is not None:
        kw["weights"] = W_obs
    if h is not None:
        # rdrobust accepts scalar h (common) or two-element list (l/r)
        kw["h"] = h
    if b is not None:
        kw["b"] = b
    elif rho is not None:
        kw["rho"] = float(rho)

    result = _r.rdrobust(**kw)

    # --- Adapt to CausalResult ---
    coef = result.coef
    se = result.se
    ci = result.ci
    pv = result.pv
    bws = result.bws

    tau_conv = float(coef.iloc[0, 0])
    tau_bc = float(coef.iloc[1, 0])
    se_conv = float(se.iloc[0, 0])
    se_robust = float(se.iloc[2, 0])
    ci_conv = (float(ci.iloc[0, 0]), float(ci.iloc[0, 1]))
    ci_robust = (float(ci.iloc[2, 0]), float(ci.iloc[2, 1]))
    pv_conv = float(pv.iloc[0, 0])
    pv_robust = float(pv.iloc[2, 0])
    h_l = float(bws.iloc[0, 0])
    h_r = float(bws.iloc[0, 1])
    b_l = float(bws.iloc[1, 0])
    b_r = float(bws.iloc[1, 1])
    h_used = h_l if h_l == h_r else (h_l, h_r)
    b_used = b_l if b_l == b_r else (b_l, b_r)
    n_eff = result.N_h if hasattr(result, "N_h") else (None, None)

    detail = pd.DataFrame(
        {
            "method": ["Conventional", "Robust"],
            "estimate": [tau_conv, tau_bc],
            "se": [se_conv, se_robust],
            "z": [
                tau_conv / se_conv if se_conv > 0 else 0.0,
                tau_bc / se_robust if se_robust > 0 else 0.0,
            ],
            "pvalue": [pv_conv, pv_robust],
            "ci_lower": [ci_conv[0], ci_robust[0]],
            "ci_upper": [ci_conv[1], ci_robust[1]],
        }
    )

    if deriv >= 1:
        rd_type = "Kink"
    elif fuzzy:
        rd_type = "Fuzzy"
    else:
        rd_type = "Sharp"

    if deriv >= 1:
        estimand_str = "RKD Effect (change in slope)"
    elif fuzzy:
        estimand_str = "LATE"
    else:
        estimand_str = "RD Effect"

    model_info: Dict[str, Any] = {
        "rd_type": rd_type,
        "deriv": deriv,
        "donut": donut,
        "polynomial_p": p,
        "polynomial_q": q,
        "kernel": kernel,
        "bandwidth_h": h_used,
        "bandwidth_b": b_used,
        "bwselect": "cct" if h is None else "manual",
        "cutoff": c,
        "n_left": n_left_total,
        "n_right": n_right_total,
        "n_effective_left": int(n_eff[0]) if n_eff[0] is not None else None,
        "n_effective_right": int(n_eff[1]) if n_eff[1] is not None else None,
        "conventional": {
            "estimate": tau_conv,
            "se": se_conv,
            "pvalue": pv_conv,
            "ci": ci_conv,
        },
        "robust": {
            "estimate": tau_bc,
            "se": se_robust,
            "pvalue": pv_robust,
            "ci": ci_robust,
        },
        "rho": float(rho) if rho is not None else None,
        "first_stage_F": None,
        "n_unique_running": int(np.unique(X_c).size),
        "cct_delegation": True,
        "reference_backend": "rdrobust>=1.3",
        "reference_language": "R rdrobust parity via official Python port",
    }

    res = CausalResult(
        method=f"{rd_type} RD Estimation (CCT delegation)",
        estimand=estimand_str,
        estimate=tau_bc,
        se=se_robust,
        pvalue=pv_robust,
        ci=ci_robust,
        alpha=alpha,
        n_obs=n_obs,
        detail=detail,
        model_info=model_info,
        _citation_key="rdrobust",
    )
    try:
        from ..output._lineage import attach_provenance as _attach_prov

        _attach_prov(
            res,
            function="sp.rd.rdrobust",
            params={
                "y": y,
                "x": x,
                "c": c,
                "fuzzy": fuzzy,
                "deriv": deriv,
                "p": p,
                "q": q,
                "kernel": kernel,
                "bwselect": "cct",
                "h": h,
                "b": b,
                "rho": rho,
                "covs": covs,
                "cluster": cluster,
                "donut": donut,
                "alpha": alpha,
            },
            data=data,
            overwrite=False,
        )
    except Exception:  # pragma: no cover
        pass
    return res


@accepts_aliases(
    _strict=True, running="x", cutoff="c", covariates="covs", controls="covs"
)
@weight_rule("rdplot", zero="keep", bad="refuse")
def rdplot(
    data: pd.DataFrame,
    y: str,
    x: str,
    c: float = 0,
    nbins: Optional[int] = None,
    binselect: str = "esmv",
    p: int = 4,
    kernel: str = "uniform",
    ci_level: float = 0.95,
    shade_ci: bool = True,
    donut: float = 0,
    show_bw: bool = False,
    h: Optional[float] = None,
    covs: Optional[List[str]] = None,
    weights: Optional[str] = None,
    cluster: Optional[str] = None,
    hide_ci: bool = False,
    scatter: bool = True,
    ax: Optional[Any] = None,
    figsize: Tuple[float, float] = (10, 7),
    title: Optional[str] = None,
    x_label: Optional[str] = None,
    y_label: Optional[str] = None,
    masspoints: str = "adjust",
    support: Optional[Tuple[float, float]] = None,
    parity: Optional[Literal["r", "stata"]] = None,
) -> Tuple[Any, Any]:
    """
    RD plot: binned scatter with polynomial fit on each side of the cutoff.

    The numbers behind the picture are R ``rdrobust::rdplot``'s: the
    number of bins, bin edges and membership, per-bin means, standard
    errors and t-based intervals, and the kernel-weighted global
    polynomial on each side (see ``statspai.rd._rdplot_core``). They are
    returned on the figure as ``fig.rdplot_data``, a dict with R's
    ``vars_bins``, ``vars_poly``, ``coef``, ``J``, ``J_IMSE`` and
    ``J_MV``.

    Parameters
    ----------
    data : pd.DataFrame
    y, x : str
        Outcome and running variable names.
    c : float, default 0
        Cutoff.
    nbins : int or (int, int), optional
        Bins per side. If None, chosen by ``binselect``.
    binselect : str, default 'esmv'
        Bin selection rule, as in R ``rdplot``:

        - 'es'     : IMSE-optimal evenly spaced, spacings estimators
        - 'espr'   : IMSE-optimal evenly spaced, polynomial regression
        - 'esmv'   : mimicking-variance evenly spaced, spacings (default)
        - 'esmvpr' : mimicking-variance evenly spaced, polynomial regression
        - 'qs', 'qspr', 'qsmv', 'qsmvpr' : the quantile-spaced analogues

        With 20% or more mass points on either side the spacings variants
        switch to their polynomial-regression versions (R's
        ``masspoints='adjust'``).
    p : int, default 4
        Order of the global polynomial fitted on each side.
    kernel : {'uniform', 'triangular', 'epanechnikov'}, default 'uniform'
        Kernel weighting the global polynomial over ``[c - h, c + h]``.
        R's default. (Through 1.28.0 the default read 'triangular' but the
        argument was ignored and the fit was unweighted.)
    ci_level : float, default 0.95
        Level of the per-bin t intervals and the polynomial CI band.
    shade_ci : bool, default True
        Shade a pointwise CI band around the polynomial (a StatsPAI
        addition; not shown when ``covs`` is given). Its standard error is
        that of the side's (weighted) least-squares fit on the rows with a
        positive kernel weight: the classical one, the HC1 sandwich when
        ``kernel`` is not uniform, CR1 with ``cluster=``.
    donut : float, default 0
        If > 0, shades the donut region |x - c| <= donut.
    show_bw : bool, default False
        If True, shades the ``sp.rdrobust`` bandwidth window.
    h : float, optional
        Support of the global polynomial fit on each side (R's ``h``);
        defaults to the full range of ``x`` on that side.
    covs : list of str, optional
        Covariates, adjusted for as R ``rdplot(covs=, covs_eval='mean')``
        does.
    weights : str, optional
        Observation weights for the polynomial fit. A row of weight zero
        counts in the bins, as in R ``rdplot``; one with a missing weight is
        dropped with a warning.
    cluster : str, optional
        Cluster column: the per-bin intervals become cluster-robust (Stata
        ``mean y, vce(cluster c)`` within each bin, ``t(G - 1)``), and so does
        the shaded band around the polynomial (CR1). R ``rdplot`` has no
        cluster option; without it the intervals assume independent
        observations.
    hide_ci : bool, default False
        If True, suppress all interval displays.
    scatter : bool, default True
        Show binned means.
    ax : matplotlib Axes, optional
    figsize : tuple
    title, x_label, y_label : str, optional
    masspoints : {'adjust', 'check', 'off'}, default 'adjust'
        R ``rdplot(masspoints=)``. ``'adjust'`` switches the spacings bin
        selectors to their polynomial-regression versions when 20% or more
        of either side are mass points; ``'check'`` only reports the share;
        ``'off'`` ignores mass points (the Gow and Lubberink RD chapter
        passes it).
    support : (float, float), optional
        Extended support ``(lower, upper)`` of the running variable used to
        build the bins, as in R / Stata ``rdplot(support=)``. An end
        replaces the sample minimum / maximum only when it lies outside it,
        so ``support=(-100, 100)`` with ``nbins=(20, 20)`` gives bins of
        width 5 even when the data stop short of 100. The global
        polynomial is then drawn over the extended range too (unless ``h``
        is given). Default is the sample range.
    parity : {'r', 'stata'}, optional
        Whose bins to draw where R's and Stata's ``rdplot`` differ. ``None``
        and ``'r'`` follow R. ``'stata'`` cuts quantile-spaced bins at
        ``pctile``'s quantiles instead of R's default (type 7) ones, and lets
        the two innermost of them end at the cutoff; with
        ``covs`` it takes the standard error of a bin from the fitted values
        of ``y`` on the bin indicators and the covariates, which leaves the
        residuals out; and a bin with one observation has a missing standard
        error instead of zero.

        .. versionadded:: 1.62.0

    Returns
    -------
    (fig, ax)
        ``fig.rdplot_data`` carries the numbers.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(42)
    >>> n = 1000
    >>> x = rng.uniform(-1, 1, n)
    >>> y = 0.5 * x + 2.0 * (x >= 0) + rng.normal(0, 0.4, n)
    >>> df = pd.DataFrame({'y': y, 'x': x})
    >>> fig, ax = sp.rdplot(df, y='y', x='x', c=0, title='RD plot')
    >>> fig.rdplot_data["J"]  # bins left / right of the cutoff
    (23, 23)
    >>> fig.savefig('rd_plot.png')  # doctest: +SKIP

    Typical flow: visualise first, then estimate with :func:`rdrobust`:

    >>> result = sp.rdrobust(df, y='y', x='x', c=0)
    >>> abs(result.estimate - 2.0) < 0.3
    True
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        raise ImportError("matplotlib required. Install: pip install matplotlib")
    from ._rdplot_core import rdplot_numbers

    if kernel not in ("uniform", "triangular", "epanechnikov"):
        raise MethodIncompatibility(
            f"kernel must be 'uniform', 'triangular' or 'epanechnikov'; got {kernel!r}"
        )
    check_columns(
        data,
        {"y": y, "x": x, "covs": covs, "weights": weights, "cluster": cluster},
        function="sp.rdplot",
    )
    Y = data[y].to_numpy(dtype=float)
    X = data[x].to_numpy(dtype=float)
    Zc = data[list(covs)].to_numpy(dtype=float) if covs else None
    Wo = data[weights].to_numpy(dtype=float) if weights else None
    Cl = data[cluster].to_numpy() if cluster else None

    res = rdplot_numbers(
        Y,
        X,
        c=float(c),
        p=int(p),
        nbins=nbins,
        binselect=binselect,
        kernel=kernel,
        h=h,
        weights=Wo,
        covs=Zc,
        ci=100.0 * ci_level,
        masspoints=masspoints,
        cluster=Cl,
        support=support,
        parity=parity,
    )
    vb, vp = res["vars_bins"], res["vars_poly"]
    n_left_bins = int(np.sum(vb["rdplot_mean_bin"] < c))

    # ---- Plot ----
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.get_figure()

    # Bandwidth window shading
    if show_bw:
        bw_h = None
        try:
            r = rdrobust(data, y=y, x=x, c=c, p=1, manipulation_test=False)
            bw_h = r.model_info["bandwidth_h"]
        except (ValueError, np.linalg.LinAlgError) as exc:
            warnings.warn(
                f"rdplot(show_bw=True): the rdrobust bandwidth could not be "
                f"computed ({exc}); no window is shaded.",
                RuntimeWarning,
                stacklevel=2,
            )
        if bw_h is not None:
            bw_h = bw_h[0] if isinstance(bw_h, tuple) else bw_h
            ax.axvspan(
                c - bw_h,
                c + bw_h,
                alpha=0.06,
                color="#3498DB",
                label=f"Bandwidth h = {bw_h:.3f}",
            )

    # Donut hole shading
    if donut > 0:
        ax.axvspan(
            c - donut,
            c + donut,
            alpha=0.12,
            color="#E74C3C",
            label=f"Donut ±{donut}",
            zorder=1,
        )

    xs = vp["rdplot_x"]
    ys = vp["rdplot_y"]
    half = len(xs) // 2
    grid_l, fit_l = xs[:half], ys[:half]
    grid_r, fit_r = xs[half:], ys[half:]

    # Pointwise CI band around the (kernel-weighted) global polynomial
    if shade_ci and not hide_ci and not covs:
        from ._rdplot_core import _kweight

        hl, hr = res["h"]
        kernel_weighted = str(kernel).lower() not in ("uniform", "uni")
        left = X < c
        ok = np.isfinite(X) & np.isfinite(Y)
        if Cl is not None:  # before the weights, which are read at these rows
            ok &= ~pd.isna(Cl)
        wl = _kweight(X[left & ok], c, hl, kernel)
        wr = _kweight(X[~left & ok], c, hr, kernel)
        if Wo is not None:
            wl, wr = wl * Wo[left & ok], wr * Wo[~left & ok]
        _, lo_l, hi_l = _weighted_poly_fit_ci(
            X[left & ok],
            Y[left & ok],
            p,
            grid_l,
            ci_level,
            wl,
            None if Cl is None else Cl[left & ok],
            robust=kernel_weighted,
        )
        _, lo_r, hi_r = _weighted_poly_fit_ci(
            X[~left & ok],
            Y[~left & ok],
            p,
            grid_r,
            ci_level,
            wr,
            None if Cl is None else Cl[~left & ok],
            robust=kernel_weighted,
        )
        ax.fill_between(grid_l, lo_l, hi_l, color="#E74C3C", alpha=0.12, zorder=2)
        ax.fill_between(grid_r, lo_r, hi_r, color="#3498DB", alpha=0.12, zorder=2)

    # Binned means with R's per-bin t intervals
    if scatter:
        bx, by = vb["rdplot_mean_bin"], vb["rdplot_mean_y"]
        if hide_ci:
            ax.scatter(bx, by, color="#2C3E50", s=30, alpha=0.8, zorder=3)
        else:
            yerr = np.vstack([by - vb["rdplot_ci_l"], vb["rdplot_ci_r"] - by])
            ax.errorbar(
                bx,
                by,
                yerr=yerr,
                fmt="o",
                color="#2C3E50",
                markersize=4,
                capsize=2,
                alpha=0.7,
                linewidth=0.8,
                zorder=3,
            )

    ax.plot(grid_l, fit_l, color="#E74C3C", linewidth=1.5, zorder=4)
    ax.plot(grid_r, fit_r, color="#3498DB", linewidth=1.5, zorder=4)
    ax.axvline(x=c, color="gray", linestyle="--", linewidth=0.8, alpha=0.7)

    ax.set_xlabel(x_label or x, fontsize=11)
    ax.set_ylabel(y_label or y, fontsize=11)
    ax.set_title(title or "RD Plot", fontsize=13)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=10)
    if donut > 0 or show_bw:
        ax.legend(fontsize=9, loc="best")
    fig.tight_layout()
    res["n_left_bins_plotted"] = n_left_bins
    fig.rdplot_data = res
    return fig, ax


def _weighted_poly_fit_ci(
    xv: np.ndarray,
    yv: np.ndarray,
    order: int,
    x_grid: np.ndarray,
    level: float,
    weights: Optional[np.ndarray] = None,
    cluster: Optional[np.ndarray] = None,
    robust: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Weighted global polynomial fit with pointwise confidence intervals.

    The rows are those of positive weight. The coefficient covariance is the
    classical one, as ``predict(lm(weights=), se.fit = TRUE)``; with
    ``robust`` the HC1 sandwich, which is what a kernel-weighted fit needs
    (kernel weights say how near a unit is, not how precise its outcome is);
    with ``cluster`` CR1 (``G/(G-1) (n-1)/(n-k)``), as ``regress [aw=],
    vce(cluster)``.
    """
    if weights is not None:
        keep = np.asarray(weights) > 0
        xv, yv, weights = xv[keep], yv[keep], np.asarray(weights)[keep]
        cluster = None if cluster is None else cluster[keep]
    n = len(xv)
    order = min(order, n - 1)
    if n < 3:
        nan_arr = np.full(len(x_grid), np.nan)
        return nan_arr, nan_arr, nan_arr

    # Powers of the centred and scaled score: the raw powers of a score far
    # from zero (a cutoff at 2000, say) are collinear to working precision.
    mid = 0.5 * (float(np.min(xv)) + float(np.max(xv)))
    half = float(np.max(np.abs(xv - mid))) or 1.0
    V_data = np.vander((xv - mid) / half, order + 1)
    V_grid = np.vander((np.asarray(x_grid, dtype=float) - mid) / half, order + 1)
    sqw = np.ones(n) if weights is None else np.sqrt(weights)
    k = order + 1

    try:
        coef_map = _pinv(V_data * sqw[:, None])
        beta = coef_map @ (yv * sqw)
        fit = V_grid @ beta
        score = (yv - V_data @ beta) * sqw
        if n <= k:  # an exact fit has no residual to measure the noise with
            cov_beta = np.full((k, k), np.nan)
        elif cluster is not None:
            codes = pd.factorize(cluster)[0]
            G = int(codes.max()) + 1
            sums = np.zeros((G, k))
            np.add.at(sums, codes, (coef_map * score).T)
            cov_beta = G / max(G - 1, 1) * (n - 1) / (n - k) * sums.T @ sums
        elif robust:
            parts = coef_map * score
            cov_beta = n / (n - k) * parts @ parts.T
        else:
            cov_beta = np.sum(score**2) / (n - k) * coef_map @ coef_map.T
        se = np.sqrt(np.maximum(np.sum((V_grid @ cov_beta) * V_grid, axis=1), 0))
    except (np.linalg.LinAlgError, ValueError):
        fit = np.full(len(x_grid), np.nan)
        se = np.full(len(x_grid), np.nan)

    z = stats.norm.ppf(1 - (1 - level) / 2)
    return fit, fit - z * se, fit + z * se


def rdplotdensity(
    data: pd.DataFrame,
    x: str,
    c: float = 0,
    p: int = 2,
    n_grid: int = 50,
    h: Optional[Union[float, Tuple[float, float]]] = None,
    ci_level: float = 0.95,
    hist: bool = True,
    nbins: int = 30,
    ax: Optional[Any] = None,
    figsize: Tuple[float, float] = (10, 7),
    title: Optional[str] = None,
) -> Tuple[Any, Any]:
    """
    Density of the running variable on each side of the cutoff.

    The Python counterpart of R ``rddensity::rdplotdensity(rddensity(X),
    X)``: on each side, the local-polynomial density estimator of
    Cattaneo, Jansson & Ma (R ``lpdensity``) is evaluated on an evenly
    spaced grid over ``[c - 3 h_l, c + 3 h_r]`` (clipped to the data) with
    the ``rddensity`` bandwidths, order ``p`` for the curve and ``p + 1``
    for the robust bias-corrected band, the triangular kernel, the
    mass-point-adjusted empirical CDF and R's side scaling
    ``n_side / (n - 1)``. The numbers are returned on the figure as
    ``fig.rdplotdensity_data`` (``Estl`` / ``Estr`` with R's columns
    ``grid, bw, nh, f_p, f_q, se_p, se_q``).

    Through 1.28.0 this used a rule-of-thumb bandwidth, a per-side
    empirical CDF that rescaled each curve by ``n / n_side`` (roughly
    doubling both densities), and a heuristic standard error.

    Parameters
    ----------
    data : pd.DataFrame
    x : str
        Running variable.
    c : float, default 0
        Cutoff.
    p : int, default 2
        Local polynomial order (``rddensity``'s ``p``).
    n_grid : int, default 50
        Grid points per side (R's ``plotN``, whose default is 10).
    h : float or (float, float), optional
        Bandwidths ``(h_left, h_right)``; by default those of
        :func:`sp.rddensity` at the same ``c`` and ``p``.
    ci_level : float, default 0.95
        Level of the robust bias-corrected band ``f_q ± z se_q``.
    hist : bool, default True
        Overlay a density-scaled histogram.
    nbins : int, default 30
        Histogram bins per side.
    ax : matplotlib Axes, optional
    figsize : tuple
    title : str, optional

    Returns
    -------
    (fig, ax)
        ``fig.rdplotdensity_data`` carries the numbers.

    References
    ----------
    cattaneo2020simple

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(42)
    >>> df = pd.DataFrame({"x": rng.uniform(-1, 1, 500)})
    >>> fig, ax = sp.rdplotdensity(df, x="x", c=0)
    >>> est = fig.rdplotdensity_data["Estl"]
    >>> bool(abs(est["f_p"][-1] - 0.5) < 0.2)  # U(-1, 1) has density 1/2
    True
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        raise ImportError("matplotlib required. Install: pip install matplotlib")
    from ._rdplot_core import lpdensity_numbers

    check_columns(data, {"x": x}, function="sp.rdplotdensity")
    X = data[x].to_numpy(dtype=float)
    X = X[np.isfinite(X)]
    n = len(X)
    x_left = X[X < c]
    x_right = X[X >= c]

    if h is None:
        from ..diagnostics.rddensity import rddensity as _rddensity

        dens = _rddensity(pd.DataFrame({"x": X}), x="x", c=c, p=p)
        h_l = float(dens.model_info["bandwidth_left"])
        h_r = float(dens.model_info["bandwidth_right"])
    elif np.ndim(h) == 0:
        h_l = h_r = float(h)  # type: ignore[arg-type]
    else:
        h_l, h_r = (float(v) for v in h)  # type: ignore[union-attr]

    lo = max(float(X.min()), c - 3 * h_l)
    hi = min(float(X.max()), c + 3 * h_r)
    grid_l = np.linspace(lo, c, n_grid)
    grid_l[-1] = c
    grid_r = np.linspace(c, hi, n_grid)
    grid_r[0] = c
    est_l = lpdensity_numbers(
        x_left, grid_l, h_l, p=p, q=p + 1, scale=len(x_left) / (n - 1)
    )
    est_r = lpdensity_numbers(
        x_right, grid_r, h_r, p=p, q=p + 1, scale=len(x_right) / (n - 1)
    )
    z = stats.norm.ppf(1 - (1 - ci_level) / 2)

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.get_figure()

    if hist:
        # Density-scaled on the full sample, so bars and curves share a scale.
        w_all = np.full(n, 1.0 / n)
        for side, rng_, col in (
            (x_left, (float(X.min()), c), "#E74C3C"),
            (x_right, (c, float(X.max())), "#3498DB"),
        ):
            width = (rng_[1] - rng_[0]) / nbins
            if len(side) and width > 0:
                ax.hist(
                    side,
                    bins=nbins,
                    range=rng_,
                    weights=w_all[: len(side)] / width,
                    alpha=0.2,
                    color=col,
                )

    for est, col, lab in (
        (est_l, "#E74C3C", "Left of cutoff"),
        (est_r, "#3498DB", "Right of cutoff"),
    ):
        ok = np.isfinite(est["f_p"])
        ax.plot(est["grid"][ok], est["f_p"][ok], color=col, linewidth=2, label=lab)
        okq = np.isfinite(est["f_q"]) & np.isfinite(est["se_q"])
        ax.fill_between(
            est["grid"][okq],
            (est["f_q"] - z * est["se_q"])[okq],
            (est["f_q"] + z * est["se_q"])[okq],
            color=col,
            alpha=0.15,
        )

    ax.axvline(x=c, color="gray", linestyle="--", linewidth=1, alpha=0.7)
    ax.set_xlabel(x, fontsize=11)
    ax.set_ylabel("Density", fontsize=11)
    ax.set_title(title or "Density Discontinuity at Cutoff", fontsize=13)
    ax.legend(fontsize=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=10)
    fig.tight_layout()
    fig.rdplotdensity_data = {"Estl": est_l, "Estr": est_r, "h": (h_l, h_r)}
    return fig, ax


def _parse_data(
    data: pd.DataFrame,
    y: str,
    x: str,
    c: float,
    fuzzy: Optional[str],
    covs: Optional[List[str]],
    extra: Optional[List[str]] = None,
    return_mask: bool = False,
) -> Any:
    """Parse and validate RD data.

    Returns (Y, X_centered, D_or_None, Z_covariates_or_None), plus the
    row mask of ``data`` that was kept when ``return_mask=True``. Columns in
    ``extra`` (cluster, weights) join the complete-case rule, as in R's
    ``rdrobust`` (``na.ok`` also requires a non-missing cluster / weight).
    Covariates are returned as a matrix (n, k) for inclusion in the
    local polynomial (covariate-adjusted estimation per Calonico et al. 2019),
    rather than being partialled out globally.
    """
    data = _require_dataframe(data, "data")
    y = _require_column_name(y, "y")
    x = _require_column_name(x, "x")
    if fuzzy is not None:
        fuzzy = _require_column_name(fuzzy, "fuzzy")
    covs = _coerce_optional_column_list(covs, "covs")
    _check_rd_columns(data, {"y": y, "x": x, "fuzzy": fuzzy or None, "covs": covs})

    # a string or categorical column cannot enter the local regression; say
    # which one it is (Stata's rdrobust stops with r(2000) on the same input)
    for role, col in [("outcome", y), ("running variable", x), ("fuzzy", fuzzy)] + [
        ("covariate", name) for name in (covs or []) if name in data.columns
    ]:
        if col and not (
            pd.api.types.is_numeric_dtype(data[col])
            or pd.api.types.is_bool_dtype(data[col])
        ):
            raise MethodIncompatibility(
                f"rdrobust: the {role} {col!r} is not numeric "
                f"(dtype {data[col].dtype}).",
                recovery_hint="Encode it as numbers first; a categorical "
                "covariate enters as indicator columns, e.g. "
                "pd.get_dummies(df[col], drop_first=True, dtype=float).",
                diagnostics={"column": col, "dtype": str(data[col].dtype)},
            )
    # inf is refused, not dropped as missing (it used to be dropped silently
    # by the isfinite mask below, with no listwise-deletion note)
    require_finite(
        data, [y, x, fuzzy, *(covs or []), *(extra or [])], function="sp.rdrobust"
    )
    Y = data[y].values.astype(float)
    X_c = data[x].values.astype(float) - c
    D = data[fuzzy].values.astype(float) if fuzzy else None

    # Drop NaN
    valid = np.isfinite(Y) & np.isfinite(X_c)
    if D is not None:
        valid &= np.isfinite(D)
    if covs:
        for col in covs:
            valid &= np.isfinite(data[col].values.astype(float))
    for col in extra or []:
        valid &= data[col].notna().to_numpy()

    Y, X_c = Y[valid], X_c[valid]
    if D is not None:
        D = D[valid]
    if len(Y) == 0:
        raise DataInsufficient(
            "No finite RD observations remain after dropping missing values.",
            diagnostics={"y": y, "x": x},
        )

    # Return covariates as matrix for inclusion in local polynomial
    Z = None
    if covs:
        Z = np.column_stack([data.loc[valid, col].values.astype(float) for col in covs])
        # Covariates enter on their own scale, as in R / Stata rdrobust. Do
        # NOT demean them: the fuzzy bandwidth cascade forms its delta-method
        # weights from each side's *levels* tau_Y / tau_T at the cutoff
        # (``rdrobust_bw`` at nu = 0), and those levels move with the
        # covariates' location. Demeaning here (as through 2026-10-18) left
        # the fuzzy + covs mserd h 4e-3 to 5e-3 (relative) off rdrobust 4.0.0
        # while b, every sharp bandwidth and every fixed-h estimate matched.

    if return_mask:
        return Y, X_c, D, Z, valid
    return Y, X_c, D, Z


# ======================================================================
# Core local polynomial estimator
# ======================================================================


def _rd_estimate(
    Y: np.ndarray,
    X_c: np.ndarray,
    left: np.ndarray,
    right: np.ndarray,
    h: Bandwidth,
    p: int,
    kernel: str,
    cluster_col: Optional[str],
    cluster_vals: Optional[np.ndarray],
    deriv: int = 0,
    covs: Optional[np.ndarray] = None,
) -> Tuple[float, float, int, int]:
    """
    Estimate RD effect via separate local polynomial on each side.

    Parameters
    ----------
    h : float or tuple of (float, float)
        Bandwidth. If tuple, (h_left, h_right) for separate bandwidths.
    deriv : int
        Which derivative to extract. 0 = intercept (standard RD),
        1 = first derivative (regression kink design), etc.
    covs : np.ndarray, optional
        Covariate matrix (n, k). If provided, covariates are included
        in the local polynomial (covariate-adjusted estimation).

    Returns (tau, se, n_eff_left, n_eff_right).
    """
    if isinstance(h, tuple):
        h_l, h_r = h
    else:
        h_l = h_r = h

    beta_l, vcov_l, n_l = _local_poly_wls(
        Y[left],
        X_c[left],
        h_l,
        p,
        kernel,
        cluster_vals[left] if cluster_vals is not None else None,
        covs=covs[left] if covs is not None else None,
    )
    beta_r, vcov_r, n_r = _local_poly_wls(
        Y[right],
        X_c[right],
        h_r,
        p,
        kernel,
        cluster_vals[right] if cluster_vals is not None else None,
        covs=covs[right] if covs is not None else None,
    )

    # For deriv-th derivative: coefficient is beta[deriv] * deriv!
    d = min(deriv, len(beta_r) - 1, len(beta_l) - 1)
    scale = float(factorial(d)) if d > 0 else 1.0
    tau = float((beta_r[d] - beta_l[d]) * scale)
    se = float(np.sqrt((vcov_r[d, d] + vcov_l[d, d])) * scale)

    return tau, se, n_l, n_r


# ======================================================================
# Bandwidth selection
# ======================================================================


def _cer_factor(n: int, p: int = 1) -> float:
    """CER shrinkage factor: h_CER = h_MSE * n^{-1/((2p+3)(2p+5))}.

    From Calonico, Cattaneo, Farrell (2020, Econometrics Journal, Theorem 1).
    The CER-optimal bandwidth shrinks the MSE-optimal bandwidth to
    improve coverage error of robust bias-corrected CIs.

    For p=1: exponent = -1/35 ≈ -0.02857.
    For p=2: exponent = -1/63 ≈ -0.01587.
    """
    if n <= 1:
        return 1.0
    rate_exponent = 1.0 / ((2 * p + 3) * (2 * p + 5))
    return float(n ** (-rate_exponent))


def _select_bandwidth(
    Y: np.ndarray,
    X_c: np.ndarray,
    left: np.ndarray,
    right: np.ndarray,
    p: int,
    kernel: str,
    bwselect: str = "mserd",
    n_total: Optional[int] = None,
) -> "float | Tuple[float, float]":
    """
    Bandwidth selection for local polynomial RD.

    Combines ideas from IK (2012) and CCT (2014, 2020).

    Parameters
    ----------
    bwselect : str
        MSE-optimal: 'mserd', 'msetwo', 'msecomb1', 'msecomb2'.
        CER-optimal: 'cerrd', 'certwo', 'cercomb1', 'cercomb2'.

    Returns
    -------
    float or tuple of (float, float)
    """
    n = len(Y)
    if n_total is None:
        n_total = n
    sd_x = np.std(X_c)
    x_range = np.ptp(X_c)

    # Pilot bandwidth (Silverman rule)
    h_pilot = 1.06 * sd_x * n ** (-1 / 5)

    y_l, x_l = Y[left], X_c[left]
    y_r, x_r = Y[right], X_c[right]

    # 1. Density at cutoff
    n_near = np.sum(np.abs(X_c) <= h_pilot)
    f_c = n_near / (2 * h_pilot * n) if h_pilot > 0 and n > 0 else 1.0
    f_c = max(f_c, 1e-10 / sd_x if sd_x > 0 else 1e-10)

    # 2. Conditional variance on each side (from local linear residuals)
    sigma2_l = _local_residual_var(y_l, x_l, h_pilot, kernel)
    sigma2_r = _local_residual_var(y_r, x_r, h_pilot, kernel)

    # 3. Second derivative on each side (curvature → bias)
    h_deriv = max(np.median(np.abs(X_c)), h_pilot) * 1.5
    m2_l = _estimate_second_deriv(y_l, x_l, h_deriv, kernel)
    m2_r = _estimate_second_deriv(y_r, x_r, h_deriv, kernel)

    C_K = _kernel_mse_constant(kernel)

    # --- Compute all MSE-optimal bandwidths ---
    # Common (mserd)
    bias_sq_common = ((m2_r - m2_l) / 2) ** 2
    # curvature in units of sd(Y) / h_pilot²
    size_l, size_r = (np.var(v) / h_pilot**4 if len(v) else 0.0 for v in (y_l, y_r))
    if bias_sq_common <= 1e-12 * max(size_l, size_r):
        h_mserd = h_pilot
    else:
        h_mserd = (C_K * (sigma2_l + sigma2_r) / (f_c * bias_sq_common * n)) ** (1 / 5)
    h_mserd = float(np.clip(h_mserd, 0.02 * x_range, 0.98 * x_range))

    # Separate (msetwo)
    h_mse_l = _side_optimal_bw(
        sigma2_l, m2_l, f_c, len(x_l), C_K, h_pilot, x_range, size_l
    )
    h_mse_r = _side_optimal_bw(
        sigma2_r, m2_r, f_c, len(x_r), C_K, h_pilot, x_range, size_r
    )

    # CER shrinkage factor
    cer = _cer_factor(n, p)

    # --- Route to requested method ---
    if bwselect == "mserd":
        return h_mserd
    elif bwselect == "msetwo":
        return (h_mse_l, h_mse_r)
    elif bwselect == "msecomb1":
        # min of common and each separate
        h_min = min(h_mserd, h_mse_l, h_mse_r)
        return float(h_min)
    elif bwselect == "msecomb2":
        # median of common, left, right
        h_med = float(np.median([h_mserd, h_mse_l, h_mse_r]))
        return h_med
    elif bwselect == "cerrd":
        return float(h_mserd * cer)
    elif bwselect == "certwo":
        return (h_mse_l * cer, h_mse_r * cer)
    elif bwselect == "cercomb1":
        h_cerrd = h_mserd * cer
        h_cer_l = h_mse_l * cer
        h_cer_r = h_mse_r * cer
        return float(min(h_cerrd, h_cer_l, h_cer_r))
    elif bwselect == "cercomb2":
        h_cerrd = h_mserd * cer
        h_cer_l = h_mse_l * cer
        h_cer_r = h_mse_r * cer
        return float(np.median([h_cerrd, h_cer_l, h_cer_r]))
    else:
        return h_mserd


def _side_optimal_bw(
    sigma2: float,
    m2: float,
    f_c: float,
    n_side: int,
    C_K: float,
    h_pilot: float,
    x_range: float,
    size: float,
) -> float:
    """MSE-optimal bandwidth for one side of the cutoff. ``size`` is the
    squared curvature of a function that moves by one standard deviation of
    the outcome over the pilot bandwidth."""
    bias_sq = m2**2
    if bias_sq <= 1e-12 * size or n_side < 5:
        h_opt = h_pilot
    else:
        h_opt = (C_K * sigma2 / (f_c * bias_sq * n_side)) ** (1 / 5)
    return float(np.clip(h_opt, 0.02 * x_range, 0.98 * x_range))


def _local_residual_var(
    y: np.ndarray,
    x: np.ndarray,
    h: float,
    kernel: str,
) -> float:
    """Conditional variance at x = 0 from local linear residuals."""
    u = x / h
    in_bw = np.abs(u) <= 1
    if in_bw.sum() < 5:
        return float(np.var(y)) if len(y) > 0 else 1.0

    y_bw, x_bw, w_bw = y[in_bw], x[in_bw], _kernel_fn(u[in_bw], kernel)

    # Local linear WLS
    X = np.column_stack([np.ones(len(x_bw)), x_bw])
    sqw = np.sqrt(w_bw)
    Xw = X * sqw[:, np.newaxis]
    yw = y_bw * sqw

    try:
        beta = _lstsq(Xw, yw, rcond=None)[0]
        resid = y_bw - X @ beta
        return float(np.average(resid**2, weights=w_bw))
    except Exception as exc:
        from ..core._fallback import warn_fallback

        warn_fallback(
            "rdrobust pilot residual-variance fit",
            exc,
            "using the unconditional variance inside the pilot bandwidth,"
            " so the selected bandwidth may be off",
        )
        return float(np.var(y_bw))


def _estimate_second_deriv(
    y: np.ndarray,
    x: np.ndarray,
    h: float,
    kernel: str,
) -> float:
    """Estimate m''(0) using local cubic regression."""
    u = x / h
    in_bw = np.abs(u) <= 1
    if in_bw.sum() < 6:
        return 0.0

    y_bw = y[in_bw]
    w_bw = _kernel_fn(u[in_bw], kernel)

    # Local cubic in x / h, so that lstsq sees columns of one size:
    # y = β0 + β1*u + β2*u² + β3*u³
    X = np.column_stack([u[in_bw] ** j for j in range(4)])
    sqw = np.sqrt(w_bw)
    Xw = X * sqw[:, np.newaxis]
    yw = y_bw * sqw

    try:
        beta = _lstsq(Xw, yw, rcond=None)[0]
        return float(2 * beta[2] / h**2)  # m''(0) = 2 * β₂ / h²
    except Exception as exc:
        from ..core._fallback import warn_fallback

        warn_fallback(
            "rdrobust pilot curvature (local cubic) fit",
            exc,
            "treating the second derivative as zero, which keeps the "
            "pilot bandwidth instead of the MSE-optimal one",
        )
        return 0.0


# ======================================================================
# Shared primitives (canonical definitions live in ._core)
# ======================================================================

from ._core import _kernel_fn, _kernel_mse_constant, _local_poly_wls  # noqa: F401, E402

# ======================================================================
# rbc bootstrap (Cattaneo, Jansson & Ma, arXiv:2512.00566, 2026)
# ======================================================================


def _rbc_bootstrap(
    *,
    Y: np.ndarray,
    X_c: np.ndarray,
    D: Optional[np.ndarray],
    Z: Optional[np.ndarray],
    left: np.ndarray,
    right: np.ndarray,
    h: Bandwidth,
    b: Bandwidth,
    p: int,
    q: int,
    kernel: str,
    deriv: int,
    cluster_vals: Optional[np.ndarray],
    alpha: float,
    n_boot: int,
    random_state: Optional[int],
    tau_bc: float,
    se_robust: float,
) -> Dict[str, Any]:
    """Studentised robust-bias-corrected percentile bootstrap.

    Implements Algorithm 1 of Cattaneo, Jansson & Ma (2026, arXiv:2512.00566):

    1. Compute the point estimate ``tau_bc`` and robust SE ``se_robust``
       on the original sample (already done upstream).
    2. For b = 1..B:
       a. Resample with replacement within ``[-h, +h]`` from each side
          (stratified nonparametric bootstrap).  For cluster data,
          resample clusters.
       b. Recompute ``tau_bc*_b`` and ``se*_b`` using the same bandwidths.
       c. Form studentised statistic  t*_b = (tau_bc*_b - tau_bc) / se*_b.
    3. Invert the empirical distribution of t*_b to get the 1-α CI:
       CI = [tau_bc - q_{1-α/2} * se_robust,
             tau_bc - q_{α/2} * se_robust]
       using the bootstrap quantiles of t*.

    This is the "rbc-bootstrap" variant (Section 3.2 of the paper) that
    delivers shorter intervals than the analytic robust CI without
    sacrificing coverage.
    """
    se_floor = 1e-10 * float(np.max(np.abs(Y))) if len(Y) else 0.0
    if isinstance(h, tuple):
        h_l, h_r = h
    else:
        h_l = h_r = h
    if isinstance(b, tuple):
        b_l, b_r = b
    else:
        b_l = b_r = b
    bw_max_l = max(h_l, b_l)
    bw_max_r = max(h_r, b_r)

    idx_l = np.where(left & (X_c >= -bw_max_l))[0]
    idx_r = np.where(right & (X_c <= bw_max_r))[0]
    if idx_l.size < p + 2 or idx_r.size < p + 2:
        raise DataInsufficient(
            "rbc bootstrap: too few observations inside the effective "
            f"bandwidth (left={idx_l.size}, right={idx_r.size}).",
            recovery_hint="Increase bandwidth or reduce polynomial order.",
            diagnostics={
                "left": int(idx_l.size),
                "right": int(idx_r.size),
                "minimum_per_side": int(p + 2),
            },
        )
    have_cluster = cluster_vals is not None

    rng = np.random.default_rng(random_state)
    t_star = np.empty(n_boot)
    n_ok = 0
    for _ in range(n_boot):
        if have_cluster:
            assert cluster_vals is not None
            # Cluster bootstrap: resample clusters on each side.
            cl_l = cluster_vals[idx_l]
            cl_r = cluster_vals[idx_r]
            uniq_l = np.unique(cl_l)
            uniq_r = np.unique(cl_r)
            pick_l = rng.choice(uniq_l, size=uniq_l.size, replace=True)
            pick_r = rng.choice(uniq_r, size=uniq_r.size, replace=True)
            parts_l = [idx_l[cl_l == c] for c in pick_l]
            parts_r = [idx_r[cl_r == c] for c in pick_r]
            draw_l = np.concatenate(parts_l)
            draw_r = np.concatenate(parts_r)
            # A cluster drawn k times is k clusters of the draw: each copy
            # gets its own id. With the original labels the copies were
            # one cluster to the draw's cluster-robust variance, which
            # made se* too large for the spread of tau* and the bootstrap
            # t too narrow.
            drawn_ids = np.repeat(
                np.arange(len(parts_l) + len(parts_r)),
                [len(part) for part in parts_l + parts_r],
            )
        else:
            draw_l = rng.choice(idx_l, size=idx_l.size, replace=True)
            draw_r = rng.choice(idx_r, size=idx_r.size, replace=True)
            drawn_ids = None

        draw = np.concatenate([draw_l, draw_r])
        Yb = Y[draw]
        Xb = X_c[draw]
        lb = Xb < 0
        rb = Xb >= 0
        if lb.sum() < p + 2 or rb.sum() < p + 2:
            continue
        Zb = Z[draw] if Z is not None else None
        cl_b = drawn_ids

        try:
            tb_conv, _, _, _ = _rd_estimate(
                Yb,
                Xb,
                lb,
                rb,
                h,
                p,
                kernel,
                "cluster" if have_cluster else None,
                cl_b,
                deriv=deriv,
                covs=Zb,
            )
            tb_bc, sb_bc, _, _ = _rd_estimate(
                Yb,
                Xb,
                lb,
                rb,
                b,
                q,
                kernel,
                "cluster" if have_cluster else None,
                cl_b,
                deriv=deriv,
                covs=Zb,
            )
            if D is not None:
                Db = D[draw]
                fs_conv, _, _, _ = _rd_estimate(
                    Db,
                    Xb,
                    lb,
                    rb,
                    h,
                    p,
                    kernel,
                    None,
                    None,
                    deriv=deriv,
                    covs=Zb,
                )
                fs_bc, _, _, _ = _rd_estimate(
                    Db,
                    Xb,
                    lb,
                    rb,
                    b,
                    q,
                    kernel,
                    None,
                    None,
                    deriv=deriv,
                    covs=Zb,
                )
                if abs(fs_bc) < 1e-10:
                    continue
                tb_bc /= fs_bc
                sb_bc /= abs(fs_bc)
        except Exception:
            continue

        # A replicate with no residual variation has a standard error of
        # zero up to rounding (exactly 0 or about 1e-17, depending on the
        # BLAS); studentising by it gives a meaningless statistic.
        if not np.isfinite(sb_bc) or sb_bc <= se_floor:
            continue
        t_star[n_ok] = (tb_bc - tau_bc) / sb_bc
        n_ok += 1

    if n_ok < max(99, int(0.5 * n_boot)):
        raise ConvergenceFailure(
            f"rbc bootstrap only produced {n_ok}/{n_boot} valid replicates; "
            "increase bandwidth or reduce polynomial order.",
            recovery_hint="Increase bandwidth, reduce polynomial order, or raise n_boot.",
            diagnostics={"valid_replicates": int(n_ok), "n_boot": int(n_boot)},
        )
    t_valid = t_star[:n_ok]
    q_hi = float(np.quantile(t_valid, 1 - alpha / 2))
    q_lo = float(np.quantile(t_valid, alpha / 2))
    ci = (tau_bc - q_hi * se_robust, tau_bc - q_lo * se_robust)
    pval = 2.0 * min(
        float((t_valid <= -abs(tau_bc / se_robust)).mean()) + 0.5 / n_ok,
        float((t_valid >= abs(tau_bc / se_robust)).mean()) + 0.5 / n_ok,
    )
    return {
        "ci": ci,
        "pvalue": float(pval),
        "quantiles": (q_lo, q_hi),
        "n_boot": int(n_boot),
        "_n_ok": n_ok,
        "reference": "Cattaneo-Jansson-Ma 2026 (arXiv:2512.00566)",
    }
