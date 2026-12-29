"""
Traditional OLS event study (lead/lag) estimator.

Estimates dynamic treatment effects via relative-time dummies in a
two-way fixed effects framework.  Unlike the Callaway-Sant'Anna or
Sun-Abraham estimators (which correct for heterogeneous treatment timing),
this implements the **classic event study** that is standard in applied
economics when treatment timing is uniform or the researcher wants the
conventional specification.

Model
-----
Y_{it} = α_i + λ_t + Σ_{k≠-1} β_k · 1{t − g_i = k} + X_{it}'γ + ε_{it}

where g_i is unit i's treatment time, k indexes relative time, and
k = −1 is the omitted reference period.

References
----------
Freyaldenhoven, S., Hansen, C. and Shapiro, J.M. (2019).
"Pre-event Trends in the Panel Event-Study Design."
*American Economic Review*, 109(9), 3307-3338. [@freyaldenhoven2019event]

Roth, J. (2022).
"Pretest with Caution: Event-Study Estimates After Testing for Parallel
Trends." *American Economic Review: Insights*, 4(3), 305-322. [@roth2022pretest]
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy import stats as sp_stats

from .._aliases import accepts_aliases
from .._input_validation import MissingPolicy, check_columns, checks_input, weight_rule
from ..core._call_record import records_call
from ..core._covariates import expands_categorical_covariates as _expands_categorical
from ..core._linalg import pinv as _pinv
from ..core._vcov_spec import accepts_vce
from ..core.results import CausalResult
from ..exceptions import MethodIncompatibility
from . import _crit
from ._core import fe_dof_not_nested as _fe_dof_not_nested

RefPeriodSpec = Union[int, Tuple[str, int], Sequence[int]]

_INTERVAL_OPS = ("<=", "<", ">=", ">")


def _resolve_ref_set(
    ref_period: RefPeriodSpec,
    min_lag: int,
    max_lag: int,
) -> Tuple[List[int], Any]:
    """Normalise ``ref_period`` into an explicit set of omitted relative times.

    Accepts a plain ``int`` (classic behaviour), an interval spec such as
    ``("<=", -50)`` / ``(">=", 20)``, or an explicit span ``[-3, -2, -1]``.

    Returns ``(sorted_ref_times, canonical_spec)``.
    """
    candidates = list(range(min_lag, max_lag + 1))
    window_repr = f"window=({min_lag}, {max_lag})"

    def _fail(msg: str, fix: str) -> "MethodIncompatibility":
        return MethodIncompatibility(
            f"event_study: {msg}",
            recovery_hint=fix,
            diagnostics={
                "ref_period": repr(ref_period),
                "window": (min_lag, max_lag),
            },
        )

    # --- interval form: ("<=", v) / (">=", v) ------------------------------ #
    is_interval = (
        isinstance(ref_period, (tuple, list))
        and len(ref_period) == 2
        and isinstance(ref_period[0], str)
    )
    if is_interval:
        op, raw = ref_period[0], ref_period[1]
        if op not in _INTERVAL_OPS:
            raise _fail(
                f"unknown interval operator {op!r} in ref_period={ref_period!r}.",
                "Use one of "
                f"{list(_INTERVAL_OPS)}, e.g. ref_period=('<=', {min_lag}).",
            )
        if isinstance(raw, (bool, np.bool_)) or not isinstance(raw, (int, np.integer)):
            raise _fail(
                f"interval bound {raw!r} in ref_period={ref_period!r} must be an "
                "integer relative period.",
                f"e.g. ref_period=('{op}', {min_lag}).",
            )
        bound = int(raw)
        if op == "<=":
            ref_times = [t for t in candidates if t <= bound]
        elif op == "<":
            ref_times = [t for t in candidates if t < bound]
        elif op == ">=":
            ref_times = [t for t in candidates if t >= bound]
        else:
            ref_times = [t for t in candidates if t > bound]
        if not ref_times:
            raise _fail(
                f"ref_period={ref_period!r} selects no relative period inside "
                f"{window_repr}: the bound {bound} lies outside the window.",
                "Widen the window or move the bound inside it, e.g. "
                f"ref_period=('{op}', "
                f"{min_lag if op in ('<=', '<') else max_lag}).",
            )
        canonical: Any = (op, bound)
    # --- explicit span: [-3, -2, -1] --------------------------------------- #
    elif isinstance(ref_period, (list, tuple, set, np.ndarray)):
        raw_list = list(ref_period)
        if not raw_list:
            raise _fail(
                "ref_period is an empty sequence; there is nothing to omit.",
                "Pass an int (ref_period=-1), an interval "
                "(ref_period=('<=', -50)), or a non-empty span "
                "(ref_period=[-3, -2, -1]).",
            )
        bad = [
            v
            for v in raw_list
            if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer))
        ]
        if bad:
            raise _fail(
                f"ref_period span contains non-integer entries {bad!r}.",
                "Pass integer relative periods, e.g. ref_period=[-3, -2, -1].",
            )
        ref_times = sorted({int(v) for v in raw_list})
        outside = [t for t in ref_times if t not in candidates]
        if outside:
            raise _fail(
                f"ref_period span {ref_times!r} contains period(s) {outside!r} "
                f"outside {window_repr}.",
                f"Either widen the window (e.g. window=("
                f"{min(min_lag, min(ref_times))}, "
                f"{max(max_lag, max(ref_times))})) or drop those periods, e.g. "
                f"ref_period={[t for t in ref_times if t in candidates] or [-1]}.",
            )
        canonical = ref_times
    # --- plain int (classic) ----------------------------------------------- #
    else:
        if isinstance(ref_period, (bool, np.bool_)) or not isinstance(
            ref_period, (int, np.integer)
        ):
            raise _fail(
                f"ref_period={ref_period!r} must be an int, an interval such as "
                "('<=', -50), or a span such as [-3, -2, -1].",
                "e.g. ref_period=-1.",
            )
        r = int(ref_period)
        if r not in candidates:
            raise _fail(
                f"ref_period={r} lies outside {window_repr}, so there is no "
                "coefficient to omit and the design is unidentified.",
                f"Either pick a period inside the window (e.g. ref_period=-1) "
                f"or widen it, e.g. window=({min(min_lag, r)}, "
                f"{max(max_lag, r)}).",
            )
        ref_times = [r]
        canonical = r

    if len(ref_times) == len(candidates):
        raise _fail(
            f"ref_period={ref_period!r} omits every relative period in "
            f"{window_repr}; nothing is left to estimate.",
            "Shrink the reference span or widen the window, e.g. "
            f"window=({min_lag}, {max_lag}) with ref_period=-1.",
        )
    return ref_times, canonical


def _build_bins(
    min_lag: int,
    max_lag: int,
    bin_width: Optional[int],
) -> Dict[int, Tuple[int, int]]:
    """Map each relative period in the window to its ``(start, end)`` bin.

    Bins are anchored at the treatment boundary so that ``tau = -1`` and
    ``tau = 0`` can never fall in the same bin: post-treatment bins tile
    ``[0, k-1], [k, 2k-1], ...`` and pre-treatment bins tile
    ``[-k, -1], [-2k, -k-1], ...``.
    """
    candidates = list(range(min_lag, max_lag + 1))
    if bin_width is None:
        return {t: (t, t) for t in candidates}

    if isinstance(bin_width, (bool, np.bool_)) or not isinstance(
        bin_width, (int, np.integer)
    ):
        raise MethodIncompatibility(
            f"event_study: bin_width={bin_width!r} must be a positive integer.",
            recovery_hint="e.g. bin_width=10 for decade bins, or "
            "bin_width=None for one coefficient per period.",
            diagnostics={"bin_width": repr(bin_width)},
        )
    k = int(bin_width)
    if k <= 0:
        raise MethodIncompatibility(
            f"event_study: bin_width={k} must be strictly positive; a "
            "non-positive bin width does not define any grouping.",
            recovery_hint="e.g. bin_width=10 for decade bins, or "
            "bin_width=None for one coefficient per period.",
            diagnostics={"bin_width": k},
        )

    out: Dict[int, Tuple[int, int]] = {}
    for t in candidates:
        if t >= 0:
            start = (t // k) * k
        else:
            # -1 -> [-k, -1]; -k-1 -> [-2k, -k-1]
            start = -(((-t - 1) // k) + 1) * k
        end = start + k - 1
        # Clip the outermost bins to the window so labels never advertise
        # periods that carry no data.
        out[t] = (max(start, min_lag), min(end, max_lag))
    return out


@records_call("event_study")
@accepts_aliases(
    _strict=True, id="unit", controls="covariates", first_treat="treat_time"
)
@accepts_vce(default="cluster")
@checks_input(
    "event_study", outcome=("y",), nan_ok=("treat_time",), inf_ok=("treat_time",)
)
@_expands_categorical("covariates")
@weight_rule("event_study", bad="refuse")
def event_study(
    data: pd.DataFrame,
    y: str,
    treat_time: Union[str, float],
    time: str,
    unit: str,
    window: Tuple[int, int] = (-4, 4),
    ref_period: RefPeriodSpec = -1,
    covariates: Optional[List[str]] = None,
    cluster: Optional[str] = None,
    alpha: float = 0.05,
    weights: Optional[str] = None,
    bin_width: Optional[int] = None,
    expose_pre_vcov: bool = True,
    intensity: Optional[str] = None,
    absorb: Optional[Union[str, List[str]]] = None,
    parity: Optional[Literal["r", "stata"]] = None,
    crit_dist: Optional[Literal["t", "normal"]] = None,
    *,
    missing: MissingPolicy = "drop",
) -> CausalResult:
    """
    Traditional OLS event study with entity and time fixed effects.

    Generates relative-time dummies around the treatment date, omits a
    reference period (default: t = −1), and estimates with TWFE + optional
    clustering.

    Parameters
    ----------
    data : pd.DataFrame
        Panel data in long format.
    y : str
        Outcome variable.
    treat_time : str or number
        Column with each unit's treatment time (period when treatment
        starts).  Units never treated should have ``NaN`` or a value
        outside the data range. A number is a common adoption date for
        every unit (the design of an ``intensity`` event study).
    time : str
        Calendar time column (integer or datetime coercible to integer).
    unit : str
        Unit identifier column.
    window : (int, int), default (-4, 4)
        Relative time window (min_lag, max_lag). Periods outside this
        window are binned into the endpoints. ``summary()`` says so when
        that happens, and ``model_info['binned_endpoints']`` counts the
        pooled observations at each end.
    ref_period : int, (str, int) or sequence of int, default -1
        The omitted reference. Three forms are accepted:

        * ``int`` -- a single omitted period, e.g. ``-1`` (classic).
        * ``(op, bound)`` -- an interval, e.g. ``("<=", -50)`` or
          ``(">=", 20)``. Every relative period in the window satisfying
          the comparison is pooled into the omitted base. Valid operators
          are ``"<="``, ``"<"``, ``">="``, ``">"``.
        * sequence of int -- an explicit span, e.g. ``[-3, -2, -1]``,
          meaning that whole span is the omitted reference.

        Composing an interval reference with ``bin_width`` is the standard
        long-horizon specification (e.g. decade bins with ``tau <= -50`` as
        the omitted base).
    bin_width : int, optional
        Group relative time into bins of this width instead of estimating
        one coefficient per period. Bins are anchored at the treatment
        boundary, so post-treatment bins tile ``[0, k-1], [k, 2k-1], ...``
        and pre-treatment bins tile ``[-k, -1], [-2k, -k-1], ...``;
        ``tau = -1`` and ``tau = 0`` therefore never share a bin. The
        output frame carries ``bin_start`` / ``bin_end`` / ``bin_label``
        columns, and ``relative_time`` is the bin's left edge.
    covariates : list of str, optional
        Additional time-varying controls.
    cluster : str, optional
        Cluster variable for standard errors (default: ``unit``).
    alpha : float, default 0.05
        Significance level.
    weights : str, optional
        Column name for analytical weights (e.g. population weights).
        Equivalent to Stata's ``[aweight=...]``.
    intensity : str, optional
        Continuous treatment intensity (dose, exposure). The event-time
        regressors become ``intensity x 1[t - treat_time = k]`` instead of
        indicators, so each coefficient is the effect per unit of intensity
        at event time ``k`` -- the "exposure x period" event study of a
        common shock with heterogeneous exposure. Rows with zero intensity
        are the comparison group. Estimated with ``sp.hdfe_ols`` (reghdfe's
        singleton, dof and cluster conventions).

        The intensity is the unit's exposure to the event and should be
        fixed within the unit. A dose that is zero until treatment starts
        makes every lead regressor identically zero: the leads are left
        out with a warning and no pre-trend can be tested. Pass the dose
        at adoption as a unit-level column to keep them, or use
        ``sp.did_multiplegt_dyn`` / ``sp.continuous_did`` for a dose that
        moves over time.
    absorb : str or list of str, optional
        Fixed effects absorbed besides ``unit`` and ``time``, in
        ``sp.hdfe_ols`` syntax (``"occ"``, ``"city^time"``). Also routes the
        fit through ``sp.hdfe_ols``.
    expose_pre_vcov : bool, default True
        Whether to publish the pre-period covariance matrix into
        ``model_info['vcv_pre']``. With ``True`` (the default since 1.31),
        :func:`pretrends_test`, :func:`pretrends_power` and
        :func:`sensitivity_rr` use the full cluster-robust covariance of the
        pre-treatment coefficients, so ``sp.pretrends_test(es)``
        reproduces ``model_info['pretrend_test']`` and Stata's ``test`` after
        a clustered ``reghdfe`` event study. ``False`` withholds the key and
        restores the pre-1.31 diagonal (independent-coefficients) path, which
        warns; it is kept only to reproduce old numbers. The full covariance
        of the event-time coefficients is always available in
        ``model_info['vcov']`` / ``['vcov_full']`` regardless of this flag,
        and :func:`honest_did` reads it through :func:`event_study_vcov`.
    parity : {'stata', 'r'}, optional
        Critical-value convention for the p-values and confidence
        intervals (the coefficients and standard errors do not change).
        ``None`` (default) follows ``crit_dist``. ``'stata'``
        (``reghdfe ..., vce(cluster)`` followed by ``invttail(e(df_r), .)``
        or ``lincom``) and ``'r'`` (``fixest::feols`` with ``cluster =``)
        both use Student t with ``G - 1`` degrees of freedom, ``G`` the
        number of clusters, which is also the default (``crit_dist='t'``);
        on the castle-doctrine and divorce panels the intervals equal
        Stata's and fixest's to 1e-13. The headline
        ATT interval follows the same rule. The pre-trend test is a
        cluster F(q, G-1) test under every setting, as Stata's ``test``.
        The convention used is in ``model_info['conventions']``.
    crit_dist : {'t', 'normal'}, optional
        The same choice named by convention rather than by program.
        ``'t'``: Student t with ``G - 1`` degrees of freedom (every fit
        here is cluster-robust), the critical values of ``parity='stata'``
        / ``'r'``. ``'normal'``: the normal distribution, the default
        before 1.41. ``None`` (default) is ``'t'``, as in Stata and fixest
        (since 1.41). Coefficients, SEs and the pre-trend F test do not
        depend on it. ``'normal'`` together with ``parity=`` raises. See
        MIGRATION.md.
    missing : {'drop', 'raise'} or dict, default 'drop'
        Rows with a missing value in a column the call uses (outcome,
        regressors, weights, cluster). ``'drop'`` deletes them listwise and
        reports the count; ``'raise'`` refuses the data with a
        ``DataInsufficient`` that names each column and its count. A
        missing ``treat_time`` means never treated and is not counted.
        A dict sets the rule per role, e.g. ``{'response': 'raise',
        'predictors': 'drop'}``: ``'response'`` is the outcome,
        ``'predictors'`` every other column the call uses (weights and
        cluster included), and a role left out is ``'drop'``.

    Returns
    -------
    CausalResult
        With event study estimates in ``model_info['event_study']``
        (DataFrame with columns: relative_time, estimate, se, ci_lower,
        ci_upper) and a pre-trend test in ``model_info['pretrend_test']``.

        Call ``result.event_study_plot()`` to visualize.

    References
    ----------
    Freyaldenhoven, S., Hansen, C. and Shapiro, J. M. (2019). Pre-event
    Trends in the Panel Event-Study Design. Working paper (Federal
    Reserve Bank of Philadelphia). doi:10.21799/frbp.wp.2019.27
    [@freyaldenhoven2019event]

    Sun, L. and Abraham, S. (2021). Estimating dynamic treatment effects
    in event studies with heterogeneous treatment effects. *Journal of
    Econometrics*, 225(2), 175-199. [@sun2021estimating]

    Examples
    --------
    >>> import statspai as sp
    >>> df = sp.dgp_did(n_units=80, n_periods=8, staggered=True, seed=0)
    >>> result = sp.event_study(df, y='y', treat_time='first_treat',
    ...                         time='time', unit='unit')
    >>> bool('relative_time' in result.model_info['event_study'].columns)
    True
    >>> fig, ax = result.event_study_plot()

    >>> # Narrower relative-time window
    >>> result = sp.event_study(df, y='y', treat_time='first_treat',
    ...                         time='time', unit='unit', window=(-3, 3))
    >>> bool(result.model_info['pretrend_test']['pvalue'] >= 0)
    True
    """
    parity = _crit.check_parity(parity, "event_study")
    crit_arg = _crit.check_crit_dist(
        crit_dist, parity, function="event_study", legacy="normal"
    )
    check_columns(
        data,
        {
            "y": y,
            "treat_time": treat_time if isinstance(treat_time, str) else None,
            "time": time,
            "unit": unit,
            "covariates": None if covariates is None else list(covariates),
            "cluster": cluster,
            "weights": weights,
            "intensity": intensity,
        },
        function="sp.event_study",
    )
    df = data.copy()
    min_lag, max_lag = int(window[0]), int(window[1])
    if min_lag > max_lag:
        raise MethodIncompatibility(
            f"event_study: window=({min_lag}, {max_lag}) is empty because the "
            "lower bound exceeds the upper bound.",
            recovery_hint=f"e.g. window=({max_lag}, {min_lag}).",
            diagnostics={"window": (min_lag, max_lag)},
        )

    # --- Resolve the omitted reference and the relative-time binning ------- #
    ref_times, ref_canonical = _resolve_ref_set(ref_period, min_lag, max_lag)
    bin_of = _build_bins(min_lag, max_lag, bin_width)

    ref_set = set(ref_times)
    # Group the window's periods into bins and check the reference span is
    # bin-aligned: a bin that is only partly omitted has no coherent meaning.
    bins_members: Dict[Tuple[int, int], List[int]] = {}
    for t in range(min_lag, max_lag + 1):
        bins_members.setdefault(bin_of[t], []).append(t)
    ref_bins = []
    for b, members in bins_members.items():
        in_ref = [t for t in members if t in ref_set]
        if not in_ref:
            continue
        if len(in_ref) != len(members):
            raise MethodIncompatibility(
                f"event_study: the reference span {sorted(ref_set)} cuts bin "
                f"[{b[0]}, {b[1]}] in half (it omits {sorted(in_ref)} but "
                f"keeps {sorted(set(members) - ref_set)}). A partially-omitted "
                "bin has no coherent interpretation.",
                recovery_hint=(
                    "Align the reference to the bin edges, e.g. "
                    f"ref_period=('<=', {b[1]}) or "
                    f"ref_period={list(range(b[0], b[1] + 1))}, or drop "
                    "bin_width."
                ),
                diagnostics={
                    "bin": b,
                    "ref_period": repr(ref_period),
                    "bin_width": bin_width,
                },
            )
        ref_bins.append(b)
    if len(ref_bins) == len(bins_members):
        raise MethodIncompatibility(
            f"event_study: ref_period={ref_period!r} with bin_width="
            f"{bin_width!r} omits every bin in window=({min_lag}, {max_lag}); "
            "nothing is left to estimate.",
            recovery_hint="Shrink the reference span or widen the window.",
            diagnostics={"n_bins": len(bins_members), "ref_period": repr(ref_period)},
        )
    ref_bins_sorted = sorted(ref_bins)
    est_bins = sorted(b for b in bins_members if b not in set(ref_bins))

    # --- Compute relative time ---
    if isinstance(treat_time, str):
        df["__treat_time__"] = df[treat_time]
    else:
        df["__treat_time__"] = float(treat_time)
    df["__time__"] = df[time]
    df["__unit__"] = df[unit]

    # Convert time to numeric if needed. Use ``pd.api.types.is_numeric_dtype``
    # (not ``np.issubdtype(... .dtype, np.number)``) so pandas extension dtypes
    # are handled: under pandas>=3.0 a string column is a ``StringDtype``, which
    # ``np.issubdtype`` cannot interpret (raises ``TypeError``). The truth value
    # is identical to the old check for every numpy numeric dtype, so this only
    # fixes the string/extension path — no numeric behaviour changes.
    if not pd.api.types.is_numeric_dtype(df["__time__"]):
        time_map = {t: i for i, t in enumerate(sorted(df["__time__"].unique()))}
        df["__time_num__"] = df["__time__"].map(time_map)
        if not pd.api.types.is_numeric_dtype(df["__treat_time__"]):
            df["__treat_time_num__"] = df["__treat_time__"].map(time_map)
        else:
            df["__treat_time_num__"] = df["__treat_time__"]
    else:
        df["__time_num__"] = df["__time__"].astype(float)
        df["__treat_time_num__"] = df["__treat_time__"].astype(float)

    # A treatment time that is not finite, or earlier than the first period
    # in the data, marks a never-treated unit: the documented contract
    # ("NaN or a value outside the data range"), and the 0-for-never coding
    # of csdid / R did when the calendar starts later.
    #
    # correctness fix (2026-10): such a value used to go through the
    # relative-time arithmetic. Far below the range it was harmless (every
    # period fell in the last bin and the unit fixed effect absorbed it);
    # within ``max_lag`` of the first period, e.g. 0 with periods 1..8, the
    # never-treated units were spread over the post-treatment dummies.
    tt = df["__treat_time_num__"].astype(float)
    t_first = float(df["__time_num__"].min())
    coded_never = tt.notna() & (~np.isfinite(tt) | (tt < t_first))
    n_coded_never_units = int(df.loc[coded_never, "__unit__"].nunique())
    df["__treat_time_num__"] = tt.mask(coded_never)
    at_start = df["__treat_time_num__"] == t_first
    n_at_start_units = int(df.loc[at_start, "__unit__"].nunique())
    if n_at_start_units and isinstance(treat_time, str):
        from ..exceptions import AssumptionWarning

        warnings.warn(
            f"event_study: {n_at_start_units} unit(s) have {treat_time!r} equal "
            f"to the first period in the data ({df.loc[at_start, '__treat_time__'].iloc[0]!r}) "
            "and are taken as treated in every period. They have no "
            "pre-treatment observation, and their post-treatment periods "
            "enter the event-time dummies. If that value is a code for "
            "never-treated units, recode it to NaN: left as it is, it "
            "assigns the control group to the treated bins.",
            AssumptionWarning,
            stacklevel=2,
        )

    # Relative time
    df["__rel_time__"] = df["__time_num__"] - df["__treat_time_num__"]

    # Never-treated units get NaN rel_time — they only contribute via FE
    never_treated = df["__treat_time_num__"].isna()

    # --- Bin endpoints ---
    df.loc[~never_treated, "__rel_time_binned__"] = df.loc[
        ~never_treated, "__rel_time__"
    ].clip(
        lower=min_lag,
        upper=max_lag,
    )
    # How many observations each end point pools from beyond the window:
    # the end coefficients are then averages over those periods too, and a
    # reader of the table cannot tell without being told.
    _rel_treated = df.loc[~never_treated, "__rel_time__"]
    n_binned_lower = int((_rel_treated < min_lag).sum())
    n_binned_upper = int((_rel_treated > max_lag).sum())
    endpoint_notes = []
    if n_binned_lower or n_binned_upper:
        parts = []
        if n_binned_lower:
            parts.append(
                f"e = {min_lag} also pools {n_binned_lower} observations "
                f"at e < {min_lag}"
            )
        if n_binned_upper:
            parts.append(
                f"e = {max_lag} also pools {n_binned_upper} observations "
                f"at e > {max_lag}"
            )
        endpoint_notes.append(
            f"End points are binned (window=({min_lag}, {max_lag})): "
            + "; ".join(parts)
            + ". Widen the window to estimate those periods separately."
        )

    # --- Create dummies (one per estimated bin) ---
    # ``rel_periods`` keeps its historical meaning -- the ordered list of
    # estimated coefficient labels -- and equals the bin left edges. With
    # bin_width=None every bin is a single period, so this reduces EXACTLY to
    # the previous ``sorted(set(range(...)) - {ref_period})``.
    rel_periods = [b[0] for b in est_bins]
    dummy_cols = []
    for b in est_bins:
        start, end = b
        col = f"__rel_{start}_{end}__"
        df[col] = 0.0
        mask = (~never_treated) & (
            df["__rel_time_binned__"].between(start, end, inclusive="both")
        )
        df.loc[mask, col] = 1.0
        if intensity is not None:
            df[col] = df[col] * df[intensity]
        dummy_cols.append(col)

    # --- Build OLS with entity + time FE via demeaning ---
    cov_cols = covariates or []

    # Demean by entity and time (Frisch-Waugh for TWFE)
    all_y_x_cols = [y] + dummy_cols + cov_cols
    dropna_cols = all_y_x_cols + ["__unit__", "__time_num__"]
    if weights is not None:
        dropna_cols.append(weights)
    absorb_terms = (
        [t.strip() for t in absorb.split("+") if t.strip()]
        if isinstance(absorb, str)
        else list(absorb or [])
    )
    dropna_cols += [c for t in absorb_terms for c in t.split("^")]
    if intensity is not None:
        dropna_cols.append(intensity)
    if cluster is not None:
        dropna_cols.append(cluster)  # as fixest and reghdfe
    df_clean = df.dropna(subset=dropna_cols).copy()
    cluster_var = cluster or unit

    # An event time no treated unit is observed at cannot be estimated.
    #
    # correctness fix (2026-10): its all-zero dummy used to stay in the
    # regression, come back with coefficient 0 and SE 0, and be averaged
    # into the headline ATT as an estimated zero effect. With window
    # (-4, 4) and exposure observed to +3 the ATT of a 2.0 effect was 1.56.
    empty_bins = [
        b for b, col in zip(est_bins, dummy_cols) if not (df_clean[col] != 0).any()
    ]
    if empty_bins:
        if len(empty_bins) == len(est_bins):
            raise MethodIncompatibility(
                "event_study: no treated observation falls in any event time "
                f"of window=({min_lag}, {max_lag}).",
                recovery_hint="Check treat_time and the window.",
                diagnostics={"window": (min_lag, max_lag)},
            )
        keep = [b not in set(empty_bins) for b in est_bins]
        dummy_cols = [c for c, k in zip(dummy_cols, keep) if k]
        est_bins = [b for b, k in zip(est_bins, keep) if k]
        rel_periods = [b[0] for b in est_bins]
        dropped = [b[0] if b[0] == b[1] else b for b in empty_bins]
        dose_is_zero_before = (
            intensity is not None
            and all(b[1] < 0 for b in empty_bins)
            and bool((df_clean.groupby("__unit__")[intensity].nunique() > 1).any())
        )
        if dose_is_zero_before:
            # A dose that is zero until treatment starts has no lead
            # regressors: intensity x 1[event time = k] is identically zero
            # for k < 0. The exposure design this option implements needs
            # an intensity that is fixed within the unit.
            warnings.warn(
                f"event_study: {intensity!r} changes within units and is zero "
                f"before treatment, so the lead regressors at event time(s) "
                f"{dropped} are identically zero and are left out. There is "
                "no pre-trend coefficient to test. intensity= is the exposure "
                "of a unit to the event and must be fixed within the unit for "
                "leads to exist: pass the dose at adoption, e.g. "
                f"df.groupby(unit)[{intensity!r}].transform(lambda s: "
                "s[s > 0].iloc[0] if (s > 0).any() else 0.0). For a dose that "
                "moves over time use sp.did_multiplegt_dyn or "
                "sp.continuous_did.",
                UserWarning,
                stacklevel=2,
            )
        else:
            warnings.warn(
                "event_study: no treated observation at event time(s) "
                f"{dropped}; they are left out of the table and of the "
                "average. Narrow `window` to the exposure the data cover.",
                UserWarning,
                stacklevel=2,
            )

    # Prepare weights array (before demeaning)
    if weights is not None:
        w_raw = df_clean[weights].values.astype(float)
        if np.any(w_raw < 0):
            raise ValueError(f"Weights column '{weights}' contains negative values.")
        n_clean = len(df_clean)
        w_arr = w_raw * (n_clean / w_raw.sum())
    else:
        w_arr = None

    if intensity is not None or absorb_terms:
        beta, se, vcov, n, cluster_ids = _hdfe_event_fit(
            df_clean, y, dummy_cols, cov_cols, absorb_terms, cluster_var, weights
        )
    else:
        beta, se, vcov, n, cluster_ids = _twfe_event_fit(
            df_clean, y, dummy_cols, cov_cols, cluster_var, w_arr
        )

    # --- Build event study table ---
    def _bin_label(start: int, end: int) -> str:
        """Unambiguous bin label: a point period prints as-is."""
        return str(start) if start == end else f"[{start}, {end}]"

    # Critical values: the t(G - 1) of reghdfe and fixest with
    # cluster-robust SEs by default (since 1.41; every fit here clusters,
    # on ``cluster`` or on the unit); crit_dist='normal' keeps the normal.
    n_clusters = len(np.unique(cluster_ids))
    crit_dist, crit_df = _crit.crit_spec(
        parity,
        clustered=True,
        n_clusters=n_clusters,
        df_resid=None,
        crit_dist=_crit.resolve_crit_dist(crit_arg),
    )
    t_crit = _crit.crit_value(alpha, crit_dist, crit_df)

    es_rows = []
    for i, b in enumerate(est_bins):
        k_val = b[0]
        coef = float(beta[i])
        se_i = float(se[i])
        es_rows.append(
            {
                "relative_time": k_val,
                "bin_start": b[0],
                "bin_end": b[1],
                "bin_label": _bin_label(b[0], b[1]),
                "is_reference": False,
                # ``att`` is the canonical event-study coefficient name shared by
                # the whole DID family (see did._core.EVENT_STUDY_COLUMNS); the
                # downstream plotters / exporters / pretrend tools key on it.
                # ``estimate`` is kept as a backward-compatible alias.
                "att": coef,
                "estimate": coef,
                "se": se_i,
                "ci_lower": coef - t_crit * se_i,
                "ci_upper": coef + t_crit * se_i,
                "pvalue": (
                    _crit.two_sided_p(coef / se_i, crit_dist, crit_df)
                    if se_i > 0
                    else 1.0
                ),
            }
        )

    # Add the omitted reference bin(s) (zero by definition)
    for b in ref_bins_sorted:
        es_rows.append(
            {
                "relative_time": b[0],
                "bin_start": b[0],
                "bin_end": b[1],
                "bin_label": _bin_label(b[0], b[1]),
                "is_reference": True,
                "att": 0.0,
                "estimate": 0.0,
                "se": 0.0,
                "ci_lower": 0.0,
                "ci_upper": 0.0,
                "pvalue": 1.0,
            }
        )
    event_study_df = (
        pd.DataFrame(es_rows).sort_values("relative_time").reset_index(drop=True)
    )

    # --- Covariance matrix of the event-study coefficients ---------------- #
    # ``vcov`` above covers [event-time dummies, covariates]; slice off the
    # covariate block so ``vcov_event`` is coefficient-aligned with
    # ``rel_periods``.  ``vcv_pre`` is the pre-period submatrix laid out in the
    # same row order as ``event_study_df`` restricted to relative_time < 0
    # (reference period included as an exact-zero row/column, since it is
    # normalised to 0 by construction).  ``pretrends._pre_vcv`` reads that key
    # and accepts either the (K, K) estimated-only block or this
    # (K_all, K_all) form.
    n_ev = len(rel_periods)
    vcov_event = vcov[:n_ev, :n_ev]

    pre_times = [int(t) for t in event_study_df["relative_time"].tolist() if int(t) < 0]
    pos_of = {t: i for i, t in enumerate(rel_periods)}
    K_all_pre = len(pre_times)
    vcv_pre = np.zeros((K_all_pre, K_all_pre), dtype=float)
    for a, t_a in enumerate(pre_times):
        if t_a not in pos_of:  # reference period row stays all-zero
            continue
        for b, t_b in enumerate(pre_times):
            if t_b not in pos_of:
                continue
            vcv_pre[a, b] = vcov_event[pos_of[t_a], pos_of[t_b]]

    # --- Pre-trend test (joint Wald test on pre-treatment coefficients) ---
    # ⚠️ correctness fix (2026-07): the joint test now uses the same
    # cluster-robust ``vcov_event`` block as the per-coefficient SEs.  The
    # historical version plugged the classical homoskedastic ``sigma2 *
    # (X'X)^{-1}`` into the quadratic form, so with serially correlated
    # panel errors the reported pre-trend p-value was inconsistent with the
    # (cluster-robust) SEs printed next to it.
    pre_indices = [i for i, k_val in enumerate(rel_periods) if k_val < 0]
    pretrend_result = _joint_wald_test(beta, vcov_event, pre_indices, n_clusters)

    # --- Overall ATT (average of post-treatment coefficients) ---
    # ⚠️ correctness fix (2026-07): the headline SE is now
    # sqrt(w' V w) with w = 1/m over the post-period coefficients, using
    # the full cluster-robust covariance ``vcov_event``.  The historical
    # formula sqrt(mean(se^2)/m) assumed the event-time coefficients were
    # independent; they share a reference period and fixed effects, so the
    # off-diagonal covariance terms are large and the old SE could be
    # understated by ~2x on realistic staggered panels.
    post = event_study_df[event_study_df["relative_time"] >= 0]
    post_nonref = post[~post["is_reference"]]
    att = float(post_nonref["estimate"].mean()) if len(post_nonref) > 0 else 0.0
    if len(post_nonref) > 0:
        post_pos = [
            pos_of[int(t)] for t in post_nonref["relative_time"] if int(t) in pos_of
        ]
        m_post = len(post_pos)
        w_agg = np.full(m_post, 1.0 / m_post)
        v_post = vcov_event[np.ix_(post_pos, post_pos)]
        att_var = float(w_agg @ v_post @ w_agg)
        att_se = float(np.sqrt(att_var)) if att_var > 0 else 0.0
    else:
        att_se = 0.0
    att_p = _crit.two_sided_p(att / att_se, crit_dist, crit_df) if att_se > 0 else 1.0

    _result = CausalResult(
        method=(
            "Intensity event study (HDFE)"
            if intensity is not None
            else "OLS Event Study (HDFE)" if absorb_terms else "OLS Event Study (TWFE)"
        ),
        estimand="ATT",
        estimate=att,
        se=att_se,
        pvalue=att_p,
        ci=(
            att - t_crit * att_se,
            att + t_crit * att_se,
        ),
        alpha=alpha,
        n_obs=n,
        detail=event_study_df,
        model_info={
            "model_type": "DID Event Study",
            "event_study": event_study_df,
            "pretrend_test": pretrend_result,
            "empty_event_times": [b[0] for b in empty_bins],
            "n_units_coded_never_treated": n_coded_never_units,
            "n_units_treated_from_first_period": n_at_start_units,
            # Full cluster-robust covariance of the event-time coefficients
            # (covariate block excluded). Exposed for inspection: nothing
            # downstream reads these two keys to change a result, so they are
            # always available and move no published numbers.
            "vcov": vcov_event,
            "vcov_full": vcov,
            # ``vcv_pre`` is the key pretrends_test / pretrends_power /
            # sensitivity_rr read. ⚠️ correctness fix (1.31): published by
            # default. Withholding it (the pre-1.31 default) sent those tools
            # onto a diagonal covariance: on the castle-doctrine panel the
            # joint pre-trend p-value was 0.603 instead of the cluster-robust
            # 0.293 reported in ``pretrend_test`` above and by Stata.
            "vcv_pre": vcv_pre if expose_pre_vcov else None,
            "vcv_pre_withheld": not expose_pre_vcov,
            "vcov_event_times": list(rel_periods),
            "vcov_pre_times": list(pre_times),
            "ref_period": ref_canonical,
            "ref_periods": list(ref_times),
            "ref_bins": [list(b) for b in ref_bins_sorted],
            "bin_width": bin_width,
            "bins": [list(b) for b in est_bins],
            "window": window,
            # Observations beyond the window that the end coefficients
            # absorb; summary() prints the note.
            "binned_endpoints": {
                "lower": n_binned_lower,
                "upper": n_binned_upper,
            },
            "convention_notes": endpoint_notes,
            "n_clusters": n_clusters,
            "cluster_var": cluster_var,
            "weights": weights,
            # The specification that was fitted, recorded for
            # sp.validation_scope (which reads, never infers, it).
            "n_adoption_dates": int(df["__treat_time_num__"].dropna().nunique()),
            "covariates": list(covariates) if covariates else [],
            "intensity": intensity,
            "absorb": absorb,
            "cluster_level": "unit" if cluster_var == unit else "other",
            "conventions": _crit.conventions(parity, crit_dist, crit_df),
        },
    )
    try:
        from ..output._lineage import attach_provenance as _attach_prov

        _attach_prov(
            _result,
            function="sp.did.event_study",
            params={
                "y": y,
                "treat_time": treat_time,
                "time": time,
                "unit": unit,
                "window": list(window),
                "ref_period": (
                    list(ref_canonical)
                    if isinstance(ref_canonical, (list, tuple))
                    else ref_canonical
                ),
                "bin_width": bin_width,
                "covariates": list(covariates) if covariates else None,
                "cluster": cluster,
                "alpha": alpha,
                "weights": weights,
                "intensity": intensity,
                "absorb": absorb_terms or None,
                **({"parity": parity} if parity is not None else {}),
                **({"crit_dist": crit_arg} if crit_arg is not None else {}),
            },
            data=data,
            overwrite=False,
        )
    except Exception:  # pragma: no cover
        pass
    return _result


def _twfe_event_fit(df_clean, y, dummy_cols, cov_cols, cluster_var, w_arr):
    """Unit + time FE by the event-study demeaning (the historical path)."""
    Y, X_mat, col_names = _demean_twfe(
        df_clean,
        y,
        dummy_cols + cov_cols,
        "__unit__",
        "__time_num__",
        w=w_arr,
    )
    n, k = X_mat.shape
    # --- OLS (possibly weighted) ---
    if w_arr is not None:
        sqrt_w = np.sqrt(w_arr)
        Xw = X_mat * sqrt_w[:, np.newaxis]
        Yw = Y * sqrt_w
    else:
        Xw = X_mat
        Yw = Y

    # Rank is decided by a scan of the columns, not by whether np.linalg.inv
    # raises: on a singular X'X Apple's LAPACK raises and OpenBLAS returns a
    # numerically meaningless inverse, so a duplicated covariate gave the
    # right event-time estimates on macOS and wrong ones on Linux. Event-time
    # dummies come first; a covariate that adds nothing after them and the
    # earlier covariates is omitted with a note (as Stata and fixest do), and
    # a dependent event-time dummy is refused, as on the HDFE path.
    from ..core._collinear import independent_columns
    from ..exceptions import IdentificationFailure

    keep, omitted = independent_columns(Xw, list(col_names))
    gone = {o["variable"] for o in omitted}
    lost_events = [c for c in dummy_cols if c in gone]
    if lost_events:
        raise IdentificationFailure(
            f"event_study: event-time regressors {lost_events} are collinear "
            "with the unit and period effects or with other event-time terms.",
            recovery_hint="Widen the window, bin the end points, or change "
            "ref_period so every event time is identified.",
            diagnostics={"dropped": lost_events},
        )
    if omitted:
        warnings.warn(
            "event_study: "
            + "; ".join(
                f"note: {o['variable']} omitted because of collinearity "
                f"({o['reason']})"
                for o in omitted
            )
            + ". The event-time estimates are those with the remaining "
            "covariates.",
            UserWarning,
            stacklevel=4,
        )
    Xk, Xwk = X_mat[:, keep], Xw[:, keep]
    XtX_inv_k = np.linalg.inv(Xwk.T @ Xwk)
    beta_k = XtX_inv_k @ Xwk.T @ Yw
    resid = Y - Xk @ beta_k  # residuals in original scale

    # --- Standard errors (clustered by default) ---
    cluster_ids = df_clean[cluster_var].values
    # Small-sample K follows the fixest / reghdfe "nested" rule: the
    # absorbed unit and time effects count unless nested in the cluster
    # (unit effects are, under the default cluster=unit; time effects are
    # not). This is what makes the default output match both
    # fixest::feols and reghdfe at machine precision (parity module 85).
    k_fe = _fe_dof_not_nested(df_clean, ["__unit__", "__time_num__"], cluster_var)
    se_k, vcov_k = _cluster_se(Xwk, resid, XtX_inv_k, cluster_ids, w=w_arr, k_fe=k_fe)
    # Back to every column; an omitted covariate has no estimate.
    beta = np.full(k, np.nan)
    se = np.full(k, np.nan)
    vcov = np.full((k, k), np.nan)
    beta[keep] = beta_k
    se[keep] = se_k
    vcov[np.ix_(keep, keep)] = vcov_k
    return beta, se, vcov, n, cluster_ids


def _hdfe_event_fit(
    df_clean, y, dummy_cols, cov_cols, absorb_terms, cluster_var, weights
):
    """Event-time regressors on ``sp.hdfe_ols`` (intensity / extra FEs)."""
    from ..exceptions import MethodIncompatibility as _MI
    from ..panel.feols import feols as _hdfe_ols

    safe = {c: f"__es{i}__" for i, c in enumerate(dummy_cols)}
    work = df_clean.rename(columns=safe)
    regs = list(safe.values()) + list(cov_cols)
    fe = ["__unit__", "__time_num__"] + list(absorb_terms)
    fit = _hdfe_ols(
        f"{y} ~ {' + '.join(regs)} | {' + '.join(fe)}",
        work,
        cluster=cluster_var,
        weights=weights,
    )
    beta = fit.params.to_numpy(dtype=float)
    if np.isnan(beta[: len(dummy_cols)]).any():
        dropped = [c for c, b in zip(dummy_cols, beta) if np.isnan(b)]
        raise _MI(
            f"event_study: event-time regressors {dropped} are collinear with "
            "the absorbed fixed effects.",
            recovery_hint="Widen the window or drop an absorbed effect that "
            "varies only with event time.",
            diagnostics={"dropped": dropped},
        )
    keep = fit.absorber.keep_mask
    cluster_ids = df_clean[cluster_var].to_numpy()[keep]
    return (
        beta,
        fit.std_errors.to_numpy(dtype=float),
        np.asarray(fit.vcov, dtype=float),
        int(fit.n_obs),
        cluster_ids,
    )


# ====================================================================== #
#  Internal helpers
# ====================================================================== #


# The group helpers below add in the order the per-group loops they replace
# did, so results are unchanged to the last bit: ``np.bincount`` accumulates
# sequentially like ``arr[mask].sum(axis=0)``, and a row sum of a 2-D array
# uses the pairwise scheme of ``vec[mask].sum()``. Rank-deficient designs
# amplify rounding in the scores without bound, so "equal to 1e-15" in the
# sums is not enough to keep their reported numbers.


def _group_codes(ids: np.ndarray) -> Tuple[np.ndarray, int, Optional[np.ndarray]]:
    """Integer codes for ``ids`` with ``np.unique`` semantics.

    Returns ``(codes, n_groups, missing)``. ``missing`` flags the groups whose
    label is a missing value, when there are any: ``np.unique`` counts them as
    groups, but no row ever compares equal to one, so they contribute nothing
    to a group sum.
    """
    uniq, codes = np.unique(ids, return_inverse=True)
    codes = np.asarray(codes).reshape(-1)
    missing: Optional[np.ndarray] = None
    if uniq.dtype.kind in "fc":
        flags = np.isnan(uniq)
        if flags.any():
            missing = flags
    return codes, len(uniq), missing


def _unsortable(labels: np.ndarray) -> bool:
    """Object labels with a missing value: ``np.unique`` cannot order them,
    so what it returns is not a partition of the rows."""
    return labels.dtype.kind == "O" and bool(pd.isna(labels).any())


def _sums_by_code(mat: np.ndarray, codes: np.ndarray, n_groups: int) -> np.ndarray:
    out = np.empty((n_groups, mat.shape[1]))
    for j in range(mat.shape[1]):
        out[:, j] = np.bincount(codes, weights=mat[:, j], minlength=n_groups)
    return out


def _group_sums(mat: np.ndarray, ids: np.ndarray) -> np.ndarray:
    """Column sums of ``mat`` within each distinct value of ``ids``."""
    ids = np.asarray(ids)
    if _unsortable(ids):
        return np.vstack([mat[ids == c].sum(axis=0) for c in np.unique(ids)])
    codes, n_groups, missing = _group_codes(ids)
    out = _sums_by_code(mat, codes, n_groups)
    if missing is not None:
        out[missing] = 0.0
    return out


def _pairwise_totals(vec: np.ndarray, codes: np.ndarray, n_groups: int) -> np.ndarray:
    """``vec[codes == g].sum()`` for every group, in numpy's pairwise order."""
    order = np.argsort(codes, kind="stable")
    sizes = np.bincount(codes, minlength=n_groups)
    starts = np.cumsum(sizes) - sizes
    out = np.zeros(n_groups)
    for m in np.unique(sizes):
        if m == 0:
            continue
        groups = np.flatnonzero(sizes == m)
        rows = order[starts[groups][:, None] + np.arange(m)[None, :]]
        out[groups] = vec[rows].sum(axis=1)
    return out


def _outer_sum(scores: np.ndarray) -> np.ndarray:
    """``sum_g outer(scores[g], scores[g])``, accumulated in row order."""
    k = scores.shape[1]
    total = np.zeros(k * k)
    step = max(1, 2_000_000 // max(k * k, 1))
    for a in range(0, scores.shape[0], step):
        blk = scores[a : a + step]
        prod = (blk[:, :, None] * blk[:, None, :]).reshape(len(blk), k * k)
        total = np.vstack([total, prod]).sum(axis=0)
    return total.reshape(k, k)


def _group_means(
    mat: np.ndarray, ids: np.ndarray, w: Optional[np.ndarray] = None
) -> np.ndarray:
    """Row-aligned (weighted) group means of every column of ``mat``.

    A group whose weights sum to zero falls back to its unweighted mean.
    """
    codes, n_groups, missing = _group_codes(ids)
    counts = np.bincount(codes, minlength=n_groups)
    means = _sums_by_code(mat, codes, n_groups) / counts[:, None]
    if w is not None:
        ws = _pairwise_totals(w, codes, n_groups)
        pos = ws > 0
        wsum = _sums_by_code(w[:, np.newaxis] * mat, codes, n_groups)
        means[pos] = wsum[pos] / ws[pos, None]
    out: np.ndarray = means[codes]
    if missing is not None:
        out[missing[codes]] = 0.0
    return out


def _one_sweep_is_exact(
    units: np.ndarray, times: np.ndarray, w: Optional[np.ndarray]
) -> bool:
    """Whether unit means then time means are the two-way projection.

    True when every unit is observed exactly once in every period and the
    weights, if any, are constant within each unit: the unit-demeaned data
    are then orthogonal to the unit effects after the time sweep too.
    """
    u_codes, u_lev = pd.factorize(units)
    t_codes, t_lev = pd.factorize(times)
    n_u, n_t = len(u_lev), len(t_lev)
    if len(units) != n_u * n_t:
        return False
    if np.unique(u_codes * n_t + t_codes).size != len(units):
        return False
    if w is None:
        return True
    w = np.asarray(w, dtype=float)
    lo = np.full(n_u, np.inf)
    hi = np.full(n_u, -np.inf)
    np.minimum.at(lo, u_codes, w)
    np.maximum.at(hi, u_codes, w)
    return bool(np.all(lo == hi))


def _demean_twfe(
    df: pd.DataFrame,
    y_col: str,
    x_cols: List[str],
    unit_col: str,
    time_col: str,
    w: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Demean Y and X by entity and time means (within transformation).

    If *w* is provided, uses weighted means for demeaning (WLS-FE).
    """
    cols = [y_col] + x_cols
    data_mat = df[cols].values.astype(np.float64)

    if _one_sweep_is_exact(df[unit_col].values, df[time_col].values, w):
        # Entity means, then time means on the entity-demeaned data: one
        # sweep each, in that order (the historical definition of this path,
        # kept so balanced-panel results do not move in the last bit).
        for ids in (df[unit_col].values, df[time_col].values):
            data_mat -= _group_means(data_mat, ids, w)
    else:
        # ⚠️ correctness fix (2026-10-15): one sweep of each set of means is
        # the two-way projection only on a balanced panel with weights that
        # are constant within a unit. On an unbalanced panel, or with weights
        # that vary over time, it left part of the fixed effects in the data
        # (event-time coefficients off by up to 0.035 and 0.15 against
        # fixest::feols on tests/reference_parity/
        # test_event_study_options_R_parity.py). The exact weighted
        # projection is the one sp.sun_abraham uses.
        from ._sa_within import TwoWayFE

        # Rows of zero weight carry no information and the projection
        # cannot divide by a unit's zero weight mass; they enter the fit
        # and the cluster scores multiplied by sqrt(w) = 0, so they are
        # left at zero.
        keep = (
            np.ones(len(df), dtype=bool)
            if w is None
            else np.asarray(w, dtype=float) > 0
        )
        u_codes, u_lev = pd.factorize(df[unit_col].values[keep])
        t_codes, t_lev = pd.factorize(df[time_col].values[keep])
        proj = TwoWayFE(
            u_codes.astype(np.int64),
            t_codes.astype(np.int64),
            len(u_lev),
            len(t_lev),
            np.ones(int(keep.sum())) if w is None else np.asarray(w, float)[keep],
        )
        out = np.zeros_like(data_mat)
        out[keep] = proj.demean(data_mat[keep])
        data_mat = out

    Y = data_mat[:, 0]
    X = data_mat[:, 1:]
    return Y, X, x_cols


def _cluster_se(
    X: np.ndarray,
    resid: np.ndarray,
    XtX_inv: np.ndarray,
    cluster_ids: np.ndarray,
    w: Optional[np.ndarray] = None,
    k_fe: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Cluster-robust standard errors **and** the full covariance matrix.

    ``k_fe`` is the number of absorbed fixed-effect parameters that are
    not nested in the cluster and therefore enter ``K`` in the
    ``(N-1)/(N-K)`` factor (see ``did._core.fe_dof_not_nested``).

    *X* should already be the weighted design matrix (Xw) if weights are used.
    *resid* should be unweighted residuals; weighting is applied here via *w*.

    Returns
    -------
    (se, vcov)
        ``se`` is ``sqrt(diag(vcov))`` (clipped at zero); ``vcov`` is the
        full (k, k) cluster-robust covariance matrix.  The covariance
        matrix is returned so that downstream pre-trend / honest-DiD tools
        can use the *true* joint distribution of the event-study
        coefficients rather than assuming independence across relative
        periods (they share a reference period and the same fixed
        effects, so the off-diagonal terms are large).
    """
    n, k = X.shape
    scores = X * ((np.sqrt(w) * resid) if w is not None else resid)[:, None]
    cluster_scores = _group_sums(scores, cluster_ids)
    G = cluster_scores.shape[0]
    if G < 2:
        # G/(G-1) is undefined and a one-cluster sandwich is zero by
        # construction (the scores sum to zero within the only cluster).
        raise MethodIncompatibility(
            f"event_study: cluster-robust SEs need at least two clusters; "
            f"the estimation sample has G={G}.",
            recovery_hint=(
                "Cluster on a variable with two or more levels (the default "
                "cluster= is the unit), or drop cluster= to cluster on the unit."
            ),
            diagnostics={"n_clusters": int(G)},
        )
    meat = _outer_sum(cluster_scores)

    correction = (G / (G - 1)) * ((n - 1) / max(n - k - k_fe, 1))
    vcov = correction * XtX_inv @ meat @ XtX_inv
    # Symmetrise: the sandwich is symmetric in exact arithmetic, but the
    # matrix products introduce O(1e-16) asymmetry that makes downstream
    # Cholesky / inverse calls fussy.
    vcov = 0.5 * (vcov + vcov.T)
    se = np.asarray(np.sqrt(np.maximum(np.diag(vcov), 0)), dtype=float)
    return se, np.asarray(vcov, dtype=float)


def _joint_wald_test(
    beta: np.ndarray,
    vcov: np.ndarray,
    indices: List[int],
    n_clusters: int,
) -> dict:
    """Cluster-robust joint Wald test for a subset of coefficients being zero.

    Uses the same cluster-robust covariance as the per-coefficient SEs
    (Stata convention: F(q, G-1) with the CRV1 vcov).  The pre-2026-07
    version of this test plugged the classical homoskedastic
    ``sigma2 * (X'X)^{-1}`` into the quadratic form, which is invalid
    under within-cluster serial correlation.
    """
    if not indices:
        return {"statistic": 0.0, "pvalue": 1.0, "df": 0}

    q = len(indices)
    idx = np.array(indices)
    beta_sub = beta[idx]
    V_sub = vcov[np.ix_(idx, idx)]

    try:
        wald = float(beta_sub @ np.linalg.solve(V_sub, beta_sub))
    except np.linalg.LinAlgError:
        # Singular pre-period covariance block: fall back to a
        # pseudo-inverse rather than reporting a fabricated zero statistic.
        wald = float(beta_sub @ _pinv(V_sub) @ beta_sub)
    f_stat = wald / q
    df_denom = max(n_clusters - 1, 1)
    pvalue = float(sp_stats.f.sf(f_stat, q, df_denom))

    return {
        "statistic": float(f_stat),
        "pvalue": pvalue,
        "df": q,
        "df_denom": df_denom,
        "test": "Cluster-robust joint Wald test on pre-treatment coefficients",
    }
