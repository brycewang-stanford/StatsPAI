"""
Survival and duration analysis models for StatsPAI.

Implements:
- Cox Proportional Hazards (partial likelihood, Efron/Breslow ties)
- Kaplan-Meier estimator (non-parametric survival function)
- Log-Rank test (group comparison)
- Parametric survival / AFT models (Weibull, exponential, log-normal, log-logistic)
"""

import re
import warnings
from typing import Any, Dict, List, Literal, Optional, Tuple, Union

import numpy as np
import pandas as pd
from scipy import optimize

from .._aliases import accepts_aliases
from .._deferred import stats
from .._input_validation import weight_rule
from .._result_serialize import ResultProtocolMixin
from ..core._call_record import records_call
from ..core._critical import level_label
from ..core._joint_wald import wald_or_drop
from ..core._linalg import lstsq as _lstsq
from ..core._linalg import pinv as _pinv
from ..core._units import column_scales
from ..core.results import EconometricResults
from ..exceptions import AssumptionWarning, DataInsufficient, MethodIncompatibility
from ._cox_core import CoxKernel, harrell_c, km_left_survival

# ---------------------------------------------------------------------------
# Formula parser (local)
# ---------------------------------------------------------------------------


def _parse_formula(formula: str) -> Tuple[str, List[str]]:
    """Parse 'y ~ x1 + x2' into (y_name, [x1, x2])."""
    parts = formula.split("~")
    if len(parts) != 2:
        raise ValueError(f"Invalid formula: {formula}")
    y = parts[0].strip()
    x = [v.strip() for v in parts[1].split("+") if v.strip()]
    return y, x


_SURV_LHS = re.compile(r"^\s*Surv\s*\(([^()]*)\)\s*$")
_NAME = re.compile(r"^[^\W\d][\w.]*$")


def _survival_lhs(
    formula: str, function: str
) -> Tuple[str, Optional[str], Optional[str]]:
    """Read the survival forms of a formula's left-hand side.

    ``'time + event ~ x'`` (the spelling of ``sp.aft`` and
    ``sp.cox_frailty``), ``'Surv(time, event) ~ x'`` and
    ``'Surv(start, stop, event) ~ x'`` (R) name the event column, and the
    entry column, in the formula. Returns the formula with the duration
    alone on the left, the event column and the entry column (``None``
    where the formula does not name one). Any other left-hand side is
    returned unchanged.
    """
    if "~" not in formula:
        return formula, None, None
    lhs, rhs = formula.split("~", 1)
    m = _SURV_LHS.match(lhs)
    if m:
        names = [v.strip() for v in m.group(1).split(",")]
    elif "+" in lhs:
        names = [v.strip() for v in lhs.split("+")]
    else:
        return formula, None, None
    if len(names) not in (2, 3) or not all(_NAME.match(v) for v in names):
        raise MethodIncompatibility(
            f"{function}: cannot read the left-hand side {lhs.strip()!r}.",
            recovery_hint="Write 'time ~ x' with event=, 'time + event ~ x', "
            "'Surv(time, event) ~ x' or 'Surv(start, stop, event) ~ x', "
            "with plain column names.",
            diagnostics={"lhs": lhs.strip()},
        )
    if len(names) == 3:
        if not m:
            raise MethodIncompatibility(
                f"{function}: three columns on the left-hand side need the "
                "Surv(start, stop, event) form.",
                recovery_hint="Write 'Surv(start, stop, event) ~ x', or "
                "'stop + event ~ x' with start=.",
            )
        start, dur, ev = names
    else:
        start = None
        dur, ev = names
    return f"{dur} ~{rhs}", ev, start


def _agree(given: Optional[str], named: Optional[str], what: str, function: str) -> Any:
    """The column named in the formula, unless ``what=`` names another."""
    if named is None or given is None or given == named:
        return given if named is None else named
    raise MethodIncompatibility(
        f"{function}: the formula names {named!r} as the {what} column and "
        f"{what}={given!r} another.",
        recovery_hint=f"Name the {what} column once.",
    )


# ---------------------------------------------------------------------------
# Robust / clustered variance helpers
# ---------------------------------------------------------------------------


def _sandwich_variance(X: Any, hessian_inv: Any, score_i: Any) -> Any:
    """HC0 sandwich variance: H^{-1} (sum s_i s_i') H^{-1}.

    Delegates to the canonical ``core._vcov.sandwich_vcov`` (CLAUDE.md §4).
    """
    from ..core._vcov import sandwich_vcov

    return sandwich_vcov(hessian_inv, score_i, correction="none")


def _cluster_variance(
    X: Any,
    hessian_inv: Any,
    score_i: Any,
    clusters: Any,
) -> Any:
    """Clustered sandwich variance (correction G/(G-1) = 'cgm').

    Byte-identical to the prior hand-rolled sandwich for G >= 2.
    """
    from ..core._vcov import sandwich_vcov

    return sandwich_vcov(hessian_inv, score_i, clusters=clusters, correction="cgm")


# ===================================================================
# CoxResult — extends EconometricResults
# ===================================================================


class CoxResult(EconometricResults):
    """
    Result from Cox proportional hazards estimation.

    Extends ``EconometricResults`` with survival-specific methods:
    ``.plot()``, ``.ph_test()``, ``.baseline_hazard()``, ``.concordance``.

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np, pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> n = 120
    >>> x = rng.normal(size=n)
    >>> time = rng.exponential(scale=np.exp(-0.5 * x))
    >>> event = (rng.random(n) < 0.8).astype(int)
    >>> df = pd.DataFrame({"time": time, "status": event, "x": x})
    >>> res = sp.cox(data=df, duration="time", event="status", x=["x"])
    >>> type(res).__name__
    'CoxResult'
    >>> list(res.params.index)
    ['x']
    >>> bool(isinstance(float(res.concordance), float))
    True
    >>> list(res.baseline_hazard().columns)
    ['time', 'baseline_cumhaz', 'baseline_survival']
    >>> isinstance(res.summary(), str)
    True
    """

    def __init__(
        self,
        params: Any,
        std_errors: Any,
        model_info: Any,
        data_info: Optional[Dict[str, Any]] = None,
        diagnostics: Optional[Dict[str, Any]] = None,
        # Cox-specific internals
        _X: Any = None,
        _durations: Any = None,
        _events: Any = None,
        _baseline_hazard_df: Optional[pd.DataFrame] = None,
        _concordance: Optional[float] = None,
        _schoenfeld_resid: Any = None,
        _strata: Any = None,
        _hazard_ratios: Any = None,
        _hr_ci: Any = None,
    ) -> None:
        super().__init__(params, std_errors, model_info, data_info, diagnostics)
        self._X = _X
        self._durations = _durations
        self._events = _events
        self._baseline_hazard_df = _baseline_hazard_df
        self._concordance_val = _concordance
        self._schoenfeld_resid = _schoenfeld_resid
        self._strata = _strata
        self._hazard_ratios = _hazard_ratios
        self._hr_ci = _hr_ci

    # -- concordance property -----------------------------------------------
    @property
    def concordance(self) -> float:
        """Harrell's C-statistic (concordance index)."""
        if self._concordance_val is None:
            raise RuntimeError("Concordance statistic is not available.")
        return float(self._concordance_val)

    # -- summary ------------------------------------------------------------
    def summary(self, alpha: Optional[float] = None) -> str:
        """Coefficient table, sample counts and (``hazard_ratio=True``) the
        hazard ratios ``exp(coef)`` with their confidence limits.

        Parameters
        ----------
        alpha : float, optional
            Significance level of the intervals; the fit-time level by
            default.

        Returns
        -------
        str
        """
        from ..core.results import SummaryText

        text = str(super().summary(alpha))
        level = self.alpha if alpha is None else alpha
        lines = text.split("\n")
        n_obs = self.data_info.get("nobs")
        n_events = self.data_info.get("n_events")
        counts = []
        if n_obs is not None:
            counts.append(f"Observations: {n_obs}")
        if n_events is not None:
            counts.append(f"Events: {n_events}")
        if self._strata is not None:
            counts.append(f"Strata: {len(np.unique(np.asarray(self._strata)))}")
        # header ends at the second rule; the coefficient table at the
        # first blank line after it
        rules = [i for i, ln in enumerate(lines) if ln and set(ln) == {"="}]
        if counts and len(rules) >= 2:
            lines.insert(rules[1], "   ".join(counts))
        if self.model_info.get("hazard_ratio", True) and len(self.params):
            ci = self.conf_int(level)
            hr = pd.DataFrame(
                {
                    "Haz. Ratio": np.exp(self.params),
                    f"[{level / 2:.3f}": np.exp(ci.iloc[:, 0]),
                    f"{1 - level / 2:.3f}]": np.exp(ci.iloc[:, 1]),
                }
            )
            start = (rules[1] + 2) if len(rules) >= 2 else 0
            blank = next(
                (i for i in range(start, len(lines)) if lines[i] == ""), len(lines)
            )
            block = ["", "Hazard ratios, exp(coef):"]
            block += hr.to_string(float_format="%.4f").split("\n")
            lines[blank:blank] = block
        return SummaryText("\n".join(lines))

    # -- baseline hazard ----------------------------------------------------
    def baseline_hazard(self, survival: str = "exp") -> pd.DataFrame:
        """
        Baseline cumulative hazard at ``x = 0``, under the tie rule of the fit.

        ``ties='breslow'`` gives the Breslow estimator, ``ties='efron'``
        the Efron one, in which the tied deaths of an event time leave the
        risk set one at a time. These are R
        ``survival::basehaz(fit, centered = FALSE)`` and Stata
        ``predict, basechazard`` for the same tie rule; the two estimators
        coincide when no two deaths share a time.

        .. versionchanged:: 1.44
           An Efron fit used to report the Breslow estimator evaluated at
           the Efron coefficients, which is neither package's number when
           deaths are tied. A stratified fit now labels its curves with a
           ``strata`` column.

        Parameters
        ----------
        survival : {"exp", "kp"}, default "exp"
            How ``baseline_survival`` is computed. ``"exp"``: ``exp(-H0)``
            from the cumulative hazard above, R's ``survfit`` /
            ``basehaz`` convention. ``"kp"``: the Kalbfleisch-Prentice
            product-limit estimate, Stata's ``predict, basesurv`` after
            ``stcox``; it solves for the conditional survival at each
            failure time and is not ``exp(-H0)``, though the two are close
            when few subjects fail at a time. Unweighted, unstratified
            right-censored fits only.

            .. versionadded:: 1.48

        Returns
        -------
        pd.DataFrame
            Columns ``time``, ``baseline_cumhaz``, ``baseline_survival``,
            preceded by ``strata`` for a stratified fit (one curve per
            stratum, each starting from its own ``time = 0`` row).
            ``baseline_cumhaz`` is Stata's ``basechazard`` and R's
            ``basehaz``; ``baseline_survival`` matches Stata's
            ``basesurv`` only with ``survival="kp"``.
        """
        if self._baseline_hazard_df is None:
            raise RuntimeError("Baseline hazard is not available.")
        if survival not in ("exp", "kp"):
            raise MethodIncompatibility(
                f"baseline_hazard: survival must be 'exp' or 'kp', got "
                f"{survival!r}.",
                recovery_hint="'kp' is Stata's basesurv, 'exp' is exp(-H0).",
            )
        out = self._baseline_hazard_df.copy()
        if survival == "exp":
            return out
        if (
            self._strata is not None
            or getattr(self, "_weights", None) is not None
            or getattr(self, "_start", None) is not None
            or self._X is None
        ):
            raise MethodIncompatibility(
                "baseline_hazard(survival='kp') is implemented for "
                "unweighted, unstratified fits without entry times.",
                recovery_hint="Use survival='exp' for this fit.",
            )
        from ._kp_baseline import kp_baseline_survival

        times, surv = kp_baseline_survival(
            np.asarray(self.params, dtype=float),
            self._X,
            self._durations,
            self._events,
        )
        lookup = dict(zip(times.tolist(), surv.tolist()))
        out["baseline_survival"] = [
            1.0 if t == 0 else lookup[float(t)] for t in out["time"]
        ]
        return out

    # -- PH test (Schoenfeld residuals) ------------------------------------
    def ph_test(self, transform: Any = "km", method: str = "score") -> pd.DataFrame:
        """
        Test the proportional hazards assumption (Grambsch and Therneau).

        For each covariate the model is embedded in one whose coefficient
        varies with time, ``beta_j(t) = beta_j + theta_j * g(t)``, and
        ``theta_j = 0`` is tested by a score test at the fitted model; the
        ``GLOBAL`` row tests all the ``theta_j`` jointly. No larger model
        is fitted. This is the test of ``survival::cox.zph`` in R (version
        3.0 and later), and the statistics agree with it under either tie
        rule and with strata.

        Parameters
        ----------
        transform : {'km', 'rank', 'identity', 'log'} or callable
            The function of time ``g``. ``'km'`` (default, as in
            ``cox.zph``) is one minus the left-continuous Kaplan-Meier
            estimate of the pooled sample, which spreads the event times
            evenly and keeps a few late events from dominating;
            ``'identity'`` is time itself (the default of Stata
            ``estat phtest``); ``'rank'`` is the rank of the time among all
            observations (among the failures under ``method='approx'``, as
            in Stata); ``'log'`` needs positive times. A callable is
            applied to the array of event times.
        method : {'score', 'approx'}, default 'score'
            ``'score'`` is the score test described above. ``'approx'`` is
            the approximation of Grambsch and Therneau (1994) that Stata
            ``estat phtest`` and versions of ``survival`` before 3.0 report:
            it replaces the information matrix at each event time by the
            average over event times, which turns the test into a
            regression of the scaled Schoenfeld residuals on ``g(t)``. With
            ``transform='identity'`` it reproduces ``estat phtest``, and
            with the other three its ``km``, ``rank`` and ``log`` options.
            As in Stata, the residuals are scaled by the covariance matrix
            the fit reports: after ``robust=`` or ``cluster=`` that is the
            sandwich, so the statistics differ from those of a default
            fit (fit with ``ssc='stata'`` for the ``N/(N-1)`` factor of
            ``stcox, vce(robust)``). Unweighted right-censored fits only.

        Returns
        -------
        pd.DataFrame
            One row per covariate and a final ``GLOBAL`` row, with columns
            ``variable``, ``rho`` (correlation of the scaled Schoenfeld
            residuals with ``g(t)``; missing for ``GLOBAL``), ``chi2``,
            ``df`` and ``p_value``.

        Notes
        -----
        Weighted fits (``weights=``) and counting-process fits (``start=``)
        get the score test of ``cox.zph`` for such fits: the case weights
        enter the score and the information as they enter the partial
        likelihood, the information is the model-based one whatever
        variance the fit reports, and ``g`` ignores the weights (``'km'``
        is the unweighted Kaplan-Meier of the ``(start, stop]`` data,
        ``'rank'`` ranks the stop times of all rows). Fits with
        ``design=`` are refused.

        The two methods differ most when the covariate distribution of the
        risk set changes over time, which is when the average information
        matrix is a poor stand-in for each event time's own.

        .. versionchanged:: 1.48
           ``method='approx'`` after a ``robust=`` / ``cluster=`` fit used
           the model-based covariance and so returned the statistics of the
           default fit. ``method='score'`` is unchanged.

        Before 1.39 this method returned ``n * rho^2`` with ``rho`` the
        Spearman correlation between time and the unscaled residuals. That
        number is not the Grambsch-Therneau statistic and was several times
        too small in places.

        Examples
        --------
        >>> import numpy as np, pandas as pd
        >>> import statspai as sp
        >>> rng = np.random.default_rng(0)
        >>> n = 400
        >>> x = rng.binomial(1, 0.5, n)
        >>> t = rng.exponential(1.0, n) ** np.where(x == 1, 2.0, 1.0)
        >>> df = pd.DataFrame({"t": t, "d": 1, "x": x})
        >>> fit = sp.cox(data=df, duration="t", event="d", x=["x"])
        >>> bool(fit.ph_test().loc[0, "p_value"] < 0.01)
        True

        References
        ----------
        [@grambsch1994proportional]
        """
        if self.model_info.get("tvc") is not None:
            # R cox.zph refuses tt() terms for the same reason: the model
            # already has coefficients that vary with time, and its rows
            # are the split episodes, not the observations.
            raise MethodIncompatibility(
                "ph_test: this fit has time-varying coefficients (tvc=); the "
                "Grambsch-Therneau test is defined for the proportional model.",
                recovery_hint="Test the tvc coefficients themselves (their "
                "z statistics test proportionality against g(t)), or refit "
                "without tvc= and call ph_test().",
            )
        if self.model_info.get("survey_design") is not None:
            raise MethodIncompatibility(
                "ph_test: this fit used design= (a complex survey design); "
                "the score test here uses the model-based information and "
                "would ignore the strata and PSUs.",
                recovery_hint="Refit with weights=<design weight column> for "
                "a weighted (non-design) proportional-hazards test.",
            )
        fit_ties = str(self.model_info.get("ties", "efron")).lower()
        if fit_ties in ("exact", "exactm"):
            raise MethodIncompatibility(
                f"ph_test: not available after ties={fit_ties!r}. The test is "
                "built from Schoenfeld residuals, which the exact "
                "likelihoods do not define (R residuals(type='schoenfeld') "
                "refuses the fit as well).",
                recovery_hint="Refit with ties='efron' to test proportional "
                "hazards; the two fits estimate the same model.",
            )
        w_arr = getattr(self, "_weights", None)
        start_arr = getattr(self, "_start", None)
        beta = np.asarray(self.params.values, dtype=float)
        X = np.asarray(self._X, dtype=float)
        T = np.asarray(self._durations, dtype=float)
        E = np.asarray(self._events)
        strata = self._strata
        if strata is None:
            strata = np.zeros(len(T), dtype=int)
        breslow = str(self.model_info.get("ties", "efron")).lower() == "breslow"
        names = list(self.params.index)
        p = len(names)
        method = str(method).lower()
        if method not in ("score", "approx"):
            raise MethodIncompatibility(
                f"ph_test: method must be 'score' or 'approx', got {method!r}",
                recovery_hint="Use method='score' (cox.zph) or 'approx' (Stata).",
            )
        if method == "approx" and (w_arr is not None or start_arr is not None):
            raise MethodIncompatibility(
                "ph_test(method='approx') is the Grambsch-Therneau "
                "approximation for unweighted right-censored fits; this fit "
                "used weights= or start= (counting-process data).",
                recovery_hint="Use method='score' (R survival::cox.zph), "
                "which handles case weights and (start, stop] data.",
            )

        kern = CoxKernel(
            X,
            T,
            E,
            np.asarray(strata),
            breslow=breslow,
            weights=w_arr,
            start=start_arr,
        )
        ev, times, U_k, resid_group, resid = kern.event_time_scores(beta)
        if len(times) < 2:
            raise DataInsufficient(
                "ph_test needs at least two distinct event times.",
            )
        ev_only = method == "approx"
        g_k = _ph_time_transform(transform, T, E, times, ev_only, start=start_arr)
        if not np.all(np.isfinite(g_k)):
            raise DataInsufficient(
                f"ph_test: transform={transform!r} is not finite at every "
                "event time (the log needs positive times).",
                recovery_hint="Use transform='km' or 'rank'.",
            )
        # g at each death is g at its event time
        g_group = np.zeros(kern.rs.n_groups)
        g_group[ev] = g_k
        g_event = g_group[resid_group]

        # The information of each event time enters only through three
        # weighted sums, which need no per-time matrix.
        is_event = np.zeros(kern.rs.n_groups)
        is_event[ev] = 1.0
        U = np.einsum("k,kj->j", g_k, U_k)
        I_bb = kern.information(beta, is_event)
        I_bg = kern.information(beta, g_group)
        I_gg = kern.information(beta, g_group**2)
        try:
            I_bb_inv = np.linalg.inv(I_bb)
        except np.linalg.LinAlgError:
            I_bb_inv = _pinv(I_bb)
        V_theta = I_gg - I_bg @ I_bb_inv @ I_bg

        # Scaled Schoenfeld residuals: the descriptive correlation, and the
        # whole of the 1994 approximation.
        n_dead = resid.shape[0]
        # estat phtest scales the residuals by the covariance the fit
        # reports (e(V)): the sandwich after vce(robust) / vce(cluster).
        # The score test keeps the model-based information, as cox.zph.
        V_scale = I_bb_inv
        if method == "approx" and getattr(self, "_var_is_sandwich", False):
            V_fit = getattr(self, "_var_beta", None)
            if V_fit is not None and np.shape(V_fit) == I_bb_inv.shape:
                V_scale = np.asarray(V_fit, dtype=float)
        scaled = resid @ V_scale * n_dead
        g_c = g_event - g_event.mean()
        ss_g = float(g_c @ g_c)
        approx_num = g_c @ scaled  # (p,)
        approx_raw = g_c @ resid

        rows = []
        for j, var in enumerate(names):
            if method == "score":
                v_j = float(V_theta[j, j])
                chi2 = float(U[j] ** 2 / v_j) if v_j > 0 else float("nan")
            else:
                chi2 = float(approx_num[j] ** 2 / (n_dead * V_scale[j, j] * ss_g))
            col = scaled[:, j]
            if np.std(col) > 0 and np.std(g_event) > 0:
                rho = float(np.corrcoef(g_event, col)[0, 1])
            else:
                rho = float("nan")
            rows.append(
                {
                    "variable": var,
                    "rho": rho,
                    "chi2": chi2,
                    "df": 1,
                    "p_value": float(stats.chi2.sf(chi2, df=1)),
                }
            )
        if method == "approx":
            chi2_g = float(approx_raw @ V_scale @ approx_raw * n_dead / ss_g)
        else:
            try:
                chi2_g = float(U @ np.linalg.solve(V_theta, U))
            except np.linalg.LinAlgError:
                chi2_g = float(U @ _pinv(V_theta) @ U)
        rows.append(
            {
                "variable": "GLOBAL",
                "rho": float("nan"),
                "chi2": chi2_g,
                "df": p,
                "p_value": float(stats.chi2.sf(chi2_g, df=p)),
            }
        )
        return pd.DataFrame(rows)

    # -- plot ---------------------------------------------------------------
    def plot(self, kind: str = "survival", ax: Any = None, **kwargs: Any) -> Any:
        """
        Plot survival-related curves.

        Parameters
        ----------
        kind : str
            ``'survival'`` — baseline survival curve,
            ``'hazard'`` — baseline cumulative hazard,
            ``'hr'`` — hazard ratio forest plot.
        ax : matplotlib.Axes, optional
        **kwargs
            ``type=`` is accepted as an alias of ``kind`` (the spelling
            other result classes use); the rest go to matplotlib.
        """
        import matplotlib.pyplot as plt

        if "type" in kwargs:
            # ``type=`` used to fall into **kwargs and be handed to
            # matplotlib, so an unknown value silently drew the survival
            # curve.
            kind = kwargs.pop("type")
            if kind == "auto":
                kind = "survival"
        if kind not in ("survival", "hazard", "hr"):
            raise MethodIncompatibility(
                f"Unknown kind={kind!r}. Use 'survival', 'hazard', or 'hr'.",
                recovery_hint="Pass kind='survival', 'hazard' or 'hr'.",
                diagnostics={"kind": kind},
            )

        if ax is None:
            fig, ax = plt.subplots(figsize=kwargs.pop("figsize", (7, 4)))

        bh = self._baseline_hazard_df
        if bh is None:
            raise RuntimeError("Baseline hazard is not available for plotting.")

        if "strata" in bh.columns and kind in ("survival", "hazard"):
            col = "baseline_survival" if kind == "survival" else "baseline_cumhaz"
            for lev, part in bh.groupby("strata", sort=False):
                ax.step(part["time"], part[col], where="post", label=str(lev), **kwargs)
            ax.set_xlabel("Time")
            if kind == "survival":
                ax.set_ylabel("Baseline survival probability")
                ax.set_title("Cox baseline survival curve")
                ax.set_ylim(0, 1.05)
            else:
                ax.set_ylabel("Cumulative hazard")
                ax.set_title("Cox baseline cumulative hazard")
            ax.legend(title="strata")
        elif kind == "survival":
            ax.step(bh["time"], bh["baseline_survival"], where="post", **kwargs)
            ax.set_xlabel("Time")
            ax.set_ylabel("Baseline survival probability")
            ax.set_title("Cox baseline survival curve")
            ax.set_ylim(0, 1.05)
        elif kind == "hazard":
            ax.step(bh["time"], bh["baseline_cumhaz"], where="post", **kwargs)
            ax.set_xlabel("Time")
            ax.set_ylabel("Cumulative hazard")
            ax.set_title("Cox baseline cumulative hazard")
        elif kind == "hr":
            hr = self._hazard_ratios
            if hr is None or self._hr_ci is None:
                raise RuntimeError("Hazard-ratio intervals are not available.")
            lo, hi = self._hr_ci[:, 0], self._hr_ci[:, 1]
            names = list(self.params.index)
            y = np.arange(len(names))
            ax.errorbar(hr, y, xerr=[hr - lo, hi - hr], fmt="o", capsize=4)
            ax.axvline(1, ls="--", color="grey", lw=0.8)
            ax.set_yticks(y)
            ax.set_yticklabels(names)
            ax.set_xlabel("Hazard Ratio")
            ax.set_title(f"Hazard Ratios ({level_label(self.alpha)} CI)")
        else:
            raise ValueError(
                f"Unknown kind={kind!r}. Use 'survival', 'hazard', or 'hr'."
            )

        plt.tight_layout()
        return ax

    # -- repr ---------------------------------------------------------------
    def __repr__(self) -> str:
        n_obs = self.data_info.get("nobs", "?")
        n_events = self.data_info.get("n_events", "?")
        return (
            f"<CoxResult: {len(self.params)} covariates, "
            f"{n_obs} obs, {n_events} events, C={self._concordance_val:.4f}>"
        )


# ===================================================================
# KMResult — Kaplan-Meier result
# ===================================================================


class _GroupDict(dict):
    """Per-group values keyed by the group's label; the value in the data
    (``1`` or ``1.0`` for the label ``'1.0'``) finds the same entry."""

    def __missing__(self, key: Any) -> Any:
        for label in self:
            if label == str(key) or _same_number(label, key):
                return self[label]
        raise KeyError(key)


def _same_number(label: str, key: Any) -> bool:
    try:
        return float(label) == float(key)
    except (TypeError, ValueError):
        return False


# A Kaplan-Meier step "equals" 1 - p when it is this close (R
# quantile.survfit's sqrt(.Machine$double.eps)); the cumulative product
# 136/160 comes out as 0.8500000000000002.
_KM_QUANTILE_TOL = float(np.sqrt(np.finfo(float).eps))


class KMResult(ResultProtocolMixin):
    """
    Kaplan-Meier survival analysis result.

    Attributes
    ----------
    survival_table : pd.DataFrame
        Life table with ``time``, ``n_risk``, ``n_event``, ``n_censor``,
        ``survival``, ``std_err``, ``ci_lower``, ``ci_upper``.
    median_survival : float or dict
        Median survival time (per group if groups present).

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np, pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> n = 120
    >>> df = pd.DataFrame({
    ...     "time": rng.exponential(10, n).round(2),
    ...     "status": (rng.random(n) < 0.7).astype(int),
    ... })
    >>> km = sp.kaplan_meier(data=df, duration="time", event="status",
    ...                      conf_type="log-log")
    >>> type(km).__name__
    'KMResult'
    >>> "survival" in km.survival_table.columns
    True
    >>> bool(0.0 <= km.survival_table["survival"].iloc[-1] <= 1.0)
    True
    >>> isinstance(km.summary(), str)
    True
    """

    def __init__(
        self,
        tables: Dict[str, pd.DataFrame],
        alpha: float = 0.05,
        conf_type: Optional[str] = None,
        delayed_entry: bool = False,
        group_values: Optional[Dict[str, Any]] = None,
    ):
        self._tables = tables  # group_name -> DataFrame
        # group_name -> the value in the data (0.0, not "0.0"), which is
        # what the ``group`` column of the tables carries
        self._group_values = dict(group_values or {})
        self._alpha = alpha
        self._conf_type = conf_type
        self._delayed_entry = delayed_entry
        #: options that change the numbers, set by ``sp.kaplan_meier``
        self.model_info: Dict[str, Any] = {}

    @property
    def survival_table(self) -> pd.DataFrame:
        """Life table (combined if multiple groups)."""
        if len(self._tables) == 1:
            return list(self._tables.values())[0]
        parts = []
        for g, df in self._tables.items():
            tmp = df.copy()
            tmp.insert(0, "group", self._group_values.get(g, g))
            parts.append(tmp)
        return pd.concat(parts, ignore_index=True)

    @property
    def median_survival(self) -> Union[float, Dict[str, float]]:
        """Median survival time (scalar or dict by group).

        The first time at which ``S(t) <= 0.5``, as Stata ``stci`` reports
        it. When ``S(t)`` equals 0.5 exactly on a step, R ``survfit``
        reports the midpoint between that time and the next event time
        instead (deaths at 1, 2, 3, 4: Stata 2, R 2.5). A step within
        ``sqrt(machine epsilon)`` of 0.5 counts as reaching it (R
        ``quantile.survfit``'s tolerance), so a product-limit value such
        as ``0.5000000000000001`` is not skipped.
        """
        result = {}
        for g, df in self._tables.items():
            below = df.loc[df["survival"] <= 0.5 + _KM_QUANTILE_TOL]
            result[g] = float(below["time"].iloc[0]) if len(below) > 0 else np.nan
        if len(result) == 1:
            return list(result.values())[0]
        return _GroupDict(result)

    def quantiles(self, probs: Any = (0.25, 0.5, 0.75)) -> pd.DataFrame:
        """Quantiles of the survival time with confidence limits.

        The ``p`` quantile is the first time at which ``S(t) <= 1 - p``
        (``p = 0.5`` is :attr:`median_survival`). Its confidence limits are
        the same quantile of the two confidence bands of the curve
        (Brookmeyer and Crowley 1982): the lower limit is the first time
        the lower band reaches ``1 - p``, the upper limit the first time
        the upper band does, and a limit is missing when its band never
        gets there. They therefore follow the ``conf_type`` and ``alpha``
        of the fit. These are the limits R ``quantile(survfit)`` /
        ``print(survfit)`` report (``0.95LCL``, ``0.95UCL``); when ``S(t)``
        equals ``1 - p`` exactly on a step, R reports the midpoint of that
        step for the estimate where this method (as Stata ``stci``) reports
        its left end. A curve or band within ``sqrt(machine epsilon)`` of
        ``1 - p`` counts as reaching it (R ``quantile.survfit``'s
        tolerance): the product of the Kaplan-Meier factors can land a
        rounding error above a level it equals exactly.

        Parameters
        ----------
        probs : float or sequence of float
            Probabilities in (0, 1): the fraction that has failed.

        Returns
        -------
        pd.DataFrame
            Columns ``prob``, ``time``, ``ci_lower``, ``ci_upper``,
            preceded by ``group`` when the fit has groups.

        Examples
        --------
        >>> import statspai as sp
        >>> import numpy as np, pandas as pd
        >>> rng = np.random.default_rng(0)
        >>> df = pd.DataFrame({"time": rng.exponential(10, 200).round(1) + 0.1,
        ...                    "status": (rng.random(200) < 0.8).astype(int)})
        >>> km = sp.kaplan_meier(data=df, duration="time", event="status",
        ...                      conf_type="log")
        >>> q = km.quantiles(0.5)
        >>> bool(q["ci_lower"].iloc[0] <= q["time"].iloc[0] <= q["ci_upper"].iloc[0])
        True
        """
        p_arr = np.atleast_1d(np.asarray(probs, dtype=float))
        if (
            p_arr.size == 0
            or np.any(~np.isfinite(p_arr))
            or np.any((p_arr <= 0) | (p_arr >= 1))
        ):
            raise MethodIncompatibility(
                f"quantiles: probs must lie strictly between 0 and 1, got {probs!r}",
                recovery_hint="Pass e.g. probs=(0.25, 0.5, 0.75).",
                diagnostics={"probs": [float(v) for v in p_arr]},
            )

        def _first(df: pd.DataFrame, col: str, level: float) -> float:
            values = df[col].to_numpy(dtype=float)
            hit = np.flatnonzero(values <= level + _KM_QUANTILE_TOL)
            return float(df["time"].iloc[hit[0]]) if len(hit) else float("nan")

        rows = []
        for g, df in self._tables.items():
            for p in p_arr:
                level = 1.0 - float(p)
                row = {
                    "group": self._group_values.get(g, g),
                    "prob": float(p),
                    "time": _first(df, "survival", level),
                    "ci_lower": _first(df, "ci_lower", level),
                    "ci_upper": _first(df, "ci_upper", level),
                }
                rows.append(row)
        out = pd.DataFrame(rows)
        if len(self._tables) == 1:
            out = out.drop(columns="group")
        return out

    # -- summary -----------------------------------------------------------
    def summary(self) -> str:
        """Formatted summary of the Kaplan-Meier analysis."""
        out = []
        out.append("=" * 72)
        out.append("Kaplan-Meier Survival Estimates")
        out.append("=" * 72)
        level = 100 * (1 - self._alpha)
        med_ci = self.quantiles(0.5)
        if "group" in med_ci.columns:
            med_ci = med_ci.drop(columns="group")
            med_ci.index = list(self._tables.keys())
        else:
            med_ci.index = list(self._tables.keys())

        def _fmt(v: float) -> str:
            return "not reached" if np.isnan(v) else f"{v:.4f}"

        for g, df in self._tables.items():
            n = df["n_risk"].iloc[0] if len(df) > 0 else 0
            n_events = df["n_event"].sum()
            # the table lists event times only, so the censored count is
            # what is left of the initial risk set (not defined with
            # delayed entry, where rows join the risk set later)
            n_censor = np.nan if self._delayed_entry else float(n - n_events)
            med = float(med_ci.loc[g, "time"])
            label = f"Group: {g}" if len(self._tables) > 1 else "Overall"
            out.append(f"\n{label}")
            out.append(f"  N at risk (start): {n:g}")
            out.append(f"  Number of events : {n_events:g}")
            if not np.isnan(n_censor):
                out.append(f"  Number censored  : {n_censor:g}")
            out.append(f"  Median survival  : {_fmt(med)}")
            lo_txt = _fmt(float(med_ci.loc[g, "ci_lower"]))
            hi_txt = _fmt(float(med_ci.loc[g, "ci_upper"]))
            out.append(f"    {level:g}% CI         : [{lo_txt}, {hi_txt}]")
        out.append("")
        ct = self._conf_type if self._conf_type is not None else "as fitted"
        out.append(
            f"Confidence intervals: {level:g}%, {ct} scale; the limits of the "
            "median are where"
        )
        out.append("the confidence bands of S(t) cross 0.5 (Brookmeyer-Crowley).")
        out.append("=" * 72)
        return "\n".join(out)

    # -- plot ---------------------------------------------------------------
    def plot(self, ax: Any = None, **kwargs: Any) -> Any:
        """
        Plot Kaplan-Meier survival curves with confidence bands.

        Parameters
        ----------
        ax : matplotlib.Axes, optional
        """
        import matplotlib.pyplot as plt

        if ax is None:
            fig, ax = plt.subplots(figsize=kwargs.pop("figsize", (7, 4)))

        for g, df in self._tables.items():
            label = g if len(self._tables) > 1 else "KM estimate"
            ax.step(df["time"], df["survival"], where="post", label=label)
            ax.fill_between(
                df["time"],
                df["ci_lower"],
                df["ci_upper"],
                step="post",
                alpha=0.15,
            )

        ax.set_xlabel("Time")
        ax.set_ylabel("Survival probability")
        ax.set_title("Kaplan-Meier survival curve")
        ax.set_ylim(0, 1.05)
        if len(self._tables) > 1:
            ax.legend()
        plt.tight_layout()
        return ax

    def __repr__(self) -> str:
        groups = list(self._tables.keys())
        if len(groups) == 1:
            n_ev = int(list(self._tables.values())[0]["n_event"].sum())
            return f"<KMResult: {n_ev} events>"
        return f"<KMResult: {len(groups)} groups>"


# ===================================================================
# Internal: Kaplan-Meier computation
# ===================================================================


def _km_table(
    durations: Any, events: Any, alpha: float = 0.05, conf_type: str = "plain"
) -> pd.DataFrame:
    """Build a KM life table from raw duration/event arrays."""
    durations = np.asarray(durations, dtype=float)
    events = np.asarray(events, dtype=float)
    n_total = len(durations)

    z = stats.norm.ppf(1 - alpha / 2)

    # One pass over the distinct times: the risk set at a time is everyone
    # not yet counted out, so the counts are running totals.
    all_times, inv, counts = np.unique(
        durations, return_inverse=True, return_counts=True
    )
    dead_at = np.bincount(inv, weights=(events == 1), minlength=len(all_times))
    cens_at = np.bincount(inv, weights=(events == 0), minlength=len(all_times))
    risk_at = n_total - (np.cumsum(counts) - counts)
    keep = dead_at > 0
    unique_times = all_times[keep]
    n_risk = risk_at[keep].astype(float)
    n_event = dead_at[keep]
    n_censor = cens_at[keep]

    survival = np.cumprod(1 - n_event / n_risk)
    with np.errstate(divide="ignore", invalid="ignore"):
        # Greenwood variance; a time that empties the risk set adds nothing
        inc = np.where(n_risk > n_event, n_event / (n_risk * (n_risk - n_event)), 0.0)
    var_sum = np.cumsum(inc)
    se = survival * np.sqrt(var_sum)

    plain = (
        (conf_type == "plain") | (var_sum <= 0) | ~((survival > 0.0) & (survival < 1.0))
    )
    ci_lo = np.maximum(0.0, survival - z * se)
    ci_hi = np.minimum(1.0, survival + z * se)
    if conf_type != "plain":
        undefined = plain & (survival <= 0.0)  # undefined on the log scales
        ci_lo[undefined] = np.nan
        ci_hi[undefined] = np.nan
        ok = ~plain
        with np.errstate(divide="ignore", invalid="ignore"):
            if conf_type == "log":
                # symmetric for log S(t): R survival::survfit's default
                half = z * np.sqrt(var_sum)
                lo = survival * np.exp(-half)
                hi = np.minimum(1.0, survival * np.exp(half))
            else:
                # symmetric for log(-log S(t)): Stata sts list's default
                half = z * np.sqrt(var_sum) / np.abs(np.log(survival))
                lo = survival ** np.exp(half)
                hi = survival ** np.exp(-half)
        ci_lo[ok] = lo[ok]
        ci_hi[ok] = hi[ok]

    body = pd.DataFrame(
        {
            "time": unique_times,
            "n_risk": n_risk.astype(int),
            "n_event": n_event.astype(int),
            "n_censor": n_censor.astype(int),
            "survival": survival,
            "std_err": se,
            "ci_lower": ci_lo,
            "ci_upper": ci_hi,
        }
    )

    # Prepend time=0 row
    t0 = {
        "time": 0.0,
        "n_risk": n_total,
        "n_event": 0,
        "n_censor": 0,
        "survival": 1.0,
        "std_err": 0.0,
        "ci_lower": 1.0,
        "ci_upper": 1.0,
    }
    if not len(body):
        return pd.DataFrame([t0])
    return pd.concat([pd.DataFrame([t0]), body], ignore_index=True)


def _with_cumhaz(table: pd.DataFrame, with_se: bool) -> pd.DataFrame:
    """Add the Nelson-Aalen cumulative hazard (and its Aalen SE)."""
    n_risk = table["n_risk"].to_numpy(dtype=float)
    n_event = table["n_event"].to_numpy(dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        inc = np.where(n_risk > 0, n_event / n_risk, 0.0)
        inc2 = np.where(n_risk > 0, n_event / n_risk**2, 0.0)
    out = table.copy()
    out["cumhaz"] = np.cumsum(inc)
    if with_se:
        out["cumhaz_se"] = np.sqrt(np.cumsum(inc2))
    return out


# ===================================================================
# kaplan_meier()
# ===================================================================


@weight_rule("kaplan_meier", bad="refuse")
def kaplan_meier(
    data: pd.DataFrame,
    duration: str,
    event: str,
    group: Optional[str] = None,
    alpha: float = 0.05,
    conf_type: Optional[str] = "log-log",
    weights: Optional[str] = None,
    start: Optional[str] = None,
    cluster: Optional[str] = None,
    se_method: Optional[str] = None,
    design: Optional[Any] = None,
    crit_dist: Optional[Literal["t", "normal"]] = None,
) -> KMResult:
    """
    Kaplan-Meier non-parametric survival function estimator.

    Parameters
    ----------
    data : pd.DataFrame
        Input data.
    duration : str
        Column name for duration / follow-up time.
    event : str
        Column name for event indicator (1 = event, 0 = censored).
    group : str, optional
        Column name for group variable (stratification).
    alpha : float
        Significance level for confidence intervals (Greenwood formula).
    conf_type : {"log-log", "log", "plain"}, default "log-log"
        Scale on which the interval is symmetric. ``"plain"`` is ``S(t)
        +/- z se`` truncated to [0, 1]; ``"log"`` is symmetric for ``log
        S(t)`` (the default of R ``survival::survfit``); ``"log-log"`` for
        ``log(-log S(t))`` (the default of Stata ``sts list``), which
        always stays inside (0, 1) and has the best coverage in the
        tails. The estimate and its standard error are the same under all
        three.

        .. versionchanged:: 1.40.0
            The default is ``"log-log"`` (it was ``"plain"``): the plain
            interval is the one of the three that leaves [0, 1] and has to
            be truncated, and it is neither reference package's default.
            Pass ``conf_type="plain"`` for the interval of 1.39 and
            earlier.
    weights : str, optional
        Column of non-negative case weights (inverse-probability-of-
        treatment weights give the IPTW-adjusted curve of each ``group``).
        Deaths and the number at risk are weighted sums, as in R
        ``survfit(weights=)``; ``n_risk`` / ``n_event`` / ``n_censor`` are
        then weighted and reported as floats.
    start : str, optional
        Column with each row's entry time: counting-process data ``(start,
        duration]`` (delayed entry), as R ``Surv(start, stop, event)``. A
        row is at risk at ``t`` iff ``start < t <= duration``.
    cluster : str, optional
        Column whose levels are independent units (subject id with several
        rows); the robust variance sums the influence within each.
    se_method : {'greenwood', 'ij', 'xie_liu'}, optional
        ``'greenwood'`` is Greenwood's formula on the (weighted) counts;
        ``'ij'`` the infinitesimal jackknife (robust) variance of R
        ``survfit(robust=TRUE)``, which treats the weights as fixed
        sampling weights; ``'xie_liu'`` Greenwood's formula with the
        effective number at risk ``(sum w)^2 / sum w^2`` in the denominator,
        the variance R ``adjustedCurves`` reports for IPTW Kaplan-Meier
        curves (``adjustedsurv(method = "iptw_km")``). Not given: R
        survfit's default, ``'ij'`` with ``cluster=`` or non-integer weights
        and ``'greenwood'`` otherwise.
    design : SurveyDesign, optional
        A complex survey design from :func:`sp.svydesign` declared on
        ``data`` (same rows). The curve is weighted by the design weights
        and ``std_err`` is the survey linearisation of the influence of
        each row on ``S(t)`` over strata, PSUs and the finite population
        correction (R ``survey::svyrecvar`` applied to the weighted
        infinitesimal-jackknife influence that ``survival``'s
        ``resid(survfit, type = "surv")`` reports), with intervals on
        the t distribution with the design degrees of freedom. R
        ``svykm(se = TRUE)`` is not this estimator: its curve differs
        from the product-limit one. Each
        ``group``'s curve is a domain: its standard errors keep every PSU
        of the design. Not with ``weights=``, ``cluster=`` or
        ``se_method=``.
    crit_dist : {'t', 'normal'}, optional
        With ``design=`` only: the distribution behind the limits. ``'t'``
        (default) has the design degrees of freedom, as Stata ``svy:``
        estimation commands; ``'normal'`` with ``conf_type='log'`` is the
        interval of R ``confint(svykm(se = TRUE))``. Without a design the
        limits are normal, as in ``sts`` and ``survfit``.

    Returns
    -------
    KMResult
        Object with ``.survival_table``, ``.median_survival``, ``.plot()``,
        ``.summary()``. The table also carries the Nelson-Aalen cumulative
        hazard ``cumhaz = sum n_event / n_risk`` (Stata ``sts generate
        h = na``, R ``survfit()$cumhaz``) and, for unweighted data without
        ``start`` or ``cluster``, its standard error ``cumhaz_se =
        sqrt(sum n_event / n_risk^2)`` (Stata ``sts list, na``, R
        ``survfit()$std.chaz``).

        .. versionadded:: 1.48
           ``cumhaz`` and ``cumhaz_se``.

    Notes
    -----
    Where the estimate reaches zero (the last subject at risk fails) the
    ``"log"`` and ``"log-log"`` intervals are undefined and are reported
    as NaN, as R's ``survfit`` reports ``NA``; Stata's ``sts list`` prints
    the limits of the previous time there instead.

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np, pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> n = 150
    >>> df = pd.DataFrame({
    ...     "time": rng.exponential(10, n).round(2),
    ...     "status": (rng.random(n) < 0.7).astype(int),
    ... })
    >>> km = sp.kaplan_meier(data=df, duration="time", event="status",
    ...                      conf_type="log-log")
    >>> bool("survival" in km.survival_table.columns)
    True
    >>> bool(isinstance(km.median_survival, float))
    True
    """
    if conf_type is None:  # explicit None: the default
        conf_type = "log-log"
    conf_type = str(conf_type).lower().replace("loglog", "log-log")
    if conf_type not in ("plain", "log", "log-log"):
        raise ValueError(
            f"conf_type must be 'plain', 'log' or 'log-log', got {conf_type!r}"
        )
    if crit_dist is not None:
        from ..core._reference_dist import pick_crit_dist

        crit_dist = pick_crit_dist(  # type: ignore[assignment]
            crit_dist,
            function="kaplan_meier",
            default="t",
            t_rule="the design degrees of freedom",
        )
        if design is None:
            raise MethodIncompatibility(
                "kaplan_meier: crit_dist= goes with a survey design.",
                recovery_hint="Drop crit_dist=: without a design the limits are "
                "normal in Stata sts and R survfit alike.",
                diagnostics={"crit_dist": crit_dist},
            )
    svy: Any = None
    if design is not None:
        from ..survey.linearization import check_design

        svy = check_design(
            design,
            data,
            function="kaplan_meier",
            weights=weights,
            cluster=cluster,
            allow_calibrated=False,
        )
        if se_method is not None:
            raise MethodIncompatibility(
                "kaplan_meier: design= gives the survey linearisation "
                "variance; se_method= cannot be combined with it.",
                recovery_hint="Drop se_method=.",
            )
        data = data.assign(__svy_row__=np.arange(len(data)))
    extra = [c for c in (weights, start, cluster) if c is not None]
    from ._validate import check_duration_event, warn_missing_weights

    warn_missing_weights(data, weights, "kaplan_meier")
    data = data.dropna(subset=[duration, event] + extra)
    check_duration_event(data[duration], data[event], "kaplan_meier")

    from ._km import km_table_weighted, resolve_km_se

    w_all = data[weights].values.astype(float) if weights is not None else None
    if w_all is not None and (not np.all(np.isfinite(w_all)) or (w_all < 0).any()):
        raise MethodIncompatibility(
            "kaplan_meier: weights must be finite and non-negative.",
            recovery_hint="Check the weight column for negative or infinite values.",
        )
    if start is not None and not np.all(
        data[start].values.astype(float) < data[duration].values.astype(float)
    ):
        raise DataInsufficient(
            "kaplan_meier: start must be strictly less than the duration on "
            "every row.",
            recovery_hint="Drop or fix the zero-length intervals.",
        )
    se_kind = resolve_km_se(se_method, w_all, cluster)
    plain_path = weights is None and start is None and se_kind == "greenwood"
    if svy is not None:
        se_kind = "survey_linearization"

    def _table(gdf: pd.DataFrame) -> pd.DataFrame:
        return _with_cumhaz(_table_km(gdf), plain_path)

    def _table_km(gdf: pd.DataFrame) -> pd.DataFrame:
        if svy is not None:
            from ._km import km_table_design

            return km_table_design(
                gdf[duration].values.astype(float),
                gdf[event].values,
                gdf[start].values.astype(float) if start is not None else None,
                svy,
                gdf["__svy_row__"].to_numpy(),
                alpha,
                conf_type,
                crit_dist or "t",
            )
        if plain_path:
            return _km_table(gdf[duration].values, gdf[event].values, alpha, conf_type)
        return km_table_weighted(
            gdf[duration].values.astype(float),
            gdf[event].values,
            gdf[weights].values.astype(float) if weights is not None else None,
            gdf[start].values.astype(float) if start is not None else None,
            gdf[cluster].values if cluster is not None else None,
            se_kind,
            alpha,
            conf_type,
        )

    group_values: Dict[str, Any] = {}
    if group is None:
        tables = {"all": _table(data)}
    else:
        tables = {}
        for g_val, gdf in data.groupby(group):
            tables[str(g_val)] = _table(gdf)
            group_values[str(g_val)] = g_val

    _result = KMResult(
        tables,
        alpha=alpha,
        conf_type=conf_type,
        delayed_entry=start is not None,
        group_values=group_values,
    )
    _result.model_info = {
        "se_method": se_kind,
        "conf_type": conf_type,
        "weights": weights,
        "start": start,
        "cluster": cluster,
        "group": group,
        "alpha": alpha,
        "crit_dist": (crit_dist or "t") if svy is not None else "normal",
    }
    try:
        from ..output._lineage import attach_provenance as _attach_prov

        _attach_prov(
            _result,
            function="sp.survival.kaplan_meier",
            params={
                "duration": duration,
                "event": event,
                "group": group,
                "alpha": alpha,
                "weights": weights,
                "start": start,
                "cluster": cluster,
                "se_method": se_kind,
                "design": None if design is None else repr(design),
            },
            data=data,
            overwrite=False,
        )
    except Exception:  # pragma: no cover
        pass
    return _result


# ===================================================================
# logrank_test()
# ===================================================================


def logrank_test(
    data: pd.DataFrame,
    duration: str,
    event: str,
    group: str,
    rho: float = 0.0,
    strata: Optional[str] = None,
    test: str = "logrank",
) -> dict:
    """
    Log-rank test for equality of survival distributions across groups.

    Parameters
    ----------
    data : pd.DataFrame
    duration, event, group : str
        Column names.
    rho : float, default 0.0
        Power of the Harrington-Fleming ``G-rho`` weight ``S(t-)^rho``,
        with ``S`` the Kaplan-Meier estimate of the pooled sample (of the
        stratum) just before each event time. ``0`` is the log-rank
        (Mantel-Haenszel) test; ``1`` is the Peto-Peto modification of the
        Gehan-Wilcoxon test, which gives more weight to early differences.
        R ``survival::survdiff(rho=)``.
    strata : str, optional
        Column of strata. The observed and expected counts and the
        variance are computed within each stratum and summed (the
        stratified log-rank test; R ``survdiff(... + strata(s))``, Stata
        ``sts test, strata(s)``).
    test : {'logrank', 'wilcoxon', 'tware', 'peto'}, default 'logrank'
        The weight given to each event time, as Stata ``sts test``:
        ``'logrank'`` weight one; ``'wilcoxon'`` the number at risk
        ``n_j`` (Wilcoxon-Breslow-Gehan, ``sts test, wilcoxon``);
        ``'tware'`` ``sqrt(n_j)`` (Tarone-Ware); ``'peto'`` the
        Peto-Peto-Prentice survivor estimate ``prod_{i <= j} (1 - d_i /
        (n_i + 1))``. With strata the weights are computed within each
        stratum. Cannot be combined with ``rho != 0``; note that
        ``test='peto'`` is not ``rho=1`` (that weight is the Kaplan-Meier
        ``S(t-)``).

    Returns
    -------
    dict
        Keys: ``test_statistic``, ``p_value``, ``df``, ``n_groups``,
        ``expected_events`` (per group), ``observed_events`` (per group),
        ``weighted_o_minus_e`` (per group), ``rho``, ``test`` and, for a
        stratified test, ``n_strata``. With ``rho != 0`` the observed and
        expected counts are the weighted ones, as ``survdiff`` prints
        them; with ``test=`` they are the unweighted counts and
        ``weighted_o_minus_e`` is the weighted difference (Stata's "Sum of
        ranks" column), as ``sts test`` prints them.

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np, pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> n = 150
    >>> treatment = rng.integers(0, 2, n)
    >>> time = rng.exponential(scale=np.exp(-0.5 * treatment))
    >>> status = (rng.random(n) < 0.8).astype(int)
    >>> df = pd.DataFrame({"time": time, "status": status,
    ...                    "treatment": treatment})
    >>> res = sp.logrank_test(data=df, duration="time", event="status",
    ...                       group="treatment")
    >>> bool("p_value" in res and "test_statistic" in res)
    True
    >>> peto = sp.logrank_test(data=df, duration="time", event="status",
    ...                        group="treatment", rho=1)
    >>> peto["rho"]
    1.0
    >>> gehan = sp.logrank_test(data=df, duration="time", event="status",
    ...                         group="treatment", test="wilcoxon")
    >>> gehan["test"]
    'wilcoxon'

    References
    ----------
    mantel1959statistical
    """
    cols = [duration, event, group] + ([strata] if strata is not None else [])
    data = data.dropna(subset=cols)
    from ._validate import check_duration_event

    check_duration_event(data[duration], data[event], "logrank_test")
    try:
        rho = float(rho)
    except (TypeError, ValueError):
        rho = float("nan")
    if not np.isfinite(rho):
        raise MethodIncompatibility(
            "logrank_test: rho must be a finite number.",
            recovery_hint="Use rho=0 (log-rank) or rho=1 (Peto-Peto).",
        )
    from ._logrank_weights import check_test, event_time_weights

    test = check_test(test, rho)
    groups = data[group].unique()
    K = len(groups)
    if K < 2:
        raise ValueError("Need at least 2 groups for the log-rank test.")

    T_all = data[duration].values
    E_all = data[event].values.astype(float)
    g_all = (
        pd.Series(data[group].values)
        .map({g: k for k, g in enumerate(groups)})
        .to_numpy()
    )
    if strata is None:
        s_codes = np.zeros(len(data), dtype=np.int64)
    else:
        s_codes = pd.factorize(data[strata].values, sort=True)[0]

    obs_k = np.zeros(K)
    exp_k = np.zeros(K)
    obs_raw = np.zeros(K)
    exp_raw = np.zeros(K)
    var_mat = np.zeros((K - 1, K - 1))
    for sc in np.unique(s_codes):
        in_s = s_codes == sc
        T, E, g_idx = T_all[in_s], E_all[in_s], g_all[in_s]
        # Counts by (distinct time, group); the number at risk is everyone
        # not yet counted out, a running total down the time axis.
        times, t_idx = np.unique(T, return_inverse=True)
        n_t = len(times)
        flat = t_idx * K + g_idx
        count = np.bincount(flat, minlength=n_t * K).reshape(n_t, K).astype(float)
        dead = np.bincount(flat, weights=(E == 1), minlength=n_t * K).reshape(n_t, K)
        risk = count[::-1].cumsum(axis=0)[::-1]
        d_tot = dead.sum(axis=1)
        keep = d_tot > 0
        risk, dead, d_tot = risk[keep], dead[keep], d_tot[keep]
        n_tot = risk.sum(axis=1)
        wt = event_time_weights(test, rho, d_tot, n_tot)

        obs_k += (dead * wt[:, None]).sum(axis=0)
        exp_k += (risk * (wt * d_tot / n_tot)[:, None]).sum(axis=0)
        obs_raw += dead.sum(axis=0)
        exp_raw += (risk * (d_tot / n_tot)[:, None]).sum(axis=0)

        # Variance (hypergeometric); a risk set of one contributes nothing
        with np.errstate(divide="ignore", invalid="ignore"):
            factor = np.where(
                n_tot > 1, d_tot * (n_tot - d_tot) / (n_tot**2 * (n_tot - 1)), 0.0
            )
        factor = factor * wt**2
        r = risk[:, : K - 1]
        var_mat += (
            np.diag((r * (factor * n_tot)[:, None]).sum(axis=0))
            - (r * factor[:, None]).T @ r
        )

    # Test statistic
    O_E = (obs_k - exp_k)[: K - 1]
    try:
        chi2 = float(O_E @ np.linalg.solve(var_mat, O_E))
    except np.linalg.LinAlgError:
        chi2 = float(O_E @ _lstsq(var_mat, O_E, rcond=None)[0])

    df = K - 1
    p_value = float(stats.chi2.sf(chi2, df=df))
    # rho != 0 keeps the weighted counts survdiff prints; test= shows the
    # raw counts as sts test does (the weighted difference is kept apart)
    weighted_counts = test == "logrank"
    obs_shown = obs_k if weighted_counts else obs_raw
    exp_shown = exp_k if weighted_counts else exp_raw

    out = {
        "test_statistic": chi2,
        "p_value": p_value,
        "df": df,
        "n_groups": K,
        "observed_events": {str(g): float(obs_shown[k]) for k, g in enumerate(groups)},
        "expected_events": {str(g): float(exp_shown[k]) for k, g in enumerate(groups)},
        "weighted_o_minus_e": {
            str(g): float(obs_k[k] - exp_k[k]) for k, g in enumerate(groups)
        },
        "rho": rho,
        "test": test,
    }
    if strata is not None:
        out["n_strata"] = int(len(np.unique(s_codes)))
    return out


# ===================================================================
# Internal: Cox partial likelihood helpers
# ===================================================================


def _cox_neg_logpl_efron(
    beta: np.ndarray,
    X: np.ndarray,
    T: np.ndarray,
    E: np.ndarray,
    strata_arr: Optional[np.ndarray] = None,
    breslow: bool = False,
) -> float:
    """Negative log partial likelihood (Efron, or Breslow, for ties)."""
    return CoxKernel(X, T, E, strata_arr, breslow=breslow).neg_loglik(beta)


def _cox_score_hessian_efron(
    beta: np.ndarray,
    X: np.ndarray,
    T: np.ndarray,
    E: np.ndarray,
    strata_arr: Optional[np.ndarray] = None,
    breslow: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Score vector and Hessian of Cox log partial likelihood (Efron or
    Breslow ties)."""
    return CoxKernel(X, T, E, strata_arr, breslow=breslow).score_hessian(beta)


def _cox_score_individual(
    beta: np.ndarray,
    X: np.ndarray,
    T: np.ndarray,
    E: np.ndarray,
    strata_arr: Optional[np.ndarray] = None,
    breslow: bool = False,
) -> np.ndarray:
    """Per-observation score residuals, the ingredients of the sandwich.

    Counting-process decomposition of the partial-likelihood score: at an
    event time ``t`` with ``d`` tied deaths, risk set ``R`` and risk scores
    ``r_k = exp(x_k'b)``, the Efron likelihood has ``d`` terms, the
    ``l``-th with the deaths down-weighted by ``1 - l/d``::

        S0_l = sum_R r_k - (l/d) sum_D r_k,    xbar_l = S1_l / S0_l

    A subject at risk contributes ``- r_k w_kl (x_k - xbar_l) / S0_l`` to
    each term, with ``w_kl = 1 - l/d`` for a death at ``t`` and 1
    otherwise; a death adds ``(x_k - xbar_l) / d``. The residuals sum to
    the score, which is zero at the estimate, and are the rows whose
    outer products the robust variance of Lin and Wei [@lin1989robust]
    sums, as R ``survival::coxph(robust = TRUE)`` computes it. ``breslow``
    drops the down-weighting (one term, counted ``d`` times).

    Before 1.39 the Breslow residuals were used under either tie rule, so
    the robust and clustered standard errors of the default
    ``ties='efron'`` fit were off wherever event times were tied (2% on
    daily relapse data); with no ties the two coincide.
    """
    return CoxKernel(X, T, E, strata_arr, breslow=breslow).score_residuals(beta)


def _breslow_baseline_hazard(
    beta: np.ndarray,
    X: np.ndarray,
    T: np.ndarray,
    E: np.ndarray,
    strata_arr: Optional[np.ndarray] = None,
    _kernel: Optional[CoxKernel] = None,
) -> pd.DataFrame:
    """Baseline cumulative hazard under the tie rule of the kernel.

    Breslow increments for a Breslow fit, Efron increments for an Efron
    fit (R ``basehaz(centered = FALSE)``, Stata ``predict, basechazard``).
    A stratified fit has one curve per stratum: the table then carries a
    ``strata`` column and each stratum starts from its own ``time = 0``
    row.
    """
    kern = _kernel if _kernel is not None else CoxKernel(X, T, E, strata_arr)
    code, time, inc = kern.baseline_increments(beta)
    # cumulate within stratum: the running total less its value at the
    # start of the stratum
    total = np.cumsum(inc)
    first = np.ones(len(code), dtype=bool)
    first[1:] = code[1:] != code[:-1]
    offset = np.where(first, total - inc, 0.0)
    cumhaz = total - np.maximum.accumulate(offset)
    if strata_arr is None:
        return pd.DataFrame(
            {
                "time": np.concatenate([[0.0], time]),
                "baseline_cumhaz": np.concatenate([[0.0], cumhaz]),
                "baseline_survival": np.concatenate([[1.0], np.exp(-cumhaz)]),
            }
        )
    # the kernel factorises the strata in sorted order
    levels = pd.factorize(np.asarray(strata_arr), sort=True)[1]
    parts = []
    for c in np.unique(code):
        keep = code == c
        parts.append(
            pd.DataFrame(
                {
                    "strata": levels[int(c)],
                    "time": np.concatenate([[0.0], time[keep]]),
                    "baseline_cumhaz": np.concatenate([[0.0], cumhaz[keep]]),
                    "baseline_survival": np.concatenate([[1.0], np.exp(-cumhaz[keep])]),
                }
            )
        )
    return pd.concat(parts, ignore_index=True)


def _concordance_index(
    beta: np.ndarray,
    X: np.ndarray,
    T: np.ndarray,
    E: np.ndarray,
) -> float:
    """Harrell's C-statistic for Cox model."""
    return harrell_c(X @ beta, T, E)


def _ph_time_transform(
    transform: Any,
    T: np.ndarray,
    E: np.ndarray,
    at: np.ndarray,
    rank_events_only: bool = False,
    start: Optional[np.ndarray] = None,
) -> np.ndarray:
    """``g(t)`` of the proportional-hazards test, evaluated at ``at``.

    Case weights do not enter ``g`` (R ``cox.zph`` uses the unweighted
    Kaplan-Meier and ranks, checked on its outputs); ``start`` makes the
    Kaplan-Meier one of counting-process data."""
    at = np.asarray(at, dtype=float)
    if callable(transform):
        return np.asarray(transform(at), dtype=float)
    name = str(transform).lower()
    if name == "identity":
        return at
    if name == "log":
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.asarray(np.log(at), dtype=float)
    if name == "rank":
        # cox.zph ranks the time among all observations; estat phtest
        # among the failures.
        pool = T[E == 1] if rank_events_only else T
        ranks = stats.rankdata(pool)
        lookup = dict(zip(pool.tolist(), ranks.tolist()))
        return np.asarray([lookup[t] for t in at.tolist()], dtype=float)
    if name == "km":
        # 1 - S(t-): the Kaplan-Meier estimate of the pooled sample just
        # before each time.
        times, left = km_left_survival(T, E, start)
        return np.asarray(1.0 - left[np.searchsorted(times, at)], dtype=float)
    raise MethodIncompatibility(
        "ph_test: transform must be 'km', 'rank', 'identity', 'log' or a "
        f"callable, got {transform!r}",
        recovery_hint="Use transform='km' (the default of cox.zph).",
    )


def _schoenfeld_residuals(
    beta: np.ndarray,
    X: np.ndarray,
    T: np.ndarray,
    E: np.ndarray,
    strata_arr: Optional[np.ndarray] = None,
    _kernel: Optional[CoxKernel] = None,
) -> np.ndarray:
    """Schoenfeld residuals for PH test."""
    p = X.shape[1]
    kern = _kernel if _kernel is not None else CoxKernel(X, T, E, strata_arr)
    rs = kern.rs
    if not rs.dead.any():
        return np.empty((0, p))
    expected = kern.breslow_expected_x(beta)
    # stratum, ascending time, data order among deaths tied on a time
    rows = np.flatnonzero(rs.dead)
    rows = rows[np.lexsort((rs.order[rows], rs.T[rows], rs.codes[rows]))]
    return np.asarray(kern.X_raw[rows] - expected[rs.group[rows]])


# ===================================================================
# cox()
# ===================================================================


@records_call("cox")
@accepts_aliases(vce="robust")
def cox(
    formula: Optional[str] = None,
    data: pd.DataFrame = None,
    duration: Optional[str] = None,
    event: Optional[str] = None,
    x: Optional[List[str]] = None,
    ties: str = "efron",
    strata: Optional[str] = None,
    robust: str = "nonrobust",
    cluster: Optional[str] = None,
    hazard_ratio: bool = True,
    alpha: float = 0.05,
    weights: Optional[str] = None,
    start: Optional[str] = None,
    ssc: Optional[str] = None,
    weights_as: Optional[str] = None,
    design: Optional[Any] = None,
    tvc: Optional[Union[str, List[str]]] = None,
    texp: Optional[Any] = None,
    crit_dist: Optional[str] = None,
) -> CoxResult:
    """
    Cox Proportional Hazards model via partial likelihood.

    Parameters
    ----------
    formula : str, optional
        Formula of the form ``'duration ~ x1 + x2'``.  If given,
        ``duration`` is inferred from the LHS.  The left-hand side can
        also name the event, ``'duration + event ~ x1 + x2'`` (as in
        :func:`sp.aft` and :func:`sp.cox_frailty`) or R's
        ``'Surv(duration, event) ~ x1 + x2'``, and the entry time,
        ``'Surv(start, stop, event) ~ x1 + x2'``.
    data : pd.DataFrame
        Input data.
    duration : str, optional
        Column name for follow-up time (overrides formula LHS).
    event : str
        Column name for event indicator (1 = event, 0 = censored).
    x : list of str, optional
        Covariate column names (overrides formula RHS).
    ties : str, default ``'efron'``
        Tie-handling method: ``'efron'``, ``'breslow'``, ``'exact'`` or
        ``'exactm'``. Efron is the default of R ``coxph``, Breslow that of
        Stata ``stcox``.
        ``'exact'`` maximises the exact partial likelihood, the
        conditional probability that the subjects who failed at a tied
        time are the ones that failed (R ``coxph(ties = "exact")``, Stata
        ``stcox, exactp``). It is the rule to use when time is recorded
        coarsely and many failures share a time; Efron and Breslow
        approximate it and all three coincide without ties. It accepts
        ``strata=`` and ``start=`` and is refused with ``weights=``,
        ``robust=``, ``cluster=``, ``design=`` and ``tvc=``; ``ph_test()`` is not
        available after it, and the baseline hazard uses Breslow
        increments at the exact estimates (R ``basehaz``).
        ``'exactm'`` is the exact marginal likelihood (Stata ``stcox,
        exactm``, SAS ``TIES=EXACT``; R ``coxph`` has none): time is
        continuous and the order of the tied failures is unknown, so the
        probabilities of all their orders are added. Efron approximates
        this one more closely. The restrictions are those of ``'exact'``.
    strata : str, optional
        Column name for stratification variable.
    robust : str, default ``'nonrobust'``
        ``'hc0'`` (or ``'robust'`` / ``True``) for the sandwich SE of R
        ``coxph(robust = TRUE)``; with ``ssc='stata'`` it carries Stata's
        ``N/(N-1)``. Other values raise (``'cluster'`` only together with
        ``cluster=``).
    cluster : str, optional
        Column name for cluster-robust SE.
    hazard_ratio : bool, default True
        If True, report hazard ratios in the summary alongside coefficients.
    alpha : float, default 0.05
        Significance level for confidence intervals.
    weights : str, optional
        Column of non-negative case weights (inverse-probability-of-
        treatment weights, survey weights, frequency counts). Weighted
        partial likelihood as in R ``coxph(weights=)``: risk sets sum
        ``w_k exp(x_k'b)`` and each Efron term of an event time carries the
        mean weight of its deaths. The model-based variance reads the
        weights as frequencies; for sampling / IPT weights pass
        ``weights_as='sampling'`` (or ``robust='hc0'`` / ``cluster=``),
        which is what R reports by default for non-integer weights and
        Stata ``stcox [pw=]`` always does.
    start : str, optional
        Column with the start of each row's interval: counting-process data
        ``(start, duration]`` as in R ``Surv(start, stop, event)`` and Stata
        ``stset stop, time0(start)`` / ``enter()``. A row is at risk at
        ``t`` iff ``start < t <= duration``, which covers delayed entry
        (left truncation) and time-varying covariates split into intervals.
        With several rows per subject pass ``cluster=<subject id>`` for the
        robust variance by subject (``coxph(cluster=id)``; Stata clusters on
        the ``stset`` id automatically).
    ssc : {'r', 'stata'}, optional
        Small-sample factor of the robust and clustered variances. ``'r'``
        applies none, as R ``coxph(robust=TRUE)`` / ``coxph(cluster=)``.
        ``'stata'`` multiplies the robust variance by ``N/(N-1)`` and the
        clustered one by ``G/(G-1)``, as Stata ``stcox, vce(robust)`` /
        ``vce(cluster)`` (``N`` counts observations, not weights). Not
        given: the robust variance has no factor and the clustered one
        ``G/(G-1)`` (the behaviour before this option existed). The
        model-based variance and the coefficients are unaffected.
    weights_as : {'frequency', 'sampling'}, optional
        How to read ``weights=``. ``'frequency'`` keeps the model-based
        variance; ``'sampling'`` (Stata ``[pw=]``) asks for the robust one
        when neither ``robust=`` nor ``cluster=`` chose a variance. With
        ``robust='hc0'``, whole-number weights declared ``'frequency'`` are
        Stata's ``[fw=]``: ``w`` copies of the row, each its own unit (the
        variance of the duplicated data). Undeclared or ``'sampling'``, the
        row is the unit, as in R ``coxph(weights=, robust=TRUE)``.
        Through 1.61.0 the declaration was ignored here.
    design : SurveyDesign, optional
        A complex survey design from :func:`sp.svydesign` declared on
        ``data`` (same rows). The partial likelihood is weighted by the
        design weights and the covariance is ``I^-1 M I^-1`` with ``M`` the
        survey linearisation covariance of the weighted score residuals
        over strata, PSUs and the finite population correction -- R
        ``survey::svycoxph`` (Binder 1992). Inference uses t with the
        design degrees of freedom. With counting-process rows (``start=``)
        the subject's rows must lie in one PSU. Not with ``weights=``,
        ``cluster=``, ``robust=`` or ``ssc=``.
        A replicate-weight design (:func:`sp.svrepdesign`) is accepted
        too: the estimator is refitted with every replicate's weights
        and the replicate variance replaces the linearisation (R
        ``svrepdesign`` / Stata ``svy brr`` / ``svy jackknife``).
    tvc : str or list of str, optional
        Covariates whose log hazard ratio varies with time, as Stata
        ``stcox, tvc(varlist)``: each adds the regressor ``z * g(t)``,
        reported as ``tvc:z`` (Stata's ``tvc`` equation; the other
        coefficients keep their names). A ``tvc`` variable need not be among
        ``x``. Estimated exactly by splitting every row at the failure times
        of its stratum and fitting the counting-process likelihood, as
        ``stcox`` and R ``coxph(tt=)`` do; the robust variance treats each
        input row as the unit. ``ph_test()`` is refused on such fits.
    texp : str or callable, optional
        The function ``g`` of analysis time multiplying the ``tvc``
        covariates, Stata ``texp()``; default ``'_t'``. A string is a Stata
        expression in ``_t`` (``'ln(_t)'``, ``'_t^2'``, ``'_t > 5'``,
        ``'min(_t, 10)'``); a callable maps an array of times to an array.
        It must be finite at every failure time.
    crit_dist : {'t', 'normal'}, optional
        Reference distribution of the p-values and limits with ``design=``;
        the standard errors are the same. ``'t'`` (default) is t with the
        design degrees of freedom, as Stata ``svy: stcox`` prints;
        ``'normal'`` is R ``svycoxph``. Without a design the distribution is
        the normal in both programs and the argument is refused, as it is
        with replicate weights.

    Returns
    -------
    CoxResult
        Result object extending ``EconometricResults`` with
        ``.concordance``, ``.baseline_hazard()``, ``.ph_test()``, ``.plot()``.

    Notes
    -----
    With ``start=`` or ``weights=`` the concordance is computed over the
    risk sets of the fit (pairs in which one row fails while the other is
    at risk, weighted by the product of their weights), as R
    ``concordance()`` does for counting-process and weighted fits; Harrell's
    pairwise C of right-censored data is the special case without either.

    .. versionchanged:: 1.62.0
        The Newton steps stop by the same rule whatever the units of the
        covariates; coefficients below about 1e-5 were stopped
        early.

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np, pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> n = 150
    >>> age = rng.normal(50, 10, n)
    >>> treatment = rng.integers(0, 2, n).astype(float)
    >>> time = rng.exponential(
    ...     scale=np.exp(-0.03 * (age - 50) - 0.5 * treatment))
    >>> status = (rng.random(n) < 0.8).astype(int)
    >>> df = pd.DataFrame({"time": time, "status": status,
    ...                    "age": age, "treatment": treatment})
    >>> res = sp.cox(formula="time ~ age + treatment", data=df,
    ...              event="status")
    >>> bool(list(res.params.index) == ["age", "treatment"])
    True
    >>> bool(isinstance(res.summary(), str))
    True
    """
    if texp is not None and tvc is None:
        raise MethodIncompatibility(
            "sp.cox: texp= requires tvc= (Stata: texp() only with tvc()).",
            recovery_hint="Pass tvc=<covariates> together with texp=, or drop texp=.",
        )
    if tvc is not None and design is not None:
        raise MethodIncompatibility(
            "sp.cox: tvc= cannot be combined with design=.",
            recovery_hint="Fit the time-varying coefficients with weights=<design "
            "weight> and cluster=<PSU> instead, or split the data with start= and "
            "build the z*g(t) column yourself.",
        )
    if crit_dist is not None:
        from ..core._reference_dist import pick_crit_dist

        crit_dist = pick_crit_dist(
            crit_dist,
            function="sp.cox",
            default="t",
            t_rule="the design degrees of freedom",
        )
        if design is None or getattr(design, "is_replicate_design", False):
            raise MethodIncompatibility(
                "sp.cox: crit_dist= goes with a linearised survey design.",
                recovery_hint="Drop crit_dist=: without a design the p-values "
                "are normal in Stata stcox and R coxph alike.",
                diagnostics={"crit_dist": crit_dist, "design": repr(design)},
            )
    if design is not None and getattr(design, "is_replicate_design", False):
        _args = dict(locals())
        from ..survey._replicate_refit import replicate_refit

        return replicate_refit(cox, _args, design, function="sp.cox")
    svy: Any = None
    if design is not None:
        from ..survey._regression_design import refuse_design_options
        from ..survey.linearization import check_design

        refuse_design_options("cox", robust=robust, ssc=ssc, weights_as=weights_as)
        svy = check_design(
            design, data, function="cox", weights=weights, cluster=cluster
        )
        data = data.assign(__svy_row__=np.arange(len(data)), __svy_weight__=svy.weights)
        weights = "__svy_weight__"
        weights_as = "sampling"

    # ---- Parse inputs -------------------------------------------------
    if formula is not None:
        formula, _ev, _st = _survival_lhs(formula, "cox")
        event = _agree(event, _ev, "event", "cox")
        start = _agree(start, _st, "start", "cox")
        dur_name, x_names = _parse_formula(formula)
        from ..core.utils import label_columns

        # a text / category covariate is a factor (C(name)); it used to be
        # cast to float and fitted as one number
        if x is None and (
            any(name not in data for name in x_names) or label_columns(data, x_names)
        ):
            # C(site), a*b, I(x^2): built as columns, the way sp.regress
            # and sp.qreg read the same right-hand side
            from ..core.utils import formula_to_columns

            data, dur_name, x_names = formula_to_columns(formula, data)
        if duration is None:
            duration = dur_name
        if x is None:
            x = x_names
    if duration is None or event is None or x is None:
        raise MethodIncompatibility(
            "cox: the duration, the event indicator and the covariates are "
            "all needed.",
            recovery_hint="Pass formula='time ~ x1 + x2' with event='status', "
            "or name the event in the formula ('time + status ~ x1 + x2', "
            "'Surv(time, status) ~ x1 + x2'), or pass duration=, event= and "
            "x=.",
        )

    from ..core.utils import refuse_label_columns

    refuse_label_columns(data, list(x), function="cox")
    cols_needed = [duration, event] + x
    if strata is not None:
        cols_needed.append(strata)
    if cluster is not None:
        cols_needed.append(cluster)
    if weights is not None:
        cols_needed.append(weights)
    if start is not None:
        cols_needed.append(start)
    tvc_cols: Optional[List[str]] = None
    if tvc is not None:
        from ._cox_tvc import resolve_tvc

        tvc_cols = resolve_tvc(tvc, data)
        cols_needed += [c for c in tvc_cols if c not in cols_needed]
    from ._validate import check_duration_event, warn_missing_weights

    warn_missing_weights(data, weights, "sp.cox")
    data = data.dropna(subset=cols_needed).copy()
    check_duration_event(data[duration], data[event], "sp.cox")

    from ..core._agent_summary import resolve_weights_as
    from ._cox_inputs import check_cox_inputs, convention_notes, resolve_cox_ssc

    weights_as = resolve_weights_as(
        weights_as,
        has_weights=weights is not None,
        native="frequency",
        entry="sp.cox",
    )
    ssc = resolve_cox_ssc(ssc)
    if robust is True:
        robust = "hc0"  # R coxph(robust = TRUE)
    elif robust is False:
        robust = "nonrobust"
    if robust is not None and not (
        str(robust).lower() in ("nonrobust", "hc0", "robust")
        or (str(robust).lower() == "cluster" and cluster is not None)
    ):
        # Until 1.40.2 any other value ('hc1', 'HC3', 'cluster' without
        # cluster=) silently gave the model-based variance.
        raise MethodIncompatibility(
            f"sp.cox: robust={robust!r} is not available.",
            recovery_hint=(
                "Use robust='hc0' (R coxph(robust=TRUE)); add ssc='stata' for "
                "Stata's stcox, vce(robust) (the HC1-type N/(N-1)); pass "
                "cluster=<column> for the clustered variance."
            ),
            diagnostics={"robust": robust},
        )
    if weights_as == "sampling" and cluster is None and robust in ("nonrobust", None):
        robust = "hc0"

    T = data[duration].values.astype(float)
    E = data[event].values.astype(float)
    X = data[x].values.astype(float)
    n, p = X.shape
    w_arr = data[weights].values.astype(float) if weights is not None else None
    start_arr = data[start].values.astype(float) if start is not None else None
    w_arr, keep = check_cox_inputs(
        T,
        E,
        w_arr,
        start_arr,
        robust=robust,
        cluster=cluster,
        weights_as=weights_as,
    )
    if keep is not None:
        # zero weights carry no information: drop them (coxph does too)
        warnings.warn(
            f"sp.cox: dropped {int(np.sum(~keep))} row(s) with zero weight "
            f"({weights!r}); the sample size does not count them.",
            AssumptionWarning,
            stacklevel=3,
        )
        data = data.iloc[np.flatnonzero(keep)]
        T, E, X = T[keep], E[keep], X[keep]
        w_arr = w_arr[keep]
        if start_arr is not None:
            start_arr = start_arr[keep]
        n = len(T)

    strata_arr = data[strata].values if strata else None
    cluster_arr = data[cluster].values if cluster else None

    n_input = n
    tvc_origin: Optional[np.ndarray] = None
    texp_label: Optional[str] = None
    if tvc_cols is not None:
        from ._cox_tvc import resolve_texp, split_at_failures, tvc_labels

        g_fun, texp_label = resolve_texp(texp)
        split = split_at_failures(T, E, start_arr, strata_arr, g_fun, texp_label)
        tvc_origin = split.origin
        Z = data[tvc_cols].values.astype(float)[tvc_origin] * split.g[:, None]
        X = np.column_stack([X[tvc_origin], Z])
        x = list(x) + tvc_labels(tvc_cols)
        T, E, start_arr = split.stop, split.event, split.start
        if w_arr is not None:
            w_arr = w_arr[tvc_origin]
        if strata_arr is not None:
            strata_arr = strata_arr[tvc_origin]
        if cluster_arr is not None:
            cluster_arr = cluster_arr[tvc_origin]
        n, p = X.shape

    # ---- Optimization (Newton-Raphson) --------------------------------
    beta0 = np.zeros(p)

    if ties not in ("efron", "breslow", "exact", "exactm"):
        raise ValueError(
            "ties must be 'efron', 'breslow', 'exact' or 'exactm', " f"got {ties!r}"
        )

    # After an exact fit the per-subject quantities use Breslow increments
    # (R basehaz does the same).
    breslow = ties in ("breslow", "exact", "exactm")

    # The risk sets are sorted once and shared by every evaluation below.
    kern = CoxKernel(
        X, T, E, strata_arr, breslow=breslow, weights=w_arr, start=start_arr
    )
    # ``fit_kern`` is the likelihood that is maximised. With ties='exact'
    # or 'exactm' it is that exact likelihood; ``kern`` (Breslow increments) then
    # only serves the quantities that are defined per subject at the
    # estimate (baseline hazard, Schoenfeld residuals).
    fit_kern: Any = kern
    if ties in ("exact", "exactm"):
        from ._cox_exact import ExactCoxKernel, MarginalCoxKernel, check_exact_options

        check_exact_options(
            weights=weights,
            robust=robust,
            cluster=cluster,
            design=design,
            tvc=tvc_cols,
            ties=ties,
        )
        exact_kernel = ExactCoxKernel if ties == "exact" else MarginalCoxKernel
        fit_kern = exact_kernel(X, T, E, strata_arr, start=start_arr)
    neg_logpl = fit_kern.neg_loglik

    # Newton-Raphson with fallback to L-BFGS-B
    beta = beta0.copy()
    converged = False
    # The step rules below are absolute, so they are applied to the step of a
    # covariate with a spread of order one (exact powers of two; 1 for
    # ordinary data).
    units = column_scales(X, centred=True)
    for iteration in range(50):
        score, hessian = fit_kern.score_hessian(beta)
        score = score / units
        neg_H = -hessian / np.outer(units, units)
        # Check if Hessian is positive definite
        try:
            eigvals = np.linalg.eigvalsh(neg_H)
            if np.min(eigvals) > 1e-10:
                step = np.linalg.solve(neg_H, score)
            else:
                # Regularize
                reg = max(0, -np.min(eigvals) + 1e-6) * np.eye(p)
                step = np.linalg.solve(neg_H + reg, score)
        except np.linalg.LinAlgError:
            step = _lstsq(neg_H, score, rcond=None)[0]

        # Converged when the Newton step itself is below 1e-9; that step is
        # not taken, which is where R coxph stops too (the R parity of the
        # weighted / counting-process fits is to ~1e-15 on this rule).
        if np.max(np.abs(step)) < 1e-9:
            converged = True
            break

        # Step-halving line search. A larger step may still leave the
        # likelihood flat to rounding: near the optimum a Newton step of
        # 1e-7 changes it by ~1e-12. Requiring a decrease of 1e-10 used to
        # exhaust the search on such a step, and the 2^-20-damped step then
        # passed the convergence test, so the fit stopped one Newton step
        # short (up to ~1e-6 on the coefficients, depending on where the
        # iterates fell).
        step = step / units
        step_size = 1.0
        current_nll = neg_logpl(beta)
        slack = 1e-12 * max(1.0, abs(current_nll))
        for _ in range(20):
            candidate = beta + step_size * step
            if neg_logpl(candidate) <= current_nll + slack:
                break
            step_size *= 0.5
        beta = beta + step_size * step

    if not converged:
        # Fallback to scipy optimizer
        result = optimize.minimize(
            lambda b: neg_logpl(b / units), beta * units, method="L-BFGS-B"
        )
        beta = result.x / units

    # Monotone partial likelihood: a covariate that separates the failures
    # (the Cox analogue of separation in logit) sends its coefficient to
    # +/- infinity while the likelihood flattens. Newton then either fails
    # to converge or "converges" through the regularised step once the
    # information has vanished. Until 1.40.2 both were silent; R coxph
    # warns "coefficient may be infinite". The check compares each
    # coefficient's information at the estimate with its information at
    # zero (scale-free); a collapse by eight orders of magnitude is not
    # reached by an interior maximum.
    convergence_note: Optional[str] = None
    _, _hess_hat = fit_kern.score_hessian(beta)
    _score_zero, _hess_zero = fit_kern.score_hessian(np.zeros(p))
    _info_hat = -np.diag(_hess_hat)
    _info_zero = -np.diag(_hess_zero)
    runaway = [
        x[j]
        for j in range(p)
        if _info_zero[j] > 0 and _info_hat[j] < 1e-8 * _info_zero[j]
    ]
    if runaway or not converged:
        convergence_note = (
            (
                f"the partial likelihood is monotone in {runaway}: the "
                "coefficient may be infinite (a covariate separates the "
                "failures). Estimates and standard errors are not "
                "meaningful for it."
            )
            if runaway
            else (
                "Newton-Raphson did not converge in 50 iterations; the "
                "estimates come from an L-BFGS-B fallback."
            )
        )

        from ..exceptions import ConvergenceWarning

        warnings.warn("sp.cox: " + convergence_note, ConvergenceWarning, stacklevel=2)

    # ---- Variance estimation ------------------------------------------
    hessian = _hess_hat
    neg_H = -hessian
    try:
        info_inv = np.linalg.inv(neg_H)
    except np.linalg.LinAlgError:
        info_inv = _pinv(neg_H)

    svy_df: Optional[float] = None
    n_robust: Optional[float] = None
    if svy is not None:
        from ..survey.linearization import design_df, design_vcov

        assert w_arr is not None
        svy_rows = data["__svy_row__"].to_numpy()
        score_i = kern.score_residuals(beta) * w_arr[:, None]
        var_beta = info_inv @ design_vcov(score_i, svy, svy_rows) @ info_inv
        svy_df = design_df(svy, svy_rows)
    elif cluster is not None or str(robust).lower() in ("hc0", "robust"):
        from ._cox_inputs import cox_robust_vcov

        score_i = kern.score_residuals(beta)
        if w_arr is not None:
            if (
                weights_as == "frequency"
                and cluster_arr is None
                and np.all(w_arr == np.round(w_arr))
            ):
                # declared [fw=]: w copies of the row, each its own unit, so
                # the meat is sum w s s' and N is the sum of the weights
                score_i = score_i * np.sqrt(w_arr)[:, None]
                if tvc_origin is None:
                    n_robust = float(w_arr.sum())
                else:  # one weight per input row, not per episode
                    n_robust = float(pd.Series(w_arr).groupby(tvc_origin).first().sum())
            else:
                score_i = score_i * w_arr[:, None]
        if tvc_origin is not None and cluster_arr is None:
            # the unit of the robust variance is the input row, not the
            # episode: sum each row's pieces (N in N/(N-1) counts rows)
            by_row = np.zeros((n_input, score_i.shape[1]))
            np.add.at(by_row, tvc_origin, score_i)
            score_i = by_row
        var_beta = cox_robust_vcov(info_inv, score_i, cluster_arr, ssc, n_robust)
    else:
        var_beta = info_inv

    se = np.sqrt(np.diag(var_beta))

    # ---- Derived quantities -------------------------------------------
    loglik = -neg_logpl(beta)
    loglik0 = -neg_logpl(np.zeros(p))
    bh_df = _breslow_baseline_hazard(beta, X, T, E, strata_arr, _kernel=kern)
    if w_arr is None and start_arr is None and strata_arr is None:
        c_index = _concordance_index(beta, X, T, E)
    else:
        from ._cox_inputs import risk_set_concordance

        c_index = risk_set_concordance(X @ beta, T, E, start_arr, w_arr, strata_arr)
    schoenfeld = _schoenfeld_residuals(beta, X, T, E, strata_arr, _kernel=kern)

    # Hazard ratios
    hr = np.exp(beta)
    z_crit = stats.norm.ppf(1 - alpha / 2)
    if svy_df is not None and crit_dist != "normal":
        z_crit = stats.t.ppf(1 - alpha / 2, svy_df)
    hr_ci = np.column_stack([np.exp(beta - z_crit * se), np.exp(beta + z_crit * se)])

    # ---- Build result -------------------------------------------------
    params_s = pd.Series(beta, index=x, name="coef")
    se_s = pd.Series(se, index=x, name="se")

    model_info: Dict[str, Any] = {
        "model_type": "Cox Proportional Hazards",
        "method": f"Partial likelihood ({ties})",
        "ties": ties,
        "hazard_ratio": bool(hazard_ratio),
        "robust": robust if cluster is None else f"cluster({cluster})",
    }
    if strata:
        model_info["strata"] = strata
    conventions = convention_notes(T, E, strata_arr, ties, robust, cluster, ssc)
    if conventions and svy is None:
        model_info["convention_notes"] = conventions
    if weights is not None:
        model_info["weights"] = weights
        model_info["weights_as"] = weights_as or "frequency"
        model_info["weights_declared"] = weights_as is not None
        if n_robust is not None:
            model_info["weights_unit"] = "copy"
    if start is not None:
        model_info["start"] = start
    if ssc is not None:
        model_info["ssc"] = ssc
    if tvc_cols is not None:
        model_info["tvc"] = list(tvc_cols)
        model_info["texp"] = texp_label
    if svy is not None:
        from ..survey.linearization import design_info

        assert svy_df is not None
        model_info["robust"] = "survey"
        model_info["weights"] = None
        model_info["weights_as"] = None
        model_info["vcov_type"] = "Survey linearisation (R svycoxph)"
        model_info["survey_design"] = design_info(svy, svy_df)

    data_info = {
        "nobs": n_input,
        "n_events": int(E.sum()),
        "dependent_var": duration,
        "event_var": event,
        "df_resid": np.inf,  # use normal distribution for Cox
        "n_clusters": (
            int(pd.Series(cluster_arr).nunique()) if cluster is not None else None
        ),
    }
    if svy_df is not None and crit_dist != "normal":
        data_info["df_inference"] = svy_df
    if tvc_origin is not None:
        data_info["n_episodes"] = n

    # The other two tests of beta = 0 that survival::coxph prints. The Wald
    # statistic uses the reported covariance (robust when one was asked
    # for); the score statistic is evaluated at zero and, without
    # covariates beyond a group indicator, is the log-rank test.
    # With fewer clusters than covariates coxph keeps the full df for a
    # reduced statistic; stcox counts the coefficients it can test.
    wald, wald_df, _ = wald_or_drop(beta, var_beta, "sp.cox: the Wald test")
    score0, hess0 = _score_zero, _hess_zero
    try:
        score_stat = float(score0 @ np.linalg.solve(-hess0, score0))
    except np.linalg.LinAlgError:
        score_stat = float("nan")

    diagnostics = {
        "Log-likelihood": loglik,
        "Log-likelihood (null)": loglik0,
        "LR chi2": 2 * (loglik - loglik0),
        "LR chi2 p-value": stats.chi2.sf(2 * (loglik - loglik0), df=p),
        "Wald chi2": wald,
        "Wald chi2 p-value": float(stats.chi2.sf(wald, df=wald_df)),
        "Score chi2": score_stat,
        "Score chi2 p-value": float(stats.chi2.sf(score_stat, df=p)),
        "Concordance (C)": c_index,
        "AIC": -2 * loglik + 2 * p,
        "BIC": -2 * loglik + np.log(E.sum()) * p,
    }
    if w_arr is not None:
        # the model-based Wald / score / LR tests assume frequency weights
        diagnostics["Sum of weights"] = float(w_arr.sum())
    if convergence_note is not None:
        diagnostics["Converged"] = False
        model_info["convergence_warning"] = convergence_note

    model_info["alpha"] = alpha
    _result = CoxResult(
        params=params_s,
        std_errors=se_s,
        model_info=model_info,
        data_info=data_info,
        diagnostics=diagnostics,
        _X=X,
        _durations=T,
        _events=E,
        _baseline_hazard_df=bh_df,
        _concordance=c_index,
        _schoenfeld_resid=schoenfeld,
        _strata=strata_arr,
        _hazard_ratios=hr,
        _hr_ci=hr_ci,
    )
    _result._weights = w_arr
    _result._start = start_arr
    # the reported covariance and whether it is a sandwich: ph_test's
    # 'approx' method scales the Schoenfeld residuals by it (estat phtest)
    _result._var_beta = np.asarray(var_beta, dtype=float)  # type: ignore[attr-defined]
    _result._var_is_sandwich = var_beta is not info_inv  # type: ignore[attr-defined]
    # Store the global proportional-hazards test (from the Schoenfeld residuals
    # computed above) so result.violations() can flag a PH violation without
    # recomputing it — best-effort: strata models don't expose the residuals.
    try:
        _ph = _result.ph_test()
        _ph = _ph[_ph["variable"] != "GLOBAL"].reset_index(drop=True)
        _imin = int(np.asarray(_ph["p_value"].values).argmin())
        _result.model_info["ph_test"] = {
            "min_pvalue": float(_ph["p_value"].iloc[_imin]),
            "worst_variable": str(_ph["variable"].iloc[_imin]),
        }
    except (RuntimeError, ValueError, KeyError, IndexError):
        pass
    try:
        from ..output._lineage import attach_provenance as _attach_prov

        _attach_prov(
            _result,
            function="sp.survival.cox",
            params={
                "formula": formula,
                "duration": duration,
                "event": event,
                "x": list(x) if x else None,
                "ties": ties,
                "strata": strata,
                "robust": robust,
                "cluster": cluster,
                "hazard_ratio": hazard_ratio,
                "alpha": alpha,
                "weights": weights,
                "start": start,
                "ssc": ssc,
                "weights_as": weights_as,
                "design": None if design is None else repr(design),
                "tvc": tvc_cols,
                "texp": texp_label,
                "crit_dist": crit_dist,
            },
            data=data,
            overwrite=False,
        )
    except Exception:  # pragma: no cover
        pass
    return _result


# ===================================================================
# Parametric survival / AFT: survreg()
# ===================================================================


def _weibull_loglik(
    params: np.ndarray,
    X: np.ndarray,
    T: np.ndarray,
    E: np.ndarray,
) -> float:
    """Log-likelihood for Weibull AFT: T ~ Weibull(lambda=exp(-Xb/sigma), k=1/sigma)."""
    p = X.shape[1]
    beta = params[:p]
    log_sigma = params[p]
    sigma = np.exp(log_sigma)

    mu = X @ beta
    z = (np.log(T + 1e-15) - mu) / sigma

    # log f(t) = -log(sigma) - log(t) + z - exp(z)  [standard extreme value]
    # log S(t) = -exp(z)
    ll = E * (-log_sigma - np.log(T + 1e-15) + z - np.exp(z)) + (1 - E) * (-np.exp(z))
    return float(-ll.sum())


def _lognormal_loglik(
    params: np.ndarray,
    X: np.ndarray,
    T: np.ndarray,
    E: np.ndarray,
) -> float:
    """Log-likelihood for log-normal AFT."""
    p = X.shape[1]
    beta = params[:p]
    log_sigma = params[p]
    sigma = np.exp(log_sigma)

    mu = X @ beta
    z = (np.log(T + 1e-15) - mu) / sigma

    ll = E * (stats.norm.logpdf(z) - log_sigma - np.log(T + 1e-15)) + (
        1 - E
    ) * stats.norm.logsf(z)
    return float(-ll.sum())


def _loglogistic_loglik(
    params: np.ndarray,
    X: np.ndarray,
    T: np.ndarray,
    E: np.ndarray,
) -> float:
    """Log-likelihood for log-logistic AFT."""
    p = X.shape[1]
    beta = params[:p]
    log_sigma = params[p]
    sigma = np.exp(log_sigma)

    mu = X @ beta
    z = (np.log(T + 1e-15) - mu) / sigma

    # f(t) = [exp(z) / (sigma * t * (1+exp(z))^2)]
    # S(t) = 1 / (1+exp(z))
    ll = E * (z - log_sigma - np.log(T + 1e-15) - 2 * np.log(1 + np.exp(z))) + (
        1 - E
    ) * (-np.log(1 + np.exp(z)))
    return float(-ll.sum())


def _softplus(z: np.ndarray) -> np.ndarray:
    """``log(1 + exp(z))`` without overflow; complex-step safe."""
    pos = np.real(z) > 0
    return np.asarray(np.where(pos, z, 0.0) + np.log1p(np.exp(np.where(pos, -z, z))))


def _aft_log_density_survivor(z: np.ndarray, family: str) -> Tuple[Any, Any]:
    """Log density and log survivor function of the standardised log time.

    ``z = (log t - x'b) / sigma``. The density is that of ``z``; the caller
    subtracts ``log(sigma) + log(t)`` to get the density of ``t``.
    """
    from scipy import special

    if family == "weibull":  # standard extreme value
        return z - np.exp(z), -np.exp(z)
    if family == "lognormal":
        return -0.5 * np.log(2.0 * np.pi) - 0.5 * z * z, special.log_ndtr(-z)
    sp_z = _softplus(z)  # log-logistic
    return z - 2.0 * sp_z, -sp_z


def _information_defect(H: np.ndarray, scales: np.ndarray) -> List[int]:
    """Parameters on which the observed information ``-H`` is not positive
    definite, or so nearly singular that the point is no maximum.

    ``-H`` is first put in the units of one standard deviation of each
    regressor (``scales``; 1 for the constant and the ancillary
    parameters), so the test does not depend on how the covariates are
    measured. An eigenvalue at or below ``1e-10`` of the largest marks a
    direction in which the likelihood is flat or curves upwards: a saddle,
    or a coefficient that has run off along a ridge (the log-logistic with
    delayed entry from a poor start, where ``sick`` ran to -4.5 and the
    curvature in it was ~1e-12 of the others). The parameters with a large
    loading on such a direction are returned; an empty list means the
    point is a proper maximum.
    """
    A = -np.asarray(H, dtype=float)
    k = A.shape[0]
    if k == 0:
        return []
    if not np.all(np.isfinite(A)):
        return list(range(k))
    A = 0.5 * (A + A.T) / np.outer(scales, scales)
    try:
        w, V = np.linalg.eigh(A)
    except np.linalg.LinAlgError:
        return list(range(k))
    top = float(np.max(np.abs(w)))
    weak = w <= 1e-10 * top
    if top <= 0 or not weak.any():
        return [] if top > 0 else list(range(k))
    load = np.max(np.abs(V[:, weak]), axis=1)
    flagged = [j for j in range(k) if load[j] >= 0.3]
    return flagged or [int(np.argmax(load))]


def _gaussian_frailty(
    data: pd.DataFrame,
    duration: str,
    event: str,
    x: List[str],
    shared: Optional[str],
    start: Optional[str],
    dist: str,
    metric: Optional[str],
    alpha: float,
    vce: str,
    cluster: Optional[str],
    ancillary: bool,
) -> EconometricResults:
    """``survreg(frailty='lognormal', shared=)``: the mestreg model."""
    from ..exceptions import MethodIncompatibility
    from ._mestreg import mestreg

    if shared is None or ancillary or vce == "opg":
        raise MethodIncompatibility(
            "survreg(frailty='lognormal'): a normal random effect is not "
            "available without shared= (the groups), with ancillary "
            "covariates or with vce='opg'.",
            recovery_hint="Name the group column in shared=, or use "
            "frailty='gamma' for one frailty per row.",
            alternative_functions=["sp.mestreg"],
        )
    if metric is None:  # the default of survreg, not of mestreg
        metric = "ph" if str(dist).lower() == "gompertz" else "aft"
    return mestreg(
        data=data,
        duration=duration,
        event=event,
        x=x,
        group=shared,
        start=start,
        dist=dist,
        metric=metric,
        vce=vce,
        cluster=cluster,
        alpha=alpha,
    )


@records_call("survreg")
@accepts_aliases(vce="robust")
def survreg(
    formula: Optional[str] = None,
    data: pd.DataFrame = None,
    duration: Optional[str] = None,
    event: Optional[str] = None,
    x: Optional[List[str]] = None,
    dist: str = "weibull",
    robust: str = "nonrobust",
    cluster: Optional[str] = None,
    alpha: float = 0.05,
    frailty: Optional[str] = None,
    metric: Optional[str] = None,
    shared: Optional[str] = None,
    start: Optional[str] = None,
    ancillary: Optional[List[str]] = None,
    ancillary2: Optional[List[str]] = None,
) -> EconometricResults:
    """
    Parametric survival model (AFT or proportional-hazards metric).

    The data may also come first: ``sp.survreg(df, duration=..., event=...,
    x=[...])`` and ``sp.survreg(df, "t ~ x1 + x2", event=...)``.

    Parameters
    ----------
    formula : str, optional
        Formula ``'duration ~ x1 + x2'``, or with the event on the
        left-hand side: ``'duration + event ~ x1 + x2'`` /
        ``'Surv(duration, event) ~ x1 + x2'``, or with delayed entry
        ``'Surv(start, duration, event) ~ x1 + x2'`` (see ``start``).
        ``- 1`` or ``0 +`` fits the model without a constant.
        Factor terms ``C(g)``, interactions ``a:b`` and transforms
        ``I(x**2)`` are built as columns, as in :func:`sp.cox`.
    data : pd.DataFrame
    duration : str, optional
        Follow-up time column (or formula LHS).
    event : str
        Event indicator column.
    x : list of str, optional
        Covariate columns (or formula RHS).
    dist : str, default ``'weibull'``
        Distribution: ``'weibull'``, ``'exponential'``, ``'lognormal'``,
        ``'loglogistic'``, ``'ggamma'`` or ``'gompertz'``. ``'ggamma'`` is
        the generalized gamma of Stata ``streg, distribution(ggamma)`` and
        R ``flexsurvreg(dist = "gengamma")``, with ancillary parameters
        ``log(sigma)`` and ``kappa``; ``kappa = 1`` is the Weibull,
        ``kappa = 0`` the lognormal and ``kappa = sigma`` the gamma model,
        so a Wald test of ``kappa`` chooses among them. The Gompertz model, Stata
        ``streg, dist(gompertz)``, has hazard ``exp(x'b + gamma t)`` and
        exists only in the proportional-hazards metric; its ancillary
        parameter ``gamma`` (unrestricted in sign) is reported as
        ``'gamma'``.
    robust : str, default ``'nonrobust'``
        ``'nonrobust'`` (observed information), ``'robust'`` (sandwich,
        Stata's ``vce(robust)``), ``'cluster'`` or ``'opg'`` (inverse of
        the outer product of the per-observation scores, Stata
        ``vce(opg)``; not with ``cluster=`` or ``shared=``). ``vce=`` is
        an alias. ``'streg'`` is for ``shared=`` only and reproduces the
        standard errors Stata's ``streg, shared()`` prints for a Weibull or
        Gompertz in the proportional-hazards metric; see Notes.
    cluster : str, optional
        Cluster column; implies the cluster sandwich.
    alpha : float, default 0.05
    frailty : {None, 'gamma', 'invgaussian', 'lognormal'}, optional
        Unobserved heterogeneity. ``'gamma'`` multiplies each
        observation's hazard by a gamma variable with mean one and
        variance ``theta``, as Stata's ``streg, frailty(gamma)``. The
        survivor function becomes ``[1 - theta log S(t)]^(-1/theta)``.
        ``'invgaussian'`` (alias ``'invgauss'``) uses an inverse-Gaussian
        frailty with mean one and variance ``theta``, Stata
        ``frailty(invgaussian)``: ``exp{(1 - sqrt(1 - 2 theta log S(t)))
        / theta}``.
        ``log(theta)`` is reported with the other parameters, and
        ``model_info`` carries ``theta`` and the likelihood-ratio test of
        ``theta = 0``, whose p-value is halved because the null is on the
        boundary. Ignoring heterogeneity biases a Weibull fit towards
        negative duration dependence.
        ``'lognormal'`` (alias ``'gaussian'``), with ``shared=``, is a
        normal random effect in the linear predictor: the model is that of
        Stata ``mestreg``, and the call is passed to :func:`sp.mestreg`,
        whose result is returned (robust and cluster variances and delayed
        entry are then available).
    metric : {'aft', 'ph'}, optional
        Default ``'aft'``, except ``'ph'`` for ``dist='gompertz'``.
        ``'aft'`` reports the accelerated-failure-time coefficients of
        ``log t = x'b + sigma e`` and ``log(sigma)`` (R ``survreg``, Stata
        ``streg, time``). ``'ph'`` reports the same Weibull or exponential
        fit as log hazard ratios, ``-b / sigma``, with ``ln_p =
        -log(sigma)`` in place of ``log(sigma)``: Stata ``streg,
        dist(weibull) nohr``. Standard errors follow by the delta method
        from the AFT covariance, so the likelihood and the fit are the
        same. Only these two distributions and the Gompertz have a
        proportional-hazards form. With a frailty the coefficients are
        those of the hazard conditional on the frailty (Stata's) and
        ``log(theta)`` is the same in both metrics.
    shared : str, optional
        Group column for a shared frailty: all rows of a group have the
        same frailty, Stata ``streg, shared(group)``. Without
        ``frailty=`` a gamma frailty is assumed, as in Stata. The
        likelihood is a product over groups, so ``model_info['n_groups']``
        is set and ``data_info['llobs']`` has one entry per group.
        ``robust=`` and ``cluster=`` are refused, as Stata refuses
        ``vce(robust)`` with ``shared()``.
    start : str, optional
        Column of entry times for delayed entry (left truncation), Stata
        ``stset t, enter(time t0)``: a row is observed only from ``start``
        on, so its likelihood is divided by ``S(start)`` (with an
        unshared frailty, by the marginal ``S_theta(start)``). Must satisfy
        ``0 <= start < duration``; ``0`` means no truncation. Not
        available with ``shared=``.
    ancillary : list of str, optional
        Covariates of the first ancillary parameter, Stata ``streg,
        ancillary(varlist)``: ``log(sigma)`` (``ln_p`` with
        ``metric='ph'``, ``gamma`` for the Gompertz) becomes linear in
        them, with a constant, reported as ``'log(sigma):z'`` and
        ``'log(sigma):_cons'``.
    ancillary2 : list of str, optional
        Covariates of ``kappa`` of the generalized gamma (Stata
        ``anc2()``).

    Returns
    -------
    EconometricResults
        Fitted parametric survival model.  Parameters include covariates
        and ``log(sigma)`` (scale). ``diagnostics['Log-likelihood']`` is
        the likelihood of the durations, as R ``survival::survreg``
        reports it; ``model_info['ll_log_time']`` is the likelihood of the
        log durations, which is what Stata's ``streg`` prints (the two
        differ by the sum of ``log(t)`` over the events), and what
        :func:`sp.aft` reports for the same fit. ``model_info
        ['ll_scale']`` names the convention of ``'Log-likelihood'``.
        The full model is started from the constant-only fit, as Stata's
        ``streg`` does. ``model_info['converged']`` is ``False``, with a
        ``ConvergenceWarning``, when the score is not zero or when the
        observed information is not positive definite at the estimate;
        ``model_info['non_concave_params']`` then names the parameters
        in which the likelihood is flat or not concave (a coefficient
        running off to infinity, as when no event occurs in one level of
        a dummy).

    Notes
    -----
    Standard errors of a shared frailty are the exact observed information
    (R ``parfm`` and Stata's own ``ml`` with a numerical Hessian give the
    same numbers). ``streg, shared()`` prints slightly different ones for
    the Weibull and the Gompertz: in the cross derivative of a slope and the
    shape parameter its Hessian multiplies ``sum x dH/da`` by ``sum H``
    where the derivative is ``sum x H`` times ``sum dH/da``, over the rows
    of a group. ``vce='streg'`` makes the same exchange and returns Stata's
    numbers. The exponential, lognormal and log-logistic are not affected,
    and for them the option changes nothing.

    .. versionchanged:: 1.62.0
        Estimates no longer depend on the units of the covariates; with
        ``shared=`` a covariate in the thousands could stop the search away from
        the maximum.

    References
    ----------
    [@prentice1974log], [@cox2007parametric]

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np, pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> n = 150
    >>> age = rng.normal(50, 10, n)
    >>> treatment = rng.integers(0, 2, n).astype(float)
    >>> time = rng.exponential(
    ...     scale=np.exp(0.02 * (age - 50) + 0.5 * treatment))
    >>> status = (rng.random(n) < 0.8).astype(int)
    >>> df = pd.DataFrame({"time": time, "status": status,
    ...                    "age": age, "treatment": treatment})
    >>> res = sp.survreg("time ~ age + treatment", data=df,
    ...                  event="status", dist="weibull")
    >>> bool("log(sigma)" in list(res.params.index))
    True
    >>> g = sp.survreg("time ~ age + treatment", data=df, event="status",
    ...                dist="gompertz")
    >>> g.model_info["metric"], "gamma" in g.params.index
    ('ph', True)
    >>> df["entry"] = np.where(np.arange(n) % 2 == 0, 0.3 * df["time"], 0.0)
    >>> lt = sp.survreg("Surv(entry, time, status) ~ age + treatment",
    ...                 data=df, dist="weibull")
    >>> lt.model_info["delayed_entry"]
    True
    """
    # ---- Parse inputs -------------------------------------------------
    from ..core._vcov import ml_vcov
    from ..core._vcov_spec import parse_se_request
    from ..exceptions import ConvergenceWarning, MethodIncompatibility
    from ..regression._optim_helpers import (
        inverse_information,
        ml_newton_polish,
        se_from_vcov,
    )

    if isinstance(formula, pd.DataFrame):
        # data first, as in sp.tobit and sp.qreg
        formula, data = (data if isinstance(data, str) else None), formula
    if formula is not None:
        formula, _ev, _st = _survival_lhs(formula, "survreg")
        event = _agree(event, _ev, "event", "survreg")
        start = _agree(start, _st, "start", "survreg")
        dur_name, x_names = _parse_formula(formula)
        from ..core.utils import label_columns

        if x is None and (
            any(name not in data for name in x_names) or label_columns(data, x_names)
        ):
            # C(drug), a*b, I(x^2): built as columns, as in sp.cox
            from ..core.utils import formula_to_columns

            data, dur_name, x_names = formula_to_columns(formula, data)
        if duration is None:
            duration = dur_name
        if x is None:
            x = x_names
    if x is not None:
        from ..core.utils import refuse_label_columns

        refuse_label_columns(data, list(x), function="survreg")
    if duration is None or event is None or x is None:
        raise MethodIncompatibility(
            "survreg: the duration, the event indicator and the covariates are "
            "all needed.",
            recovery_hint="Pass formula='time ~ x1 + x2' with event='status', "
            "or name the event in the formula ('time + status ~ x1 + x2', "
            "'Surv(time, status) ~ x1 + x2'), or pass duration=, event= and "
            "x=.",
        )
    from ..regression._count_vce import opg_vcov, split_opg_request

    want_streg = str(robust).lower().strip() == "streg"
    if want_streg:
        robust = "nonrobust"
    robust, want_opg = split_opg_request(robust, cluster, None, "survreg")
    se_req = parse_se_request(
        robust,
        cluster,
        function="survreg",
        supported=("nonrobust", "robust", "cluster"),
    )
    se_kind, cluster = se_req.kind, se_req.cluster
    from ..core.utils import formula_has_constant
    from . import _survreg_frailty as _sf

    has_const = formula_has_constant(formula, list(x), "survreg")
    if str(frailty).lower().strip() in ("lognormal", "gaussian", "normal"):
        if not has_const:
            raise MethodIncompatibility(
                f"survreg: the formula {formula!r} removes the constant, and "
                "the lognormal-frailty model always estimates one.",
                recovery_hint="Drop '- 1' / '+ 0'.",
                diagnostics={"formula": formula},
            )
        return _gaussian_frailty(
            data,
            duration,
            event,
            list(x),
            shared,
            start,
            dist,
            metric,
            alpha,
            vce="opg" if want_opg else se_kind,
            cluster=cluster,
            ancillary=bool(ancillary or ancillary2),
        )
    frailty_kind = _sf.frailty_kind(frailty)
    if frailty_kind not in (None,) + _sf.FRAILTY_KINDS:
        raise MethodIncompatibility(
            f"survreg: frailty={frailty!r} is not available; use 'gamma', "
            "'invgaussian', 'lognormal' (with shared=) or None."
        )
    if shared is not None:
        if frailty_kind is None:
            frailty_kind = "gamma"  # Stata: "option frailty(gamma) assumed"
        if want_opg:
            raise MethodIncompatibility(
                "survreg(shared=...): vce='opg' is not available with a shared "
                "frailty (Stata's streg, shared() vce(opg) returns a zero "
                "variance matrix, so there is no reference to follow).",
                recovery_hint="Drop vce='opg' to use the observed information.",
            )
        if se_kind != "nonrobust":
            raise MethodIncompatibility(
                "survreg(shared=...): robust and cluster standard errors are "
                "not available with a shared frailty (Stata refuses "
                "vce(robust) with shared()).",
                recovery_hint="Drop robust= / cluster=, or use an unshared "
                "frailty with cluster= for a sandwich.",
            )

    anc1 = [ancillary] if isinstance(ancillary, str) else list(ancillary or [])
    anc2 = [ancillary2] if isinstance(ancillary2, str) else list(ancillary2 or [])
    if anc1 or anc2:
        from ._param_common import numeric_columns

        numeric_columns(data, anc1 + anc2, "survreg")
    cols_needed = [duration, event] + list(x) + anc1 + anc2
    if isinstance(cluster, str):
        cols_needed.append(cluster)
    if start is not None:
        if shared is not None:
            raise MethodIncompatibility(
                "survreg: delayed entry (start=) is not implemented with a "
                "shared frailty.",
                recovery_hint="Drop shared=, or use an unshared frailty.",
            )
        if start not in data.columns:
            raise MethodIncompatibility(
                f"survreg: the entry-time column {start!r} is not in the data."
            )
        cols_needed.append(start)
    if shared is not None:
        if shared not in data.columns:
            raise MethodIncompatibility(
                f"survreg: the shared-frailty group column {shared!r} is not "
                "in the data."
            )
        cols_needed.append(shared)
    data = data.dropna(subset=cols_needed).copy()

    T = data[duration].values.astype(float)
    if np.any(T <= 0):
        raise MethodIncompatibility(
            f"survreg: {int(np.sum(T <= 0))} durations are zero or negative; "
            "the model is for the log of a positive duration. Drop those "
            "rows or shift the time origin.",
            diagnostics={"n_nonpositive": int(np.sum(T <= 0))},
        )
    from ._validate import check_duration_event

    # 0/1 only, as sp.cox / sp.kaplan_meier: until 1.40.2 any positive code
    # was read as an event (Stata's rule, the opposite of R's 1/2 coding)
    check_duration_event(data[duration], data[event], "survreg")
    E = data[event].values.astype(float)
    T0 = np.zeros(len(T)) if start is None else data[start].to_numpy(dtype=float)
    if start is not None and not np.all((T0 >= 0) & (T0 < T)):
        bad = int(np.sum(~((T0 >= 0) & (T0 < T))))
        raise MethodIncompatibility(
            f"survreg: {bad} rows have an entry time outside [0, duration); "
            "a row must enter before it ends.",
            recovery_hint="Drop those rows (Stata's stset excludes them) or "
            "fix the entry times.",
            diagnostics={"n_bad_entry": bad},
        )
    truncated = T0 > 0
    # log(0) never enters: untruncated rows are evaluated at t = 1 and masked
    T0_eval = np.where(truncated, T0, 1.0)
    # Design matrix with intercept, unless the formula removed it
    X = data[list(x)].to_numpy(dtype=float)
    param_names = list(x)
    if has_const:
        X = np.column_stack([np.ones(len(T)), X])
        param_names = ["_cons"] + param_names
    n, p = X.shape  # p includes the intercept

    # ---- Select distribution -----------------------------------------
    from . import _families as _fam

    dist_lower = _fam.canonical_dist(dist)
    if dist_lower not in (
        "weibull",
        "exponential",
        "lognormal",
        "loglogistic",
        "gompertz",
        "ggamma",
    ):
        raise MethodIncompatibility(
            "dist must be weibull/exponential/lognormal/loglogistic/gompertz/"
            f"ggamma, got {dist!r}"
        )
    if metric is None:
        metric = "ph" if dist_lower == "gompertz" else "aft"
    if metric not in ("aft", "ph"):
        raise MethodIncompatibility(
            f"survreg: metric must be 'aft' or 'ph', got {metric!r}."
        )
    if metric == "ph" and dist_lower not in ("weibull", "exponential", "gompertz"):
        raise MethodIncompatibility(
            "survreg(metric='ph'): only the Weibull, exponential and Gompertz "
            "models have a proportional-hazards form.",
            recovery_hint="Use metric='aft', or sp.cox for a semiparametric "
            "proportional-hazards model.",
            diagnostics={"dist": dist, "frailty": frailty},
            alternative_functions=["sp.cox"],
        )
    if metric == "aft" and dist_lower == "gompertz":
        raise MethodIncompatibility(
            "survreg(dist='gompertz'): the Gompertz model has no "
            "accelerated-failure-time form.",
            recovery_hint="Leave metric unset (or metric='ph').",
        )
    family = "weibull" if dist_lower == "exponential" else dist_lower
    has_scale = dist_lower != "exponential"
    if (anc1 and not has_scale) or (anc2 and family != "ggamma"):
        raise MethodIncompatibility(
            f"survreg: the {dist_lower} model has no ancillary parameter for "
            f"{'ancillary2' if anc2 else 'ancillary'}=.",
            recovery_hint="ancillary= needs a distribution with a scale or "
            "shape parameter; ancillary2= is for dist='ggamma' (kappa).",
        )
    if want_streg and (
        shared is None
        or anc1
        or anc2
        or family == "ggamma"
        or (dist_lower == "weibull" and metric == "aft")
    ):
        raise MethodIncompatibility(
            "survreg(vce='streg'): for a shared frailty, without ancillary "
            "covariates, and for the Weibull in the metric='ph' form only "
            "(streg, time prints a third set of standard errors).",
            recovery_hint="Drop vce='streg' for the exact observed "
            "information, or add shared= and metric='ph'.",
        )
    # covariates in an ancillary parameter, or a second one: the general
    # path of _families. sigma then varies by row, so the PH form of the
    # Weibull is fitted in its own parameters instead of by delta method.
    general = bool(anc1 or anc2) or family == "ggamma"
    native_ph = general and metric == "ph"
    anc_labels = list(_fam.ancillary_names(dist_lower, "ph" if native_ph else "aft"))
    Z_blocks = [
        np.column_stack([np.ones(len(T))] + [data[v].to_numpy(dtype=float) for v in b])
        for b in [anc1, anc2][: len(anc_labels)]
    ]
    log_t = np.log(T)
    events = E > 0
    groups = (
        _sf.SharedGroups(data[shared].to_numpy(), E) if shared is not None else None
    )

    def parts(
        theta: np.ndarray, times: np.ndarray, design: np.ndarray = X
    ) -> Tuple[Any, Any]:
        """``log f`` and ``log S`` at ``times`` of the model without
        frailty; complex-step safe. ``design`` is ``X`` or its leading
        columns (the constant-only model that supplies the start)."""
        q = design.shape[1]
        if general:
            full = q == p
            anc, pos = [], q
            for Z in Z_blocks:
                width = Z.shape[1] if full else 1
                anc.append(Z[:, :width] @ theta[pos : pos + width])
                pos += width
            return _fam.family_parts(
                family, str(metric), times, design @ theta[:q], tuple(anc)
            )
        if family == "gompertz":
            return _sf.gompertz_parts(design @ theta[:q], theta[q], times)
        ln_s = theta[q] if has_scale else 0.0
        log_times = np.log(times)
        z = (log_times - design @ theta[:q]) / np.exp(ln_s)
        log_f, log_S = _aft_log_density_survivor(z, family)
        return log_f - ln_s - log_times, log_S

    def obs_loglik(
        theta: np.ndarray, with_frailty: bool, design: np.ndarray = X
    ) -> np.ndarray:
        """Per-observation (per-group with ``shared=``) log-likelihood of
        t; complex-step safe."""
        theta = np.asarray(theta)
        log_f, log_S = parts(theta, T, design)
        if with_frailty and groups is not None:
            return _sf.shared_frailty(
                log_f, log_S, events, theta[-1], str(frailty_kind), groups
            )
        if with_frailty:
            log_f, log_S = _sf.unshared_frailty(
                log_f, log_S, theta[-1], str(frailty_kind)
            )
        ll = np.where(events, log_f, log_S)
        if truncated.any():
            # left truncation: condition on survival to the entry time
            _, log_S0 = parts(theta, T0_eval, design)
            if with_frailty:
                _, log_S0 = _sf.unshared_frailty(
                    log_S0, log_S0, theta[-1], str(frailty_kind)
                )
            ll = ll - np.where(truncated, log_S0, 0.0)
        return np.asarray(ll)

    def bfgs(fn: Any, start: np.ndarray) -> np.ndarray:
        def neg(t: np.ndarray) -> float:
            with np.errstate(all="ignore"):
                v = float(np.sum(np.real(fn(t))))
            return -v if np.isfinite(v) else 1e300

        res = optimize.minimize(neg, start, method="BFGS", options={"gtol": 1e-7})
        return np.asarray(res.x, dtype=float)

    def fit(with_frailty: bool, start: np.ndarray) -> Tuple[Any, ...]:
        # The quasi-Newton steps are taken in the coefficients of regressors
        # with a spread of order one (powers of two; 1 for ordinary data).
        s = np.append(units, 1.0) if with_frailty else units

        def fn(t: np.ndarray) -> np.ndarray:
            return obs_loglik(t / s, with_frailty)

        est, scores, H, _ = ml_newton_polish(fn, bfgs(fn, start * s))
        ll = float(np.sum(np.real(fn(est))))
        return est / s, scores * s, H * np.outer(s, s), ll

    units = np.concatenate(
        [column_scales(block, centred=True) for block in [X, *Z_blocks]]
    )
    anc_sizes = [Z.shape[1] for Z in Z_blocks]
    k_base = p + sum(anc_sizes)
    theta0 = np.zeros(k_base)
    if family == "gompertz" or native_ph:
        # exponential start: log of the event rate
        theta0[0] = float(np.log(max(E.sum(), 1.0) / T.sum()))
    else:
        theta0[0] = float(np.mean(log_t))
    if not has_const:
        # no constant carries the level: project the start on the regressors
        level = log_t if family != "gompertz" and not native_ph else theta0[0]
        theta0[:p] = _lstsq(X, np.ones(n) * level, rcond=None)[0]
    # regressor units for the definiteness check: one standard deviation
    # (1 for the constant, a constant column and the ancillary parameters)
    x_sd = np.std(X, axis=0)
    x_sd = np.where(x_sd > 0, x_sd, 1.0)

    def defect(H: np.ndarray) -> List[int]:
        scales = np.ones(H.shape[0])
        scales[:p] = x_sd
        pos = p
        for Z in Z_blocks:
            z_sd = np.std(Z, axis=0)
            scales[pos : pos + Z.shape[1]] = np.where(z_sd > 0, z_sd, 1.0)
            pos += Z.shape[1]
        if family == "gompertz":
            # gamma is a rate per unit of t: its curvature scales with t^2
            t_sd = float(np.std(T))
            scales[p:k_base] *= t_sd if t_sd > 0 else 1.0
        return _information_defect(H, scales)

    starts = []
    if has_const and p > 1:
        # Stata's streg route: the constant-only model first, the full
        # model from it with zero slopes. From theta0 itself BFGS's first
        # line search can throw a coefficient so far that the likelihood
        # is flat in it: the log-logistic hazard tends to 1 / (sigma t)
        # whatever x'b, so with delayed entry ``sick`` ran to -4.5 and the
        # fit stopped 132 log-likelihood units below the maximum.
        first = p + np.concatenate([[0], np.cumsum(anc_sizes)])[:-1].astype(int)
        const = bfgs(
            lambda t: obs_loglik(t, False, X[:, :1]),
            np.concatenate([theta0[:1], theta0[first]]),
        )
        from_const = theta0.copy()
        from_const[0] = const[0]
        from_const[first] = const[1:]
        starts.append(from_const)
    starts.append(theta0)
    if family == "ggamma":
        # the Weibull corner (kappa = 1); theta0 is the lognormal one
        corner = theta0.copy()
        corner[p + anc_sizes[0]] = 1.0
        starts.append(corner)
    fit0 = None
    for start_value in starts:
        candidate = fit(False, start_value)
        if fit0 is None or not np.isfinite(fit0[3]) or candidate[3] > fit0[3] + 1e-9:
            fit0 = candidate
        if not defect(fit0[2]):
            break
    est0, scores0, H0, ll0 = fit0

    frailty_info: Dict[str, Any] = {}
    est, scores, H, loglik_val = est0, scores0, H0, ll0
    at_boundary = False
    if frailty_kind is not None:
        # Newton from one start can stop at a local maximum (Cameron and
        # Trivedi's inverse-Gaussian Weibull from ln theta = 0); keep the
        # best of a large and a small starting variance.
        est1, scores1, H1, ll1 = fit(True, np.append(est0, np.log(0.5)))
        try:
            alt = fit(True, np.append(est0, np.log(0.02)))
        except (np.linalg.LinAlgError, FloatingPointError, ValueError):
            alt = None
        if alt is not None and np.isfinite(alt[3]) and alt[3] > ll1 + 1e-9:
            est1, scores1, H1, ll1 = alt
        theta_hat = float(np.exp(est1[-1]))
        # The plain model is the limit theta -> 0. When the fit runs to that
        # boundary the likelihood is flat in log(theta) and nothing about
        # theta is identified beyond "zero".
        at_boundary = theta_hat < 1e-5 or ll1 <= ll0 + 1e-8
        if at_boundary:
            import warnings

            warnings.warn(
                "survreg: the frailty variance is estimated at its boundary "
                "(theta = 0); the fit is the model without frailty and "
                "log(theta) has no standard error.",
                ConvergenceWarning,
                stacklevel=2,
            )
            theta_hat, lr = 0.0, 0.0
        else:
            est, scores, H, loglik_val = est1, scores1, H1, ll1
            lr = 2.0 * (ll1 - ll0)
        frailty_info = {
            "frailty": frailty_kind,
            "shared": shared,
            "theta": theta_hat,
            "theta_at_boundary": bool(at_boundary),
            "lr_theta_chi2": float(lr),
            # H0 is on the boundary: chibar2(01), half the chi2(1) tail.
            "lr_theta_pvalue": (1.0 if lr <= 0 else float(0.5 * stats.chi2.sf(lr, 1))),
            "ll_no_frailty": float(ll0),
        }

    # ---- Standard errors ---------------------------------------------
    clusters = data[cluster].to_numpy() if se_kind == "cluster" else None
    if want_opg:
        # Stata vce(opg): (S'S)^-1 of the per-observation (per-group) scores;
        # the PH metric below follows by the delta method, which is the OPG
        # of the reparameterised model at the same point
        var_mat = opg_vcov(np.real(scores), "survreg")
        se_kind = "opg"
    else:
        var_mat = ml_vcov(
            inverse_information(H),
            scores if se_kind != "nonrobust" else None,
            kind=se_kind,
            clusters=clusters,
        )
    se_all = se_from_vcov(var_mat)
    grad_norm = float(np.max(np.abs(scores.sum(axis=0))))
    est_names = list(param_names)
    anc_names: List[str] = []
    for label, block in zip(anc_labels, [anc1, anc2]):
        if block:
            anc_names += [f"{label}:{v}" for v in ["_cons"] + block]
        else:
            anc_names.append(label)
    est_names += anc_names
    if len(est) > k_base:
        est_names.append("log(theta)")
    flat = [est_names[j] for j in defect(H)]
    converged = bool(grad_norm < 1e-5 * max(1.0, n**0.5)) and not flat
    if flat:
        import warnings

        warnings.warn(
            "survreg: the fit stopped where the log-likelihood is not "
            f"concave or is flat in {flat}: no maximum was reached "
            "(converged=False). A coefficient may be running off to "
            "infinity, or the model is not identified in it.",
            ConvergenceWarning,
            stacklevel=2,
        )

    beta_hat = est[:p]
    log_sigma_hat = float(est[p]) if has_scale else 0.0
    anc_est = est[p:k_base]
    all_param_names = list(param_names)
    all_params = list(beta_hat)
    all_se = list(se_all[:p])
    if has_scale:
        all_param_names += anc_names
        all_params += [float(v) for v in anc_est]
        all_se += list(se_all[p:k_base])
    if frailty_kind is not None:
        all_param_names.append("log(theta)")
        if at_boundary:
            all_params.append(-np.inf)
            all_se.append(np.nan)
        else:
            all_params.append(float(est[-1]))
            all_se.append(se_all[-1])
            # Delta method for theta itself.
            frailty_info["theta_se"] = float(se_all[-1] * frailty_info["theta"])

    params_s = pd.Series(all_params, index=all_param_names, name="coef")
    se_s = pd.Series(all_se, index=all_param_names, name="se")

    model_info: Dict[str, Any] = {
        "model_type": f"Parametric Survival ({dist})",
        "method": "AFT — Maximum Likelihood",
        "distribution": dist,
        "robust": se_kind if se_kind != "cluster" else f"cluster({cluster})",
        "vce": se_kind,
        "cluster": cluster if se_kind == "cluster" else None,
        "ll": loglik_val,
        "ll_log_time": float(loglik_val + np.sum(log_t[events])),
        "ll_scale": "duration t (R survreg); ll_log_time is Stata streg's",
        "gradient_norm": grad_norm,
        "converged": converged,
        "non_concave_params": flat,
        "delayed_entry": bool(truncated.any()),
        "start": start,
        "ancillary": anc1 or None,
        "ancillary2": anc2 or None,
        **frailty_info,
    }
    if groups is not None:
        model_info["n_groups"] = groups.n_groups
    if se_kind == "cluster" and clusters is not None:
        model_info["n_clusters"] = int(pd.unique(clusters).size)

    n_params = int(np.sum(np.isfinite(all_params)))
    data_info_dict = {
        "nobs": n,
        "n_events": int(E.sum()),
        "dependent_var": duration,
        "event_var": event,
        "df_resid": np.inf,
        "var_cov": var_mat,
        "llobs": np.real(obs_loglik(est, len(est) > k_base)),
        "n_params": n_params,
    }

    diagnostics = {
        "Log-likelihood": loglik_val,
        "AIC": -2 * loglik_val + 2 * n_params,
        "BIC": -2 * loglik_val + np.log(n) * n_params,
    }
    if anc1:
        pass  # the ancillary parameter varies by row
    elif family == "gompertz":
        diagnostics["gamma"] = log_sigma_hat
    elif native_ph:
        diagnostics["shape p"] = np.exp(log_sigma_hat)
    else:
        diagnostics["sigma"] = np.exp(log_sigma_hat)
    if family == "ggamma" and not anc2:
        diagnostics["kappa"] = float(anc_est[-1])
    if dist_lower == "weibull" and not general:
        diagnostics["shape (1/sigma)"] = 1.0 / np.exp(log_sigma_hat)
    if frailty_info:
        diagnostics["theta (frailty variance)"] = frailty_info["theta"]
        diagnostics["LR test of theta = 0 (chibar2)"] = frailty_info["lr_theta_chi2"]
        diagnostics["Prob >= chibar2"] = frailty_info["lr_theta_pvalue"]

    model_info["alpha"] = alpha
    model_info["metric"] = "aft"
    if metric == "ph":
        model_info["metric"] = "ph"
        model_info["method"] = "Proportional hazards — Maximum Likelihood"
    if metric == "ph" and family != "gompertz" and not native_ph:
        k = len(params_s)
        V = np.full((k, k), np.nan)
        V0 = np.asarray(var_mat, dtype=float)
        V[: V0.shape[0], : V0.shape[1]] = V0  # boundary log(theta): no SE
        params_s, se_s, V_ph = _sf.aft_to_ph(params_s, V)
        if at_boundary:
            se_s.iloc[-1] = np.nan
        data_info_dict["var_cov"] = V_ph
    if want_streg and groups is not None:
        model_info["vce"] = model_info["robust"] = "streg"
        if metric == "ph" and has_scale and not at_boundary:
            V_streg = _sf.streg_information(
                np.asarray(data_info_dict["var_cov"], dtype=float),
                family,
                params_s.to_numpy(dtype=float),
                X,
                T,
                str(frailty_kind),
                groups,
            )
            data_info_dict["var_cov"] = V_streg
            se_s = pd.Series(se_from_vcov(V_streg), index=se_s.index, name="se")
    result = EconometricResults(
        params=params_s,
        std_errors=se_s,
        model_info=model_info,
        data_info=data_info_dict,
        diagnostics=diagnostics,
    )
    if groups is None:
        # read by sp.cmtest, in the parameters the likelihood was maximised in
        from ._cm_duration import DurationDesign

        native = "ph" if (native_ph or family == "gompertz") else "aft"
        result._cm_design = {  # type: ignore[attr-defined]
            "model": "duration",
            "fit": DurationDesign(
                dist_lower,
                native,
                T,
                T0,
                events,
                X,
                Z_blocks,
                frailty_kind if len(est) > k_base else None,
                np.asarray(est, dtype=float),
                param_names,
            ),
        }
    return result
