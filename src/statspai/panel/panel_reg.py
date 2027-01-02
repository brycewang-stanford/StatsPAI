"""
Unified panel regression with Stata-style API.

Provides a single entry point ``panel()`` for all static and dynamic
panel estimators, with panel-specific diagnostics on the result object.

Estimators
----------
- ``'fe'``         Fixed Effects (within estimator)
- ``'re'``         Random Effects (GLS)
- ``'be'``         Between estimator
- ``'fd'``         First Differences
- ``'pooled'``     Pooled OLS
- ``'twoway'``     Two-way FE (entity + time)
- ``'mundlak'``    Correlated Random Effects (Mundlak 1978)
- ``'chamberlain'``  Chamberlain (1982) CRE
- ``'ab'``         Arellano-Bond difference GMM
- ``'system'``     Blundell-Bond system GMM

References
----------
Wooldridge, J.M. (2010). Econometric Analysis of Cross Section and Panel Data.
Mundlak, Y. (1978). "On the Pooling of Time Series and Cross Section Data."
Chamberlain, G. (1982). "Multivariate Regression Models for Panel Data."
Arellano, M. and Bond, S. (1991). "Some Tests of Specification for Panel Data."
Blundell, R. and Bond, S. (1998). "Initial Conditions and Moment Restrictions."
"""

import re
import warnings
from typing import Any, Dict, List, Literal, Optional, Tuple, TypeVar, Union

import numpy as np
import pandas as pd

from .._aliases import accepts_aliases, accepts_formula_first
from .._default_change import external_stacklevel
from .._deferred import stats
from .._frame_input import accepts_frames
from .._result_serialize import ResultProtocolMixin
from ..core._call_record import records_call
from ..core._joint_wald import wald_or_drop
from ..core._linalg import matrix_rank as _matrix_rank
from ..core._projection import origin_shift
from ..core.results import EconometricResults
from ..exceptions import (
    AssumptionWarning,
    ColumnNotFound,
    DataInsufficient,
    MethodIncompatibility,
)
from ._chamberlain import (
    CRE_ESTIMATORS,
    PREFIX,
    BalancedPanel,
    balanced_layout,
    between_rank,
    few_units_messages,
    fit_minimum_distance,
    period_label,
    projection_predict,
    require_between_df,
    wide_columns,
)
from ._close_columns import explain_close_columns
from ._cre import fit_cre, fit_re, within_rank_deficient
from ._fd_periods import FD_CLOCK_COLUMN, difference_on_clock, fd_clock
from ._ssc import SSCInference, default_change_applies, panel_ssc_inference, resolve_ssc

_PANEL_ALTERNATIVES = ["sp.panel", "sp.panel_compare", "sp.feols"]

_ResultT = TypeVar("_ResultT")

# vce= values routed to the native within-design bias-reduced / spatial /
# wild-bootstrap menu.
_PANEL_BR_VCE = {"cr2", "cr3", "jackknife", "conley", "wild"}


def _panel_method_error(
    message: str,
    *,
    diagnostics: Optional[Dict[str, Any]] = None,
    recovery_hint: str = "Check the panel method, formula, and column names.",
) -> MethodIncompatibility:
    return MethodIncompatibility(
        message,
        recovery_hint=recovery_hint,
        diagnostics=diagnostics,
        alternative_functions=_PANEL_ALTERNATIVES,
    )


def _require_panel_dataframe(data: Any) -> pd.DataFrame:
    if not isinstance(data, pd.DataFrame):
        raise _panel_method_error(
            "panel data must be a pandas DataFrame.",
            diagnostics={"type": type(data).__name__},
            recovery_hint="Pass a long-format pandas DataFrame to sp.panel().",
        )
    if data.empty:
        raise DataInsufficient(
            "panel data is empty.",
            recovery_hint="Provide a non-empty long-format panel dataset.",
            diagnostics={"n_rows": 0},
            alternative_functions=_PANEL_ALTERNATIVES,
        )
    return data


def _require_panel_column(data: pd.DataFrame, column: Any, role: str) -> str:
    if not isinstance(column, str) or not column:
        raise _panel_method_error(
            f"{role} must be a non-empty column-name string.",
            diagnostics={"role": role, "value": repr(column)},
            recovery_hint="Pass panel role columns as strings.",
        )
    if column not in data.columns:
        # formula terms are labelled by themselves; named arguments by role
        label = role if role in ("entity", "time", "cluster") else column
        raise ColumnNotFound.from_missing(
            {label: column},
            list(data.columns),
            message=f"Column '{column}' not found in data.",
            extra_diagnostics={"role": role, "column": column},
        )
    return column


# ======================================================================
# PanelResults — extends EconometricResults with panel diagnostics
# ======================================================================


class PanelResults(EconometricResults):
    """
    Panel regression results with built-in diagnostics.

    Extends EconometricResults with panel-specific tests that can be
    called directly on the result object (see ``Examples`` for a runnable
    setup)::

        result = sp.panel(df, "y ~ x1 + x2", entity='id', time='t')
        result.hausman_test()        # FE vs RE
        result.bp_lm_test()          # Pooled vs RE (Breusch-Pagan LM)
        result.f_test_effects()      # Joint significance of entity FE
        result.compare('re')         # Compare with RE side by side

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np, pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> rows = []
    >>> for i in range(40):
    ...     alpha = rng.normal()
    ...     for t in range(5):
    ...         x1, x2 = rng.normal(), rng.normal()
    ...         y = 1.0 + 0.5 * x1 - 0.3 * x2 + alpha + rng.normal(0, 0.5)
    ...         rows.append({"id": i, "year": t, "y": y, "x1": x1, "x2": x2})
    >>> df = pd.DataFrame(rows)
    >>> r = sp.panel(df, "y ~ x1 + x2", entity="id", time="year", method="fe")
    >>> isinstance(r, sp.PanelResults)
    True
    >>> sorted(r.params.index)
    ['x1', 'x2']
    >>> h = r.hausman_test()                       # FE vs RE specification test
    >>> set(["statistic", "df", "pvalue"]).issubset(h)
    True
    """

    def __init__(
        self,
        params: pd.Series,
        std_errors: pd.Series,
        model_info: Dict[str, Any],
        data_info: Optional[Dict[str, Any]] = None,
        diagnostics: Optional[Dict[str, Any]] = None,
        *,
        _panel_data: Optional[pd.DataFrame] = None,
        _formula: Optional[str] = None,
        _entity: Optional[str] = None,
        _time: Optional[str] = None,
        _dep_var: Optional[str] = None,
        _indep_vars: Optional[List[str]] = None,
        _method: Optional[str] = None,
        _lm_result: Optional[Any] = None,
    ) -> None:
        super().__init__(params, std_errors, model_info, data_info, diagnostics)
        self._panel_data = _panel_data
        self._formula = _formula
        self._entity = _entity
        self._time = _time
        self._dep_var = _dep_var
        self._indep_vars = _indep_vars
        self._method = _method
        self._lm_result = _lm_result
        # (effects, rows per unit) of a method='fe' fit; see fixef()
        self._fe_effects: Optional[Tuple[pd.Series, pd.Series]] = None
        # x'b taken out of the regressors before the fit (_shift_origin)
        self._effects_moved = 0.0

    def summary(self, alpha: Optional[float] = None) -> str:
        """Formatted results table.

        After ``method='be'`` a note states that ``nobs`` is the number of
        groups (the observations of the between regression), not the row
        count Stata's ``xtreg, be`` reports as ``e(N)``.

        Parameters
        ----------
        alpha : float, optional
            Significance level of the confidence intervals.

        Returns
        -------
        str
        """
        text = super().summary(alpha=alpha)
        mi = self.model_info
        if "nobs_counts" not in mi:
            return text
        note = (
            f"Note: nobs = {mi['n_groups']} is the number of groups (unit "
            "means) the between\n"
            f"      regression uses; the data have {mi['n_rows']} rows. Stata "
            "xtreg, be reports\n"
            f"      e(N) = {mi['n_rows']} rows and e(N_g) = {mi['n_groups']} "
            "groups, here\n"
            "      model_info['n_rows'] and model_info['n_groups']."
        )
        lines = text.split("\n")
        at = next(
            (i + 1 for i, ln in enumerate(lines) if ln.startswith("Sample:")),
            None,
        )
        if at is None:
            return text + "\n" + note
        return "\n".join(lines[:at] + [note] + lines[at:])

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
        """Linear prediction ``x'b`` (Stata ``predict, xb``).

        Without data, the fitted values of the estimation sample. New data
        hold the variables of the formula. After ``method='chamberlain'``
        they also hold the entity and time columns, because the prediction
        uses the regressors of every period of the fit: each unit needs a
        row in all of them. The minimum-distance fit adds the intercept of
        the row's period.

        Parameters
        ----------
        data : pd.DataFrame, optional
            New data; the estimation sample when omitted.
        what : {'mean', 'link', 'confidence', 'prediction'}, default 'mean'
            See :meth:`statspai.EconometricResults.predict`. After
            ``method='chamberlain'`` with new data, ``'mean'`` and
            ``'link'`` (the same number) are available.
        alpha : float, default 0.05
            One minus the coverage of an interval.
        newdata : pd.DataFrame, optional
            Alias of ``data``.
        as_series : bool, default False
            Return a Series on the row labels.

        Returns
        -------
        np.ndarray, pd.Series or pd.DataFrame

        Examples
        --------
        >>> import numpy as np, pandas as pd
        >>> import statspai as sp
        >>> rng = np.random.default_rng(0)
        >>> d = pd.DataFrame({"id": np.repeat(range(30), 3),
        ...                   "t": np.tile(range(3), 30),
        ...                   "x": rng.normal(size=90)})
        >>> d["y"] = 0.5 * d["x"] + rng.normal(size=90)
        >>> fit = sp.panel(d, "y ~ x", entity="id", time="t",
        ...                method="chamberlain")
        >>> bool(np.allclose(fit.predict(d), fit.predict()))
        True
        """
        new = newdata if data is None else data
        if (
            self._method == "chamberlain"
            and isinstance(new, pd.DataFrame)
            and (data is None or newdata is None)
        ):
            values = projection_predict(self, new, what)
            return pd.Series(values, index=new.index) if as_series else values
        return super().predict(
            data, what=what, alpha=alpha, newdata=newdata, as_series=as_series
        )

    def fixef(self, type: str = "level") -> Dict[str, pd.Series]:  # noqa: A002
        """Estimated unit effects of a ``method='fe'`` fit.

        Parameters
        ----------
        type : {'level', 'dmean', 'dfirst'}, default 'level'
            ``'level'`` is ``ybar_i - xbar_i'b``, R ``plm::fixef`` (its
            default ``type='level'``). ``'dmean'`` subtracts their mean over
            the observations, so the effects average to zero over the rows:
            Stata ``predict u`` after ``xtreg, fe`` (the constant it reports
            is ``model_info['constant']``) and ``plm::fixef(type='dmean')``.
            ``'dfirst'`` subtracts the effect of the first unit and leaves
            that unit out: the coefficients of the unit dummies in a
            regression with an intercept, ``plm::fixef(type='dfirst')``.

        Returns
        -------
        dict of str to pd.Series
            One Series keyed by the entity column, indexed by its values.

        Examples
        --------
        >>> import numpy as np, pandas as pd
        >>> import statspai as sp
        >>> rng = np.random.default_rng(0)
        >>> d = pd.DataFrame({"id": np.repeat(range(5), 4),
        ...                   "t": np.tile(range(4), 5),
        ...                   "x": rng.normal(size=20)})
        >>> d["y"] = d["id"] + 0.5 * d["x"] + rng.normal(size=20)
        >>> fit = sp.panel(d, "y ~ x", entity="id", time="t", method="fe")
        >>> len(fit.fixef()["id"])
        5
        """
        if self._fe_effects is None:
            if self._method in ("fe", "twoway", "re", "be", "pooled", "fd"):
                raise MethodIncompatibility(
                    "fixef(): unit effects are stored for unweighted "
                    "sp.panel(method='fe') fits on numeric regressors only; "
                    f"this fit has method={self._method!r}.",
                    recovery_hint=(
                        "Refit with method='fe' (no weights), or use "
                        "sp.feols('y ~ x | id', data).fixef()."
                    ),
                    diagnostics={"method": self._method},
                )
            return super().fixef()
        if type not in ("level", "dmean", "dfirst"):
            raise MethodIncompatibility(
                f"type must be 'level', 'dmean' or 'dfirst', got {type!r}."
            )
        effects, counts = self._fe_effects
        if type == "dmean":
            effects = effects - float((effects * counts).sum() / counts.sum())
        elif type == "dfirst":
            effects = (effects - float(effects.iloc[0])).iloc[1:]
        return {str(effects.name): effects.copy()}

    def _stored_design(
        self, diagnostic: str
    ) -> Tuple[pd.DataFrame, str, List[str], str, str]:
        if (
            self._panel_data is None
            or self._dep_var is None
            or self._indep_vars is None
            or self._entity is None
            or self._time is None
        ):
            raise _panel_method_error(
                f"Stored panel design is incomplete — cannot run {diagnostic}.",
                diagnostics={"diagnostic": diagnostic},
                recovery_hint="Run the diagnostic on a PanelResults object "
                "created by sp.panel().",
            )  # pragma: no cover
        return (
            self._panel_data,
            self._dep_var,
            self._indep_vars,
            self._entity,
            self._time,
        )

    # ------------------------------------------------------------------
    # Hausman test: FE vs RE
    # ------------------------------------------------------------------

    def hausman_test(
        self,
        alpha: float = 0.05,
        sigmamore: bool = False,
        efficient: Any = None,
    ) -> Dict[str, Any]:
        """
        Hausman (1978) specification test: FE vs RE.

        Under H0 (RE consistent), both FE and RE are consistent but RE
        is efficient. Under H1, only FE is consistent.

        Parameters
        ----------
        alpha : float, default 0.05
        sigmamore : bool, default False
            Stata's ``hausman fe re, sigmamore``: base both covariance
            matrices on the RE disturbance variance. Use it when the
            classical statistic is negative (``recommendation ==
            "inconclusive"``).
        efficient : PanelResults, optional
            The random-effects fit to compare with (called on a FE result)
            or the fixed-effects fit (called on a RE result). The test is
            then ``sp.hausman(fe, re)``, which is Stata's ``hausman fe re``
            for these two fits, including a RE model with time-invariant
            regressors such as ``educ``.

        Returns
        -------
        dict
            'statistic', 'df', 'pvalue', 'recommendation' ('FE', 'RE' or
            'inconclusive'), 'psd_violation', 'sigmamore', 'interpretation',
            and 're_specification' saying which RE model was used.

        Notes
        -----
        Without ``efficient`` the RE model is refitted on **this** result's
        regressors, so the statistic is Stata's ``hausman fe re`` only when
        your RE model has the same regressors. A RE model that adds
        time-invariant regressors is a different model and gives a different
        statistic (Wooldridge example 14.4: 37.01 here against 26.36 for
        ``hausman fe re``); pass that fit as ``efficient=``.
        """
        if efficient is not None:
            from ..diagnostics.hausman import hausman as _hausman

            own = str(getattr(self, "_method", "") or "").lower()
            if own == "re":
                out = _hausman(efficient, self, sigmamore=sigmamore, alpha=alpha)
            else:
                out = _hausman(self, efficient, sigmamore=sigmamore, alpha=alpha)
            out = dict(out)
            out["re_specification"] = "the RE fit passed as efficient="
            return out
        panel_data, dep_var, indep_vars, entity, time = self._stored_design(
            "Hausman test"
        )
        from .panel_diagnostics import _hausman_from_data

        out = _hausman_from_data(
            panel_data,
            dep_var,
            indep_vars,
            entity,
            time,
            alpha,
            sigmamore=sigmamore,
        )
        out["re_specification"] = (
            "RE refitted on this result's regressors ("
            + ", ".join(indep_vars)
            + "); pass efficient=<your RE fit> to compare with a RE model "
            "that has other regressors"
        )
        return out

    # ------------------------------------------------------------------
    # Breusch-Pagan LM test: Pooled OLS vs RE
    # ------------------------------------------------------------------

    def bp_lm_test(self) -> Dict[str, Any]:
        """
        Breusch-Pagan (1980) Lagrange Multiplier test for random effects.

        Tests H0: Var(alpha_i) = 0 (Pooled OLS is appropriate)
        vs   H1: Var(alpha_i) > 0 (Random Effects needed).

        Returns
        -------
        dict
            'statistic', 'df', 'pvalue', 'recommendation', 'interpretation'
        """
        panel_data, dep_var, indep_vars, entity, time = self._stored_design(
            "BP-LM test"
        )
        from .panel_diagnostics import _bp_lm_test

        return _bp_lm_test(
            panel_data,
            dep_var,
            indep_vars,
            entity,
            time,
        )

    # ------------------------------------------------------------------
    # F-test for entity effects
    # ------------------------------------------------------------------

    def f_test_effects(self) -> Dict[str, Any]:
        """
        F-test for joint significance of entity fixed effects.

        Tests H0: all alpha_i = 0 (entity effects not needed).

        Returns
        -------
        dict
            'statistic', 'df1', 'df2', 'pvalue', 'interpretation'
        """
        panel_data, dep_var, indep_vars, entity, time = self._stored_design("F-test")
        from .panel_diagnostics import _f_test_effects

        return _f_test_effects(
            panel_data,
            dep_var,
            indep_vars,
            entity,
            time,
        )

    # ------------------------------------------------------------------
    # Pesaran CD test for cross-sectional dependence
    # ------------------------------------------------------------------

    def pesaran_cd_test(self) -> Dict[str, Any]:
        """
        Pesaran (2004) CD test for cross-sectional dependence in residuals.

        Returns
        -------
        dict
            'statistic', 'pvalue', 'interpretation'
        """
        if self._lm_result is None:
            raise _panel_method_error(
                "linearmodels result not stored — cannot run CD test.",
                diagnostics={"diagnostic": "pesaran_cd"},
                recovery_hint="Run the diagnostic on a PanelResults object "
                "created by a linearmodels-backed sp.panel() method.",
            )  # pragma: no cover
        panel_data, _, _, entity, time = self._stored_design("Pesaran CD test")
        from .panel_diagnostics import _pesaran_cd

        resids = self._lm_result.resids
        return _pesaran_cd(resids, entity, time, panel_data)

    # ------------------------------------------------------------------
    # Plotting
    # ------------------------------------------------------------------

    def plot(self, type: str = "coef", **kwargs: Any) -> Any:
        """
        Generate panel-specific plots.

        Parameters
        ----------
        type : str
            ``'coef'``      — Coefficient forest plot (default)
            ``'effects'``   — Distribution of entity fixed effects
            ``'residuals'`` — Residual diagnostics (2x2 grid)
            ``'hausman'``   — Visual FE vs RE comparison
        **kwargs
            Passed to the underlying plot function.

        Returns
        -------
        (fig, ax)
        """
        from .panel_plots import plot_coef, plot_effects, plot_hausman, plot_residuals

        if type == "coef":
            return plot_coef(self, **kwargs)
        elif type == "effects":
            return plot_effects(self, **kwargs)
        elif type == "residuals":
            return plot_residuals(self, **kwargs)
        elif type == "hausman":
            return plot_hausman(self, **kwargs)
        else:
            raise _panel_method_error(  # pragma: no cover
                f"Unknown plot type '{type}'. "
                f"Choose from: coef, effects, residuals, hausman",
                diagnostics={"plot_type": type},
                recovery_hint="Use type='coef', 'effects', 'residuals', or "
                "'hausman'.",
            )

    def plot_effects(self, **kwargs: Any) -> Any:
        """Shortcut for ``.plot(type='effects')``. Distribution of entity FE."""
        return self.plot(type="effects", **kwargs)

    def plot_residuals(self, **kwargs: Any) -> Any:
        """Shortcut for ``.plot(type='residuals')``. Residual diagnostics (2x2)."""
        return self.plot(type="residuals", **kwargs)

    def plot_hausman(self, **kwargs: Any) -> Any:
        """Shortcut for ``.plot(type='hausman')``. Visual FE vs RE comparison."""
        return self.plot(type="hausman", **kwargs)

    # ------------------------------------------------------------------
    # Compare with another method
    # ------------------------------------------------------------------

    def compare(self, method: str, **kwargs: Any) -> "PanelCompareResults":
        """
        Re-estimate with a different method and compare side by side.

        Parameters
        ----------
        method : str
            Alternative method to compare against.

        Returns
        -------
        PanelCompareResults
            Side-by-side comparison with diagnostics.
        """
        if (
            self._panel_data is None
            or self._formula is None
            or self._entity is None
            or self._time is None
        ):
            raise _panel_method_error(
                "Stored panel call is incomplete — cannot compare methods.",
                diagnostics={"diagnostic": "compare"},
                recovery_hint="Run compare on a PanelResults object created "
                "by sp.panel().",
            )  # pragma: no cover
        other = panel(
            data=self._panel_data,
            formula=self._formula,
            entity=self._entity,
            time=self._time,
            method=method,
            **kwargs,
        )
        return PanelCompareResults(self, other)


class PanelCompareResults(ResultProtocolMixin):
    """Side-by-side comparison of two panel models.

    Produced by :meth:`PanelResults.compare`. Holds the two fitted models
    and renders a shared coefficient/SE table plus per-model diagnostics
    via :meth:`summary`, or a side-by-side coefficient plot via
    :meth:`plot`.

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np, pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> rows = []
    >>> for i in range(40):
    ...     alpha = rng.normal()
    ...     for t in range(5):
    ...         x1, x2 = rng.normal(), rng.normal()
    ...         y = 1.0 + 0.5 * x1 - 0.3 * x2 + alpha + rng.normal(0, 0.5)
    ...         rows.append({"id": i, "year": t, "y": y, "x1": x1, "x2": x2})
    >>> df = pd.DataFrame(rows)
    >>> r = sp.panel(df, "y ~ x1 + x2", entity="id", time="year", method="fe")
    >>> cmp = r.compare("re")                      # FE vs RE side by side
    >>> isinstance(cmp, sp.PanelCompareResults)
    True
    >>> bool("Panel Comparison" in cmp.summary())
    True
    """

    def __init__(self, model_a: PanelResults, model_b: PanelResults) -> None:
        self.model_a = model_a
        self.model_b = model_b

    def summary(self) -> str:
        name_a = self.model_a.model_info.get("model_type", "Model A")
        name_b = self.model_b.model_info.get("model_type", "Model B")

        all_vars = list(
            dict.fromkeys(
                list(self.model_a.params.index) + list(self.model_b.params.index)
            )
        )

        rows = []
        for var in all_vars:
            coef_a = self.model_a.params.get(var, np.nan)
            se_a = self.model_a.std_errors.get(var, np.nan)
            coef_b = self.model_b.params.get(var, np.nan)
            se_b = self.model_b.std_errors.get(var, np.nan)
            rows.append(
                {
                    "Variable": var,
                    f"{name_a} coef": coef_a,
                    f"{name_a} SE": se_a,
                    f"{name_b} coef": coef_b,
                    f"{name_b} SE": se_b,
                }
            )

        df_cmp = pd.DataFrame(rows).set_index("Variable")

        lines = ["=" * 78, f"  Panel Comparison: {name_a} vs {name_b}", "=" * 78, ""]
        lines.append(df_cmp.to_string(float_format="%.4f"))
        lines.append("")

        # Diagnostics
        for label, model in [(name_a, self.model_a), (name_b, self.model_b)]:
            r2 = model.diagnostics.get("R-squared", np.nan)
            nobs = model.data_info.get("nobs", "?")
            lines.append(f"  {label}: R² = {r2:.4f}, N = {nobs}")
        lines.append("=" * 78)
        return "\n".join(lines)

    def plot(self, variables: Optional[List[str]] = None, **kwargs: Any) -> Any:
        """
        Side-by-side coefficient comparison plot.

        Returns
        -------
        (fig, ax)
        """
        from .panel_plots import plot_compare

        name_a = self.model_a.model_info.get("model_type", "Model A")
        name_b = self.model_b.model_info.get("model_type", "Model B")
        return plot_compare(
            {name_a: self.model_a, name_b: self.model_b},
            variables=variables,
            **kwargs,
        )

    def __repr__(self) -> str:
        name_a = self.model_a.model_info.get("model_type", "A")
        name_b = self.model_b.model_info.get("model_type", "B")
        return f"<PanelCompareResults: {name_a} vs {name_b}>"

    def __str__(self) -> str:
        return self.summary()


# ======================================================================
# Main entry point
# ======================================================================

_METHOD_ALIASES = {
    "fe": "fe",
    "fixed_effects": "fe",
    "within": "fe",
    "re": "re",
    "random_effects": "re",
    "be": "be",
    "between": "be",
    "mle": "mle",
    "re_mle": "mle",
    "fd": "fd",
    "first_difference": "fd",
    "pooled": "pooled",
    "pols": "pooled",
    "twoway": "twoway",
    "two_way": "twoway",
    "twfe": "twoway",
    "mundlak": "mundlak",
    "cre": "mundlak",
    "correlated_re": "mundlak",
    "chamberlain": "chamberlain",
    "ab": "ab",
    "arellano_bond": "ab",
    "diff_gmm": "ab",
    "system": "system",
    "ah": "ah",
    "anderson_hsiao": "ah",
    "blundell_bond": "system",
    "sys_gmm": "system",
}

_LINEARMODELS_METHODS = {"fe", "re", "be", "fd", "pooled", "twoway"}
_GMM_METHODS = {"ab", "system", "ah"}
_CRE_METHODS = {"mundlak", "chamberlain"}
# methods that fit on deviations when a regressor is far from zero
_ORIGIN_METHODS = ("re", "be", "pooled", "fd", "mle", *_CRE_METHODS)


# ======================================================================
# balance_panel — keep only units observed in all time periods
# ======================================================================


@accepts_aliases(id="entity")
def balance_panel(
    data: pd.DataFrame,
    entity: str,
    time: str,
) -> pd.DataFrame:
    """
    Balance a panel by keeping only units observed in every time period.

    Parameters
    ----------
    data : pd.DataFrame
        Panel data in long format.
    entity : str
        Entity (unit) identifier column.
    time : str
        Time period column.

    Returns
    -------
    pd.DataFrame
        Balanced panel (same column order, sorted by entity then time).

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np, pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> rows = []
    >>> for i in range(5):
    ...     for t in range(4):
    ...         if i == 3 and t == 2:
    ...             continue  # drop one obs -> unbalanced
    ...         rows.append({"id": i, "year": t, "y": rng.normal()})
    >>> df = pd.DataFrame(rows)
    >>> df.groupby("id")["year"].count().tolist()
    [4, 4, 4, 3, 4]
    >>> balanced = sp.balance_panel(df, entity="id", time="year")
    >>> int(balanced.groupby("id")["year"].count().nunique())  # all same count
    1
    >>> balanced["id"].nunique()  # the short unit is dropped
    4
    """
    all_periods = data[time].nunique()
    counts = data.groupby(entity)[time].transform("nunique")
    balanced = data.loc[counts == all_periods].sort_values([entity, time])
    return balanced.reset_index(drop=True)


def _expand_formula_terms(
    indep: str, data: pd.DataFrame, formula: str
) -> Tuple[List[str], pd.DataFrame, Dict[str, str]]:
    """Regressor names of a panel formula, with ``C(g)``, ``I(...)`` and
    interaction terms built as columns.

    A formula of plain column names is split and returned with the data it
    came with. Anything else is expanded with the rules ``sp.regress`` and
    ``sp.iv`` use (treatment coding, the lowest level omitted) on a copy of
    the data, in columns the formula parser can read back (``g[2]``,
    ``I[x ** 2]``). The third value maps those column names to patsy's
    labels (``C(g)[T.2]``, ``I(x ** 2)``), which the result reports.
    """
    from ..regression.iv import _PLAIN_NAME, _safe_term_name, _top_level_terms

    terms = _top_level_terms(indep)

    def plain(term: str) -> bool:
        return term in data.columns or bool(_PLAIN_NAME.match(term.replace(" ", "")))

    if all(plain(t) for t in terms):
        return terms, data, {}

    from patsy import NAAction, dmatrix

    from ..core.utils import (
        _coerce_string_extension_dtypes,
        formula_eval_env,
        r_formula_idioms,
        raise_if_formula_names_missing,
    )

    build = [t for t in terms if not plain(t)]
    frame = _coerce_string_extension_dtypes(
        data, "1 + " + r_formula_idioms(" + ".join(build))
    ).copy()
    if not frame.index.is_unique:
        frame = frame.reset_index(drop=True)
    try:
        design = dmatrix(
            "1 + " + r_formula_idioms(" + ".join(build)),
            frame,
            eval_env=formula_eval_env(),
            return_type="dataframe",
            NA_action=NAAction(on_NA="drop"),
        )
    except Exception as exc:
        raise_if_formula_names_missing(" + ".join(build), frame, exc)
        raise _panel_method_error(
            f"Could not build the formula term(s) {build!r}: {exc}",
            diagnostics={"formula": formula},
            recovery_hint="Check the column names inside C(...) / I(...).",
        ) from exc
    built: Dict[str, List[str]] = {t: [] for t in build}
    labels: Dict[str, str] = {}
    slices = design.design_info.term_name_slices
    for term_name, where in slices.items():
        if term_name == "Intercept":
            continue
        for col in design.columns[where]:
            safe = _safe_term_name(str(col))
            # rows with a missing value stay missing and leave the
            # estimation sample with the other incomplete rows
            frame[safe] = design[col].reindex(frame.index)
            built.setdefault(term_name, []).append(safe)
            if safe != str(col):
                labels[safe] = str(col)
    names: List[str] = []
    ordered = list(slices)
    cursor = [n for n in ordered if n != "Intercept"]
    for term in terms:
        if plain(term):
            names.append(term)
        elif cursor:
            names.extend(built.get(cursor.pop(0), []))
    # terms patsy split further (``a*b``) leave names behind; keep them all
    for leftover in cursor:
        names.extend(built.get(leftover, []))
    seen: Dict[str, None] = {}
    for name in names:
        seen.setdefault(name, None)
    return list(seen), frame, labels


def panel(
    data: pd.DataFrame,
    formula: str,
    entity: str,
    time: str,
    method: str = "fe",
    robust: str = "nonrobust",
    cluster: Optional[Union[str, List[str], Tuple[str, str]]] = None,
    weights: Optional[str] = None,
    alpha: float = 0.05,
    balance: bool = False,
    lags: int = 1,
    gmm_lags: Tuple[int, Optional[int]] = (2, None),
    twostep: bool = False,
    vce: Optional[str] = None,
    conley_lat: Optional[str] = None,
    conley_lon: Optional[str] = None,
    conley_cutoff: Optional[float] = None,
    wild_reps: int = 999,
    wild_weight_type: str = "rademacher",
    seed: Optional[int] = None,
    ssc: Optional[str] = None,
    weights_as: Optional[str] = None,
    constant: bool = False,
    dk_lags: Optional[int] = None,
    random_method: Optional[str] = None,
    effect: str = "individual",
    iterate: bool = False,
    cre_estimator: Literal["gls", "minimum_distance"] = "gls",
) -> PanelResults:
    """Public ``sp.panel`` entry point — see ``_dispatch_panel_impl``
    for the full docstring on methods and parameters.

    Thin wrapper around the multi-branch dispatcher (FE / RE / BE /
    FD / pooled / twoway / CRE / GMM) that attaches a
    :class:`Provenance` record to the returned result so downstream
    ``replication_pack`` / Quarto appendix / table footers can pick
    up the call (function name, args, data hash) without each
    individual panel backend having to opt in. The dispatcher itself
    lives in :func:`_dispatch_panel_impl`.
    """
    from ..core._agent_summary import declaring_weights_as, resolve_weights_as

    weights_as = resolve_weights_as(
        weights_as, has_weights=weights is not None, native="analytic", entry="sp.panel"
    )
    if (
        weights_as == "sampling"
        and cluster is None
        and vce is None
        and str(robust).lower() == "nonrobust"
    ):
        robust = "robust"
    with declaring_weights_as(weights_as):
        _result = _dispatch_panel_impl(
            data=data,
            formula=formula,
            entity=entity,
            time=time,
            method=method,
            robust=robust,
            cluster=cluster,
            weights=weights,
            alpha=alpha,
            balance=balance,
            lags=lags,
            gmm_lags=gmm_lags,
            twostep=twostep,
            vce=vce,
            conley_lat=conley_lat,
            conley_lon=conley_lon,
            conley_cutoff=conley_cutoff,
            wild_reps=wild_reps,
            wild_weight_type=wild_weight_type,
            seed=seed,
            ssc=ssc,
            constant=constant,
            dk_lags=dk_lags,
            random_method=random_method,
            effect=effect,
            iterate=iterate,
            cre_estimator=cre_estimator,
        )
    _panel_design_checks(_result, data, formula, entity, time, method, robust, cluster)
    _result = _public_term_labels(_result)
    try:
        from ..output._lineage import attach_provenance as _attach_prov

        _attach_prov(
            _result,
            function="sp.panel",
            params={
                "formula": formula,
                "entity": entity,
                "time": time,
                "method": method,
                "robust": robust,
                "cluster": cluster,
                "weights": weights,
                "alpha": alpha,
                "balance": balance,
                "lags": lags,
                "gmm_lags": list(gmm_lags),
                "twostep": twostep,
                "vce": vce,
                "conley_lat": conley_lat,
                "conley_lon": conley_lon,
                "conley_cutoff": conley_cutoff,
                "ssc": ssc,
                "constant": constant,
                "dk_lags": dk_lags,
                "random_method": random_method,
                "effect": effect,
                "iterate": iterate,
                "cre_estimator": cre_estimator,
            },
            data=data,
            overwrite=False,
        )
    except Exception:  # pragma: no cover
        pass
    return _result


def _carry_term_labels(result: _ResultT, labels: Dict[str, str]) -> _ResultT:
    """Keep the formula's display labels on ``result`` for ``panel()``."""
    merged = dict(getattr(result, "_term_labels", None) or {})
    merged.update(labels)
    try:
        setattr(result, "_term_labels", merged)
    except AttributeError:  # pragma: no cover - foreign result types
        pass
    return result


def _public_term_labels(result: _ResultT) -> _ResultT:
    """Report patsy's labels and ``Intercept`` (``sp.regress``'s names).

    Inside ``sp.panel`` the regressors are columns the formula parser can
    read back (``year[82]``, ``I[exper ** 2]``) and linearmodels calls the
    constant ``const``; the result shows ``C(year)[T.82]``, ``I(exper **
    2)`` and ``Intercept``. The old labels keep answering on ``params``
    (deprecated, see :mod:`statspai.core._term_names`).
    """
    from ..core._term_names import INTERCEPT, relabel_terms

    mapping = dict(getattr(result, "_term_labels", None) or {})
    mapping.setdefault(_FD_CONSTANT, INTERCEPT)
    return relabel_terms(result, mapping, "sp.panel")


def _dispatch_panel_impl(
    data: pd.DataFrame,
    formula: str,
    entity: str,
    time: str,
    method: str = "fe",
    robust: str = "nonrobust",
    cluster: Optional[Union[str, List[str], Tuple[str, str]]] = None,
    weights: Optional[str] = None,
    alpha: float = 0.05,
    balance: bool = False,
    # Dynamic panel (AB/System GMM) options
    lags: int = 1,
    gmm_lags: Tuple[int, Optional[int]] = (2, None),
    twostep: bool = False,
    # Extended SE menu (bias-reduced / spatial-HAC / wild) on the within design
    vce: Optional[str] = None,
    conley_lat: Optional[str] = None,
    conley_lon: Optional[str] = None,
    conley_cutoff: Optional[float] = None,
    wild_reps: int = 999,
    wild_weight_type: str = "rademacher",
    seed: Optional[int] = None,
    ssc: Optional[str] = None,
    constant: bool = False,
    dk_lags: Optional[int] = None,
    random_method: Optional[str] = None,
    effect: str = "individual",
    iterate: bool = False,
    cre_estimator: Literal["gls", "minimum_distance"] = "gls",
) -> PanelResults:
    """
    Unified panel regression with Stata-style syntax.

    Parameters
    ----------
    data : pd.DataFrame
        Panel data (long format).
    formula : str
        Regression formula: ``"y ~ x1 + x2"``.
    entity : str
        Entity (individual/unit) identifier column.
    time : str
        Time period column.
    method : str, default 'fe'
        Estimation method:

        **Static models** (via linearmodels):

        - ``'fe'``          Fixed Effects (within estimator)
        - ``'re'``          Random Effects (GLS)
        - ``'be'``          Between estimator (``nobs`` is the number of
          groups, as in R ``plm``; Stata's ``e(N)``, the number of rows, is
          ``model_info['n_rows']``; see Notes)
        - ``'mle'``         Random Effects by Gaussian maximum likelihood
          (Stata ``xtreg, mle``; native). Standard errors from the observed
          information of the full likelihood; ``model_info`` carries
          ``sigma_u``, ``sigma_e``, ``rho``, the log likelihood and the
          likelihood-ratio test of ``sigma_u = 0``. ``robust='robust'`` or
          ``cluster=`` (the entity, or a column constant within each unit)
          gives the sandwich of the panel scores with ``G/(G-1)``, Stata's
          ``xtreg, mle vce(robust)`` / ``vce(cluster)``; ``sigma_u`` and
          ``sigma_e`` SEs follow by the delta method.
        - ``'fd'``          First Differences: OLS of ``D.y`` on ``D.x``
          without a constant, differences taken between consecutive periods
          of a unit whatever the order of the rows (Stata ``regress D.y D.x,
          nocons``). The periods are the distinct values of ``time`` in
          ``data`` as passed in, so a period that listwise deletion removes
          (a regressor missing in one year for every unit) still separates
          its neighbours; when ``data`` carries an ``sp.xtset`` declaration
          of the same time variable its ``delta`` is the step instead.
          Across a gap inside a unit no difference is formed, and a warning
          says so: R ``plm(model='fd')`` differences adjacent rows instead
          and also adds an intercept.
        - ``'pooled'``      Pooled OLS
        - ``'twoway'``      Two-way FE (entity + time effects)

        **Correlated Random Effects**:

        - ``'mundlak'``     Mundlak (1978): RE + group means of X
        - ``'chamberlain'`` Chamberlain (1982)
          [@chamberlain1982multivariate]: the unit effect is projected on
          the regressors of every period, so ``x_i1 ... x_iT`` enter as
          time-invariant regressors (``_lambda_x_t<period>``) next to
          ``x_it``. The slope of ``x`` is the within estimate. Balanced
          panels only (``balance=True`` keeps the complete units), as R
          ``plm::piest``; see ``cre_estimator``. Up to StatsPAI 1.67 this
          name fitted a slope for each period instead.

        **Dynamic panel GMM**:

        - ``'ab'``          Arellano-Bond (difference GMM)
        - ``'system'``      Blundell-Bond (system GMM)

    robust : str, default 'nonrobust'
        Standard errors: ``'nonrobust'``, ``'robust'`` (HC1), ``'kernel'``,
        ``'driscoll-kraay'``.
    dk_lags : int, optional
        Truncation lag of the Bartlett kernel for ``robust='driscoll-kraay'``
        (``'kernel'``), Stata's ``xtscc, lag(#)``: autocovariances of the
        period score sums up to this lag enter with weight
        ``1 - j / (dk_lags + 1)``. Left out, the plug-in
        ``floor(4 (T/100)^(2/9))`` is used, the default of ``xtscc`` and of
        linearmodels. The scaling is linearmodels' (``N / (N - K)`` with the
        unit effects counted in ``K``); ``ssc='stata'`` gives ``xtscc``'s
        ``T/(T-1) * (N-1)/(N-K)`` and t(T - 1) for ``method='pooled'`` and
        ``'fe'``. Refused with any other ``robust``.
    cluster : str, optional
        Cluster variable: ``'entity'``, ``'time'``, ``'twoway'`` (two-way
        clustering by entity and time), or the name of any column.
    weights : str, optional
        Analytic-weight column (WLS). Supported for ``'fe'``, ``'twoway'``
        and ``'pooled'``, where it matches ``sp.feols(weights=)``; other
        methods raise ``MethodIncompatibility``.
    weights_as : {'analytic', 'sampling'}, optional
        What the weights are. ``'analytic'`` (Stata ``[aw=]``) is what
        ``weights=`` alone already means. ``'sampling'`` (Stata ``[pw=]``)
        gives the same coefficients with the heteroskedasticity-robust
        variance, unless ``robust=``, ``vce=`` or ``cluster=`` asks for
        another. Saying which also silences the warning about dispersed
        weights under the classical variance. ``'frequency'`` is refused.
    alpha : float, default 0.05
        Significance level.
    balance : bool, default False
        If True, drop units not observed in every time period before
        estimation (equivalent to R's ``make.pbalanced()``).
    lags : int, default 1
        Number of AR lags (for dynamic panel methods ``'ab'``/``'system'``).
    gmm_lags : tuple, default (2, None)
        GMM instrument lag range (for ``'ab'``/``'system'``).
    twostep : bool, default False
        Two-step GMM (for ``'ab'``/``'system'``).
    ssc : {'stata', 'fixest', 'linearmodels', 'none'}, optional
        Small-sample convention for the standard errors. The default
        (``None``) is ``'stata'`` wherever it is defined and differs from
        linearmodels' scaling (one-way clustering, ``robust='robust'`` after
        ``fe`` / ``twoway`` / ``re``, the random-effects family), and
        linearmodels' scaling elsewhere, where the two give the same number
        or Stata has no counterpart. Before 1.42 the default was
        linearmodels' throughout; ``'linearmodels'`` keeps those numbers.
        ``cre_estimator='minimum_distance'`` uses ``'none'`` (see there).
        ``'stata'`` reproduces the command each method corresponds to --
        ``xtreg, fe`` / ``xtreg ... i.t, fe`` / ``regress`` /
        ``regress D.y D.x, nocons`` / ``xtreg, re`` / ``xtreg, be`` --
        including ``G/(G-1)*(N-1)/(N-K)`` for clusters,
        t(G-1) (z for RE), and Stata's rule that ``vce(robust)`` after
        ``xtreg`` clusters on the panel variable (``areg`` counting when the
        cluster does not nest the unit). ``'fixest'`` reproduces R
        ``fixest`` default ``ssc()`` for ``fe`` / ``twoway`` / ``pooled`` /
        ``fd``. ``'none'`` applies no small-sample factor: CR0 for
        clusters, HC0 for ``robust='robust'`` (no clustering), t(N - K)
        -- R ``plm``'s ``vcovHC`` default read by ``lmtest::coeftest``.
        Coefficients are unchanged. Pinned against Stata 18 and
        fixest 0.14 in ``tests/reference_parity/test_panel_ssc_stata_parity.py``.
    vce : str, optional
        Extended SE menu on the entity-within design (``method='fe'`` only,
        same canonical keyword as ``sp.regress`` / ``sp.feols``):

        - ``'CR2'`` / ``'CR3'`` / ``'jackknife'`` — Pustejovsky-Tipton (2018)
          bias-reduced cluster-robust (requires ``cluster=``), equal to the
          regression on entity dummies (R ``clubSandwich``, Stata
          ``vce(hc2 clustvar)``) also when entities are not nested in the
          clusters.
        - ``'conley'`` — Conley spatial HAC (requires
          ``conley_lat=/conley_lon=/conley_cutoff=``; Stata ``acreg``
          planar-distance convention).
        - ``'wild'`` — WCR wild cluster bootstrap
          (Cameron-Gelbach-Miller 2008; requires ``cluster=``). Point
          estimates and CR1 SEs stand; p-values / CIs come from the
          bootstrap.

        Two-way clustering is spelled ``cluster=['a', 'b']`` (CGM 2011).
    conley_lat, conley_lon : str, optional
        Coordinate columns (decimal degrees) for ``vce='conley'``.
    conley_cutoff : float, optional
        Conley distance cutoff in km for ``vce='conley'``.
    wild_reps : int, default 999
        Bootstrap replications for ``vce='wild'``.
    wild_weight_type : str, default 'rademacher'
        Wild weight distribution (``'rademacher'``, ``'webb'``, ``'mammen'``).
    seed : int, optional
        RNG seed for ``vce='wild'``.
    constant : bool, default False
        ``method='fd'`` only: estimate an intercept in the differenced
        equation, Stata's ``regress D.y D.x`` (without it the fit is
        ``regress D.y D.x, nocons``). The intercept is the coefficient
        ``const``; in levels it is a linear time trend. Wooldridge's
        first-difference equations (chapter 13) include it.
    random_method : {'swar', 'amemiya', 'walhus', 'nerlove', 'sa', 'imle'}, optional
        ``method='re'`` only: the estimator of the variance components, R
        ``plm(model='random', random.method=)``. Left out, the components
        are Stata's ``xtreg, re`` (Swamy-Arora; on an unbalanced panel
        Stata's and plm's Swamy-Arora differ). ``'sa'`` is Stata's
        ``xtreg, re sa`` (the Baltagi-Chang Swamy-Arora; one-way only),
        which equals ``'swar'`` on a balanced panel. ``'swar'`` is plm's
        Swamy-Arora (the quadratic unbiased form on an unbalanced panel),
        ``'amemiya'`` uses the residuals of the within slopes,
        ``'walhus'`` (Wallace-Hussain) those of pooled OLS, ``'nerlove'``
        the variance of the estimated fixed effects. ``'walhus'``,
        ``'amemiya'`` and ``'nerlove'`` do not need the between regression,
        so they work with fewer units than regressors plus two. A negative
        variance is set to zero with a warning. Matches plm 2.6.7 on
        balanced and unbalanced panels (coefficients, components, theta
        and classical SEs); with ``ssc='none'`` and ``cluster='entity'``
        the SEs are plm's ``vcovHC``. ``'imle'`` takes the components that
        maximise the Gaussian likelihood (one-way or two-way; R
        ``lme4::lmer(y ~ x + (1|id) + (1|time), REML=FALSE)``); the
        coefficients are those of ``method='mle'`` in the one-way model, and
        the standard errors are GLS ones at the estimated components.
    effect : {'individual', 'twoways'}, default 'individual'
        ``method='re'`` only: ``'twoways'`` adds a random time effect, R
        ``plm(model='random', effect='twoways')``. The variance components
        follow ``random_method`` (``'swar'`` when it is left out);
        ``model_info`` gains ``sigma_lambda`` and ``theta`` becomes
        ``{'id', 'time', 'total'}``. On an unbalanced panel the components
        are the quadratic unbiased estimators compared by Baltagi, Song and
        Jung [@baltagi2002comparative] and the GLS step inverts the exact
        covariance; components (``'nerlove'`` apart) and coefficients match
        plm 2.6.7, whose *standard errors* are there divided by ``sigma_e``
        once too often and are not followed. Stata has no two-way
        random-effects ``xtreg``.
    iterate : bool, default False
        ``method='re'`` only: recompute the components from the GLS
        residuals, refit, and repeat until they stop moving
        (``random_method`` as start and rule, ``'swar'`` when it is left
        out). On a balanced one-way panel iterated ``'walhus'`` and
        ``'amemiya'`` end at the maximum likelihood estimates
        [@breusch1987maximum] and iterated ``'swar'``, which corrects for the
        degrees of freedom of the coefficients, at the restricted maximum
        likelihood ones (two-way panels too). ``model_info['re_iterations']``
        counts the steps.
    cre_estimator : {'gls', 'minimum_distance'}, default 'gls'
        ``method='chamberlain'`` only. ``'gls'`` is random-effects GLS with
        the regressors of every period added (Stata ``xtreg, re`` with these
        columns). ``'minimum_distance'`` regresses the outcome of each
        period on the regressors of all periods and finds the common slope
        and projection closest to those T regressions in the metric of the
        inverse of their variance (R ``plm::piest``). It has an intercept
        for each period (``model_info['period_intercepts']``), so it allows
        for period effects, and it is efficient when the errors are
        correlated over time. ``robust='nonrobust'`` takes that variance
        with errors homoskedastic across units, ``robust='robust'`` (or
        ``cluster='entity'``) without; here ``robust`` therefore also
        changes the coefficients, as ``plm::piest(robust=)`` does. The
        minimised distance is the chi-square test of the common slope and
        projection, ``diagnostics['Minimum distance chi2']``, and
        ``data_info['pi']`` the matrix of the T regressions. For the
        standard errors and the test the variance is evaluated again at the
        restricted residuals, as plm does (``ssc='none'``, the default
        here). ``ssc='stata'`` keeps the one of the weight, which gives the
        standard errors and the J statistic of a Stata ``gmm`` fit of the
        same moments; its test rejects a true model too often unless there
        are many units per restriction. The coefficients are the same. The
        weight is estimated, so the standard errors are too small when there
        are few units, and a warning says so: with ``robust='robust'`` below
        ten units for each entry of ``data_info['pi']``, otherwise when the
        units less the projection columns are fewer than ten times ``T - 1``.

    Returns
    -------
    PanelResults
        Results with built-in panel diagnostics:
        ``.hausman_test()``, ``.bp_lm_test()``, ``.f_test_effects()``,
        ``.pesaran_cd_test()``, ``.compare(method)``.

    Notes
    -----
    After ``method='be'``, ``nobs`` (and ``data_info['nobs']``) is the
    number of groups: the between regression has one observation per unit
    and its degrees of freedom count units. Stata's ``xtreg, be`` reports
    the row count as ``e(N)`` and the group count as ``e(N_g)``; those two
    are ``model_info['n_rows']`` and ``model_info['n_groups']``, and the
    summary prints both. ``nobs`` counts groups on purpose, as R ``plm``'s
    ``nobs()`` does for ``model='between'``.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> n_id, n_t = 60, 6
    >>> ids = np.repeat(np.arange(n_id), n_t)
    >>> alpha_i = rng.normal(size=n_id)[ids]
    >>> edu = rng.normal(12, 2, n_id * n_t) + alpha_i
    >>> exp = rng.normal(10, 3, n_id * n_t)
    >>> wage = (1.0 + 0.08 * edu + 0.05 * exp + alpha_i
    ...         + rng.normal(0, 0.5, n_id * n_t))
    >>> df = pd.DataFrame({"id": ids, "year": np.tile(np.arange(2010, 2016), n_id),
    ...                    "wage": wage, "edu": edu, "exp": exp})
    >>>
    >>> # Fixed Effects
    >>> r = sp.panel(df, "wage ~ edu + exp", entity='id', time='year')
    >>> r.params.round(2).to_dict()
    {'edu': 0.08, 'exp': 0.05}
    >>>
    >>> # Two-way FE (entity + time)
    >>> r = sp.panel(df, "wage ~ edu + exp", entity='id', time='year',
    ...              method='twoway')
    >>>
    >>> # Mundlak / Correlated RE
    >>> r = sp.panel(df, "wage ~ edu + exp", entity='id', time='year',
    ...              method='mundlak')
    >>>
    >>> # Arellano-Bond dynamic panel
    >>> r = sp.panel(df, "wage ~ edu + exp", entity='id', time='year',
    ...              method='ab', lags=1)
    >>> list(r.params.index)
    ['L1.wage', 'edu', 'exp']
    >>>
    >>> # System GMM (Blundell-Bond)
    >>> r = sp.panel(df, "wage ~ edu + exp", entity='id', time='year',
    ...              method='system', lags=1, twostep=True)
    >>>
    >>> # Two-way clustered SE
    >>> r = sp.panel(df, "wage ~ edu + exp", entity='id', time='year',
    ...              method='fe', cluster='twoway')
    >>>
    >>> # Diagnostics on result
    >>> haus = r.hausman_test()     # FE vs RE
    >>> lm = r.bp_lm_test()         # Pooled vs RE
    >>> ftest = r.f_test_effects()  # Joint significance of FE
    >>> sorted(ftest)[:3]
    ['df1', 'df2', 'interpretation']
    >>> cmp = r.compare('re')       # Side-by-side comparison

    See Also
    --------
    xtabond : Standalone Arellano-Bond / Blundell-Bond estimator.
    hausman_test : Standalone Hausman test.
    """
    # --- Resolve method alias ---
    data = _require_panel_dataframe(data)
    # robust=True / False, as sp.regress and most estimators accept them
    if robust is True:
        robust = "robust"
    elif robust is False or robust is None:
        robust = "nonrobust"
    if not isinstance(method, str):
        raise _panel_method_error(
            f"method must be a string, got {type(method).__name__}.",
            diagnostics={"method": repr(method)},
            recovery_hint="Pass method='fe', 're', 'pooled', or another "
            "supported panel method.",
        )
    method_key = method.lower().replace("-", "_").replace(" ", "_")
    if method_key not in _METHOD_ALIASES:
        valid = sorted(set(_METHOD_ALIASES.keys()))
        raise _panel_method_error(
            f"method must be one of {valid}, got '{method}'",
            diagnostics={"method": method, "valid_methods": valid},
            recovery_hint="Choose one of the supported panel estimators.",
        )
    canonical = _METHOD_ALIASES[method_key]
    if constant and canonical != "fd":
        raise _panel_method_error(
            f"constant=True applies to method='fd' only (got {method!r}); the "
            "other methods choose their constant themselves.",
            diagnostics={"method": canonical, "constant": constant},
            recovery_hint="Drop constant=, or use method='fd'.",
        )
    random_method, effect = _resolve_re_variant(
        random_method, effect, canonical, iterate
    )
    if cre_estimator not in CRE_ESTIMATORS:
        raise _panel_method_error(
            f"sp.panel: cre_estimator={cre_estimator!r} is not one of "
            f"{list(CRE_ESTIMATORS)}.",
            diagnostics={"cre_estimator": cre_estimator},
            recovery_hint="Pass 'gls' or 'minimum_distance' (with "
            "method='chamberlain').",
        )
    if cre_estimator != "gls" and canonical != "chamberlain":
        raise _panel_method_error(
            "sp.panel: cre_estimator= chooses the estimator of "
            f"method='chamberlain'; method={canonical!r} does not use it.",
            diagnostics={"method": canonical, "cre_estimator": cre_estimator},
            recovery_hint="Use method='chamberlain', or drop cre_estimator=.",
        )

    # --- Parse formula ---
    if not isinstance(formula, str) or "~" not in formula:
        raise _panel_method_error(
            "Formula must contain '~'",
            diagnostics={"formula": repr(formula)},
            recovery_hint="Use a formula like 'y ~ x1 + x2'.",
        )
    dep, indep = formula.split("~", 1)
    dep_var = dep.strip()
    indep_vars, data, term_labels = _expand_formula_terms(indep, data, formula)
    if dep_var and dep_var not in data.columns:
        # a transformed outcome, ``np.log(y) ~ ...``, built as a column
        from ..core.utils import evaluate_formula_expression
        from ..regression.iv import _safe_term_name

        if not data.index.is_unique:
            data = data.reset_index(drop=True)
        built = _safe_term_name(dep_var)
        data = data.assign(**{built: evaluate_formula_expression(dep_var, data)})
        dep_var = built

    dep_var = _require_panel_column(data, dep_var, "dependent variable")
    indep_vars = [_require_panel_column(data, col, "regressor") for col in indep_vars]
    entity = _require_panel_column(data, entity, "entity")
    time = _require_panel_column(data, time, "time")

    # --- Balance panel if requested ---
    # (method='chamberlain' balances the complete rows itself: a unit with a
    # missing regressor in one period is not a complete unit)
    if balance and canonical != "chamberlain":
        n_units = data[entity].nunique()
        n_periods = data[time].nunique()
        data = balance_panel(data, entity=entity, time=time)
        if len(data) == 0:
            raise DataInsufficient(  # pragma: no cover
                f"balance=True dropped all units: none of the {n_units} "
                f"entities appear in all {n_periods} time periods. "
                "Check data or set balance=False.",
                recovery_hint="Inspect panel balance or rerun with " "balance=False.",
                diagnostics={"n_units": n_units, "n_periods": n_periods},
                alternative_functions=_PANEL_ALTERNATIVES,
            )

    # --- Regressors far from zero ---
    # A timestamp squared in the normal equations leaves no digits for its
    # slope. The constant (or the differencing) takes up the mean, so the fit
    # runs on deviations and the constant is put back in the units of the
    # data. fe / twoway do the same inside _fit_linearmodels, where the
    # effects take up the mean.
    if canonical in _ORIGIN_METHODS:
        moved, origin = _shift_origin(data[indep_vars])
        if origin:
            keys = {"entity": entity, "time": time}
            for name, column in (
                ("weights", weights),
                ("conley_lat", conley_lat),
                ("conley_lon", conley_lon),
                ("cluster", cluster),
            ):
                if isinstance(column, str) and column in data.columns:
                    keys[name] = column
            # a column that is a regressor and a key as well keeps its values
            # as the key
            held = {c: f"_key_{c}" for c in keys.values() if c in origin}
            work = data.assign(
                **{held[c]: data[c] for c in held}, **{c: moved[c] for c in origin}
            )
            fit_keys: Dict[str, Any] = {
                "weights": weights,
                "conley_lat": conley_lat,
                "conley_lon": conley_lon,
                "cluster": cluster,
                **{name: held.get(c, c) for name, c in keys.items()},
            }
            if isinstance(cluster, (list, tuple)):
                columns = [held.get(c, c) for c in cluster]
                fit_keys["cluster"] = (
                    tuple(columns) if isinstance(cluster, tuple) else columns
                )
            result = _dispatch_panel_impl(
                work,
                dep_var + " ~ " + " + ".join(indep_vars),
                method=method,
                robust=robust,
                alpha=alpha,
                balance=balance,
                vce=vce,
                conley_cutoff=conley_cutoff,
                wild_reps=wild_reps,
                wild_weight_type=wild_weight_type,
                seed=seed,
                ssc=ssc,
                constant=constant,
                dk_lags=dk_lags,
                random_method=random_method,
                effect=effect,
                iterate=iterate,
                cre_estimator=cre_estimator,
                **fit_keys,
            )
            _restore_origin(result, origin, indep_vars, data, canonical)
            result._entity, result._time = entity, time
            result._formula = formula
            result.model_info["formula"] = formula
            for name in ("cluster", "weights"):
                if name in keys and result.model_info.get(name) is not None:
                    result.model_info[name] = keys[name]
            return _carry_term_labels(result, term_labels)

    # --- Between estimator: one row per unit, conventional SEs only ---
    if canonical == "be" and cluster is not None:
        raise MethodIncompatibility(
            "sp.panel(method='be') has no clustered standard errors: the "
            "between regression has one row per unit, and Stata's xtreg, be "
            "reports conventional standard errors only.",
            recovery_hint="Drop cluster= for method='be' (robust='robust' "
            "gives heteroskedasticity-robust SEs across units).",
            diagnostics={"method": canonical, "cluster": cluster},
            alternative_functions=_PANEL_ALTERNATIVES,
        )

    # --- Regressors the fixed effects (or first differences) absorb ---
    if canonical in ("fe", "twoway", "fd", "be", "re", "pooled"):
        kept, omitted = _drop_absorbed_regressors(
            data, dep_var, indep_vars, entity, time, canonical
        )
        absorber = (
            "the first differences remove"
            if canonical == "fd"
            else "the fixed effects absorb"
        )
        if canonical in ("be", "re", "pooled") and omitted:
            # Stata: "note: d88 omitted because of collinearity". The
            # between regression runs on unit means, where a period dummy
            # of a balanced panel is a constant.
            if not kept:
                raise MethodIncompatibility(
                    f"sp.panel(method={canonical!r}): every regressor "
                    f"{omitted} is collinear with the constant"
                    + (" in the unit means" if canonical == "be" else "")
                    + ", so no slope is identified.",
                    recovery_hint=(
                        "Use regressors that vary across units."
                        if canonical == "be"
                        else "Use regressors that vary in the sample."
                    ),
                    diagnostics={"omitted": list(omitted), "method": canonical},
                    alternative_functions=_PANEL_ALTERNATIVES,
                )
            warnings.warn(
                f"sp.panel(method={canonical!r}): {omitted} omitted because "
                "of collinearity"
                + (
                    " in the unit means (no variation across units beyond "
                    "the other regressors)."
                    if canonical == "be"
                    else " with the constant and the regressors before them."
                ),
                UserWarning,
                stacklevel=4,
            )
        elif omitted and not kept:
            # Every slope is absorbed. The fit used to go ahead and report
            # the constant linearmodels adds back (the grand mean of y)
            # under the regressor's name (fd: a singular matrix).
            raise MethodIncompatibility(
                f"sp.panel(method={canonical!r}): every regressor {omitted} "
                f"is absorbed ({absorber} them: no variation left within "
                f"{'units and periods' if canonical == 'twoway' else 'units'}"
                "), so no slope is identified.",
                recovery_hint="Use regressors that vary within units, or a "
                "random-effects / correlated-random-effects fit "
                "(method='re' or 'cre') for time-invariant variables.",
                diagnostics={"omitted": list(omitted), "method": canonical},
                alternative_functions=_PANEL_ALTERNATIVES,
            )
        if omitted and kept:
            if canonical in ("fe", "twoway", "fd"):
                warnings.warn(
                    f"sp.panel(method={canonical!r}): {omitted} omitted because "
                    f"{absorber} them (no variation left within "
                    f"{'units and periods' if canonical == 'twoway' else 'units'}"
                    ", or collinear with the other regressors).",
                    UserWarning,
                    stacklevel=4,
                )
            result = _dispatch_panel_impl(
                data,
                dep_var + " ~ " + " + ".join(kept),
                entity=entity,
                time=time,
                method=method,
                robust=robust,
                cluster=cluster,
                weights=weights,
                alpha=alpha,
                balance=False,
                vce=vce,
                conley_lat=conley_lat,
                conley_lon=conley_lon,
                conley_cutoff=conley_cutoff,
                wild_reps=wild_reps,
                wild_weight_type=wild_weight_type,
                seed=seed,
                ssc=ssc,
                random_method=random_method,
                effect=effect,
                iterate=iterate,
            )
            result.model_info["omitted"] = list(omitted)
            result.model_info["formula"] = formula
            return _carry_term_labels(result, term_labels)

    # --- Native extended SE menu on the entity-within design ---
    # Bias-reduced (CR2 / CR3 / jackknife), spatial-HAC (Conley) and two-way
    # cluster SEs are computed on the entity-demeaned (FE-absorbed) design via
    # the validated OLS helpers, with the entity effects' leverage in the
    # adjustment (as ``sp.feols``), so the panel FE row gets the full menu
    # without touching the linearmodels path.
    _vce_l = vce.lower() if isinstance(vce, str) else None
    if _vce_l is not None and _vce_l not in _PANEL_BR_VCE:
        # correctness fix (2026-10): any other value used to fall through
        # and return the classical SE without a word. ``vce='robust'`` gave
        # the same numbers as no option at all, and so did ``vce='nonsense'``.
        raise _panel_method_error(
            f"vce={vce!r} is not a variance option of sp.panel.",
            diagnostics={"vce": vce, "accepted": sorted(_PANEL_BR_VCE)},
            recovery_hint=(
                "vce= selects the extended menu only: "
                + ", ".join(repr(v) for v in sorted(_PANEL_BR_VCE))
                + ". For heteroskedasticity-robust SEs pass robust='robust'; "
                "for cluster-robust SEs pass cluster='<column>'; omit vce= "
                "for the classical SEs."
            ),
        )
    _cluster_is_pair = isinstance(cluster, (list, tuple))
    if ssc is not None and (
        _vce_l in _PANEL_BR_VCE or _cluster_is_pair or canonical in _GMM_METHODS
    ):
        raise _panel_method_error(
            "ssc= applies to the classical panel SEs; the bias-reduced / "
            "spatial / wild / two-way menu and dynamic-panel GMM carry their "
            "own conventions.",
            diagnostics={"ssc": ssc, "vce": vce, "method": canonical},
            recovery_hint="Drop ssc=, or drop vce= / use a static method.",
        )
    if dk_lags is not None and (
        robust not in ("kernel", "driscoll-kraay")
        or canonical in _GMM_METHODS
        or canonical in ("mundlak", "chamberlain")
    ):
        raise _panel_method_error(
            "dk_lags= is the Bartlett lag of robust='driscoll-kraay' for the "
            "static methods (pooled, fe, twoway, re, fd); it has no meaning "
            f"with robust={robust!r}, method={canonical!r}.",
            diagnostics={"dk_lags": dk_lags, "robust": robust, "method": canonical},
            recovery_hint=(
                "Pass robust='driscoll-kraay', or drop dk_lags= (the lags of "
                "a dynamic panel model are lags= / gmm_lags=)."
            ),
        )
    ssc_key = resolve_ssc(ssc, canonical)
    if (
        ssc is None
        and _vce_l not in _PANEL_BR_VCE
        and default_change_applies(canonical, robust, cluster)
    ):
        # 1.42: the default is Stata's convention wherever it is defined and
        # differs from linearmodels'; elsewhere the two are the same number
        # or Stata has no counterpart, and linearmodels' scaling is kept
        ssc_key = "stata"
        if cre_estimator == "minimum_distance":
            # R plm::piest is the reference for this estimator, and the test
            # of the restrictions keeps its size with its variance only
            ssc_key = "none"
    _refuse_unusable_panel_keys(data, entity, time, canonical, cluster, ssc_key)
    if _vce_l in _PANEL_BR_VCE or _cluster_is_pair:
        return _carry_term_labels(
            _panel_bias_reduced(
                data=data,
                dep_var=dep_var,
                indep_vars=indep_vars,
                entity=entity,
                time=time,
                formula=formula,
                method=canonical,
                vce=_vce_l,
                cluster=cluster,
                conley_lat=conley_lat,
                conley_lon=conley_lon,
                conley_cutoff=conley_cutoff,
                weights=weights,
                alpha=alpha,
                wild_reps=wild_reps,
                wild_weight_type=wild_weight_type,
                seed=seed,
            ),
            term_labels,
        )

    # --- Route to estimator ---
    # ``weights=`` is honoured only where the weighted estimator has a
    # reference: the within / two-way / pooled fits are WLS and match
    # ``sp.feols(weights=)`` / R ``fixest`` exactly. linearmodels would accept
    # weights for RE / BE / FD / CRE too, but Stata ``xtreg`` rejects them for
    # RE and there is no reference for the others, so refuse loudly instead of
    # returning an unweighted fit labelled as weighted.
    if weights is not None and canonical not in _WEIGHTED_METHODS:
        raise _panel_method_error(
            f"sp.panel(method={method!r}) does not support weights=.",
            diagnostics={"method": canonical, "weights": weights},
            recovery_hint=(
                "Use method='fe', 'twoway' or 'pooled' with weights=, or "
                "sp.feols('y ~ x | id', weights=...)."
            ),
        )
    if canonical in _GMM_METHODS and cluster not in (None, "entity", entity):
        raise _panel_method_error(
            f"sp.panel(method={method!r}) clusters by entity only "
            f"(Windmeijer-corrected, as xtabond2); cluster={cluster!r} "
            "is not supported.",
            diagnostics={"method": canonical, "cluster": cluster},
            recovery_hint="Drop cluster= or pass cluster='entity'.",
        )

    if canonical == "mle":
        mle_cluster = _mle_cluster(robust, cluster, weights, entity, time, data)
        return _carry_term_labels(
            _fit_re_mle(
                data=data,
                dep_var=dep_var,
                indep_vars=indep_vars,
                entity=entity,
                time=time,
                formula=formula,
                alpha=alpha,
                cluster=mle_cluster,
            ),
            term_labels,
        )
    if canonical in _GMM_METHODS:
        return _carry_term_labels(
            _fit_gmm(
                data=data,
                dep_var=dep_var,
                indep_vars=indep_vars,
                entity=entity,
                time=time,
                formula=formula,
                gmm_method={"ab": "difference", "system": "system", "ah": "ah"}[
                    canonical
                ],
                lags=lags,
                gmm_lags=gmm_lags,
                twostep=twostep,
                robust=(robust != "nonrobust"),
                alpha=alpha,
            ),
            term_labels,
        )
    elif canonical in _CRE_METHODS:
        return _carry_term_labels(
            _fit_cre(
                data=data,
                dep_var=dep_var,
                indep_vars=indep_vars,
                entity=entity,
                time=time,
                formula=formula,
                cre_method=canonical,
                robust=robust,
                cluster=cluster,
                weights=weights,
                alpha=alpha,
                ssc=ssc_key,
                balance=balance,
                cre_estimator=cre_estimator,
            ),
            term_labels,
        )
    else:
        with explain_close_columns(data, list(indep_vars), entity, canonical):
            return _carry_term_labels(
                _fit_linearmodels(
                    data=data,
                    dep_var=dep_var,
                    indep_vars=indep_vars,
                    entity=entity,
                    time=time,
                    formula=formula,
                    method=canonical,
                    robust=robust,
                    cluster=cluster,
                    weights=weights,
                    alpha=alpha,
                    ssc=ssc_key,
                    fd_constant=bool(constant),
                    dk_lags=dk_lags,
                    random_method=random_method,
                    effect=effect,
                    iterate=iterate,
                ),
                term_labels,
            )


def _refuse_unusable_panel_keys(
    data: pd.DataFrame,
    entity: str,
    time: str,
    method: str,
    cluster: Any,
    ssc: Optional[str],
) -> None:
    """Refuse, by name, the inputs the static backends fail on obscurely:
    a missing unit or period id, a missing cluster id under ``ssc=`` (the
    default path refuses it in ``_build_cov_kwargs``), and a one-unit panel
    for the estimators that compare units or remove unit means."""
    static = method in _LINEARMODELS_METHODS
    for role, col, applies in (
        ("entity", entity, static),
        ("time", time, static or method in _CRE_METHODS),
    ):
        n_missing = int(data[col].isna().sum()) if applies else 0
        if n_missing:
            raise _panel_method_error(
                f"{role} column {col!r} has {n_missing} missing value(s); a "
                "row without a unit or period id cannot be placed in the "
                "panel.",
                diagnostics={"column": col, "n_missing": n_missing},
                recovery_hint=f"Drop the rows with a missing {col!r} first.",
            )
    if (
        ssc is not None
        and isinstance(cluster, str)
        and cluster not in (entity, time)
        and cluster in data.columns
        and data[cluster].isna().any()
    ):
        raise _panel_method_error(
            f"cluster column {cluster!r} has missing values.",
            diagnostics={
                "cluster": cluster,
                "n_missing": int(data[cluster].isna().sum()),
            },
            recovery_hint="Drop rows with a missing cluster id first.",
        )
    if method in ("fe", "be", "twoway") and data[entity].nunique() < 2:
        raise DataInsufficient(
            f"sp.panel(method={method!r}) needs at least two units; the "
            f"entity column {entity!r} has one.",
            recovery_hint="Check the entity column; a single time series is "
            "sp.regress.",
            diagnostics={"n_units": int(data[entity].nunique())},
            alternative_functions=_PANEL_ALTERNATIVES,
        )


def _mle_cluster(
    robust: str,
    cluster: Any,
    weights: Optional[str],
    entity: str,
    time: str,
    data: pd.DataFrame,
) -> Optional[str]:
    """The cluster column of ``xtreg, mle vce(robust | cluster)``, or None."""
    if weights is not None:
        raise _panel_method_error(
            "sp.panel(method='mle') does not support weights= (Stata's "
            "xtreg, mle takes no weights that vary within panel).",
            diagnostics={"method": "mle", "weights": weights},
            recovery_hint="Drop weights=, or use sp.mixed(weights=...).",
        )
    robust_l = str(robust).lower()
    if robust_l not in ("nonrobust", "robust", "hc1", "hc0"):
        raise _panel_method_error(
            f"sp.panel(method='mle'): robust={robust!r} is not available; "
            "the ML fit has observed-information SEs or, with "
            "robust='robust' / cluster=, the panel-score sandwich.",
            diagnostics={"method": "mle", "robust": robust},
            recovery_hint="Pass robust='robust' or cluster='<column>'.",
        )
    if cluster is None:
        return entity if robust_l != "nonrobust" else None
    if isinstance(cluster, (list, tuple)) or cluster in ("time", time, "twoway"):
        raise _panel_method_error(
            f"sp.panel(method='mle'): cluster={cluster!r} does not nest the "
            "panels; xtreg, mle clusters on the panel variable or on a "
            "coarser one.",
            diagnostics={"method": "mle", "cluster": cluster},
            recovery_hint="Pass cluster='entity' or a column constant within "
            "each unit.",
        )
    if cluster in ("entity", entity):
        return entity
    if cluster not in data.columns:
        raise _panel_method_error(
            f"sp.panel(method='mle'): cluster column {cluster!r} not found.",
            diagnostics={"cluster": cluster},
            recovery_hint="Pass the name of a column of data.",
        )
    return str(cluster)


def _fit_re_mle(
    data: pd.DataFrame,
    dep_var: str,
    indep_vars: List[str],
    entity: str,
    time: str,
    formula: str,
    alpha: float,
    cluster: Optional[str] = None,
) -> PanelResults:
    """Random effects by Gaussian maximum likelihood (Stata ``xtreg, mle``);
    with ``cluster`` the panel-score sandwich of ``vce(robust)`` /
    ``vce(cluster)``."""
    from ._re_mle import fit_re_mle

    fit = fit_re_mle(data, dep_var, indep_vars, entity, alpha, cluster=cluster)
    index = pd.Index(fit["names"])
    cov = pd.DataFrame(fit["cov"], index=index, columns=index)
    info = dict(fit["model_info"])
    info.update(
        model_type="Panel RE (ML)",
        method="mle",
        robust="nonrobust" if cluster is None else "cluster",
        alpha=alpha,
    )
    if cluster is not None:
        info["cluster"] = cluster
        info["n_clusters"] = fit["n_clusters"]
        info["vce_type"] = "cluster (xtreg, mle vce(robust))"
    return PanelResults(
        params=pd.Series(fit["beta"], index=index),
        std_errors=pd.Series(np.sqrt(np.diag(fit["cov"])), index=index),
        model_info=info,
        data_info={
            "nobs": fit["nobs"],
            "df_model": len(indep_vars),
            "df_resid": fit["nobs"] - len(index),
            "dependent_var": dep_var,
            "fitted_values": fit["fitted"],
            "residuals": fit["residuals"],
            "vcov": cov,
            "inference": "z",
        },
        diagnostics={
            "Log-Likelihood": info["ll"],
            "LR chi2": info["lr_chi2"],
            "Prob > chi2": info["lr_pvalue"],
            "sigma_u": info["sigma_u"],
            "sigma_e": info["sigma_e"],
            "rho": info["rho"],
            "N entities": float(fit["n_groups"]),
        },
        _panel_data=data,
        _formula=formula,
        _entity=entity,
        _time=time,
        _dep_var=dep_var,
        _indep_vars=list(indep_vars),
        _method="mle",
        _lm_result=None,
    )


# ======================================================================
# linearmodels-based estimators (fe, re, be, fd, pooled, twoway)
# ======================================================================


def _indexed_columns(panel_data: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    """Columns of an (entity, time)-indexed frame; a regressor that is the
    time or entity variable itself (a linear trend ``year``) is read from
    the index, where ``set_index`` moved it."""
    out = {}
    for col in cols:
        if col in panel_data.columns:
            out[col] = panel_data[col].to_numpy()
        else:
            out[col] = panel_data.index.get_level_values(col).to_numpy()
    return pd.DataFrame(out, index=panel_data.index)


def _independent_columns(
    X: np.ndarray, names: List[str], tol: float = 1e-9
) -> List[str]:
    """Names of the columns of ``X`` that add rank, read left to right."""
    kept: List[str] = []
    basis: List[np.ndarray] = []
    for j, name in enumerate(names):
        col = X[:, j].astype(float)
        scale = float(np.linalg.norm(col))
        resid = col.copy()
        for q in basis:
            resid -= q * float(q @ resid)
        # a second pass keeps the projection accurate when columns are
        # nearly collinear
        for q in basis:
            resid -= q * float(q @ resid)
        norm = float(np.linalg.norm(resid))
        if scale > 0 and norm > tol * scale:
            basis.append(resid / norm)
            kept.append(name)
    return kept


def _drop_absorbed_regressors(
    data: pd.DataFrame,
    dep_var: str,
    indep_vars: List[str],
    entity: str,
    time: str,
    method: str,
) -> Tuple[List[str], List[str]]:
    """Regressors the fixed effects leave something of, and those they do not.

    A regressor that does not vary within a unit (``educ`` in a wage panel),
    or that is a linear combination of the effects and the regressors before
    it, is not identified by the within estimator. Stata and R's ``plm``
    omit it and say so; this returns ``(kept, omitted)`` so the caller can
    do the same.
    """
    cols = list(dict.fromkeys([dep_var] + indep_vars))
    work = data[list(dict.fromkeys([entity, time] + cols))].dropna()
    if len(work) == 0 or not indep_vars:
        return list(indep_vars), []
    try:
        X = work[indep_vars].to_numpy(dtype=float)
    except (TypeError, ValueError):
        if method in ("be", "re", "pooled"):
            return list(indep_vars), []  # text regressors: left to the fit
        raise
    raw_scale = np.linalg.norm(X - X.mean(axis=0), axis=0)
    ent = pd.factorize(work[entity])[0]
    if method in ("be", "re", "pooled"):
        # collinear with the constant and the regressors before them, in
        # the unit means for the between regression
        M = X
        if method == "be":
            counts = np.bincount(ent).astype(float)
            sums = np.zeros((counts.size, X.shape[1]))
            np.add.at(sums, ent, X)
            M = sums / counts[:, None]
        M = M - M.mean(axis=0)
        scale = np.where(raw_scale > 0, raw_scale, 1.0)
        alive = np.linalg.norm(M, axis=0) > 1e-9 * scale
        M = np.where(alive[None, :], M / scale[None, :], 0.0)
        if alive.all() and _matrix_rank(M) == M.shape[1]:
            return list(indep_vars), []
        kept = _independent_columns(M, list(indep_vars))
        return kept, [v for v in indep_vars if v not in kept]
    tim = pd.factorize(work[time])[0]

    def sweep(M: np.ndarray, codes: np.ndarray) -> np.ndarray:
        counts = np.bincount(codes).astype(float)
        sums = np.zeros((counts.size, M.shape[1]))
        np.add.at(sums, codes, M)
        return M - (sums / counts[:, None])[codes]

    W = sweep(X, ent)
    if method == "twoway":
        for _ in range(200):
            previous = W
            W = sweep(sweep(W, tim), ent)
            if np.max(np.abs(W - previous)) <= 1e-12 * max(1.0, np.max(np.abs(X))):
                break
    # a column the effects reproduce up to rounding has nothing left
    scale = np.where(raw_scale > 0, raw_scale, 1.0)
    alive = np.linalg.norm(W, axis=0) > 1e-9 * scale
    W = np.where(alive[None, :], W / scale[None, :], 0.0)
    if alive.all() and _matrix_rank(W) == W.shape[1]:
        # the usual case: nothing is absorbed
        return list(indep_vars), []
    kept = _independent_columns(W, list(indep_vars))
    omitted = [v for v in indep_vars if v not in kept]
    return kept, omitted


def _fit_linearmodels(
    data: pd.DataFrame,
    dep_var: str,
    indep_vars: List[str],
    entity: str,
    time: str,
    formula: str,
    method: str,
    robust: str,
    cluster: Optional[str],
    weights: Optional[str],
    alpha: float,
    ssc: Optional[str] = None,
    fd_constant: bool = False,
    dk_lags: Optional[int] = None,
    random_method: Optional[str] = None,
    effect: str = "individual",
    iterate: bool = False,
) -> PanelResults:
    # linearmodels is a core dependency (see pyproject.toml ``dependencies``);
    # import lazily to keep module-import time low, but do not mask a broken
    # install as if it were an optional extra.
    from linearmodels.panel import (
        BetweenOLS,
        FirstDifferenceOLS,
        PanelOLS,
        PooledOLS,
        RandomEffects,
    )
    from statsmodels.tools import add_constant

    fd_clock_ = None
    n_fd = 0
    if method == "fd":
        # The clock is read from the data as passed in, before any row is
        # dropped for a missing value: a period the sample loses (a
        # regressor missing in 1980 for every unit) stays a period, so 1981
        # is not differenced against 1979 (Stata's D. operator).
        fd_clock_ = fd_clock(data, time, entity)
        data = data.assign(**{FD_CLOCK_COLUMN: fd_clock_.values})
        data = _fd_row_order(data, [dep_var, *indep_vars], entity, time)
        if fd_constant:
            # The clock differences to 1 between consecutive periods (the
            # only pairs FD keeps), so it is the intercept of the
            # differenced equation: Stata's ``regress D.y D.x`` (Wooldridge
            # ch. 13), a trend in levels.
            data = data.assign(
                **{_FD_CONSTANT: data[FD_CLOCK_COLUMN].to_numpy(dtype=float)}
            )
            indep_vars = [_FD_CONSTANT, *indep_vars]
    panel_data = data.set_index([entity, time])
    dep = _indexed_columns(panel_data, [dep_var])[dep_var]
    exog = _indexed_columns(panel_data, indep_vars)
    w = None if weights is None else _panel_weights(panel_data, weights)
    # A timestamp has no digits left after the within transformation in its
    # own units: the effects absorb its mean, so it is subtracted first.
    origin: Dict[str, float] = {}
    if method in ("fe", "twoway"):
        exog, origin = _shift_origin(exog)

    lm_model: Any
    if method == "twoway":
        # Two-way FE: entity + time effects via PanelOLS
        lm_model = PanelOLS(
            dep, exog, entity_effects=True, time_effects=True, weights=w
        )
    elif method == "fe":
        lm_model = PanelOLS(dep, exog, entity_effects=True, weights=w)
    elif method == "fd":
        lm_model = FirstDifferenceOLS(dep, exog)
        assert fd_clock_ is not None
        n_fd = difference_on_clock(
            lm_model, panel_data[FD_CLOCK_COLUMN], fd_clock_, stacklevel=5
        )
    elif method == "re":
        lm_model = RandomEffects(dep, add_constant(exog))
    elif method == "be":
        lm_model = BetweenOLS(dep, add_constant(exog))
    elif method == "pooled":
        lm_model = PooledOLS(dep, add_constant(exog), weights=w)
    else:
        raise _panel_method_error(
            f"Unknown linearmodels method: {method}",
            diagnostics={"method": method},
            recovery_hint="Use the public sp.panel() method aliases.",
        )

    if ssc is not None:
        # The covariance is rebuilt natively below; linearmodels only supplies
        # the coefficients (and RE's theta), so its SE menu limits do not apply.
        cov_kwargs: Dict[str, Any] = {"cov_type": "unadjusted"}
    else:
        if (
            method == "fd"
            and cluster is not None
            and (
                cluster in ("time", time, "twoway")
                or (
                    cluster not in ("entity", entity)
                    and cluster in panel_data.columns
                    and panel_data[cluster].groupby(level=0).nunique().max() > 1
                )
            )
        ):
            raise _panel_method_error(
                "method='fd' through linearmodels can only cluster on a "
                "variable that is constant within each unit.",
                diagnostics={"method": method, "cluster": cluster},
                recovery_hint="Pass ssc='stata' (Stata regress D.y D.x, "
                "vce(cluster ...)) to cluster first differences on time or "
                "another time-varying variable.",
            )
        cov_kwargs = _build_cov_kwargs(robust, cluster, panel_data, entity, time)
        if dk_lags is not None and cov_kwargs.get("cov_type") == "kernel":
            from ._ssc import _dk_lag

            n_periods = int(panel_data.index.get_level_values(1).nunique())
            cov_kwargs["kernel"] = "bartlett"
            cov_kwargs["bandwidth"] = _dk_lag(dk_lags, n_periods)
    # the design as linearmodels built it: a text / category regressor is
    # already expanded into indicators (``g.10``), as in the other methods
    re_exog = lm_model.exog.dataframe if method == "re" else None
    if re_exog is not None and len(dep) != len(re_exog):
        # linearmodels left out the rows with a missing value
        dep = lm_model.dependent.dataframe.iloc[:, 0]
    if re_exog is not None and random_method is not None:
        from ._cre import fit_re_variant

        lm_result = fit_re_variant(
            dep, re_exog, cov_kwargs, random_method, effect, iterate=iterate
        )
    elif re_exog is not None and within_rank_deficient(re_exog):
        # a regressor constant within unit: linearmodels' variance
        # components count it as a within parameter (see _cre)
        lm_result = fit_re(dep, re_exog, cov_kwargs)
    else:
        lm_result = lm_model.fit(**cov_kwargs)
    if method == "fd" and int(lm_result.nobs) != n_fd:
        raise RuntimeError(
            f"sp.panel(method='fd'): {n_fd} first differences were formed "
            f"but the fit used {int(lm_result.nobs)}."
        )
    ssc_inf = None
    if ssc is not None:
        ssc_inf = panel_ssc_inference(
            ssc=ssc,
            method=method,
            data=data,
            dep_var=dep_var,
            exog=list(indep_vars),
            entity=entity,
            time=time,
            robust=robust,
            cluster=cluster,
            weights=weights,
            lm_result=lm_result,
            dk_lags=dk_lags,
        )

    if method == "fd":
        data = data.drop(columns=FD_CLOCK_COLUMN)
    result = _convert_lm_result(
        lm_result,
        method,
        dep_var,
        indep_vars,
        entity,
        time,
        formula,
        robust,
        cluster,
        data,
        ssc_inf=ssc_inf,
        alpha=alpha,
    )
    if origin:
        # x'b in the units of the caller, as for every other design
        moved = float(sum(m * result.params[c] for c, m in origin.items()))
        result.data_info["fitted_values"] = result.data_info["fitted_values"] + moved
        result._effects_moved = moved
    result.model_info["weights"] = weights
    if random_method is not None:
        result.model_info["random_method"] = random_method
    if fd_clock_ is not None:
        result.model_info["fd_clock"] = {
            "rule": fd_clock_.rule,
            "delta": fd_clock_.delta,
        }
    if method in ("fe", "re", "be") and w is None:
        _use_xtreg_rsquared(result, data, dep_var, indep_vars, entity)
    if method == "fe" and w is None:
        _note_fe_constant(result, data, dep_var, indep_vars, entity, robust, cluster)
    if w is not None:
        from ..core._agent_summary import note_weight_diagnostics

        _keys = (
            None
            if cluster is None
            else _binding_cluster_keys(cluster, entity, time, data)
        )
        note_weight_diagnostics(
            result.model_info,
            w.to_numpy(),
            (
                "cluster"
                if cluster is not None
                else ("classical" if robust == "nonrobust" else "robust")
            ),
            entry="sp.panel",
            robust_option="robust='robust' or cluster=",
            classical_reading="analytic weights (Stata [aw=])",
            cluster_keys=_keys if _keys is not None and len(_keys) == len(w) else None,
            cluster=cluster,
        )
    return result


def _shift_origin(exog: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """``exog`` with the mean of every numeric column that is far from zero
    subtracted, and those means; the same frame when there is none."""
    numeric = [
        c
        for c in exog.columns
        if pd.api.types.is_numeric_dtype(exog[c].dtype) and exog[c].dtype != bool
    ]
    if not numeric or not exog.columns.is_unique:
        return exog, {}
    values = exog[numeric].to_numpy(dtype=float, na_value=np.nan)
    complete = values[np.isfinite(values).all(axis=1)]
    shift = origin_shift(complete)
    if shift is None:
        return exog, {}
    origin = {c: float(m) for c, m in zip(numeric, shift) if m != 0.0}
    return exog.assign(**{c: exog[c] - m for c, m in origin.items()}), origin


def _restore_origin(
    result: PanelResults,
    origin: Dict[str, float],
    indep_vars: List[str],
    data: pd.DataFrame,
    method: str,
) -> None:
    """Report a fit on ``x - origin`` in the units of ``x`` (in place).

    Slopes, their variance and the residuals are the same numbers. With a
    constant, ``c = c_shifted - origin'b`` and the covariance follows; the
    fitted values already are those of the data. First differences have no
    constant in levels, so their fitted values ``x'b`` get ``origin'b``.
    The unit means and the period copies of a regressor (Mundlak,
    Chamberlain) moved with it.
    """
    from ._chamberlain import PREFIX

    terms = [str(k) for k in result.params.index]
    shift = np.zeros(len(terms))
    for j, term in enumerate(terms):
        source = [
            v
            for v in indep_vars
            if term in (v, f"_mean_{v}") or term.startswith(f"{PREFIX}{v}_t")
        ]
        if source:
            shift[j] = origin.get(max(source, key=len), 0.0)
    moved = float(shift @ result.params.to_numpy(dtype=float))

    if method == "fd":
        result.data_info["fitted_values"] = result.data_info["fitted_values"] + moved
    elif "const" in terms:
        at = terms.index("const")
        back = np.eye(len(terms))
        back[at] -= shift
        cov = back @ np.asarray(result.data_info["vcov"], dtype=float) @ back.T
        index = result.params.index
        params, errors = result.params.copy(), result.std_errors.copy()
        params.iloc[at] -= moved
        errors.iloc[at] = np.sqrt(cov[at, at]) if cov[at, at] >= 0 else np.nan
        result.params, result.std_errors = params, errors
        result.data_info["vcov"] = pd.DataFrame(cov, index=index, columns=index)
        result._compute_statistics()
    intercepts = result.model_info.get("period_intercepts")
    if intercepts:
        result.model_info["period_intercepts"] = {
            period: value - moved for period, value in intercepts.items()
        }

    frame = result._panel_data
    if frame is not None:
        # x - m is exact for x near m, so adding m returns x itself
        columns = {}
        for c, m in origin.items():
            column = frame[c] + m
            if not column.isna().any():
                column = column.astype(data[c].dtype)
            columns[c] = column
        keys = [f"_key_{c}" for c in origin if f"_key_{c}" in frame.columns]
        result._panel_data = frame.drop(columns=keys).assign(**columns)


def _use_xtreg_rsquared(
    result: PanelResults,
    data: pd.DataFrame,
    dep_var: str,
    indep_vars: List[str],
    entity: str,
) -> None:
    """Report the within / between / overall R-squared as Stata ``xtreg``
    defines them (squared correlations, the same formulas after fe, re and
    be). linearmodels' 1 - SSR/SST versions answer another question under
    the same labels: on a fixed-effects fit the between value was 0.47 where
    ``xtreg, fe`` reports 0.87. They stay in ``model_info``."""
    from .xt_tools import _xtreg_rsquared

    xs = [v for v in indep_vars if v in result.params.index]
    r2 = _xtreg_rsquared(
        data, dep_var, xs, entity, result.params[xs].to_numpy(dtype=float)
    )
    old = result.diagnostics
    result.model_info["r2_linearmodels"] = {
        k: old.pop(f"R-squared ({k})")
        for k in ("within", "between")
        if f"R-squared ({k})" in old
    }
    new = {"R-squared": old.pop("R-squared")}
    for k in ("within", "between", "overall"):
        new[f"R-squared ({k})"] = r2[f"r2_{k}"]
    new.update(old)
    result.diagnostics = new
    result.model_info["r2_convention"] = "xtreg"


def _note_fe_constant(
    result: PanelResults,
    data: pd.DataFrame,
    dep_var: str,
    indep_vars: List[str],
    entity: str,
    robust: str,
    cluster: Any,
) -> None:
    """Store the constant of Stata ``xtreg, fe`` / ``areg`` in ``model_info``.

    The within estimator has no constant; Stata reports the one that makes
    the fixed effects average to zero, ``ybar - xbar'b``, from the
    regression of ``y_it - ybar_i + ybar`` on ``x_it - xbar_i + xbar`` and
    a column of ones. ``model_info['constant']`` holds its estimate and,
    for classical and entity-clustered standard errors, its standard error
    (``'se'``) and its covariance with each slope (``'cov'``).
    ``model_info['r2_lsdv']`` / ``['r2_adj_lsdv']`` are the R-squared of the
    dummy-variable regression and its adjusted version (``areg``'s
    ``e(r2)`` / ``e(r2_a)``). ``model_info['sigma_u']`` / ``['sigma_e']`` /
    ``['rho']`` are the ones ``xtreg, fe`` prints. ``params`` is unchanged:
    slopes only.
    """
    xs = [v for v in indep_vars if v in result.params.index]
    if len(xs) != len(result.params):
        return  # expanded text regressors: names differ from the columns
    cols = list(dict.fromkeys([dep_var, *xs, entity]))
    if any(not pd.api.types.is_numeric_dtype(data[c]) for c in [dep_var, *xs]):
        return
    work = data[cols].dropna()
    n = len(work)
    if n != int(result.n_obs):
        return  # the fit dropped rows this frame does not explain
    y = work[dep_var].to_numpy(dtype=float)
    X = work[xs].to_numpy(dtype=float)
    codes, uniques = pd.factorize(work[entity])
    n_units, k = len(uniques), X.shape[1]
    counts = np.bincount(codes).astype(float)

    def within(M: np.ndarray) -> np.ndarray:
        sums = np.zeros((n_units, M.shape[1]))
        np.add.at(sums, codes, M)
        return M - (sums / counts[:, None])[codes]  # type: ignore[no-any-return]

    b = result.params[xs].to_numpy(dtype=float)
    shift = origin_shift(X)
    if shift is None:
        shift = np.zeros(k)
    else:
        X = X - shift
    xbar, ybar = X.mean(axis=0), float(y.mean())
    Xw = within(X)
    resid = within(y[:, None])[:, 0] - Xw @ b
    rss = float(resid @ resid)
    tss = float(((y - ybar) ** 2).sum())
    info: Dict[str, Any] = {
        "estimate": ybar - float((xbar + shift) @ b),
        "se": None,
    }
    df_resid = n - n_units - k
    if tss > 0 and df_resid > 0:
        r2 = 1.0 - rss / tss
        result.model_info["r2_lsdv"] = r2
        result.model_info["r2_adj_lsdv"] = 1.0 - (1.0 - r2) * (n - 1) / df_resid
    # the unit effects ybar_i - xbar_i'b, R plm::fixef(type='level'); read
    # by PanelResults.fixef()
    level = np.bincount(codes, weights=y - X @ b) / counts - float(shift @ b)
    result._fe_effects = (
        pd.Series(level, index=pd.Index(uniques, name=entity), name=entity),
        pd.Series(counts, index=pd.Index(uniques, name=entity)),
    )
    if df_resid > 0 and n_units > 1:
        # xtreg, fe: e(sigma_e) is the root mean squared error of the
        # within regression, e(sigma_u) the standard deviation of the
        # estimated unit effects over units, e(rho) the share of u.
        s_u = float(np.std(level, ddof=1))
        s_e = float(np.sqrt(rss / df_resid))
        result.model_info["sigma_u"] = s_u
        result.model_info["sigma_e"] = s_e
        total = s_u**2 + s_e**2
        result.model_info["rho"] = s_u**2 / total if total > 0 else float("nan")
    Z = np.column_stack([Xw + xbar, np.ones(n)])
    try:
        bread = np.linalg.inv(Z.T @ Z)
    except np.linalg.LinAlgError:
        bread = None
    var_b = np.asarray(result.std_errors[xs], dtype=float) ** 2
    clustered = cluster in ("entity", entity) or (
        cluster is None and str(robust).lower() in ("robust", "hc1", "cluster")
    )
    V = None
    if bread is not None and df_resid > 0:
        if cluster is None and str(robust).lower() == "nonrobust":
            V = bread * (rss / df_resid)
        elif clustered:
            scores = np.zeros((n_units, k + 1))
            np.add.at(scores, codes, Z * resid[:, None])
            V = bread @ (scores.T @ scores) @ bread
    if V is not None and shift.any():
        # the constant of the columns as given: c = c_shifted - shift'b
        T = np.eye(k + 1)
        T[k, :k] = -shift
        V = T @ V @ T.T
    if V is not None and k == 0 and not clustered:
        # intercept-only: no slope to calibrate the factor on, and the
        # classical variance s_e^2 / N is xtreg, fe's (Stata gives no
        # clustered standard error for this model)
        info["se"] = float(np.sqrt(V[0, 0]))
        info["cov"] = {}
    elif V is not None:
        d = np.diag(V)[:k]
        ok = d > 0
        if ok.any():
            # the finite-sample factor of the fit's own slope variances
            ratio = var_b[ok] / d[ok]
            scale = float(np.median(ratio))
            if np.allclose(ratio, scale, rtol=1e-6):
                info["se"] = float(np.sqrt(V[k, k] * scale))
                # covariance with the slopes: what sp.hausman(constant=True)
                # needs to compare the constant too
                info["cov"] = {x: float(V[k, j] * scale) for j, x in enumerate(xs)}
    info["note"] = (
        "ybar - xbar'b, the constant of Stata xtreg, fe / areg (the fixed "
        "effects average to zero)"
    )
    result.model_info["constant"] = info


def _fd_row_order(
    data: pd.DataFrame, cols: List[str], entity: str, time: str
) -> pd.DataFrame:
    """Rows in an order that makes ``FirstDifferenceOLS`` difference
    consecutive periods, whatever order they arrived in.

    linearmodels lays the time axis out in order of first appearance in the
    rows and differences along it, so the rows are sorted by (entity, time)
    -- a no-op on a sorted panel -- and, when the first unit does not start
    at the first period (so that even sorted rows leave the axis out of
    order), by (time, entity). Which observations form a difference is
    decided by ``_fd_periods.difference_on_clock`` (Stata's ``D.``
    operator), which also warns about gaps.
    """
    used = [c for c in dict.fromkeys(cols) if c in data.columns]

    def axis_in_order(frame: pd.DataFrame) -> bool:
        return bool(pd.Index(pd.unique(frame[time])).is_monotonic_increasing)

    out = data
    keys = data[[entity, time]]
    if not keys.isna().to_numpy().any():
        order = np.lexsort((keys[time].to_numpy(), keys[entity].to_numpy()))
        if not np.array_equal(order, np.arange(len(data))):
            out = data.iloc[order]
        complete = out.loc[out[used].notna().all(axis=1)]
        if not (axis_in_order(out) and axis_in_order(complete)):
            out = data.sort_values([time, entity], kind="stable")
    return out


_WEIGHTED_METHODS = frozenset({"fe", "twoway", "pooled"})

#: the regressor that carries the intercept of a first-difference fit
_FD_CONSTANT = "const"


def _panel_weights(panel_data: pd.DataFrame, weights: str) -> pd.Series:
    """Validated analytic weights aligned with ``panel_data``."""
    if weights not in panel_data.columns:
        raise ColumnNotFound.from_missing(
            {"weights": weights},
            list(panel_data.columns),
            message=f"weights column {weights!r} not found in data.",
            extra_diagnostics={"weights": weights},
        )
    w = pd.to_numeric(panel_data[weights], errors="coerce").astype(float)
    if not np.all(np.isfinite(w.to_numpy())) or (w <= 0).any():
        raise _panel_method_error(
            f"weights column {weights!r} must be finite and strictly positive.",
            diagnostics={"weights": weights, "n_bad": int((~(w > 0)).sum())},
            recovery_hint="Drop rows with missing or non-positive weights first.",
        )
    return w


def _build_cov_kwargs(
    robust: str,
    cluster: Optional[str],
    panel_data: Optional[pd.DataFrame] = None,
    entity: Optional[str] = None,
    time: Optional[str] = None,
) -> Dict[str, Any]:
    if cluster == "twoway":
        return {"cov_type": "clustered", "cluster_entity": True, "cluster_time": True}
    elif cluster == "entity" or (entity is not None and cluster == entity):
        return {"cov_type": "clustered", "cluster_entity": True}
    elif cluster == "time" or (time is not None and cluster == time):
        return {"cov_type": "clustered", "cluster_time": True}
    elif cluster:
        # A named column: cluster on it. (Before 1.32 any other name silently
        # clustered by entity while the result reported the requested column.)
        if panel_data is not None and cluster not in panel_data.columns:
            raise ColumnNotFound.from_missing(
                {"cluster": cluster},
                list(panel_data.columns),
                message=f"cluster column {cluster!r} not found in data.",
                extra_hint="Or pass 'entity', 'time' or 'twoway'.",
                extra_diagnostics={"cluster": cluster},
            )
        if panel_data is None:
            raise _panel_method_error(
                f"cluster column {cluster!r} not found in data.",
                diagnostics={"cluster": cluster},
                recovery_hint=(
                    "Pass 'entity', 'time', 'twoway' or the name of a column."
                ),
            )
        col = panel_data[cluster]
        if col.isna().any():
            raise _panel_method_error(
                f"cluster column {cluster!r} has missing values.",
                diagnostics={"cluster": cluster, "n_missing": int(col.isna().sum())},
                recovery_hint="Drop rows with a missing cluster id first.",
            )
        codes = pd.factorize(col)[0]
        return {
            "cov_type": "clustered",
            "clusters": pd.DataFrame({cluster: codes}, index=panel_data.index),
        }
    elif robust == "robust":
        return {"cov_type": "robust"}
    elif robust == "kernel" or robust == "driscoll-kraay":
        return {"cov_type": "kernel"}
    elif robust in ("nonrobust", "unadjusted", None, False):
        return {"cov_type": "unadjusted"}
    # Anything else used to fall through to the classical covariance, so
    # robust='hc1' or robust='cluster' returned homoskedastic SEs labelled as
    # requested.
    raise _panel_method_error(
        f"robust={robust!r} is not a standard-error type sp.panel knows.",
        diagnostics={"robust": robust},
        recovery_hint=(
            "Use robust='nonrobust', 'robust', 'kernel' or 'driscoll-kraay'; "
            "for cluster-robust standard errors pass cluster='entity', "
            "'time', 'twoway' or a column name."
        ),
    )


_METHOD_NAMES = {
    "fe": "Panel FE (Within)",
    "twoway": "Panel Two-way FE",
    "re": "Panel RE (GLS)",
    "be": "Panel Between",
    "fd": "Panel First Difference",
    "pooled": "Pooled OLS",
    "mundlak": "Mundlak CRE",
    "chamberlain": "Chamberlain CRE",
    "ab": "Arellano-Bond GMM",
    "system": "Blundell-Bond System GMM",
    "ah": "Anderson-Hsiao IV",
}


def _binding_n_clusters(
    cluster: Optional[str], entity: str, time: str, data: pd.DataFrame
) -> Optional[int]:
    """Number of clusters the CRVE actually rests on, or ``None`` if no
    cluster-robust SE was requested.

    Mirrors :func:`_build_cov_kwargs`: ``"time"`` clusters by period,
    ``"twoway"`` is bounded by the smaller dimension, ``"entity"`` clusters
    by entity and any other column name clusters on that column.
    """
    if not cluster:
        return None
    n_entity = int(data[entity].nunique())
    n_time = int(data[time].nunique())
    if cluster == "time" or cluster == time:
        return n_time
    if cluster == "twoway":
        return min(n_entity, n_time)
    if cluster in ("entity", entity) or cluster not in data.columns:
        return n_entity
    return int(data[cluster].nunique())


#: What ``ssc=None`` computes. Measured against ``ssc='stata'`` in
#: ``tests/test_panel_vce_contract.py``.
_LINEARMODELS_REFERENCE = (
    "linearmodels scaling: N/(N-k) on the covariance, no G/(G-1) cluster factor, "
    "tests referred to N - K degrees of freedom (t / F, also after RE). "
    "ssc='stata' gives xtreg's G/(G-1) factor and t(G-1), and z / chi2 after "
    "xtreg, re; ssc='fixest' gives R fixest's."
)


def _panel_design_checks(
    result: Any,
    data: Any,
    formula: str,
    entity: str,
    time: str,
    method: str,
    robust: str,
    cluster: Any,
) -> None:
    """Run the shared design guardrails (``core/_design_guardrails.py``).

    Fixed / random effects and pooled fits only; the absorbed effects are
    the entity (``'fe'``) or entity and time (``'twoway'``, or ``'fe'`` with
    ``TimeEffects`` / ``C(time)`` in the formula).
    """
    key = str(method).lower().strip().replace("-", "_")
    canon = _METHOD_ALIASES.get(key, key)
    if canon not in ("fe", "twoway", "re", "pooled") or not isinstance(formula, str):
        return
    from ..core._design_guardrails import check_design

    fe: List[str] = []
    if canon in ("fe", "twoway"):
        fe = [entity]
        if canon == "twoway" or re.search(
            rf"TimeEffects|C\(\s*{re.escape(str(time))}\s*\)", formula
        ):
            fe.append(time)
    if cluster in ("entity", "time", "twoway"):
        cluster = {"entity": entity, "time": time, "twoway": [entity, time]}[cluster]
    check_design(
        result,
        data,
        formula=re.sub(r"\+\s*(EntityEffects|TimeEffects)\b", "", formula),
        entry="sp.panel",
        fe=fe,
        cluster=cluster,
        vcov=robust,
        unit=entity,
        time=time,
    )


def _binding_cluster_keys(
    cluster: Optional[str], entity: str, time: str, data: pd.DataFrame
) -> Optional[pd.Series]:
    """The one-way cluster key the CRVE rests on (``None`` for two-way)."""
    if not cluster or cluster == "twoway":
        return None
    if cluster == "time" or cluster == time:
        col = time
    elif cluster in ("entity", entity) or cluster not in data.columns:
        col = entity
    else:
        col = cluster
    if col in data.columns:
        return data[col]
    if col in getattr(data.index, "names", ()):
        return pd.Series(data.index.get_level_values(col))
    return None


def _maybe_warn_few_clusters(
    n_clusters: int, cluster: Optional[str], default_convention: bool = False
) -> None:
    """Emit a typed, actionable warning when cluster-robust SEs rest on too
    few clusters (Cameron-Gelbach-Miller 2008; MacKinnon-Webb 2017)."""
    from ..core._agent_summary import _FEW_CLUSTERS_MIN, FEW_CLUSTERS_HINT

    if n_clusters >= _FEW_CLUSTERS_MIN:
        return
    warnings.warn(
        AssumptionWarning(
            f"Only {n_clusters} clusters (< {_FEW_CLUSTERS_MIN}) for "
            f"cluster='{cluster}' — cluster-robust standard errors are "
            "downward-biased and t-tests over-reject with few clusters.",
            recovery_hint=(
                FEW_CLUSTERS_HINT
                + (
                    " linearmodels' small-sample convention, used here, "
                    "applies no G/(G-1) factor and refers tests to N - K "
                    "degrees of freedom; ssc='stata' uses xtreg's factor "
                    "and t(G-1)."
                    if default_convention
                    else ""
                )
            ),
            diagnostics={"n_clusters": int(n_clusters), "threshold": _FEW_CLUSTERS_MIN},
            alternative_functions=[
                "sp.wild_cluster_bootstrap",
                "sp.wild_cluster_ci_inv",
            ],
        ),
        stacklevel=2,
    )


def _rows_in_fit_order(
    raw_data: pd.DataFrame, fit_index: Any, entity: str, time: str
) -> Optional[pd.Index]:
    """Row labels of ``raw_data`` for each (entity, time) of a linearmodels
    result, in the result's order; ``None`` when the result is not indexed
    by (entity, time) pairs (the between estimator) or a pair is not found
    exactly once."""
    if not isinstance(fit_index, pd.MultiIndex) or fit_index.nlevels != 2:
        return None
    if entity not in raw_data.columns or time not in raw_data.columns:
        return None
    keys = pd.MultiIndex.from_arrays([raw_data[entity], raw_data[time]])
    if not keys.is_unique:
        return None
    pos = keys.get_indexer(fit_index)
    if (pos < 0).any():
        return None
    return raw_data.index[pos]


def _convert_lm_result(
    lm_result: Any,
    method: str,
    dep_var: str,
    indep_vars: List[str],
    entity: str,
    time: str,
    formula: str,
    robust: str,
    cluster: Optional[str],
    raw_data: pd.DataFrame,
    ssc_inf: Optional[SSCInference] = None,
    alpha: float = 0.05,
) -> PanelResults:
    params = lm_result.params
    if ssc_inf is None:
        vcov = pd.DataFrame(
            np.asarray(lm_result.cov, dtype=float),
            index=params.index,
            columns=params.index,
        )
        with np.errstate(invalid="ignore"):  # a negative two-way variance
            std_errors = lm_result.std_errors
        n_lost = int((np.diag(vcov.to_numpy()) < 0).sum())
        if n_lost:
            from ..inference._psd import warn_multiway

            se_ = np.asarray(std_errors, dtype=float)
            warn_multiway("panel", n_lost, np.diag(se_), list(params.index))
    else:
        vcov = ssc_inf.vcov
        std_errors = pd.Series(
            np.sqrt(np.clip(np.diag(vcov.to_numpy()), 0.0, None)),
            index=params.index,
        )

    model_info: Dict[str, Any] = {
        "model_type": _METHOD_NAMES.get(method, method),
        "method": method,
        "robust": robust,
        "cluster": cluster,
        # what the within / between R-squared mean; sp.panel switches fe /
        # re / be to Stata's xtreg definitions (_use_xtreg_rsquared)
        "r2_convention": "linearmodels",
        # every static panel estimator is linear in the regressors: the
        # default prediction is x'b (margins / contrast read this; RE's
        # z-based inference otherwise looks like a likelihood index model)
        "link": "identity",
        # the level of the reported intervals (Stata ``xtreg, level(#)``)
        "alpha": alpha,
    }
    if isinstance(formula, str):
        model_info["formula"] = formula

    # Record the binding number of clusters so few-cluster inference risk is
    # machine-readable (``result.violations()``), and warn loudly at fit time
    # when cluster-robust SEs rest on too few clusters to be reliable.
    n_clusters = _binding_n_clusters(cluster, entity, time, raw_data)
    if ssc_inf is not None:
        model_info["ssc"] = ssc_inf.convention
        model_info["ssc_reference"] = ssc_inf.reference
        model_info["vce_type"] = ssc_inf.vce
        n_clusters = ssc_inf.n_clusters
    else:
        # The default is a convention too; say which one, so a reader of
        # the result does not have to know that ``ssc=None`` means this.
        model_info["ssc"] = "linearmodels"
        model_info["ssc_reference"] = _LINEARMODELS_REFERENCE
    if n_clusters is not None:
        model_info["n_clusters"] = n_clusters
        _maybe_warn_few_clusters(
            n_clusters, cluster, default_convention=ssc_inf is None
        )
        _keys = _binding_cluster_keys(cluster, entity, time, raw_data)
        if _keys is not None:
            from ..core._agent_summary import warn_if_clusters_unequal

            model_info["n_clusters_effective"] = warn_if_clusters_unequal(
                _keys, cluster
            )
            if all(c in raw_data.columns for c in indep_vars) and len(_keys) == len(
                raw_data
            ):
                from ..core._agent_summary import warn_if_few_ever_treated

                _few = warn_if_few_ever_treated(
                    raw_data[list(indep_vars)].to_numpy(dtype=float),
                    list(indep_vars),
                    _keys,
                    cluster,
                    stacklevel=4,
                )
                if _few:
                    model_info["few_treated_clusters"] = _few

    data_info = {
        "nobs": int(lm_result.nobs),
        "df_model": (
            int(lm_result.df_model)
            if (
                hasattr(lm_result, "df_model")
                and not isinstance(lm_result.df_model, tuple)
            )
            else len(params) - 1
        ),
        "df_resid": int(lm_result.df_resid),
        "dependent_var": dep_var,
        "fitted_values": lm_result.fitted_values.values.ravel(),
        "residuals": lm_result.resids.values.ravel(),
        "vcov": vcov,
    }
    _rows = _rows_in_fit_order(raw_data, lm_result.resids.index, entity, time)
    if _rows is not None and len(_rows) == len(data_info["residuals"]):
        # labels of the data rows behind each residual (e(sample))
        data_info["sample_index"] = _rows
    # Rows and groups beside the N the degrees of freedom use: the between
    # estimator's N is the number of groups, where xtreg, be reports rows.
    try:
        data_info["n_rows"] = int(lm_result.model.dependent.dataframe.shape[0])
        data_info["n_groups"] = int(lm_result.entity_info.total)
    except (AttributeError, TypeError, ValueError):
        pass
    if method == "be" and "n_rows" in data_info:
        # nobs stays the group count (the N of the between regression and of
        # its degrees of freedom); Stata's e(N) is the row count.
        model_info["n_rows"] = data_info["n_rows"]
        model_info["n_groups"] = data_info["n_groups"]
        model_info["nobs_counts"] = (
            "groups: nobs is the number of unit means the between "
            "regression uses; xtreg, be reports e(N) = n_rows and "
            "e(N_g) = n_groups"
        )
    if ssc_inf is not None:
        if ssc_inf.df_inference is None:
            data_info["inference"] = "z"
        else:
            data_info["df_inference"] = ssc_inf.df_inference

    diagnostics = {
        "R-squared": float(lm_result.rsquared),
    }
    if hasattr(lm_result, "rsquared_within") and lm_result.rsquared_within is not None:
        diagnostics["R-squared (within)"] = float(lm_result.rsquared_within)
    if (
        hasattr(lm_result, "rsquared_between")
        and lm_result.rsquared_between is not None
    ):
        diagnostics["R-squared (between)"] = float(lm_result.rsquared_between)
    if hasattr(lm_result, "entity_info"):
        diagnostics["N entities"] = lm_result.entity_info.total
    if hasattr(lm_result, "time_info"):
        diagnostics["N time periods"] = lm_result.time_info.total
    if hasattr(lm_result, "f_statistic") and lm_result.f_statistic is not None:
        diagnostics["F-statistic"] = float(lm_result.f_statistic.stat)
        diagnostics["F p-value"] = float(lm_result.f_statistic.pval)
    if method == "re":
        # Stata's xtreg, re reports these (sigma_u, sigma_e, rho, theta);
        # they were reachable only through the private _lm_result.
        _re_components(lm_result, model_info)
        _re_variant_info(lm_result, model_info)

    result = PanelResults(
        params=params,
        std_errors=std_errors,
        model_info=model_info,
        data_info=data_info,
        diagnostics=diagnostics,
        _panel_data=raw_data,
        _formula=formula,
        _entity=entity,
        _time=time,
        _dep_var=dep_var,
        _indep_vars=indep_vars,
        _method=method,
        _lm_result=lm_result,
    )
    if (
        ssc_inf is not None
        or model_info.get("cluster") is not None
        or str(model_info.get("robust", "nonrobust")).lower() != "nonrobust"
    ):
        _model_test_from_own_variance(result)
    return result


def _resolve_re_variant(
    random_method: Optional[str],
    effect: Optional[str],
    canonical: str,
    iterate: bool = False,
) -> Tuple[Optional[str], str]:
    """Check ``random_method=`` / ``effect=``; ``(None, 'individual')`` is
    the default Stata ``xtreg, re`` path."""
    from ._re_variants import RANDOM_METHODS, RE_EFFECTS

    eff = "individual" if effect is None else str(effect).lower()
    if eff in ("twoway", "two_ways", "two-ways"):
        eff = "twoways"
    if eff not in RE_EFFECTS:
        raise _panel_method_error(
            f"sp.panel: effect={effect!r} is not one of {list(RE_EFFECTS)}.",
            diagnostics={"effect": effect},
            recovery_hint="Pass effect='individual' or effect='twoways' "
            "(with method='re').",
        )
    rm = None if random_method is None else str(random_method).lower()
    if rm is not None and rm not in RANDOM_METHODS:
        raise _panel_method_error(
            f"sp.panel: random_method={random_method!r} is not one of "
            f"{list(RANDOM_METHODS)}.",
            diagnostics={"random_method": random_method},
            recovery_hint="Pass 'swar', 'amemiya', 'walhus', 'nerlove', "
            "'sa' or 'imle' (maximum likelihood; iterate=True iterates one of "
            "the others), or leave it out for Stata's xtreg, re components.",
        )
    if (rm is not None or eff != "individual" or iterate) and canonical != "re":
        raise _panel_method_error(
            "sp.panel: random_method=, effect='twoways' and iterate=True "
            f"choose the random-effects variance components; method={canonical!r} "
            "has none.",
            diagnostics={"method": canonical, "random_method": rm, "effect": eff},
            recovery_hint="Use method='re', or drop random_method= / effect= "
            "/ iterate= (two-way fixed effects are method='twoway').",
        )
    if (eff == "twoways" or iterate) and rm is None:
        rm = "swar"
    return rm, eff


def _re_variant_info(lm_result: Any, model_info: Dict[str, Any]) -> None:
    """Record plm's ``random.method`` / ``effect`` on a variant RE fit."""
    if getattr(lm_result, "re_transform", None) is None:
        return
    summary = getattr(lm_result, "re_theta_summary", None)
    s2l = getattr(lm_result, "re_sigma2_lambda", None)
    if summary is not None:
        model_info["theta"] = dict(summary)
        model_info["effect"] = "twoways"
    else:
        model_info["effect"] = "individual"
    if s2l is not None:
        model_info["sigma_lambda"] = float(np.sqrt(max(s2l, 0.0)))
    fit_info = getattr(lm_result, "re_fit_info", None) or {}
    if "re_iterations" in fit_info:
        model_info["iterate"] = True
        model_info["re_iterations"] = fit_info["re_iterations"]
    if "re_converged" in fit_info:
        model_info["converged"] = fit_info["re_converged"]
    if "log_likelihood" in fit_info:
        model_info["log_likelihood"] = fit_info["log_likelihood"]
    if getattr(lm_result, "re_random_method", None) == "sa":
        model_info["re_reference"] = "Stata xtreg, re sa"
    elif "log_likelihood" in fit_info:
        model_info["re_reference"] = "Gaussian maximum likelihood"
    elif "re_iterations" in fit_info:
        model_info["re_reference"] = "iterated GLS"
    else:
        model_info["re_reference"] = "plm(model='random', random.method=, effect=)"


def _re_components(lm_result: Any, model_info: Dict[str, Any]) -> None:
    """Write the random-effects variance components and theta.

    ``sigma_u`` / ``sigma_e`` are the square roots of the unit and the
    idiosyncratic variance, ``rho = sigma_u^2 / (sigma_u^2 + sigma_e^2)``
    and ``theta`` the GLS quasi-demeaning weight, one per unit; a scalar
    when every unit has the same number of periods (Stata ``xtreg, re
    theta``), else its minimum, median and maximum as Stata prints them.
    """
    try:
        vd = lm_result.variance_decomposition
        s2_u, s2_e = float(vd["Effects"]), float(vd["Residual"])
        model_info["sigma_u"] = float(np.sqrt(max(s2_u, 0.0)))
        model_info["sigma_e"] = float(np.sqrt(max(s2_e, 0.0)))
        total = s2_u + s2_e
        model_info["rho"] = float(s2_u / total) if total > 0 else float("nan")
        theta = np.asarray(lm_result.theta, dtype=float).ravel()
        theta = theta[np.isfinite(theta)]
        if theta.size:
            unique = np.unique(np.round(theta, 12))
            if unique.size == 1:
                model_info["theta"] = float(theta[0])
            else:
                model_info["theta"] = {
                    "min": float(theta.min()),
                    "median": float(np.median(theta)),
                    "max": float(theta.max()),
                }
    except (AttributeError, KeyError, TypeError, ValueError):
        return


def _model_test_from_own_variance(result: PanelResults) -> None:
    """Replace linearmodels' model F by the Wald test of the reported variance.

    linearmodels' ``f_statistic`` is the homoskedastic F whatever the
    covariance, so under ``cluster=`` the summary printed 12.29 where the
    clustered test of the same slopes (``sp.test``, ``xtreg ..., vce(cluster)``)
    is 28.49 (2026-10-23 audit data). The model test now uses the variance,
    small-sample convention and reference distribution of the coefficients:
    F(q, df) under t inference, Wald chi2(q) under z (``xtreg, re`` with
    ``ssc='stata'``).
    """
    from ..postestimation.hypothesis import test as _wald

    slopes = [
        str(n) for n in result.params.index if str(n) not in ("const", "Intercept")
    ]
    if not slopes:
        return
    diag = result.diagnostics
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=r"(?s)test\(.*has rank")
            out = _wald(result, [f"{n} = 0" for n in slopes])
        if out["df1"] < len(slopes):
            # a test of some slopes is not the model test; xtreg leaves it blank
            raise np.linalg.LinAlgError(
                f"the variance of the {len(slopes)} slopes has rank {out['df1']}"
            )
    except (MethodIncompatibility, np.linalg.LinAlgError, ValueError) as exc:
        # linearmodels' F ignores this variance, so it is not reported either
        diag.pop("F-statistic", None)
        diag.pop("F p-value", None)
        warnings.warn(
            "sp.panel: the model test of all slopes could not be computed "
            f"from the reported variance ({type(exc).__name__}: {exc}); it is "
            "left out of the diagnostics.",
            RuntimeWarning,
            stacklevel=4,
        )
        return
    diag.pop("F-statistic", None)
    diag.pop("F p-value", None)
    if out["distribution"] == "chi2":
        diag["Wald chi2"] = float(out["statistic"])
        diag["Prob > chi2"] = float(out["pvalue"])
    else:
        diag["F-statistic"] = float(out["statistic"])
        diag["F p-value"] = float(out["pvalue"])


# ======================================================================
# Native extended SE menu on the entity-within design
# ======================================================================


def _panel_bias_reduced(
    data: pd.DataFrame,
    dep_var: str,
    indep_vars: List[str],
    entity: str,
    time: str,
    formula: str,
    method: str,
    *,
    vce: Optional[str],
    cluster: Optional[Union[str, List[str], Tuple[str, str]]],
    conley_lat: Optional[str],
    conley_lon: Optional[str],
    conley_cutoff: Optional[float],
    weights: Optional[str],
    alpha: float,
    wild_reps: int = 999,
    wild_weight_type: str = "rademacher",
    seed: Optional[int] = None,
) -> PanelResults:
    """Bias-reduced / spatial / wild / two-way cluster SEs on the within design.

    The entity-demeaned (FE-absorbed) design is handed to the OLS helpers
    :func:`cr_vcov_ols` / :func:`two_way_correction_ols` / :func:`conley_vcov_ols`.
    Because OLS on the entity-demeaned design reproduces the linearmodels FE
    coefficients, and the adjustment includes the entity effects' leverage
    (:mod:`statspai.inference._absorbed_hat`), the panel FE
    ``vce="CR2"/"CR3"/"jackknife"/"conley"`` (and two-way ``cluster=[a, b]``)
    are numerically equal to their R references — the same anchors verified for
    ``sp.feols`` (Pustejovsky-Tipton 2018; Conley 1999 via Stata ``acreg``;
    Cameron-Gelbach-Miller 2011).

    Only the one-way entity fixed-effects design (``method='fe'``) is supported;
    other panel models keep the linearmodels SE menu.
    """
    from types import SimpleNamespace

    from ..inference.jackknife import (
        conley_vcov_ols,
        cr_vcov_ols,
        two_way_correction_ols,
    )

    if method != "fe":
        raise MethodIncompatibility(
            f"vce='{vce or 'twoway'}' (bias-reduced / spatial-HAC / two-way) is "
            f"only available for method='fe' (entity within design), got "
            f"method='{method}'.",
            recovery_hint="Use method='fe', or the linearmodels SE menu "
            "(robust=/cluster='entity'/'time'/'twoway') for other models.",
            diagnostics={"method": method, "vce": vce},
            alternative_functions=_PANEL_ALTERNATIVES,
        )
    if weights is not None:
        raise MethodIncompatibility(
            "Weighted panel FE is not supported for the bias-reduced / "
            "spatial-HAC / two-way SE menu.",
            recovery_hint="Drop weights= for vce='CR2'/'CR3'/'jackknife'/"
            "'conley' or two-way clustering.",
            diagnostics={"vce": vce},
            alternative_functions=_PANEL_ALTERNATIVES,
        )

    _cluster_is_pair = isinstance(cluster, (list, tuple))
    if _cluster_is_pair:
        mode = "twoway"
    elif vce == "conley":
        mode = "conley"
    elif vce == "wild":
        mode = "wild"
    else:
        mode = "cr"

    # Assemble the columns each mode needs and drop incomplete rows together so
    # coordinates / cluster ids stay row-aligned to the fitted sample.
    cols: List[str] = [dep_var] + list(indep_vars) + [entity]
    if mode == "twoway":
        c1, c2 = cluster[0], cluster[1]  # type: ignore[index]
        for c in (c1, c2):
            _require_panel_column(data, c, "cluster")
            if c not in cols:
                cols.append(c)
    elif mode == "conley":
        if conley_lat is None or conley_lon is None or conley_cutoff is None:
            raise MethodIncompatibility(
                "vce='conley' requires conley_lat=, conley_lon= and "
                "conley_cutoff= (km).",
                recovery_hint="Pass the coordinate columns and distance cutoff.",
                diagnostics={"vce": vce},
                alternative_functions=_PANEL_ALTERNATIVES,
            )
        for c in (conley_lat, conley_lon):
            _require_panel_column(data, c, "coordinate")
            if c not in cols:
                cols.append(c)
    else:
        ccol = entity if (cluster in (None, "entity")) else str(cluster)
        _require_panel_column(data, ccol, "cluster")
        if ccol not in cols:
            cols.append(ccol)

    work = data[cols].dropna().reset_index(drop=True)
    if len(work) <= len(indep_vars) + 1:
        raise DataInsufficient(
            "Too few complete rows for the panel within regression.",
            recovery_hint="Check for missing values in the regressors / "
            "coordinates / cluster columns.",
            diagnostics={"nobs": int(len(work)), "k": len(indep_vars)},
            alternative_functions=_PANEL_ALTERNATIVES,
        )

    # Entity within-transform (FE-absorbed design; no constant).
    dm = work.copy()
    for c in [dep_var] + list(indep_vars):
        dm[c] = work[c] - work.groupby(entity)[c].transform("mean")
    X = dm[list(indep_vars)].to_numpy(dtype=float)
    y = dm[dep_var].to_numpy(dtype=float)
    n, k = X.shape
    beta = np.linalg.solve(X.T @ X, X.T @ y)
    params = pd.Series(beta, index=list(indep_vars), name="parameter")
    shim = SimpleNamespace(data_info={"X": X, "y": y, "var_names": list(indep_vars)})

    n_clusters: Optional[int] = None
    wild_pvals: Optional[Dict[str, float]] = None
    wild_ci: Optional[Dict[str, Tuple[float, float]]] = None
    if mode == "cr":
        codes = pd.factorize(work[ccol])[0]
        power = 1.0 if vce in ("cr3", "jackknife") else 0.5
        std_errors = cr_vcov_ols(
            shim,
            codes,
            power=power,
            small_sample=False,
            absorbed=([(pd.factorize(work[entity])[0], None)], None),
        )
        n_clusters = int(codes.max()) + 1
        se_label = "CR3 (jackknife)" if vce in ("cr3", "jackknife") else "CR2"
        cluster_desc = ccol
    elif mode == "wild":
        # WCR wild cluster bootstrap (Cameron-Gelbach-Miller 2008) on the
        # within design — the SAME engine `sp.regress(vce="wild")` uses, so
        # panel FE wild is byte-identical to regress on the hand-demeaned
        # data with the same seed. SEs stay CR1; p-values / CIs come from
        # the bootstrap.
        from ..inference.jackknife import wild_cluster_boot

        se_vals: Dict[str, float] = {}
        wild_pvals = {}
        wild_ci = {}
        # Bootstrapping the already-demeaned design is valid only when every
        # entity lies in one cluster. Otherwise the flipped residuals are no
        # longer orthogonal to the entity dummies and the bootstrap must
        # re-absorb them in each draw (boottest after areg / reghdfe; the
        # same fix as hdfe_ols(wild=True) and sp.wild_cluster_boot).
        nested = bool((work.groupby(entity)[ccol].nunique(dropna=False) <= 1).all())
        reabsorb: Optional[Any] = None
        if not nested:
            from ._wild_fe import wild_cluster_fe

            ent_codes = pd.factorize(work[entity])[0]
            n_ent = int(ent_codes.max()) + 1
            cnt = np.bincount(ent_codes, minlength=n_ent).astype(float)

            def _demean(v: np.ndarray) -> np.ndarray:
                tot = np.zeros((n_ent,) + v.shape[1:])
                np.add.at(tot, ent_codes, v)
                means = tot / cnt.reshape((-1,) + (1,) * (v.ndim - 1))
                return np.asarray(v - means[ent_codes])

            cl_values = work[ccol].to_numpy()

            def _reabsorb(j: int) -> Dict[str, Any]:
                return wild_cluster_fe(
                    _demean,
                    y,
                    X,
                    cl_values,
                    j,
                    n_boot=wild_reps,
                    weight_type=wild_weight_type,
                    seed=seed,
                    alpha=alpha,
                )

            reabsorb = _reabsorb

        for j, v in enumerate(indep_vars):
            out = wild_cluster_boot(
                shim,
                work,
                cluster=ccol,
                variable=str(v),
                n_boot=wild_reps,
                weight_type=wild_weight_type,
                seed=seed,
                alpha=alpha,
            )
            se_vals[v] = float(out["se_cluster"])
            if reabsorb is not None:
                out = reabsorb(j)
            wild_pvals[v] = float(out["p_boot"])
            wild_ci[v] = (float(out["ci_boot"][0]), float(out["ci_boot"][1]))
        std_errors = pd.Series(se_vals)
        n_clusters = int(pd.factorize(work[ccol])[0].max()) + 1
        se_label = (
            f"wild cluster bootstrap (Cameron-Gelbach-Miller 2008, "
            f"{wild_reps} reps, {wild_weight_type})"
        )
        cluster_desc = ccol
    elif mode == "twoway":
        c1_codes = pd.factorize(work[c1])[0]
        c2_codes = pd.factorize(work[c2])[0]
        # pandas >= 3 dropped ``pd.factorize``'s accept-list-of-tuples path;
        # build a MultiIndex from the (c1, c2) pairs so the codes are stable
        # across the 2.x → 3.x transition. NaN on either side sorts to the
        # end of uniques and gets its own code, so ``dropna=False`` is the
        # natural default here (we keep NaN pairs as their own cluster
        # to avoid silently changing the cluster count relative to pandas 2.x).
        c12_codes = pd.factorize(
            pd.MultiIndex.from_arrays([work[c1].to_numpy(), work[c2].to_numpy()]),
        )[0]
        std_errors = two_way_correction_ols(
            shim, c1_codes, c2_codes, c12_codes, small_sample=True, who="panel"
        )
        n_clusters = min(int(c1_codes.max()) + 1, int(c2_codes.max()) + 1)
        se_label = "Two-way cluster (CGM 2011)"
        cluster_desc = f"[{c1}, {c2}]"
    else:  # conley
        std_errors = conley_vcov_ols(
            shim, work, conley_lat, conley_lon, float(conley_cutoff)
        )
        se_label = "Conley spatial HAC"
        cluster_desc = None

    std_errors = pd.Series(
        [float(std_errors[v]) for v in indep_vars],
        index=list(indep_vars),
        name="std_error",
    )

    # t-inference df: G-1 for cluster-based SEs, n-k otherwise (Conley).
    df_resid = (n_clusters - 1) if n_clusters is not None else (n - k)
    resid = y - X @ beta

    model_info: Dict[str, Any] = {
        "model_type": _METHOD_NAMES.get(method, method),
        "method": method,
        "robust": se_label,
        "vce": vce if vce is not None else "twoway",
        "cluster": cluster_desc,
    }
    if n_clusters is not None:
        model_info["n_clusters"] = n_clusters
        _maybe_warn_few_clusters(n_clusters, cluster_desc)
    if mode == "wild":
        model_info["n_boot"] = wild_reps

    data_info = {
        "nobs": int(n),
        "df_model": int(k),
        "df_resid": int(df_resid),
        "dependent_var": dep_var,
        "fitted_values": (X @ beta).ravel(),
        "residuals": resid.ravel(),
    }
    diagnostics = {
        "R-squared (within)": float(
            1.0 - (resid @ resid) / float(((y - y.mean()) ** 2).sum())
        ),
    }

    model_info["alpha"] = alpha
    res = PanelResults(
        params=params,
        std_errors=std_errors,
        model_info=model_info,
        data_info=data_info,
        diagnostics=diagnostics,
        _panel_data=data,
        _formula=formula,
        _entity=entity,
        _time=time,
        _dep_var=dep_var,
        _indep_vars=list(indep_vars),
        _method=method,
        _lm_result=None,
    )
    if wild_pvals is not None:
        # Point estimates + CR1 SEs stand; p-values and CIs come from the
        # wild bootstrap (mirrors sp.regress(vce="wild")).
        res.pvalues = pd.Series(
            [wild_pvals[v] for v in indep_vars], index=list(indep_vars)
        )
        res.conf_int_lower = pd.Series(
            [wild_ci[v][0] for v in indep_vars], index=list(indep_vars)
        )
        res.conf_int_upper = pd.Series(
            [wild_ci[v][1] for v in indep_vars], index=list(indep_vars)
        )
        # conf_int() / summary() report these, not estimate +/- t x SE
        res.data_info = dict(
            res.data_info or {},
            stored_ci={
                "alpha": float(alpha),
                "method": "wild cluster bootstrap percentile-t intervals",
            },
        )
    return res


# ======================================================================
# Correlated Random Effects (Mundlak / Chamberlain)
# ======================================================================


def _fit_cre(
    data: pd.DataFrame,
    dep_var: str,
    indep_vars: List[str],
    entity: str,
    time: str,
    formula: str,
    cre_method: str,
    robust: str,
    cluster: Optional[str],
    weights: Optional[str],
    alpha: float,
    ssc: Optional[str] = None,
    balance: bool = False,
    cre_estimator: str = "gls",
) -> PanelResults:
    """
    Correlated Random Effects: adds unit-level regressors to a RE model.

    Mundlak (1978): the entity-level means of all X variables.
    Chamberlain (1982): the X variables of every period (balanced panels;
    see :mod:`._chamberlain`).
    """
    # linearmodels is a core dependency (see pyproject.toml ``dependencies``);
    # import lazily here without masking a broken install as optional.
    from statsmodels.tools import add_constant

    # The unit means are those of the estimation sample. Means that also took
    # in the rows a missing outcome (or another regressor) removes left the
    # slopes different from the within estimates they are equal to.
    needed = [dep_var, *indep_vars, entity, time]
    needed += [c for c in (cluster, weights) if isinstance(c, str) and c in data]
    df = data.dropna(subset=list(dict.fromkeys(needed))).copy()
    if cre_method == "chamberlain":
        if balance and len(df):
            cells = df.groupby(entity)[time].transform("nunique")
            df = df[cells == df[time].nunique()]
            data = df  # what the result keeps for its own diagnostics
        if len(df) == 0:
            raise DataInsufficient(
                "sp.panel(method='chamberlain'): no unit has complete rows in "
                "every period.",
                recovery_hint="Check the missing values, or use "
                "method='mundlak' on the unbalanced panel.",
                diagnostics={"n_rows": int(len(data))},
                alternative_functions=_PANEL_ALTERNATIVES,
            )
        layout = balanced_layout(df, entity, time)

    kept, omitted = _drop_absorbed_regressors(
        df, dep_var, list(indep_vars), entity, time, "pooled"
    )
    if omitted:
        warnings.warn(
            f"sp.panel(method={cre_method!r}): {omitted} omitted because of "
            "collinearity with the constant and the other regressors.",
            UserWarning,
            stacklevel=external_stacklevel(),
        )
        indep_vars = kept

    if cre_method == "chamberlain":
        wide, wide_names = wide_columns(df, indep_vars, layout)
    if cre_estimator == "minimum_distance":
        return _fit_chamberlain_md(
            df=df,
            dep_var=dep_var,
            indep_vars=indep_vars,
            entity=entity,
            time=time,
            formula=formula,
            robust=robust,
            cluster=cluster,
            ssc=ssc,
            layout=layout,
        )

    if cre_method == "mundlak":
        # Mundlak: add entity-level means of each X
        mundlak_vars = []
        for var in indep_vars:
            mean_col = f"_mean_{var}"
            df[mean_col] = df.groupby(entity)[var].transform("mean")
            mundlak_vars.append(mean_col)
        # The mean of a regressor that is constant within units is the
        # regressor itself, and the means of period dummies are constants
        # in a balanced panel: such a mean adds a column but no rank, and
        # the device needs only the means that do.
        complete = df[[dep_var] + indep_vars + mundlak_vars].dropna()
        design = np.column_stack(
            [np.ones(len(complete)), complete[indep_vars + mundlak_vars].to_numpy()]
        )
        design = design / np.where(
            np.linalg.norm(design, axis=0) > 0, np.linalg.norm(design, axis=0), 1.0
        )
        independent = _independent_columns(
            design, ["const"] + indep_vars + mundlak_vars
        )
        cre_means_omitted = [m for m in mundlak_vars if m not in independent]
        mundlak_vars = [m for m in mundlak_vars if m in independent]
        all_exog = indep_vars + mundlak_vars
    else:
        # Chamberlain: the regressors of every period, constant within unit.
        # The copies of a regressor that does not vary within units, and
        # those of a period dummy, add columns but no rank.
        x = df[indep_vars].to_numpy(dtype=float)
        require_between_df(
            layout.n_units,
            between_rank(np.hstack([x[layout.rows].mean(axis=1), wide])),
        )
        independent = _independent_columns(
            np.column_stack([np.ones(len(df)), x, wide[layout.unit]]),
            ["const", *indep_vars, *wide_names],
        )
        lambdas = [name for name in wide_names if name in independent]
        cre_means_omitted = [name for name in wide_names if name not in lambdas]
        at = [wide_names.index(name) for name in lambdas]
        added = pd.DataFrame(wide[layout.unit][:, at], index=df.index, columns=lambdas)
        df = pd.concat([df, added], axis=1)
        all_exog = indep_vars + lambdas

    panel_data = df.set_index([entity, time])
    dep = _indexed_columns(panel_data, [dep_var])[dep_var]
    exog = add_constant(_indexed_columns(panel_data, all_exog))

    cov_kwargs = (
        {"cov_type": "unadjusted"}
        if ssc is not None
        else _build_cov_kwargs(robust, cluster, panel_data, entity, time)
    )
    # theta from the fit without the unit means: they add columns but no
    # rank, and linearmodels' variance components count columns (see _cre).
    # The columns of the projection do add rank to the between regression.
    lm_result = fit_cre(
        dep, exog, [c for c in exog.columns if c.startswith("_mean_")], cov_kwargs
    )
    ssc_inf = None
    if ssc is not None:
        ssc_inf = panel_ssc_inference(
            ssc=ssc,
            method=cre_method,
            data=df,
            dep_var=dep_var,
            exog=list(all_exog),
            entity=entity,
            time=time,
            robust=robust,
            cluster=cluster,
            weights=weights,
            lm_result=lm_result,
        )

    result = _convert_lm_result(
        lm_result,
        cre_method,
        dep_var,
        indep_vars,
        entity,
        time,
        formula,
        robust,
        cluster,
        data,
        ssc_inf=ssc_inf,
        alpha=alpha,
    )
    if weights is None:
        # A CRE fit is ``xtreg y x xbar, re``: report xtreg's within /
        # between / overall R-squared of the whole design, as after
        # method='re' (linearmodels' 1 - SSR/SST versions go to
        # model_info['r2_linearmodels']).
        _use_xtreg_rsquared(result, df, dep_var, list(all_exog), entity)

    # Test: are the added terms jointly significant?
    # (after 'mundlak', equivalent to the Hausman test)
    if cre_method == "mundlak":
        result.model_info["cre_means"] = [m[len("_mean_") :] for m in mundlak_vars]
        result.model_info["cre_means_omitted"] = [
            m[len("_mean_") :] for m in cre_means_omitted
        ]
        _cre_wald(result, "_mean_", "Mundlak terms")
    else:
        result.model_info["cre_estimator"] = "gls"
        result.model_info["projection_periods"] = [
            period_label(p) for p in layout.periods
        ]
        result.model_info["projection_omitted"] = cre_means_omitted
        result.model_info["omitted"] = omitted
        _cre_wald(result, PREFIX, "Chamberlain terms")
    return result


def _cre_wald(result: PanelResults, prefix: str, label: str) -> None:
    """Wald test that the unit-level terms of a CRE fit are zero (the
    regressors are unrelated to the unit effect, so RE is consistent)."""
    names = [str(k) for k in result.params.index if str(k).startswith(prefix)]
    if not names:
        return
    diagnostics = result.diagnostics
    diagnostics[label] = len(names)
    coefs = result.params[names].to_numpy(dtype=float)
    try:
        v_sub = result.data_info["vcov"].loc[names, names].to_numpy(dtype=float)
        # with fewer clusters than terms, those Stata's `test` keeps
        wald, wald_df, _ = wald_or_drop(
            coefs, v_sub, "sp.panel: the CRE / Mundlak test", names=names
        )
        if not wald_df:
            raise np.linalg.LinAlgError(
                f"the variance of the {len(names)} terms has rank 0"
            )
        wald_p = float(stats.chi2.sf(wald, wald_df))
    except Exception as exc:
        # This Wald test IS the FE-vs-RE decision the user runs CRE for;
        # don't drop it silently (CLAUDE.md §7).
        diagnostics["CRE Wald error"] = f"{type(exc).__name__}: {exc}"
        warnings.warn(
            f"CRE/Mundlak Wald test (FE-vs-RE diagnostic) could not "
            f"be computed ({type(exc).__name__}: {exc}); it is absent "
            f"from result.diagnostics. The coefficient estimates are "
            f"unaffected.",
            RuntimeWarning,
            stacklevel=external_stacklevel(),
        )
        return
    diagnostics["CRE Wald chi2"] = wald
    diagnostics["CRE Wald df"] = wald_df
    diagnostics["CRE Wald p-value"] = wald_p
    diagnostics["CRE interpretation"] = (
        "Reject H0: use FE" if wald_p < 0.05 else "Cannot reject H0: RE is efficient"
    )


def _fit_chamberlain_md(
    df: pd.DataFrame,
    dep_var: str,
    indep_vars: List[str],
    entity: str,
    time: str,
    formula: str,
    robust: str,
    cluster: Any,
    ssc: Optional[str],
    layout: BalancedPanel,
) -> PanelResults:
    """Chamberlain's minimum-distance estimator (see :mod:`._chamberlain`)."""
    if cluster not in (None, "entity", entity) or robust not in (
        "nonrobust",
        "robust",
    ):
        raise _panel_method_error(
            "sp.panel(cre_estimator='minimum_distance') treats the units as "
            "independent and allows any covariance over time within a unit; "
            f"robust={robust!r}, cluster={cluster!r} is another variance.",
            diagnostics={"robust": robust, "cluster": cluster},
            recovery_hint="Pass robust='nonrobust' or 'robust' (the same as "
            "cluster='entity'), or use cre_estimator='gls'.",
        )
    if ssc is None:
        raise _panel_method_error(
            "ssc='linearmodels' is not defined for "
            "cre_estimator='minimum_distance'.",
            diagnostics={"ssc": "linearmodels"},
            recovery_hint="Omit ssc= for the standard errors of R plm::piest, "
            "or pass ssc='stata' for those of a Stata gmm.",
        )
    is_robust = robust == "robust" or cluster is not None
    x = df[indep_vars].to_numpy(dtype=float)[layout.rows]
    fixed = (x == x[:, :1]).all(axis=(0, 1))
    varying = [v for v, f in zip(indep_vars, fixed) if not f]
    # every period has its intercept: what does not vary within both units
    # and periods has no slope of its own
    slopes, omitted = _drop_absorbed_regressors(
        df, dep_var, varying, entity, time, "twoway"
    )
    if not slopes:
        raise MethodIncompatibility(
            "sp.panel(method='chamberlain', cre_estimator='minimum_distance'): "
            f"no regressor of {indep_vars} varies within units and periods, "
            "so no slope is identified.",
            recovery_hint="Use cre_estimator='gls' or method='re'.",
            diagnostics={"omitted": omitted},
            alternative_functions=_PANEL_ALTERNATIVES,
        )
    if omitted:
        warnings.warn(
            "sp.panel(method='chamberlain', cre_estimator='minimum_distance'): "
            f"{omitted} omitted because the period intercepts absorb them (no "
            "variation left within units and periods, or collinear with the "
            "other regressors).",
            UserWarning,
            stacklevel=external_stacklevel(),
        )
        indep_vars = [v for v in indep_vars if v not in omitted]
        x = df[indep_vars].to_numpy(dtype=float)[layout.rows]
    wide, wide_names = wide_columns(df, indep_vars, layout)
    require_between_df(layout.n_units, between_rank(wide))
    independent = _independent_columns(
        np.column_stack([np.ones(layout.n_units), wide]), ["const", *wide_names]
    )
    used = [name for name in wide_names if name in independent]
    fit = fit_minimum_distance(
        y=df[dep_var].to_numpy(dtype=float)[layout.rows],
        x=x,
        x_names=indep_vars,
        w=wide[:, [wide_names.index(name) for name in used]],
        w_names=used,
        robust=is_robust,
        restricted_omega=ssc == "none",
        independent=_independent_columns,
    )
    few_units = few_units_messages(
        n=layout.n_units,
        t=layout.n_periods,
        p=len(used),
        df=fit["df"],
        robust=is_robust,
        restricted_omega=ssc == "none",
    )
    for message in few_units:
        warnings.warn(message, AssumptionWarning, stacklevel=external_stacklevel())

    index = pd.Index(fit["names"])
    cov = pd.DataFrame(fit["cov"], index=index, columns=index)
    fitted, residuals = np.empty(len(df)), np.empty(len(df))
    fitted[layout.rows] = fit["fitted"]
    residuals[layout.rows] = fit["residuals"]
    p_value = float(stats.chi2.sf(fit["chi2"], fit["df"]))
    labels = [period_label(p) for p in layout.periods]
    model_info: Dict[str, Any] = {
        "model_type": "Chamberlain CRE (minimum distance)",
        "method": "chamberlain",
        "cre_estimator": "minimum_distance",
        "robust": robust,
        "cluster": cluster,
        "link": "identity",
        "formula": formula,
        "ssc": ssc,
        "ssc_reference": (
            "R plm::piest: variance of the reduced form at the restricted residuals"
            if ssc == "none"
            else "Stata gmm with the inverse variance of the reduced form as "
            "weight: that variance at the unrestricted residuals, divisor N"
        ),
        "vce_type": "robust" if is_robust else "unadjusted",
        "vcov_label": "minimum distance; units "
        f"{'heteroskedastic' if is_robust else 'homoskedastic'}, "
        "any covariance over time",
        # shown with the standard errors in summary() and the agent payload
        "convention_notes": few_units,
        "projection_periods": labels,
        "period_intercepts": dict(zip(labels, map(float, fit["intercepts"]))),
        "projection_omitted": [n for n in wide_names if n not in fit["names"]],
        "omitted": omitted,
    }
    result = PanelResults(
        params=pd.Series(fit["theta"], index=index),
        std_errors=pd.Series(np.sqrt(np.diag(fit["cov"])), index=index),
        model_info=model_info,
        data_info={
            "nobs": int(len(df)),
            "n_groups": layout.n_units,
            "df_model": len(index),
            "df_resid": int(len(df) - len(index) - layout.n_periods),
            "dependent_var": dep_var,
            "fitted_values": fitted,
            "residuals": residuals,
            "sample_index": df.index,
            "vcov": cov,
            "inference": "z",
            "pi": pd.DataFrame(fit["pi"], index=labels, columns=used),
        },
        diagnostics={
            "R-squared": float("nan"),
            "N entities": layout.n_units,
            "N time periods": layout.n_periods,
            "Minimum distance chi2": fit["chi2"],
            "Minimum distance df": fit["df"],
            "Minimum distance p-value": p_value,
        },
        _panel_data=df,
        _formula=formula,
        _entity=entity,
        _time=time,
        _dep_var=dep_var,
        _indep_vars=list(indep_vars),
        _method="chamberlain",
        _lm_result=None,
    )
    added = pd.DataFrame(
        wide[layout.unit][:, [wide_names.index(n) for n in used]],
        index=df.index,
        columns=used,
    )
    _use_xtreg_rsquared(
        result, pd.concat([df, added], axis=1), dep_var, [*indep_vars, *used], entity
    )
    del result.model_info["r2_linearmodels"]
    del result.diagnostics["R-squared"]
    _cre_wald(result, PREFIX, "Chamberlain terms")
    return result


# ======================================================================
# Dynamic panel GMM (Arellano-Bond / Blundell-Bond)
# ======================================================================


def _fit_gmm(
    data: pd.DataFrame,
    dep_var: str,
    indep_vars: List[str],
    entity: str,
    time: str,
    formula: str,
    gmm_method: str,
    lags: int,
    gmm_lags: Tuple[int, Optional[int]],
    twostep: bool,
    robust: bool,
    alpha: float,
) -> PanelResults:
    """Route to existing xtabond implementation and wrap as PanelResults."""
    from ..gmm.arellano_bond import xtabond

    causal_result = xtabond(
        data=data,
        y=dep_var,
        x=indep_vars if indep_vars else None,
        id=entity,
        time=time,
        lags=lags,
        gmm_lags=gmm_lags,
        method=gmm_method,
        twostep=twostep,
        robust=robust,
        alpha=alpha,
    )

    # Convert CausalResult detail into PanelResults format
    if (
        causal_result.detail is not None
        and "coefficient" in causal_result.detail.columns
    ):
        params = pd.Series(
            causal_result.detail["coefficient"].values,
            index=causal_result.detail["variable"].values,
        )
        std_errors = pd.Series(
            causal_result.detail["se"].values,
            index=causal_result.detail["variable"].values,
        )
    else:
        params = causal_result.params
        std_errors = causal_result.std_errors

    method_key = {"difference": "ab", "system": "system", "ah": "ah"}[gmm_method]

    model_info: Dict[str, Any] = {
        "model_type": _METHOD_NAMES.get(method_key, gmm_method),
        "method": method_key,
        "robust": "robust" if robust else "nonrobust",
        "twostep": twostep,
        "gmm_lags": gmm_lags,
    }
    # Merge in the GMM-specific diagnostics
    model_info.update(
        {k: v for k, v in causal_result.model_info.items() if k not in model_info}
    )

    data_info = {
        "nobs": causal_result.n_obs,
        "dependent_var": dep_var,
        "df_resid": max(causal_result.n_obs - len(params), 1),
    }

    diagnostics = {}
    mi = causal_result.model_info
    if "ar1_z" in mi:
        diagnostics["AR(1) z"] = mi["ar1_z"]
        diagnostics["AR(1) p-value"] = mi["ar1_p"]
    if "ar2_z" in mi:
        diagnostics["AR(2) z"] = mi["ar2_z"]
        diagnostics["AR(2) p-value"] = mi["ar2_p"]
    if "hansen_stat" in mi:
        diagnostics["Hansen J"] = mi["hansen_stat"]
        diagnostics["Hansen df"] = mi["hansen_df"]
        diagnostics["Hansen p-value"] = mi["hansen_p"]
    if "n_units" in mi:
        diagnostics["N entities"] = mi["n_units"]
    if "n_instruments" in mi:
        diagnostics["N instruments"] = mi["n_instruments"]

    model_info["alpha"] = alpha
    return PanelResults(
        params=params,
        std_errors=std_errors,
        model_info=model_info,
        data_info=data_info,
        diagnostics=diagnostics,
        _panel_data=data,
        _formula=formula,
        _entity=entity,
        _time=time,
        _dep_var=dep_var,
        _indep_vars=indep_vars,
        _method=method_key,
    )


# ======================================================================
# panel_compare — multi-method comparison
# ======================================================================


@records_call("panel_compare")
@accepts_formula_first()
@accepts_aliases(id="entity", vce="robust")
def panel_compare(
    data: pd.DataFrame,
    formula: str,
    entity: str,
    time: str,
    methods: Optional[List[str]] = None,
    robust: str = "nonrobust",
    cluster: Optional[str] = None,
    **kwargs: Any,
) -> pd.DataFrame:
    """
    Estimate the same model with multiple methods and compare.

    Parameters
    ----------
    data : pd.DataFrame
    formula : str
    entity, time : str
    methods : list of str, optional
        Methods to compare. Default: ['pooled', 'fe', 're', 'twoway', 'mundlak'].
    robust, cluster : str
        Passed to each ``panel()`` call.

    Returns
    -------
    pd.DataFrame
        Comparison table with coefficients, SEs, and diagnostics.

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np, pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> rows = []
    >>> for i in range(40):
    ...     alpha = rng.normal()
    ...     for t in range(5):
    ...         edu, exp = rng.normal(), rng.normal()
    ...         wage = 1.0 + 0.5 * edu - 0.3 * exp + alpha + rng.normal(0, 0.5)
    ...         rows.append({"id": i, "year": t, "wage": wage,
    ...                      "edu": edu, "exp": exp})
    >>> df = pd.DataFrame(rows)
    >>> comparison = sp.panel_compare(
    ...     df, "wage ~ edu + exp", entity="id", time="year",
    ...     methods=["pooled", "fe", "re"],
    ... )
    >>> isinstance(comparison, pd.DataFrame)
    True
    >>> bool("edu" in comparison.index)  # one row per coefficient
    True
    """
    if methods is None:
        methods = ["pooled", "fe", "re", "twoway", "mundlak"]

    results: Dict[str, Union[PanelResults, str]] = {}
    for m in methods:
        try:
            r = panel(
                data,
                formula,
                entity,
                time,
                method=m,
                robust=robust,
                cluster=cluster,
                **kwargs,
            )
            results[_METHOD_NAMES.get(m, m)] = r
        except Exception as e:  # noqa: BLE001 - best-effort comparison table
            # Orchestration glue: one failing method must not sink the
            # table, but the failure has to be loud (CLAUDE.md §3.7), not a
            # silent "error" cell.
            from ..workflow._degradation import record_degradation

            record_degradation(
                None,
                section=f"panel_compare method={m!r}",
                exc=e,
                detail="the column is marked 'error' in the comparison table",
            )
            results[_METHOD_NAMES.get(m, m)] = str(e)

    # Build comparison DataFrame
    # Gather all variable names
    all_vars: List[Any] = []
    for name, entry in results.items():
        if isinstance(entry, PanelResults):
            for v in entry.params.index:
                if v not in all_vars:
                    all_vars.append(v)

    rows: List[Dict[str, Any]] = []
    for var in all_vars:
        row = {"Variable": var}
        for name, entry in results.items():
            if isinstance(entry, PanelResults):
                coef = entry.params.get(var, np.nan)
                se = entry.std_errors.get(var, np.nan)
                pvals = entry.pvalues
                if isinstance(pvals, pd.Series):
                    pv = pvals.get(var, np.nan)
                elif hasattr(pvals, "__getitem__") and var in entry.params.index:
                    idx = list(entry.params.index).index(var)
                    pv = float(pvals[idx]) if idx < len(pvals) else np.nan
                else:
                    pv = np.nan
                if pv < 0.01:
                    stars = "***"
                elif pv < 0.05:
                    stars = "**"
                elif pv < 0.1:
                    stars = "*"
                else:
                    stars = ""
                row[name] = f"{coef:.4f}{stars}" if not np.isnan(coef) else ""
                row[f"{name} (SE)"] = f"({se:.4f})" if not np.isnan(se) else ""
            else:
                row[name] = "error"
                row[f"{name} (SE)"] = ""
        rows.append(row)

    # Add diagnostics rows
    for diag_key in ["R-squared", "N entities", "N time periods"]:
        row = {"Variable": diag_key}
        for name, entry in results.items():
            if isinstance(entry, PanelResults):
                val = entry.diagnostics.get(diag_key, np.nan)
                if isinstance(val, float):
                    row[name] = f"{val:.4f}"
                elif isinstance(val, int):
                    row[name] = str(val)
                else:
                    row[name] = ""
            else:
                row[name] = ""
            row[f"{name} (SE)"] = ""
        rows.append(row)

    # N obs
    row = {"Variable": "N obs"}
    for name, entry in results.items():
        if isinstance(entry, PanelResults):
            row[name] = str(entry.data_info.get("nobs", ""))
        else:
            row[name] = ""
        row[f"{name} (SE)"] = ""
    rows.append(row)

    df_out = pd.DataFrame(rows).set_index("Variable")
    # Interleave coef and SE columns
    ordered_cols = []
    for name in results.keys():
        ordered_cols.append(name)
        se_col = f"{name} (SE)"
        if se_col in df_out.columns:
            ordered_cols.append(se_col)

    return df_out[[c for c in ordered_cols if c in df_out.columns]]


# ======================================================================
# Keep old class name for backward compatibility
# ======================================================================


class PanelRegression:
    """Deprecated: use ``panel()`` directly. Kept for backward compatibility.

    Construct with the same keyword arguments as :func:`panel`, then call
    :meth:`fit`; the result is an ordinary :class:`PanelResults`. New code
    should call ``sp.panel(...)`` instead.

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np, pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> rows = []
    >>> for i in range(40):
    ...     alpha = rng.normal()
    ...     for t in range(5):
    ...         x1, x2 = rng.normal(), rng.normal()
    ...         y = 1.0 + 0.5 * x1 - 0.3 * x2 + alpha + rng.normal(0, 0.5)
    ...         rows.append({"id": i, "year": t, "y": y, "x1": x1, "x2": x2})
    >>> df = pd.DataFrame(rows)
    >>> model = sp.PanelRegression(data=df, formula="y ~ x1 + x2",
    ...                            entity="id", time="year", method="fe")
    >>> res = model.fit()
    >>> isinstance(res, sp.PanelResults)
    True
    """

    def __init__(self, **kwargs: Any) -> None:
        self._kwargs = kwargs

    def fit(self) -> PanelResults:
        return panel(**self._kwargs)
