"""
Unified panel regression module for StatsPAI.

Provides a single entry point ``panel()`` covering all panel estimators:

**Static models** — FE, RE, Between, First Difference, Pooled OLS, Two-way FE
**Correlated RE** — Mundlak (1978), Chamberlain (1982)
**Dynamic panel** — Arellano-Bond, Blundell-Bond (System GMM)
**HDFE absorption** — high-dimensional fixed-effects OLS (Stata's reghdfe /
R's fixest)

All results return ``PanelResults`` with built-in diagnostics:

>>> import numpy as np, pandas as pd
>>> import statspai as sp
>>> rng = np.random.default_rng(0)
>>> ids = np.repeat(np.arange(50), 6)
>>> alpha_i = rng.normal(size=50)[ids]
>>> x1 = rng.normal(size=300) + 0.5 * alpha_i
>>> x2 = rng.normal(size=300)
>>> y = 1.0 + 0.5 * x1 - 0.3 * x2 + alpha_i + rng.normal(size=300)
>>> df = pd.DataFrame({"id": ids, "t": np.tile(np.arange(6), 50),
...                    "y": y, "x1": x1, "x2": x2})
>>> result = sp.panel(df, "y ~ x1 + x2", entity='id', time='t')
>>> type(result).__name__
'PanelResults'
>>> result.params.round(1).to_dict()
{'x1': 0.5, 'x2': -0.3}
>>> haus = result.hausman_test()        # FE vs RE
>>> lm = result.bp_lm_test()            # Pooled vs RE
>>> ftest = result.f_test_effects()     # Joint significance of FE
>>> ftest["df1"], ftest["df2"]
(49, 248)
>>> cmp = result.compare('re')          # Side-by-side comparison

References
----------
Wooldridge, J.M. (2010). Econometric Analysis of Cross Section and Panel Data.
Mundlak, Y. (1978). "On the Pooling of Time Series and Cross Section Data."
Chamberlain, G. (1982). "Multivariate Regression Models for Panel Data."
Arellano, M. and Bond, S. (1991). "Some Tests of Specification for Panel Data."
Blundell, R. and Bond, S. (1998). "Initial Conditions and Moment Restrictions."
Hausman, J.A. (1978). "Specification Tests in Econometrics."
Breusch, T.S. and Pagan, A.R. (1980). "The Lagrange Multiplier Test."
Pesaran, M.H. (2004). "General Diagnostic Tests for Cross Section Dependence."
Correia, S. (2017). "Linear Models with High-Dimensional Fixed Effects."
"""

from typing import Any, Dict, Optional, Union

from .._aliases import accepts_aliases, accepts_formula_first
from .._input_validation import MissingPolicy, checks_input
from ..exceptions import MethodIncompatibility
from .feols import FEOLSResult
from .feols import feols as hdfe_feols
from .feols import hdfe_ols
from .hdfe import Absorber, SlopeSpec, absorb_ols, demean
from .panel_binary import panel_logit, panel_probit
from .panel_plots import plot_within_between

# Underlying estimators
from .panel_reg import PanelCompareResults, PanelRegression, PanelResults, balance_panel
from .panel_reg import panel as _panel_classical
from .panel_reg import panel_compare

# ═══════════════════════════════════════════════════════════════════════
#  Unified dispatcher — sp.panel(..., method=...)
# ═══════════════════════════════════════════════════════════════════════
#
# The classical panel() supports method= for fe / re / be / fd / pooled /
# twoway / mundlak / chamberlain / ab / system.  v1.10 adds:
#
#   • Case-insensitive aliases for the 10 classical methods
#     (fixed → fe, random → re, between → be, first_difference → fd,
#      pooled_ols → pooled, two_way → twoway, gmm → ab,
#      arellano_bond → ab, blundell_bond → system, system_gmm → system).
#
#   • New method='hdfe' route to ``feols.hdfe_ols`` for high-dimensional
#     fixed-effects absorption (Stata's reghdfe / R's fixest::feols).
#
# panel_logit / panel_probit / interactive_fe / panel_unitroot have a
# different (data, y, x, id, time)-style signature and are intentionally
# NOT in the dispatcher — they remain accessible as standalone functions.

_PANEL_METHOD_ALIASES: Dict[str, str] = {
    # --- Static models ---
    "fe": "fe",
    "fixed": "fe",
    "fixed_effects": "fe",
    "within": "fe",
    "re": "re",
    "random": "re",
    "random_effects": "re",
    "be": "be",
    "between": "be",
    "between_effects": "be",
    "mle": "mle",
    "re_mle": "mle",
    "fd": "fd",
    "first_difference": "fd",
    "first_diff": "fd",
    "pooled": "pooled",
    "pooled_ols": "pooled",
    "pols": "pooled",
    "ols": "pooled",
    "twoway": "twoway",
    "two_way": "twoway",
    "two_way_fe": "twoway",
    "twoway_fe": "twoway",
    "2way": "twoway",
    "twfe": "twoway",
    # --- Correlated random effects ---
    "mundlak": "mundlak",
    "mundlak_cre": "mundlak",
    "chamberlain": "chamberlain",
    "chamberlain_cre": "chamberlain",
    # --- Dynamic panel (GMM) ---
    "ab": "ab",
    "arellano_bond": "ab",
    "gmm": "ab",
    "diff_gmm": "ab",
    "difference_gmm": "ab",
    "system": "system",
    "system_gmm": "system",
    "blundell_bond": "system",
    "ah": "ah",
    "anderson_hsiao": "ah",
    "bb": "system",
    # --- HDFE absorption (new in v1.10) ---
    "hdfe": "hdfe",
    "feols": "hdfe",
    "reghdfe": "hdfe",
    "absorbed_ols": "hdfe",
}

_CLASSICAL_PANEL_METHODS = frozenset(
    {
        "fe",
        "re",
        "be",
        "mle",
        "fd",
        "pooled",
        "twoway",
        "mundlak",
        "chamberlain",
        "ab",
        "system",
        "ah",
    }
)


@accepts_formula_first()
@accepts_aliases(id="entity")
@checks_input("panel", outcome=("formula",))
def panel(
    data: Any = None,
    formula: Optional[str] = None,
    entity: Optional[str] = None,
    time: Optional[str] = None,
    *,
    method: str = "fe",
    missing: MissingPolicy = "drop",
    **kwargs: Any,
) -> Union[PanelResults, FEOLSResult]:
    """Unified panel-regression dispatcher.

    Parameters
    ----------
    data : DataFrame
    formula : str
        Patsy-style outcome ~ regressors specification.
    entity : str
        Cross-section identifier column.
    time : str
        Time identifier column. Optional for ``fe``, ``re``, ``be`` and
        ``pooled``, which use only the grouping (Stata ``xtset id``): the
        rows of each unit are then numbered in the order they appear.
    method : str, default ``'fe'``
        Estimator family:

        - **Static:** ``fe`` / ``fixed``, ``re`` / ``random``,
          ``be`` / ``between``, ``fd`` / ``first_difference``,
          ``pooled`` / ``pooled_ols``, ``twoway`` / ``two_way``.
        - **Correlated random effects:** ``mundlak`` (unit means),
          ``chamberlain`` (the regressors of every period; balanced panels;
          ``cre_estimator='gls'`` or ``'minimum_distance'``).
        - **Dynamic GMM:** ``ab`` / ``arellano_bond`` / ``gmm``,
          ``system`` / ``blundell_bond`` / ``system_gmm``.
        - **HDFE absorption:** ``hdfe`` / ``feols`` / ``reghdfe``
          (high-dimensional fixed-effects OLS).
    **kwargs
        Forwarded to the chosen estimator.  Classical methods accept
        ``robust`` / ``cluster`` / ``weights`` / ``alpha`` /
        ``balance`` / ``lags`` / ``gmm_lags``, plus (for ``method='fe'``)
        the extended SE menu ``vce='CR2'/'CR3'/'jackknife'/'conley'/'wild'``,
        two-way ``cluster=['a', 'b']``, ``conley_lat/lon/cutoff`` and
        ``wild_reps`` / ``seed``.  HDFE accepts ``cluster`` / ``vce`` /
        ``se_type`` / ``wild`` / ``alpha`` etc.; ``robust=True`` there is
        ``vce='robust'``, the heteroskedasticity-robust HC1 of Stata
        ``areg, robust`` / ``reghdfe, vce(robust)``. That differs from
        ``method='fe'``, where ``robust='robust'`` clusters on the entity
        as ``xtreg, fe vce(robust)`` does; for the same SEs under
        ``method='hdfe'`` pass ``cluster='<entity>'``.
    missing : {'drop', 'raise'} or dict, default 'drop'
        Rows with a missing value in a column the call uses (outcome,
        regressors, weights, cluster). ``'drop'`` deletes them listwise and
        reports the count; ``'raise'`` refuses the data with a
        ``DataInsufficient`` that names each column and its count.
        A dict sets the rule per role, e.g. ``{'response': 'raise',
        'predictors': 'drop'}``: ``'response'`` is the outcome,
        ``'predictors'`` every other column the call uses (weights and
        cluster included), and a role left out is ``'drop'``.

    Returns
    -------
    Result object whose type depends on ``method``.

    Notes
    -----
    Two numbers of Stata's ``xtreg`` need an argument or another field:

    - ``method='be'``: ``nobs`` is the number of groups, the units the
      between regression uses, as in R ``plm``. Stata's ``e(N)``, the
      number of rows, is ``result.model_info['n_rows']`` and its ``e(N_g)``
      is ``result.model_info['n_groups']``. The estimates are the same.
    - ``robust='robust'`` or ``cluster='<entity>'`` with ``fe`` / ``re`` /
      ``twoway`` / ``pooled`` / ``fd``: the default small-sample factor is
      that of ``linearmodels``. ``ssc='stata'`` gives the standard errors
      of ``xtreg, vce(cluster id)`` (``G/(G-1)`` and its degrees of
      freedom), ``ssc='fixest'`` those of R ``fixest``, ``ssc='none'`` no
      factor.

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np, pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> n_id, n_t = 80, 8
    >>> ids = np.repeat(np.arange(n_id), n_t)
    >>> years = np.tile(np.arange(2000, 2000 + n_t), n_id)
    >>> exp = rng.normal(10, 3, n_id * n_t)
    >>> edu = rng.normal(12, 2, n_id * n_t)
    >>> alpha_i = np.repeat(rng.normal(0, 1, n_id), n_t)
    >>> wage = 1.0 + 0.05 * exp + 0.08 * edu + alpha_i + rng.normal(0, 0.5, n_id * n_t)
    >>> df = pd.DataFrame({'id': ids, 'year': years, 'wage': wage,
    ...                    'exp': exp, 'edu': edu})

    >>> # Default: within (FE) estimator
    >>> r = sp.panel(df, "wage ~ exp + edu", entity='id', time='year')

    >>> # Random effects
    >>> r = sp.panel(df, "wage ~ exp + edu", entity='id', time='year',
    ...              method='re')

    >>> # Friendly alias (case insensitive)
    >>> r = sp.panel(df, "wage ~ exp", entity='id', time='year',
    ...              method='Fixed')

    >>> # Arellano-Bond dynamic panel
    >>> df['wage_lag'] = df.groupby('id')['wage'].shift(1)
    >>> r = sp.panel(df, "wage ~ wage_lag + edu", entity='id', time='year',
    ...              method='gmm', lags=1)

    >>> # HDFE absorption (multiple FEs in formula)
    >>> r = sp.panel(df, "wage ~ exp | id + year", method='hdfe',
    ...              cluster='id')
    """
    if not isinstance(method, str):
        raise TypeError(f"method must be a string, got {type(method).__name__}.")
    key = method.lower().strip().replace("-", "_")
    canon = _PANEL_METHOD_ALIASES.get(key)
    if canon is None:
        # Wording note: keep "method must be" — older callers grep for it.
        raise MethodIncompatibility(
            f"Unknown method '{method}' for sp.panel — method must be "
            f"one of: {sorted(set(_PANEL_METHOD_ALIASES.values()))}",
            recovery_hint="Choose a supported panel method such as 'fe', 're', "
            "'pooled', 'ab', or 'hdfe'.",
            diagnostics={
                "method": method,
                "valid_methods": sorted(set(_PANEL_METHOD_ALIASES.values())),
            },
            alternative_functions=["sp.panel", "sp.feols"],
        )

    # ── Classical: delegate to panel_reg.panel ───────────────────────
    if canon in _CLASSICAL_PANEL_METHODS:
        if (
            time is None
            and formula is not None
            and entity is not None
            and canon in ("fe", "re", "be", "pooled")
            and entity in data.columns
        ):
            # Stata ``xtset id`` with no time variable: these estimators use
            # only the grouping. Number the rows within each unit.
            time = "_obs_in_unit"
            while time in data.columns:
                time = "_" + time
            data = data.assign(**{time: data.groupby(entity, sort=False).cumcount()})
        if formula is None or entity is None or time is None:
            missing = [
                name
                for name, value in (
                    ("formula", formula),
                    ("entity", entity),
                    ("time", time),
                )
                if value is None
            ]
            raise ValueError(
                "Classical panel methods require formula, entity, and time; "
                f"missing: {', '.join(missing)}."
            )
        return _panel_classical(
            data=data,
            formula=formula,
            entity=entity,
            time=time,
            method=canon,
            **kwargs,
        )

    # ── HDFE absorption: route to feols.hdfe_ols ─────────────────────
    if canon == "hdfe":
        # hdfe_ols's signature is (formula, data, ...) — entity/time are
        # informational only; the absorbed FEs live in the formula via
        # the ``y ~ x | fe1 + fe2`` syntax.  If the caller passed
        # entity/time but the formula has no `|`, bolt them on as a
        # convenience so users don't have to rewrite the formula.
        if formula is None:
            raise ValueError(
                "method='hdfe' requires a formula like 'y ~ x | fe1 + fe2'."
            )
        if "|" not in formula and (entity or time):
            fes = " + ".join(fe for fe in (entity, time) if fe)
            formula = f"{formula} | {fes}"
        if "robust" in kwargs:
            # sp.panel's classical methods take robust=; hdfe_ols spells the
            # same request vce=. Translate it here instead of letting the
            # caller meet a TypeError from the inner function.
            robust = kwargs.pop("robust")
            if isinstance(robust, str):
                robust = robust.strip().lower()
            if robust in (False, None, "nonrobust", "classical", "iid"):
                pass
            elif kwargs.get("vce") is not None or kwargs.get("se_type") is not None:
                raise MethodIncompatibility(
                    "sp.panel(method='hdfe'): pass robust= or vce=, not both.",
                    recovery_hint="Keep vce= (robust= is translated to it).",
                    diagnostics={"robust": repr(robust)},
                )
            elif robust is True:
                kwargs["vce"] = "robust"
            elif isinstance(robust, str):
                kwargs["vce"] = robust
            else:
                raise MethodIncompatibility(
                    f"sp.panel(method='hdfe'): robust={robust!r} is not a "
                    "standard-error type.",
                    recovery_hint="Use robust=True (HC1), vce='hc0', or "
                    "cluster='<column>'.",
                    diagnostics={"robust": repr(robust)},
                )
        return hdfe_ols(formula=formula, data=data, **kwargs)

    raise AssertionError(  # pragma: no cover
        f"Unreachable panel dispatcher branch: canonical='{canon}'."
    )


from .cadf import cips  # noqa: E402
from .cross_dep import PCDTestResult, cortab, pcdtest  # noqa: E402
from .hetero_panel import xtmg, xtrc  # noqa: E402
from .pggls import pggls  # noqa: E402
from .xt_tools import xtoverid, xtserial, xtsum  # noqa: E402

__all__ = [
    "pggls",
    "xtmg",
    "xtrc",
    "pcdtest",
    "cortab",
    "PCDTestResult",
    "cips",
    "xtsum",
    "xtserial",
    "xtoverid",
    "panel",
    "panel_compare",
    "balance_panel",
    "PanelResults",
    "PanelCompareResults",
    "PanelRegression",
    "panel_logit",
    "panel_probit",
    "plot_within_between",
    # HDFE primitives (native Python)
    "Absorber",
    "SlopeSpec",
    "demean",
    "absorb_ols",
    "hdfe_feols",
    "hdfe_ols",
    "FEOLSResult",
]
