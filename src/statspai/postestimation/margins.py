"""
Marginal effects and predictive margins.

Average marginal effects (AME) / marginal effects at the means (MEM),
predictive margins at covariate values, contrasts and pairwise comparisons
of margins, all on the model's default prediction scale with delta-method
standard errors. Equivalent to Stata's margins family.

Supports:
- Continuous variables: dy/dx, through interactions and formula transforms
  (I(x**2), np.log(x)) -- the design is rebuilt from the formula
- Factor variables (C(g)): discrete change of each level vs the base
- Conditional margins at specific covariate values, atmeans
- Estimation-sample averaging with the fit's weights, offsets / exposure
"""

import re
import warnings
from itertools import product as itertools_product
from typing import Any, Dict, List, Literal, Optional, Tuple

import numpy as np
import pandas as pd

from .._deferred import stats
from .._result_serialize import ResultProtocolMixin
from ..core._tidy_option import MARGINS_TIDY, tidy_option
from ..exceptions import ColumnNotFound, MethodIncompatibility, StatsPAIWarning
from ._choice_margins import choice_margins, choice_margins_at, choice_state
from ._contrast_general import general_contrast
from ._contrast_ops import parse_contrast_spec
from ._covariance import coefficient_covariance, inference_df, require_covariance
from ._design import (
    design_for,
    known_factor_levels,
    model_setting,
    recorded_sample,
    reject_perfect_rows,
    reject_unseen_levels,
)
from ._glmm_scale import GLMM_PREDICTION, glmm_link, glmm_sample, is_glmm
from ._ldv_count import count_model
from ._ldv_margins import ldv_margins, ldv_margins_at, ldv_model
from ._margins_expression import MarginsExpression
from ._margins_grid import (
    at_grid,
    check_slope,
    log_change,
    rescale_slope,
    slope_column,
    stack_at,
)
from ._unconditional import build_unconditional, check_unconditional


@tidy_option(MARGINS_TIDY)
def margins(
    result: Any,
    data: Optional[pd.DataFrame] = None,
    variables: Optional[List[str]] = None,
    at: Optional[Dict[str, Any]] = None,
    method: str = "ame",
    eps: float = 1e-5,
    alpha: float = 0.05,
    subset: Any = None,
    predict: Optional[str] = None,
    category: Any = None,
    vcov: bool = True,
    slope: str = "dydx",
    expression: Any = None,
    vce: str = "delta",
    alternative: Any = None,
    tidy: bool = False,
    crit_dist: Optional[Literal["normal"]] = None,
) -> pd.DataFrame:
    """
    Compute marginal effects from a fitted model.

    Equivalent to Stata's ``margins, dydx(varlist)`` (``atmeans`` with
    ``method='mem'``), on the model's default prediction scale: the linear
    prediction after ``regress``, ``Pr(y=1)`` after ``logit`` / ``probit`` /
    ``cloglog``, the expected count (including any ``offset`` / ``exposure``)
    after ``poisson`` / ``nbreg`` / log-link ``glm``. After a generalised
    linear mixed model (``sp.melogit``, ``sp.mepoisson``, ``sp.meglm`` ...)
    it is the mean at random effects of zero, Stata's ``margins,
    predict(mu fixedonly)``; Stata's own default there,
    ``predict(mu marginal)``, averages over the random effects and is not
    available. After the choice models ``sp.clogit(alt=)``, ``sp.nlogit``
    and ``sp.mprobit`` the effects are reported by outcome and alternative,
    as Stata's ``margins`` after ``cmclogit`` / ``cmmprobit`` (see
    ``alternative=``). After the Bayesian fits ``sp.bayes_mixed`` and
    ``sp.bayes_regress`` the table holds the posterior mean, standard
    deviation and credible interval of each average slope.

    * **Continuous variables** — ``dy/dx`` of the prediction, differentiating
      *through* every term the variable enters: interactions, and formula
      transformations such as ``I(x**2)`` or ``np.log(x)`` (the design is
      rebuilt from the fitted formula, so an ``x + I(x**2)`` model reports the
      total effect ``b1 + 2 b2 x``, like Stata's ``c.x##c.x``).
    * **Factor variables** (entered as ``C(g)``) — Stata's discrete change
      of each level against the base level, ``E[mu | g=l] - E[mu | g=base]``,
      one row per non-base level labelled ``"l.g"``.  A numeric 0/1 column
      *not* wrapped in ``C()`` is continuous, as in Stata without ``i.``.
    * Averages are over the estimation sample (Stata ``e(sample)``: rows of
      ``data`` complete on the outcome and every model variable) and use the
      fit's ``weights`` when it had any. Standard errors are delta-method on
      the full coefficient covariance, with t(df) after ``regress`` and z
      after likelihood estimators.

    Parameters
    ----------
    result : EconometricResults
        Fitted model result (must have ``.params`` and associated data).
    data : pd.DataFrame, optional
        Data to compute margins on (the estimation data). Required for
        factor variables and formula transformations. Defaults to the
        stored design when the model has neither.
    variables : list of str, optional
        Variables to compute dy/dx for. Default: every model variable,
        factor variables included (Stata ``dydx(*)``).
    at : dict, optional
        Fix covariates at specific values for conditional margins.
        E.g., ``{'age': 30, 'female': 1}``. Every key must be a model
        variable (Stata error 322 otherwise). A list of values gives one
        block of rows per value, and several lists their Cartesian
        product, with the ``at`` values as leading columns (Stata
        ``at(age=(20 30))``): ``{'age': [20, 30], 'female': 1}``. A
        variable named like a result column (``z``, ``se``) is reported
        as ``at_<name>``.
    method : str, default 'ame'
        - 'ame': Average Marginal Effect (average dy/dx across all obs)
        - 'mem': Marginal Effect at the Mean (Stata ``atmeans``: every
          design component at its sample mean, factor indicators at their
          shares, interactions as products of those means)
    eps : float, default 1e-5
        Relative step for the central difference used on transformed terms.
    alpha : float, default 0.05
        Significance level.
    subset : str or boolean array-like, optional
        Average over a subpopulation of ``data``: a boolean mask aligned
        with its rows, or an expression for ``data.eval`` such as
        ``"treat == 1"``. The model's factor levels still come from the
        whole of ``data``, so with ``"treat == 1"`` the contrast between
        the levels of ``treat`` is the effect on the treated and with
        ``"treat == 0"`` the effect on the untreated (Stata ``margins,
        subpop()``; R ``marginaleffects`` ``newdata = subset(...)``).
        Passing an already subsetted frame as ``data`` is not the same:
        a level that is absent from it cannot be contrasted.
    predict : str, optional
        The prediction whose marginal effect is reported, as Stata's
        ``margins, predict(...)``; only after the limited-dependent-variable
        models, where Stata's default is used when omitted:

        - ``mlogit`` / ``ologit`` / ``oprobit`` / ``gologit``: ``'pr'`` (default; one
          row per variable and outcome), ``'xb'`` (ordered models);
        - ``tobit`` / ``intreg``: ``'xb'`` (default), ``'e(a,b)'`` =
          E(y | a < y < b), ``'ystar(a,b)'`` = E(max(a, min(y*, b))),
          ``'pr(a,b)'``; ``'.'``
          is an open limit and a bare ``'e'`` / ``'ystar'`` / ``'pr'``
          uses the fit's censoring limits;
        - ``heckman`` (``method='ml'``): ``'xb'`` (default), ``'ycond'``,
          ``'yexpected'``, ``'psel'``, ``'xbsel'``;
        - ``heckprobit``: ``'pmargin'`` (default), ``'p11'``, ``'p10'``,
          ``'p01'``, ``'p00'``, ``'psel'``, ``'pcond'``, ``'xb'``,
          ``'xbsel'``;
        - ``ivprobit`` (``method='mle'``): ``'xb'`` (default, as Stata 18),
          ``'pr'`` (average structural function).
        - ``panel_probit`` / ``panel_logit`` (random effects): ``'pu0'``,
          ``Pr(y=1 | u_i = 0)``, the one scale reported (also the default);
        - ``zip_model`` / ``zinb``: ``'n'`` (default, the expected count
          with the structural zeros), ``'count'`` (the mean of the count
          part, ``exp(xb)``), ``'pr'`` (the probability of a structural
          zero), ``'pr(k)'``, ``'pr(a,b)'`` (``'.'`` for no upper limit),
          ``'xb'``;
        - ``hurdle``: ``'n'`` (default), ``'positive'`` (Pr(y > 0)),
          ``'cm'`` (E(y | y > 0)), ``'count'``, ``'pr(k)'``,
          ``'pr(a,b)'``, ``'xb'``;
        - ``poisson`` / ``nbreg``: ``'pr(k)'``, ``'pr(a,b)'``, ``'ir'``;
          ``tpoisson`` / ``tnbreg`` add ``'cm'`` and ``'cpr(k)'``;
        - ``survreg``: ``'median time'`` (default, as Stata after
          ``streg``), ``'mean time'``, ``'median lntime'``,
          ``'mean lntime'``, ``'hr'``, ``'surv(t)'``, ``'xb'``; after a
          fit with frailty add ``unconditional`` (default) or ``alpha1``.
    category : scalar or list, optional
        Restrict a multiple-outcome prediction (``mlogit`` / ``ologit`` /
        ``oprobit``) to these outcome categories (Stata
        ``predict(outcome(#))``).
    vcov : bool, default True
        ``False`` returns the estimates without standard errors (the
        ``se`` / ``z`` / ``pvalue`` / ``ci_*`` columns are dropped), as R
        ``marginaleffects``' ``vcov = FALSE``. After a model with absorbed
        fixed effects and a non-linear link the marginal effects depend on
        the estimated effects. After a Poisson fit (``sp.fepois``,
        ``sp.feglm(family='poisson')``) the standard errors count them as
        parameters, as Stata's ``margins`` after ``poisson y x i.g`` or
        ``ppmlhdfe ..., d`` (with the fit's own small-sample factor; iid,
        robust or one-way clustered fits, ``method='ame'``). Other links
        (logit / probit with absorbed effects) and two-way clustering
        refuse standard errors unless ``vcov=False``.
    slope : {'dydx', 'eyex', 'eydx', 'dyex'}, default 'dydx'
        The effect reported for continuous variables (Stata's ``margins``
        options of the same names): ``'dydx'`` the derivative, ``'eyex'``
        the elasticity ``(dy/dx) x / y``, ``'eydx'`` the semi-elasticity
        ``(dy/dx) / y`` and ``'dyex'`` ``(dy/dx) x``, each computed per row
        and then averaged (``method='mem'``: at the means), with
        delta-method standard errors. ``y`` is the prediction on the
        model's default scale. The estimate column is then named
        ``'ey/ex'``, ``'ey/dx'`` or ``'dy/ex'``. Elasticities are
        available after index models (not after the limited-dependent-
        variable models listed under ``predict``). For a factor variable
        ``'eydx'`` is Stata's discrete change of the log prediction,
        ``ln y(level) - ln y(base)`` per row, averaged (rows labelled
        ``"l.g"`` as with ``'dydx'``); ``'eyex'`` and ``'dyex'`` scale a
        derivative by ``x`` and are not defined for factors (Stata:
        "factor variables not allowed in option eyex()"), so
        ``variables=None`` then leaves factors out.
    expression : str or callable, optional
        Report the marginal effects of a function of the linear prediction
        instead of the default prediction (Stata ``margins,
        expression()``). A string may use ``xb()`` / ``predict(xb)`` (the
        linear index), ``predict()`` (the default prediction), numbers,
        ``+ - * / ^``, parentheses and ``exp``, ``ln`` / ``log``, ``sqrt``,
        ``normal``, ``normalden``, ``invlogit``, ``invcloglog``; it is
        differentiated exactly. A callable takes the index array and
        returns one value per row; it is differentiated by central
        differences. Model variables cannot appear in the expression.
        Index models only; combines with ``slope=`` and ``at=``.
    vce : {'delta', 'unconditional'}, default 'delta'
        ``'delta'`` treats the covariates as fixed (Stata's default).
        ``'unconditional'`` also allows for their sampling variation
        (Stata ``vce(unconditional)``): each row's deviation from the
        average effect is added to its influence on the coefficients,
        summed within clusters after a clustered fit. As in Stata it
        requires a fit with robust or clustered standard errors and
        ``method='ame'``; it covers ``sp.regress``, ``sp.logit``,
        ``sp.probit``, ``sp.poisson`` and ``sp.nbreg`` (NB2) without
        weights or absorbed fixed effects, and ``sp.tobit`` (with any
        ``predict=``). After ``sp.svyglm`` it is refused (Stata's design-
        based version is not implemented); its ``vce='delta'`` matches
        Stata's ``margins`` after ``svy:``.

    alternative : optional
        After a choice model only: how ``at=`` and an effect "at the means"
        treat a regressor that varies over the alternatives. ``None`` or
        ``'each'`` sets it for one alternative at a time, the others as
        observed, and reports one block per alternative (Stata's default
        after ``cmclogit``); ``'simultaneous'`` sets it for all
        alternatives at once; the name of an alternative sets it for that
        one. With ``method='mem'`` the default is ``'simultaneous'``: one
        representative case with every regressor at its mean by
        alternative, as Stata's ``estat mfx`` after ``asclogit``. A value
        by alternative can be given directly:
        ``at={"cost": {"bus": 3.0}}``.
    tidy : bool, default False
        ``True`` gives the same table under the column names of
        ``result.tidy()`` whatever ``slope`` is: ``term``, ``estimate``,
        ``std_error``, ``statistic``, ``p_value``, ``conf_low``,
        ``conf_high``. The ``outcome`` and ``at`` columns keep their names.
    crit_dist : {'normal'}, optional
        Distribution of the p-values and limits. The default is the one of
        the fit's own coefficient table: t after ``sp.regress``, ``sp.iv``,
        ``sp.panel`` and ``sp.feols``, normal after likelihood models.
        ``'normal'`` uses the normal throughout, as Stata's ``margins``
        does after ``ivregress, small``, ``xtreg, fe`` and ``reghdfe``
        (its ``df(#)`` option gives our default there). Estimates and
        standard errors do not depend on it.

    Returns
    -------
    pd.DataFrame
        Table with columns: variable, dy/dx (or the ``slope`` column), se,
        z, pvalue, ci_lower, ci_upper (with an ``outcome`` column after
        multiple-outcome models, and leading ``at`` columns when ``at``
        lists several values).
        ``.attrs`` records ``n`` (rows averaged over), ``weights``,
        ``design_backend`` and, for factor rows, ``base_levels``.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> df = pd.DataFrame({
    ...     "x1": rng.normal(size=200),
    ...     "x2": rng.normal(size=200),
    ...     "female": rng.integers(0, 2, size=200).astype(float),
    ... })
    >>> df["y"] = (1.0 + 0.5 * df["x1"] - 0.3 * df["x2"]
    ...            + 0.2 * df["x1"] * df["x2"] + rng.normal(size=200))
    >>> result = sp.regress("y ~ x1 + x2 + x1:x2", data=df)
    >>> me = sp.margins(result, data=df)
    >>> me.columns.tolist()
    ['variable', 'dy/dx', 'se', 'z', 'pvalue', 'ci_lower', 'ci_upper']

    Conditional margins: marginal effect of x1 with x2 fixed at 1.

    >>> me_at = sp.margins(result, data=df, variables=['x1'], at={'x2': 1})
    >>> me_at['variable'].tolist()
    ['x1']

    Quadratic term and a factor: the effect of ``x`` includes ``2 b2 x``,
    ``g`` gets one discrete-change row per non-base level.

    >>> df["g"] = rng.integers(1, 4, size=200)
    >>> r2 = sp.regress("y ~ x1 + I(x1**2) + C(g)", data=df)
    >>> sp.margins(r2, data=df)["variable"].tolist()
    ['x1', '2.g', '3.g']

    Effect of ``x1`` on ``exp(xb)`` and an unconditional standard error
    after a robust fit.

    >>> r3 = sp.regress("y ~ x1 + x2", data=df, robust="robust")
    >>> sp.margins(r3, data=df, variables=["x1"],
    ...            expression="exp(xb())")["variable"].tolist()
    ['x1']
    >>> sp.margins(r3, data=df, vce="unconditional")["variable"].tolist()
    ['x1', 'x2']
    """
    if method not in ("ame", "mem"):
        raise MethodIncompatibility(
            f"margins: method must be 'ame' or 'mem', got {method!r}."
        )
    check_slope(slope)
    if _check_crit_dist(crit_dist, "margins"):
        table = margins(
            result,
            data,
            variables,
            at,
            method,
            eps,
            alpha,
            subset,
            predict,
            category,
            vcov,
            slope,
            expression,
            vce,
            alternative,
        )
        return _refer_to_normal(table, alpha)
    unconditional = check_unconditional(vce, method, subset)
    grid = at_grid(at)
    if grid is not None:
        return stack_at(
            lambda point: margins(
                result,
                data,
                variables,
                point,
                method,
                eps,
                alpha,
                subset,
                predict,
                category,
                vcov,
                slope,
                expression,
                vce,
                alternative,
            ),
            grid,
        )
    if choice_state(result) is not None:
        _choice_options(
            "margins",
            predict=predict,
            category=category,
            expression=expression,
            slope=None if slope == "dydx" else slope,
            vce=None if vce == "delta" else vce,
        )
        out = choice_margins(
            result,
            variables,
            data,
            alpha,
            at=at,
            method=method,
            alternative=alternative,
            subset=subset,
        )
        return out if vcov else _without_inference(out)
    _refuse_alternative(alternative, "margins")
    ldv = ldv_model(result) or count_model(result, predict)
    if ldv is not None and expression is not None:
        raise MethodIncompatibility(
            "margins(expression=) is available after index models, not after "
            "limited-dependent-variable models.",
            recovery_hint="Use predict= for their predictions.",
        )
    if ldv is not None and unconditional and getattr(ldv, "kind", None) != "tobit":
        raise MethodIncompatibility(
            "margins(vce='unconditional') is available after index models and "
            f"sp.tobit, not after {getattr(ldv, 'kind', 'this model')}.",
            recovery_hint="Use vce='delta'.",
        )
    if ldv is not None and slope != "dydx":
        raise MethodIncompatibility(
            f"margins(slope={slope!r}) is available after index models; "
            "after limited-dependent-variable models only slope='dydx'.",
            recovery_hint="Use slope='dydx'.",
        )
    if ldv is not None:
        out = ldv_margins(
            ldv,
            data,
            variables,
            at,
            method,
            eps,
            alpha,
            subset,
            predict,
            category,
            unconditional=unconditional and vcov,
        )
        return out if vcov else _without_inference(out)
    _reject_ldv_options(predict, category, "margins", result)
    ctx = _MarginsContext(
        result,
        data,
        at=at,
        alpha=alpha,
        subset=subset,
        vcov=vcov,
        expression=expression,
        unconditional=unconditional and vcov,
    )
    # an elasticity divides by the prediction, which carries the effects
    ctx.check_fe(
        "margins",
        ctx.link != "identity" or slope in ("eyex", "eydx"),
        method=method,
    )
    if slope != "dydx" and ctx.fe_delta is not None:
        raise MethodIncompatibility(
            f"margins(slope={slope!r}): elasticities whose standard errors "
            "count absorbed fixed effects as parameters are not available.",
            recovery_hint="Pass vcov=False, or use slope='dydx'.",
        )
    design = ctx.design
    if variables is None:
        variables = [
            v
            for v in design.variables
            if v in ctx.frame.columns
            and (not design.is_factor(v) or v in design.factors)
            and (slope in ("dydx", "eydx") or not design.is_factor(v))
        ]
        left_out = sorted(_ambiguous_variables(design) & set(ctx.frame.columns))
        if left_out:
            warnings.warn(
                StatsPAIWarning(
                    f"margins: {left_out} enter the model both as a factor "
                    "(C(x) or a categorical column) and numerically (x, "
                    "I(x == 3), ...); margins cannot tell whether to report "
                    "a derivative or discrete changes, so it is left out.",
                    recovery_hint="Use sp.contrast or sp.margins_at for it, "
                    "or enter the variable one way only.",
                    diagnostics={"ambiguous": left_out},
                ),
                stacklevel=3,
            )
    else:
        _refuse_ambiguous(design, variables, "margins")
        unknown = [v for v in variables if v not in design.variables]
        if unknown:
            raise MethodIncompatibility(
                f"margins: {unknown} do not enter the model.",
                recovery_hint=f"Variables in the model: {design.variables}.",
            )

    rows: List[Dict[str, Any]] = []
    base_levels: Dict[str, Any] = {}
    for var in variables:
        if design.is_factor(var) and slope in ("eyex", "dyex"):
            # x / y and x scale a derivative; a factor has none (Stata
            # refuses eyex() / dyex() for factors, but takes eydx())
            raise MethodIncompatibility(
                f"margins: factor variables are not allowed with "
                f"slope={slope!r} ({var!r}; Stata: 'factor variables not "
                f"allowed in option {slope}()').",
                recovery_hint="Use slope='dydx' for the discrete change, or "
                "slope='eydx' for the change in ln y.",
            )
        if design.is_factor(var):
            if var not in design.factors:
                raise MethodIncompatibility(
                    f"margins: {var!r} enters as a factor but its levels cannot "
                    "be read from the data (pass data= with the raw column).",
                )
            levels, base = design.factors[var]
            base_levels[var] = base
            b_eta, b_X = ctx.index_at({var: base}, method)
            mu_b, f_b = _mu_and_slope(ctx.link, b_eta)
            for lev in levels:
                if _same_level(lev, base):
                    continue
                l_eta, l_X = ctx.index_at({var: lev}, method)
                mu_l, f_l = _mu_and_slope(ctx.link, l_eta)
                if slope == "eydx":
                    # Stata: ln y(level) - ln y(base), per row then averaged
                    unit, (d_l, d_b) = log_change(mu_l, f_l, mu_b, f_b, var)
                    grad = ctx.ext(
                        ctx.mean(d_l[:, None] * l_X - d_b[:, None] * b_X), d_l - d_b
                    )
                    rows.append(
                        ctx.inference_row(
                            f"{_level_label(lev)}.{var}",
                            ctx.mean(unit),
                            grad,
                            rows=unit,
                        )
                    )
                    continue
                est = ctx.mean(mu_l - mu_b)
                grad = ctx.ext(
                    ctx.mean(f_l[:, None] * l_X - f_b[:, None] * b_X), f_l - f_b
                )
                rows.append(
                    ctx.inference_row(
                        f"{_level_label(lev)}.{var}", est, grad, rows=mu_l - mu_b
                    )
                )
            continue

        X, D = ctx.design_and_derivative(var, method, eps)
        eta = X @ ctx.beta + ctx.offset(method)
        f, f_prime = _link_derivatives(ctx.link, eta)
        d_eta = D @ ctx.beta
        if slope != "dydx":
            # per-row d mu / d x and its Jacobian, then rescaled by x / mu
            unit = f * d_eta
            j_unit = f_prime[:, None] * X * d_eta[:, None] + f[:, None] * D
            mu, dmu = _mu_and_slope(ctx.link, eta)
            x_val = ctx.frame[var].to_numpy(dtype=float)
            if method == "mem":
                x_val = np.array([float(ctx.mean(x_val))])
            unit, j_unit = rescale_slope(
                slope, unit, j_unit, mu, dmu[:, None] * X, x_val, var
            )
            rows.append(
                ctx.inference_row(
                    var,
                    ctx.mean(unit),
                    ctx.mean(j_unit),
                    label=f"margins({var!r})",
                    rows=unit,
                )
            )
            continue
        est = ctx.mean(f * d_eta)
        # Delta method: d AME / d beta = mean(f'(eta) X d_eta + f(eta) D).
        grad = ctx.ext(
            ctx.mean(f_prime[:, None] * X * d_eta[:, None] + f[:, None] * D),
            f_prime * d_eta,
        )
        rows.append(
            ctx.inference_row(var, est, grad, label=f"margins({var!r})", rows=f * d_eta)
        )

    est_col = slope_column(slope)
    out = pd.DataFrame(
        rows, columns=["variable", "dy/dx", "se", "z", "pvalue", "ci_lower", "ci_upper"]
    )
    if est_col != "dy/dx":
        out = out.rename(columns={"dy/dx": est_col})
        out.attrs["slope"] = slope
    if not vcov:
        out = out[["variable", est_col]]
    out.attrs.update(ctx.attrs())
    if base_levels:
        out.attrs["base_levels"] = base_levels
    out.attrs["vce"] = vce
    return out


class _MarginsContext:
    """Estimation sample, design backend, weights and inference for margins.

    ``margins`` / ``margins_at`` / ``contrast`` / ``pwcompare`` share it so
    the four functions agree on the averaging sample (Stata ``e(sample)``),
    the averaging weights, the prediction scale and the reference
    distribution.
    """

    def __init__(
        self,
        result: Any,
        data: Optional[pd.DataFrame],
        at: Optional[Dict[str, Any]] = None,
        alpha: float = 0.05,
        subset: Any = None,
        vcov: bool = True,
        expression: Any = None,
        unconditional: bool = False,
    ) -> None:
        self.want_vcov = bool(vcov)
        self.uncond: Any = None
        self.fe_delta: Any = None
        self._V: Optional[np.ndarray] = None
        if ldv_model(result) is not None or count_model(result) is not None:
            raise MethodIncompatibility(
                "this margins function is not available after limited-"
                "dependent-variable models (mlogit, ologit, oprobit, tobit, "
                "heckman, heckprobit, ivprobit, intreg, the zero-inflated, "
                "hurdle and truncated count models, survreg).",
                recovery_hint="Use sp.margins (dy/dx) or sp.margins_at "
                "(predictive margins and their contrasts), with predict=.",
            )
        self.result = result
        self.link: Any = _response_link(result)
        self.beta = result.params.to_numpy(dtype=float)
        self.cov_source = result
        if (getattr(result, "model_info", None) or {}).get("irr"):
            # irr=True reports exp(b) with delta-method SEs; the index and the
            # stored covariance are on the b scale.
            self.beta = np.log(self.beta)
            self.cov_source = _IndexScaleView(result)
        frame = _margins_frame(result, data)
        n_given = len(frame)
        if data is not None:
            frame = glmm_sample(result, frame)
        n_glmm = n_given - len(frame)
        self.data = data
        self.design = design_for(result, frame)
        frame, self.n_dropped = _estimation_sample(
            result, frame, self.design, restrict=data is not None
        )
        self.n_dropped += n_glmm
        if unconditional:
            self.uncond = build_unconditional(
                result,
                frame,
                self.design,
                self.beta,
                _offset(result, frame),
                _averaging_weights(result, frame, data)[0],
            )
        if subset is not None:
            frame = _apply_subset(frame, data, subset)
        if at:
            unknown = [k for k in at if not _in_model(self.design, k)]
            if unknown:
                raise MethodIncompatibility(
                    f"margins: at() variable(s) {unknown} are not in the model "
                    f"(Stata: 'not found in list of covariates', r(322)).",
                    recovery_hint=f"Model variables: {self.design.variables}.",
                    diagnostics={"not_in_model": unknown},
                )
            frame = frame.copy()
            for name, value in at.items():
                frame[name] = value
            self.reject_unseen(frame, list(at))
        self.frame = frame
        self.at = dict(at or {})
        self.weights, self.weights_name = _averaging_weights(result, frame, data)
        self.df = inference_df(result)
        self.alpha = alpha
        if expression is not None:
            self.link = MarginsExpression(expression, self.link)
            if np.isfinite(self.df) and not self.link.is_affine(
                self.design.build(frame) @ self.beta + _offset(result, frame)
            ):
                # Stata reports z for a prediction that is not linear in b
                self.df = float("inf")

    def reject_unseen(self, frame: pd.DataFrame, columns: List[str]) -> None:
        """Refuse a factor value the model was not fitted on: the dummy
        design would give it the base level's prediction."""
        reject_unseen_levels(
            known_factor_levels(self.result, self.design),
            frame,
            context="margins",
            only=columns,
        )
        reject_perfect_rows(self.result, frame, "margins")

    # -- averaging -------------------------------------------------------
    def mean(self, values: np.ndarray) -> Any:
        values = np.asarray(values, dtype=float)
        if self.weights is None:
            return values.mean(axis=0)
        if isinstance(self.weights, str):  # weights exist but are unavailable
            spread = np.ptp(values, axis=0) if values.shape[0] else 0.0
            if np.any(np.abs(spread) > 1e-12 * (1.0 + np.abs(values).max())):
                raise MethodIncompatibility(
                    f"margins: the fit used weights={self.weights!r}, which "
                    "Stata margins averages with, but that column is not in the "
                    "data margins was given.",
                    recovery_hint="Pass data= containing the weight column.",
                )
            return values.mean(axis=0)
        if values.shape[0] == 1 and len(self.weights) != 1:
            # method='mem': the quantity is already evaluated at the
            # (weighted) means, one row; there is nothing left to average
            return values[0]
        w = self.weights / self.weights.sum()
        return np.tensordot(w, values, axes=(0, 0))

    # -- designs ---------------------------------------------------------
    def offset(self, method: str = "ame", frame: Optional[pd.DataFrame] = None) -> Any:
        fr = self.frame if frame is None else frame
        if method != "mem":
            return _offset(self.result, fr)
        # Stata's ``atmeans`` sets the covariates to their means and leaves
        # offset() / exposure() at the observed values: one index per row,
        # averaged on the response scale. Absorbed effects are covariates
        # there (i.g at its shares), hence enter at their mean.
        off = _offset_without_fe(self.result, fr)
        fixed = np.array([self.mean(_offset(self.result, fr) - off)])
        return fixed + off if np.any(off) else fixed

    def index_at(
        self, setting: Dict[str, Any], method: str = "ame"
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Linear index and design with ``setting`` imposed on every row."""
        fr = self.frame.copy()
        for k, v in setting.items():
            fr[k] = v
        self.reject_unseen(fr, list(setting))
        if method == "mem":
            X = self._design_at_means(fr)
            return X @ self.beta + self.offset("mem", fr), X
        X = self.design.build(fr)
        return X @ self.beta + _offset(self.result, fr), X

    def design_and_derivative(
        self, var: str, method: str, eps: float
    ) -> Tuple[np.ndarray, np.ndarray]:
        if method == "mem":
            at_means: Tuple[np.ndarray, np.ndarray] = self._design_at_means(
                self.frame, deriv_var=var, eps=eps
            )
            return at_means
        return (
            self.design.build(self.frame),
            self.design.derivative(self.frame, var, eps),
        )

    def _design_at_means(
        self, frame: pd.DataFrame, deriv_var: Optional[str] = None, eps: float = 1e-5
    ) -> Any:
        """Stata ``atmeans``: every component at its (weighted) sample mean.

        Numeric raw variables are set to their means; factor indicators to
        their shares, with interactions formed as products of those means
        (a weighted sum over the factor-level grid with product weights).
        Returns the 1 x k design (and its derivative when asked).
        """
        design = self.design
        fixed = set(self.at)
        numeric = [
            v
            for v in design.variables
            if v in frame.columns and not design.is_factor(v)
        ]
        factor_vars = [v for v in design.variables if design.is_factor(v)]
        base = {}
        for v in numeric:
            base[v] = float(self.mean(frame[v].to_numpy(dtype=float)))
        grid: List[Tuple[Dict[str, Any], float]] = [({}, 1.0)]
        for v in factor_vars:
            col = frame[v]
            if v in fixed or col.nunique(dropna=True) == 1:
                val = col.iloc[0]
                grid = [({**g, v: val}, w) for g, w in grid]
                continue
            levels = design.factors.get(v, (list(pd.unique(col.dropna())), None))[0]
            shares = {}
            for lev in levels:
                hit = col.map(lambda o, _l=lev: _same_level(o, _l))
                shares[lev] = float(self.mean(hit.to_numpy(dtype=float)))
            grid = [
                ({**g, v: lev}, w * s) for g, w in grid for lev, s in shares.items()
            ]
            if len(grid) > 20000:
                raise MethodIncompatibility(
                    "margins(method='mem'): too many factor-level combinations "
                    "to evaluate atmeans.",
                )
        cells = pd.DataFrame([{**base, **g} for g, _ in grid])
        for c in frame.columns:
            if c not in cells.columns:
                cells[c] = frame[c].iloc[0]
        wts = np.array([w for _, w in grid])
        X = wts @ design.build(cells)
        if deriv_var is None:
            return X[None, :]
        D = wts @ design.derivative(cells, deriv_var, eps)
        return X[None, :], D[None, :]

    # -- inference -------------------------------------------------------
    def check_fe(self, fn: str, depends: bool, method: str = "ame") -> None:
        """Count the absorbed effects as parameters when the quantity
        depends on their estimates (``depends``), as Stata's ``margins``
        after ``poisson y x i.g`` does (``_fe_delta.py``); refuse where that
        is not available.

        Holding the effects fixed is not an answer: on
        ``tests/fixtures/margins_fe/fep.csv`` it gave 0.121 against Stata's
        0.106 (cluster) after ``ppmlhdfe`` or ``poisson i.g``.
        """
        from ..fixest._fixef import has_fixed_effects

        if not (self.want_vcov and depends and has_fixed_effects(self.result)):
            return
        if method != "ame":
            from ._fe_delta import _refuse

            raise _refuse(fn, "only average margins (method='ame') are supported")
        from ._fe_delta import build_fe_delta

        self.fe_delta = build_fe_delta(self.result, self.data, self.design, fn)
        self._D_eval = self.fe_delta.eval_codes(self.frame, fn)

    def ext(self, grad_b: np.ndarray, eta_slope: np.ndarray) -> np.ndarray:
        """The gradient, extended (when the effects count as parameters) by
        the averaged derivative with respect to each row's linear index."""
        grad_b = np.asarray(grad_b, dtype=float).reshape(-1)
        if self.fe_delta is None:
            return grad_b
        from ._fe_delta import eval_weights

        w = self.weights if isinstance(self.weights, np.ndarray) else None
        u = eval_weights(w, len(self.frame)) * np.asarray(eta_slope, dtype=float)
        return np.concatenate([grad_b, u])

    def quad(self, g: np.ndarray) -> float:
        """Delta-method variance of a quantity with gradient ``g``."""
        if not self.want_vcov:
            return float("nan")
        g = np.asarray(g, dtype=float).reshape(-1)
        if self.fe_delta is not None:
            k = self.beta.size
            return float(self.fe_delta.cov(g[:k], g[k:], self._D_eval)[0, 0])
        if self._V is None:
            self._V = self.vcov()
        return float(g @ self._V @ g)

    def inference_row(
        self,
        name: str,
        est: float,
        grad: np.ndarray,
        label: Optional[str] = None,
        rows: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        if not self.want_vcov:
            return _inference_dict(float(est), float("nan"), self.df, self.alpha, name)
        grad = np.asarray(grad, dtype=float).reshape(-1)
        if self.uncond is not None:
            if rows is None or self.fe_delta is not None:
                raise MethodIncompatibility(
                    "margins: vce='unconditional' is not available for this "
                    "quantity (absorbed fixed effects or a non-averaged margin).",
                    recovery_hint="Use vce='delta'.",
                )
            se = float(np.sqrt(max(self.uncond.variance(rows, grad), 0.0)))
            return _inference_dict(float(est), se, self.df, self.alpha, name)
        if self.fe_delta is not None:
            se = float(np.sqrt(max(self.quad(grad), 0.0)))
            return _inference_dict(float(est), se, self.df, self.alpha, name)
        V = require_covariance(self.cov_source, grad.reshape(1, -1), label or "margins")
        se = float(np.sqrt(max(float(grad @ V @ grad), 0.0)))
        return _inference_dict(float(est), se, self.df, self.alpha, name)

    def vcov(self) -> np.ndarray:
        return _get_vcov(self.cov_source)

    def attrs(self) -> Dict[str, Any]:
        extra = {"random_effects": GLMM_PREDICTION} if is_glmm(self.result) else {}
        return {
            **extra,
            "n": int(len(self.frame)),
            "n_dropped": int(self.n_dropped),
            "weights": self.weights_name,
            "design_backend": self.design.backend,
            "prediction_scale": (
                _SCALE_LABEL.get(self.link, self.link)
                if isinstance(self.link, str)
                else f"expression({self.link.label})"
            ),
        }


def _is_re_binary(result: Any) -> bool:
    """A random-effects ``panel_probit`` / ``panel_logit`` fit."""
    info = getattr(result, "model_info", None)
    return (
        isinstance(info, dict)
        and "sigma_u" in info
        and info.get("link") in ("probit", "logit")
    )


def _reject_ldv_options(
    predict: Any, category: Any, fn: str, result: Any = None
) -> None:
    # after a random-effects panel probit / logit the one scale margins
    # reports is Pr(y=1 | u_i = 0), so Stata's predict(pu0) names it
    if predict == "pu0" and category is None and _is_re_binary(result):
        return
    if predict is not None or category is not None:
        raise MethodIncompatibility(
            f"{fn}: predict= and category= apply after limited-dependent-"
            "variable models (mlogit, ologit, oprobit, tobit, heckman, "
            "heckprobit, ivprobit, intreg); this model has one prediction scale.",
            recovery_hint="Drop predict= / category=.",
        )


class _IndexScaleView:
    """A result reported as exp(b) (``irr=True``), viewed on the b scale."""

    def __init__(self, result: Any) -> None:
        self.params = np.log(result.params)
        self.std_errors = result.std_errors / result.params
        self.data_info = getattr(result, "data_info", None)
        self.model_info = getattr(result, "model_info", None)


_SCALE_LABEL = {
    "identity": "linear prediction",
    "logit": "Pr(y=1)",
    "probit": "Pr(y=1)",
    "cloglog": "Pr(y=1)",
    "log": "expected count (exp(xb + offset))",
}


def _inference_dict(
    est: float, se: float, df: float, alpha: float, name: str
) -> Dict[str, Any]:
    finite = np.isfinite(df)
    crit = stats.t.ppf(1 - alpha / 2, df) if finite else stats.norm.ppf(1 - alpha / 2)
    stat = est / se if se > 0 else float("nan")
    pv = float(2 * (stats.t.sf(abs(stat), df) if finite else stats.norm.sf(abs(stat))))
    return {
        "variable": name,
        "dy/dx": est,
        "se": se,
        "z": stat,
        "pvalue": pv,
        "ci_lower": est - crit * se,
        "ci_upper": est + crit * se,
    }


def _mu_and_slope(link: Any, eta: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Prediction ``mu = g^{-1}(eta)`` and ``d mu / d eta``."""
    if isinstance(link, MarginsExpression):
        return link.mu_and_slope(eta)
    if link == "identity":
        return eta, np.ones_like(eta)
    if link == "logit":
        p = 1.0 / (1.0 + np.exp(-eta))
        return p, p * (1.0 - p)
    if link == "probit":
        return stats.norm.cdf(eta), stats.norm.pdf(eta)
    if link == "cloglog":
        e = np.exp(eta)
        return 1.0 - np.exp(-e), e * np.exp(-e)
    mu = np.exp(eta)
    return mu, mu


def _same_level(a: Any, b: Any) -> bool:
    try:
        return float(a) == float(b)
    except (TypeError, ValueError):
        return str(a) == str(b)


def _level_label(level: Any) -> str:
    if isinstance(level, (float, np.floating)) and float(level).is_integer():
        return str(int(level))
    return str(level)


def _outcome_name(result: Any) -> Optional[str]:
    """Column name of the outcome, wherever the estimator recorded it.

    Most fits keep ``data_info['dependent_var']``; the panel binary and the
    frontier models use ``dep_var``.
    """
    for holder in ("data_info", "model_info"):
        entries = getattr(result, holder, None) or {}
        for key in ("dependent_var", "dep_var"):
            if isinstance(entries.get(key), str):
                return str(entries[key])
    formula = (getattr(result, "model_info", None) or {}).get("formula")
    if isinstance(formula, str) and "~" in formula:
        return formula.split("~", 1)[0].strip() or None
    return None


def _outcome_columns(outcome: Optional[str], frame: pd.DataFrame) -> List[str]:
    """Columns of ``frame`` the outcome is computed from.

    ``y`` is itself; ``np.log(y)`` or ``I(y / pop)`` use the columns named in
    the expression, so a row with a missing ``y`` is out of the sample
    whether or not the outcome was transformed.
    """
    if outcome is None:
        return []
    if outcome in frame.columns:
        return [outcome]
    names = re.findall(r"(?<![\w.])[^\W\d]\w*\b(?!\s*\()", outcome)
    return [c for c in dict.fromkeys(names) if c in frame.columns]


def _estimation_sample(
    result: Any, frame: pd.DataFrame, design: Any, restrict: bool
) -> Tuple[pd.DataFrame, int]:
    """Rows of ``frame`` in Stata's ``e(sample)``.

    Complete on the dependent variable (when present), every model variable,
    and the weight / offset / exposure columns. The stored design
    (``data=None``) is already the estimation sample.
    """
    if not restrict:
        return frame, 0
    from ..fixest._fixef import fe_state

    state = fe_state(result)
    if (
        state is not None
        and state.sample_index is not None
        and frame.index.isin(state.sample_index).sum() == len(state.sample_index)
    ):
        # a fixed-effects fit drops singletons / separated groups too: its
        # sample is recorded by row label
        kept = frame.loc[frame.index.isin(state.sample_index)]
        return kept, len(frame) - len(kept)
    cols = [v for v in design.variables if v in frame.columns]
    cols.extend(_outcome_columns(_outcome_name(result), frame))
    for key in ("weights", "offset", "exposure", "cluster"):
        spec = model_setting(result, key)
        specs = spec if isinstance(spec, (list, tuple)) else [spec]
        cols.extend(c for c in specs if isinstance(c, str) and c in frame.columns)
    if not cols:
        return frame, 0
    keep = frame[cols].notna().all(axis=1)
    n_drop = int((~keep).sum())
    kept = frame.loc[keep] if n_drop else frame
    nobs = (getattr(result, "data_info", None) or {}).get("nobs")
    if (getattr(result, "model_info", None) or {}).get("perfect_prediction_rules"):
        _keep_observed_levels(design, kept)
    if isinstance(nobs, (int, np.integer)) and len(kept) > int(nobs):
        # the fit left out more rows than the incomplete ones, such as those
        # that a dummy predicts perfectly
        used = recorded_sample(result, frame, design)
        if used is not None:
            _keep_observed_levels(design, used)
            return used, len(frame) - len(used)
    if n_drop and isinstance(nobs, (int, np.integer)) and len(kept) != int(nobs):
        warnings.warn(
            StatsPAIWarning(
                f"margins: averaging over {len(kept)} complete row(s) of data "
                f"({n_drop} dropped for missing model variables), but the fit's "
                f"estimation sample had {int(nobs)} rows — data may not be the "
                "estimation data.",
                recovery_hint="Pass the data the model was fitted on.",
                diagnostics={"n_used": len(kept), "n_dropped": n_drop, "nobs": nobs},
            ),
            stacklevel=4,
        )
    return kept, n_drop


def _keep_observed_levels(design: Any, used: pd.DataFrame) -> None:
    """Forget the factor levels that have no row in the fit's sample.

    A level that predicts the outcome perfectly has no coefficient: its margin
    would be that of the base level (Stata leaves it out of ``margins``).
    """
    if hasattr(design, "read_levels"):
        design.read_levels(used)
        return
    factors = getattr(design, "factors", None)
    if not isinstance(factors, dict):
        return
    for var, (levels, base) in list(factors.items()):
        if var not in used.columns:
            continue
        seen = list(pd.unique(used[var].dropna()))
        left = [lv for lv in levels if any(_same_level(lv, v) for v in seen)]
        if len(left) < len(levels) and any(_same_level(lv, base) for lv in left):
            factors[var] = (left, base)


def _averaging_weights(
    result: Any, frame: pd.DataFrame, data: Optional[pd.DataFrame]
) -> Tuple[Any, Optional[str]]:
    """Weights Stata ``margins`` averages with (the fit's own weights)."""
    spec = model_setting(result, "weights")
    if spec is None:
        return None, None
    if isinstance(spec, str):
        if spec in frame.columns:
            return frame[spec].to_numpy(dtype=float), spec
        return spec, spec  # sentinel: needed only when the average varies
    w = np.asarray(spec, dtype=float).ravel()
    nobs = (getattr(result, "data_info", None) or {}).get("nobs")
    if len(w) == len(frame) and (data is None or len(frame) == nobs):
        return w, "array"
    raise MethodIncompatibility(
        "margins: the fit used array weights that cannot be aligned with the "
        "data passed to margins.",
        recovery_hint="Fit with weights='<column>' so margins can align them.",
    )


# ---------------------------------------------------------------------------
# Index-model margins: prediction scale, design and its derivative
# ---------------------------------------------------------------------------
#
# ``margins`` used to return the index coefficients for every model without an
# interaction term -- so after ``sp.logit`` it reported beta (0.568) where
# Stata's ``margins, dydx(*)`` reports the average marginal effect on Pr(y)
# (0.126) -- and, with interactions, a "standard error" std(dydx)/sqrt(n) that
# is not a delta-method SE at all. Both are replaced by the delta method on
# the model's own prediction scale, using the full coefficient covariance.

_LINKS_SUPPORTED = ("identity", "logit", "probit", "cloglog", "log")


def _response_link(result: Any) -> str:
    """The inverse link of the default prediction, as a name."""
    named = glmm_link(result)
    if named is not None:
        return named
    if choice_state(result) is not None:
        raise MethodIncompatibility(
            "this function is not available after a choice model (sp.clogit "
            "with alt=, sp.nlogit, sp.mprobit): it predicts one probability per "
            "alternative, each a function of every alternative's regressors, "
            "not a single index.",
            recovery_hint="Use sp.margins(result, data=...) for dy/dx by "
            "outcome and alternative, sp.margins_at(result, data=..., at={}) "
            "for the average probability of each alternative, or "
            "result.predict() for the probabilities of each case.",
        )
    model_info = getattr(result, "model_info", None) or {}
    data_info = getattr(result, "data_info", None) or {}
    link = model_info.get("link")
    link_obj = data_info.get("link_obj")
    if link_obj is not None:
        link = getattr(link_obj, "name", link)
    if isinstance(link, str) and link.lower() in _LINKS_SUPPORTED:
        return link.lower()
    # z inference without a recorded link is a likelihood fit we cannot read,
    # except after sp.iv(small=False): linear, with ivregress's large-sample z
    # (the nonlinear IV models are labelled "IV probit", "IV Poisson (GMM)" ...)
    linear_iv = str(model_info.get("model_type") or "").startswith("IV-")
    likelihood_fit = (
        data_info.get("inference") == "z"
        and model_info.get("vcov_type") is None
        and not linear_iv
    )
    # a GLM family other than the Gaussian is not linear in the index: a
    # fit that records its family but no link we can read must not fall
    # through to the identity (svyglm(family='binomial') once reported the
    # logit coefficient as the probability slope)
    family = model_info.get("family", data_info.get("family"))
    family = getattr(family, "name", family)
    nonlinear_family = family is not None and str(family).lower() not in (
        "gaussian",
        "normal",
        "linear",
    )
    if link is not None or likelihood_fit or nonlinear_family:
        raise MethodIncompatibility(
            f"margins: the prediction scale of this model (link={link!r}, "
            f"family={family!r}) is not supported or not recorded; reporting "
            "index coefficients would not be marginal effects.",
            recovery_hint=(
                "margins supports linear models and logit / probit / cloglog / "
                "log-link (poisson, nbreg, glm) index models."
            ),
        )
    return "identity"


def _link_derivatives(link: Any, eta: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """``(d mu / d eta, d2 mu / d eta2)`` for the inverse link."""
    if isinstance(link, MarginsExpression):
        return link.derivatives(eta)
    if link == "identity":
        return np.ones_like(eta), np.zeros_like(eta)
    if link == "logit":
        p = 1.0 / (1.0 + np.exp(-eta))
        f = p * (1.0 - p)
        return f, f * (1.0 - 2.0 * p)
    if link == "probit":
        f = stats.norm.pdf(eta)
        return f, -eta * f
    if link == "cloglog":
        e = np.exp(eta)
        f = e * np.exp(-e)
        return f, f * (1.0 - e)
    mu = np.exp(eta)  # log
    return mu, mu


def _apply_subset(
    frame: pd.DataFrame, data: Optional[pd.DataFrame], subset: Any
) -> pd.DataFrame:
    """Rows of the estimation sample that belong to the subpopulation."""
    if data is None:
        raise MethodIncompatibility(
            "margins: subset= selects rows of data=; pass the estimation data.",
        )
    if isinstance(subset, str):
        mask = pd.Series(np.asarray(data.eval(subset), dtype=bool), index=data.index)
    else:
        values = np.asarray(subset)
        if values.shape != (len(data),):
            raise MethodIncompatibility(
                f"subset must have one entry per row of data ({len(data)}); "
                f"got shape {values.shape}"
            )
        mask = pd.Series(values.astype(bool), index=data.index)
    keep = mask.reindex(frame.index).fillna(False).to_numpy(dtype=bool)
    if not keep.any():
        raise MethodIncompatibility(
            "margins: subset= selects no row of the estimation sample.",
        )
    return frame.loc[keep]


def _margins_frame(result: Any, data: Optional[pd.DataFrame]) -> pd.DataFrame:
    """Covariate values to average over: ``data`` or the stored design."""
    if data is not None:
        return data
    data_info = getattr(result, "data_info", None) or {}
    X = data_info.get("X")
    names = data_info.get("var_names")
    if X is not None and names is not None and np.shape(X)[1] == len(names):
        return pd.DataFrame(np.asarray(X, dtype=float), columns=list(names))
    raise MethodIncompatibility(
        "margins needs the covariate values: pass data=<estimation sample>.",
    )


def _offset(result: Any, frame: pd.DataFrame) -> np.ndarray:
    """Offset / log-exposure in the linear predictor, when the fit had one,
    plus the absorbed fixed effects of the rows' levels."""
    from ..fixest._fixef import fe_offset

    # Absorbed fixed effects (sp.feols / fepois / feglm) enter at their
    # estimates; for standard errors that count them as parameters see
    # _fe_delta.py.
    _ret: np.ndarray = _offset_without_fe(result, frame) + fe_offset(
        result, frame, unseen="raise"
    )
    return _ret


def _offset_without_fe(result: Any, frame: pd.DataFrame) -> np.ndarray:
    """Offset / log-exposure in the linear predictor, when the fit had one."""
    total = np.zeros(len(frame))
    for key, transform in (("offset", lambda v: v), ("exposure", np.log)):
        spec = model_setting(result, key)
        if spec is None:
            continue
        if isinstance(spec, str) and spec in frame.columns:
            total = total + transform(frame[spec].to_numpy(dtype=float))
        elif isinstance(spec, str):
            raise ColumnNotFound.from_missing(
                {key: spec},
                list(frame.columns),
                message=(
                    f"margins: the fit used {key}={spec!r}, which is not a column "
                    "of the data passed to margins."
                ),
                extra_hint="Pass data= containing the offset/exposure column.",
            )
        else:
            raise MethodIncompatibility(
                f"margins: the fit used {key}={spec!r}, which is not a column of "
                "the data passed to margins.",
                recovery_hint="Pass data= containing the offset/exposure column.",
            )
    return total


def _get_vcov(result: Any) -> np.ndarray:
    """Full coefficient covariance for the gradient-based margins functions.

    ``margins_at`` / ``contrast`` / ``pwcompare`` combine several coefficients
    through a gradient, so the diagonal-of-standard-errors fallback used before
    silently dropped every covariance term. Without a stored matrix that
    matches the reported standard errors they now refuse.
    """
    V, _ = coefficient_covariance(result)
    if V is None:
        raise MethodIncompatibility(
            "this margins function combines several coefficients and needs "
            "their full covariance matrix, which the result does not carry.",
            recovery_hint="Refit with an estimator that stores data_info['var_cov'].",
        )
    return V


def _estimate_column(margins_df: pd.DataFrame, default: str) -> str:
    """The estimate column of a margins table: ``dy/dx`` or the elasticity
    column of ``slope=`` (``ey/ex`` ...)."""
    for col in ("dy/dx", "ey/ex", "ey/dx", "dy/ex"):
        if col in margins_df.columns:
            return col
    return default


def marginsplot(
    margins_df: pd.DataFrame,
    ax: Any = None,
    figsize: Tuple[float, float] = (8, 5),
    color: str = "#2C3E50",
    title: Optional[str] = None,
) -> Tuple[Any, Any]:
    """
    Plot marginal effects with confidence intervals.

    Parameters
    ----------
    margins_df : pd.DataFrame
        Output from ``margins()``.
    ax : matplotlib Axes, optional
    figsize : tuple
    color : str
    title : str, optional

    Returns
    -------
    (fig, ax)

    Examples
    --------
    >>> import statspai as sp
    >>> df = sp.cps_wage()
    >>> result = sp.regress("log_wage ~ education + experience + female",
    ...                     data=df)
    >>> me = sp.margins(result, data=df)
    >>> fig, ax = sp.marginsplot(me, title='AME of wage determinants')
    >>> fig.savefig('margins.png')  # doctest: +SKIP
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        raise ImportError("matplotlib required. Install: pip install matplotlib")

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.get_figure()

    vars = margins_df["variable"].values
    est_col = _estimate_column(margins_df, "dy/dx")
    dydx = margins_df[est_col].values
    lo = margins_df["ci_lower"].values
    hi = margins_df["ci_upper"].values

    y_pos = np.arange(len(vars))

    ax.scatter(dydx, y_pos, color=color, s=50, zorder=5)
    ax.errorbar(
        dydx,
        y_pos,
        xerr=[dydx - lo, hi - dydx],
        fmt="none",
        color=color,
        capsize=4,
        linewidth=1.5,
        zorder=3,
    )
    ax.axvline(x=0, color="gray", linestyle="--", linewidth=0.8)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(vars)
    ax.invert_yaxis()
    ax.set_xlabel(
        "Marginal Effect (dy/dx)" if est_col == "dy/dx" else f"Elasticity ({est_col})"
    )
    ax.set_title(title or "Average Marginal Effects")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()

    return fig, ax


# ---------------------------------------------------------------------------
# margins_at: Predictive margins at specific covariate values
# ---------------------------------------------------------------------------


def _level_margins(
    ctx: "_MarginsContext", variable: str, levels: List[Any]
) -> Tuple[Dict[Any, float], Dict[Any, np.ndarray]]:
    """Predictive margin and its gradient with ``variable`` set to each level."""
    margins_: Dict[Any, float] = {}
    grads: Dict[Any, np.ndarray] = {}
    for lev in levels:
        eta, X = ctx.index_at({variable: lev})
        mu, slope = _mu_and_slope(ctx.link, eta)
        margins_[lev] = float(ctx.mean(mu))
        grads[lev] = ctx.ext(ctx.mean(slope[:, None] * X), slope)
    return margins_, grads


def _ambiguous_variables(design: Any) -> set:
    """Variables the design reads both as a factor and numerically."""
    return set(getattr(design, "_ambiguous", None) or ())


def _refuse_ambiguous(design: Any, variables: List[str], fn: str) -> None:
    both = [v for v in variables if v in _ambiguous_variables(design)]
    if both:
        raise MethodIncompatibility(
            f"{fn}: {both} enter the model both as a factor (C(x) or a "
            "categorical column) and numerically (x, I(x == 3), ...), so "
            "margins cannot tell whether to report a derivative or discrete "
            "changes by level.",
            recovery_hint="For changes between values use sp.contrast or "
            "sp.margins_at (setting the variable is defined), or refit with "
            "the variable entered one way only (C(x) for levels, x for a "
            "slope).",
            diagnostics={"ambiguous": both},
        )


def _in_model(design: Any, variable: str) -> bool:
    """``variable`` enters the model (setting it to a value is defined even
    when it enters both as a factor and numerically)."""
    return variable in design.variables or variable in _ambiguous_variables(design)


def _require_model_variable(ctx: "_MarginsContext", variable: str, fn: str) -> None:
    if not _in_model(ctx.design, variable):
        raise MethodIncompatibility(
            f"{fn}: {variable!r} is not in the model "
            "(Stata: 'not found in list of covariates', r(322)).",
            recovery_hint=f"Model variables: {ctx.design.variables}.",
        )


def _check_crit_dist(crit_dist: Any, fn: str) -> bool:
    """Whether the call asks for the normal instead of the fit's law."""
    if crit_dist is None:
        return False
    if crit_dist == "normal":
        return True
    raise MethodIncompatibility(
        f"{fn}: crit_dist must be 'normal' or None, got {crit_dist!r}.",
        recovery_hint="None keeps the distribution of the fit.",
    )


def _refer_to_normal(table: pd.DataFrame, alpha: float) -> pd.DataFrame:
    """The p-values and limits of a margins table on the normal."""
    if "se" not in table.columns:  # vcov=False
        return table
    effect = next(c for c in MARGINS_TIDY if c != "variable" and c in table.columns)
    est = table[effect].to_numpy(dtype=float)
    se = table["se"].to_numpy(dtype=float)
    out = table.copy()
    half = stats.norm.ppf(1 - alpha / 2) * se
    if "z" in table.columns:  # a table of margins has limits only
        out["pvalue"] = 2 * stats.norm.sf(np.abs(table["z"].to_numpy(dtype=float)))
    out["ci_lower"] = est - half
    out["ci_upper"] = est + half
    return out


def _t_or_z(df: float) -> Tuple[Any, Any]:
    """(ppf, sf) of the reference law: t(df) after regress, N(0,1) after ML."""
    if np.isfinite(df):
        return (lambda q: stats.t.ppf(q, df)), (lambda x: stats.t.sf(x, df))
    return stats.norm.ppf, stats.norm.sf


def _choice_options(fn: str, **given: Any) -> None:
    """Refuse the options that have no meaning after a choice model."""
    used = [k for k, v in given.items() if v is not None]
    if used:
        raise MethodIncompatibility(
            f"{fn}: {used} are not available after a choice model (sp.clogit "
            "with alt=, sp.nlogit, sp.mprobit); its one prediction is the "
            "probability of each alternative.",
            recovery_hint="at=, method=, alternative= and subset= are available.",
            diagnostics={"options": used},
        )


def _refuse_alternative(alternative: Any, fn: str) -> None:
    if alternative is not None:
        raise MethodIncompatibility(
            f"{fn}: alternative= applies after a choice model (sp.clogit with "
            "alt=, sp.nlogit, sp.mprobit).",
            recovery_hint="Drop alternative=.",
        )


@tidy_option(MARGINS_TIDY)
def margins_at(
    result: Any,
    data: pd.DataFrame,
    at: Dict[str, Any],
    alpha: float = 0.05,
    contrast: Optional[str] = None,
    subset: Any = None,
    predict: Optional[str] = None,
    category: Any = None,
    vcov: bool = True,
    expression: Any = None,
    alternative: Any = None,
    tidy: bool = False,
    crit_dist: Optional[Literal["normal"]] = None,
) -> pd.DataFrame:
    """
    Compute predictive margins at specific covariate values.

    Equivalent to Stata's ``margins, at(experience=(1 5 10 15 20))``.

    For each combination of *at* values, every observation has the *at*
    variables set to those values while all other covariates stay at their
    observed levels.  The prediction -- on the model's default scale: the
    linear prediction after ``regress``, ``Pr(y=1)`` after ``logit`` /
    ``probit``, the expected count after ``poisson`` -- is averaged over the
    estimation sample (weighted when the fit was) to give the *predictive
    margin* at that point, with delta-method SEs and t(df) / z inference as
    the fit's own.

    Parameters
    ----------
    result : EconometricResults
        Fitted model result (must have ``.params`` and associated data).
    data : pd.DataFrame
        Data to compute margins on.
    at : dict
        Mapping of variable names to lists/arrays of values.
        If multiple variables are given, the Cartesian product of all
        value lists is used.  Example::

            at={"experience": [1, 5, 10], "female": [0, 1]}

        produces 6 grid points. Every key must be a model variable.
    alpha : float, default 0.05
        Significance level for confidence intervals.
    contrast : {None, 'first', 'adjacent'}, default None
        Return differences between grid points instead of the margins:
        each point against the first one (``'first'``) or against the
        point before it (``'adjacent'``). The standard error uses the
        covariance between the two margins, which the separate rows do
        not show. With ``at={"dose": [30, 60]}`` this is g-computation of
        the effect of moving everyone from 30 to 60, whatever shape the
        model gives the dose (R ``marginaleffects::avg_comparisons(
        variables = list(dose = c(30, 60)))``).
    subset : str or boolean array-like, optional
        Average over a subpopulation of ``data``; see :func:`margins`.
    predict, category : optional
        The prediction after a limited-dependent-variable model and the
        outcome categories to report; see :func:`margins`. Multiple-outcome
        predictions add an ``outcome`` column.
    vcov : bool, default True
        ``False`` returns the margins without standard errors. After a fit
        with absorbed fixed effects the predictive margins depend on the
        estimated effects (and so do contrasts after a non-linear link);
        after a Poisson fit their standard errors count the effects as
        parameters (Stata), otherwise they are refused unless
        ``vcov=False``; see :func:`margins`.
    expression : str or callable, optional
        Average a function of the linear prediction instead of the default
        prediction (Stata ``margins, at(...) expression(exp(xb()))``); see
        :func:`margins` for the syntax. Index models only.

    alternative : optional
        After a choice model only: ``None`` or ``'each'`` sets a regressor
        that varies over the alternatives for one alternative at a time,
        ``'simultaneous'`` for all at once, and the name of an alternative
        for that one; see :func:`margins`.
    tidy : bool, default False
        ``True`` names the columns as ``result.tidy()`` and
        ``sp.margins(tidy=True)`` do: ``estimate`` (instead of ``margin``
        or ``contrast``), ``std_error``, ``conf_low``, ``conf_high``, and
        with ``contrast`` also ``statistic`` and ``p_value``. The *at*
        columns keep their names.
    crit_dist : {'normal'}, optional
        ``'normal'`` refers the p-values and limits to the normal instead
        of the fit's own distribution, as Stata ``margins`` does after
        ``ivregress, small``, ``xtreg, fe`` and ``reghdfe``; see
        :func:`margins`.

    Returns
    -------
    pd.DataFrame
        One row per grid point with columns for each *at* variable,
        plus ``margin``, ``se``, ``ci_lower``, ``ci_upper``. With
        ``contrast``, one row per comparison: the *at* columns of the
        point, ``versus`` (the point it is compared with), ``contrast``,
        ``se``, ``z``, ``pvalue``, ``ci_lower``, ``ci_upper``.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(42)
    >>> df = pd.DataFrame({
    ...     "experience": rng.integers(0, 20, size=200).astype(float),
    ...     "female": rng.integers(0, 2, size=200).astype(float),
    ... })
    >>> df["wage"] = (10.0 + 0.5 * df["experience"]
    ...               - 1.0 * df["female"] + rng.normal(size=200))
    >>> result = sp.regress(
    ...     "wage ~ experience + female + experience:female", data=df
    ... )
    >>> m = sp.margins_at(result, data=df, at={"experience": [1, 5, 10, 15, 20]})
    >>> m.shape[0]
    5
    >>> m.columns.tolist()
    ['experience', 'margin', 'se', 'ci_lower', 'ci_upper']
    """
    if contrast not in (None, "first", "adjacent"):
        raise MethodIncompatibility(
            f"margins_at: contrast must be None, 'first' or 'adjacent'; "
            f"got {contrast!r}"
        )
    normal = _check_crit_dist(crit_dist, "margins_at")
    if choice_state(result) is not None:
        _choice_options(
            "margins_at", predict=predict, category=category, expression=expression
        )
        out = choice_margins_at(result, data, at, alpha, contrast, alternative, subset)
        out = _refer_to_normal(out, alpha) if normal else out
        return out if vcov else _without_inference(out)
    _refuse_alternative(alternative, "margins_at")
    ldv = ldv_model(result) or count_model(result, predict)
    if ldv is not None and expression is not None:
        raise MethodIncompatibility(
            "margins_at(expression=) is available after index models; after "
            "limited-dependent-variable models use predict=.",
        )
    if ldv is not None:
        out = ldv_margins_at(ldv, data, at, alpha, contrast, subset, predict, category)
        out = _refer_to_normal(out, alpha) if normal else out
        return out if vcov else _without_inference(out)
    _reject_ldv_options(predict, category, "margins_at", result)
    ctx = _MarginsContext(
        result, data, alpha=alpha, subset=subset, vcov=vcov, expression=expression
    )
    if normal:
        ctx.df = float("inf")
    for v in at:
        _require_model_variable(ctx, v, "margins_at")
    # a contrast of linear predictions is free of the absorbed effects
    ctx.check_fe("margins_at", ctx.link != "identity" or contrast is None)
    ppf, sf = _t_or_z(ctx.df)
    crit = ppf(1 - alpha / 2)
    points: List[Tuple[Dict[str, Any], float, np.ndarray]] = []

    at_vars = list(at.keys())
    at_values = [np.atleast_1d(at[v]).tolist() for v in at_vars]
    rows = []
    for point in itertools_product(*at_values):
        point_dict = dict(zip(at_vars, point))
        eta, X = ctx.index_at(point_dict)
        mu, slope = _mu_and_slope(ctx.link, eta)
        margin = float(ctx.mean(mu))
        gradient = ctx.ext(ctx.mean(slope[:, None] * X), slope)
        se = float(np.sqrt(max(ctx.quad(gradient), 0.0)))
        points.append((point_dict, margin, gradient))
        row = dict(point_dict)
        row.update(
            {
                "margin": margin,
                "se": se,
                "ci_lower": margin - crit * se,
                "ci_upper": margin + crit * se,
            }
        )
        rows.append(row)
    if contrast is not None:
        if len(points) < 2:
            raise MethodIncompatibility(
                "margins_at: a contrast needs at least two grid points.",
            )
        rows = []
        for k in range(1, len(points)):
            point_dict, margin, gradient = points[k]
            ref_dict, ref_margin, ref_gradient = points[
                0 if contrast == "first" else k - 1
            ]
            diff = margin - ref_margin
            g = gradient - ref_gradient
            se = float(np.sqrt(max(ctx.quad(g), 0.0)))
            z = diff / se if se > 0 else 0.0
            row = dict(point_dict)
            row.update(
                {
                    "versus": ", ".join(f"{a}={b}" for a, b in ref_dict.items()),
                    "contrast": diff,
                    "se": se,
                    "z": z,
                    "pvalue": float(2 * sf(abs(z))),
                    "ci_lower": diff - crit * se,
                    "ci_upper": diff + crit * se,
                }
            )
            rows.append(row)
    out = pd.DataFrame(rows)
    if not vcov:
        out = _without_inference(out)
    out.attrs.update(ctx.attrs())
    return out


_INFERENCE_COLUMNS = ("se", "z", "pvalue", "ci_lower", "ci_upper")


def _without_inference(out: pd.DataFrame) -> pd.DataFrame:
    """``vcov=False``: the margins table without its inference columns
    (after an LDV model these used to come back regardless)."""
    attrs = dict(out.attrs)
    out = out[[c for c in out.columns if c not in _INFERENCE_COLUMNS]]
    out.attrs.update(attrs)
    return out


# ---------------------------------------------------------------------------
# margins_at_plot: Visualise predictive margins
# ---------------------------------------------------------------------------


def margins_at_plot(
    margins_at_df: pd.DataFrame,
    x: Optional[str] = None,
    by: Optional[str] = None,
    ax: Any = None,
    figsize: Tuple[float, float] = (8, 5),
    title: Optional[str] = None,
    xlabel: Optional[str] = None,
    ylabel: str = "Predicted Value",
    palette: Optional[List[str]] = None,
) -> Tuple[Any, Any]:
    """
    Plot predictive margins from ``margins_at()`` with confidence bands.

    Parameters
    ----------
    margins_at_df : pd.DataFrame
        Output from ``margins_at()``.
    x : str, optional
        Variable to place on the x-axis.  If *None*, inferred as the
        at-variable with the most unique values.
    by : str, optional
        Variable to produce separate lines for (legend grouping).
    ax : matplotlib Axes, optional
    figsize : tuple
    title : str, optional
    xlabel : str, optional
    ylabel : str
    palette : list of str, optional
        Colours for each ``by`` group.

    Returns
    -------
    (fig, ax)

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(42)
    >>> df = pd.DataFrame({
    ...     "experience": rng.integers(0, 20, size=200).astype(float),
    ...     "female": rng.integers(0, 2, size=200).astype(float),
    ... })
    >>> df["wage"] = (10.0 + 0.5 * df["experience"]
    ...               - 1.0 * df["female"] + rng.normal(size=200))
    >>> res = sp.regress(
    ...     "wage ~ experience + female + experience:female", data=df
    ... )
    >>> m = sp.margins_at(
    ...     res, data=df, at={"experience": [1, 5, 10, 15, 20]}
    ... )
    >>> fig, ax = sp.margins_at_plot(m, x="experience")
    >>> fig.savefig("margins_at.png")  # doctest: +SKIP
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        raise ImportError("matplotlib required.  Install: pip install matplotlib")

    # Detect at-variable columns (everything except margin/se/ci_*)
    meta_cols = {"margin", "se", "ci_lower", "ci_upper"}
    at_cols = [c for c in margins_at_df.columns if c not in meta_cols]

    if x is None:
        # Pick the at-variable with the most unique values
        x = max(at_cols, key=lambda c: margins_at_df[c].nunique())

    if by is None:
        remaining = [c for c in at_cols if c != x]
        if remaining:
            by = remaining[0]

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.get_figure()

    default_palette = [
        "#2C3E50",
        "#E74C3C",
        "#3498DB",
        "#2ECC71",
        "#9B59B6",
        "#F39C12",
        "#1ABC9C",
        "#E67E22",
    ]
    colors = palette or default_palette

    if by is not None:
        groups = margins_at_df[by].unique()
        for idx, grp in enumerate(groups):
            sub = margins_at_df[margins_at_df[by] == grp].sort_values(x)
            color = colors[idx % len(colors)]
            ax.plot(sub[x], sub["margin"], marker="o", color=color, label=f"{by}={grp}")
            ax.fill_between(
                sub[x], sub["ci_lower"], sub["ci_upper"], alpha=0.15, color=color
            )
        ax.legend()
    else:
        sub = margins_at_df.sort_values(x)
        ax.plot(sub[x], sub["margin"], marker="o", color=colors[0])
        ax.fill_between(
            sub[x], sub["ci_lower"], sub["ci_upper"], alpha=0.20, color=colors[0]
        )

    ax.set_xlabel(xlabel or x)
    ax.set_ylabel(ylabel)
    ax.set_title(title or "Predictive Margins")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()

    return fig, ax


# ---------------------------------------------------------------------------
# contrast: Contrasts of predictive margins
# ---------------------------------------------------------------------------


def contrast(
    result: Any,
    data: pd.DataFrame,
    variable: str,
    method: str = "r",
    reference: Any = None,
    alpha: float = 0.05,
    effect: str = "difference",
    subset: Any = None,
    within: Optional[str] = None,
    interaction: Optional[str] = None,
    crit_dist: Optional[Literal["normal"]] = None,
) -> pd.DataFrame:
    """
    Compute contrasts of predictive margins across levels of a variable.

    Equivalent to Stata's ``margins r.var`` / ``margins <op>.var``, with
    simple effects ``margins <op>.A@B`` and interaction contrasts
    ``margins <op>.A#<op>.B``.

    Parameters
    ----------
    result : EconometricResults
        Fitted model result.
    data : pd.DataFrame
        Estimation data.
    variable : str
        Categorical variable whose levels are contrasted. A Stata-style
        specification is also read when it is not a column name:
        ``"g.educ4"`` (operator), ``"r.treat@depstat"`` (simple effects,
        same as ``within=``) and ``"r.treat#r.depstat"`` (interaction
        contrasts, same as ``interaction=``).
    method : str or array-like, default 'r'
        Contrast operator (Stata's contrast operators):

        - ``'r'`` (reference): each level vs *reference* level.
        - ``'a'`` / ``'ar'`` (adjacent): each level vs the next / the
          previous level.
        - ``'g'`` / ``'gw'`` (grand mean): each level vs the mean of the
          level margins, unweighted / weighted by the level frequencies.
        - ``'h'`` / ``'hw'`` (Helmert): each level vs the (weighted) mean
          of the later levels.
        - ``'j'`` / ``'jw'`` (reverse Helmert): each level vs the
          (weighted) mean of the earlier levels.
        - ``'p'`` / ``'q'`` (orthogonal polynomial): linear, quadratic,
          ... contrasts in the numeric level values / in the level order,
          scaled as Stata's (unit length divided by sqrt(number of levels)).
        - a list of weights, one per level in sorted order, or a list of
          such lists (Stata ``contrast {educ4 -1 1 0 0}``).
    reference : scalar, optional
        Reference level when ``method='r'``.  Defaults to the smallest
        observed level.
    alpha : float, default 0.05
        Significance level.
    effect : {'difference', 'ratio', 'odds_ratio'}, default 'difference'
        Scale of the contrast between two predictive margins ``m1`` and
        ``m0``. ``'ratio'`` is ``m1 / m0`` (a marginal risk ratio after a
        binary-outcome model) and ``'odds_ratio'`` is
        ``[m1 / (1 - m1)] / [m0 / (1 - m0)]``, the marginal odds ratio,
        which unlike the coefficient of a logistic regression is a
        population-averaged quantity. Inference is by the delta method on
        the log scale: ``se`` is the standard error of the log ratio, the
        test is of a ratio of one, and the interval is the exponentiated
        log-scale interval (R ``marginaleffects`` ``comparison =
        "lnratioavg"`` / ``"lnoravg"`` with ``transform = exp``). Not
        available with ``method='gw'``.
    subset : str or boolean array-like, optional
        Average over a subpopulation of ``data``: a boolean mask aligned
        with its rows, or an expression for ``data.eval`` such as
        ``"treat == 1"``. The model's factor levels still come from the
        whole of ``data``, so with ``"treat == 1"`` the contrast between
        the levels of ``treat`` is the effect on the treated and with
        ``"treat == 0"`` the effect on the untreated (Stata ``margins,
        subpop()``; R ``marginaleffects`` ``newdata = subset(...)``).
        Passing an already subsetted frame as ``data`` is not the same:
        a level that is absent from it cannot be contrasted.
    within : str, optional
        Simple effects (Stata ``<op>.var@within``): the contrasts of
        ``variable`` with ``within`` set to each of its levels for every
        row; a leading ``within`` column gives the level.
    interaction : str, optional
        Interaction contrasts (Stata ``<op>.var#<op2>.other``): the second
        factor, optionally with its operator as ``"a.other"`` (default
        ``r``). Each row is the double difference ``sum_ab W[i,a] W2[j,b]
        m(a, b)`` of the cell margins.
    crit_dist : {'normal'}, optional
        ``'normal'`` refers the p-values and limits to the normal instead
        of the fit's own distribution, as Stata ``margins`` does after
        ``ivregress, small``, ``xtreg, fe`` and ``reghdfe``; see
        :func:`margins`.

    Returns
    -------
    pd.DataFrame
        Columns: ``contrast_label``, ``contrast``, ``se``, ``z``,
        ``pvalue``, ``ci_lower``, ``ci_upper`` (and ``within``).
        With an operator other than ``'r'`` / ``'ar'`` / ``'gw'``, or with
        ``within`` / ``interaction``, ``.attrs['joint']`` holds the Wald
        test that every contrast is zero (Stata's "Joint" row: ``stat``,
        ``df1``, ``df2``, ``pvalue``, ``distribution``) and, with
        ``within``, ``.attrs['joint_within']`` the test within each level
        (Stata ``contrast var@within``).

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(1)
    >>> n = 300
    >>> group = rng.integers(0, 3, size=n).astype(float)
    >>> df = pd.DataFrame({
    ...     "group": group,
    ...     "experience": rng.normal(10, 3, size=n),
    ... })
    >>> df["wage"] = (10 + 2.0 * df["group"]
    ...               + 0.3 * df["experience"] + rng.normal(size=n))
    >>> result = sp.regress("wage ~ group + experience", data=df)
    >>> c = sp.contrast(result, data=df, variable="group",
    ...                 method="r", reference=0)
    >>> c["contrast_label"].tolist()
    ['1.0 vs 0', '2.0 vs 0']

    Orthogonal polynomial contrasts (Stata ``margins p.group``):

    >>> r2 = sp.regress("wage ~ C(group) + experience", data=df)
    >>> sp.contrast(r2, data=df, variable="p.group")["contrast_label"].tolist()
    ['linear', 'quadratic']
    """
    if isinstance(variable, str) and data is not None:
        spec = parse_contrast_spec(variable, list(data.columns))
        if spec is not None:
            op, variable, sep, op2, var2 = spec
            if op is not None:
                method = op
            if sep == "@":
                within = var2
            elif sep == "#":
                interaction = f"{op2}.{var2}" if op2 else var2
    general = (
        not isinstance(method, str)
        or method not in ("r", "ar", "gw")
        or within is not None
        or interaction is not None
    )
    ctx = _MarginsContext(result, data, alpha=alpha, subset=subset)
    if _check_crit_dist(crit_dist, "contrast"):
        ctx.df = float("inf")
    ctx.check_fe("contrast", ctx.link != "identity")
    _require_model_variable(ctx, variable, "contrast")
    if general:
        if effect != "difference":
            raise MethodIncompatibility(
                "contrast: effect='ratio' / 'odds_ratio' is available with "
                "method='r' or 'ar' only.",
                recovery_hint="Use effect='difference' with this operator.",
            )
        inter = None
        if interaction is not None:
            if "." in interaction:
                i_op, i_var = interaction.split(".", 1)
            else:
                i_op, i_var = "r", interaction
            _require_model_variable(ctx, i_var, "contrast")
            inter = (i_var, i_op)
        if within is not None:
            _require_model_variable(ctx, within, "contrast")
        out = general_contrast(
            ctx,
            variable,
            method,
            reference,
            within,
            inter,
            alpha,
            _mu_and_slope,
            _t_or_z,
        )
        joint = out.attrs.get("joint")
        out.attrs.update(ctx.attrs())
        out.attrs["effect"] = effect
        out.attrs["operator"] = method if isinstance(method, str) else "custom"
        if joint is not None:
            out.attrs["joint"] = joint
        return out
    ppf, sf = _t_or_z(ctx.df)
    crit = ppf(1 - alpha / 2)

    if effect not in ("difference", "ratio", "odds_ratio"):
        raise MethodIncompatibility(
            f"effect must be 'difference', 'ratio' or 'odds_ratio'; got {effect!r}"
        )
    if effect != "difference" and method == "gw":
        raise MethodIncompatibility(
            "contrast: a ratio against the grand mean is not defined here.",
            recovery_hint="Use method='r' or 'ar' with effect=.",
        )

    levels = sorted(ctx.frame[variable].dropna().unique())
    if ctx.design.is_factor(variable) and variable in ctx.design.factors:
        # A factor's levels are those the model was fitted with, so that a
        # contrast averaged over a subpopulation in which only one level
        # is observed (the treated, for an effect on the treated) is still
        # the contrast between the model's levels.
        levels = sorted(ctx.design.factors[variable][0])
    level_margins, level_grads = _level_margins(ctx, variable, levels)

    if effect != "difference":
        # Work on the log (or logit) scale: a difference there is the log
        # ratio (log odds ratio), and the chain rule rescales the gradient.
        for lev in levels:
            m = float(level_margins[lev])
            if m <= 0 or (effect == "odds_ratio" and m >= 1):
                raise MethodIncompatibility(
                    f"contrast(effect={effect!r}): the predictive margin at "
                    f"{variable}={lev} is {m:.4g}, outside the range where "
                    "the ratio is defined.",
                    recovery_hint="Ratios need positive margins (and odds "
                    "ratios margins below one), e.g. from a logit or "
                    "Poisson model.",
                )
            if effect == "ratio":
                level_margins[lev] = float(np.log(m))
                level_grads[lev] = level_grads[lev] / m
            else:
                level_margins[lev] = float(np.log(m / (1 - m)))
                level_grads[lev] = level_grads[lev] / (m * (1 - m))

    def _row(label: str, diff: float, grad_diff: np.ndarray) -> Dict[str, Any]:
        se = float(np.sqrt(max(ctx.quad(grad_diff), 0.0)))
        z = diff / se if se > 0 else 0.0
        lo, hi = diff - crit * se, diff + crit * se
        if effect != "difference":
            diff, lo, hi = float(np.exp(diff)), float(np.exp(lo)), float(np.exp(hi))
        return {
            "contrast_label": label,
            "contrast": diff,
            "se": se,
            "z": z,
            "pvalue": float(2 * sf(abs(z))),
            "ci_lower": lo,
            "ci_upper": hi,
        }

    rows = []
    if method == "r":
        if reference is None:
            reference = levels[0]
        ref_key = next((lv for lv in levels if _same_level(lv, reference)), None)
        if ref_key is None:
            raise MethodIncompatibility(
                f"contrast: reference level {reference!r} is not observed in "
                f"{variable!r} (levels {levels}).",
            )
        for lev in levels:
            if lev == ref_key:
                continue
            rows.append(
                _row(
                    f"{lev} vs {reference}",
                    level_margins[lev] - level_margins[ref_key],
                    level_grads[lev] - level_grads[ref_key],
                )
            )
    elif method == "ar":
        for i in range(1, len(levels)):
            lev, prev = levels[i], levels[i - 1]
            rows.append(
                _row(
                    f"{lev} vs {prev}",
                    level_margins[lev] - level_margins[prev],
                    level_grads[lev] - level_grads[prev],
                )
            )
    elif method == "gw":
        col = ctx.frame[variable]
        shares = {
            lev: float(ctx.mean((col == lev).to_numpy(dtype=float))) for lev in levels
        }
        grand_margin = sum(shares[lev] * level_margins[lev] for lev in levels)
        grand_grad = sum(shares[lev] * level_grads[lev] for lev in levels)
        for lev in levels:
            rows.append(
                _row(
                    f"{lev} vs grand mean",
                    level_margins[lev] - grand_margin,
                    level_grads[lev] - grand_grad,
                )
            )
    else:
        raise ValueError(f"Unknown contrast method '{method}'. Use 'r', 'ar', or 'gw'.")

    if not rows:
        raise MethodIncompatibility(
            f"contrast: only one level of {variable!r} ({levels}) is "
            "available, so there is nothing to contrast.",
            recovery_hint="Enter the variable as C(...) in the model and, "
            "to average over a subpopulation, pass the full data with "
            "subset= rather than a subsetted frame.",
        )
    out = pd.DataFrame(rows)
    out.attrs.update(ctx.attrs())
    out.attrs["effect"] = effect
    return out


# ---------------------------------------------------------------------------
# pwcompare: Pairwise comparisons of predictive margins
# ---------------------------------------------------------------------------


def pwcompare(
    result: Any,
    data: pd.DataFrame,
    variable: str,
    adjust: str = "none",
    alpha: float = 0.05,
    crit_dist: Optional[Literal["normal"]] = None,
) -> pd.DataFrame:
    """
    Pairwise comparisons of predictive margins across all levels.

    Equivalent to Stata's ``pwcompare <var>``.

    Parameters
    ----------
    result : EconometricResults
        Fitted model result.
    data : pd.DataFrame
        Estimation data.
    variable : str
        Categorical variable whose levels are compared pairwise.
    adjust : str, default 'none'
        P-value adjustment method:

        - ``'none'``: unadjusted.
        - ``'bonferroni'``: Bonferroni correction.
        - ``'sidak'``: Sidak correction.
        - ``'holm'``: Holm step-down procedure.
        - ``'tukey'``: Tukey's honestly significant difference (Stata
          ``mcompare(tukey)``): the studentized range over the number of
          levels with the fit's residual degrees of freedom (infinite after
          a likelihood fit), each pair with its own standard error
          (Tukey-Kramer), and simultaneous intervals.
    alpha : float, default 0.05
        Significance level for (adjusted) confidence intervals.
    crit_dist : {'normal'}, optional
        ``'normal'`` refers the p-values and limits to the normal instead
        of the fit's own distribution, as Stata ``margins`` does after
        ``ivregress, small``, ``xtreg, fe`` and ``reghdfe``; see
        :func:`margins`.

    Returns
    -------
    pd.DataFrame
        Columns: ``comparison``, ``diff``, ``se``, ``z``, ``pvalue``,
        ``pvalue_adj``, ``ci_lower``, ``ci_upper``.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(1)
    >>> n = 300
    >>> group = rng.integers(0, 3, size=n).astype(float)
    >>> df = pd.DataFrame({
    ...     "group": group,
    ...     "experience": rng.normal(10, 3, size=n),
    ... })
    >>> df["wage"] = (10 + 2.0 * df["group"]
    ...               + 0.3 * df["experience"] + rng.normal(size=n))
    >>> result = sp.regress("wage ~ group + experience", data=df)
    >>> pw = sp.pwcompare(result, data=df, variable="group",
    ...                   adjust="bonferroni")
    >>> bool((pw["pvalue_adj"] >= pw["pvalue"]).all())
    True
    """
    ctx = _MarginsContext(result, data, alpha=alpha)
    if _check_crit_dist(crit_dist, "pwcompare"):
        ctx.df = float("inf")
    ctx.check_fe("pwcompare", ctx.link != "identity")
    _require_model_variable(ctx, variable, "pwcompare")
    ppf, sf = _t_or_z(ctx.df)

    levels = sorted(ctx.frame[variable].dropna().unique())
    level_margins, level_grads = _level_margins(ctx, variable, levels)

    pairs = [
        (levels[i], levels[j])
        for i in range(len(levels))
        for j in range(i + 1, len(levels))
    ]
    n_comp = len(pairs)
    rows: List[Dict[str, Any]] = []
    for lev_a, lev_b in pairs:
        diff = level_margins[lev_b] - level_margins[lev_a]
        grad_diff = level_grads[lev_b] - level_grads[lev_a]
        se = float(np.sqrt(max(ctx.quad(grad_diff), 0.0)))
        z = diff / se if se > 0 else 0.0
        rows.append(
            {
                "comparison": f"{lev_b} vs {lev_a}",
                "diff": diff,
                "se": se,
                "z": z,
                "pvalue": float(2 * sf(abs(z))),
            }
        )

    if adjust == "tukey":
        from ._tukey import tukey_critical, tukey_pvalues

        adj_pvals = tukey_pvalues([r["z"] for r in rows], len(levels), ctx.df)
        crit = tukey_critical(alpha, len(levels), ctx.df)
    else:
        raw_pvals = [r["pvalue"] for r in rows]
        adj_pvals = _adjust_pvalues(raw_pvals, method=adjust, n_comparisons=n_comp)
        alpha_adj = _adjusted_alpha(alpha, adjust, n_comp)
        crit = ppf(1 - alpha_adj / 2)
    for r, padj in zip(rows, adj_pvals):
        r["pvalue_adj"] = padj
        r["ci_lower"] = r["diff"] - crit * r["se"]
        r["ci_upper"] = r["diff"] + crit * r["se"]

    out = pd.DataFrame(rows)
    out.attrs.update(ctx.attrs())
    return out


def _adjust_pvalues(
    pvals: Any,
    method: str,
    n_comparisons: int,
) -> List[float]:
    """Apply multiple-comparison correction to p-values."""
    pvals = np.asarray(pvals, dtype=float)
    if method == "none":
        return [float(p) for p in pvals.tolist()]
    elif method == "bonferroni":
        return [float(p) for p in np.minimum(pvals * n_comparisons, 1.0).tolist()]
    elif method == "sidak":
        # 1 - (1 - p)^m cancels to exactly 0 for p < ~1e-17; the log1p /
        # expm1 form keeps full precision (Stata reports 7.0e-26 there).
        sidak = -np.expm1(n_comparisons * np.log1p(-pvals))
        return [float(p) for p in np.minimum(sidak, 1.0).tolist()]
    elif method == "holm":
        n = len(pvals)
        order = np.argsort(pvals)
        adj = np.empty(n)
        for rank, idx in enumerate(order):
            adj[idx] = min(pvals[idx] * (n_comparisons - rank), 1.0)
        # Enforce monotonicity
        cum_max = 0.0
        for idx in order:
            cum_max = max(cum_max, adj[idx])
            adj[idx] = cum_max
        return [float(p) for p in adj.tolist()]
    else:
        raise ValueError(
            f"Unknown adjustment method '{method}'. "
            "Use 'none', 'bonferroni', 'sidak', 'holm' or 'tukey'."
        )


def _adjusted_alpha(alpha: float, method: str, n_comparisons: int) -> float:
    """Return adjusted significance level for CI construction."""
    if method == "none":
        return alpha
    elif method == "bonferroni":
        return alpha / n_comparisons
    elif method == "sidak":
        return float(-np.expm1(np.log1p(-alpha) / n_comparisons))
    elif method == "holm":
        # Conservative: use Bonferroni alpha for CIs
        return alpha / n_comparisons
    else:
        return alpha


# ---------------------------------------------------------------------------
# margins_table — adapter that wraps a margins DataFrame so it pipes
# straight into sp.regtable for publication-quality marginal-effects
# tables. Mirrors the R workflow ``modelsummary(avg_slopes(model))`` and
# closes the "estimator → marginal-effects table" gap that previously
# required users to hand-build add_rows.
# ---------------------------------------------------------------------------


class _MarginsResult(ResultProtocolMixin):
    """Duck-typed result wrapping a ``margins`` DataFrame.

    Exposes the attributes ``_extract_model_data`` (in ``output/estimates``)
    looks for: ``params`` / ``std_errors`` / ``tvalues`` / ``pvalues`` /
    ``conf_int_lower`` / ``conf_int_upper`` / ``diagnostics`` /
    ``data_info`` / ``model_info``. Behaves like an ``EconometricResults``
    for the purposes of ``regtable``.
    """

    def __init__(
        self,
        margins_df: pd.DataFrame,
        *,
        n_obs: Optional[int] = None,
        method: str = "ame",
    ) -> None:
        if "variable" not in margins_df.columns:
            raise ValueError(
                "margins_table requires a DataFrame with a 'variable' column "
                "(produced by sp.margins). Got columns: "
                f"{list(margins_df.columns)}"
            )
        idx = margins_df["variable"].astype(str).tolist()
        if "outcome" in margins_df.columns:
            # after mlogit / ologit each variable has one row per outcome:
            # label both, or the table would merge rows of one name
            idx = [f"{v}:{o}" for v, o in zip(idx, margins_df["outcome"].astype(str))]
        # ``dy/dx`` may be NaN for binary/categorical rows that report a
        # discrete change instead — the helper below is defensive.
        col_dydx = _estimate_column(margins_df, "diff")
        col_p = "pvalue_adj" if "pvalue_adj" in margins_df.columns else "pvalue"
        self.params = pd.Series(margins_df[col_dydx].astype(float).values, index=idx)
        self.std_errors = pd.Series(margins_df["se"].astype(float).values, index=idx)
        # margins reports z-stat (z under normal); we name it tvalues so
        # the rest of regtable's machinery treats it as a t-style ratio
        # without special-casing.
        z_col = "z" if "z" in margins_df.columns else "t"
        if z_col in margins_df.columns:
            self.tvalues = pd.Series(margins_df[z_col].astype(float).values, index=idx)
        else:
            self.tvalues = pd.Series(np.nan, index=idx)
        self.pvalues = pd.Series(margins_df[col_p].astype(float).values, index=idx)
        if "ci_lower" in margins_df.columns:
            self.conf_int_lower = pd.Series(
                margins_df["ci_lower"].astype(float).values, index=idx
            )
            self.conf_int_upper = pd.Series(
                margins_df["ci_upper"].astype(float).values, index=idx
            )
        else:
            self.conf_int_lower = pd.Series(np.nan, index=idx)
            self.conf_int_upper = pd.Series(np.nan, index=idx)
        # Minimal diagnostics so ``stats=["N"]`` still works.
        self.diagnostics = {"N": n_obs} if n_obs is not None else {}
        self.data_info = {"nobs": n_obs} if n_obs is not None else {}
        # Tag so users can introspect (and we leave a breadcrumb in the
        # rendered table footer via ``method`` later if desired).
        self.model_info = {"model_type": f"Marginal effects ({method})"}
        # df_resid omitted — margins inference is z-based, regtable falls
        # back to standard normal which is correct here.

    def __repr__(self) -> str:
        n = len(self.params)
        return f"<MarginsResult: {n} marginal effect{'s' if n != 1 else ''}>"


def event_study_table(
    result: Any,
    *,
    regex: Optional[str] = None,
    label_fmt: str = "t={t}",
    include_reference: bool = False,
) -> _MarginsResult:
    """Adapter that turns an event-study fit into a regtable input.

    Two extraction paths:

    1. **CausalResult fast path** — when ``result.model_info`` carries an
       ``"event_study"`` DataFrame (the canonical shape produced by
       :func:`sp.event_study`), read its ``relative_time`` /
       ``estimate`` / ``se`` / ``ci_lower`` / ``ci_upper`` / ``pvalue``
       columns directly. Reference period (``estimate==0`` and
       ``se==0``) is dropped by default (set ``include_reference=True``
       to keep it visible).

    2. **Regex path** — when ``regex`` is provided, scan
       ``result.params.index`` for coefficients matching the pattern
       and use the first capture group as the relative time.

    Rows are sorted by relative time (so the rendered table reads
    ``t=-3, t=-2, …, t=+3`` regardless of the underlying coefficient
    name encoding).

    Parameters
    ----------
    result : CausalResult or EconometricResults
        Fitted model. The CausalResult fast path is used automatically
        when ``model_info['event_study']`` is present.
    regex : str, optional
        Pattern with one capture group that matches the relative time
        in coefficient names. Required when the CausalResult fast path
        is not applicable. Examples: ``r"^tau_(-?\\d+)$"``,
        ``r"^lag(\\d+)$"``, ``r"::(-?\\d+)$"``.
    label_fmt : str, default ``"t={t}"``
        Format string for the row label of each event-time bin. The
        ``{t}`` placeholder receives the integer relative time.
    include_reference : bool, default False
        Whether to render the reference period row (typically
        ``t=-1``) where the estimate is identically zero.

    Returns
    -------
    _MarginsResult
        Duck-typed result accepted directly by :func:`sp.regtable`.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(7)
    >>> rows = []
    >>> for u in range(60):
    ...     tt = rng.choice([3, 4, 5, 100])  # 100 marks never-treated
    ...     for t in range(8):
    ...         post = 1.0 if (tt < 100 and t >= tt) else 0.0
    ...         y = 0.3 * u / 60 + 0.1 * t + 1.5 * post + rng.normal(scale=0.5)
    ...         rows.append({"unit": u, "time": t, "treat_time": tt, "y": y})
    >>> panel = pd.DataFrame(rows)
    >>> r = sp.event_study(panel, y="y", treat_time="treat_time",
    ...                    time="time", unit="unit", window=(-3, 3))
    >>> tbl = sp.event_study_table(r)
    >>> _ = sp.regtable(tbl, title="Event study", output="text")
    """
    mi = getattr(result, "model_info", {}) or {}
    es_df = mi.get("event_study") if isinstance(mi, dict) else None
    if not (isinstance(es_df, pd.DataFrame) and "relative_time" in es_df.columns):
        # The same resolution the event-study inference uses: a Gardner
        # 'D_k+h' dict, or aggte(type='dynamic')'s ``detail`` frame.
        from ..did.es_inference import _es_frame

        es_df = _es_frame(result) if regex is None else None
    rows: List[Tuple[int, float, float, float, float, float]] = []

    if isinstance(es_df, pd.DataFrame) and "relative_time" in es_df.columns:
        # Estimators name the point estimate ``estimate`` (sp.event_study)
        # or ``att`` (Sun-Abraham, stacked, BJS, CS). Reading only
        # ``estimate`` returned NaN for every ``att`` table through 1.32.
        est_col = next(
            (c for c in ("estimate", "att", "dy/dx") if c in es_df.columns), None
        )
        if est_col is None:
            raise MethodIncompatibility(
                "event_study_table: the event-study table has no estimate "
                f"column (looked for estimate / att / dy/dx in {list(es_df.columns)})."
            )
        for _, row in es_df.iterrows():
            t = int(row["relative_time"])
            est = float(row[est_col])
            se = float(row.get("se", np.nan))
            lo = float(row.get("ci_lower", np.nan))
            hi = float(row.get("ci_upper", np.nan))
            pv = float(row.get("pvalue", np.nan))
            if not include_reference and abs(est) < 1e-15 and abs(se) < 1e-15:
                continue
            rows.append((t, est, se, lo, hi, pv))
    elif regex is not None:
        params = getattr(result, "params", None)
        if params is None:
            raise ValueError(
                "event_study_table: result has no .params; cannot use "
                "regex extraction path."
            )
        std_errors = getattr(result, "std_errors", pd.Series())
        pvalues = getattr(result, "pvalues", pd.Series())
        ci_lo = getattr(result, "conf_int_lower", pd.Series())
        ci_hi = getattr(result, "conf_int_upper", pd.Series())
        rx = re.compile(regex)
        for name in params.index:
            m = rx.search(str(name))
            if not m:
                continue
            try:
                t = int(m.group(1))
            except (IndexError, ValueError):
                continue
            est = float(params.get(name, np.nan))
            se = (
                float(std_errors.get(name, np.nan))
                if name in std_errors.index
                else np.nan
            )
            pv = float(pvalues.get(name, np.nan)) if name in pvalues.index else np.nan
            lo = float(ci_lo.get(name, np.nan)) if name in ci_lo.index else np.nan
            hi = float(ci_hi.get(name, np.nan)) if name in ci_hi.index else np.nan
            rows.append((t, est, se, lo, hi, pv))
    else:
        raise ValueError(
            "event_study_table: result has no model_info['event_study'] "
            "DataFrame and no `regex` was provided. Pass regex=... to "
            "extract event-time coefficients from result.params.index."
        )

    if not rows:
        raise ValueError(
            "event_study_table: no event-time rows extracted. Check "
            "the regex pattern or include_reference=True."
        )
    if all(not np.isfinite(r[1]) for r in rows):
        raise MethodIncompatibility(
            "event_study_table: every extracted estimate is NaN; the table "
            "does not carry the point estimates."
        )

    rows.sort(key=lambda r: r[0])
    labels = [label_fmt.format(t=t) for t, *_ in rows]
    df = pd.DataFrame(
        {
            "variable": labels,
            "dy/dx": [r[1] for r in rows],
            "se": [r[2] for r in rows],
            "ci_lower": [r[3] for r in rows],
            "ci_upper": [r[4] for r in rows],
            "pvalue": [r[5] for r in rows],
        }
    )
    # Synthesise a z-stat for the ``tvalues`` slot (regtable uses it
    # only when se_type='t', and event studies almost always show
    # estimates with SE — but populate consistently).
    with np.errstate(divide="ignore", invalid="ignore"):
        df["z"] = df["dy/dx"] / df["se"]
    n_obs = None
    diag = getattr(result, "diagnostics", {}) or {}
    dinfo = getattr(result, "data_info", {}) or {}
    if isinstance(diag, dict) and diag.get("N") is not None:
        n_obs = diag.get("N")
    elif isinstance(dinfo, dict) and dinfo.get("nobs") is not None:
        n_obs = dinfo.get("nobs")
    return _MarginsResult(df, n_obs=n_obs, method="event-study")


def margins_table(
    result: Any,
    data: Optional[pd.DataFrame] = None,
    variables: Optional[List[str]] = None,
    at: Optional[Dict[str, Any]] = None,
    method: str = "ame",
    eps: float = 1e-5,
    alpha: float = 0.05,
) -> _MarginsResult:
    """Marginal-effects result that pipes straight into ``sp.regtable``.

    Thin adapter over :func:`margins`: computes the marginal effects
    (same kwargs), then wraps the resulting DataFrame in a
    :class:`_MarginsResult` exposing ``params`` / ``std_errors`` /
    ``tvalues`` / ``pvalues`` / ``conf_int_*`` so that
    ``sp.regtable(margins_table(model))`` produces a publication-quality
    marginal-effects table — closing the "estimator → margins table"
    gap that previously required users to hand-build ``add_rows``.

    Mirrors the R workflow ``modelsummary(avg_slopes(model))``.

    Parameters
    ----------
    result : EconometricResults
        Fitted model — same input ``sp.margins`` accepts.
    data, variables, at, method, eps, alpha
        Forwarded verbatim to :func:`margins`.

    Returns
    -------
    _MarginsResult
        A duck-typed result object usable directly as a positional
        argument to :func:`sp.regtable`.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> n = 300
    >>> x = rng.normal(size=n)
    >>> z = rng.normal(size=n)
    >>> p = 1 / (1 + np.exp(-(0.5 * x - 0.4 * z)))
    >>> df = pd.DataFrame({
    ...     "y": (rng.uniform(size=n) < p).astype(int),
    ...     "x": x,
    ...     "z": z,
    ... })
    >>> m = sp.logit("y ~ x + z", data=df)
    >>> mt = sp.margins_table(m)
    >>> _ = sp.regtable(mt, output="text")
    >>> sp.regtable(mt, output="latex", filename="margins.tex")  # doctest: +SKIP
    """
    df = margins(
        result,
        data=data,
        variables=variables,
        at=at,
        method=method,
        eps=eps,
        alpha=alpha,
    )
    n_obs = None
    diag = getattr(result, "diagnostics", {}) or {}
    dinfo = getattr(result, "data_info", {}) or {}
    if isinstance(diag, dict) and diag.get("N") is not None:
        n_obs = diag.get("N")
    elif isinstance(dinfo, dict) and dinfo.get("nobs") is not None:
        n_obs = dinfo.get("nobs")
    return _MarginsResult(df, n_obs=n_obs, method=method)
