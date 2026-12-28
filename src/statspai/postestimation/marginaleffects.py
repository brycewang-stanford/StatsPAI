"""Predictions, comparisons, slopes and hypotheses in the marginaleffects style.

``sp.predictions`` / ``sp.comparisons`` / ``sp.slopes`` (and their ``avg_``
versions) and ``sp.hypotheses`` follow R ``marginaleffects``'s vocabulary and
conventions, so a user or agent arriving from R gets the numbers they expect:

* unit-level quantities by default, averaged by the ``avg_`` functions,
  optionally ``by=`` groups;
* averages are **unweighted** unless ``wts=`` asks for weights, and inference
  uses the **normal** distribution unless ``df=`` says otherwise --
  marginaleffects' defaults. ``sp.margins`` follows Stata instead (the fit's
  weights, t after ``regress``); the two agree when neither applies;
* a numeric variable whose values are all 0 / 1 (in the estimation data) is
  contrasted 1 - 0, other numeric variables by +1, and a factor's levels
  against its first level.

Everything is built on the machinery ``sp.margins`` uses (``_design.py``:
the design matrix rebuilt from the fitted formula, so interactions and
transformations are differentiated through), and standard errors are delta
method with the full coefficient covariance and an analytic Jacobian.
Each returned table carries the Jacobian of its estimates in
``.attrs['jacobian']``, which is how ``sp.hypotheses`` tests functions of
several rows (``"b1 - b2 = 0"``) with their joint covariance.

R ``marginaleffects`` (GPL-3) is used as a black-box reference only.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from ..exceptions import MethodIncompatibility
from ._comparison_functions import (
    SLOPE_LABELS,
    Comparison,
    contrast_label,
    pair_step,
    parse_comparison,
    slope_step,
)
from ._covariance import AttrArray, coefficient_scale, require_covariance
from ._hypotheses_core import (
    _is_number,
    _joint_wald,
    _restrictions,
    _row_positions,
    _table_jacobian,
    equivalence_columns,
    hypothesis_table,
)
from ._me_model import (
    Step,
    _Averager,
    _changes,
    _check_by,
    _counterfactual_grid,
    _fitted_frame,
    _low_high,
    _Model,
    _resolve_df,
    _resolve_newdata,
    _table,
    _variable_kind,
    _variable_specs,
    _weights,
    _weights_for_grid,
    inference_columns,
)
from ._me_recipe import Recipe

__all__ = [
    "predictions",
    "avg_predictions",
    "comparisons",
    "avg_comparisons",
    "slopes",
    "avg_slopes",
    "hypotheses",
]

# used by fitstat.py, _ldv_margins.py and regression/_ldv_predict.py
_ = _fitted_frame

_STATISTICS = (
    "estimate",
    "std_error",
    "statistic",
    "p_value",
    "conf_low",
    "conf_high",
)
Hypothesis = Union[str, float, Sequence[Any], np.ndarray, pd.DataFrame, None]


# ---------------------------------------------------------------------------
# predictions
# ---------------------------------------------------------------------------


def _ldv_route(
    result: Any,
    type: str,
    fn: str,
    *,
    wts: Any = None,
    df: Any = None,
    vcov: bool = True,
    variables: Any = None,
    comparison: str = "difference",
    cross: bool = False,
) -> Any:
    """The limited-dependent-variable adapter of ``result``, or None.

    mlogit / ologit / oprobit / tobit / heckman / intreg fits, truncated
    count models, and poisson / nbreg with ``type='pr(k)'`` or ``'ir'``
    get their own prediction engine; ``type`` other than ``'response'``
    names the prediction (Stata's ``predict()``).
    """
    from ._ldv_count import count_model
    from ._ldv_margins import ldv_model

    predict = None if type == "response" else type
    model = ldv_model(result) or count_model(result, predict)
    if model is None:
        return None
    extras = {
        "wts": wts is not None,
        "df": df is not None,
        "vcov": vcov is not True,
        "variables": variables is not None and fn.endswith("predictions"),
        "comparison": comparison != "difference",
        "cross": bool(cross),
    }
    used = [k for k, v in extras.items() if v]
    if used:
        raise MethodIncompatibility(
            f"{fn}: {used} are not available after limited-dependent-variable "
            "and truncated count models.",
            recovery_hint="Drop them; by=, newdata=, conf_level= and type= "
            "(the prediction, e.g. 'pr(0)') are available.",
        )
    return model, predict


def _model_for(
    result: Any, newdata: Optional[pd.DataFrame], fn: str, vcov: bool, type: str
) -> _Model:
    """The evaluation context: an index model, or any object that predicts."""
    from ._ml_model import _MLModel, is_predictor

    if is_predictor(result):
        return _MLModel(result, newdata, fn, type)
    return _Model(result, newdata, fn, vcov)


def _post(
    table: pd.DataFrame, hypothesis: Hypothesis, equivalence: Any, fn: str
) -> pd.DataFrame:
    """``hypothesis=`` then ``equivalence=`` on a finished table."""
    if hypothesis is not None:
        conf_level = float(table.attrs.get("conf_level", 0.95))
        table = hypotheses(table, hypothesis, df="model", conf_level=conf_level)
    if equivalence is not None:
        table = equivalence_columns(table, equivalence, fn)
    return table


def _with_recipe(
    table: pd.DataFrame, recipe: Recipe, rows: Optional[pd.DataFrame] = None
) -> pd.DataFrame:
    stats_columns = set(table.columns) & set(_STATISTICS)
    if not recipe.unit_level:
        recipe.ids = table.drop(columns=list(stats_columns))
    recipe.rows = rows
    table.attrs["recipe"] = recipe
    table.attrs["unit_level"] = recipe.unit_level
    return table


def _predictions(
    result: Any,
    newdata: Optional[pd.DataFrame],
    by: Any,
    type: str,
    wts: Any,
    df: Any,
    conf_level: float,
    average: bool,
    fn: str,
    vcov: bool,
    variables: Any,
    hypothesis: Hypothesis = None,
    equivalence: Any = None,
) -> pd.DataFrame:
    def rerun(res: Any, rows: Optional[pd.DataFrame]) -> pd.DataFrame:
        flag = True if routed is not None else False
        return _predictions(
            res, rows, by, type, wts, df, conf_level, average, fn, flag, variables
        )

    unit_level = not (average or by)
    recipe = Recipe(
        "predictions",
        fn,
        result,
        newdata,
        rerun,
        unit_level,
        type=type,
        wts=wts,
        variables=variables,
    )
    routed = _ldv_route(
        result, type, fn, wts=wts, df=df, vcov=vcov, variables=variables
    )
    if routed is not None:
        from ._ldv_marginaleffects import ldv_predictions

        table = ldv_predictions(
            routed[0],
            newdata,
            by=by,
            average=average,
            conf_level=conf_level,
            predict=routed[1],
        )
        return _post(_with_recipe(table, recipe), hypothesis, equivalence, fn)
    model = _model_for(result, newdata, fn, vcov, type)
    n_rows = len(model.frame)
    rows = model.frame
    keys = _counterfactual_grid(model, variables)
    by = _check_by(model, by)
    if by or not average:
        # An explicit by= replaces the default grouping by the manipulated
        # variables (marginaleffects); name them in by= to keep them.
        keys = []
    model.prepare_fe(averaged=not unit_level)
    fe = model.fe_delta is not None
    steps: List[Step] = []
    metas: List[pd.DataFrame] = []
    w = None if unit_level else _weights_for_grid(model, wts, n_rows)
    for outcome in model.outcomes:
        unit = model.predictor(model.frame, type, outcome)
        meta = model.frame
        if outcome is not None:
            meta = meta.copy()
            meta.insert(0, "group", [outcome] * len(meta))
            if unit_level:
                meta.insert(0, "rowid", np.arange(len(meta)))
        if unit_level:
            steps.append(unit)
            metas.append(meta)
            continue
        group = [] if outcome is None else ["group"]
        averager = _Averager(meta, by, w, group + keys, fe)
        steps.append(averager.step(unit))
        metas.append(averager.meta)
    table = _table(
        model,
        steps,
        metas[0] if len(metas) == 1 else pd.concat(metas, ignore_index=True),
        df=_resolve_df(df, result),
        conf_level=conf_level,
        fn=fn,
        recipe=recipe,
    )
    return _post(_with_recipe(table, recipe, rows), hypothesis, equivalence, fn)


def predictions(
    result: Any,
    newdata: Optional[pd.DataFrame] = None,
    *,
    by: Optional[Union[str, Sequence[str]]] = None,
    type: str = "response",
    wts: Any = None,
    df: Any = None,
    conf_level: float = 0.95,
    vcov: bool = True,
    variables: Any = None,
    data: Optional[pd.DataFrame] = None,
    hypothesis: Hypothesis = None,
    equivalence: Optional[Sequence[float]] = None,
) -> pd.DataFrame:
    """Unit-level predictions with delta-method standard errors.

    ``marginaleffects::predictions``: one row per row of ``newdata`` (default:
    the estimation sample), with the data's columns and ``estimate``,
    ``std_error``, ``statistic``, ``p_value``, ``conf_low``, ``conf_high``.
    With ``by=`` the predictions are averaged within groups (what
    :func:`avg_predictions` does).

    Parameters
    ----------
    result : fitted result
        From ``sp.regress``, ``sp.logit``, ``sp.probit``, ``sp.cloglog``,
        ``sp.poisson``, ``sp.nbreg`` or ``sp.glm`` (identity, logit, probit,
        cloglog or log link), or from a mixed model (``sp.mixed``,
        ``sp.melogit``, ``sp.mepoisson``, ``sp.meglm`` ...): see Notes.
        Also any fitted object with ``predict`` or ``predict_proba`` (a
        scikit-learn estimator or pipeline, LightGBM ...): the table then has
        estimates and no standard errors, which :func:`inferences` adds.
    newdata : DataFrame, optional
        Rows to predict for. Default: the estimation sample of the fitted
        data. A machine-learning model does not carry its data: pass it.
        :func:`datagrid` builds frames of chosen or typical values.
    by : str or list of str, optional
        Average within groups of these columns.
    type : {'response', 'link'}, default 'response'
        Prediction scale.
    wts : None, True, str or array, optional
        Weights for averages: None (unweighted, the marginaleffects default),
        True (the fit's weight column), a column name or an array. A row with
        a zero weight has no part in the averages, nor has one with a missing
        weight (with a warning); negative and infinite weights are refused.
    df : None, 'model' or float, optional
        Reference distribution: None is normal (marginaleffects), 'model'
        the fit's own (t after ``regress``), or a number.
    conf_level : float, default 0.95
    vcov : bool, default True
        False returns the estimates alone (no standard errors), as
        marginaleffects' ``vcov = FALSE``. A switch, not a variance type:
        the variance is the fit's own. After a fit
        with absorbed fixed effects (``sp.feols`` / ``fepois`` / ``feglm``
        with ``| fe``) the effects enter at their estimates. An average
        (or ``by=`` average) that depends on them after a Poisson fit
        (``sp.fepois``) has standard errors that count the effects as
        parameters, as Stata's ``margins`` after ``poisson y x i.g``;
        unit-level quantities and other models then need ``vcov=False``
        (marginaleffects refuses all of them on a fixest model).
        Contrasts and slopes of a linear model do not depend on the
        effects and keep their standard errors.
    variables : dict, str or list of str, optional
        Counterfactual predictions. ``{'d': [0, 1]}`` predicts every row
        twice, once with ``d`` set to 0 and once to 1 (marginaleffects'
        ``variables = list(d = c(0, 1))``). A name alone uses every
        observed level of a factor or 0/1 regressor. Several variables
        give every combination. :func:`avg_predictions` then averages
        within each combination, or within ``by=`` when that is given.
    data : DataFrame, optional
        Another name for ``newdata`` (the spelling of ``sp.margins``).
    hypothesis : str, list, number or array, optional
        Return this function of the table's rows instead of the table:
        ``"difference ~ pairwise"``, ``"b2 = b1"`` ... as in
        :func:`hypotheses`.
    equivalence : (float, float), optional
        Bounds of the values that count as equivalent. Adds the two
        one-sided tests and ``p_value_equiv``, see :func:`hypotheses`.

    Returns
    -------
    DataFrame

    Notes
    -----
    After a classifier with two classes the prediction is the probability of
    the second one; with more classes ``group`` names the class of each row.

    After a generalised linear mixed model the prediction is the mean of
    the outcome at **random effects of zero**, ``g^{-1}(x'b + offset)``:
    marginaleffects' ``re.form = NA`` and Stata's ``predict(mu
    fixedonly)``, with the delta-method standard error from the covariance
    of the fixed effects. marginaleffects' default (``re.form = NULL``)
    adds the predicted random effects of each group instead, without their
    uncertainty in the standard error, and Stata's default after
    ``melogit`` averages over the random effects; with a non-linear link
    the three differ. ``result.predict(data)`` gives the predictions that
    include the estimated random effects. After ``sp.melogit(trials=)`` the
    prediction is the success probability of one trial.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> d = pd.DataFrame({"x": rng.normal(size=300), "g": rng.integers(0, 2, 300)})
    >>> d["y"] = (rng.uniform(size=300) < 1 / (1 + np.exp(-d.x))).astype(int)
    >>> fit = sp.logit("y ~ x + g", data=d)
    >>> p = sp.predictions(fit)
    >>> bool(((p.estimate > 0) & (p.estimate < 1)).all())
    True
    """
    return _predictions(
        result,
        _resolve_newdata(newdata, data, "predictions"),
        by,
        type,
        wts,
        df,
        conf_level,
        average=False,
        fn="predictions",
        vcov=vcov,
        variables=variables,
        hypothesis=hypothesis,
        equivalence=equivalence,
    )


def avg_predictions(
    result: Any,
    newdata: Optional[pd.DataFrame] = None,
    *,
    by: Optional[Union[str, Sequence[str]]] = None,
    type: str = "response",
    wts: Any = None,
    df: Any = None,
    conf_level: float = 0.95,
    vcov: bool = True,
    variables: Any = None,
    data: Optional[pd.DataFrame] = None,
    hypothesis: Hypothesis = None,
    equivalence: Optional[Sequence[float]] = None,
) -> pd.DataFrame:
    """Average prediction, overall or by group.

    ``marginaleffects::avg_predictions``.
    Parameters are those of :func:`predictions`. ``newdata=`` (or
    ``data=``) may be any frame with the model's regressors, for instance
    a counterfactual copy ``df.assign(d=1)``. ``variables={'d': [0, 1]}``
    builds those copies and returns one average per value, the
    standardised (g-computation) means.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(1)
    >>> d = pd.DataFrame({"x": rng.normal(size=200), "g": rng.integers(0, 3, 200)})
    >>> d["y"] = 1 + d.x + d.g + rng.normal(size=200)
    >>> fit = sp.regress("y ~ x + C(g)", data=d)
    >>> sp.avg_predictions(fit, by="g").shape[0]
    3
    >>> cf = sp.avg_predictions(fit, variables={"g": [0, 2]})
    >>> list(cf["g"])
    [0, 2]

    Every pair of averages, with standard errors from their joint covariance:

    >>> pairs = sp.avg_predictions(fit, by="g", hypothesis="difference ~ pairwise")
    >>> list(pairs.hypothesis)
    ['(1) - (0)', '(2) - (0)', '(2) - (1)']
    """
    return _predictions(
        result,
        _resolve_newdata(newdata, data, "avg_predictions"),
        by,
        type,
        wts,
        df,
        conf_level,
        average=True,
        fn="avg_predictions",
        vcov=vcov,
        variables=variables,
        hypothesis=hypothesis,
        equivalence=equivalence,
    )


# ---------------------------------------------------------------------------
# comparisons
# ---------------------------------------------------------------------------


def _contrast_sets(
    model: _Model, specs: Dict[str, Any], cross: bool
) -> List[Tuple[Dict[str, str], Dict[str, Tuple[Any, Any]], bool]]:
    """``(labels, {variable: (low, high)}, numeric)`` of every contrast.

    One variable moves at a time, or with ``cross`` all of them together,
    one contrast per combination of their changes.
    """
    out: List[Tuple[Dict[str, str], Dict[str, Tuple[Any, Any]], bool]] = []
    if not cross:
        for var, spec in specs.items():
            numeric = _variable_kind(model, var) == "numeric"
            for label, low, high in _changes(model, var, spec):
                names = {"term": var, "contrast": label}
                out.append((names, {var: (low, high)}, numeric))
        return out
    import itertools

    changes = [_changes(model, var, spec) for var, spec in specs.items()]
    for combo in itertools.product(*changes):
        names = {"term": "cross"}
        names.update({f"contrast_{v}": c[0] for v, c in zip(specs, combo)})
        out.append((names, {v: (c[1], c[2]) for v, c in zip(specs, combo)}, False))
    return out


def _comparisons(
    result: Any,
    variables: Any,
    newdata: Optional[pd.DataFrame],
    by: Any,
    comparison: Union[str, Callable[..., Any]],
    type: str,
    wts: Any,
    df: Any,
    conf_level: float,
    average: bool,
    fn: str,
    vcov: bool = True,
    cross: bool = False,
    hypothesis: Hypothesis = None,
    equivalence: Any = None,
) -> pd.DataFrame:
    def rerun(res: Any, rows: Optional[pd.DataFrame]) -> pd.DataFrame:
        flag = True if routed is not None else False
        return _comparisons(
            res,
            variables,
            rows,
            by,
            comparison,
            type,
            wts,
            df,
            conf_level,
            average,
            fn,
            flag,
            cross,
        )

    averaged = bool(average or by)
    comp = parse_comparison(comparison, fn, averaged, wts not in (None, False))
    # a function of the average predictions has one value per group
    averaged = averaged or comp.averaged
    if cross and variables is None:
        raise MethodIncompatibility(
            f"{fn}: cross=True moves several variables together; say which.",
            recovery_hint="E.g. variables=['treat', 'age'], cross=True.",
        )
    if cross and comp.is_slope:
        raise MethodIncompatibility(
            f"{fn}: comparison={comparison!r} is a slope of one variable and "
            "has no cross-contrast.",
            recovery_hint="Use comparison='difference', 'ratio', 'lift' ... "
            "with cross=True.",
        )
    recipe = Recipe(
        "comparisons", fn, result, newdata, rerun, not averaged, type=type, wts=wts
    )
    routed = _ldv_route(
        result,
        type,
        fn,
        wts=wts,
        df=df,
        vcov=vcov,
        comparison="difference" if comp.base == "difference" else "other",
        cross=cross,
    )
    if routed is not None:
        from ._ldv_marginaleffects import ldv_comparisons

        table = ldv_comparisons(
            routed[0],
            variables,
            newdata,
            by=by,
            average=averaged,
            conf_level=conf_level,
            predict=routed[1],
        )
        return _post(_with_recipe(table, recipe), hypothesis, equivalence, fn)
    model = _model_for(result, newdata, fn, vcov, type)
    if comp.is_slope and not model.has_coefficients:
        raise MethodIncompatibility(
            f"{fn}: a slope needs a prediction that is smooth in the variable; "
            "a machine-learning prediction need not be.",
            recovery_hint="Compare predictions over a change of a chosen size: "
            "variables={'x': 1} or {'x': 'sd'}.",
        )
    model.fe_free = (model.link == "identity" or type == "link") and comp.is_difference
    by = _check_by(model, by)
    specs = _variable_specs(model, variables, fn)
    if cross and len(specs) == 0:
        raise MethodIncompatibility(f"{fn}: variables= is empty.")
    w = _weights(model, wts)
    model.prepare_fe(averaged=averaged)
    fe = model.fe_delta is not None
    if fe and comp.base == "custom":
        raise MethodIncompatibility(
            f"{fn}: the standard error of a custom comparison function does not "
            "count the absorbed fixed effects as parameters.",
            recovery_hint="Use one of the named comparisons, or vcov=False.",
        )
    se_beta = np.sqrt(np.maximum(np.diag(model.V), 0.0)) if model.vcov else None
    steps: List[Step] = []
    metas: List[pd.DataFrame] = []
    for names, changes, numeric in _contrast_sets(model, specs, cross):
        slope = comp.is_slope and numeric
        # a slope name on a factor or 0/1 variable: its contrast is used
        use = comp
        if comp.is_slope and not numeric:
            use = Comparison("difference", comp.averaged)
        shown = {
            k: (
                v
                if k == "term"
                else (SLOPE_LABELS[comp.base] if slope else contrast_label(v, use))
            )
            for k, v in names.items()
        }
        lo, hi = (model.frame, model.frame) if slope else _low_high(model, changes)
        for outcome in model.outcomes:
            meta = model.frame.copy()
            keys = list(shown)
            for column in reversed(keys):
                meta.insert(0, column, shown[column], allow_duplicates=False)
            if outcome is not None:
                keys = ["group"] + keys
                meta.insert(0, "group", [outcome] * len(meta))
                if not averaged:
                    meta.insert(0, "rowid", np.arange(len(meta)))
            averager = _Averager(meta, by, w, keys, fe) if averaged else None
            if slope:
                unit = _unit_slope(model, next(iter(changes)), comp.base, type, 1e-5)
                step = unit if averager is None else averager.step(unit)
            else:
                step = pair_step(
                    use,
                    model.predictor(lo, type, outcome),
                    model.predictor(hi, type, outcome),
                    averager,
                    se_beta,
                    fn,
                )
            steps.append(step)
            metas.append(meta if averager is None else averager.meta)
    table = _table(
        model,
        steps,
        pd.concat(metas, ignore_index=True),
        df=_resolve_df(df, result),
        conf_level=conf_level,
        fn=fn,
        recipe=recipe,
    )
    return _post(_with_recipe(table, recipe, model.frame), hypothesis, equivalence, fn)


def _unit_slope(model: _Model, var: str, base: str, type: str, eps: float) -> Step:
    """Unit-level slope, elasticity or semi-elasticity of ``var``."""
    level = None
    if base in ("eyex", "eydx", "expdydx"):
        level = model.predictor(model.frame, type)
    x = model.frame[var].to_numpy(dtype=float) if base in ("eyex", "dyex") else None
    return slope_step(base, model.slope(model.frame, var, eps, type), level, x)


def comparisons(
    result: Any,
    variables: Any = None,
    newdata: Optional[pd.DataFrame] = None,
    *,
    by: Optional[Union[str, Sequence[str]]] = None,
    comparison: Union[str, Callable[..., Any]] = "difference",
    type: str = "response",
    wts: Any = None,
    df: Any = None,
    conf_level: float = 0.95,
    vcov: bool = True,
    cross: bool = False,
    hypothesis: Hypothesis = None,
    equivalence: Optional[Sequence[float]] = None,
) -> pd.DataFrame:
    """Unit-level contrasts of predictions (``marginaleffects::comparisons``).

    For each variable, predictions at a "high" and a "low" value of it, every
    other column held at the row's own value, contrasted per row:

    * a factor (``C(g)``, strings, categories): each level of the fitted
      model against the first, whichever levels ``newdata`` shows, or as
      given in ``variables=``: ``"reference"`` (the default),
      ``"sequential"`` (each level against the previous one),
      ``"pairwise"``, ``"minmax"`` (last against first), ``"rev"`` before
      any of the first three for the opposite sign, or a pair ``(low,
      high)`` of levels;
    * a numeric 0/1 variable: 1 against 0;
    * another numeric variable: an increase of 1 from the row's value, or as
      given in ``variables=``: a number (that increase), ``"sd"`` /
      ``"2sd"`` (mean +/- sd/2, mean +/- sd), ``"iqr"`` (third against
      first quartile), ``"minmax"`` (maximum against minimum) or a pair
      ``(low, high)`` of fixed values. The named changes are computed from
      the estimation sample, not from ``newdata``.

    A change that is none of these raises ``MethodIncompatibility``. The
    changes are honoured after the limited-dependent-variable models
    (``sp.oprobit``, ``sp.mlogit`` ...) too.

    Parameters
    ----------
    result : fitted result
        As in :func:`predictions`.
    variables : str, list or dict, optional
        Variables to contrast (default: every model variable); a dict maps
        each variable to its change (None: the default one).
    newdata : DataFrame, optional
        Rows to evaluate (default: the estimation sample).
    by : str or list of str, optional
        Average within groups.
    comparison : str or callable, default 'difference'
        What is computed from the predictions ``hi`` and ``lo`` at the two
        values:

        * ``'difference'`` ``hi - lo``, ``'ratio'`` ``hi / lo``,
          ``'lnratio'`` ``log(hi / lo)``, ``'lift'`` ``(hi - lo) / lo`` and
          ``'lnor'``, the log odds ratio ``logit(hi) - logit(lo)`` of
          predicted probabilities, per row;
        * the same names with ``avg`` (``'ratioavg'``, ``'lnoravg'`` ...):
          the function of the average predictions, so ``'lnoravg'`` is the
          log of the marginal odds ratio. When the contrasts are averaged
          (``avg_comparisons`` or ``by=``) the names without ``avg`` mean
          these, as in marginaleffects;
        * ``'dydx'``, ``'eyex'``, ``'eydx'``, ``'dyex'`` the slope of a
          numeric variable, its elasticity and semi-elasticities, and
          ``'expdydx'``, the prediction exponentiated times its slope (each
          with an ``avg`` form);
        * a function ``f(hi, lo)`` of the two arrays of predictions that
          returns one number per row, or one number when averaged:
          ``lambda hi, lo: hi.mean() / lo.mean()``. Its standard error uses
          numerical derivatives.

        The names ending in ``avgwts`` are accepted with ``wts=``.
    type, wts, df, conf_level, vcov
        As in :func:`predictions`.
    cross : bool, default False
        True changes all the ``variables`` at once and returns one contrast
        per combination of their changes, labelled in one ``contrast_<name>``
        column per variable. ``variables`` must then name them. The default
        moves one variable at a time.
    hypothesis, equivalence
        As in :func:`predictions`: a comparison of the rows of the table,
        and tests against an interval of equivalent values.

    Returns
    -------
    DataFrame
        ``term``, ``contrast``, the data's columns (unit level) or the
        ``by`` columns, and the estimate columns.

    Notes
    -----
    Two contrasts of one factor keep one row each under ``'lift'``. R
    marginaleffects 0.32 gives both the label ``liftavg`` and returns the
    average of the two.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(2)
    >>> d = pd.DataFrame({"x": rng.normal(size=300), "d": rng.integers(0, 2, 300)})
    >>> d["y"] = 1 + 2 * d.d + d.x + rng.normal(size=300)
    >>> fit = sp.regress("y ~ d + x", data=d)
    >>> sp.comparisons(fit, "d").shape[0] == len(d)
    True
    """
    return _comparisons(
        result,
        variables,
        newdata,
        by,
        comparison,
        type,
        wts,
        df,
        conf_level,
        average=False,
        fn="comparisons",
        vcov=vcov,
        cross=cross,
        hypothesis=hypothesis,
        equivalence=equivalence,
    )


def avg_comparisons(
    result: Any,
    variables: Any = None,
    newdata: Optional[pd.DataFrame] = None,
    *,
    by: Optional[Union[str, Sequence[str]]] = None,
    comparison: Union[str, Callable[..., Any]] = "difference",
    type: str = "response",
    wts: Any = None,
    df: Any = None,
    conf_level: float = 0.95,
    vcov: bool = True,
    cross: bool = False,
    hypothesis: Hypothesis = None,
    equivalence: Optional[Sequence[float]] = None,
) -> pd.DataFrame:
    """Average contrasts (``marginaleffects::avg_comparisons``).

    The average over rows of the unit-level contrasts of :func:`comparisons`
    (``comparison='ratioavg'`` gives the ratio of average predictions
    instead). For a binary treatment on the response scale this is the
    average treatment effect implied by the model (the g-formula).

    Parameters are those of :func:`comparisons`.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(3)
    >>> d = pd.DataFrame({"x": rng.normal(size=400), "d": rng.integers(0, 2, 400)})
    >>> d["y"] = (rng.uniform(size=400) < 1 / (1 + np.exp(-(d.x + d.d)))).astype(int)
    >>> fit = sp.logit("y ~ d + x", data=d)
    >>> ate = sp.avg_comparisons(fit, "d")
    >>> bool(0 < ate.estimate.iloc[0] < 1)
    True

    Both variables changed at once, and a test of practical equivalence:

    >>> both = sp.avg_comparisons(fit, ["d", "x"], cross=True)
    >>> list(both[["contrast_d", "contrast_x"]].iloc[0])
    ['1 - 0', '+1']
    >>> tost = sp.avg_comparisons(fit, "d", equivalence=(-0.05, 0.05))
    >>> bool(tost.p_value_equiv.iloc[0] > 0.05)
    True
    """
    return _comparisons(
        result,
        variables,
        newdata,
        by,
        comparison,
        type,
        wts,
        df,
        conf_level,
        average=True,
        fn="avg_comparisons",
        vcov=vcov,
        cross=cross,
        hypothesis=hypothesis,
        equivalence=equivalence,
    )


# ---------------------------------------------------------------------------
# slopes
# ---------------------------------------------------------------------------

_SLOPES = ("dydx", "eyex", "eydx", "dyex")


def _slopes(
    result: Any,
    variables: Any,
    newdata: Optional[pd.DataFrame],
    by: Any,
    slope: str,
    type: str,
    wts: Any,
    df: Any,
    conf_level: float,
    eps: float,
    average: bool,
    fn: str,
    vcov: bool = True,
    hypothesis: Hypothesis = None,
    equivalence: Any = None,
) -> pd.DataFrame:
    if slope not in _SLOPES:
        raise MethodIncompatibility(f"{fn}: slope must be one of {list(_SLOPES)}.")

    def rerun(res: Any, rows: Optional[pd.DataFrame]) -> pd.DataFrame:
        return _slopes(
            res,
            variables,
            rows,
            by,
            slope,
            type,
            wts,
            df,
            conf_level,
            eps,
            average,
            fn,
            False,
        )

    from ._ml_model import is_predictor

    if is_predictor(result):
        raise MethodIncompatibility(
            f"{fn}: a slope needs a prediction that is smooth in the variable; "
            "a machine-learning prediction need not be (a tree is a step "
            "function, whose slope is zero).",
            recovery_hint="Compare predictions over a change of a chosen size: "
            "sp.avg_comparisons(model, {'x': 1}, newdata=data).",
        )
    averaged = bool(average or by)
    recipe = Recipe(
        "slopes", fn, result, newdata, rerun, not averaged, type=type, wts=wts
    )
    model = _Model(result, newdata, fn, vcov)
    model.fe_free = (model.link == "identity" or type == "link") and slope == "dydx"
    by = _check_by(model, by)
    specs = _variable_specs(model, variables, fn)
    changes = {v: c for v, c in specs.items() if c is not None}
    if changes:
        raise MethodIncompatibility(
            f"{fn}: variables= takes names only; a slope has no change size "
            f"to set (got {changes!r}).",
            recovery_hint="Use sp.avg_comparisons / sp.comparisons for the "
            "effect of a change of a given size.",
            diagnostics={"changes": {str(k): repr(v) for k, v in changes.items()}},
        )
    w = _weights(model, wts)
    model.prepare_fe(averaged=averaged)
    fe = model.fe_delta is not None
    difference = Comparison("difference", averaged)
    steps: List[Step] = []
    metas: List[pd.DataFrame] = []

    def add(var: str, label: str, unit: Step) -> None:
        meta = model.frame.copy()
        meta.insert(0, "contrast", label)
        meta.insert(0, "term", var)
        if averaged:
            averager = _Averager(meta, by, w, ["term", "contrast"], fe)
            steps.append(averager.step(unit))
            metas.append(averager.meta)
        else:
            steps.append(unit)
            metas.append(meta)

    for var in specs:
        if _variable_kind(model, var) == "numeric":
            add(var, SLOPE_LABELS[slope], _unit_slope(model, var, slope, type, eps))
            continue
        # Factors and 0/1 variables are reported as contrasts, as
        # marginaleffects does.
        for label, low, high in _changes(model, var, None):
            lo, hi = _low_high(model, {var: (low, high)})
            unit = pair_step(
                difference,
                model.predictor(lo, type),
                model.predictor(hi, type),
                None,
                None,
                fn,
            )
            add(var, label, unit)
    table = _table(
        model,
        steps,
        pd.concat(metas, ignore_index=True),
        df=_resolve_df(df, result),
        conf_level=conf_level,
        fn=fn,
        recipe=recipe,
    )
    return _post(_with_recipe(table, recipe, model.frame), hypothesis, equivalence, fn)


def slopes(
    result: Any,
    variables: Any = None,
    newdata: Optional[pd.DataFrame] = None,
    *,
    by: Optional[Union[str, Sequence[str]]] = None,
    slope: str = "dydx",
    type: str = "response",
    wts: Any = None,
    df: Any = None,
    conf_level: float = 0.95,
    eps: float = 1e-5,
    vcov: bool = True,
    hypothesis: Hypothesis = None,
    equivalence: Optional[Sequence[float]] = None,
) -> pd.DataFrame:
    """Unit-level partial derivatives (``marginaleffects::slopes``).

    ``dY/dX`` of the prediction with respect to each numeric variable,
    differentiating through interactions and formula transformations;
    ``slope='eyex'`` / ``'eydx'`` / ``'dyex'`` give elasticities and
    semi-elasticities. Factor and 0/1 variables are reported as contrasts,
    as marginaleffects does.

    Parameters
    ----------
    result, newdata, by, type, wts, df, conf_level, vcov
        As in :func:`comparisons`.
    variables : str or list of str, optional
        Names only: a slope has no change size.
    slope : {'dydx', 'eyex', 'eydx', 'dyex'}, default 'dydx'
    eps : float, default 1e-5
        Relative step of the central difference used on transformed terms.
    hypothesis, equivalence
        As in :func:`predictions`.

    Returns
    -------
    DataFrame

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(4)
    >>> d = pd.DataFrame({"x": rng.normal(size=300)})
    >>> d["y"] = 1 + 2 * d.x + 0.5 * d.x**2 + rng.normal(size=300)
    >>> fit = sp.regress("y ~ x + I(x**2)", data=d)
    >>> s = sp.slopes(fit, "x")
    >>> bool(np.allclose(s.estimate, fit.params.iloc[1] + 2 * fit.params.iloc[2] * d.x))
    True
    """
    return _slopes(
        result,
        variables,
        newdata,
        by,
        slope,
        type,
        wts,
        df,
        conf_level,
        eps,
        average=False,
        fn="slopes",
        vcov=vcov,
        hypothesis=hypothesis,
        equivalence=equivalence,
    )


def avg_slopes(
    result: Any,
    variables: Any = None,
    newdata: Optional[pd.DataFrame] = None,
    *,
    by: Optional[Union[str, Sequence[str]]] = None,
    slope: str = "dydx",
    type: str = "response",
    wts: Any = None,
    df: Any = None,
    conf_level: float = 0.95,
    eps: float = 1e-5,
    vcov: bool = True,
    hypothesis: Hypothesis = None,
    equivalence: Optional[Sequence[float]] = None,
) -> pd.DataFrame:
    """Average partial derivatives (``marginaleffects::avg_slopes``).

    The average marginal effect; with ``wts=True`` and ``df='model'`` it is
    Stata's ``margins, dydx()`` after a weighted fit.

    Parameters are those of :func:`slopes`.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(5)
    >>> d = pd.DataFrame({"x": rng.normal(size=300)})
    >>> d["y"] = (rng.uniform(size=300) < 1 / (1 + np.exp(-d.x))).astype(int)
    >>> fit = sp.logit("y ~ x", data=d)
    >>> ame = sp.avg_slopes(fit, "x")
    >>> bool(0 < ame.estimate.iloc[0] < fit.params["x"])
    True
    """
    return _slopes(
        result,
        variables,
        newdata,
        by,
        slope,
        type,
        wts,
        df,
        conf_level,
        eps,
        average=True,
        fn="avg_slopes",
        vcov=vcov,
        hypothesis=hypothesis,
        equivalence=equivalence,
    )


# ---------------------------------------------------------------------------
# hypotheses
# ---------------------------------------------------------------------------


def hypotheses(
    result: Any,
    hypothesis: Hypothesis = None,
    *,
    df: Any = None,
    conf_level: float = 0.95,
    joint: Union[bool, Sequence[str]] = False,
    joint_test: str = "f",
    equivalence: Optional[Sequence[float]] = None,
) -> pd.DataFrame:
    """Delta-method test of a function of estimates (``marginaleffects::hypotheses``).

    ``result`` is a fitted model (the estimates are its coefficients) or a
    table returned by :func:`predictions`, :func:`comparisons` or
    :func:`slopes` (the estimates are its rows, with their joint covariance
    from the table's Jacobian). ``b1``, ``b2`` ... refer to the estimates by
    position; a model's coefficients can also be named. ``"lhs = rhs"`` tests
    ``lhs - rhs = 0``; an expression without ``=`` is tested against 0.

    Parameters
    ----------
    result : fitted result or marginaleffects-style table
    hypothesis : str, list of str, number or array, optional
        * an equation, ``"b1 - b2 = 0"``, ``"b2 / b3 = 1"``, ``"x1 = 2 *
          x2"``: arithmetic and the functions ``sp.nlcom`` accepts;
        * a list of them: one row each (with ``joint=True``, one joint test
          of all);
        * a formula ``"difference ~ pairwise"`` (or ``"ratio ~ ..."``). The
          right side says which estimates are compared: ``reference`` (each
          with the first), ``sequential`` (with the one before),
          ``pairwise``, ``rev`` before any of these for the opposite
          direction, ``meandev`` (with the mean of all), ``meanotherdev``
          (with the mean of the others), ``trt_vs_ctrl`` (the mean of all
          but the first with the first); ``"~ poly"`` and ``"~ helmert"``
          are contrasts of ordered estimates. ``"difference ~ reference |
          g"`` compares within the groups of the column ``g``. A ratio is
          tested against 1;
        * a number: every estimate is tested against it;
        * an array or DataFrame of weights with one row per estimate: each
          column is one weighted sum.

        May be omitted when ``joint`` names the estimates or with
        ``equivalence``.
    df : None, 'model' or float, optional
        Reference distribution of the one-at-a-time tests (None: normal).
    conf_level : float, default 0.95
    joint : bool or list of str, default False
        Joint Wald test instead of one row per hypothesis.
        ``True`` with ``hypothesis`` tests all of them at once -- linear or
        not, as Stata ``testnl`` does (the restrictions' Jacobian enters
        ``W = g' (G V G')^-1 g``); ``True`` without ``hypothesis`` tests that
        every estimate is 0; a list of coefficient names (or ``b1`` ...)
        tests that those are 0 (``marginaleffects::hypotheses(joint=)``).
    joint_test : {"f", "chisq"}, default "f"
        ``"f"``: ``F = W / q`` on ``(q, df2)`` degrees of freedom, ``df2`` the
        fit's residual degrees of freedom (marginaleffects' convention, also
        after a logit) or ``df`` when given; ``"chisq"``: ``W`` on ``q``.
    equivalence : (float, float), optional
        Bounds ``(low, high)`` of the values that count as equivalent. Adds
        ``statistic_noninf`` ``(estimate - low) / se`` with its upper-tail
        ``p_value_noninf``, ``statistic_nonsup`` ``(estimate - high) / se``
        with its lower-tail ``p_value_nonsup``, and ``p_value_equiv``, the
        larger of the two. Below 0.05, both one-sided tests at 5% say the
        estimate lies inside the bounds, where a large ``p_value`` alone
        only fails to find a difference.

    Returns
    -------
    DataFrame
        One row per hypothesis: ``term`` (the hypothesis), ``estimate``
        (lhs - rhs) and the inference columns. A joint test returns one
        row: ``hypothesis`` (the restrictions joined by ``"; "``),
        ``statistic``, ``p_value``, ``df1`` and (F) ``df2``, ``test``.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(6)
    >>> d = pd.DataFrame({"x1": rng.normal(size=300), "x2": rng.normal(size=300)})
    >>> d["y"] = 1 + d.x1 + d.x2 + rng.normal(size=300)
    >>> fit = sp.regress("y ~ x1 + x2", data=d)
    >>> h = sp.hypotheses(fit, "b2 = b3")
    >>> bool(h.p_value.iloc[0] > 0.01)
    True
    >>> sp.hypotheses(fit, ["x1 = 1", "x2 = 1"]).shape[0]
    2
    >>> j = sp.hypotheses(fit, ["x1 = 1", "x2 = 1"], joint=True)
    >>> list(j.columns[:3])
    ['hypothesis', 'statistic', 'p_value']
    >>> close = sp.hypotheses(fit, "x1 = x2", equivalence=(-0.5, 0.5))
    >>> bool(close.p_value_equiv.iloc[0] < 0.05)
    True

    References
    ----------
    [@arelbundock2024marginaleffects]
    """
    original = result
    names: List[str] = []
    table: Optional[pd.DataFrame] = None
    jac: Optional[np.ndarray] = None
    V: Optional[np.ndarray] = None
    if isinstance(result, pd.DataFrame):
        table = result
        beta = result["estimate"].to_numpy(dtype=float)
        estimates_only = isinstance(result.attrs.get("recipe"), Recipe) and (
            "std_error" not in result.columns
        )
        if not estimates_only:
            jac, V = _table_jacobian(result)
        dfv = _resolve_df(df, None) if df != "model" else result.attrs.get("df", np.inf)
        base = result.attrs.get("recipe")
        rows = _row_positions(result)
    else:
        # an irr=True fit is tested on its coefficients, as Stata does
        result = coefficient_scale(result)
        params = result.params
        beta = params.to_numpy(dtype=float)
        V = require_covariance(result, np.ones((1, beta.size)), "hypotheses")
        jac = np.eye(beta.size)
        names = [str(n) for n in params.index]
        dfv = _resolve_df(df, result)
        base, rows = _coefficient_recipe(original, beta, V), None

    if joint is not False and joint is not None:
        if equivalence is not None:
            raise MethodIncompatibility(
                "hypotheses: equivalence= is a test of one estimate at a time; "
                "it cannot be combined with joint=.",
                recovery_hint="Drop joint=, or drop equivalence=.",
            )
        if jac is None or V is None:
            raise MethodIncompatibility(
                "hypotheses: a joint test needs standard errors, which this "
                "table does not have.",
                recovery_hint="Keep vcov=True in the call that made the table.",
            )
        cov = jac @ V @ jac.T
        return _joint_wald(result, hypothesis, joint, joint_test, df, beta, cov, names)
    if hypothesis is None or _is_number(hypothesis):
        if hypothesis is None and equivalence is None:
            raise MethodIncompatibility(
                "hypotheses: pass a hypothesis (or joint=True / joint=[names]).",
                recovery_hint='E.g. sp.hypotheses(fit, "x1 = 0") or '
                "sp.hypotheses(fit, joint=['x1', 'x2']).",
            )
        null = 0.0 if hypothesis is None else float(hypothesis)  # type: ignore
        out = _against_null(table, beta, jac, V, names, null, dfv, conf_level)
        transform = None
    else:
        out = hypothesis_table(
            hypothesis, beta, jac, V, names, table, float(dfv), conf_level
        )
        plain = None if table is None else table.copy()

        def transform(est: np.ndarray) -> np.ndarray:
            return _restrictions(hypothesis, est, names, plain).value

    if isinstance(base, Recipe):
        if rows is not None:
            kept = list(rows)
            base = base.then(lambda est: est[kept])
        out.attrs["recipe"] = base if transform is None else base.then(transform)
    if equivalence is not None:
        out = equivalence_columns(out, equivalence, "hypotheses")
    return out


def _against_null(
    table: Optional[pd.DataFrame],
    beta: np.ndarray,
    jac: Optional[np.ndarray],
    V: Optional[np.ndarray],
    names: List[str],
    null: float,
    df: float,
    conf_level: float,
) -> pd.DataFrame:
    """The estimates themselves, tested against the number ``null``."""
    if table is None:
        out = pd.DataFrame({"term": names, "estimate": beta})
    else:
        out = table.drop(columns=[c for c in _STATISTICS[1:] if c in table.columns])
        out.attrs = dict(table.attrs)
    out.attrs.update({"jacobian_index": tuple(out.index), "null": null})
    if jac is None or V is None:
        return out
    se = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", jac, V, jac), 0.0))
    for name, column in inference_columns(beta, se, df, conf_level, null).items():
        out[name] = column
    out.attrs.update(
        {
            "function": out.attrs.get("function", "hypotheses"),
            "jacobian": AttrArray(jac),
            "vcov_coefficients": AttrArray(V),
            "df": df,
            "conf_level": conf_level,
        }
    )
    return out


def _coefficient_recipe(result: Any, beta: np.ndarray, V: np.ndarray) -> Recipe:
    """The recipe of a table whose estimates are the coefficients."""
    names = [str(n) for n in result.params.index]

    def rerun(res: Any, rows: Optional[pd.DataFrame]) -> pd.DataFrame:
        params = coefficient_scale(res).params
        return pd.DataFrame(
            {
                "term": [str(n) for n in params.index],
                "estimate": params.to_numpy(dtype=float),
            }
        )

    recipe = Recipe("hypotheses", "hypotheses", result, None, rerun, False)
    recipe.ids = pd.DataFrame({"term": names})
    recipe.steps = [lambda b, grad: (b, None)]
    recipe.beta, recipe.V = beta, V
    return recipe
