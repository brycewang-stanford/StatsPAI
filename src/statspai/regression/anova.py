"""Analysis-of-variance tables for linear models (Stata ``anova``,
R ``anova()`` / ``car::Anova()``).

Each row tests one term of the formula by the increase in the residual sum
of squares when the term is dropped from a comparison model, over the full
model's residual mean square:

* **type I** (sequential, Stata ``anova, sequential``, R ``anova(lm)``):
  the term against the terms before it in the formula;
* **type II** (R ``car::Anova(type = 2)``): the term against every term that
  does not contain it (so a main effect is tested without its interactions);
* **type III** (Stata's default partial sums of squares, R
  ``car::Anova(type = 3)`` with sum-to-zero contrasts): the term against all
  other terms, with every factor coded as sum-to-zero effects, so that a main
  effect is the average over the levels of the factors it interacts with.

The degrees of freedom of a type I or II term are the rank it adds. With empty
cells the type III hypotheses are built directly (:mod:`._anova_type3`), as
Stata does.

``anova(m1, m2, ...)`` compares fitted models instead
(:mod:`._anova_models`).
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .._deferred import stats
from .._input_validation import weight_rule
from ..core._formula_missing import drop_undecided_rows
from ..core._linalg import lstsq as _lstsq
from ..core.utils import r_formula_idioms
from ..exceptions import ColumnNotFound, DataInsufficient, MethodIncompatibility

__all__ = ["anova"]

_C_CALL = re.compile(r"^C\(\s*([^,()]+?)\s*(?:,.*)?\)$")


def _env() -> Dict[str, Any]:
    from ..core.utils import _FORMULA_FUNCTIONS

    return {**_FORMULA_FUNCTIONS, "numpy": np}


def _factor_sets(terms: Sequence[Any]) -> List[frozenset]:
    return [frozenset(f.code for f in t.factors) for t in terms]


def _sum_coded(code: str, data: pd.DataFrame) -> str:
    """The factor's code with sum-to-zero contrasts (type III)."""
    m = _C_CALL.match(code)
    if m is not None:
        return f"C({m.group(1)}, Sum)"
    if code in data.columns and not pd.api.types.is_numeric_dtype(data[code]):
        return f"C({code}, Sum)"
    return code


def _rhs(terms: Sequence[Any], recode: Any) -> str:
    parts = []
    for t in terms:
        if not t.factors:
            continue
        parts.append(":".join(recode(f.code) for f in t.factors))
    has_int = any(not t.factors for t in terms)
    return ("1" if has_int else "0") + "".join(f" + {p}" for p in parts)


def _used_rows(frame: pd.DataFrame, formula: str, env: Any) -> pd.DataFrame:
    """The rows the design keeps, whatever the index of ``frame``."""
    import patsy

    plain = drop_undecided_rows(frame, formula).reset_index(drop=True)
    y_df, _ = patsy.dmatrices(
        formula, plain, eval_env=env, NA_action="drop", return_type="dataframe"
    )
    return plain.loc[y_df.index]


def _rss_rank(X: np.ndarray, y: np.ndarray) -> Tuple[float, int]:
    if X.shape[1] == 0:
        return float(y @ y), 0
    beta, _, rank, sv = _lstsq(X, y, rcond=None)
    tol = sv.max() * max(X.shape) * np.finfo(float).eps if sv.size else 0.0
    rank = int((sv > tol).sum())
    e = y - X @ beta
    return float(e @ e), rank


def _formula_and_data(
    model: Any, data: Optional[pd.DataFrame], weights: Any
) -> Tuple[str, pd.DataFrame, Any]:
    if isinstance(model, str):
        formula = model
    else:
        mi = getattr(model, "model_info", None) or {}
        stored = mi.get("formula")
        mtype = str(mi.get("model_type", "")).lower()
        if not isinstance(stored, str) or (mtype and mtype not in ("ols", "wls")):
            raise MethodIncompatibility(
                "anova: pass a formula or a linear regression fitted with a "
                "formula (sp.regress).",
                recovery_hint="sp.anova('y ~ C(a) * C(b)', data=df).",
            )
        formula = stored
        if weights is None:
            from ..postestimation._design import model_setting

            spec = model_setting(model, "weights")
            if isinstance(spec, str):
                weights = spec
            elif spec is not None:
                raise MethodIncompatibility(
                    "anova: the fit used array weights; pass weights= as a "
                    "column name.",
                )
    if data is None:
        raise MethodIncompatibility(
            "anova needs data= (the frame the model is fitted on).",
        )
    if "~" not in formula:
        raise MethodIncompatibility(
            f"anova: {formula!r} is not a formula 'y ~ terms'.",
        )
    if "|" in formula:
        raise MethodIncompatibility(
            "anova: absorbed fixed effects ('| fe') are not supported; enter "
            "them as C(fe) terms.",
        )
    return r_formula_idioms(formula), data, weights


def _compared_models(
    model: Any, data: Any, typ: Any, weights: Any, more: Sequence[Any]
) -> Optional[List[Any]]:
    """The fitted models of an ``anova(m1, m2, ...)`` call, or None when the
    call is the one-model form. Positional models land in ``data``, ``typ``
    and ``weights``."""
    from ._anova_models import is_fitted_model

    if isinstance(model, (list, tuple)):
        if data is not None or more:
            raise MethodIncompatibility(
                "anova: pass the models as one list or as separate arguments, "
                "not both.",
            )
        return list(model)
    if not is_fitted_model(data):
        if data is not None and not isinstance(data, pd.DataFrame):
            raise MethodIncompatibility(
                f"anova: the second argument is a {type(data).__name__}; it "
                "must be a DataFrame (the table of one model) or another "
                "fitted model (a comparison of nested models).",
                recovery_hint="sp.anova('y ~ C(a)', data=df) or "
                "sp.anova(m_small, m_large).",
            )
        if more or is_fitted_model(typ) or is_fitted_model(weights):
            raise MethodIncompatibility(
                "anova: a DataFrame and fitted models cannot be mixed; to "
                "compare models pass only the models.",
                recovery_hint="sp.anova(m1, m2, m3).",
            )
        return None
    models = [model, data]
    if is_fitted_model(typ):
        models.append(typ)
        if weights is not None:
            models.append(weights)
            models.extend(more)
    elif typ != 3 or weights is not None or more:
        raise MethodIncompatibility(
            "anova: typ= and weights= do not apply to a comparison of fitted "
            "models.",
            recovery_hint="sp.anova(m1, m2, ...) reads everything from the fits.",
        )
    return models


@weight_rule("anova", bad="refuse")
def anova(
    model: Union[str, Any],
    data: Union[pd.DataFrame, Any, None] = None,
    typ: int = 3,
    weights: Optional[str] = None,
    *models: Any,
    test: Optional[str] = None,
) -> pd.DataFrame:
    """
    Analysis-of-variance table of a linear model, or a comparison of models.

    ``sp.anova(formula, data=df)`` tabulates the terms of one linear model.
    ``sp.anova(m1, m2, ...)`` compares fitted nested models, each against
    the one before it, as R's ``anova(m1, m2)``.

    Equivalent to Stata's ``anova y a##b`` (``typ=3``, partial sums of
    squares, the default) and ``anova ..., sequential`` (``typ=1``), and to
    R's ``anova(lm(...))`` (``typ=1``) and ``car::Anova(lm(...), type=2)``
    (``typ=2``) / ``type=3`` with ``contr.sum`` contrasts (``typ=3``).

    Parameters
    ----------
    model : str or result
        A formula such as ``"y ~ C(treat) * C(depstat) + x"`` or a result of
        ``sp.regress`` fitted with a formula.
    data : pd.DataFrame
        The estimation data. Rows with a missing value in a model variable
        (or the weight) are dropped.
    typ : int, default 3
        Type of the sums of squares, 1, 2 or 3 (see Notes).
    weights : str, optional
        Column of analytic weights (Stata ``[aweight]``, R ``lm(weights=)``):
        the table of the weighted least-squares fit. Read from the fit when
        ``model`` is a result fitted with ``weights='<column>'``.
    *models : results
        ``sp.anova(m1, m2, m3, ...)``, or ``sp.anova([m1, m2, ...])``:
        fitted models of the same outcome on the same rows, the smaller one
        usually first. Linear regressions give R's ``anova.lm`` table,
        ``sp.glm`` / ``logit`` / ``probit`` / ``poisson`` fits R's
        ``anova.glm`` table and other maximum-likelihood fits a table of
        likelihood-ratio tests. The regressors are checked to be nested.
    test : {'F', 'chi2'}, optional
        Test of a comparison. Default: ``'F'`` for linear models and for
        GLMs whose dispersion is estimated (gaussian, gamma, inverse
        gaussian), ``'chi2'`` otherwise.

    Returns
    -------
    pd.DataFrame
        For one model, one row per term plus ``Residual``, indexed by the term
        names of the formula, with columns ``sum_sq``, ``df``, ``mean_sq``,
        ``F``, ``pvalue``. ``.attrs`` holds ``typ``, ``n``, ``r2``,
        ``root_mse`` and ``model`` (the model sum of squares, df, F and
        p-value: Stata's "Model" row). For a comparison, one row per model
        (``Model 1``, ...) with ``df_resid``, ``rss`` (``deviance_resid`` for
        GLMs), ``df`` and ``sum_sq`` (``deviance``) relative to the row above,
        the statistic ``F`` or ``chi2`` and ``pvalue``; other likelihood fits
        have ``n_params`` and ``log_likelihood`` in place of the first two.
        ``.attrs`` holds ``scale`` (the dispersion in every denominator),
        ``df_scale``, ``test`` and ``formulas``.

    Notes
    -----
    Type I tests each term against the terms listed before it, so the
    table depends on the order of the formula. The terms are taken as
    written, as in Stata; R moves interactions behind every main effect
    (its ``y ~ a * b + x`` is ``a + b + x + a:b``), so write the formula in
    that order to reproduce ``anova(lm(...))``. Type II tests each term
    against every term that does not contain it (``a`` is tested without
    ``a:b``). Type III tests each term against all other terms with the
    factors coded as sum-to-zero effects (``C(a, Sum)``), whatever contrasts
    the formula names; continuous variables enter as given. When a cell of an
    interaction has no observations, the hypotheses of the type III tests are
    the estimable functions of the term that are orthogonal to those of the
    terms containing it, which is what Stata's ``anova`` and SAS test;
    ``car::Anova(type = 3)`` stops in that case. When a term adds
    nothing to the terms written before it (``2x`` after ``x``, a coarser
    grouping after a finer one), types I and III keep the earlier terms and
    give it ``df = 0``, as Stata's ``anova`` and, for type I, R's; type II
    follows ``car::Anova(type = 2)``, where neither ``x`` nor ``2x`` adds
    anything to the other and both have ``df = 0``. A term that repeats only
    a part of a later one (a coarser grouping before a finer one) has
    ``df = 0`` in types II and III; Stata tests it against an arbitrary
    level of the later factor. The F statistic
    of every row uses the full model's residual mean square. Without
    interactions types II and III coincide and each row equals the joint
    test of the term's coefficients (Stata ``testparm``).

    .. versionchanged:: 1.62.0
        With an empty cell the type III rows of the factors inside the
        interaction had too few degrees of freedom (possibly 0, without a
        test) and a sum of squares that depended on the coding.

    .. versionchanged:: 1.62.0
        Type III gave both of two collinear terms ``df = 0``.

    In a comparison the F statistics of all rows share one denominator, the
    residual mean square (or dispersion) of the model with the fewest
    residual degrees of freedom, as in R. The tests compare sums of squares
    or likelihoods, so they assume what the classical standard errors
    assume; after a robust or clustered fit a warning says so, and
    ``result.test(...)`` gives the robust Wald test. After a weighted fit
    the sums of squares are those of weights averaging one (Stata
    ``[aweight]``), R's ``lm(weights=)`` keeps the raw weights; F and the
    p-value are the same.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> df = pd.DataFrame({"a": rng.integers(1, 4, 120),
    ...                    "b": rng.integers(1, 3, 120)})
    >>> df["y"] = df["a"] + 0.5 * df["b"] + rng.normal(size=120)
    >>> tab = sp.anova("y ~ C(a) * C(b)", data=df)
    >>> tab.index.tolist()
    ['C(a)', 'C(b)', 'C(a):C(b)', 'Residual']
    >>> int(tab.loc["C(a)", "df"])
    2

    Compare two nested regressions:

    >>> small = sp.regress("y ~ C(a)", data=df)
    >>> large = sp.regress("y ~ C(a) * C(b)", data=df)
    >>> sp.anova(small, large).columns.tolist()
    ['df_resid', 'rss', 'df', 'sum_sq', 'F', 'pvalue']
    """
    import patsy

    compared = _compared_models(model, data, typ, weights, models)
    if compared is not None:
        from ._anova_models import anova_models

        return anova_models(compared, test=test)
    if test is not None:
        raise MethodIncompatibility(
            "anova: test= applies to a comparison of fitted models; the table "
            "of one model has F tests.",
        )

    if typ not in (1, 2, 3):
        raise MethodIncompatibility(f"anova: typ must be 1, 2 or 3; got {typ!r}.")
    formula, data, weights = _formula_and_data(model, data, weights)
    if weights is not None and weights not in data.columns:
        raise ColumnNotFound.from_missing(
            {"weights": weights},
            list(data.columns),
            message=f"anova: weights column {weights!r} is not in data.",
        )
    desc = patsy.ModelDesc.from_formula(formula)
    terms = list(desc.rhs_termlist)
    named = [t for t in terms if t.factors]
    if not named:
        raise MethodIncompatibility("anova: the formula has no terms to test.")
    env = patsy.EvalEnvironment([_env()])
    frame = data
    if weights is not None:
        frame = data.loc[data[weights].notna()]
    frame = drop_undecided_rows(frame, formula)
    recode = (lambda c: _sum_coded(c, frame)) if typ == 3 else (lambda c: c)
    lhs = " + ".join(t.name() for t in desc.lhs_termlist)
    fit_formula = f"{lhs} ~ {_rhs(terms, recode)}"
    try:
        y_df, X_df = patsy.dmatrices(
            fit_formula, frame, eval_env=env, NA_action="drop", return_type="dataframe"
        )
    except patsy.PatsyError as exc:
        raise MethodIncompatibility(
            f"anova: the formula {formula!r} cannot be built on data: {exc}",
        ) from exc
    if y_df.shape[1] != 1:
        raise MethodIncompatibility("anova: the outcome must be one column.")
    y = y_df.iloc[:, 0].to_numpy(dtype=float)
    X = X_df.to_numpy(dtype=float)
    if weights is not None:
        w = frame.loc[y_df.index, weights].to_numpy(dtype=float)
        if np.any(w < 0):
            raise MethodIncompatibility("anova: weights must be non-negative.")
        sw = np.sqrt(w / w.mean())
        y, X = y * sw, X * sw[:, None]
    info = X_df.design_info
    slices = [info.slice(t) for t in info.terms]
    built_terms = list(info.terms)
    fsets = _factor_sets(built_terms)
    has_int = any(not t.factors for t in built_terms)
    # patsy builds the design with terms sorted by degree; rows follow the
    # formula (Stata's order, which also defines the type I sequence)
    coded = list(patsy.ModelDesc.from_formula(fit_formula).rhs_termlist)
    position = {t: k for k, t in enumerate(coded)}
    if len(built_terms) != len(terms) or any(t not in position for t in built_terms):
        raise MethodIncompatibility(
            "anova: the formula's terms could not be matched after coding.",
        )
    names = [terms[position[t]].name() for t in built_terms]

    def cols(idx: Sequence[int]) -> np.ndarray:
        keep = np.zeros(X.shape[1], dtype=bool)
        for i in idx:
            keep[slices[i]] = True
        sub: np.ndarray = X[:, keep]
        return sub

    n = X.shape[0]
    rss_full, rank_full = _rss_rank(X, y)
    df_res = n - rank_full
    if df_res <= 0:
        raise DataInsufficient(
            f"anova: no residual degrees of freedom ({n} rows, rank {rank_full}).",
        )
    mse = rss_full / df_res
    term_idx = sorted(
        (i for i, t in enumerate(built_terms) if t.factors),
        key=lambda i: position[built_terms[i]],
    )
    int_idx = [i for i, t in enumerate(built_terms) if not t.factors]
    type3: Dict[int, Tuple[float, int]] = {}
    present = list(range(len(built_terms)))
    if typ == 3 and rank_full < X.shape[1]:
        # a term that adds nothing to the terms before it is left out, so that
        # these keep their tests; a margin of an earlier interaction stays
        # (Stata's anova does both)
        before, rank_before = list(int_idx), _rss_rank(cols(int_idx), y)[1]
        for i in term_idx:
            rank_with = _rss_rank(cols(before + [i]), y)[1]
            margin = any(fsets[i] < fsets[j] for j in before)
            if rank_with > rank_before or margin:
                before.append(i)
                rank_before = rank_with
        present = sorted(before)
    if typ == 3 and rank_full < cols(present).shape[1]:
        from ._anova_type3 import full_dummy_blocks, type3_sums

        used = _used_rows(frame, fit_formula, env)
        blocks, cats, nums = full_dummy_blocks(
            [built_terms[i] for i in present], used, env
        )
        if weights is not None:
            blocks = [b * sw[:, None] for b in blocks]
        type3 = dict(zip(present, type3_sums(blocks, cats, nums, y)))
    rows: List[Dict[str, Any]] = []
    for pos, i in enumerate(term_idx):
        if typ == 1:
            base = int_idx + term_idx[:pos]
        elif typ == 2:
            base = int_idx + [j for j in term_idx if j != i and not fsets[i] < fsets[j]]
        else:
            base = [j for j in present if j != i]
        if i in type3:
            ss, df_t = type3[i]
        else:
            rss0, r0 = _rss_rank(cols(base), y)
            rss1, r1 = _rss_rank(cols(base + [i]), y)
            df_t = r1 - r0
            ss = max(rss0 - rss1, 0.0)
        F = (ss / df_t) / mse if df_t > 0 else np.nan
        rows.append(
            {
                "term": names[i],
                "sum_sq": ss,
                "df": float(df_t),
                "mean_sq": ss / df_t if df_t > 0 else np.nan,
                "F": F,
                "pvalue": float(stats.f.sf(F, df_t, df_res)) if df_t > 0 else np.nan,
            }
        )
    rows.append(
        {
            "term": "Residual",
            "sum_sq": rss_full,
            "df": float(df_res),
            "mean_sq": mse,
            "F": np.nan,
            "pvalue": np.nan,
        }
    )
    out = pd.DataFrame(rows).set_index("term")
    out.index.name = None
    # the intercept-only fit (weighted when the table is): the total SS
    tss = _rss_rank(cols(int_idx), y)[0] if has_int else float(y @ y)
    df_model = rank_full - (1 if has_int else 0)
    ss_model = tss - rss_full
    F_model = (ss_model / df_model) / mse if df_model > 0 else np.nan
    out.attrs.update(
        {
            "typ": typ,
            "n": int(n),
            "r2": 1.0 - rss_full / tss if tss > 0 else np.nan,
            "root_mse": float(np.sqrt(mse)),
            "model": {
                "sum_sq": ss_model,
                "df": df_model,
                "F": F_model,
                "pvalue": (
                    float(stats.f.sf(F_model, df_model, df_res))
                    if df_model > 0
                    else np.nan
                ),
            },
            "formula": formula,
            "weights": weights,
        }
    )
    if any(np.isnan(out["F"].iloc[:-1])):
        import warnings

        from ..exceptions import StatsPAIWarning

        warnings.warn(
            StatsPAIWarning(
                "anova: some terms add no rank to the model (collinear or "
                "empty cells); their rows have df = 0 and no test.",
                diagnostics={
                    "terms": [r for r in out.index[:-1] if out.loc[r, "df"] == 0]
                },
            ),
            stacklevel=2,
        )
    return out
