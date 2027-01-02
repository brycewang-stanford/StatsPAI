"""
Multinomial and ordered discrete-choice models.

Implements:
- Multinomial Logit (McFadden, 1974)
- Ordered Logit / Probit (McKelvey & Zavoina, 1975)
- Conditional Logit (McFadden, 1973)

All models estimated via native numpy/scipy MLE with analytic or
BFGS-approximated Hessians, robust and clustered standard errors.

References
----------
McFadden, D. (1974).
"Conditional Logit Analysis of Qualitative Choice Behavior."
*Frontiers in Econometrics*, 105-142.

McKelvey, R.D. & Zavoina, W. (1975).
"A Statistical Model for the Analysis of Ordinal Level Dependent Variables."
*Journal of Mathematical Sociology*, 4(1), 103-120. [@mckelvey1975statistical]

McFadden, D. (1973).
"Conditional Logit Analysis of Qualitative Choice Behavior."
*Frontiers in Econometrics*, 105-142.
"""

import functools
import re
import warnings
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from .._aliases import accepts_aliases
from .._default_change import external_stacklevel
from .._deferred import optimize, stats
from ..core._call_record import records_call
from ..core._diag_keys import DiagnosticsDict
from ..core._linalg import pinv as _pinv
from ..core._reframe import CENTRE_ALL, reframe
from ..core._term_names import attach_constant_synonyms
from ..core._vcov_spec import markout_clusters
from ..core.results import EconometricResults
from ..core.utils import parse_formula, refuse_bar_block, refuse_no_intercept
from ..exceptions import DataInsufficient, MethodIncompatibility
from ._optim_helpers import robust_convergence
from ._ratio_results import RatioResults

LinkFunc = Callable[[np.ndarray], np.ndarray]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _as_float_array(value: Any) -> np.ndarray:
    return np.asarray(value, dtype=float)


def _fit_statistics(
    ll: float, ll_0: float, pseudo_r2: float, df_lr: int, aic: float, bic: float
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """``model_info`` entries and ``diagnostics`` rows shared with sp.logit.

    The same keys as the binary models (``ll`` / ``ll_null`` /
    ``lr_chi2`` and ``'Pseudo R-squared'`` / ``'Log-Lik. (null)'``), so
    code reading a logit fit reads an ordered, multinomial or conditional
    logit fit the same way. The LR statistic is Stata's header
    ``LR chi2(df) = 2 (ll - ll_0)``; with no slope (``df_lr == 0``) its
    p-value is undefined, as Stata's ``Prob > chi2 = .``.
    """
    lr = float(2.0 * (ll - ll_0))
    p_lr = float(stats.chi2.sf(lr, df_lr)) if df_lr > 0 else float("nan")
    info = {
        "ll": float(ll),
        "ll_null": float(ll_0),
        "lr_chi2": lr,
        "lr_df": int(df_lr),
        "lr_pvalue": p_lr,
    }
    diagnostics = _DiagnosticsWithOldKeys(
        {
            "Pseudo R-squared": float(pseudo_r2),
            "Log-Likelihood": float(ll),
            "Log-Lik. (null)": float(ll_0),
            "LR chi2": lr,
            "Prob > chi2": p_lr,
            "AIC": float(aic),
            "BIC": float(bic),
        }
    )
    return info, diagnostics


_OLD_DIAGNOSTIC_KEYS = {
    "McFadden_pseudo_R2": "Pseudo R-squared",
    "Log-Likelihood_0": "Log-Lik. (null)",
}


class _DiagnosticsWithOldKeys(DiagnosticsDict):
    """Diagnostics that still answer the pre-1.48 key names, with a warning.

    ologit / oprobit / mlogit / clogit used ``'McFadden_pseudo_R2'`` and
    ``'Log-Likelihood_0'`` through 1.47; they now use sp.logit's names.
    The old names are read-only aliases (not iterated, so tables do not
    print a row twice) until they are removed in a later minor release.
    """

    def _old(self, key: Any) -> Any:
        new = _OLD_DIAGNOSTIC_KEYS[key]
        warnings.warn(
            f"diagnostics[{key!r}] is deprecated; use diagnostics[{new!r}]",
            DeprecationWarning,
            stacklevel=3,
        )
        return dict.__getitem__(self, new)

    def __missing__(self, key: Any) -> Any:
        if key in _OLD_DIAGNOSTIC_KEYS:
            return self._old(key)
        return super().__missing__(key)

    def get(self, key: Any, default: Any = None) -> Any:
        if not dict.__contains__(self, key) and key in _OLD_DIAGNOSTIC_KEYS:
            return self._old(key)
        return super().get(key, default)


_FACTOR_LHS = re.compile(
    r"^\s*(?:as\.)?(?:factor|ordered|C)\(\s*([^\W\d][\w.]*)\s*\)\s*$"
)


def _bare_outcome(formula: Optional[str]) -> Optional[str]:
    """``factor(y) ~ x`` read as ``y ~ x``.

    R's ``polr`` and ``multinom`` want the outcome wrapped in
    ``factor()``; here the outcome of a categorical model is categorical
    by construction, so the wrapper carries no information. Left in
    place, patsy expanded it into indicator columns and the model saw
    two categories.
    """
    if formula is None or "~" not in formula:
        return formula
    lhs, rhs = formula.split("~", 1)
    match = _FACTOR_LHS.match(lhs)
    if match is None:
        return formula
    return f"{match.group(1)} ~{rhs}"


def _parse_inputs(
    formula: Optional[str],
    data: Optional[pd.DataFrame],
    y: Optional[str],
    x: Optional[List[str]],
) -> Tuple[str, List[str]]:
    """Resolve formula / y+x inputs into variable names."""
    formula = _bare_outcome(formula)
    if formula is not None:
        refuse_bar_block(
            formula,
            "sp.mlogit / sp.ologit / sp.oprobit / sp.clogit",
            "Add C(fe) to the regressors for a few groups; for conditional "
            "logit name the grouping column in group=.",
        )
        parsed = parse_formula(formula)
        y_name = str(parsed["dependent"])
        x_names = [str(name) for name in parsed["exogenous"]]
    else:
        if y is None or x is None:
            raise ValueError("Provide either 'formula' or both 'y' and 'x'.")
        y_name = y
        x_names = list(x)
    return y_name, x_names


def _build_matrices(
    data: Optional[pd.DataFrame],
    y_name: str,
    x_names: List[str],
    add_constant: bool = True,
    extra_cols: Optional[List[str]] = None,
) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame, List[str]]:
    """Return Y (1-d int array), X (n x k float), clean DataFrame."""
    if data is None:
        raise ValueError("'data' must be provided.")
    from ..core.utils import refuse_label_columns

    refuse_label_columns(data, x_names, function="categorical-outcome model")
    cols = [y_name] + x_names
    if extra_cols:
        cols = cols + [c for c in extra_cols if c not in cols]
    df = data[cols].dropna().copy()
    Y = df[y_name].values
    if add_constant:
        X = np.column_stack(
            [np.ones(len(df))] + [df[v].values.astype(float) for v in x_names]
        )
        var_names = ["_cons"] + x_names
    elif x_names:
        X = np.column_stack([df[v].values.astype(float) for v in x_names])
        var_names = list(x_names)
    else:
        # ordered model with no regressors: the cutpoints are the model
        X = np.empty((len(df), 0))
        var_names = []
    return Y, X, df, var_names


def _formula_design(
    formula: Optional[str],
    data: Optional[pd.DataFrame],
    y: Optional[str],
    x: Optional[List[str]],
    add_constant: bool,
    extra_cols: Optional[List[str]] = None,
) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame, List[str], str]:
    """Design of a categorical-outcome model, dependent regressors omitted.

    See :func:`_formula_design_raw` for the parsing. A regressor that is a
    combination of earlier ones (given the constant, which in an ordered
    model is carried by the cutpoints) has no identified coefficient; it is
    omitted with a note, as Stata does, and listed in
    ``df.attrs['omitted']``.
    """
    from ..core._collinear import drop_collinear

    Y, X, df, names, y_name = _formula_design_raw(
        formula, data, y, x, add_constant, extra_cols
    )
    who = "mlogit" if add_constant else "ordered model"
    if add_constant:
        X, names, omitted, _ = drop_collinear(X, names, who, stacklevel=4)
    else:
        full = np.column_stack([np.ones(len(X)), X])
        full, kept, omitted, _ = drop_collinear(
            full, ["_cons"] + list(names), who, stacklevel=4
        )
        X, names = full[:, 1:], [v for v in kept if v != "_cons"]
    df.attrs["omitted"] = omitted
    return Y, X, df, names, y_name


def _formula_design_raw(
    formula: Optional[str],
    data: Optional[pd.DataFrame],
    y: Optional[str],
    x: Optional[List[str]],
    add_constant: bool,
    extra_cols: Optional[List[str]] = None,
) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame, List[str], str]:
    """Y, X, the estimation frame, regressor names and the outcome name.

    Formulas made of bare column names keep the direct path. Anything else
    -- ``C(g)``, ``I(x**2)``, interactions -- is expanded by patsy, so
    ``oprobit("y ~ x + C(g)")`` works as ``oprobit y x i.g`` does (it used to
    fail with ``KeyError: ['C'] not in index``). Ordered models drop the
    intercept (the cutpoints absorb it); the rest call it ``_cons``.
    """
    formula = _bare_outcome(formula)
    y_name, x_names = _parse_inputs(formula, data, y, x)
    from ..core.utils import label_columns

    # a text / category regressor goes through patsy (indicators); the
    # direct path cast it to float
    if formula is None or (
        all(
            isinstance(v, str) and data is not None and v in data.columns
            for v in x_names
        )
        and not label_columns(data, x_names)
    ):
        Y, X, df, names = _build_matrices(
            data, y_name, x_names, add_constant=add_constant, extra_cols=extra_cols
        )
        return Y, X, df, names, y_name
    if data is None:
        raise MethodIncompatibility("'data' must be provided.")
    from ..core.utils import create_design_matrices

    extra = [c for c in (extra_cols or []) if c in data.columns]
    frame = data.dropna(subset=extra) if extra else data
    lhs = formula.split("~", 1)[0].strip()
    build = frame
    if lhs in frame.columns and not pd.api.types.is_numeric_dtype(frame[lhs]):
        # a string- or category-labelled outcome ("1", "2-4", "5+"): patsy
        # would expand it into dummies and keep the first as "the" outcome,
        # leaving two categories. Hand it integer codes; the labels are
        # read back from the column below.
        codes = pd.factorize(frame[lhs], sort=True)[0].astype(float)
        codes[codes < 0] = np.nan
        build = frame.assign(**{lhs: codes})
    y_df, X_df = create_design_matrices(formula, build)
    y_name = lhs if build is not frame else str(y_df.columns[0])
    names = [str(c) for c in X_df.columns]
    X = np.asarray(X_df, dtype=float)
    if "Intercept" in names:
        j = names.index("Intercept")
        X = np.delete(X, j, axis=1)
        names.pop(j)
        if add_constant:
            X = np.column_stack([np.ones(len(X)), X])
            names = ["_cons"] + names
    elif add_constant:
        X = np.column_stack([np.ones(len(X)), X])
        names = ["_cons"] + names
    df = frame.loc[y_df.index].copy()
    # patsy returns the outcome as float; category labels come from the
    # column itself when the left-hand side names one.
    Y = (
        df[y_name].to_numpy()
        if y_name in df.columns
        else np.asarray(y_df.iloc[:, 0].to_numpy())
    )
    # ``y ~ 1`` in an ordered model fits the cutpoints only (Stata
    # ``oprobit y``); X then has no columns.
    return Y, X, df, names, y_name


def _design_for_new_data(
    data: pd.DataFrame, names: Tuple[str, ...], formula: Optional[str]
) -> np.ndarray:
    """Design columns ``names`` rebuilt on new data (constant excluded)."""
    wanted = [n for n in names if n != "_cons"]
    if all(n in data.columns for n in wanted):
        return np.asarray(data[wanted].to_numpy(dtype=float))
    if formula is None:
        missing = [n for n in wanted if n not in data.columns]
        raise MethodIncompatibility(
            f"predict(): columns {missing} are not in the new data.",
            diagnostics={"missing": missing},
        )
    from patsy import dmatrix

    from ..core.utils import (
        _coerce_string_extension_dtypes,
        formula_eval_env,
        r_formula_idioms,
    )

    rhs = r_formula_idioms(formula.split("~", 1)[1].strip())
    built = dmatrix(
        rhs,
        _coerce_string_extension_dtypes(data, rhs),
        eval_env=formula_eval_env(),
        return_type="dataframe",
    )
    cols = {str(c): built[c].to_numpy(dtype=float) for c in built.columns}
    missing = [n for n in wanted if n not in cols]
    if missing:
        raise MethodIncompatibility(
            f"predict(): the new data do not reproduce the model terms "
            f"{missing}; a factor is missing a level the model was fitted "
            "with, or its reference level.",
            recovery_hint=(
                "Predict on rows that include every level of each factor, "
                "or build the dummy columns yourself and fit with x=[...]."
            ),
            diagnostics={"missing": missing},
        )
    return np.column_stack([cols[n] for n in wanted])


def _bound_category_probabilities(
    kind: str,
    coef: np.ndarray,
    cuts: Optional[np.ndarray],
    categories: Tuple[Any, ...],
    names: Tuple[str, ...],
    formula: Optional[str],
    fitted: pd.DataFrame,
    data: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """``result.predict`` of the multinomial and ordered models.

    One column of predicted probabilities per outcome category: the
    estimation sample's when ``data`` is omitted (Stata ``predict``, R
    ``predict(type = "probs")``), otherwise evaluated on ``data``. Kept at
    module level and bound with ``functools.partial`` so results pickle.
    """
    if data is None:
        return fitted.copy()
    X = _design_for_new_data(data, names, formula)
    if kind == "mlogit":
        if "_cons" in names:
            X = np.column_stack([np.ones(len(X)), X])
        P = _softmax(X @ coef.T)
    else:
        cdf = _ordered_logit_cdf if kind == "ologit" else _ordered_probit_cdf
        xb = X @ coef
        cum = np.column_stack(
            [np.zeros(len(X))]
            + [cdf(c - xb) for c in np.asarray(cuts, dtype=float)]
            + [np.ones(len(X))]
        )
        P = np.diff(cum, axis=1)
    return pd.DataFrame(P, columns=list(categories), index=data.index)


def _softmax(Z: np.ndarray) -> np.ndarray:
    """Numerically stable softmax, Z is (n, J)."""
    Z_shift = Z - Z.max(axis=1, keepdims=True)
    exp_Z = np.exp(Z_shift)
    return _as_float_array(exp_Z / exp_Z.sum(axis=1, keepdims=True))


#: SE kinds the multinomial / ordered / conditional logit family implements.
_SE_KINDS = ("nonrobust", "robust", "hc0", "hc1", "cluster")


def _parse_se(robust: Any, cluster: Any, function: str) -> Tuple[str, Any]:
    """Resolve ``robust=`` / ``cluster=`` through the shared Stata grammar."""
    from ..core._vcov_spec import parse_se_request

    req = parse_se_request(robust, cluster, function=function, supported=_SE_KINDS)
    return req.kind, req.cluster


def _se_from_cov(V: np.ndarray) -> np.ndarray:
    """Square roots of the diagonal; NaN with a warning where it is negative.

    There is no floor: a variance has the units of the data, and the one of
    a coefficient on a regressor in the billions is far below 1e-20.
    """
    from ..inference._psd import se_from_vcov

    return se_from_vcov(V, estimator="mlogit / ologit / oprobit / clogit")


def _compute_vcov(
    score_i: np.ndarray,
    H_inv: np.ndarray,
    kind: str,
    cluster_vals: Optional[np.ndarray],
) -> np.ndarray:
    """Covariance matrix for a canonical SE ``kind`` under Stata's ML conventions.

    ``H_inv`` is the inverse observed information. ``vce(robust)`` carries
    N/(N-1) and ``vce(cluster)`` G/(G-1) only (see ``core._vcov.ml_vcov``);
    the cluster factor used to be the regress-family G/(G-1)*(N-1)/(N-K).
    The results keep the matrix (``data_info['var_cov']``) so that joint
    tests and linear combinations work after the fit."""
    from ..core._vcov import ml_vcov
    from ._optim_helpers import require_two_clusters

    if cluster_vals is not None:
        require_two_clusters(cluster_vals, "mlogit / ologit / oprobit / clogit")
    return _as_float_array(ml_vcov(H_inv, score_i, kind=kind, clusters=cluster_vals))


def _is_real_number(value: Any) -> bool:
    import numbers

    return isinstance(value, numbers.Real) and not isinstance(value, (bool, np.bool_))


def _has_numeric_order(col: pd.Series) -> bool:
    """Whether sorting ``col``'s values gives their order as numbers."""
    if isinstance(col.dtype, pd.CategoricalDtype):
        if col.cat.ordered:
            return True
        return bool(pd.api.types.is_numeric_dtype(col.cat.categories.dtype))
    if pd.api.types.is_numeric_dtype(col) or pd.api.types.is_bool_dtype(col):
        return True
    values = col.dropna()
    return bool(len(values)) and all(_is_real_number(v) for v in values.to_numpy())


def require_ordered_outcome(col: pd.Series, *, function: str, name: Any = None) -> None:
    """Refuse an ordinal outcome whose category order is not known.

    Numbers, booleans and an ordered ``pd.Categorical`` carry their order. Text
    labels -- a string / object column, or an unordered ``Categorical``, whose
    categories pandas sorts alphabetically -- do not: ``"high" < "low" <
    "mid"`` silently reversed the sign of every slope (``sp.ologit`` slope
    -0.39 against +1.02 on the same data as an ordered Categorical; the
    2026-11-05 rOpenSci audit). Stata's ``ologit`` refuses a string outcome;
    R's ``MASS::polr`` uses the factor's level order.
    """
    if _has_numeric_order(col):
        return
    labels = col.dropna()
    if isinstance(col.dtype, pd.CategoricalDtype):
        levels = [c for c in col.cat.categories if c in set(labels.unique())]
    else:
        levels = sorted(map(str, pd.unique(labels)))
    label = col.name if name is None else name
    raise MethodIncompatibility(
        f"{function}: the outcome {label!r} holds unordered labels "
        f"{[str(v) for v in levels[:8]]}{' ...' if len(levels) > 8 else ''}, "
        "so the order of its categories is not known; sorting them "
        "alphabetically, as before, gives a meaningless ordinal model.",
        recovery_hint=(
            "Pass pd.Categorical(values, categories=[lowest, ..., highest], "
            "ordered=True), or integer codes in outcome order."
        ),
        diagnostics={
            "dtype": str(col.dtype),
            "levels_alphabetical": [str(v) for v in sorted(map(str, levels))][:20],
        },
    )


def outcome_categories(
    col: pd.Series, *, ordinal: bool = False, function: str = "ordered model"
) -> np.ndarray:
    """Outcome categories in their order: a pandas Categorical's declared
    order (categories present in the data), otherwise sorted values.

    An ordered ``pd.Categorical(["lo", "mid", "hi", "top"], ordered=True)``
    used to be sorted alphabetically (hi < lo < mid < top), which silently
    scrambles an ordinal outcome (2026-10-20 probe). With ``ordinal=True``
    text labels whose order is not declared are refused
    (:func:`require_ordered_outcome`).
    """
    if ordinal:
        require_ordered_outcome(col, function=function)
    if isinstance(col.dtype, pd.CategoricalDtype):
        present = set(col.dropna().unique())
        return np.array([c for c in col.cat.categories if c in present], dtype=object)
    return np.sort(np.unique(np.asarray(col.dropna())))


def _ordered_logit_cdf(z: np.ndarray) -> np.ndarray:
    z_clip = np.clip(z, -500, 500)
    return _as_float_array(1.0 / (1.0 + np.exp(-z_clip)))


def _ordered_logit_pdf(z: np.ndarray) -> np.ndarray:
    p = _ordered_logit_cdf(z)
    return _as_float_array(p * (1.0 - p))


def _ordered_probit_cdf(z: np.ndarray) -> np.ndarray:
    return _as_float_array(stats.norm.cdf(z))


def _ordered_probit_pdf(z: np.ndarray) -> np.ndarray:
    return _as_float_array(stats.norm.pdf(z))


# ====================================================================
# Multinomial Logit
# ====================================================================


def _resolve_mlogit_base(
    base: Any, base_value: Any, categories: np.ndarray, y_raw: Any
) -> int:
    """Position of the base category of ``sp.mlogit``.

    ``base`` is a position (or ``"most_frequent"``), ``base_value`` the
    value of the outcome. Anything that does not name exactly one category
    raises: the base is never replaced by another one.
    """
    J = len(categories)
    shown = ", ".join(repr(c.item() if hasattr(c, "item") else c) for c in categories)
    if base_value is not None:
        if not (isinstance(base, (int, np.integer)) and int(base) == 0) or isinstance(
            base, (bool, np.bool_)
        ):
            raise ValueError(
                "mlogit: give either base= (a position) or base_value= (a "
                f"value of the outcome), not both; got base={base!r} and "
                f"base_value={base_value!r}."
            )
        hits = []
        for j, c in enumerate(categories):
            try:
                same = bool(c == base_value)
            except (TypeError, ValueError):  # incomparable: not equal
                same = False
            if same and isinstance(c, str) == isinstance(base_value, str):
                hits.append(j)
        if len(hits) != 1:
            raise ValueError(
                f"mlogit: base_value={base_value!r} is not a category of the "
                f"outcome; the categories are {shown}."
            )
        return hits[0]
    if isinstance(base, str):
        if base != "most_frequent":
            raise ValueError(
                f"mlogit: base={base!r} is not understood. base= is a "
                "position (0-based) or 'most_frequent'; to name the base "
                "category by its value use base_value=."
            )
        y_arr = np.asarray(y_raw)
        counts = np.array([int(np.sum(y_arr == c)) for c in categories])
        return int(np.argmax(counts))  # first of the largest in a tie
    if isinstance(base, (bool, np.bool_)) or not isinstance(base, (int, np.integer)):
        if isinstance(base, (float, np.floating)) and float(base).is_integer():
            raise ValueError(
                f"mlogit: base={base!r} is not an integer position. base= "
                "indexes the sorted categories; to name the base category "
                f"by its value use base_value={base!r}."
            )
        raise ValueError(
            f"mlogit: base must be an integer position in [0, {J - 1}] or "
            f"'most_frequent', got {base!r}. To name the base category by "
            "its value use base_value=."
        )
    if base < 0 or base >= J:
        raise ValueError(
            f"base must be in [0, {J - 1}], got {base}: base= is the position "
            f"of the base category among {shown}, not its value. To name it "
            f"by value use base_value={base}."
        )
    at = categories[int(base)]
    at = at.item() if hasattr(at, "item") else at
    named = [
        c.item() if hasattr(c, "item") else c
        for c in categories
        if _is_real_number(c) and not isinstance(c, (bool, np.bool_))
    ]
    if int(base) != 0 and int(base) in named and at != int(base):
        # base=1 on an outcome coded 1..J is the category 2, while
        # Stata's baseoutcome(1) is the category 1; a silent mismatch
        # moves every coefficient. The default base=0 stays quiet.
        warnings.warn(
            f"mlogit: base={int(base)} is a position, so the base category "
            f"is {at!r} (the outcome also has a category {int(base)}). For "
            f"Stata's baseoutcome({int(base)}) use base_value={int(base)}.",
            UserWarning,
            stacklevel=external_stacklevel(),
        )
    return int(base)


@records_call("mlogit")
@accepts_aliases(vce="robust")
@markout_clusters
def mlogit(
    formula: Optional[str] = None,
    data: Optional[pd.DataFrame] = None,
    y: Optional[str] = None,
    x: Optional[List[str]] = None,
    base: Union[int, str] = 0,
    robust: str = "nonrobust",
    cluster: Optional[str] = None,
    rrr: bool = False,
    maxiter: int = 100,
    tol: float = 1e-8,
    alpha: float = 0.05,
    base_value: Any = None,
    constraints: Any = None,
) -> EconometricResults:
    """
    Multinomial logit for J > 2 unordered categories via MLE.

    Equivalent to Stata's ``mlogit y x, baseoutcome(v)`` with
    ``base_value=v``, to ``mlogit y x`` with ``base="most_frequent"``, or to
    ``mlogit y x, rrr``.

    Parameters
    ----------
    formula : str, optional
        Formula ``"y ~ x1 + x2"``.
    data : pd.DataFrame
        Data.
    y : str, optional
        Dependent variable (categorical, integer-coded).
    x : list of str, optional
        Regressors.
    base : int or "most_frequent", default 0
        Base / reference category given as a **position**: the index into
        the outcome's categories in their order (sorted distinct values; a
        ``Categorical``'s declared order). ``base=1`` is the *second*
        category, whatever its value: with an outcome coded 1 / 2 / 3 it is
        the category 2, not Stata's ``baseoutcome(1)``. To name the
        category by its value use ``base_value=``. ``base="most_frequent"``
        takes the category with the most observations, which is what
        Stata's ``mlogit`` does when ``baseoutcome()`` is not given (the
        first such category in a tie). A position outside ``0 .. J-1``, a
        non-integer number or any other string raises ``ValueError``; no
        other category is ever substituted. The category used is reported
        by value in ``model_info["base_category"]`` and by position in
        ``model_info["base_position"]``.
    base_value : scalar, optional
        Base / reference category given as the **value** of the outcome,
        as in Stata's ``baseoutcome(#)``: ``base_value=1`` is the category
        whose value is 1. It must equal exactly one category (``1`` matches
        ``1.0``; the string ``"1"`` does not match the number 1), otherwise
        ``ValueError`` lists the categories. Not to be combined with a
        non-default ``base``.
    constraints : str, list of str or tuple, optional
        Linear constraints on the coefficients, within or across equations,
        as Stata's ``mlogit, constraints()``. Strings use the coefficient
        labels of the result and the grammar of :func:`sp.test`:
        ``"[2]x1 = [3]x1"``, ``"[2]x1 = 0"``, ``"[2]x1 + [2]x2 = 1"``. The
        pair ``(R, r)`` imposes ``R b = r`` directly. A coefficient the
        constraints fix has standard error 0. ``iia_test`` is empty for a
        constrained fit.
    robust : str, default "nonrobust"
        ``"robust"`` / ``"HC1"`` for Huber-White sandwich SE.
    cluster : str, optional
        Cluster variable for clustered SE.
    rrr : bool, default False
        Report relative risk ratios ``exp(b)``, as Stata's ``mlogit, rrr``:
        the standard error is ``exp(b) se(b)`` (delta method), ``z``, the
        p-value and the test are those of ``b = 0`` (a ratio of one), and the
        interval is the exponentiated interval of ``b``.
    maxiter : int, default 100
    tol : float, default 1e-8
    alpha : float, default 0.05

    Returns
    -------
    EconometricResults

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> n = 300
    >>> price = rng.normal(0, 1, n)
    >>> income = rng.normal(0, 1, n)
    >>> eta1 = 0.5 * price - 0.3 * income
    >>> eta2 = -0.4 * price + 0.6 * income
    >>> exps = np.column_stack([np.ones(n), np.exp(eta1), np.exp(eta2)])
    >>> P = exps / exps.sum(axis=1, keepdims=True)
    >>> choice = np.array([rng.choice(3, p=P[i]) for i in range(n)])
    >>> df = pd.DataFrame({'choice': choice, 'price': price, 'income': income})
    >>> result = sp.mlogit('choice ~ price + income', data=df, base=0)
    >>> print(result.summary())  # doctest: +SKIP
    >>> rrr = sp.mlogit(data=df, y='choice', x=['price', 'income'], rrr=True)
    >>> coef = sp.mlogit(data=df, y='choice', x=['price', 'income'])
    >>> bool(np.allclose(rrr.pvalues, coef.pvalues))
    True

    Notes
    -----
    Softmax parameterisation: β_j for each category j != base.

    .. math::
        P(Y_i = j | X_i) = \\frac{\\exp(X_i' \\beta_j)}
        {\\sum_{k} \\exp(X_i' \\beta_k)},
        \\quad \\beta_{\\text{base}} = 0.

    McFadden pseudo-R^2 = 1 - LL / LL_0.

    ``result.iia_test`` holds the Hausman-McFadden test of the independence
    of irrelevant alternatives for each outcome left out in turn, the base
    category included (Stata ``hausman``, SPost ``mlogtest, hausman``).
    :func:`sp.mlogtest` has the suest-based and Small-Hsiao versions and the
    tests of regressors and of merging outcomes.

    References
    ----------
    mcfadden1974conditional
    """
    # --- Parse inputs ---
    refuse_no_intercept(formula, "mlogit")
    robust, cluster = _parse_se(robust, cluster, "mlogit")
    extra = [c for c in [cluster] if c]
    Y_raw, X, df, var_names, y_name = _formula_design(
        formula, data, y, x, add_constant=True, extra_cols=extra
    )
    n, k = X.shape

    # a Categorical's declared order sets the base (R multinom's first
    # level); other outcomes are sorted, as before
    categories = outcome_categories(
        df[y_name] if y_name in df.columns else pd.Series(Y_raw)
    )
    J = len(categories)
    if J < 2:
        raise DataInsufficient(
            f"mlogit: the outcome takes {J} value(s) in the estimation "
            "sample; a multinomial model needs at least two categories.",
            recovery_hint="Check the outcome coding and sample restriction.",
            diagnostics={"n_categories": J},
        )
    base = _resolve_mlogit_base(base, base_value, categories, Y_raw)

    cat_map = {c: j for j, c in enumerate(categories)}
    Y_idx = np.array([cat_map[v] for v in Y_raw])

    # One-hot
    Y_oh = np.zeros((n, J))
    Y_oh[np.arange(n), Y_idx] = 1.0

    # Non-base category indices
    non_base = [j for j in range(J) if j != base]
    n_params = (J - 1) * k

    cluster_vals = df[cluster].values if cluster else None

    # Everything up to the standard errors works on regressors of ordinary
    # size and origin (X itself when it is). With total assets in yuan the
    # variance of the coefficient, 1e-24, was reported as a floor of 1e-20.
    # With constraints every column is centred: year = 0.02 in one equation is
    # a predictor of 40 at the start of the search otherwise.
    # Regressors close to collinear are fitted as uncorrelated ones.
    frame = (
        reframe(X, 0, rotate=True)
        if constraints is None
        else reframe(X, 0, CENTRE_ALL, rotate=True)
    )
    X = frame.Z

    # --- Log-likelihood ---
    def _probs(theta: np.ndarray) -> np.ndarray:
        """Return (n, J) probability matrix."""
        V = np.zeros((n, J))
        for idx, j in enumerate(non_base):
            V[:, j] = X @ theta[idx * k : (idx + 1) * k]
        return _softmax(V)

    # --- Optimise: analytic Newton-Raphson ---
    # Closed-form scores and Hessian (``_ml_newton.mlogit_newton``). The
    # BFGS + complex-step Hessian it replaces cost O(p^2) likelihood
    # evaluations: minutes with a few dozen dummies in three equations.
    from ._ml_newton import mlogit_newton
    from ._optim_helpers import inverse_information

    restriction = None
    if constraints is None:
        theta_hat, ll, S_obs, H, n_iter, converged = mlogit_newton(
            X, Y_idx, J, base, maxiter=maxiter, tol=tol
        )
    else:
        from ._ml_engine import (
            linear_restrictions,
            newton_maximise,
            restricted_derivatives,
        )
        from ._ml_newton import mlogit_derivatives

        labels = [f"[{categories[j]}]{v}" for j in non_base for v in var_names]
        restriction = linear_restrictions(constraints, labels, "mlogit")
        b0, N_free = restriction[0], restriction[1]
        if frame.changed:
            # the same constraints on the coefficients of the fit; the null
            # space of the raw ones holds them to 1e-16 in absolute terms,
            # four digits of a slope of 1e-12
            R_fit = restriction[3] @ frame.map(b0.size, J - 1, 0)
            size = np.linalg.norm(R_fit, axis=1)
            again = (R_fit / size[:, None], restriction[4] / size)
            b0, N_free = linear_restrictions(again, labels, "mlogit")[:2]
        fit = newton_maximise(
            restricted_derivatives(
                mlogit_derivatives(X, Y_idx, J, base)[1], b0, N_free
            ),
            np.zeros(N_free.shape[1]),
            maxiter=maxiter,
            tol=tol,
            who="mlogit",
        )
        theta_hat, ll = b0 + N_free @ fit.theta, fit.ll
        S_obs, H, n_iter, converged = fit[2:]
        n_params = N_free.shape[1]
    if not converged:
        warnings.warn(
            f"mlogit: Newton-Raphson did not converge in {maxiter} iterations; "
            "estimates are not an optimum. model_info['converged'] is False.",
            RuntimeWarning,
            stacklevel=3,
        )

    from ._separation import check_separation, multinomial_rows

    top = np.max(np.abs(X), axis=0)
    scale = np.tile(np.where(top > 0, top, 1.0), J - 1)
    if restriction is not None:
        scale = np.maximum(np.max(np.abs(N_free) * scale[:, None], 0), 1e-300)
    separation, separated_terms = check_separation(
        "mlogit",
        [f"[{categories[j]}]{v}" for j in non_base for v in var_names],
        -H,
        scale,
        lambda: (multinomial_rows(X, Y_idx, J, base), None),
        None if restriction is None else N_free,
    )

    # Null model log-likelihood (intercept only => equal probs)
    freq = np.array([np.sum(Y_idx == j) for j in range(J)]) / n
    ll_0 = float(np.sum(Y_oh * np.log(np.maximum(freq[np.newaxis, :], 1e-300))))

    pseudo_r2 = 1.0 - ll / ll_0
    aic = -2 * ll + 2 * n_params
    bic = -2 * ll + np.log(n) * n_params

    # --- Standard errors ---
    H_inv = _as_float_array(inverse_information(H))
    cov_theta = _compute_vcov(S_obs, H_inv, robust, cluster_vals)
    if restriction is not None:
        # the covariance of b0 + N g; a coefficient fixed by a constraint has
        # variance zero
        cov_theta = N_free @ cov_theta @ N_free.T
    P_hat = _probs(theta_hat)
    # what the IIA tests and sp.mlogtest refit and compare: the coefficients
    # on the regressors of the fit, not yet in the units of the data
    theta_fit, cov_raw = theta_hat, cov_theta
    theta_hat, cov_theta = frame.coef(theta_hat, J - 1), frame.vcov(cov_theta, J - 1)
    if restriction is None:
        se = _se_from_cov(cov_theta)
    else:
        se = np.sqrt(np.maximum(np.diag(cov_theta), 0.0))
        se[np.all(np.abs(restriction[1]) < 1e-12, axis=1)] = 0.0

    # --- Build results ---
    param_names: List[str] = []
    coefs: List[float] = []
    ses: List[float] = []
    for idx, j in enumerate(non_base):
        cat_label = categories[j]
        beta_j = theta_hat[idx * k : (idx + 1) * k]
        se_j = se[idx * k : (idx + 1) * k]
        for vi, vn in enumerate(var_names):
            param_names.append(f"[{cat_label}]{vn}")
            coefs.append(float(beta_j[vi]))
            ses.append(float(se_j[vi]))

    coef_arr = np.asarray(coefs, dtype=float)
    se_arr = np.asarray(ses, dtype=float)

    if rrr:
        # Relative risk ratios: exp(beta), delta-method SE
        rrr_vals = np.exp(coef_arr)
        rrr_se = rrr_vals * se_arr
        params_series = pd.Series(rrr_vals, index=param_names)
        se_series = pd.Series(rrr_se, index=param_names)
        # delta method for exp(beta)
        cov_theta = cov_theta * np.outer(rrr_vals, rrr_vals)
    else:
        params_series = pd.Series(coef_arr, index=param_names)
        se_series = pd.Series(se_arr, index=param_names)

    # --- Marginal effects (average) ---
    # dP_j/dx = P_j * (beta_j - sum_k P_k * beta_k)
    me_dict: Dict[Any, Dict[str, float]] = {}
    betas_all = np.zeros((J, k))
    for idx, j in enumerate(non_base):
        betas_all[j] = theta_hat[idx * k : (idx + 1) * k]

    beta_bar = np.einsum("nj,jk->nk", P_hat, betas_all)  # (n, k)
    for idx, j in enumerate(non_base):
        me_j = (P_hat[:, [j]] * (betas_all[j][np.newaxis, :] - beta_bar)).mean(axis=0)
        me_dict[categories[j]] = {
            name: float(value) for name, value in zip(var_names, me_j)
        }
    # base category
    me_base = (P_hat[:, [base]] * (betas_all[base][np.newaxis, :] - beta_bar)).mean(
        axis=0
    )
    me_dict[categories[base]] = {
        name: float(value) for name, value in zip(var_names, me_base)
    }

    # --- IIA test (Hausman-McFadden) ---
    # Every outcome is left out in turn, the base category included (the
    # model is then written against another base); see regression/_mlogit_iia.
    state = {
        "X": X,
        "y": Y_idx,
        "J": J,
        "base": base,
        "categories": list(categories),
        "names": list(var_names),
        "theta": theta_fit,
        "V_oim": H_inv,
        "scores": S_obs,
        "vcov": cov_raw,
        "kind": robust,
        "clusters": cluster_vals,
        "ll": float(ll),
        "maxiter": int(maxiter),
        "tol": float(tol),
        "constrained": restriction is not None,
        "sample_index": df.index,
    }
    iia_tests: Dict[Any, Dict[str, Any]] = {}
    iia_skipped: List[str] = []
    if restriction is None:
        from ._mlogit_iia import hausman_tests

        iia_tests, iia_skipped = hausman_tests(state)

    if iia_skipped:
        warnings.warn(
            f"Multinomial IIA (Hausman-McFadden) test could not be computed "
            f"for category/categories {iia_skipped} (singular or non-PSD "
            f"variance difference). These categories are absent from "
            f"`iia_test`; see model_info['iia_skipped'].",
            RuntimeWarning,
            stacklevel=2,
        )

    model_info = {
        "model_type": "Multinomial Logit",
        "method": "MLE (softmax)",
        "base_category": categories[base],
        "base_position": int(base),
        "n_categories": J,
        "categories": list(categories),
        "log_likelihood": float(ll),
        "log_likelihood_0": float(ll_0),
        "pseudo_r2": float(pseudo_r2),
        "aic": float(aic),
        "bic": float(bic),
        "converged": bool(converged),
        "iterations": int(n_iter),
        "n_iter": int(n_iter),
        "rrr": rrr,
        "robust": robust if cluster is None else f"cluster({cluster})",
        "iia_skipped": iia_skipped,
        "constraints": None if restriction is None else restriction[2],
        "separation": separation,
        "separated_terms": separated_terms,
    }

    data_info = {
        "var_cov": cov_theta,
        "var_names": list(param_names),
        "dependent_var": y_name,
        "n_obs": n,
        "n_params": n_params,
        "df_resid": n - n_params,
        "nobs": n,
        "y": Y_idx,
        # Unweighted per-observation log-likelihood (sp.vuong).
        "llobs": np.log(np.maximum(P_hat[np.arange(n), Y_idx], 1e-300)),
        # Likelihood-based: z / chi2 inference, as Stata's mlogit / ologit.
        "inference": "z",
        # labels of the rows the fit used (e(sample)), in fit order
        "sample_index": df.index,
    }

    df_lr = (J - 1) * (k - 1)
    if restriction is not None:
        # the null model has free constants only; it is nested when the
        # constraints leave them alone and hold at zero slopes
        is_slope = np.array([v != "_cons" for _ in non_base for v in var_names])
        R, r = restriction[3], restriction[4]
        nested = not np.any(R[:, ~is_slope]) and not np.any(r)
        df_lr = n_params - (J - 1) if nested else 0
    fit_info, diagnostics = _fit_statistics(ll, ll_0, pseudo_r2, df_lr, aic, bic)
    model_info.update(fit_info)
    diagnostics["n_obs"] = n

    model_info["alpha"] = alpha
    result = (RatioResults if rrr else EconometricResults)(
        params=params_series,
        std_errors=se_series,
        model_info=model_info,
        data_info=data_info,
        diagnostics=diagnostics,
    )

    # Attach extra attributes
    setattr(
        result,
        "predicted_probs",
        pd.DataFrame(P_hat, columns=categories, index=df.index),
    )
    setattr(
        result,
        "predict",
        functools.partial(
            _bound_category_probabilities,
            "mlogit",
            betas_all,
            None,
            tuple(categories),
            tuple(str(v) for v in var_names),
            formula,
            pd.DataFrame(P_hat, columns=categories, index=df.index),
        ),
    )
    setattr(result, "marginal_effects", me_dict)
    setattr(result, "iia_test", iia_tests)
    setattr(result, "_mlogit_state", state)

    return attach_constant_synonyms(result, "mlogit")


# ====================================================================
# Ordered Logit / Probit
# ====================================================================


def _ordered_model(
    formula: Optional[str] = None,
    data: Optional[pd.DataFrame] = None,
    y: Optional[str] = None,
    x: Optional[List[str]] = None,
    link: str = "logit",
    robust: str = "nonrobust",
    cluster: Optional[str] = None,
    maxiter: int = 100,
    tol: float = 1e-8,
    alpha: float = 0.05,
) -> EconometricResults:
    """
    Internal engine for ordered logit / probit.

    Parameters
    ----------
    link : str
        ``"logit"`` or ``"probit"``.
    """
    robust, cluster = _parse_se(robust, cluster, f"o{link}")
    extra = [c for c in [cluster] if c]
    Y_raw, X_no_const, df, x_names, y_name = _formula_design(
        formula, data, y, x, add_constant=False, extra_cols=extra
    )
    n, k = X_no_const.shape
    var_names = list(x_names)
    # regressors of ordinary size; a shift goes into the cutpoints
    X_raw = X_no_const
    frame = reframe(X_no_const, intercept="absorbed", rotate=True)
    X_no_const = frame.Z

    categories = outcome_categories(
        df[y_name] if y_name in df.columns else pd.Series(Y_raw, name=y_name),
        ordinal=True,
        function=f"o{link}",
    )
    J = len(categories)
    if J < 2:
        raise DataInsufficient(
            f"o{link}: the outcome takes {J} value(s) in the estimation "
            "sample; an ordered model needs at least two categories.",
            recovery_hint="Check the outcome coding and sample restriction.",
            diagnostics={"n_categories": J},
        )

    cat_map = {c: j for j, c in enumerate(categories)}
    Y_idx = np.array([cat_map[v] for v in Y_raw])

    n_cuts = J - 1  # cutpoints kappa_1 < ... < kappa_{J-1}
    n_params = k + n_cuts

    cluster_vals = df[cluster].values if cluster else None

    # CDF
    if link == "logit":
        cdf: LinkFunc = _ordered_logit_cdf
        pdf: LinkFunc = _ordered_logit_pdf
        link_label = "Ordered Logit"
    elif link == "probit":
        cdf = _ordered_probit_cdf
        pdf = _ordered_probit_pdf
        link_label = "Ordered Probit"
    else:
        raise ValueError("link must be 'logit' or 'probit'.")

    def _cum_probs(beta: np.ndarray, kappa: np.ndarray) -> np.ndarray:
        """Return (n, J+1) cumulative probabilities including 0 and 1 boundaries."""
        xb = X_no_const @ beta  # (n,)
        # P(Y <= j) = cdf(kappa_j - xb)
        cum = np.zeros((n, J + 1))
        cum[:, 0] = 0.0
        cum[:, J] = 1.0
        for j in range(n_cuts):
            cum[:, j + 1] = cdf(kappa[j] - xb)
        return _as_float_array(cum)

    def _cat_probs(beta: np.ndarray, kappa: np.ndarray) -> np.ndarray:
        cum = _cum_probs(beta, kappa)
        P = np.diff(cum, axis=1)  # (n, J)
        return _as_float_array(np.maximum(P, 1e-300))

    # --- Initial values ---
    # beta = 0 and the cutpoints of the cutpoint-only model, F^{-1} of the
    # cumulative category shares (every category is observed, so each share
    # is strictly inside (0, 1) and the cutpoints are strictly increasing).
    freq_cum = np.cumsum(np.bincount(Y_idx, minlength=J))[:n_cuts] / n
    if link == "logit":
        kappa_init = np.log(freq_cum / (1.0 - freq_cum))
    else:
        kappa_init = stats.norm.ppf(freq_cum)

    # --- Optimise: analytic Newton-Raphson on (beta, kappa) ---
    # Stata's parameterisation. Scores and the observed information are
    # closed-form (``_ml_newton``); the BFGS + finite-difference fit and
    # complex-step Hessian it replaces took minutes with a few hundred
    # dummies and stopped early on unscaled regressors.
    from ._ml_newton import OrderedLikelihood, fit_ordered
    from ._optim_helpers import inverse_information

    lik = OrderedLikelihood(X_no_const, Y_idx, J, link)
    theta0 = np.concatenate([np.zeros(k), kappa_init])
    theta_hat, ll, S_obs_exact, H_exact, n_iter, converged = fit_ordered(
        lik, theta0, maxiter=maxiter, tol=tol
    )
    beta_hat, kappa_hat = theta_hat[:k], theta_hat[k:]
    if not converged:
        warnings.warn(
            f"o{link}: Newton-Raphson did not converge in {maxiter} "
            "iterations (scaled gradient above tol); estimates are not an "
            "optimum. model_info['converged'] is False.",
            RuntimeWarning,
            stacklevel=3,
        )

    from ._separation import check_separation, ordered_rows

    top = np.max(np.abs(X_no_const), axis=0) if k else np.zeros(0)
    separation, separated_terms = check_separation(
        f"o{link}",
        var_names + [f"/cut{j + 1}" for j in range(n_cuts)],
        -H_exact,
        np.r_[np.where(top > 0, top, 1.0), np.ones(n_cuts)],
        lambda: (ordered_rows(X_no_const, Y_idx, J), None),
    )

    # Null model (cutpoints only) is saturated in the category shares, so
    # its maximum is closed-form: sum_j n_j log(n_j / n).
    counts = np.bincount(Y_idx, minlength=J).astype(float)
    ll_0 = float(np.sum(counts[counts > 0] * np.log(counts[counts > 0] / n)))

    pseudo_r2 = 1.0 - ll / ll_0
    aic = -2 * ll + 2 * n_params
    bic = -2 * ll + np.log(n) * n_params

    # --- Standard errors ---
    # One covariance for (beta, kappa) under the requested vce. Through 1.32
    # the cutpoint SEs came from the model-based block whatever ``robust`` /
    # ``cluster`` said.
    H_inv = _as_float_array(inverse_information(H_exact))
    cov_all = _compute_vcov(S_obs_exact, H_inv, robust, cluster_vals)

    # --- Predicted probabilities ---
    P_hat = _cat_probs(beta_hat, kappa_hat)
    xb = X_no_const @ beta_hat
    kappa_fit = kappa_hat

    # --- Back to the units of the data ---
    theta_hat = frame.coef(theta_hat, cuts=n_cuts)
    cov_all = frame.vcov(cov_all, cuts=n_cuts)
    beta_hat, kappa_hat = theta_hat[:k], theta_hat[k:]
    se_all = _se_from_cov(cov_all)
    se_beta = se_all[:k]
    se_kappa = se_all[k:]

    # --- Marginal effects (average marginal effects) ---
    # For ordered model: dP(Y=j)/dx_m = [f(kappa_{j-1} - xb) - f(kappa_j - xb)] * beta_m
    me_dict: Dict[Any, Dict[str, float]] = {}
    for j in range(J):
        if j > 0:
            f_lower = pdf(kappa_fit[j - 1] - xb)
        else:
            f_lower = np.zeros(n)
        if j < n_cuts:
            f_upper = pdf(kappa_fit[j] - xb)
        else:
            f_upper = np.zeros(n)
        me_j = np.mean(
            (f_lower - f_upper)[:, np.newaxis] * beta_hat[np.newaxis, :], axis=0
        )
        me_dict[categories[j]] = {
            name: float(value) for name, value in zip(var_names, me_j)
        }

    # --- Brant test (parallel regression assumption) ---
    # Compare J-1 binary logits to the constrained ordered model
    # Brant's Wald test (Stata spost13 ``brant``), ologit only: J - 1 binary
    # logits with their correlated covariance (regression/_brant.py).
    from ._brant import BrantTest

    brant_test: Dict[str, Dict[str, Any]] = BrantTest()
    brant_skipped: List[str] = []
    brant_error = None
    brant_slopes = None
    if link == "logit" and n_cuts > 1 and k > 0:
        from ..exceptions import NumericalInstability
        from ._brant import brant_test as _brant

        try:
            brant_test, brant_slopes = _brant(
                X_no_const,
                Y_idx,
                J,
                var_names,
                back=None if frame.turn is None else frame.T,
            )
            brant_slopes = brant_slopes / frame.size
        except NumericalInstability as exc:
            # the fit stands; the diagnostic says why it is missing
            brant_error = f"{type(exc).__name__}: {exc}"
            warnings.warn(
                f"Brant parallel-regression test omitted ({exc}). See "
                "model_info['brant_error'].",
                RuntimeWarning,
                stacklevel=2,
            )
    else:
        brant_skipped = list(var_names)

    # --- Build results ---
    # Params: beta coefficients + cutpoints
    param_names = var_names + [f"/cut{j + 1}" for j in range(n_cuts)]
    all_coefs = np.concatenate([beta_hat, kappa_hat])
    all_se = np.concatenate([se_beta, se_kappa])

    params_series = pd.Series(all_coefs, index=param_names)
    se_series = pd.Series(all_se, index=param_names)

    model_info = {
        "model_type": link_label,
        "method": f"MLE ({link})",
        "n_categories": J,
        "categories": list(categories),
        "cutpoints": dict(
            zip([f"cut{j + 1}" for j in range(n_cuts)], kappa_hat.tolist())
        ),
        "log_likelihood": float(ll),
        "log_likelihood_0": float(ll_0),
        "pseudo_r2": float(pseudo_r2),
        "aic": float(aic),
        "bic": float(bic),
        "converged": bool(converged),
        "iterations": int(n_iter),
        "n_iter": int(n_iter),
        "robust": robust if cluster is None else f"cluster({cluster})",
        "brant_skipped": brant_skipped,
        "brant_error": brant_error,
        # slopes of the binary logits y > j behind the Brant test
        "brant_binary_slopes": brant_slopes,
        "separation": separation,
        "separated_terms": separated_terms,
    }

    data_info = {
        "var_cov": cov_all,
        "var_names": list(param_names),
        "dependent_var": y_name,
        "n_obs": n,
        "n_params": n_params,
        "df_resid": n - n_params,
        "nobs": n,
        "y": Y_idx,
        # Unweighted per-observation log-likelihood (sp.vuong).
        "llobs": np.log(np.maximum(P_hat[np.arange(n), Y_idx], 1e-300)),
        # Likelihood-based: z / chi2 inference, as Stata's mlogit / ologit.
        "inference": "z",
        # labels of the rows the fit used (e(sample)), in fit order
        "sample_index": df.index,
    }

    fit_info, diagnostics = _fit_statistics(ll, ll_0, pseudo_r2, k, aic, bic)
    model_info.update(fit_info)
    diagnostics["n_obs"] = n

    model_info["alpha"] = alpha
    result = EconometricResults(
        params=params_series,
        std_errors=se_series,
        model_info=model_info,
        data_info=data_info,
        diagnostics=diagnostics,
    )

    setattr(
        result,
        "predicted_probs",
        pd.DataFrame(P_hat, columns=categories, index=df.index),
    )
    setattr(
        result,
        "predict",
        functools.partial(
            _bound_category_probabilities,
            f"o{link}",
            np.asarray(beta_hat, dtype=float),
            np.asarray(kappa_hat, dtype=float),
            tuple(categories),
            tuple(str(v) for v in var_names),
            formula,
            pd.DataFrame(P_hat, columns=categories, index=df.index),
        ),
    )
    setattr(result, "marginal_effects", me_dict)
    setattr(result, "brant_test", brant_test)
    setattr(result, "cutpoints", kappa_hat)
    # what sp.ordinal_gof groups and refits
    setattr(
        result,
        "_ordinal_state",
        {
            "X": X_raw,
            "y": Y_idx,
            "J": J,
            "family": "cumulative",
            "link": link,
            "free": [],
            "Z": None,
            "names": list(var_names),
            "ll": float(ll),
            "sample_index": df.index,
        },
    )

    return result


@records_call("ologit")
@accepts_aliases(vce="robust")
@markout_clusters
def ologit(
    formula: Optional[str] = None,
    data: Optional[pd.DataFrame] = None,
    y: Optional[str] = None,
    x: Optional[List[str]] = None,
    robust: str = "nonrobust",
    cluster: Optional[str] = None,
    maxiter: int = 100,
    tol: float = 1e-8,
    alpha: float = 0.05,
) -> EconometricResults:
    """
    Ordered logit (proportional odds) model via MLE.

    Equivalent to Stata's ``ologit y x``.

    Parameters
    ----------
    formula : str, optional
        Formula ``"y ~ x1 + x2"``.
    data : pd.DataFrame
    y : str, optional
        Ordered categorical dependent variable.
    x : list of str, optional
    robust : str, default "nonrobust"
    cluster : str, optional
    maxiter : int, default 100
    tol : float, default 1e-8
    alpha : float, default 0.05

    Returns
    -------
    EconometricResults
        Coefficients (beta) and cutpoints (kappa).
        ``result.predicted_probs`` gives per-category probabilities.
        ``result.marginal_effects`` gives AME per category.
        ``result.brant_test`` gives the Brant parallel-lines test.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(1)
    >>> n = 300
    >>> income = rng.normal(0, 1, n)
    >>> age = rng.normal(0, 1, n)
    >>> latent = 0.8 * income + 0.4 * age + rng.logistic(0, 1, n)
    >>> satisfaction = np.digitize(latent, [-0.5, 0.8])  # ordered {0, 1, 2}
    >>> df = pd.DataFrame({'satisfaction': satisfaction,
    ...                    'income': income, 'age': age})
    >>> result = sp.ologit('satisfaction ~ income + age', data=df)
    >>> print(result.summary())  # doctest: +SKIP
    >>> bool('_omnibus' in result.brant_test)  # parallel-regression test
    True

    Notes
    -----
    .. math::
        P(Y \\le j | X) = \\Lambda(\\kappa_j - X'\\beta)

    where :math:`\\Lambda` is the logistic CDF. The parallel regression
    (proportional odds) assumption requires that :math:`\\beta` is the
    same for each cumulative split.

    References
    ----------
    mckelvey1975statistical
    """
    return _ordered_model(
        formula=formula,
        data=data,
        y=y,
        x=x,
        link="logit",
        robust=robust,
        cluster=cluster,
        maxiter=maxiter,
        tol=tol,
        alpha=alpha,
    )


@records_call("oprobit")
@accepts_aliases(vce="robust")
@markout_clusters
def oprobit(
    formula: Optional[str] = None,
    data: Optional[pd.DataFrame] = None,
    y: Optional[str] = None,
    x: Optional[List[str]] = None,
    robust: str = "nonrobust",
    cluster: Optional[str] = None,
    maxiter: int = 100,
    tol: float = 1e-8,
    alpha: float = 0.05,
) -> EconometricResults:
    """
    Ordered probit model via MLE.

    Equivalent to Stata's ``oprobit y x``.

    Parameters
    ----------
    formula : str, optional
        Formula ``"y ~ x1 + x2"``.
    data : pd.DataFrame
    y : str, optional
        Ordered categorical dependent variable.
    x : list of str, optional
    robust : str, default "nonrobust"
    cluster : str, optional
    maxiter : int, default 100
    tol : float, default 1e-8
    alpha : float, default 0.05

    Returns
    -------
    EconometricResults
        Same structure as :func:`ologit` but with probit link.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(2)
    >>> n = 300
    >>> quality = rng.normal(0, 1, n)
    >>> price = rng.normal(0, 1, n)
    >>> latent = 0.7 * quality - 0.5 * price + rng.normal(0, 1, n)
    >>> rating = np.digitize(latent, [-0.4, 0.6])  # ordered {0, 1, 2}
    >>> df = pd.DataFrame({'rating': rating, 'quality': quality, 'price': price})
    >>> result = sp.oprobit(data=df, y='rating', x=['quality', 'price'])
    >>> print(result.summary())  # doctest: +SKIP
    >>> bool(len(result.marginal_effects) > 0)
    True

    Notes
    -----
    .. math::
        P(Y \\le j | X) = \\Phi(\\kappa_j - X'\\beta)

    where :math:`\\Phi` is the standard normal CDF.

    References
    ----------
    mckelvey1975statistical
    """
    return _ordered_model(
        formula=formula,
        data=data,
        y=y,
        x=x,
        link="probit",
        robust=robust,
        cluster=cluster,
        maxiter=maxiter,
        tol=tol,
        alpha=alpha,
    )


# ====================================================================
# Conditional Logit
# ====================================================================


def _omit_clogit_columns(
    X: np.ndarray, names: List[str], codes: np.ndarray, used: np.ndarray
) -> Tuple[np.ndarray, List[str], List[Dict[str, str]]]:
    """Leave out the regressors the conditional likelihood cannot identify.

    Only variation within the groups that carry information counts: a
    regressor constant within every one of them, or a combination of the
    others there, has no coefficient. The information matrix was inverted
    with ``pinv``, which split the coefficient between the columns and gave
    each a finite, much too small standard error. Stata's ``clogit`` omits
    such a variable with a note.
    """
    from ..core._collinear import independent_columns

    c = pd.factorize(codes[used])[0]
    Xu = X[used]
    size = np.bincount(c)
    means = np.column_stack(
        [np.bincount(c, weights=Xu[:, j]) / size for j in range(X.shape[1])]
    )
    within = Xu - means[c]
    # what is left of a within-group constant is rounding of its level
    flat = np.linalg.norm(within, axis=0) <= 1e-9 * np.linalg.norm(Xu, axis=0)
    within[:, flat] = 0.0
    keep, omitted = independent_columns(within, names)
    if not omitted:
        return X, names, []
    for o in omitted:
        if o["reason"] == "zero column":
            o["reason"] = "no within-group variation"
    notes = "; ".join(f"note: {o['variable']} omitted ({o['reason']})" for o in omitted)
    if not keep:
        raise MethodIncompatibility(
            f"clogit: no regressor varies within the groups ({notes}).",
            recovery_hint="A conditional logit needs a regressor that differs "
            "between the rows of a group.",
            diagnostics={"omitted": omitted},
        )
    warnings.warn(
        f"clogit: {notes}. The remaining coefficients are identified; the "
        "omitted one is not.",
        UserWarning,
        stacklevel=external_stacklevel(),
    )
    return X[:, keep], [names[j] for j in keep], omitted


@records_call("clogit")
@accepts_aliases(vce="robust")
@markout_clusters
def clogit(
    formula: Optional[str] = None,
    data: Optional[pd.DataFrame] = None,
    y: Optional[str] = None,
    x: Optional[List[str]] = None,
    group: Optional[str] = None,
    robust: str = "nonrobust",
    cluster: Optional[str] = None,
    maxiter: int = 100,
    tol: float = 1e-8,
    alpha: float = 0.05,
    alt: Optional[str] = None,
    case_vars: Optional[List[str]] = None,
    base: Any = None,
    alt_constants: bool = True,
) -> EconometricResults:
    """
    McFadden's conditional (fixed-effect) logit for choice data.

    Each observation is an alternative within a choice set (group).
    The dependent variable is 1 for the chosen alternative, 0 otherwise.

    Equivalent to Stata's ``clogit y x, group(id)``.

    Parameters
    ----------
    formula : str, optional
        Formula ``"chosen ~ price + quality"``.
    data : pd.DataFrame
        Long-format data with one row per alternative per choice set.
    y : str, optional
        Binary indicator: 1 = chosen, 0 = not chosen.
    x : list of str, optional
        Alternative-specific (and/or individual-specific interacted
        with alternative dummies) covariates.
    group : str
        Variable identifying the choice set / decision-maker.
    robust : str, default "nonrobust"
    cluster : str, optional
    maxiter : int, default 100
    tol : float, default 1e-8
    alpha : float, default 0.05
    alt : str, optional
        Column identifying the alternative of each row. Giving it turns
        on Stata's ``cmclogit`` / ``asclogit`` layout: alternative-specific
        constants and the ``case_vars=`` interactions are added, one
        coefficient per non-base alternative, named ``<alt>:<var>`` and
        ``<alt>:Intercept``.
    case_vars : list of str, optional
        Case-specific variables (constant within a case; Stata
        ``casevars()``). Needs ``alt=``.
    base : optional
        Base alternative (Stata ``basealternative()``). Default: the
        first alternative in sort order, as Stata ``cmclogit``.
    alt_constants : bool, default True
        Include the alternative-specific constants when ``alt=`` is given
        (``False`` is Stata's ``noconstant``).

    Returns
    -------
    EconometricResults

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(2)
    >>> rows = []
    >>> for case in range(150):
    ...     price = rng.normal(0, 1, 3)
    ...     quality = rng.normal(0, 1, 3)
    ...     util = -0.8 * price + 0.9 * quality + rng.gumbel(0, 1, 3)
    ...     chosen_alt = int(np.argmax(util))
    ...     for a in range(3):
    ...         rows.append({'case_id': case, 'chosen': int(a == chosen_alt),
    ...                      'price': price[a], 'quality': quality[a]})
    >>> df = pd.DataFrame(rows)
    >>> result = sp.clogit('chosen ~ price + quality', data=df, group='case_id')
    >>> print(result.summary())  # doctest: +SKIP
    >>> bool(result.params is not None)
    True

    Notes
    -----
    The conditional log-likelihood for group g:

    .. math::
        \\ell_g = X_{g,chosen}'\\beta
        - \\log\\left(\\sum_{j \\in g} \\exp(X_{gj}'\\beta)\\right)

    Only alternative-specific variation identifies beta; the group
    fixed effect is conditioned out (no constant estimated).

    A group with ``k > 1`` positive outcomes (a panel of binary outcomes
    with a unit fixed effect) enters through the exact conditional
    likelihood ``exp(sum_{positives} x'b) / sum_{|S|=k} exp(sum_S x'b)``,
    as Stata ``clogit`` and R ``survival::clogit(method="exact")``
    compute it; the subset sum is evaluated by recursion. Groups whose
    outcomes are all positive or all negative carry no information and
    are dropped with a warning (``model_info['n_groups_dropped']``,
    ``'n_obs_dropped'``). ``nobs`` counts the rows used (Stata ``e(N)``);
    ``model_info['n_cases']`` the groups (``e(N_group)``). A nonzero
    outcome counts as positive, as in Stata.

    References
    ----------
    mcfadden1974conditional
    """
    if group is None:
        raise ValueError("'group' must be specified for conditional logit.")
    if data is None:
        raise ValueError("'data' must be provided.")
    robust, cluster = _parse_se(robust, cluster, "clogit")

    if alt is None and (case_vars or base is not None):
        raise MethodIncompatibility(
            "clogit: case_vars= and base= need alt= (the alternative " "identifier).",
            recovery_hint="Pass alt='<alternative column>'.",
        )
    if (
        formula is not None
        and alt is not None
        and formula.split("~", 1)[1].strip()
        in (
            "1",
            "",
        )
    ):
        # 'choice ~ 1' with alt=: constants (and case variables) only
        x_names: List[str] = []
        y_name = formula.split("~", 1)[0].strip()
    else:
        y_name, x_names = _parse_inputs(formula, data, y, x)
    choice_state = None
    if alt is not None:
        from ._choice_design import expand_choice_design

        data, x_names, choice_state = expand_choice_design(
            data, y_name, group, alt, x_names, case_vars, base, alt_constants
        )
        if not x_names:
            raise MethodIncompatibility(
                "clogit: no regressor: give alternative-specific variables, "
                "case_vars= or alt_constants=True.",
                recovery_hint="Add regressors.",
            )
    group_name = group
    from ..core.utils import refuse_label_columns

    refuse_label_columns(data, x_names, function="clogit")

    cols = [y_name, group_name] + x_names
    if cluster and cluster not in cols:
        cols.append(cluster)
    df = data[cols].dropna().copy()
    # Stata clogit: a nonzero outcome is a positive one. The groups followed
    # this, the likelihood took the number itself (2 counted twice).
    Y = (df[y_name].values.astype(float) != 0).astype(float)
    G_vals = df[group_name].values
    X = np.column_stack([df[v].values.astype(float) for v in x_names])
    n, k = X.shape
    var_names = list(x_names)

    cluster_vals = df[cluster].values if cluster else None

    # Group structure. Rows are worked on in group order, so that every
    # per-group sum is one ``reduceat`` over contiguous segments instead of
    # a Python loop over groups (thousands of choice sets per likelihood
    # evaluation).
    codes_all, _ = pd.factorize(G_vals, sort=True)
    positive = Y > 0
    chosen_per_group = np.bincount(codes_all, weights=positive.astype(float))
    group_size = np.bincount(codes_all)
    # Groups whose outcomes are all positive or all negative carry no
    # information and are dropped (Stata's note). Groups with one positive
    # take the closed multinomial-logit form below; groups with several
    # take the exact conditional likelihood (regression/_clogit_exact.py).
    # Through 1.47 those were dropped without a word.
    k_rows = chosen_per_group[codes_all]
    all_same = (k_rows == 0) | (k_rows == group_size[codes_all])
    single_rows = ~all_same & (k_rows == 1)
    multi_rows = ~all_same & (k_rows > 1)
    if not (single_rows.any() or multi_rows.any()):
        raise DataInsufficient(
            "clogit: every group has all positive or all negative outcomes; "
            "no group carries information about the coefficients.",
            recovery_hint="Each group needs at least one positive and one "
            "negative outcome.",
        )
    n_dropped_groups = int(
        np.sum((chosen_per_group == 0) | (chosen_per_group == group_size))
    )
    n_dropped_rows = int(all_same.sum())
    if n_dropped_groups:
        warnings.warn(
            f"clogit: {n_dropped_groups} group(s) ({n_dropped_rows} obs) "
            "dropped because of all positive or all negative outcomes.",
            UserWarning,
            stacklevel=2,
        )
    X, var_names, omitted = _omit_clogit_columns(
        X, var_names, codes_all, single_rows | multi_rows
    )
    k = X.shape[1]
    if choice_state is not None and omitted:
        choice_state["omitted"] = [o["variable"] for o in omitted]
        choice_state["names"] = list(var_names)
    # Regressors of ordinary size for the search; a shift of a regressor
    # cancels within the groups.
    X_raw = X
    frame = reframe(X, intercept="absorbed", rotate=True)
    X = frame.Z

    rows = np.flatnonzero(single_rows)
    rows = rows[np.argsort(codes_all[rows], kind="stable")]
    Xs, Ys = X[rows], Y[rows]
    seg_codes = codes_all[rows]
    starts = (
        np.flatnonzero(np.r_[True, seg_codes[1:] != seg_codes[:-1]])
        if len(rows)
        else np.zeros(0, dtype=int)
    )
    sizes = np.diff(np.r_[starts, len(rows)]).astype(int)
    member = np.repeat(np.arange(len(starts)), sizes)
    from ._clogit_exact import ExactGroups

    multi_idx = np.flatnonzero(multi_rows)
    multi_idx = multi_idx[np.argsort(codes_all[multi_idx], kind="stable")]
    multi_groups = (
        np.split(
            multi_idx,
            np.flatnonzero(np.diff(codes_all[multi_idx])) + 1,
        )
        if multi_idx.size
        else []
    )
    exact = ExactGroups.build(X, positive, multi_groups)
    n_groups_valid = len(starts) + len(exact)
    n_used = int(len(rows) + multi_idx.size)

    def _probabilities(beta: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(x'b, log of each group's denominator, choice probabilities)."""
        xb = Xs @ beta
        top = np.maximum.reduceat(xb, starts)
        e = np.exp(xb - top[member])
        denom = np.add.reduceat(e, starts)
        return xb, top + np.log(denom), e / denom[member]

    has_single = len(starts) > 0

    def neg_loglik_stable(beta: np.ndarray) -> float:
        out = 0.0
        if has_single:
            xb, log_denom, _ = _probabilities(beta)
            out = float(-(Ys @ xb - log_denom.sum()))
        if len(exact):
            out -= exact.evaluate(beta, need_hessian=False)[0]
        return out

    def grad(beta: np.ndarray) -> np.ndarray:
        g = np.zeros(k)
        if has_single:
            p = _probabilities(beta)[2]
            g = _as_float_array(-(Xs.T @ (Ys - p)))
        if len(exact):
            g = g - exact.evaluate(beta, need_hessian=False)[1]
        return g

    def information(beta: np.ndarray) -> np.ndarray:
        # -d2 ll = sum_g sum_j p_gj (x_gj - xbar_g)(x_gj - xbar_g)', with
        # xbar_g the probability-weighted group mean
        out = np.zeros((k, k))
        if has_single:
            p = _probabilities(beta)[2]
            means = np.add.reduceat(Xs * p[:, None], starts, axis=0)
            out = _as_float_array((Xs * p[:, None]).T @ Xs - means.T @ means)
        if len(exact):
            out = out + exact.evaluate(beta)[2]
        return out

    def score_obs_clogit(beta: np.ndarray) -> np.ndarray:
        """Per-observation score (one row per group): the single-positive
        groups, then the several-positive ones."""
        parts = []
        if has_single:
            p = _probabilities(beta)[2]
            parts.append(np.add.reduceat(Xs * (Ys - p)[:, None], starts, axis=0))
        if len(exact):
            parts.append(exact.evaluate(beta, need_hessian=False)[3])
        return _as_float_array(np.vstack(parts))

    # --- Optimise ---
    beta0 = np.zeros(k)
    res = optimize.minimize(
        neg_loglik_stable,
        beta0,
        jac=grad,
        method="BFGS",
        options={"maxiter": maxiter, "gtol": tol},
    )
    beta_hat = _as_float_array(res.x)
    # The log likelihood is globally concave: a few Newton steps from the
    # quasi-Newton solution bring the gradient to rounding error.
    for _ in range(5):
        try:
            step = np.linalg.solve(information(beta_hat), -grad(beta_hat))
        except np.linalg.LinAlgError:
            break
        if not np.all(np.isfinite(step)):
            break
        candidate = beta_hat + step
        if neg_loglik_stable(candidate) > neg_loglik_stable(beta_hat):
            break
        beta_hat = candidate
        if np.max(np.abs(step)) < 1e-12 * max(1.0, float(np.max(np.abs(beta_hat)))):
            break
    ll = float(-neg_loglik_stable(beta_hat))

    # Null model: beta=0 => each alternative equally likely (each subset
    # of k rows equally likely in a group with k positives)
    from scipy.special import gammaln

    ll_0 = float(-np.log(sizes).sum())
    for block_rows, (_, k_g, _) in zip(multi_groups, exact.blocks):
        n_g = len(block_rows)
        ll_0 -= float(gammaln(n_g + 1) - gammaln(k_g + 1) - gammaln(n_g - k_g + 1))

    pseudo_r2 = 1.0 - ll / ll_0
    aic = -2 * ll + 2 * k
    bic = -2 * ll + np.log(n_groups_valid) * k

    # --- Standard errors ---
    # Inverse *observed* information, analytic (see ``information``). This
    # replaces BFGS ``hess_inv``, a quasi-Newton approximation built from
    # the optimisation path rather than the information matrix.
    info = information(beta_hat)
    try:
        H_inv = _as_float_array(np.linalg.inv(info))
    except np.linalg.LinAlgError:
        H_inv = _as_float_array(_pinv(info))

    from ._separation import check_separation, conditional_rows

    informative = single_rows | multi_rows
    within = np.max(np.abs(X[informative]), axis=0)
    separation, separated_terms = check_separation(
        "clogit",
        var_names,
        info,
        np.where(within > 0, within, 1.0),
        lambda: conditional_rows(
            X[informative], positive[informative], codes_all[informative]
        ),
    )

    S_obs = score_obs_clogit(beta_hat)

    # The clogit score is a per-*group* contribution, so clusters are mapped
    # to groups (groups must nest within clusters, as in Stata).
    cluster_group = None
    if cluster_vals is not None:
        # single-positive groups, then the several-positive ones, as in S_obs
        all_rows = np.r_[rows, multi_idx]
        all_starts = np.r_[
            starts, len(rows) + np.r_[0, np.cumsum([len(g) for g in multi_groups])][:-1]
        ].astype(int)
        cl_sorted = cluster_vals[all_rows]
        cl_codes = pd.factorize(cl_sorted)[0]
        cluster_group = cl_sorted[all_starts]
        spans = np.maximum.reduceat(cl_codes, all_starts) != np.minimum.reduceat(
            cl_codes, all_starts
        )
        if spans.any():
            bad = G_vals[all_rows][all_starts][spans][0]
            raise MethodIncompatibility(
                f"clogit: group {bad!r} spans more than one {cluster!r} "
                "cluster; groups must be nested within clusters.",
                recovery_hint=("Cluster on a variable that is constant within group."),
            )
    cov = _compute_vcov(S_obs, H_inv, robust, cluster_group)

    # --- Predicted choice probabilities ---
    # Stata's predict pc1: exp(x'b) over its group's sum, on every row,
    # the rows of the all-positive / all-negative groups included (they
    # were 0 through 1.47; Stata predicts them as any other row)
    from ._clogit_predict import bound_clogit_predict, group_softmax

    pred_probs = group_softmax(X @ beta_hat, G_vals)

    # Back to the units of the data
    X, beta_hat, cov = X_raw, frame.coef(beta_hat), frame.vcov(cov)
    se = _se_from_cov(cov)

    # --- Build results ---
    params_series = pd.Series(beta_hat, index=var_names)
    se_series = pd.Series(se, index=var_names)

    model_info = {
        "model_type": "Conditional Logit",
        "method": "MLE (conditional)",
        "group_var": group_name,
        "n_groups": n_groups_valid,
        # groups with several positive outcomes (exact conditional
        # likelihood) and the all-positive / all-negative groups dropped
        "n_groups_multiple_positive": len(exact),
        "n_groups_dropped": n_dropped_groups,
        "n_obs_dropped": n_dropped_rows,
        # Stata e(N) (rows used) and e(N_group): nobs counts rows here,
        # while sp.nlogit's nobs counts choice situations
        "n_rows": n_used,
        "n_cases": n_groups_valid,
        "log_likelihood": float(ll),
        "log_likelihood_0": float(ll_0),
        "pseudo_r2": float(pseudo_r2),
        "aic": float(aic),
        "bic": float(bic),
        "converged": robust_convergence(res)[0],
        "robust": robust if cluster is None else f"cluster({cluster})",
        "omitted": omitted,
        "separation": separation,
        "separated_terms": separated_terms,
    }

    data_info = {
        "var_cov": cov,
        "var_names": list(var_names),
        "dependent_var": y_name,
        # rows the likelihood uses (Stata e(N)); through 1.47 this counted
        # the rows of dropped groups too
        "n_obs": n_used,
        "nobs": n_used,
        "n_params": k,
        "df_resid": n_groups_valid - k,
        # Likelihood-based: z / chi2 inference, as Stata's clogit.
        "inference": "z",
    }

    fit_info, diagnostics = _fit_statistics(ll, ll_0, pseudo_r2, k, aic, bic)
    model_info.update(fit_info)
    diagnostics.update(n_obs=n_used, n_groups=n_groups_valid)

    model_info["alpha"] = alpha
    result = EconometricResults(
        params=params_series,
        std_errors=se_series,
        model_info=model_info,
        data_info=data_info,
        diagnostics=diagnostics,
    )

    setattr(result, "predicted_probs", pd.Series(pred_probs, index=df.index))
    # predict(): pc1 by default and xb on request, in sample or on new data
    # (the generic predict returned xb for what='mean')
    result.data_info["fitted_values"] = pred_probs
    setattr(
        result,
        "predict",
        functools.partial(
            bound_clogit_predict,
            np.asarray(beta_hat, dtype=float),
            tuple(str(v) for v in var_names),
            group_name,
            None if choice_state is None else dict(choice_state),
            np.asarray(X, dtype=float),
            np.asarray(G_vals),
        ),
    )
    # what sp.score_test evaluates a larger model on (references, no copies)
    setattr(
        result,
        "_score_state",
        {
            "kind": "clogit",
            "X": X,
            "y": Y,
            "case": G_vals,
            "names": list(var_names),
            "index": df.index,
            "theta": np.asarray(beta_hat, dtype=float),
            "case_name": group_name,
            "y_name": y_name,
            "alt": (
                None
                if choice_state is None
                else data.loc[df.index, choice_state["alt"]]
            ),
        },
    )
    if choice_state is not None:
        model_info["base_alternative"] = choice_state["base"]
        model_info["alternatives"] = list(choice_state["levels"])
        choice_state.update(
            theta=np.asarray(beta_hat, dtype=float),
            vcov=np.asarray(cov, dtype=float),
            frame=data.loc[df.index],
        )
        setattr(result, "_choice_state", choice_state)

    return result
