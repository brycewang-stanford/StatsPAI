"""
Post-estimation hypothesis testing.

Equivalent to Stata's ``test`` and ``lincom``.

Supports:
- Wald tests of linear restrictions ``R beta = r``: single, joint
  (``x1 = x2 = 0``), chained (``x1 = x2 = x3``), grouped
  (``(x1 = 0) (x2 = 0)``) and Stata's bare-list form ``test x1 x2``;
- linear combinations of coefficients with inference.

Both read the fit's **full** coefficient covariance matrix and its **own**
reference distribution -- F / t with the fit's degrees of freedom, or
chi-squared / z for likelihood-based fits -- as Stata's ``test`` / ``lincom``
read ``e(V)`` and ``e(df_r)``. Earlier versions rebuilt the covariance from
the standard errors as a diagonal matrix, which mis-stated every restriction
involving two correlated coefficients, and silently treated a misspelled
coefficient name as zero.
"""

from __future__ import annotations

import re
import warnings
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy import stats as sp_stats

from .._default_change import external_stacklevel
from ..core._linalg import matrix_rank as _matrix_rank
from ..exceptions import MethodIncompatibility
from ._covariance import (
    coefficient_scale,
    inference_df,
    joint_test_df,
    require_covariance,
)
from ._mtest import MTEST, separate_tests


def test(
    result: Any,
    hypothesis: Union[str, Sequence[str]],
    omitted: Literal["error", "skip"] = "error",
    mtest: Optional[Literal["bonferroni", "holm", "sidak", "noadjust"]] = None,
) -> dict[str, Any]:
    """
    Wald test for linear restrictions on coefficients.

    Parameters
    ----------
    result : EconometricResults or CausalResult
        Fitted model with ``.params`` and ``.std_errors``; restrictions that
        involve several coefficients also need its covariance matrix.
        After a fit reported as incidence-rate ratios (``irr=True``) the
        restrictions are on the coefficients ``b``, not on ``exp(b)``, as
        Stata's ``test`` after ``poisson, irr``.
    hypothesis : str or list of str
        Hypothesis specification (Stata ``test`` syntax), or a list of
        them to be tested jointly (``["x1 = 0", "x2 = 2*x3"]``). A
        coefficient is named as the result names it, including names such
        as ``I(exper ** 2)`` or ``np.log(sales)``. Examples:
        - ``"x1 = 0"`` — beta_x1 = 0
        - ``"x1 = x2"`` — beta_x1 = beta_x2
        - ``"x1 = x2 = 0"`` — joint: beta_x1 = beta_x2 and beta_x2 = 0
        - ``"x1 x2"`` — joint: beta_x1 = 0 and beta_x2 = 0
        - ``"(x1 = 0) (x2 + x3 = 1)"`` — grouped restrictions
        - ``"x1 = 0, x2 + x3 = 1"`` — the same, in the comma-separated
          spelling of statsmodels' ``f_test``
        - ``"x1 - 2*x2 = 0"`` — linear restriction; ``_cons`` names the
          intercept whatever the estimator calls it.
        - ``"2.race = 3.race"``, ``"1.union#c.grade"`` — Stata's
          factor-variable names for the coefficients the formula engine
          calls ``C(race)[T.2]`` and ``grade:C(union)[T.1]``; ``"i.race"``
          on its own tests every level of the factor jointly (Stata's
          ``testparm i.race``).
    omitted : {'error', 'skip'}, default 'error'
        What to do with a restriction on a coefficient the fit omitted as
        collinear. ``'error'`` refuses the test; ``'skip'`` drops those
        restrictions and tests the rest, as Stata's ``test`` does
        (``(1) o.judge_pre_8 = 0 ... constraint 1 dropped``); the dropped
        ones are listed under ``omitted_dropped``.
    mtest : {'bonferroni', 'holm', 'sidak', 'noadjust'}, optional
        Also test each restriction on its own, with p-values adjusted for
        testing them all: Stata's ``test ..., mtest()``. With ``m``
        restrictions, ``'bonferroni'`` is ``min(1, m p)``, ``'sidak'``
        ``1 - (1 - p)^m`` and ``'holm'`` the step-down version of the
        first [@holm1979simple]; ``'noadjust'`` reports ``p`` alone. The
        joint test is unchanged.

    Returns
    -------
    dict
        ``statistic`` (F when the fit has residual degrees of freedom, else
        chi-squared), ``pvalue``, ``df`` = ``(q, df_resid or None)`` and
        the same two numbers as ``df1`` / ``df2`` (the names ``sp.estat``
        tests use for an F statistic; ``df2`` is None for chi-squared),
        ``chi2`` (the Wald statistic), ``distribution`` (``"F"`` or
        ``"chi2"``) and ``hypothesis``. Linearly dependent restrictions are
        dropped, as Stata does; ``q`` counts the independent ones. When the
        covariance of the restrictions is singular (fewer clusters than
        restrictions), only as many as its rank can be tested: the others are
        dropped with a warning, by Stata's rule, and their positions are
        listed under ``constraints_dropped``.
        With ``mtest=``, ``mtest`` is a DataFrame with one row per
        restriction: ``hypothesis``, ``statistic`` (F or chi-squared),
        ``df``, ``p_value`` and ``p_adjusted``.

    Notes
    -----
    Holm's adjusted p-values are made non-decreasing in the order of the
    unadjusted ones, so that a restriction is never rejected while one with
    a smaller p-value is not (the definition, and R's ``p.adjust``). Stata's
    ``mtest(holm)`` prints ``(m - j + 1) p`` without that step; the two
    differ only where an earlier product is larger.

    Raises
    ------
    MethodIncompatibility
        Unknown coefficient names, restrictions without coefficients,
        inconsistent restrictions, or a multi-coefficient restriction on a
        result that carries no covariance matrix.

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np, pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> n = 200
    >>> x1, x2, x3 = rng.normal(size=n), rng.normal(size=n), rng.normal(size=n)
    >>> y = 1.0 + 0.5 * x1 + 0.5 * x2 - 0.3 * x3 + rng.normal(size=n)
    >>> df = pd.DataFrame({"y": y, "x1": x1, "x2": x2, "x3": x3})
    >>> result = sp.regress("y ~ x1 + x2 + x3", data=df)
    >>> out = sp.test(result, "x1 = x2")        # beta1 = beta2?
    >>> sorted(out)
    ['chi2', 'df', 'df1', 'df2', 'distribution', 'hypothesis', 'pvalue', 'statistic']
    >>> joint = sp.test(result, "x1 = x2 = 0")  # joint: beta1 = beta2 = 0?
    >>> bool(joint["pvalue"] < 0.05)
    True
    >>> restr = sp.test(result, "x1 + x2 = 1")  # beta1 + beta2 = 1?
    >>> each = sp.test(result, "x1 x2 x3", mtest="holm")["mtest"]
    >>> list(each["hypothesis"])
    ['x1 = 0', 'x2 = 0', 'x3 = 0']

    References
    ----------
    [@holm1979simple]
    """
    if mtest is not None and mtest not in MTEST:
        raise MethodIncompatibility(
            f"test(): mtest={mtest!r} is not one of {list(MTEST)}.",
            recovery_hint="E.g. sp.test(fit, 'x1 x2', mtest='holm').",
        )
    if omitted not in ("error", "skip"):
        raise MethodIncompatibility(
            f"test(): omitted={omitted!r} is not 'error' or 'skip'."
        )
    result = coefficient_scale(result)
    params = _params(result)
    skipped: Optional[List[str]] = [] if omitted == "skip" else None
    R, r = _parse_hypothesis(hypothesis, params, skipped)
    R, r = _independent_restrictions(R, r, str(hypothesis))
    V = require_covariance(result, R, f"test({hypothesis!r})")

    q = R.shape[0]
    hotelling = (getattr(result, "data_info", None) or {}).get("hotelling_df")
    if hotelling and float(hotelling) - q + 1 < 1:
        # Checked before the solve: with B cosine terms the covariance has
        # rank at most B, so R V R' is singular in exact arithmetic, but
        # whether np.linalg.solve notices depends on the BLAS's rounding
        # (it did on Windows CI, not on macOS).
        raise MethodIncompatibility(
            f"test({hypothesis!r}): {q} restrictions need more than "
            f"{int(hotelling)} cosine terms in the EWC covariance.",
            recovery_hint="Refit with a larger ewc_df, or test fewer restrictions.",
        )

    beta = params.to_numpy(dtype=float)
    diff = R @ beta - r
    meat = R @ V @ R.T
    extra: Dict[str, Any] = {"omitted_dropped": list(skipped)} if skipped else {}
    kept = list(range(q))
    if np.isfinite(meat).all():
        kept = _restrictions_with_own_variance(meat)
    if not kept:
        raise MethodIncompatibility(
            f"test({hypothesis!r}): the restricted covariance R V R' is "
            "singular, so the Wald statistic is not defined.",
            recovery_hint="Check for coefficients with zero variance.",
        )
    if len(kept) < q:
        dropped = [i + 1 for i in range(q) if i not in kept]
        extra["constraints_dropped"] = dropped
        warnings.warn(
            f"test({hypothesis!r}): the covariance of the {q} restrictions has "
            f"rank {len(kept)}, so they cannot all be tested jointly "
            "(typically fewer clusters than restrictions). Restriction(s) "
            f"{dropped} are left out, as Stata's test does, and the result "
            f"tests the other {len(kept)}.",
            RuntimeWarning,
            stacklevel=external_stacklevel(),
        )
    wald = float(diff[kept] @ np.linalg.solve(meat[np.ix_(kept, kept)], diff[kept]))
    df_resid = joint_test_df(result)
    if mtest is not None:
        # one restriction at a time, so Hotelling's F is the F(1, B) itself
        extra["mtest"] = separate_tests(
            R, r, diff, np.diag(meat), float(df_resid), list(params.index), mtest
        )
    q = len(kept)
    if hotelling:
        # An orthogonal-series long-run variance with B terms (robust='ewc'):
        # W is Hotelling T2(q, B), and (B - q + 1) / (B q) * W is
        # F(q, B - q + 1).
        df2 = float(hotelling) - q + 1
        f_stat = wald * df2 / (float(hotelling) * q)
        return {
            "statistic": f_stat,
            "pvalue": float(sp_stats.f.sf(f_stat, q, df2)),
            "df": (q, _df_out(df2)),
            "df1": q,
            "df2": _df_out(df2),
            "hypothesis": hypothesis,
            "chi2": wald,
            "distribution": "F",
            **extra,
        }
    if np.isfinite(df_resid):
        f_stat = wald / q
        return {
            "statistic": f_stat,
            "pvalue": float(sp_stats.f.sf(f_stat, q, df_resid)),
            "df": (q, _df_out(df_resid)),
            "df1": q,
            "df2": _df_out(df_resid),
            "hypothesis": hypothesis,
            "chi2": wald,
            "distribution": "F",
            **extra,
        }
    return {
        "statistic": wald,
        "pvalue": float(sp_stats.chi2.sf(wald, q)),
        "df": (q, None),
        "df1": q,
        "df2": None,
        "hypothesis": hypothesis,
        "chi2": wald,
        "distribution": "chi2",
        **extra,
    }


def _lincom_df(result: Any, crit_dist: Optional[str]) -> float:
    """Degrees of freedom for :func:`lincom`: the fit's, ``N - K`` or infinite."""
    if crit_dist is None:
        return inference_df(result)
    if crit_dist == "normal":
        return float("inf")
    if crit_dist != "residual":
        raise MethodIncompatibility(
            f"lincom: crit_dist must be 'residual' or 'normal', got {crit_dist!r}.",
            recovery_hint="Leave it out to use the fit's own distribution.",
        )
    df = (getattr(result, "data_info", None) or {}).get("df_resid")
    if df is None:
        raise MethodIncompatibility(
            "lincom: the fit records no residual degrees of freedom.",
            recovery_hint="Leave crit_dist out, or pass crit_dist='normal'.",
        )
    return float(df)


def lincom(
    result: Any,
    expression: str,
    alpha: float = 0.05,
    *,
    crit_dist: Optional[Literal["residual", "normal"]] = None,
) -> dict[str, Any]:
    """
    Estimate a linear combination of coefficients with inference.

    Parameters
    ----------
    result : EconometricResults or CausalResult
        Fitted model. After ``irr=True`` the combination is of the
        coefficients ``b`` (Stata's ``lincom`` without its ``irr`` option).
    expression : str
        Linear combination (Stata ``lincom`` syntax). Examples:
        - ``"x1 + x2"`` — beta_x1 + beta_x2
        - ``"x1 - x2"`` — beta_x1 - beta_x2
        - ``"2*x1 + 3*x2"`` — 2*beta_x1 + 3*beta_x2
        - ``"_cons + x1"`` — intercept plus slope
        - ``"2*(x1 + x2) - x3"``, ``"(x1 - x2)/2"`` — parentheses group
          as in arithmetic; a group may be multiplied or divided by
          numbers only. A product of coefficients, a ratio of them or a
          function (``exp(x1)``) is not linear and is refused:
          use :func:`nlcom`.
    alpha : float, default 0.05
        Significance level.
    crit_dist : {'residual', 'normal'}, optional
        Reference distribution of the p-value and the limits. The default is
        the fit's own, which the coefficient table and :func:`test` use.
        ``'residual'`` is t(N - K), the rule of Stata's ``lincom`` after
        ``regress, vce(hc2 clustvar)`` and ``vce(cluster a b)``, whose
        ``test`` uses G - 1. ``'normal'`` gives z limits.

        .. versionadded:: 1.62.0

    Returns
    -------
    dict
        ``estimate``, ``se``, ``statistic`` (t when the fit has residual
        degrees of freedom, else z; also under the historical key ``z``),
        ``df`` (``None`` for z), ``distribution`` (``"t"`` or ``"z"``),
        ``pvalue``, ``ci`` and ``expression``.

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np, pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> n = 200
    >>> x1, x2 = rng.normal(size=n), rng.normal(size=n)
    >>> y = 1.0 + 0.5 * x1 + 0.5 * x2 + rng.normal(size=n)
    >>> df = pd.DataFrame({"y": y, "x1": x1, "x2": x2})
    >>> result = sp.regress("y ~ x1 + x2", data=df)
    >>> out = sp.lincom(result, "x1 + x2")    # beta1 + beta2
    >>> sorted(out)  # doctest: +NORMALIZE_WHITESPACE
    ['ci', 'df', 'distribution', 'estimate', 'expression',
     'pvalue', 'se', 'statistic', 'z']
    >>> diff = sp.lincom(result, "x1 - x2")   # beta1 - beta2
    >>> bool(diff["se"] > 0)
    True
    """
    if not 0 < alpha < 1:
        raise MethodIncompatibility(
            f"lincom: alpha must be in (0, 1), got {alpha!r}.",
            recovery_hint="alpha is 1 minus the confidence level, e.g. 0.05.",
        )
    result = coefficient_scale(result)
    params = _params(result)
    c, constant = _parse_linear(*_shield_names(expression, params))
    if not np.any(c):
        raise MethodIncompatibility(
            f"lincom({expression!r}) contains no coefficients.",
            recovery_hint=f"Available terms: {list(params.index)}.",
        )
    V = require_covariance(result, c.reshape(1, -1), f"lincom({expression!r})")

    beta = params.to_numpy(dtype=float)
    estimate = float(c @ beta + constant)
    se = float(np.sqrt(max(float(c @ V @ c), 0.0)))
    statistic = estimate / se if se > 0 else float("nan")

    df_resid = _lincom_df(result, crit_dist)
    if np.isfinite(df_resid):
        pvalue = float(2 * sp_stats.t.sf(abs(statistic), df_resid))
        crit = float(sp_stats.t.ppf(1 - alpha / 2, df_resid))
        distribution, df_out = "t", _df_out(df_resid)
    else:
        pvalue = float(2 * sp_stats.norm.sf(abs(statistic)))
        crit = float(sp_stats.norm.ppf(1 - alpha / 2))
        distribution, df_out = "z", None

    return {
        "estimate": estimate,
        "se": se,
        "statistic": statistic,
        "z": statistic,
        "df": df_out,
        "distribution": distribution,
        "pvalue": pvalue,
        "ci": (estimate - crit * se, estimate + crit * se),
        "expression": expression,
    }


# ======================================================================
# Parsing helpers
# ======================================================================

_NUMBER = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?")
_MANTISSA_E = re.compile(r"(?:\d+\.?\d*|\.\d+)[eE]")
_B_SYNTAX = re.compile(r"_b\[(.+)\]")
#: Stata's equation-qualified name ``[eq]var`` (``eq:var`` here)
_EQ_SYNTAX = re.compile(r"\[\s*([^\]\s]+)\s*\]\s*(\S.*)")
#: Spellings of the intercept across StatsPAI estimators and Stata.
_INTERCEPT_NAMES = ("_cons", "Intercept", "const", "(Intercept)")


def _params(result: Any) -> pd.Series:
    if not hasattr(result, "params"):
        raise MethodIncompatibility(
            f"{type(result).__name__} has no coefficient vector to test.",
            recovery_hint="Pass a fitted model with params and a covariance.",
        )
    params = result.params
    if isinstance(params, pd.Series):
        aliases = getattr(params, "_term_aliases", None)
        if aliases:
            # labels retired in 1.48 (``year[82]``, ``_cons``) still name
            # their coefficient in a hypothesis; a copy would drop them
            owner = getattr(params, "_term_owner", None)
            versions = getattr(params, "_term_renamed_in", None) or {}
            params = params.copy(deep=False)
            params.attrs["term_aliases"] = dict(aliases)
            params.attrs["term_owner"] = owner
            params.attrs["term_renamed_in"] = dict(versions)
        omitted = (getattr(result, "model_info", None) or {}).get("omitted")
        if omitted:
            # a shallow copy carries the dropped terms to _resolve_name
            # without touching the result's own Series
            params = params.copy(deep=False)
            params.attrs["omitted"] = {
                str(o.get("variable")): str(o.get("reason", ""))
                for o in omitted
                if isinstance(o, dict)
            }
        return params
    values = np.atleast_1d(np.asarray(params, dtype=float))
    return pd.Series(values, index=[f"b{i}" for i in range(values.size)])


def _df_out(df: float) -> Any:
    return int(df) if float(df).is_integer() else float(df)


#: One factor of a Stata factor-variable coefficient name: ``2.race``,
#: ``1b.union`` (a level), ``c.grade`` (continuous), ``i.race`` (every level).
_FV_LEVEL = re.compile(r"(-?\d+(?:\.\d+)?)(?:bn|b|o|n)?\.([^\W\d]\w*)")
_FV_OTHER = re.compile(r"(?:([ci])\.)?([^\W\d]\w*)")
#: The same level as the formula engine names it: ``C(race)[T.2]``, or
#: ``C(race)[2]`` when the factor is nested in another and keeps every level.
_PATSY_LEVEL = re.compile(
    r"C\(\s*([^\W\d]\w*)\s*(?:,[^()]*(?:\([^()]*\))?[^()]*)?\)\[(?:T\.)?(.+)\]"
)


def _same_level(stata: str, patsy: str) -> bool:
    try:
        return float(stata) == float(patsy)
    except ValueError:
        return stata == patsy


def _factor_matches(name: str, names: List[str]) -> List[int]:
    """Coefficients a Stata factor-variable name refers to.

    ``2.race`` is ``C(race)[T.2]``; ``1.union#c.grade`` is the interaction
    of that level with ``grade``, in whichever order the design wrote it;
    ``i.race`` is every level of ``race``. Returns positions in ``names``.
    """
    wanted = []
    for part in name.split("#"):
        level = _FV_LEVEL.fullmatch(part)
        if level is not None:
            wanted.append(("level", level.group(2), level.group(1)))
            continue
        other = _FV_OTHER.fullmatch(part)
        if other is None:
            return []
        kind = "any" if other.group(1) == "i" else "plain"
        wanted.append((kind, other.group(2), ""))
    if all(kind == "plain" for kind, _, _ in wanted) and "#" not in name:
        if not name.startswith("c."):
            return []  # an ordinary name: not factor-variable notation
    hits = []
    for pos, candidate in enumerate(names):
        pieces = [piece.strip() for piece in str(candidate).split(":")]
        if len(pieces) != len(wanted):
            continue
        left = list(pieces)
        for kind, var, lev in wanted:
            found = None
            for piece in left:
                m = _PATSY_LEVEL.fullmatch(piece)
                if kind == "plain" and piece == var:
                    found = piece
                elif kind != "plain" and m is not None and m.group(1) == var:
                    if kind == "any" or _same_level(lev, m.group(2)):
                        found = piece
                if found is not None:
                    break
            if found is None:
                break
            left.remove(found)
        else:
            hits.append(pos)
    return hits


class _OmittedTerm(MethodIncompatibility):
    """A restriction names a coefficient the fit omitted (collinear)."""


def _resolve_name(name: str, params: pd.Series, expression: str) -> int:
    names = list(params.index)
    if name in names:
        return names.index(name)
    b = _B_SYNTAX.fullmatch(name)
    if b is not None:
        return _resolve_name(b.group(1).strip(), params, expression)
    eq_match = _EQ_SYNTAX.fullmatch(name)
    if eq_match is not None:
        eq_name = f"{eq_match.group(1)}:{eq_match.group(2).strip()}"
        if eq_name in names:
            return names.index(eq_name)
        if eq_match.group(2).strip() in _INTERCEPT_NAMES:
            return _resolve_name(eq_name, params, expression)
    if name in _INTERCEPT_NAMES:
        for alias in _INTERCEPT_NAMES:
            if alias in names:
                return names.index(alias)
    eq, colon, term = name.rpartition(":")
    if colon and eq and term:
        # sp.mlogit labels an outcome's equation in brackets, [eq]name
        spellings = _INTERCEPT_NAMES if term in _INTERCEPT_NAMES else (term,)
        for spelling in spellings:
            if f"[{eq}]{spelling}" in names:
                return names.index(f"[{eq}]{spelling}")
    if colon and eq and term in _INTERCEPT_NAMES:
        # one equation's constant in a system (Stata's _b[eq:_cons] is
        # sp.sureg's eq:Intercept)
        for alias in _INTERCEPT_NAMES:
            if f"{eq}:{alias}" in names:
                return names.index(f"{eq}:{alias}")
    shown = [str(n) for n in params.attrs.get("display", names)]
    hits = _factor_matches(name, shown)
    if len(hits) == 1:
        return hits[0]
    if len(hits) > 1:
        raise MethodIncompatibility(
            f"{name!r} in {expression!r} names {len(hits)} coefficients "
            f"({[shown[h] for h in hits]}); a restriction with '=' or an "
            "arithmetic expression needs one.",
            recovery_hint="Name one level (2.race), or list the factor on "
            "its own for a joint test (sp.test(result, 'i.race')).",
        )
    omitted = params.attrs.get("omitted") or {}
    if name in omitted:
        # Stata keeps the term at 0 and drops the constraint ("constraint
        # dropped"); a test of it is not a test of anything identified
        reason = f" ({omitted[name]})" if omitted[name] else ""
        raise _OmittedTerm(
            f"{name!r} in {expression!r} was omitted from the model{reason}, "
            "so a restriction on it is not estimable.",
            recovery_hint="Restate the hypothesis on an identified combination "
            "(with x2 = c*x1 omitted, the coefficient on x1 is the effect of "
            "x1 + c*x2), or pass omitted='skip' to drop the restrictions on "
            "omitted terms as Stata's test does ('constraint dropped').",
            diagnostics={"omitted": dict(omitted)},
        )
    for token, real in zip(names, shown):
        expression = expression.replace(token, real)
        name = name.replace(token, real)
    raise MethodIncompatibility(
        f"Unknown coefficient {name!r} in {expression!r}.",
        recovery_hint=f"Available terms: {shown}.",
    )


def _split_terms(expression: str) -> List[Tuple[float, str]]:
    """Split ``a*x - b*y + z`` into signed terms, respecting ``1e-3``."""
    terms: List[Tuple[float, str]] = []
    sign, buf = 1.0, ""
    for ch in expression:
        if ch in "+-":
            stripped = buf.strip()
            if not stripped:
                if ch == "-":
                    sign = -sign
                continue
            if _MANTISSA_E.fullmatch(stripped.split("*")[-1].strip()):
                buf += ch  # exponent sign inside a number such as 1e-3
                continue
            terms.append((sign, stripped))
            sign, buf = (-1.0 if ch == "-" else 1.0), ""
        else:
            buf += ch
    stripped = buf.strip()
    if not stripped:
        raise MethodIncompatibility(
            f"Cannot parse {expression!r}: it is empty or ends in an operator."
        )
    terms.append((sign, stripped))
    return terms


#: A parenthesised group already reduced to a linear form:
#: ``(weights, constant, involves a coefficient)``.
_Form = Tuple[np.ndarray, float, bool]
_INNER_GROUP = re.compile(r"\(([^()]*)\)")
_FORM_TOKEN = re.compile(r"\s*spform\d+zz\s*")


def _parse_linear_flat(
    expression: str, params: pd.Series, forms: Dict[str, _Form], shown: str
) -> _Form:
    """Parse a linear expression without parentheses.

    ``forms`` maps the placeholders of parenthesised groups (already
    reduced) to their linear forms; ``shown`` is the expression as the
    user wrote it, for messages.
    """
    c = np.zeros(len(params), dtype=float)
    constant = 0.0
    any_names = False
    for sign, raw_term in _split_terms(expression):
        factors = [f.strip() for f in raw_term.split("*")]
        # a reduced group is shown as "(...)", not as its placeholder
        term = _FORM_TOKEN.sub("(...)", raw_term) if forms else raw_term
        if any(not f for f in factors):
            if "**" in raw_term:
                raise MethodIncompatibility(
                    f"{term!r} in {shown!r} raises to a power; test and "
                    "lincom take linear combinations only.",
                    recovery_hint="Use sp.nlcom(result, expression) for a "
                    "nonlinear function of the coefficients.",
                )
            raise MethodIncompatibility(f"Cannot parse term {term!r} in {shown!r}.")
        coef = sign
        linear: List[Tuple[np.ndarray, float]] = []
        for factor in factors:
            # `x/5`: division by a number (Stata's `lincom exp + exp2/5`)
            factor, *divisors = [part.strip() for part in factor.split("/")]
            for d in divisors:
                if d in forms and not forms[d][2]:
                    value = forms[d][1]  # a parenthesised number, `x/(2*3)`
                elif _NUMBER.fullmatch(d):
                    value = float(d)
                else:
                    value = 0.0
                if value == 0:
                    raise MethodIncompatibility(
                        f"{term!r} in {shown!r} divides by something other "
                        "than a non-zero number; test and lincom take linear "
                        "combinations only (sp.nlcom takes ratios of coefficients)."
                    )
                coef /= value
            if _NUMBER.fullmatch(factor):
                coef *= float(factor)
            elif factor in forms:
                weights, shift, has_names = forms[factor]
                if has_names:
                    linear.append((weights, shift))
                else:
                    coef *= shift
            else:
                unit = np.zeros(len(params), dtype=float)
                unit[_resolve_name(factor, params, shown)] = 1.0
                linear.append((unit, 0.0))
        if len(linear) > 1:
            raise MethodIncompatibility(
                f"{term!r} in {shown!r} multiplies coefficients together; "
                "test and lincom take linear combinations only (use nlcom-style "
                "delta-method tools for nonlinear functions: sp.nlcom)."
            )
        if linear:
            c += coef * linear[0][0]
            constant += coef * linear[0][1]
            any_names = True
        else:
            constant += coef
    return c, constant, any_names


#: the repr of a numpy scalar, ``np.float64(30.0)`` (numpy >= 2), which an
#: f-string with ``!r`` or ``str(list_of_scalars)`` writes into an expression
_NUMPY_SCALAR = re.compile(
    r"(?<![\w.])(?:np|numpy)\.(?:float|int|uint)\d*\(\s*"
    r"([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)\s*\)"
)


def _parse_linear(expression: str, params: pd.Series) -> Tuple[np.ndarray, float]:
    """Parse a linear expression into ``(coefficient vector, constant)``.

    Parentheses group as in arithmetic, ``2*(a + b) - c`` or
    ``(a - b)/2``: each innermost group is reduced to a linear form and
    replaced by a placeholder until none is left (a loop, so the depth of
    nesting is not limited by the interpreter's recursion limit). A group
    may be multiplied or divided by numbers only; a product of two groups
    that hold coefficients, a division by one, or a function call
    (``exp(a)``) is not linear and is refused with a pointer to
    ``sp.nlcom``. A numpy scalar written as its repr
    (``np.float64(30.0)``) is read as the number it holds.
    """
    expression = _NUMPY_SCALAR.sub(
        lambda m: f"({m.group(1)})" if m.group(1)[0] in "+-" else m.group(1),
        expression,
    )
    if "(" not in expression and ")" not in expression:
        c, constant, _ = _parse_linear_flat(expression, params, {}, expression)
        return c, constant

    shown = expression
    for token, real in zip(params.index, params.attrs.get("display", params.index)):
        shown = shown.replace(str(token), str(real))
    forms: Dict[str, _Form] = {}

    def keep(form: _Form) -> str:
        key = f"spform{len(forms)}zz"
        forms[key] = form
        return f" {key} "

    def coefficient(name: str) -> str:
        unit = np.zeros(len(params), dtype=float)
        unit[_resolve_name(name.strip(), params, shown)] = 1.0
        return keep((unit, 0.0, True))

    # ``_b[name]`` may hold parentheses of its own; ``(Intercept)`` is a
    # spelling of the constant, not a group
    from .nlcom import _swap_b_references

    text = _swap_b_references(expression, coefficient)
    text = text.replace("(Intercept)", " _cons ")
    while True:
        group = _INNER_GROUP.search(text)
        if group is None:
            break
        before = text[: group.start()].rstrip()
        after = text[group.end() :].lstrip()
        if before and (before[-1].isalnum() or before[-1] in "_]."):
            called = re.search(r"[\w.\]\[]+$", before)
            raise MethodIncompatibility(
                f"lincom / test: {shown!r} applies "
                f"{called.group(0) if called else before[-1]!r} to a "
                "parenthesised expression. Linear combinations take "
                "+ - , multiplication and division by numbers, and "
                "parentheses; a function of coefficients is not linear.",
                recovery_hint="Use sp.nlcom(result, expression) for a "
                "nonlinear function (delta method), or write the product "
                "with '*'.",
            )
        if after and (after[0].isalnum() or after[0] in "_(."):
            raise MethodIncompatibility(
                f"Cannot parse {shown!r}: an operator is missing after a "
                "closing parenthesis.",
                recovery_hint="Write the product with '*', e.g. 2*(a + b).",
            )
        if not group.group(1).strip():
            raise MethodIncompatibility(f"Cannot parse {shown!r}: empty parentheses.")
        inner = _parse_linear_flat(group.group(1), params, forms, shown)
        text = text[: group.start()] + keep(inner) + text[group.end() :]
    if "(" in text or ")" in text:
        raise MethodIncompatibility(
            f"Cannot parse {shown!r}: the parentheses do not balance."
        )
    c, constant, _ = _parse_linear_flat(text, params, forms, shown)
    return c, constant


def _parse_equality_chain(
    text: str, params: pd.Series
) -> Tuple[List[np.ndarray], List[float]]:
    sides = [s.strip() for s in text.split("=")]
    if any(not s for s in sides):
        raise MethodIncompatibility(f"Cannot parse hypothesis {text!r}.")
    parsed = [_parse_linear(s, params) for s in sides]
    rows, values = [], []
    for (c_a, k_a), (c_b, k_b) in zip(parsed[:-1], parsed[1:]):
        rows.append(c_a - c_b)
        values.append(k_b - k_a)
    return rows, values


_SIMPLE_NAME = re.compile(r"[^\W\d][\w.]*$")


def _shield_names(text: str, params: pd.Series) -> Tuple[str, pd.Series]:
    """Replace coefficient names that hold operators or blanks by tokens.

    ``I(exper ** 2)``, ``np.log(sales)`` and ``C(year)[T.1981]:educ`` are
    names of coefficients, but read as arithmetic by a parser of linear
    expressions. Each such name that occurs in ``text`` is swapped for a
    plain token, longest name first, and the returned parameter vector is
    indexed by the same tokens; ``attrs['display']`` keeps the real names
    for error messages.
    """
    names = [str(n) for n in params.index]
    tokens = list(names)
    retired: Dict[str, List[str]] = {}
    for old, new in (params.attrs.get("term_aliases") or {}).items():
        retired.setdefault(str(new), []).append(str(old))
    order = sorted(
        (i for i, n in enumerate(names) if not _SIMPLE_NAME.match(n) or n in retired),
        key=lambda i: -max(len(s) for s in [names[i], *retired.get(names[i], [])]),
    )
    for i in order:
        # ``I(x**2)`` names the coefficient the design calls ``I(x ** 2)``:
        # blanks between the pieces of a name do not distinguish names.
        spellings = [names[i]]
        if "(" not in names[i] and "[" in names[i]:
            # IV and panel fits store ``np.log(x)`` as ``np.log[x]``; the
            # name written as in the formula refers to the same coefficient
            spellings.append(names[i].replace("[", "(").replace("]", ")"))
        token = f"spcoef{i}zz"
        for spelling in spellings:
            pieces = re.findall(r"\w+|[^\w\s]", spelling)
            pattern = r"\s*".join(re.escape(piece) for piece in pieces)
            if not pieces or pieces[0][0].isalnum() or pieces[0][0] == "_":
                pattern = r"(?<![\w.])" + pattern
            if pieces and (pieces[-1][-1].isalnum() or pieces[-1][-1] == "_"):
                pattern += r"(?!\w)"
            text, hits = re.subn(pattern, token, text)
            if hits:
                tokens[i] = token
        for spelling in retired.get(names[i], []):
            pieces = re.findall(r"\w+|[^\w\s]", spelling)
            pattern = r"\s*".join(re.escape(piece) for piece in pieces)
            if not pieces or pieces[0][0].isalnum() or pieces[0][0] == "_":
                pattern = r"(?<![\w.])" + pattern
            if pieces and (pieces[-1][-1].isalnum() or pieces[-1][-1] == "_"):
                pattern += r"(?!\w)"
            text, hits = re.subn(pattern, token, text)
            if hits:
                tokens[i] = token
                from ..core._term_names import renamed_message

                versions = params.attrs.get("term_renamed_in") or {}
                warnings.warn(
                    renamed_message(
                        params.attrs.get("term_owner"),
                        spelling,
                        names[i],
                        versions.get(spelling),
                    ),
                    DeprecationWarning,
                    stacklevel=4,
                )
    shielded = pd.Series(np.asarray(params, dtype=float), index=tokens)
    shielded.attrs["display"] = names
    if params.attrs.get("omitted"):
        shielded.attrs["omitted"] = params.attrs["omitted"]
    return text, shielded


def _parse_hypothesis(
    hypothesis: Any,
    params: pd.Series,
    skipped: Optional[List[str]] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Parse a hypothesis string into the restriction matrix R and vector r.

    Examples:
        "x1 = 0"          -> R = [0, 1, 0, ...], r = [0]
        "x1 = x2"         -> R = [0, 1, -1, ...], r = [0]
        "x1 = x2 = 0"     -> rows x1 - x2 = 0 and x2 = 0
        "x1 x2"           -> rows x1 = 0 and x2 = 0
        "(x1 = 0) (x2 = 1)" -> rows x1 = 0 and x2 = 1
    """
    if isinstance(hypothesis, (list, tuple)):
        # a list of restrictions, tested jointly: ["x1 = 0", "x2 = 2*x3"]
        if not hypothesis or not all(isinstance(h, str) for h in hypothesis):
            raise MethodIncompatibility(
                "test() takes a hypothesis string or a list of them, e.g. "
                "['x1 = 0', 'x2 = x3']."
            )
        stacked = []
        for h in hypothesis:
            try:
                stacked.append(_parse_hypothesis(h, params, skipped))
            except _OmittedTerm:
                if skipped is None:
                    raise
                if h not in skipped:
                    skipped.append(h)
        if not stacked:
            raise MethodIncompatibility(
                f"Every restriction in {hypothesis!r} involves an omitted term."
            )
        return (
            np.vstack([rows for rows, _ in stacked]),
            np.concatenate([values for _, values in stacked]),
        )
    if not isinstance(hypothesis, str):
        raise MethodIncompatibility(
            "test() takes a hypothesis string or a list of them, got "
            f"{type(hypothesis).__name__}."
        )
    text = hypothesis.strip()
    if not text:
        raise MethodIncompatibility("test() needs a hypothesis, e.g. 'x1 = 0'.")
    text, params = _shield_names(text, params)

    if text.startswith("("):
        groups = re.findall(r"\(([^()]*)\)", text)
        if not groups or re.sub(r"\(([^()]*)\)", "", text).strip():
            raise MethodIncompatibility(f"Cannot parse hypothesis {hypothesis!r}.")
    elif "=" in text and "," in text:
        # statsmodels / patsy spelling: "x1 = 0, x2 = x3" is a joint test.
        groups = [g.strip() for g in text.split(",")]
        if any(not g for g in groups):
            raise MethodIncompatibility(f"Cannot parse hypothesis {hypothesis!r}.")
    else:
        groups = [text]

    rows: List[np.ndarray] = []
    values: List[float] = []
    for group in groups:
        if "=" in group:
            try:
                g_rows, g_values = _parse_equality_chain(group, params)
            except _OmittedTerm:
                if skipped is None:
                    raise
                skipped.append(group.strip())
                continue
        else:
            # Stata's `test x1 x2`: every listed coefficient equals zero.
            g_rows, g_values = [], []
            for name in group.replace(",", " ").split():
                # `i.race` (Stata's testparm): every level of the factor
                shown = params.attrs.get("display", list(params.index))
                several = _factor_matches(name, [str(n) for n in shown])
                if len(several) < 2 or name in params.index:
                    try:
                        several = [_resolve_name(name, params, hypothesis)]
                    except _OmittedTerm:
                        if skipped is None:
                            raise
                        skipped.append(name)
                        continue
                for position in several:
                    row = np.zeros(len(params), dtype=float)
                    row[position] = 1.0
                    g_rows.append(row)
                    g_values.append(0.0)
        rows.extend(g_rows)
        values.extend(g_values)
    if not rows:
        if skipped:
            raise _OmittedTerm(
                f"Every restriction in {hypothesis!r} involves an omitted "
                f"term ({', '.join(skipped)}); nothing is left to test."
            )
        raise MethodIncompatibility(f"Cannot parse hypothesis {hypothesis!r}.")
    return np.vstack(rows), np.asarray(values, dtype=float)


def _restrictions_with_own_variance(meat: np.ndarray) -> List[int]:
    """Indices of the restrictions whose joint covariance has full rank.

    Restrictions enter by the largest variance left after those already in,
    which is the order in which Stata's ``test`` keeps them. The rest are
    exact combinations of these. The cut of 5e-12 of a restriction's own
    variance lies between rounding error in cluster variances (at most 1e-12)
    and the powers of a calendar year up to the cube (2e-11).
    """
    left = np.array(meat, dtype=float)
    own = np.diag(left).copy()
    open_rows = [i for i in range(len(own)) if own[i] > 0]
    kept: List[int] = []
    while open_rows:
        open_rows = [i for i in open_rows if left[i, i] > 5e-12 * own[i]]
        if not open_rows:
            break
        j = max(open_rows, key=lambda i: left[i, i])
        kept.append(j)
        open_rows.remove(j)
        left = left - np.outer(left[:, j], left[j]) / left[j, j]
    return sorted(kept)


def _independent_restrictions(
    R: np.ndarray, r: np.ndarray, hypothesis: str
) -> Tuple[np.ndarray, np.ndarray]:
    """Drop linearly dependent restrictions; refuse empty or inconsistent ones."""
    kept_rows: List[np.ndarray] = []
    kept_values: List[float] = []
    for row, value in zip(R, r):
        if not np.any(row):
            raise MethodIncompatibility(
                f"test({hypothesis!r}) contains a restriction with no "
                "coefficients (e.g. 'x1 = x1').",
            )
        candidate = np.vstack(kept_rows + [row])
        if _matrix_rank(candidate) > len(kept_rows):
            kept_rows.append(row)
            kept_values.append(float(value))
            continue
        augmented = np.column_stack([candidate, kept_values + [float(value)]])
        if _matrix_rank(augmented) > len(kept_rows):
            raise MethodIncompatibility(
                f"test({hypothesis!r}) contains inconsistent restrictions.",
            )
    return np.vstack(kept_rows), np.asarray(kept_values, dtype=float)
