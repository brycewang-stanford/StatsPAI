"""
Unified high-dimensional fixed-effects OLS estimator — ``sp.feols()``.

Mirrors R's ``fixest::feols`` and Stata's ``reghdfe`` top-level API:

    sp.feols("y ~ x1 + x2 | firm + year", data=df, cluster="firm")

Formula grammar
---------------
The pipe ``|`` separates regressors from absorbed fixed effects.

    "y ~ x1 + x2"                   → no FE, pure OLS (constant included)
    "y ~ x1 | firm"                 → firm FE absorbed
    "y ~ x1 + x2 | firm + year"     → two-way FE (firm, year)
    "y ~ x1 | firm + year + state"  → three-way FE

The same term grammar is accepted on **both** sides of ``|``:

    x            bare column
    c.x          explicit continuous marker
    i.f / i(f)   explicit categorical marker (base level omitted)
    C(f)         same as i.f (the patsy spelling ``sp.regress`` uses)
    a:b          interaction of a and b
    a*b          a + b + a:b (full factorial)
    f1^f2        interacted categorical — one group per level combination
    i.f#c.x      varying slope only        (Stata ``absorb(i.f#c.x)``)
    i.f##c.x     group intercepts + slope  (Stata ``absorb(i.f##c.x)``)
    f[[x]]       varying slope only        (fixest ``f[[x]]``)
    f[x]         group intercepts + slope  (fixest ``f[x]``)

Varying slopes
--------------
``i.f#c.x`` absorbs the columns ``x · 1[f = j]`` — one slope per level of
``f``, with no intercepts — matching Stata's ``#``. ``i.f##c.x`` also
absorbs the level dummies. Absorbing a slope term is equivalent by FWL to
putting the same columns on the right-hand side, and is verified against
``reghdfe`` in ``tests/test_hdfe_varying_slopes.py``.

A varying-slope term consumes ``G`` degrees of freedom (one per level),
not ``G - 1``: the slope columns do not contain the constant, so no level
is redundant against the intercept.

Anything else — arbitrary expressions such as ``np.log(x)`` or ``I(x**2)``
— is rejected with a message naming the offending term. Use ``sp.feols``
(pyfixest-backed) for the full Patsy/formulaic grammar.

Inference
---------
- Default: classical OLS SE (appropriate only when errors i.i.d.).
- ``cluster='firm'``: one-way cluster-robust (Liang-Zeger CR1).
- ``cluster=['firm', 'year']``: N-way CGM via inclusion-exclusion.
- ``cluster='firm', wild=True``: wild cluster bootstrap on top of CR1.

Returns a :class:`FEOLSResult` with coef / se / vcov / R²-within, plus
reference to the reusable ``Absorber`` (enables re-running on subsamples
or for event-study path estimation).
"""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass
from itertools import combinations
from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd

from .._deferred import stats
from .._input_validation import require_choice, weight_rule
from .._result_serialize import ResultProtocolMixin
from ..core._call_record import records_call
from ..core._collinear import uncorrelated_basis
from ..exceptions import DataInsufficient, MethodIncompatibility
from .hdfe import (
    Absorber,
    SlopeSpec,
    _factorize_multi,
    _reghdfe_kept_columns,
    absorb_ols,
    uncorrelated_design,
)


@dataclass
class FEOLSResult(ResultProtocolMixin):
    """Result of ``sp.feols()``.

    Attributes
    ----------
    params : pd.Series
        Coefficient estimates indexed by regressor name.
    std_errors : pd.Series
        Standard errors indexed by regressor name.
    vcov : np.ndarray
        Variance-covariance matrix of the coefficients, in ``params`` order;
        ``cov_params()`` returns it labelled.
    tvalues, pvalues : pd.Series
    conf_int_lower, conf_int_upper : pd.Series
    residuals : np.ndarray
        In-sample residuals (after FE absorption).
    fitted_within : np.ndarray
        Predicted values from X β (excludes FE contribution).
    n_obs : int
    n_singletons_dropped : int
    n_fe : List[int]
        Number of groups per absorbed FE dimension.
    dof_fe : int
        Degrees of freedom consumed by the FEs.
    df_resid : int
    r2_within : float
    r2, r2_a, r2_a_within : float
        R², adjusted R² and adjusted within R², as ``reghdfe``'s ``e(r2)``,
        ``e(r2_a)``, ``e(r2_a_within)``: the adjustment charges the absorbed
        fixed effects, including those nested in a cluster (``df_a_nested``).
    rss, tss : float
        Residual and total (around the mean) sums of squares.
    rmse : float
        ``sqrt(rss / (N - K - df_a - df_a_nested))`` (``e(rmse)``).
    df_a, df_a_nested : int
        ``reghdfe``'s ``e(df_a)`` (absorbed coefficients, excluding effects
        nested in a cluster) and ``e(df_a_nested)``.
    df_inference : float
        Degrees of freedom of the t reference distribution of ``pvalues`` /
        ``conf_int_*`` (``inf`` = normal). Clustered: ``min(G) - 1`` capped
        at the residual df, as ``reghdfe``'s ``e(df_r)``.
    se_type : str
        'iid' | 'cluster' | 'multiway_cluster' | 'wild_cluster'
    cluster_info : dict
        Metadata (cluster names, counts).
    formula : str
    absorber : Absorber
        Reusable absorber (includes ``keep_mask`` to subset rows).

    Examples
    --------
    >>> import statspai as sp
    >>> from statspai.panel.feols import feols
    >>> df = sp.mincer_wage_panel()
    >>> res = feols("log_wage ~ education + experience | period",
    ...             data=df, cluster="period")
    >>> type(res).__name__
    'FEOLSResult'
    >>> res.se_type
    'cluster'
    >>> bool(res.params["education"] > 0)
    True
    """

    params: pd.Series
    std_errors: pd.Series
    vcov: np.ndarray
    tvalues: pd.Series
    pvalues: pd.Series
    conf_int_lower: pd.Series
    conf_int_upper: pd.Series
    residuals: np.ndarray
    fitted_within: np.ndarray
    n_obs: int
    n_singletons_dropped: int
    n_fe: List[int]
    dof_fe: int
    df_resid: int
    r2_within: float
    se_type: str
    cluster_info: Dict[str, Any]
    formula: str
    absorber: Absorber
    converged: bool
    iters: int
    r2: float = float("nan")
    r2_a: float = float("nan")
    r2_a_within: float = float("nan")
    rss: float = float("nan")
    tss: float = float("nan")
    rmse: float = float("nan")
    df_inference: float = float("nan")
    iv_diagnostics: Optional[Dict[str, Any]] = None
    df_a: Optional[int] = None
    df_a_nested: int = 0
    #: Kish effective sizes of a weighted fit (``None`` without weights)
    weight_info: Optional[Dict[str, Any]] = None
    #: ``conf_int_*`` have level ``1 - alpha``
    alpha: float = 0.05

    @property
    def data_info(self) -> Dict[str, Any]:
        """Sample sizes and the reference-distribution df (postestimation)."""
        return {
            "nobs": int(self.n_obs),
            "df_resid": self.df_resid,
            "df_inference": self.df_inference,
        }

    def summary(self) -> str:
        lines: List[str] = []
        lines.append(f"FEOLS (reghdfe-style)  |  {self.formula}")
        lines.append("=" * max(60, len(self.formula) + 25))
        lines.append(
            f"Obs: {self.n_obs:,d}   Singletons dropped: {self.n_singletons_dropped:,d}"
        )
        lines.append(
            f"Absorbed FE: groups={self.n_fe}   dof_fe={self.dof_fe}   "
            f"df_resid={self.df_resid}"
        )
        lines.append(
            f"R² = {self.r2:.4f}   Adj. R² = {self.r2_a:.4f}   "
            f"R² (within) = {self.r2_within:.4f}   "
            f"Adj. R² (within) = {self.r2_a_within:.4f}"
        )
        ref = (
            "normal"
            if not np.isfinite(self.df_inference)
            else f"t({self.df_inference:g})"
        )
        lines.append(f"SE type: {self.se_type}   p-values / CIs: {ref}")
        iv = self.iv_diagnostics
        if iv:
            lines.append(
                f"2SLS  instrumented: {', '.join(iv['endogenous'])}   "
                f"excluded instruments: {', '.join(iv['excluded_instruments'])}"
            )
            lines.append(
                f"{iv['underid_test']} = {iv['kp_rk_lm']:.3f} "
                f"(chi2({iv['kp_rk_lm_df']}) p = {iv['kp_rk_lm_p']:.4f})   "
                f"Cragg-Donald F = {iv['cragg_donald_F']:.3f}   "
                f"KP rk Wald F = {iv['kp_rk_wald_F']:.3f}"
            )
            lines.append(
                f"Anderson-Rubin F = {iv['anderson_rubin_F']:.3f} "
                f"(p = {iv['anderson_rubin_F_p']:.4f})"
                + (
                    f"   {iv['overid_test']} = {iv['hansen_j']:.3f} "
                    f"(p = {iv['hansen_j_p']:.4f})"
                    if np.isfinite(iv["hansen_j"])
                    else ""
                )
            )
            fs = iv.get("first_stage") or {}
            if len(iv["endogenous"]) > 1 and all("sw_F" in fs.get(n, {}) for n in fs):
                lines.append(
                    "Sanderson-Windmeijer F: "
                    + "   ".join(
                        f"{n} = {fs[n]['sw_F']:.3f} (p = {fs[n]['sw_F_p']:.4f})"
                        for n in iv["endogenous"]
                    )
                )
        if self.cluster_info:
            lines.append(f"Cluster info: {self.cluster_info}")
        lines.append("-" * 60)
        lines.append(
            f"{'Variable':<20}{'Estimate':>12}{'Std.Err':>12}{'t':>8}{'p':>10}"
        )
        lines.append("-" * 60)
        for name in self.params.index:
            b = self.params[name]
            se = self.std_errors[name]
            t = self.tvalues[name]
            p = self.pvalues[name]
            stars = "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.10 else ""
            lines.append(f"{name:<20}{b:>12.4f}{se:>12.4f}{t:>8.2f}{p:>10.4f}  {stars}")
        lines.append("=" * 60)
        return "\n".join(lines)

    def __repr__(self) -> str:
        return self.summary()

    # Convenience: pandas-friendly attribute names
    @property
    def coef(self) -> pd.Series:
        return self.params

    @property
    def nobs(self) -> int:
        """Estimation-sample size (``e(N)``); alias of ``n_obs``."""
        return int(self.n_obs)

    @property
    def r2_adj(self) -> float:
        """Adjusted R-squared (``e(r2_a)``); alias of ``r2_a``."""
        return float(self.r2_a)

    def cov_params(self) -> pd.DataFrame:
        """Coefficient covariance labelled by regressor (``e(V)``).

        ``vcov`` stays the bare array other code indexes positionally; this
        is the same matrix with the regressor names on both axes.
        """
        names = list(self.params.index)
        return pd.DataFrame(np.asarray(self.vcov), index=names, columns=names)

    @property
    def se(self) -> pd.Series:
        return self.std_errors

    def fixef(self, absorb_constant: bool = True) -> Dict[str, pd.Series]:
        """Estimated absorbed fixed effects (Stata ``reghdfe, savefe``).

        One Series per absorbed term, indexed by its levels; an interaction
        is keyed ``"a^b"`` (however written) with a MultiIndex. Recovered
        exactly from the fitted values and normalised as ``reghdfe`` saves
        them: every effect after the first averages zero over the rows of
        each connected set it forms with the first. With
        ``absorb_constant=True`` (default) the first effect also carries the
        level, so ``x'b`` plus the row's effects is the
        fitted value. With ``False`` it averages zero too and the constant
        ``reghdfe`` prints as ``_cons`` (``ybar - xbar'b``) is in each
        Series' ``.attrs['constant']``: these are the variables
        ``absorb(name=var)`` saves. Available for OLS fits whose absorbed
        terms are factors (not slopes, no instruments).

        Examples
        --------
        >>> import numpy as np, pandas as pd
        >>> import statspai as sp
        >>> rng = np.random.default_rng(0)
        >>> d = pd.DataFrame({"g": rng.integers(0, 5, 200), "x": rng.normal(size=200)})
        >>> d["y"] = d.g + 0.5 * d.x + rng.normal(size=200)
        >>> fe = sp.hdfe_ols("y ~ x | g", data=d).fixef()["g"]
        >>> len(fe)
        5
        """
        from ._hdfe_fixef import fixef as _fixef

        return _fixef(self, absorb_constant=absorb_constant)


# ======================================================================
# Formula parsing
# ======================================================================

_FORMULA_RE = re.compile(
    r"""
    ^\s*(?P<lhs>[^\W\d]\w*)\s*~\s*               # y ~ (any identifier)
    (?P<rhs>[^|]*?)                                  # regressors
    (?:\|\s*(?P<fe>.*))?                             # optional | fe1 + fe2
    \s*$
    """,
    re.VERBOSE,
)

# Any Python identifier, so non-ASCII column names (``ln常规认知``) parse.
_NAME = r"[^\W\d]\w*"

_SUPPORTED_SYNTAX = (
    "supported term syntax (both sides of '|'):\n"
    "  x                bare column\n"
    "  c.x              explicit continuous marker\n"
    "  i.f  / i(f)      explicit categorical marker\n"
    "  C(f)             same as i.f (patsy spelling, as in sp.regress)\n"
    "  a:b              interaction of a and b\n"
    "  a*b              a + b + a:b (full factorial)\n"
    "  f1^f2            interacted categorical (combined group)\n"
    "  i.f#c.x          varying slope only      (Stata absorb(i.f#c.x))\n"
    "  i.f##c.x         group intercepts + slope (Stata absorb(i.f##c.x))\n"
    "  f[x]             group intercepts + slope (fixest f[x])\n"
    "  f[[x]]           varying slope only       (fixest f[[x]])"
)


@dataclass(frozen=True)
class _Atom:
    """One column reference inside an interaction, with its type marking."""

    name: str
    categorical: bool
    #: the level left out of a categorical atom written ``ib<k>.f``; ``None``
    #: leaves out the smallest level, as ``i.f`` does
    base: Optional[float] = None


@dataclass(frozen=True)
class _Term:
    """A single parsed formula term.

    ``kind='inter'`` covers bare columns, ``i.f``, ``a:b`` and ``f1^f2``
    uniformly: they are all interactions of one or more :class:`_Atom`.
    ``kind='slope'`` is a varying-slope term.
    """

    kind: str
    atoms: tuple = ()
    group: str = ""
    x: str = ""
    with_intercept: bool = False

    @property
    def columns(self) -> List[str]:
        if self.kind == "slope":
            return [self.group, self.x]
        return [a.name for a in self.atoms]

    @property
    def label(self) -> str:
        if self.kind == "slope":
            sep = "##" if self.with_intercept else "#"
            return f"i.{self.group}{sep}c.{self.x}"
        return ":".join(
            (
                (f"i.{a.name}" if a.base is None else f"ib{a.base:g}.{a.name}")
                if a.categorical
                else a.name
            )
            for a in self.atoms
        )

    @property
    def is_plain_name(self) -> bool:
        """True for a bare column name — the legacy-compatible fast path."""
        return (
            self.kind == "inter"
            and len(self.atoms) == 1
            and not self.atoms[0].categorical
        )


def _split_top(s: str, seps: str) -> List[str]:
    """Split ``s`` on any char in ``seps`` at bracket depth zero."""
    out: List[str] = []
    buf: List[str] = []
    depth = 0
    for ch in s:
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth -= 1
        if depth == 0 and ch in seps:
            out.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
    out.append("".join(buf))
    return [t.strip() for t in out]


def _parse_atom(tok: str, side: str) -> _Term:
    """Parse one indivisible term (no top-level ``+``, ``*`` or ``:``)."""
    t = tok.strip()

    # --- varying slopes -----------------------------------------------------
    # Stata: i.f#c.x / i.f##c.x  (and the reversed c.x#i.f / c.x##i.f)
    m = re.match(rf"^i\.({_NAME})(##|#)c\.({_NAME})$", t)
    if m:
        return _Term(
            kind="slope",
            group=m.group(1),
            x=m.group(3),
            with_intercept=(m.group(2) == "##"),
        )
    m = re.match(rf"^c\.({_NAME})(##|#)i\.({_NAME})$", t)
    if m:
        return _Term(
            kind="slope",
            group=m.group(3),
            x=m.group(1),
            with_intercept=(m.group(2) == "##"),
        )
    # fixest: f[[x]] = slope only, f[x] = intercepts + slope
    m = re.match(rf"^({_NAME})\[\[({_NAME})\]\]$", t)
    if m:
        return _Term(kind="slope", group=m.group(1), x=m.group(2), with_intercept=False)
    m = re.match(rf"^({_NAME})\[({_NAME})\]$", t)
    if m:
        return _Term(kind="slope", group=m.group(1), x=m.group(2), with_intercept=True)

    # --- interacted categoricals: f1^f2^f3 ----------------------------------
    if "^" in t:
        parts = _split_top(t, "^")
        atoms = []
        for p in parts:
            mm = re.match(rf"^(?:i\.)?({_NAME})$", p)
            if not mm:
                raise ValueError(
                    f"feols: cannot parse {p!r} inside the interacted term "
                    f"{t!r} on the {side} of '|'. Operands of '^' must be "
                    f"column names.\n{_SUPPORTED_SYNTAX}"
                )
            atoms.append(_Atom(mm.group(1), True))
        return _Term(kind="inter", atoms=tuple(atoms))

    # --- single atoms -------------------------------------------------------
    m = re.match(rf"^i\.({_NAME})$", t) or re.match(rf"^i\(\s*({_NAME})\s*\)$", t)
    if m:
        return _Term(kind="inter", atoms=(_Atom(m.group(1), True),))
    # patsy C(f) is i.f, so formulas written for sp.regress also run here;
    # C(f, Treatment(k)) / C(f, Treatment(reference=k)) is ib<k>.f
    m = re.match(rf"^C\(\s*({_NAME})\s*\)$", t)
    if m:
        return _Term(kind="inter", atoms=(_Atom(m.group(1), True),))
    m = re.match(
        rf"^C\(\s*({_NAME})\s*,\s*Treatment\(\s*(?:reference\s*=\s*)?"
        r"(-?\d+(?:\.\d+)?)\s*\)\s*\)$",
        t,
    )
    if m:
        if side != "left":
            raise ValueError(
                f"feols: {t!r} names a base level, which only a regressor has; "
                f"an absorbed factor is written C({m.group(1)}) or {m.group(1)}."
            )
        return _Term(kind="inter", atoms=(_Atom(m.group(1), True, float(m.group(2))),))
    m = re.match(rf"^ib(\d+(?:\.\d+)?)\.({_NAME})$", t)
    if m:
        if side != "left":
            raise ValueError(
                f"feols: {t!r} names a base level, which only a regressor has; "
                f"an absorbed factor is written i.{m.group(2)} or {m.group(2)}."
            )
        return _Term(kind="inter", atoms=(_Atom(m.group(2), True, float(m.group(1))),))
    m = re.match(rf"^c\.({_NAME})$", t)
    if m:
        return _Term(kind="inter", atoms=(_Atom(m.group(1), False),))
    m = re.match(rf"^({_NAME})$", t)
    if m:
        return _Term(kind="inter", atoms=(_Atom(m.group(1), False),))

    raise ValueError(
        f"feols: cannot parse the term {t!r} on the {side} of '|'.\n"
        f"{_SUPPORTED_SYNTAX}"
    )


def _parse_term(tok: str, side: str) -> List[_Term]:
    """Parse one ``+``-separated token, expanding ``*`` and ``:``."""
    t = tok.strip()

    # a*b*c -> all main effects and all interactions (R/Stata factorial).
    star = _split_top(t, "*")
    if len(star) > 1:
        if any(not p for p in star):
            raise ValueError(
                f"feols: malformed '*' interaction {t!r} on the {side} of "
                f"'|'.\n{_SUPPORTED_SYNTAX}"
            )
        base = [_parse_atom(p, side) for p in star]
        if any(b.kind == "slope" for b in base):
            raise ValueError(
                f"feols: '*' cannot combine varying-slope terms ({t!r} on the "
                f"{side} of '|'). Write the slope term as its own '+' term.\n"
                f"{_SUPPORTED_SYNTAX}"
            )
        out: List[_Term] = []
        for r in range(1, len(base) + 1):
            for combo in combinations(range(len(base)), r):
                atoms: tuple = sum((base[i].atoms for i in combo), ())
                out.append(_Term(kind="inter", atoms=atoms))
        return out

    # a:b -> a single interaction term
    colon = _split_top(t, ":")
    if len(colon) > 1:
        if any(not p for p in colon):
            raise ValueError(
                f"feols: malformed ':' interaction {t!r} on the {side} of "
                f"'|'.\n{_SUPPORTED_SYNTAX}"
            )
        parts = [_parse_atom(p, side) for p in colon]
        if any(p.kind == "slope" for p in parts):
            raise ValueError(
                f"feols: ':' cannot combine varying-slope terms ({t!r} on the "
                f"{side} of '|'). Write the slope term as its own '+' term.\n"
                f"{_SUPPORTED_SYNTAX}"
            )
        atoms = sum((p.atoms for p in parts), ())
        return [_Term(kind="inter", atoms=atoms)]

    return [_parse_atom(t, side)]


def _parse_side(s: str, side: str) -> List[_Term]:
    if not s.strip():
        return []
    terms: List[_Term] = []
    tokens = _split_top(s, "+")
    if any(not tok for tok in tokens):
        # An empty slot between '+' signs is a typo, not an empty side (an
        # entirely blank side short-circuits above). Do not silently drop it.
        raise ValueError(
            f"feols: dangling '+' in {s.strip()!r} on the {side} of '|'.\n"
            f"{_SUPPORTED_SYNTAX}"
        )
    for tok in tokens:
        if tok == "1":
            continue
        if tok == "0":
            raise ValueError(
                f"feols: '0' (suppress intercept) is not supported on the "
                f"{side} of '|'; the absorbed fixed effects already carry the "
                f"constant.\n{_SUPPORTED_SYNTAX}"
            )
        terms.extend(_parse_term(tok, side))
    return terms


def _split_iv(formula: str) -> tuple[str, Optional[str]]:
    """``"y ~ x | fe | d ~ z"`` -> (``"y ~ x | fe"``, ``"d ~ z"``)."""
    parts = _split_top(formula, "|")
    if len(parts) <= 2:
        return formula, None
    if len(parts) > 3 or "~" not in parts[2]:
        raise MethodIncompatibility(
            f"feols: could not parse formula {formula!r}. The IV form is "
            "'y ~ exog | fe1 + fe2 | endog ~ instruments' (use 1 for no "
            "exogenous regressors)."
        )
    rhs_exog = parts[0].split("~", 1)
    if len(rhs_exog) == 2 and rhs_exog[1].strip() in ("1", "0"):
        parts[0] = rhs_exog[0].strip() + " ~ "
    return f"{parts[0]} | {parts[1]}", parts[2]


def _parse_iv_part(iv: str) -> tuple[List[_Term], List[_Term]]:
    """``"d1 + d2 ~ z1 + z2 + z3"`` -> (endogenous terms, instrument terms)."""
    endog, _, inst = iv.partition("~")
    endog_terms = _parse_side(endog, "left")
    inst_terms = _parse_side(inst, "left")
    if not endog_terms or not inst_terms:
        raise MethodIncompatibility(f"feols: empty side in the IV part {iv!r}.")
    return endog_terms, inst_terms


def _parse_formula(formula: str) -> tuple[str, List[_Term], List[_Term]]:
    """Parse ``"y ~ rhs | fe"`` into a LHS name and two term lists.

    Both sides accept the same grammar (see ``_SUPPORTED_SYNTAX``). Bare
    column names parse to a single continuous :class:`_Atom` and are
    materialized through the legacy fast path, so plain formulas behave
    exactly as before.
    """
    m = _FORMULA_RE.match(formula)
    if not m:
        raise ValueError(
            f"feols: could not parse formula {formula!r}. Expected "
            f"'y ~ x1 + x2 | fe1 + fe2' with a single '~' and at most one "
            f"'|'.\n{_SUPPORTED_SYNTAX}"
        )
    lhs = m.group("lhs").strip()
    x_terms = _parse_side((m.group("rhs") or ""), "left")
    fe_terms = _parse_side((m.group("fe") or ""), "right")
    return lhs, x_terms, fe_terms


# ======================================================================
# Term materialization
# ======================================================================


def _dummies(
    values: pd.Series, drop_first: bool, base: Optional[float] = None
) -> tuple[np.ndarray, List[str]]:
    """Level indicators for ``values``, Stata-style (levels sorted, base first).

    ``base`` names the level to leave out instead of the smallest one
    (``ib<k>.f``); it has to be a level of the factor.
    """
    levels = sorted(pd.unique(values.dropna()), key=lambda v: (str(type(v)), v))
    if drop_first and base is not None:
        try:
            hit = [lv for lv in levels if float(lv) == float(base)]
        except (TypeError, ValueError):
            hit = []
        if not hit:
            raise ValueError(
                f"feols: base level {base:g} of ib{base:g}.{values.name} is not "
                f"a level of '{values.name}'."
            )
        levels = [lv for lv in levels if lv != hit[0]]
    elif drop_first:
        levels = levels[1:]
    cols = [(values == lv).to_numpy(dtype=np.float64) for lv in levels]
    names = [str(lv) for lv in levels]
    if not cols:
        return np.empty((len(values), 0)), []
    return np.column_stack(cols), names


def _materialize_rhs(
    df: pd.DataFrame, terms: List[_Term]
) -> tuple[np.ndarray, List[str]]:
    """Build the regressor matrix for the left side of ``|``.

    A bare column contributes itself. A categorical atom contributes
    base-omitted level indicators. An interaction multiplies its atoms
    together (expanding every categorical one). A varying-slope term
    contributes the same columns Stata's ``regress`` would build for
    ``i.f#c.x`` / ``i.f##c.x``.
    """
    # A text / category column read as a number would fit its codes as a
    # quantity; it has to be written i.f or C(f).
    from ..core.utils import refuse_label_columns

    refuse_label_columns(
        df,
        [
            a.name
            for t in terms
            if t.kind != "slope"
            for a in t.atoms
            if not a.categorical
        ]
        + [t.x for t in terms if t.kind == "slope"],
        function="hdfe_ols",
    )
    # Fast path: all bare names -> exactly the legacy behaviour.
    if terms and all(t.is_plain_name for t in terms):
        names = [t.atoms[0].name for t in terms]
        return df[names].to_numpy(dtype=np.float64), names

    blocks: List[np.ndarray] = []
    names_out: List[str] = []
    for t in terms:
        if t.kind == "slope":
            g = df[t.group]
            x = df[t.x].to_numpy(dtype=np.float64)
            if t.with_intercept:
                # Stata i.f##c.x == i.f (base omitted) + c.x + i.f#c.x (base
                # omitted): the base level's slope is carried by c.x.
                dm, lv = _dummies(g, drop_first=True)
                blocks.append(dm)
                names_out += [f"{t.group}::{v}" for v in lv]
                blocks.append(x.reshape(-1, 1))
                names_out.append(t.x)
                blocks.append(dm * x[:, None])
                names_out += [f"{t.group}::{v}#{t.x}" for v in lv]
            else:
                dm, lv = _dummies(g, drop_first=False)
                blocks.append(dm * x[:, None])
                names_out += [f"{t.group}::{v}#{t.x}" for v in lv]
            continue

        block = np.ones((len(df), 1))
        labels = [""]
        for atom in t.atoms:
            if atom.categorical:
                dm, lv = _dummies(df[atom.name], drop_first=True, base=atom.base)
                new_labels = [f"{atom.name}::{v}" for v in lv]
            else:
                dm = df[atom.name].to_numpy(dtype=np.float64).reshape(-1, 1)
                new_labels = [atom.name]
            # Column-wise (Khatri-Rao) product of what we have so far with
            # this atom's expansion.
            new_block = np.empty((len(df), block.shape[1] * dm.shape[1]))
            new_lab: List[str] = []
            k = 0
            for i in range(block.shape[1]):
                for j in range(dm.shape[1]):
                    new_block[:, k] = block[:, i] * dm[:, j]
                    k += 1
                    new_lab.append(
                        f"{labels[i]}:{new_labels[j]}" if labels[i] else new_labels[j]
                    )
            block, labels = new_block, new_lab
        blocks.append(block)
        names_out += labels

    if not blocks:
        return np.empty((len(df), 0)), []
    return np.column_stack(blocks), names_out


def _materialize_fe(
    df: pd.DataFrame, terms: List[_Term]
) -> tuple[Optional[np.ndarray], List[SlopeSpec], List[str]]:
    """Split absorbed terms into an FE label matrix and varying-slope specs.

    On the absorbed side every non-slope atom is categorical by
    construction — ``a:b`` and ``a^b`` both mean "one fixed effect per
    observed combination", matching ``fixest``'s ``fe1^fe2``.
    """
    fe_terms = [t for t in terms if t.kind != "slope"]
    slope_terms = [t for t in terms if t.kind == "slope"]

    fe_names = [t.label for t in fe_terms]
    fe_mat: Optional[np.ndarray]
    if not fe_terms:
        fe_mat = None
    elif all(len(t.atoms) == 1 for t in fe_terms):
        # Fast path: all single columns -> exactly the legacy behaviour.
        fe_mat = df[[t.atoms[0].name for t in fe_terms]].to_numpy()
        fe_names = [t.atoms[0].name for t in fe_terms]
    else:
        cols = []
        for t in fe_terms:
            if len(t.atoms) == 1:
                cols.append(df[t.atoms[0].name].to_numpy())
            else:
                # One absorbed group per distinct level combination. Uses
                # integer code combination, not string joining — see
                # hdfe._factorize_multi for why the latter is unsafe.
                cols.append(
                    _factorize_multi([df[a.name].to_numpy() for a in t.atoms])[0]
                )
        fe_mat = np.column_stack(cols)

    slopes = [
        SlopeSpec(
            group=df[t.group].to_numpy(),
            x=df[t.x].to_numpy(dtype=np.float64),
            with_intercept=t.with_intercept,
            name=t.label,
        )
        for t in slope_terms
    ]
    return fe_mat, slopes, fe_names


# ======================================================================
# feols
# ======================================================================


@records_call("hdfe_ols")
@weight_rule("hdfe_ols")
def feols(
    formula: str,
    data: pd.DataFrame,
    *,
    weights: Optional[Union[str, np.ndarray]] = None,
    cluster: Optional[Union[str, List[str]]] = None,
    se_type: Optional[str] = None,
    vce: Optional[str] = None,
    wild: bool = False,
    wild_n_boot: int = 999,
    wild_weight_type: str = "webb",
    wild_seed: Optional[int] = None,
    conley_lat: Optional[str] = None,
    conley_lon: Optional[str] = None,
    conley_cutoff: Optional[float] = None,
    conley_time: Optional[str] = None,
    conley_unit: Optional[str] = None,
    conley_lag: Optional[int] = None,
    conley_lag_cross: int = 0,
    conley_kernel: str = "uniform",
    conley_time_kernel: str = "bartlett",
    alpha: float = 0.05,
    drop_singletons: bool = True,
    tol: Optional[float] = None,
    maxiter: int = 10_000,
    df_inference: Optional[Union[str, float]] = None,
    absorb_dof: str = "reghdfe",
    weights_as: Optional[str] = None,
    cluster_df: Optional[str] = None,
) -> FEOLSResult:
    """reghdfe-style OLS with high-dimensional fixed effects.

    Parameters
    ----------
    formula : str
        ``"y ~ x1 + x2 | fe1 + fe2 + fe3"``. The ``| fe...`` part is
        optional. Both sides accept bare names, ``c.x`` / ``i.f``,
        ``a:b``, ``a*b``, ``f1^f2`` and the varying-slope forms
        ``i.f#c.x`` / ``i.f##c.x`` / ``f[[x]]`` / ``f[x]`` — see the
        module docstring for the full grammar. Any Python identifier is
        a column name, so non-ASCII names (``工资 ~ 暴露度``) work.

        A third part makes it 2SLS, Stata's ``ivreghdfe``:
        ``"y ~ exog | fe1 + fe2 | endog ~ z1 + z2"`` (``"y ~ 1 | ..."``
        without exogenous regressors). All variables are swept of the
        fixed effects by the same absorber, then 2SLS runs on the
        residuals; ``cluster=`` (one way), ``vce='robust'`` or iid SEs
        follow ``ivreg2``'s small-sample conventions, and
        ``result.iv_diagnostics`` carries the first-stage F tests, the
        Sanderson-Windmeijer conditional F and chi2 of each endogenous
        regressor (``first_stage[name]['sw_F']``), Kleibergen-Paap rk LM
        and Wald F, Cragg-Donald F, Anderson-Rubin test and Hansen J (all
        as ``ivreghdfe ..., first``).
    data : DataFrame
    weights : str or ndarray, optional
        Observation weights. Column name or raw array. Alone they are
        analytic weights (Stata ``[aw=]``).
    weights_as : {'analytic', 'sampling'}, optional
        What the weights are. ``'analytic'`` is what ``weights=`` alone
        already means, and saying so silences the warning about dispersed
        weights under the classical variance. ``'sampling'`` (Stata
        ``[pw=]``) needs ``cluster=``: this function has no
        heteroskedasticity-robust variance for a weighted fit, and
        refuses rather than report the classical one
        (``sp.feols(..., weights_as='sampling')`` has it).
        ``'frequency'`` is refused.
    cluster : str or list, optional
        One-way or multi-way cluster column(s).
    se_type : str, optional
        A label, not a switch: it never changes the variance, which is
        chosen by ``cluster=`` / ``wild=`` / ``vce=``. When given it must
        agree with what those options select, and a disagreeing value is
        refused: ``'iid'`` (none of them), ``'cluster'`` (one cluster
        column, also with ``vce='CR2'`` / ``'CR3'`` / ``'jackknife'``),
        ``'multiway_cluster'`` (several), ``'wild_cluster'``
        (``wild=True`` / ``vce='wild'``), ``'hc_robust'``
        (``vce='robust'`` / ``'hc1'`` / ``'hc0'``), ``'conley'``
        (``vce='conley'``); the spelling passed to ``vce=`` is accepted
        too. Leave it out and set the variance with ``vce=`` /
        ``cluster=``; ``result.se_type`` reports what was computed.
    vce : str, optional
        Canonical SE-menu keyword (matches ``sp.regress`` / ``sp.feols``):

        - ``"robust"`` / ``"hc1"`` — heteroskedasticity-robust on the
          FE-absorbed design with reghdfe's small-sample factor
          ``N/(N-k-df_a)``; matches Stata ``reghdfe ..., vce(robust)``.
        - ``"hc0"`` — no small-sample factor.
        - ``"CR2"`` / ``"CR3"`` / ``"jackknife"`` — Pustejovsky-Tipton (2018)
          bias-reduced cluster-robust (requires ``cluster=``, one-way). The
          adjustment includes the leverage of the absorbed effects, so it
          equals the regression on their dummies: Stata ``regress y x i.fe,
          vce(hc2 clustvar)`` and R ``clubSandwich::vcovCR`` for CR2, the
          delete-one-cluster refits for CR3. (Effects that are not nested in
          the clusters used to be left out, which made both too small.)
        - ``"conley"`` — Conley spatial HAC on the within design (requires
          ``conley_lat=/conley_lon=/conley_cutoff=``; Stata ``acreg`` planar
          distance convention).
        - ``"wild"`` — shorthand for ``wild=True`` (requires ``cluster=``).
    wild : bool, default False
        If True (and ``cluster`` is given), return wild-cluster-bootstrap
        p-values / CIs alongside classical cluster SE. Applied variable-
        by-variable. Only supported with a single cluster column.

        This is ``boottest``'s WCR bootstrap with the null imposed and the
        fixed effects **re-absorbed** in every draw (exactly, through
        ``2G`` sweeps of cluster-indicator columns done once). Running the
        bootstrap on already-demeaned data -- the quick "FWL" shortcut --
        is valid only when every absorbed effect is nested in the cluster;
        otherwise its bootstrap t distribution is too narrow (see
        ``panel/_wild_fe.py``; on 1.5 million rows with four FE groups and
        100 occupation clusters the shortcut gave p = 0.116 against 0.176).
        The cost is dominated by those ``2G`` sweeps plus the confidence-set
        inversion, not by the draws themselves (on a 230,000-row subsample
        99, 999 and 9,999 draws took 31, 29 and 35 seconds).
    wild_n_boot : int
        Bootstrap replications.
    wild_weight_type : {'rademacher', 'webb', 'mammen'}
    wild_seed : int, optional
    conley_lat, conley_lon : str, optional
        Coordinate columns (decimal degrees) for ``vce="conley"``.
    conley_cutoff : float, optional
        Conley distance cutoff in km for ``vce="conley"``.
    conley_time, conley_unit, conley_lag : optional
        Panel Conley: spatial + time HAC as Stata ``acreg ..., id() time()
        lag()`` with ``pfe1() pfe2()``. Pairs within a unit take the time
        kernel alone up to ``conley_lag`` periods; pairs of different units
        take the spatial kernel times the time kernel up to
        ``conley_lag_cross`` periods (``acreg``'s ``lagdist()``, default 0:
        contemporaneous only). All three must be given together. Without
        them the spatial kernel runs over every pair of rows, which on a
        panel treats a unit's own rows in different periods -- and every
        cross-period pair of neighbours -- as correlated; that warns.
    conley_lag_cross : int, default 0
        Time bandwidth for pairs of different units (``lagdist()``).
    conley_kernel : {'uniform', 'bartlett'}, default 'uniform'
        Spatial kernel (``acreg``'s ``bartlett`` option selects Bartlett).
    conley_time_kernel : {'bartlett', 'uniform'}, default 'bartlett'
        Time kernel of the panel variant (``acreg``'s ``hac`` is Bartlett,
        ``1 - |dt| / (lag + 1)``; without ``hac`` it is uniform).
    alpha : float
    drop_singletons : bool
    tol : float, optional
        Convergence tolerance of the absorber (largest change of a sweep,
        relative to the variable's scale). Default ``1e-8``, or ``1e-12``
        when a varying slope (``i.f#c.x`` / ``f[x]``) is absorbed: slope
        sweeps converge slowly, and at ``1e-8`` the SEs of a four-FE model
        with a quarter-specific slope were still 1e-5 away from reghdfe's
        (which converges at its own 1e-8), against 4e-8 at ``1e-12``.
        reghdfe's collinearity screen is derived from ``1e-8`` either way.
    maxiter : int
        Iteration cap of the absorber.
    df_inference : {None, 'resid', 'normal'} or float, optional
        Reference distribution of the p-values and confidence intervals.
        ``None`` (default) follows ``reghdfe``'s ``e(df_r)``: ``t(G - 1)``
        under clustering (``G`` = the smallest cluster count, capped at the
        residual df), ``t(N - K - df_a)`` otherwise. ``'resid'`` uses the
        residual df also under clustering (StatsPAI <= 1.32, close to the
        normal with many observations); ``'normal'`` the standard normal; a
        number that many degrees of freedom. The standard errors are the
        same in every case.
    absorb_dof : {'reghdfe', 'areg'}, default 'reghdfe'
        What the absorbed effects cost a clustered variance. ``'reghdfe'``
        does not charge an effect nested in the cluster variable.
        ``'areg'`` charges every absorbed level, as the dummy-variable
        regression and Stata's ``areg`` do; with ``drop_singletons=False``
        the slopes and standard errors are then those of
        ``sp.regress('y ~ x + C(g)')`` without building the dummies. OLS
        with one-way clustering only.
    cluster_df : {'min', 'per_term'}, optional
        Small-sample factor of a multi-way cluster variance (the
        inclusion-exclusion sum ``V_a + V_b - V_ab``). ``None`` (the
        default) is ``'min'``: every term is scaled by
        ``G_min/(G_min - 1)``, the smallest cluster count, which is what
        Stata ``reghdfe`` and R ``fixest`` (and so
        ``sp.feols(vcov={'CRV1': 'a + b'})``) report. ``'per_term'``
        scales each term by its own ``G/(G - 1)``, as R
        ``sandwich::vcovCL`` does (the default before 1.41). The two
        differ by a few percent with few clusters in one dimension;
        one-way clustering is the same either way. The choice is recorded
        in ``cluster_info['cluster_df']``. A variance with a negative
        eigenvalue (common when one dimension has few clusters) is repaired
        as ``reghdfe`` does it with ``'min'``. With ``'per_term'`` it is
        repaired as Stata's ``areg`` and ``xtreg, fe`` do with one absorbed
        effect, and as R ``fixest`` does with several. Explicit values apply to OLS
        with fixed effects only; without absorbed effects or with
        instruments the multi-way factor is per term.

        .. versionchanged:: 1.41
           The default for multi-way clustering is ``'min'`` (was
           ``'per_term'``; see MIGRATION.md).

    Returns
    -------
    FEOLSResult

    Examples
    --------
    Two-way fixed effects (firm and year) with cluster-robust SE. This
    function is exported at top level as :func:`statspai.hdfe_ols`.

    >>> import statspai as sp
    >>> import numpy as np, pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> firm_fe = rng.normal(0, 1, 40)
    >>> year_fe = rng.normal(0, 0.5, 6)
    >>> rows = []
    >>> for i in range(40):
    ...     for t in range(6):
    ...         educ = rng.normal(12, 2)
    ...         exper = rng.normal(10, 3)
    ...         lwage = (1.0 + 0.08 * educ + 0.02 * exper
    ...                  + firm_fe[i] + year_fe[t] + rng.normal(0, 0.3))
    ...         rows.append((i, t, lwage, educ, exper))
    >>> df = pd.DataFrame(rows, columns=['firm', 'year', 'lwage',
    ...                                  'educ', 'exper'])
    >>> res = sp.hdfe_ols("lwage ~ educ + exper | firm + year", data=df,
    ...                   cluster='firm')
    >>> sorted(res.coef.index.tolist())
    ['educ', 'exper']
    """
    require_choice(
        str(wild_weight_type).lower(),
        ("webb", "rademacher", "mammen"),
        argument="wild_weight_type",
        function="hdfe_ols",
    )
    # --- weights_as=: what the weights are ---------------------------------
    from ..core._agent_summary import resolve_weights_as

    weights_as = resolve_weights_as(
        weights_as,
        has_weights=weights is not None,
        native="analytic",
        entry="sp.hdfe_ols",
    )
    if weights_as == "sampling" and cluster is None:
        raise MethodIncompatibility(
            "hdfe_ols(weights_as='sampling') needs cluster=: a weighted fit "
            "here has the classical or the cluster-robust variance, and the "
            "classical one is wrong for sampling weights.",
            recovery_hint="Pass cluster=, or use sp.feols(..., "
            "weights_as='sampling'), which reports the "
            "heteroskedasticity-robust variance.",
            diagnostics={"weights_as": "sampling", "cluster": None},
        )

    # cluster_df=None is reghdfe's 'min' on the fixed-effects OLS path (the
    # default since 1.41; resolved at the fit below). The paths without
    # absorbed effects and with instruments keep their own per-term factor
    # and refuse only an explicit 'min'.
    _cluster_df_given = cluster_df is not None
    if cluster_df is None:
        cluster_df = "per_term"

    # --- canonical vce= keyword (matches sp.regress / sp.feols) -------------
    # One-way and multiway cluster spellings ("cluster firm",
    # "vce(cluster firm)", "cluster:firm", "cluster(firm)", "~firm", and a
    # bare "cluster" next to cluster=) mean cluster=, the default CR1.
    from ..core._vcov_spec import _bare_kind, cluster_from_vce
    from ..core._vcov_spellings import house_style_vce

    vce, cluster = cluster_from_vce(
        house_style_vce(vce), cluster, function="hdfe_ols", native=None, multiway=True
    )
    if _bare_kind(vce) == "cluster" and cluster is not None:
        vce = None
    _HC_VCE = {"robust": True, "hc_robust": True, "hc1": True, "hc0": False}
    _BR_VCE = {"cr2": 0.5, "cr3": 1.0, "jackknife": 1.0}
    _vce = _asked = vce.lower() if isinstance(vce, str) else None
    if _vce in ("wild", "wildbootstrap", "wild_cluster", "wcr", "boottest"):
        wild = True
        _vce = None
    if (
        _vce is not None
        and _vce not in _HC_VCE
        and _vce not in _BR_VCE
        and (_vce != "conley")
    ):
        raise MethodIncompatibility(
            f"hdfe_ols vce={vce!r} not recognised; use 'robust'/'hc1'/'hc0', "
            "'CR2'/'CR3'/'jackknife', 'conley', or 'wild'.",
            recovery_hint=(
                "For cluster-robust SEs pass cluster='<column>' or "
                "vce='cluster <column>'."
            ),
            diagnostics={"vce": repr(vce)},
        )
    if _vce is not None and weights is not None:
        raise MethodIncompatibility(
            f"hdfe_ols vce={vce!r} does not support weights= — the extended "
            "SE menu is unweighted.",
            recovery_hint=(
                "For a weighted heteroskedasticity-robust variance use "
                "sp.feols(formula, data, vcov='HC1', weights='<column>'); "
                "for weighted cluster-robust standard errors pass cluster= "
                "without vce=."
                if _vce in _HC_VCE
                else "Pass cluster= without vce= for weighted CR1 standard "
                "errors, or drop weights=."
            ),
            diagnostics={"vce": repr(vce), "weights": True},
        )
    # Options that contradict each other used to be resolved silently, one
    # of them winning while the result still named the other.
    if _vce in _HC_VCE and cluster is not None:
        raise MethodIncompatibility(
            f"hdfe_ols: vce={vce!r} and cluster= were both given; the "
            "heteroskedasticity-robust variance would drop the clustering.",
            recovery_hint="Pass cluster= alone for cluster-robust standard "
            f"errors, or vce={vce!r} alone.",
            diagnostics={"vce": vce, "cluster": cluster},
        )
    if wild and cluster is None:
        raise MethodIncompatibility(
            "hdfe_ols: the wild cluster bootstrap (wild=True / vce='wild') "
            "needs cluster='<column>'.",
            recovery_hint="Pass the cluster column, or drop wild=.",
        )
    if se_type is not None:
        _n_cl = (
            0 if cluster is None else (1 if isinstance(cluster, str) else len(cluster))
        )
        _implied = (
            "wild_cluster"
            if wild
            else {0: "iid", 1: "cluster"}.get(_n_cl, "multiway_cluster")
        )
        _agree = {_implied}
        if _vce in _HC_VCE:
            _implied = "hc_robust"
            _agree = {_implied, _vce}
        elif _vce == "conley":
            _implied = "conley"
            _agree = {_implied}
        elif _vce in _BR_VCE:
            _agree = {_implied, _vce}
        _as_vce = _asked is not None and str(se_type).lower() == _asked
        if se_type not in _agree and not _as_vce:
            # se_type is a label, not a switch: the variance is chosen by
            # cluster= / wild= / vce=
            raise MethodIncompatibility(
                f"hdfe_ols: se_type={se_type!r} does not describe the "
                "requested variance ("
                + (f"vce={vce!r}, " if _vce is not None else "")
                + f"{_implied!r}).",
                recovery_hint="Drop se_type= (it is inferred), and choose "
                "the variance with cluster=, wild= or vce= ('robust' for "
                "heteroskedasticity-robust standard errors).",
                diagnostics={"se_type": se_type, "implied": _implied},
            )
    if _vce in _BR_VCE and (cluster is None or not isinstance(cluster, str)):
        raise ValueError(
            f"hdfe_ols vce={vce!r} requires cluster='<one column>' (one-way)."
        )
    if _vce == "conley" and (
        conley_lat is None or conley_lon is None or conley_cutoff is None
    ):
        raise ValueError(
            "hdfe_ols vce='conley' requires conley_lat=, conley_lon= and "
            "conley_cutoff= (km)."
        )
    if _vce == "conley" and (
        conley_kernel not in ("uniform", "bartlett")
        or conley_time_kernel not in ("uniform", "bartlett")
    ):
        raise MethodIncompatibility(
            f"hdfe_ols: conley_kernel={conley_kernel!r} / conley_time_kernel="
            f"{conley_time_kernel!r}; each must be 'uniform' or 'bartlett'.",
            recovery_hint="conley_kernel='bartlett' is acreg's bartlett option.",
        )
    _conley_panel = [conley_time, conley_unit, conley_lag]
    if _vce == "conley" and any(v is not None for v in _conley_panel):
        if any(v is None for v in _conley_panel):
            raise MethodIncompatibility(
                "hdfe_ols panel Conley needs conley_time=, conley_unit= and "
                "conley_lag= together.",
            )

    base_formula, iv_part = _split_iv(formula)
    lhs, x_terms, fe_terms = _parse_formula(base_formula)
    collinear_tol = None
    if tol is None:
        tol = 1e-12 if any(t.kind == "slope" for t in fe_terms) else 1e-8
        collinear_tol = 1e-8
    endog_terms: List[_Term] = []
    inst_terms: List[_Term] = []
    if iv_part is not None:
        endog_terms, inst_terms = _parse_iv_part(iv_part)
        if not fe_terms:
            raise MethodIncompatibility(
                "hdfe_ols with an IV part needs at least one absorbed fixed "
                "effect ('y ~ x | fe | d ~ z'); use sp.ivreg without FEs."
            )
        if wild or (_vce is not None and _vce not in ("robust", "hc1")):
            raise MethodIncompatibility(
                "hdfe_ols with an IV part supports cluster= or vce='robust' only."
            )
    x_vars = [c for t in x_terms for c in t.columns]
    fe_vars = [t.label for t in fe_terms]

    # Collect all columns (y, x's, fe's, cluster, weight)
    cols = (
        [lhs]
        + x_vars
        + [c for t in endog_terms + inst_terms for c in t.columns]
        + [c for t in fe_terms for c in t.columns]
    )
    if _vce == "conley":
        # Coordinates ride along the same dropna so they stay row-aligned.
        cols += [conley_lat, conley_lon]
        cols += [c for c in (conley_time, conley_unit) if c is not None]
    if cluster is not None:
        cluster_names = [cluster] if isinstance(cluster, str) else list(cluster)
        cols += cluster_names
    else:
        cluster_names = []
    w_col = None
    if isinstance(weights, str):
        cols.append(weights)
        w_col = weights

    raw_w = None
    frame = data[list(dict.fromkeys(cols))]
    if weights is not None and w_col is None:
        raw_w = np.asarray(weights, dtype=np.float64).ravel()
        if raw_w.size == len(data):
            # by position, and a missing weight drops the row like a missing
            # value of a weight column
            w_col = "_statspai_weights"
            frame = frame.assign(**{w_col: raw_w})
    df = frame.dropna().copy()
    if len(df) == 0:
        raise ValueError(
            "No non-missing rows remaining after dropna."
        )  # pragma: no cover

    w_arr = None
    if w_col is not None:
        w_arr = df[w_col].to_numpy(dtype=np.float64)
    elif raw_w is not None:
        if raw_w.size != len(df):
            raise ValueError(
                "weights array length must match the input data or the "
                f"post-dropna sample; got {raw_w.size}, expected {len(data)} "
                f"or {len(df)}."
            )
        w_arr = raw_w
    if w_arr is not None and (not np.isfinite(w_arr).all() or (w_arr < 0).any()):
        # with absorbed effects a negative weight used to surface as "every
        # regressor is collinear with the fixed effects"
        raise MethodIncompatibility(
            "hdfe_ols: weights must be finite and non-negative.",
            recovery_hint="Drop or fix the rows with a negative or infinite " "weight.",
            diagnostics={"n_negative": int((w_arr < 0).sum())},
        )
    if w_arr is not None and (w_arr == 0).any():
        # A row of weight zero is not in the sample (Stata, fixest); counting
        # it made N, the degrees of freedom and the cluster count too large.
        if not (w_arr > 0).any():
            raise MethodIncompatibility(
                "hdfe_ols: every weight is zero.",
                recovery_hint="Pass weights with positive total mass.",
            )
        df, w_arr = df[w_arr > 0].copy(), w_arr[w_arr > 0]
    _require_two_clusters(df, cluster_names)

    y_arr = df[lhs].to_numpy(dtype=np.float64)
    if not x_terms:
        # Pure absorption (predict y from FE only) — trivial. Fit a constant.
        X_arr = np.ones((len(df), 1))
        x_names = ["_const"]
    else:
        X_arr, x_names = _materialize_rhs(df, x_terms)

    if fe_terms:
        fe_mat, slope_specs, fe_vars = _materialize_fe(df, fe_terms)
    else:
        fe_mat, slope_specs = None, []
        # No FE -> fall back to plain OLS/WLS with intercept.
        if not x_terms:
            raise ValueError(
                "Need at least one regressor or one FE."
            )  # pragma: no cover
        if _vce is not None:
            raise ValueError(
                f"hdfe_ols vce={vce!r} needs at least one absorbed fixed "
                "effect; use sp.regress for the no-FE SE menu."
            )
        if cluster_df != "per_term":
            raise MethodIncompatibility(
                "hdfe_ols: cluster_df= applies with absorbed fixed effects; "
                "without them use sp.regress / sp.feols.",
                recovery_hint="Drop cluster_df=, or add a '| fe' part.",
            )
        return _ols_no_fe(
            df, lhs, X_arr, x_names, w_arr, cluster_names, alpha, formula, df_inference
        )

    if iv_part is not None:
        from ._hdfe_iv import hdfe_iv

        # the exogenous regressors are the X_arr built above (not rebuilt:
        # an extra N x k copy at census scale)
        exog_arr, exog_names = (
            (X_arr, x_names) if x_terms else (np.empty((len(df), 0)), [])
        )
        if absorb_dof != "reghdfe":
            raise MethodIncompatibility(
                "hdfe_ols: absorb_dof='areg' is defined for OLS; the IV "
                "path follows ivreghdfe.",
                recovery_hint="Drop absorb_dof=, or fit without instruments.",
            )
        if cluster_df != "per_term":
            raise MethodIncompatibility(
                "hdfe_ols: cluster_df= is implemented for OLS with fixed "
                "effects; the IV path keeps its own multi-way factor.",
                recovery_hint="Drop cluster_df=, or fit without instruments.",
            )
        endog_arr, endog_names = _materialize_rhs(df, endog_terms)
        inst_arr, inst_names = _materialize_rhs(df, inst_terms)
        return hdfe_iv(
            df=df,
            lhs=lhs,
            exog=exog_arr,
            exog_names=exog_names,
            endog=endog_arr,
            endog_names=endog_names,
            inst=inst_arr,
            inst_names=inst_names,
            fe_mat=fe_mat,
            slope_specs=slope_specs,
            fe_names=fe_vars,
            cluster_names=cluster_names,
            vce=_vce,
            weights=w_arr,
            alpha=alpha,
            drop_singletons=drop_singletons,
            tol=tol,
            maxiter=maxiter,
            formula=formula,
            df_inference=df_inference,
        )

    cluster_arr = None
    if cluster_names:
        cluster_arr = [df[c].to_numpy() for c in cluster_names]
        if len(cluster_arr) == 1:
            cluster_arr = cluster_arr[0]

    if not _cluster_df_given and isinstance(cluster_arr, list) and len(cluster_arr) > 1:
        # Since 1.41: reghdfe / fixest's G_min/(G_min-1) on every term.
        cluster_df = "min"
    result = absorb_ols(
        y=y_arr,
        X=X_arr,
        fe=fe_mat,
        weights=w_arr,
        cluster=cluster_arr,
        drop_singletons=drop_singletons,
        tol=tol,
        maxiter=maxiter,
        return_absorber=True,
        slopes=slope_specs,
        collinear_tol=collinear_tol,
        absorb_dof=absorb_dof,
        cluster_df=cluster_df,
    )

    coef = pd.Series(result["coef"], index=x_names, name="coef")
    se = pd.Series(result["se"], index=x_names, name="std_err")
    vcov = result["vcov"]
    omitted = [x_names[j] for j in result.get("omitted", [])]
    if omitted:
        warnings.warn(
            "hdfe_ols: omitted because of collinearity with the absorbed "
            f"fixed effects or other regressors: {omitted} (reghdfe's rule; "
            "their coefficients are reported as NaN).",
            UserWarning,
            stacklevel=2,
        )

    df_resid = result["df_resid"]
    n_kept = int(result["n"])
    p_kept = len(x_names) - len(omitted)
    n_fe_levels = list(result["n_fe"])
    nested_mask = list(result.get("nested_fe_in_cluster", []))
    if cluster_names and any(nested_mask):
        # reghdfe: e(df_a) drops the FEs nested in a cluster (plus the
        # constant's nested_adj); r2_a / rmse charge them again in full
        # through df_a_nested.
        df_a = int(result["dof_fe_cluster"]) - 1
        df_a_nested = int(sum(g for g, is_n in zip(n_fe_levels, nested_mask) if is_n))
    else:
        df_a = int(result["dof_fe"])
        df_a_nested = 0
    df_r_fit = n_kept - p_kept - df_a - df_a_nested
    y_kept = y_arr[result["absorber"].keep_mask]
    w_kept = None if w_arr is None else w_arr[result["absorber"].keep_mask]
    y_bar = float(np.average(y_kept, weights=w_kept))
    tss = float(np.sum((y_kept - y_bar) ** 2 * (1.0 if w_kept is None else w_kept)))
    rss = float(result["rss"])
    tss_within = float(result["tss_within"])
    r2 = 1.0 - rss / tss if tss > 0 else float("nan")
    if df_r_fit > 0 and tss > 0:
        r2_a = 1.0 - (rss / df_r_fit) / (tss / (n_kept - 1))
        r2_a_within = (
            1.0 - (rss / df_r_fit) / (tss_within / (df_r_fit + p_kept))
            if tss_within > 0
            else float("nan")
        )
        rmse = float(np.sqrt(rss / df_r_fit))
    else:
        r2_a = r2_a_within = rmse = float("nan")
    n_clusters = []
    if cluster_names:
        # reghdfe, fixest: a cluster whose rows were all singletons is gone
        df_kept = df.iloc[result["absorber"].keep_mask]
        _require_two_clusters(df_kept, cluster_names)
        n_clusters = [int(df_kept[c].nunique()) for c in cluster_names]
        df_cluster = float(min(min(n_clusters) - 1, n_kept - p_kept - df_a))
    else:
        df_cluster = float(df_resid)
    df_t = _resolve_df_inference(df_inference, df_cluster, float(df_resid))
    t_crit = stats.t.ppf(1 - alpha / 2, df_t)
    t_stats = coef / se.replace(0, np.nan)
    pvals = pd.Series(
        2 * stats.t.sf(np.abs(t_stats.fillna(0)), df_t),
        index=x_names,
    )
    pvals[coef.isna() | se.isna()] = np.nan
    ci_lo = coef - t_crit * se
    ci_hi = coef + t_crit * se

    # Inferred SE type
    if se_type is None:
        if cluster_names:
            se_type = "cluster" if len(cluster_names) == 1 else "multiway_cluster"
        else:
            se_type = "iid"
    cluster_info = {}
    if cluster_names:
        nested_fe_mask = list(result.get("nested_fe_in_cluster", []))
        nested_fe = [
            name for name, is_nested in zip(fe_vars, nested_fe_mask) if is_nested
        ]
        cluster_info = {
            "cluster": cluster_names,
            "n_clusters": n_clusters,
            "dof_fe_cluster": int(result.get("dof_fe_cluster", result["dof_fe"])),
            "nested_fe": nested_fe,
        }
        if len(cluster_names) > 1:
            cluster_info["cluster_df"] = cluster_df
        if len(cluster_names) == 1:
            from ..core._agent_summary import warn_if_clusters_unequal

            cluster_info["n_clusters_effective"] = warn_if_clusters_unequal(
                df_kept[cluster_names[0]], cluster_names[0]
            )
            if len(X_arr) == len(df):
                from ..core._agent_summary import warn_if_few_ever_treated

                _few = warn_if_few_ever_treated(
                    X_arr, x_names, df[cluster_names[0]], cluster_names[0]
                )
                if _few:
                    cluster_info["few_treated_clusters"] = _few

    # Optional wild bootstrap
    if wild and cluster_names:
        if len(cluster_names) > 1:
            raise NotImplementedError(  # pragma: no cover
                "Wild cluster bootstrap with multi-way clustering is not yet supported."
            )
        if w_arr is not None:
            raise MethodIncompatibility(
                "hdfe_ols(wild=True) does not support weights yet.",
                recovery_hint="Drop weights= or use the analytic cluster SEs.",
                diagnostics={"weights": True, "wild": True},
            )
        from ._wild_fe import wild_cluster_fe

        # boottest's WCR bootstrap on the absorbed model. The bootstrap
        # outcomes are re-demeaned inside wild_cluster_fe: skipping that step
        # (running the bootstrap on already-demeaned data) is only valid when
        # every absorbed effect is nested in the cluster.
        ab = result["absorber"]
        mask = ab.keep_mask
        df_sub = df.iloc[mask].reset_index(drop=True)
        yw = ab.demean(
            df_sub[lhs].to_numpy(dtype=np.float64), copy=True, already_masked=True
        )
        X_sub = _materialize_rhs(df_sub, x_terms)[0]
        Xw = ab.demean(X_sub, copy=True, already_masked=True)
        kept_names = [nm for nm in x_names if nm not in omitted]
        kept_at = [x_names.index(nm) for nm in kept_names]
        X_sub, Xw = X_sub[:, kept_at], Xw[:, kept_at]
        cl_w = df_sub[cluster_names[0]].to_numpy()

        def _demean(v: np.ndarray) -> np.ndarray:
            _ret: np.ndarray = ab.demean(v, copy=True, already_masked=True)
            return _ret

        p_wild: Dict[str, float] = {}
        ci_wild: Dict[str, tuple] = {}
        wild_meta: Dict[str, Any] = {}
        for i, name in enumerate(kept_names):
            X_i, at, unit = Xw, i, 1.0
            # Close regressors: the tested one comes last and is cleared of
            # the others, which rescales its coefficient and nothing else.
            order = [j for j in range(len(kept_names)) if j != i] + [i]
            turned = uncorrelated_design(ab, X_sub[:, order], Xw[:, order])
            if turned is not None:
                X_i, at, unit = turned[0], len(order) - 1, float(turned[1][-1, -1])
            res_w = wild_cluster_fe(
                _demean,
                yw,
                X_i,
                cl_w,
                at,
                n_boot=wild_n_boot,
                weight_type=wild_weight_type,
                seed=wild_seed,
                alpha=alpha,
            )
            p_wild[name] = res_w["p_boot"]
            lo_w, hi_w = res_w["ci_boot"]
            ci_wild[name] = (
                min(lo_w * unit, hi_w * unit),
                max(lo_w * unit, hi_w * unit),
            )
            wild_meta = {k: res_w[k] for k in ("n_boot", "enumerated", "weight_type")}
        cluster_info["wild_method"] = "WCR (null imposed, FE re-absorbed; boottest)"
        cluster_info.update({f"wild_{k}": v for k, v in wild_meta.items()})
        cluster_info["wild_p"] = p_wild
        cluster_info["wild_ci"] = ci_wild
        se_type = "wild_cluster"

    # --- extended vce menu on the FE-absorbed (within) design ---------------
    # HC (reghdfe convention), CR2/CR3/jackknife (clubSandwich plm), Conley
    # (acreg planar). Same verified estimators as sp.regress / sp.feols /
    # sp.panel — computed on the absorber's within-transformed design.
    if _vce is not None:
        from ..inference._psd import se_from_vcov
        from ..inference.jackknife import conley_vcov_matrix, cr_vcov_matrix

        ab = result["absorber"]
        mask = ab.keep_mask
        df_sub = df.iloc[mask].reset_index(drop=True)
        yw = ab.demean(
            df_sub[lhs].to_numpy(dtype=np.float64), copy=True, already_masked=True
        )
        X_sub = _materialize_rhs(df_sub, x_terms)[0]
        Xw = ab.demean(X_sub, copy=True, already_masked=True)
        # the omitted regressors would make the bread singular
        kept_x = [j for j, nm in enumerate(x_names) if nm not in omitted]
        Xw = Xw[:, kept_x]
        n_w, k_w = Xw.shape
        turned = uncorrelated_design(ab, X_sub[:, kept_x], Xw)
        if turned is not None:
            Xw = turned[0]

        if _vce in _HC_VCE:
            bread = np.linalg.inv(Xw.T @ Xw)
            e_w = yw - Xw @ (bread @ (Xw.T @ yw))
            meat = (Xw * e_w[:, None]).T @ (Xw * e_w[:, None])
            vc = bread @ meat @ bread
            if _HC_VCE[_vce]:  # HC1 with reghdfe's N/(N - k - df_a) factor
                vc = vc * (n_w / df_resid)
            vcov = vc
            se_type = f"hc_robust ({_vce}, reghdfe N/(N-k-df_a))"
            df_infer = df_resid
        elif _vce in _BR_VCE:
            codes = pd.Categorical(df_sub[cluster]).codes
            # small_sample=False is clubSandwich's convention. The absorbed
            # effects' own leverage goes into the adjustment.
            from ..inference._absorbed_hat import terms_of_absorber

            vcov = cr_vcov_matrix(
                Xw,
                yw,
                codes,
                power=_BR_VCE[_vce],
                small_sample=False,
                absorbed=(terms_of_absorber(ab), None),
            )
            n_cl = int(codes.max()) + 1
            se_type = {
                "cr2": "CR2 cluster-robust (clubSandwich, Pustejovsky-Tipton)",
                "cr3": "CR3 cluster-robust (clubSandwich jackknife-type)",
                "jackknife": "CR3 cluster-robust (clubSandwich jackknife-type)",
            }[_vce]
            cluster_info = {"cluster": [cluster], "n_clusters": [n_cl]}
            df_infer = n_cl - 1
        elif conley_time is not None:  # panel Conley, acreg pfe1/pfe2
            from ..inference.conley import _spatiotemporal_meat

            u_codes, _u = pd.factorize(df_sub[conley_unit])
            t_raw = pd.to_numeric(df_sub[conley_time], errors="coerce").to_numpy(float)
            if np.any(~np.isfinite(t_raw)) or np.any(t_raw != np.round(t_raw)):
                raise MethodIncompatibility("conley_time must be integer periods.")
            t_codes = (t_raw - t_raw.min()).astype(np.int64)
            if pd.Series(list(zip(u_codes, t_codes))).duplicated().any():
                raise MethodIncompatibility(
                    "conley_unit x conley_time does not uniquely index the rows."
                )
            lat_v = df_sub[conley_lat].to_numpy(dtype=np.float64)
            lon_v = df_sub[conley_lon].to_numpy(dtype=np.float64)
            per_unit = pd.DataFrame({"u": u_codes, "a": lat_v, "o": lon_v})
            if (per_unit.groupby("u")[["a", "o"]].nunique() > 1).any().any():
                raise MethodIncompatibility(
                    "conley: a unit's coordinates must be constant over time."
                )
            bread = np.linalg.inv(Xw.T @ Xw)
            e_w = yw - Xw @ (bread @ (Xw.T @ yw))
            meat = _spatiotemporal_meat(
                Xw * e_w[:, None],
                lat_v,
                lon_v,
                u_codes.astype(np.int64),
                t_codes,
                int(u_codes.max()) + 1,
                int(t_codes.max()) + 1,
                float(conley_cutoff),
                conley_kernel,
                conley_time_kernel,
                int(conley_lag),
                int(conley_lag_cross),
                "planar",
            )
            vcov = bread @ meat @ bread
            vcov = 0.5 * (vcov + vcov.T)
            se_type = (
                f"Conley spatial + time HAC (acreg planar, {conley_cutoff} km, "
                f"lag {conley_lag}, cross-unit lag {conley_lag_cross})"
            )
            df_infer = n_w - k_w
        else:  # conley, spatial only
            lat_v = df_sub[conley_lat].to_numpy(dtype=np.float64)
            lon_v = df_sub[conley_lon].to_numpy(dtype=np.float64)
            if pd.DataFrame({"a": lat_v, "o": lon_v}).duplicated().any():
                warnings.warn(
                    "hdfe_ols vce='conley': rows share coordinates (a panel?). "
                    "The spatial kernel runs over every pair of rows, so a "
                    "unit's own rows in different periods count as correlated. "
                    "For a panel pass conley_time=, conley_unit= and "
                    "conley_lag= (Stata acreg's id() time() lag()).",
                    UserWarning,
                    stacklevel=2,
                )
            if conley_kernel == "uniform":
                vcov = conley_vcov_matrix(
                    Xw,
                    yw,
                    lat_v,
                    lon_v,
                    float(conley_cutoff),
                )
            else:
                # Bartlett spatial kernel (acreg ..., bartlett). Through
                # 1.41 this path ignored conley_kernel and returned the
                # uniform-kernel SEs. Every row is its own location, as
                # in sp.conley's planar cross-section.
                from ..inference.conley import _spatiotemporal_meat

                bread = np.linalg.inv(Xw.T @ Xw)
                e_w = yw - Xw @ (bread @ (Xw.T @ yw))
                meat = _spatiotemporal_meat(
                    Xw * e_w[:, None],
                    lat_v,
                    lon_v,
                    np.arange(n_w, dtype=np.int64),
                    np.zeros(n_w, dtype=np.int64),
                    n_w,
                    1,
                    float(conley_cutoff),
                    conley_kernel,
                    conley_time_kernel,
                    0,
                    0,
                    "planar",
                )
                vcov = bread @ meat @ bread
                vcov = 0.5 * (vcov + vcov.T)
            se_type = (
                f"Conley spatial HAC (acreg planar, {conley_kernel}, "
                f"{conley_cutoff} km)"
                if conley_kernel != "uniform"
                else f"Conley spatial HAC (acreg planar, {conley_cutoff} km)"
            )
            df_infer = n_w - k_w
        if turned is not None:
            vcov = turned[1] @ vcov @ turned[1].T
        if omitted:
            full = np.full((len(x_names), len(x_names)), np.nan)
            full[np.ix_(kept_x, kept_x)] = vcov
            vcov = full
        if df_inference is not None:
            df_infer = _resolve_df_inference(df_inference, df_infer, df_infer)
        df_t = float(df_infer)

        if _vce == "conley":
            # Kernel-weighted HAC is not PSD by construction; a negative
            # variance is estimator failure, not rounding, so it must not be
            # clamped to 0 (see inference/_psd.py).
            kept_v = vcov[np.ix_(kept_x, kept_x)]
            se = pd.Series(
                se_from_vcov(kept_v, [x_names[j] for j in kept_x], estimator=se_type),
                index=[x_names[j] for j in kept_x],
                name="std_err",
            ).reindex(x_names)
        else:
            se = pd.Series(
                np.sqrt(np.maximum(np.diag(vcov), 0)), index=x_names, name="std_err"
            )
        t_crit = stats.t.ppf(1 - alpha / 2, df_infer)
        t_stats = coef / se.replace(0, np.nan)
        pvals = pd.Series(
            2 * stats.t.sf(np.abs(t_stats.fillna(0)), df_infer),
            index=x_names,
        )
        pvals[coef.isna() | se.isna()] = np.nan
        ci_lo = coef - t_crit * se
        ci_hi = coef + t_crit * se

    weight_info: Optional[Dict[str, Any]] = None
    if w_kept is not None:
        from ..core._agent_summary import note_weight_diagnostics

        weight_info = {}
        _kind = {"iid": "classical", "cluster": "cluster"}.get(se_type, "other")
        _one_way = _kind == "cluster" and len(cluster_names) == 1
        note_weight_diagnostics(
            weight_info,
            w_kept,
            _kind,
            entry="sp.hdfe_ols",
            robust_option="cluster=",
            # 'sampling' alone is refused here (no robust variance for a
            # weighted fit), so the hint does not offer it on its own.
            offers_weights_as=False,
            classical_reading=(
                "analytic weights (Stata [aw=]; weights_as='analytic' says "
                "so and silences this warning)"
            ),
            cluster_keys=(
                df[cluster_names[0]].to_numpy()[result["absorber"].keep_mask]
                if _one_way
                else None
            ),
            cluster=cluster_names[0] if _one_way else None,
            weights_as=weights_as,
        )

    out = FEOLSResult(
        params=coef,
        std_errors=se,
        vcov=vcov,
        tvalues=_reported_t(t_stats, coef, se),
        pvalues=pvals,
        conf_int_lower=ci_lo,
        conf_int_upper=ci_hi,
        residuals=result["resid"],
        fitted_within=result["fitted_within"],
        n_obs=result["n"],
        n_singletons_dropped=result["n_singletons_dropped"],
        n_fe=result["n_fe"],
        dof_fe=result["dof_fe"],
        df_resid=df_resid,
        r2_within=result["r2_within"],
        se_type=se_type,
        cluster_info=cluster_info,
        formula=formula,
        absorber=result["absorber"],
        converged=result["converged"],
        iters=result["iters"],
        r2=r2,
        r2_a=r2_a,
        r2_a_within=r2_a_within,
        rss=rss,
        tss=tss,
        rmse=rmse,
        df_inference=float(df_t),
        df_a=df_a,
        df_a_nested=df_a_nested,
        weight_info=weight_info,
        alpha=alpha,
    )
    if fe_terms and not slope_specs:
        # the absorbed effects themselves, for out.fixef() (reghdfe savefe)
        from ._hdfe_fixef import attach as _attach_fixef

        _attach_fixef(
            out,
            df,
            result["absorber"].keep_mask,
            [t for t in fe_terms if t.kind != "slope"],
            y_arr,
            X_arr,
            np.asarray(result["coef"], dtype=float),
            result["resid"],
            w_arr,
        )
    from ..core._design_guardrails import check_design

    check_design(
        out,
        data,
        formula=formula,
        entry="sp.hdfe_ols",
        cluster=cluster_names or None,
        vcov=vce if vce is not None else se_type,
        weights=weights if isinstance(weights, str) else None,
    )
    return out


def _require_two_clusters(df: pd.DataFrame, cluster_names: List[str]) -> None:
    """Refuse a cluster column with one value in the estimation sample.

    The cluster score then sums to zero by the normal equations and the
    "variance" is rounding error (standard errors of 5e-16, missing p-values).
    """
    for c in cluster_names:
        if df[c].nunique() < 2:
            raise DataInsufficient(
                f"hdfe_ols: cluster column {c!r} has a single value in the "
                "estimation sample; a cluster-robust variance needs at "
                "least two clusters.",
                recovery_hint="Cluster on a variable with more than one "
                "value, or drop cluster=.",
                diagnostics={"cluster": c, "n_clusters": int(df[c].nunique())},
            )


def _reported_t(t: pd.Series, coef: pd.Series, se: pd.Series) -> pd.Series:
    """t statistics with 0 where there is none, NaN where the SE is NaN.

    A NaN standard error of an estimated coefficient means its variance came
    out negative (two-way clustering, Conley): t = 0 with p = 1 would read as
    a test that was run.
    """
    return t.fillna(0.0).mask(se.isna() & coef.notna())


def _resolve_df_inference(
    spec: Optional[Union[str, float]], default: float, resid: float
) -> float:
    """Reference-distribution df for ``df_inference=`` (``inf`` = normal)."""
    if spec is None:
        return float(default)
    if isinstance(spec, str):
        key = spec.lower()
        if key in ("resid", "residual", "df_resid"):
            return float(resid)
        if key in ("normal", "z", "asymptotic"):
            return float("inf")
        if key in ("cluster", "reghdfe", "auto"):
            return float(default)
        raise MethodIncompatibility(
            f"df_inference={spec!r} not recognised; use None, 'resid', "
            "'normal' or a positive number."
        )
    val = float(spec)
    if not val > 0:
        raise MethodIncompatibility(f"df_inference must be positive; got {spec!r}.")
    return val


# ======================================================================
# Fallback: no-FE path
# ======================================================================


def _ols_no_fe(
    df: pd.DataFrame,
    lhs: str,
    X_arr: np.ndarray,
    x_names: List[str],
    weights: Optional[np.ndarray],
    cluster_names: List[str],
    alpha: float,
    formula: str,
    df_inference: Optional[Union[str, float]] = None,
) -> FEOLSResult:
    """Plain OLS/WLS with intercept when no FE is absorbed."""
    y = df[lhs].to_numpy(dtype=np.float64)
    names_full = ["_const"] + list(x_names)
    n = len(df)

    w = None if weights is None else np.asarray(weights, dtype=np.float64).ravel()
    if w is not None:
        if w.size != n:
            raise ValueError(f"weights length {w.size} does not match n={n}.")
        if not np.all(np.isfinite(w)) or np.any(w < 0):
            raise ValueError("weights must be finite and non-negative.")
        if float(w.sum()) <= 0:
            raise ValueError("weights must have positive total mass.")

    # Collinear regressors are omitted in formula order, as with absorbed
    # effects; solving with them in returned rounding noise as coefficients.
    centre = np.average(X_arr, axis=0, weights=w)
    centred = X_arr - centre
    kept_x = _reghdfe_kept_columns(X_arr, centred, w, 1e-8)
    omitted = [x_names[j] for j in range(len(x_names)) if j not in set(kept_x)]
    if omitted:
        warnings.warn(
            "hdfe_ols: omitted because of collinearity with the constant or "
            f"other regressors: {omitted} (their coefficients are reported "
            "as NaN).",
            UserWarning,
            stacklevel=3,
        )
    # The regression is solved on deviations from the means and its intercept
    # moved back at the end: with a mean of 1e5 and a spread of 1 the raw
    # cross-product left five digits of the slopes.
    # Regressors close to collinear are made uncorrelated on top of that.
    slopes = centred[:, kept_x]
    basis = uncorrelated_basis(slopes, w)
    X = np.column_stack([np.ones(n), slopes if basis is None else slopes @ basis])
    names = ["_const"] + [x_names[j] for j in kept_x]
    k = X.shape[1]

    if w is None:
        XtX = X.T @ X
        Xty = X.T @ y
    else:
        XtX = X.T @ (X * w[:, None])
        Xty = X.T @ (y * w)
    XtX_inv = np.linalg.inv(XtX)
    coef = XtX_inv @ Xty
    resid = y - X @ coef
    df_resid = n - k
    ss_res_w = float((resid**2).sum()) if w is None else float((w * resid**2).sum())
    sigma2 = ss_res_w / df_resid

    if cluster_names:
        cl = (
            df[cluster_names[0]].to_numpy()
            if len(cluster_names) == 1
            else [df[c].to_numpy() for c in cluster_names]
        )
        if w is None:
            from ..inference.multiway_cluster import multiway_cluster_vcov

            vcov = multiway_cluster_vcov(X, resid, cl, df_adjust=True, n_params=k)
        else:
            from .hdfe import _cluster_sandwich

            vcov = _cluster_sandwich(
                X,
                resid,
                coef,
                XtX_inv,
                cl,
                df_resid=df_resid,
                weights=w,
                n_absorbed=k,
            )
        se_type = "cluster" if len(cluster_names) == 1 else "multiway_cluster"
    else:
        vcov = sigma2 * XtX_inv
        se_type = "iid"

    back = np.eye(k)
    back[0, 1:] = -centre[kept_x]
    if basis is not None:
        back[:, 1:] = back[:, 1:] @ basis
    fitted, coef, vcov = X @ coef, back @ coef, back @ vcov @ back.T
    se = np.sqrt(np.maximum(np.diag(vcov), 0.0))
    t_stats = coef / np.where(se > 0, se, np.nan)
    if cluster_names:
        # regress, vce(cluster): t(G - 1), G the smallest cluster count
        g_min = min(int(pd.Series(df[c]).nunique()) for c in cluster_names)
        df_default = float(min(g_min - 1, df_resid))
    else:
        df_default = float(df_resid)
    df_t = _resolve_df_inference(df_inference, df_default, float(df_resid))
    t_crit = stats.t.ppf(1 - alpha / 2, df_t)
    pvals = 2 * stats.t.sf(np.abs(np.nan_to_num(t_stats)), df_t)
    pvals[np.isnan(se)] = np.nan

    if w is None:
        y_bar = y.mean()
        ss_res = float((resid**2).sum())
        ss_tot = float(((y - y_bar) ** 2).sum())
    else:
        y_bar = float(np.average(y, weights=w))
        ss_res = float((w * resid**2).sum())
        ss_tot = float((w * (y - y_bar) ** 2).sum())
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan
    r2_a = 1 - (ss_res / df_resid) / (ss_tot / (n - 1)) if ss_tot > 0 else np.nan

    # Minimal Absorber stub (identity) — returned in the ``absorber``
    # field for API symmetry when the user asks for a no-FE regression.
    class _Identity:
        keep_mask = np.ones(n, dtype=bool)
        n_kept = n
        n_dropped = 0
        n_fe: list = []

    ab = _Identity()

    def _full(v: np.ndarray) -> pd.Series:
        return pd.Series(v, index=names).reindex(names_full)

    return FEOLSResult(
        params=_full(coef),
        std_errors=_full(se),
        vcov=pd.DataFrame(vcov, index=names, columns=names)
        .reindex(index=names_full, columns=names_full)
        .to_numpy(),
        tvalues=_reported_t(_full(t_stats), _full(coef), _full(se)),
        pvalues=_full(pvals),
        conf_int_lower=_full(coef - t_crit * se),
        conf_int_upper=_full(coef + t_crit * se),
        residuals=resid,
        fitted_within=fitted,
        n_obs=n,
        n_singletons_dropped=0,
        n_fe=[],
        dof_fe=0,
        df_resid=df_resid,
        r2_within=r2,
        se_type=se_type,
        cluster_info={"cluster": cluster_names} if cluster_names else {},
        formula=formula,
        absorber=ab,  # type: ignore[arg-type]
        converged=True,
        iters=0,
        r2=r2,
        r2_a=r2_a,
        r2_a_within=r2_a,
        rss=ss_res,
        tss=ss_tot,
        rmse=float(np.sqrt(ss_res / df_resid)),
        df_inference=df_t,
        alpha=alpha,
    )


hdfe_ols = feols  # alias for top-level namespace export (avoids collision
# with the pyfixest-backed ``sp.feols`` wrapper).


__all__ = ["feols", "hdfe_ols", "FEOLSResult"]
