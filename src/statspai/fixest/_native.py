"""StatsPAI's own engine behind ``sp.feols`` / ``sp.fepois`` (``backend='auto'``).

``sp.feols`` and ``sp.fepois`` reached R ``fixest``'s numbers through
pyfixest, an optional dependency, and paid its fixed cost on every call.
The native fit (``sp.fast.feols`` / ``sp.fast.fepois`` on the optional
Rust kernels or their NumPy fallback) computes the same estimator with
fixest's small-sample conventions. This module decides, per call, whether
the native fit can answer it exactly as the delegate would, runs it, and
reports it in the delegate's result layout.

A call is native when every part of it is something the native fit
implements: ``lhs ~ x1 + ... | fe1 + ...`` with numeric regressors,
``i(factor[, var], ref=...)`` dummies, ``C(factor)`` /
``C(factor, Treatment(ref))`` terms and their interaction with one numeric
column (``C(factor):x`` / ``x:C(factor)``), and plain fixed-effect columns, ``vcov`` in iid / hetero / one-way CRV1, no
``ssc=`` except a dict one (see :func:`_normalize_ssc`) with iid / hetero /
one-way CRV1 on ``sp.feols`` (not the IV form) and ``sp.fepois``
(``plan(ssc_ok=True)``), no extra pyfixest keywords. Rows with a missing value in a used
column are dropped first, as fixest does. Anything else goes to pyfixest;
:func:`plan` says why. The native fit refuses regressors that are absorbed
or collinear; the wrapper then refits without them when the dependence is
exact and hands nearly collinear designs to pyfixest.
"""

from __future__ import annotations

import functools
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple, TypeVar, Union, cast

import numpy as np
import pandas as pd

from ..core._joint_wald import wald_or_drop
from ..core._projection import recentre
from ..core.results import EconometricResults
from ..fast._validation import EXACT_EIG
from ._basis import NEAR_EIG, Basis, two_stages
from ._panel_hac import PanelHAC, covariance, is_panel_hac, read_request

_F = TypeVar("_F", bound=Callable[..., Any])

_NAME = re.compile(r"[^\W\d]\w*\Z")
# fixest's i(factor, ref=v) / i(factor, var, ref=v), with an explicit
# scalar reference level (event-study dummies).
_I_TERM = re.compile(
    r"i\(\s*([^\W\d]\w*)\s*(?:,\s*([^\W\d]\w*)\s*)?,\s*ref\s*=\s*"
    r"(-?\d+|\"[^\"]*\"|'[^']*')\s*\)\Z"
)


#: ``C(factor)`` / ``C(factor, Treatment(ref))``: indicators for every level
#: but the reference (the first level, or ``ref``): formulaic's treatment
#: coding, what the delegate builds for the same term. Stata's ``i.year``
#: and ``ib2003.year`` translate to these.
_C_FACTOR = (
    r"C\(\s*([^\W\d]\w*)\s*"
    r"(?:,\s*Treatment\(\s*(-?\d+|\"[^\"]*\"|'[^']*')\s*\)\s*)?\)"
)
_C_TERM = re.compile(rf"^{_C_FACTOR}\Z")
#: ``C(factor):x`` / ``x:C(factor)``: the factor interacted with a numeric
#: column (Stata ``i.year#c.x``, and the interaction of ``c.x##i.year``).
_C_BY_VAR = re.compile(rf"^(?P<c>{_C_FACTOR})\s*:\s*(?P<v>[^\W\d]\w*)\Z")
_VAR_BY_C = re.compile(rf"^(?P<v>[^\W\d]\w*)\s*:\s*(?P<c>{_C_FACTOR})\Z")
#: ``a:b`` / ``a*b`` of two numeric or Boolean columns: their product.
_VAR_BY_VAR = re.compile(r"^(?P<a>[^\W\d]\w*)\s*(?P<op>[:*])\s*(?P<b>[^\W\d]\w*)\Z")


@dataclass
class Product:
    """``a:b``: the product of two numeric or Boolean columns."""

    a: str
    b: str

    @property
    def label(self) -> str:
        return f"{self.a}:{self.b}"


_Term = Union[str, "ITerm", Product]


@dataclass
class ITerm:
    """An ``i(factor[, var], ref=...)`` or ``C(factor)`` term of the formula."""

    factor: str
    var: Optional[str]
    ref: str
    #: ``C(factor)``: the reference is the first level and a dummy is
    #: reported as ``C(factor)[T.level]``
    categorical: bool = False
    #: ``C(...)`` as written (``C(year, Treatment(2003))``): the prefix of
    #: the reported names
    label: str = ""
    #: ``x:C(factor)``: the numeric column is written first
    var_first: bool = False
    #: an interaction whose numeric column is not itself a regressor keeps
    #: every level (``C(year)[2000]:w``), as formulaic codes it
    full: bool = False


def _c_term(text: str, factor: str, ref: Optional[str], var: Optional[str]) -> ITerm:
    return ITerm(
        factor,
        var,
        "" if ref is None else ref.strip("\"'"),
        categorical=True,
        label=" ".join(text.split()),
    )


_HETERO = ("hetero", "hc1", "robust")


@dataclass
class Plan:
    """A call the native fit can answer, in its own terms."""

    lhs: str
    rhs: List[str]
    fe: List[str]
    vcov: str  # 'iid' | 'hc1' | 'cr1'
    cluster: Optional[Union[str, List[str]]]  # a list: two-way clustering
    weights: Optional[str]
    drop_singletons: bool
    data: pd.DataFrame
    n_missing: int
    #: internal dummy-column name -> reported name (``rel::-3``)
    renames: Dict[str, str] = field(default_factory=dict)
    #: IV: endogenous regressors and their excluded instruments
    endog: List[str] = field(default_factory=list)
    instr: List[str] = field(default_factory=list)
    #: fixest small-sample switches (``sp.feols`` OLS and ``sp.fepois``);
    #: None = defaults
    ssc: Optional[Dict[str, Any]] = None
    #: Driscoll-Kraay / Newey-West (``vcov`` is then 'iid', the variance the
    #: engine computes before :mod:`._panel_hac` replaces it)
    hac: Optional[PanelHAC] = None
    #: eigenvalue below which the fit refuses a near dependence, and the
    #: coordinates that answer the refusal (:mod:`._basis`)
    near_eig: float = NEAR_EIG
    basis: Optional[Basis] = None

    def restore(
        self, beta: np.ndarray, V: np.ndarray, extra: int = 0
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Coefficients and covariance of the regressors the user named."""
        if self.basis is None:
            return beta, V
        k = len(beta) - extra
        out = np.concatenate([self.basis.coef(beta[:k]), beta[k:]])
        return out, self.basis.vcov(V, extra)

    @property
    def formula(self) -> str:
        rhs = " + ".join(self.rhs) if self.rhs else "1"
        if self.fe:
            return f"{self.lhs} ~ {rhs} | {' + '.join(self.fe)}"
        return f"{self.lhs} ~ 1 + {rhs}" if self.rhs else f"{self.lhs} ~ 1"

    @property
    def vcov_label(self) -> str:
        if self.hac is not None:
            return "HAC"
        return {"iid": "iid", "hc1": "hetero", "cr1": "CRV"}[self.vcov]

    @property
    def vcov_detail(self) -> str:
        if self.hac is not None:
            return self.hac.label
        return {"iid": "iid", "hc1": "hetero", "cr1": "CRV1"}[self.vcov]


def _split_formula(
    fml: Any,
) -> Optional[Tuple[str, List[_Term], List[str]]]:
    if not isinstance(fml, str) or fml.count("~") != 1 or fml.count("|") > 1:
        return None
    lhs, rest = (s.strip() for s in fml.split("~"))
    rhs_s, _, fe_s = rest.partition("|")
    tokens = [t.strip() for t in rhs_s.split("+")]
    fe = [t.strip() for t in fe_s.split("+")] if fe_s.strip() else []
    if not _NAME.match(lhs) or any(not t for t in tokens + fe):
        return None
    if fe_s and not fe_s.strip():
        return None
    if any(_VAR_BY_VAR.match(t) and "*" in t for t in tokens):
        # a*b is a + b + a:b; a main effect also written on its own
        # appears once
        spelled: List[str] = []
        for t in tokens:
            star = _VAR_BY_VAR.match(t)
            if star and star.group("op") == "*":
                a, b = star.group("a"), star.group("b")
                spelled += [a, b, f"{a}:{b}"]
            else:
                spelled.append(t)
        tokens = list(dict.fromkeys(spelled))
    rhs: List[_Term] = []
    for t in tokens:
        if t == "1":
            continue
        m = _I_TERM.match(t)
        vv = _VAR_BY_VAR.match(t)
        c = _C_TERM.match(t)
        cv = _C_BY_VAR.match(t) or _VAR_BY_C.match(t)
        if m:
            rhs.append(ITerm(m.group(1), m.group(2), m.group(3).strip("\"'")))
        elif c:
            rhs.append(_c_term(t, c.group(1), c.group(2), None))
        elif cv:
            inner = _C_TERM.match(cv.group("c").strip())
            if inner is None:
                return None
            term = _c_term(cv.group("c"), inner.group(1), inner.group(2), cv.group("v"))
            term.var_first = t.lstrip().startswith(cv.group("v"))
            rhs.append(term)
        elif _NAME.match(t):
            rhs.append(t)
        elif vv and vv.group("a") != vv.group("b"):
            rhs.append(Product(vv.group("a"), vv.group("b")))
        else:
            return None
    if not rhs or any(not _NAME.match(t) for t in fe):
        return None
    plain = [t for t in rhs if isinstance(t, str)]
    names = [lhs] + plain + fe
    if len(set(names)) != len(names):
        return None
    pairs = [frozenset((t.a, t.b)) for t in rhs if isinstance(t, Product)]
    if len(set(pairs)) != len(pairs):
        return None  # a:b and b:a
    labels = [
        (item.label, item.var)
        for item in rhs
        if isinstance(item, ITerm) and item.categorical
    ]
    if len(set(labels)) != len(labels):
        return None  # the same factor term twice
    for item in rhs:
        if isinstance(item, ITerm) and item.categorical and item.var is not None:
            # Reduced coding only when the numeric column is a regressor on
            # its own; otherwise every level has its own slope.
            item.full = item.var not in plain
    # Main effects before interactions, each group in the order written:
    # the column order formulaic gives the design matrix.
    rhs.sort(
        key=lambda item: int(
            isinstance(item, Product)
            or (isinstance(item, ITerm) and item.categorical and item.var is not None)
        )
    )
    return lhs, rhs, fe


_MULTI = re.compile(r"\b(sw|csw|sw0|csw0|mvsw)\b\(.+\)")


def _split_top(text: str, sep: str) -> List[str]:
    """Split on ``sep`` outside parentheses."""
    out: List[str] = []
    depth = 0
    cur: List[str] = []
    for ch in text:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        elif ch == sep and depth == 0:
            out.append("".join(cur).strip())
            cur = []
            continue
        cur.append(ch)
    out.append("".join(cur).strip())
    return out


def _expand_first(formula: str) -> Optional[List[str]]:
    m = _MULTI.search(formula)
    if not m:
        return None
    kind = m.group(1)
    start = formula.index("(", m.start()) + 1
    depth, pos = 1, start
    while depth:
        if formula[pos] == "(":
            depth += 1
        elif formula[pos] == ")":
            depth -= 1
        pos += 1
    args = _split_top(formula[start : pos - 1], ",")
    if kind == "mvsw":
        import itertools

        args = [
            " + ".join(c)
            for r in range(1, len(args) + 1)
            for c in itertools.combinations(args, r)
        ]
    elif kind in ("csw", "csw0"):
        args = [" + ".join(args[: i + 1]) for i in range(len(args))]
    if kind in ("sw0", "csw0", "mvsw"):
        args = ["1", *args]
    call = formula[m.start() : pos]
    return [formula.replace(call, a) for a in args]


def expand_multiple(fml: Any) -> Optional[List[str]]:
    """The models of a multiple-estimation formula, in the delegate's order.

    Several outcomes (``y1 + y2 ~ ...``) and ``sw`` / ``sw0`` / ``csw`` /
    ``csw0`` / ``mvsw`` expand left to right, depth first, as pyfixest (and
    fixest) do; the models are then grouped by their fixed-effects part in
    order of first appearance, the order pyfixest fits and lists them in.
    A fixed-effects part of ``0`` / ``1`` is dropped. ``None`` without
    multiple-estimation syntax.
    """
    if not isinstance(fml, str) or "~" not in fml:
        return None
    lhs, rhs = (t.strip() for t in fml.split("~", 1))
    deps = _split_top(lhs, "+")
    formula = f"sw({', '.join(deps)}) ~ {rhs}" if len(deps) > 1 else fml
    if len(deps) == 1 and not _MULTI.search(formula):
        return None

    def expand(f: str) -> List[str]:
        first = _expand_first(f)
        return [f] if first is None else [g for h in first for g in expand(h)]

    groups: Dict[Optional[str], List[str]] = {}
    for f in expand(formula):
        parts = [t.strip() for t in f.split("|")]
        fe = next((t for t in parts[1:] if "~" not in t), None)
        if fe in ("0", "1"):
            parts = [t for t in parts if t not in ("0", "1")]
            fe = None
        groups.setdefault(fe, []).append(" | ".join(parts))
    return [f for fs in groups.values() for f in fs]


def _split_iv(
    fml: Any,
) -> Optional[Tuple[str, List[str], List[str], List[str], List[str]]]:
    """``y ~ x | fe | d ~ z`` -> (lhs, exog, fe, endog, instruments)."""
    if not isinstance(fml, str) or fml.count("|") != 2 or fml.count("~") != 2:
        return None
    head, fe_s, iv_s = fml.split("|")
    if head.count("~") != 1 or iv_s.count("~") != 1:
        return None
    lhs, exog_s = (t.strip() for t in head.split("~"))
    endog_s, instr_s = iv_s.split("~")

    def names(text: str, allow_one: bool = False) -> Optional[List[str]]:
        toks = [t.strip() for t in text.split("+")]
        if any(not t for t in toks):
            return None
        toks = [t for t in toks if not (allow_one and t == "1")]
        return toks if all(_NAME.match(t) for t in toks) else None

    exog = names(exog_s, allow_one=True)
    fe = names(fe_s)
    endog = names(endog_s)
    instr = names(instr_s)
    if not _NAME.match(lhs) or exog is None or not fe or not endog or not instr:
        return None
    if len(instr) < len(endog):
        return None
    every = [lhs] + exog + fe + endog + instr
    if len(set(every)) != len(every):
        return None
    return lhs, exog, fe, endog, instr


def _base_columns(rhs: List[_Term]) -> List[str]:
    out: List[str] = []
    for t in rhs:
        if isinstance(t, str):
            cols = [t]
        elif isinstance(t, Product):
            cols = [t.a, t.b]
        else:
            cols = [t.factor] + ([t.var] if t.var else [])
        out += [c for c in cols if c not in out]
    return out


#: Marks an interaction that keeps every level of its factor.
_NO_REFERENCE = object()


def _expand_i_terms(
    rhs: List[_Term], work: pd.DataFrame
) -> Union[str, Tuple[List[str], Dict[str, np.ndarray], Dict[str, str]]]:
    """Dummy columns for the ``i()`` terms and products, in formula order.

    Levels are sorted and the reference level left out, as the delegate
    reports them; a dummy is named ``factor::level`` (``factor::level:var``
    for an interaction).
    """
    names: List[str] = []
    cols: Dict[str, np.ndarray] = {}
    renames: Dict[str, str] = {}
    for t in rhs:
        if isinstance(t, str):
            names.append(t)
            continue
        if isinstance(t, Product):
            internal = f"__i{len(renames)}__"
            cols[internal] = work[t.a].to_numpy(dtype=np.float64) * work[t.b].to_numpy(
                dtype=np.float64
            )
            renames[internal] = t.label
            names.append(internal)
            continue
        f = work[t.factor]
        if pd.api.types.is_bool_dtype(f) or not (
            pd.api.types.is_integer_dtype(f)
            or pd.api.types.is_object_dtype(f)
            or pd.api.types.is_string_dtype(f)
        ):
            return f"i({t.factor}) on a column of dtype {f.dtype}"
        values = f.to_numpy()
        codes, levels = pd.factorize(values, sort=True)
        level_list = list(levels)
        ref: Any
        if t.categorical and t.full:
            if not level_list:
                return f"C({t.factor}) on a column with no values"
            ref = _NO_REFERENCE
        elif t.categorical and t.ref == "":
            if not level_list:
                return f"C({t.factor}) on a column with no values"
            ref = level_list[0]
        elif t.categorical:
            try:
                ref = int(t.ref) if pd.api.types.is_integer_dtype(f) else t.ref
            except ValueError:
                return f"{t.label} on an integer column"
            if ref not in level_list:
                return f"{t.label}: reference level {t.ref} not in the data"
        else:
            try:
                ref = int(t.ref) if pd.api.types.is_integer_dtype(f) else t.ref
            except ValueError:
                return f"i({t.factor}, ref={t.ref}) on an integer column"
            if ref not in level_list:
                return f"i({t.factor}): reference level {t.ref} not in the data"
        var = work[t.var].to_numpy(dtype=np.float64) if t.var else None
        for j, lev in enumerate(level_list):
            if ref is not _NO_REFERENCE and lev == ref:
                continue
            internal = f"__i{len(renames)}__"
            col = (codes == j).astype(np.float64)
            cols[internal] = col * var if var is not None else col
            if t.categorical:
                level = f"{t.label}[{lev}]" if t.full else f"{t.label}[T.{lev}]"
                if t.var is None:
                    renames[internal] = level
                elif t.var_first:
                    renames[internal] = f"{t.var}:{level}"
                else:
                    renames[internal] = f"{level}:{t.var}"
            else:
                renames[internal] = f"{t.factor}::{lev}" + (
                    f":{t.var}" if t.var else ""
                )
            names.append(internal)
    return names, cols, renames


def _resolve_vcov(
    vcov: Any, cluster: Optional[str]
) -> Optional[Tuple[str, Optional[Union[str, List[str]]]]]:
    if vcov is None:
        return ("cr1", cluster) if cluster is not None else ("iid", None)
    if cluster is not None:
        # sp.feols hands ``cluster=`` to pyfixest only when vcov is unset.
        return None
    if isinstance(vcov, str):
        v = vcov.strip().lower()
        if v == "iid":
            return "iid", None
        if v in _HETERO:
            return "hc1", None
        return None
    if isinstance(vcov, dict) and len(vcov) == 1:
        ((kind, col),) = vcov.items()
        if str(kind).upper() == "CRV1" and isinstance(col, str):
            cols = [c.strip() for c in col.split("+")]
            if all(_NAME.match(c) for c in cols) and len(set(cols)) == len(cols):
                if len(cols) == 1:
                    return "cr1", cols[0]
                if len(cols) == 2:
                    return "cr1", cols
    return None


_SSC_DEFAULT: Dict[str, Any] = {
    "k_adj": True,
    "k_fixef": "nonnested",
    "G_adj": True,
    "G_df": "min",
}
# pyfixest 0.60's spellings of the same four switches
_SSC_OLD_NAMES = {
    "adj": "k_adj",
    "fixef_k": "k_fixef",
    "cluster_adj": "G_adj",
    "cluster_df": "G_df",
}


def _normalize_ssc(ssc: Any) -> Union[Dict[str, Any], str]:
    """fixest's ``ssc`` switches as a full dict, or why they are not native.

    Accepts a dict (``sp.ssc(...)`` output, or any subset of ``k_adj`` /
    ``k_fixef`` / ``G_adj`` / ``G_df``, also pyfixest 0.60's ``adj`` /
    ``fixef_k`` / ``cluster_adj`` / ``cluster_df``) or a pyfixest ``Ssc``
    dataclass.
    """
    import dataclasses

    if dataclasses.is_dataclass(ssc) and not isinstance(ssc, type):
        ssc = dataclasses.asdict(ssc)
    if not isinstance(ssc, dict):
        return f"ssc={ssc!r} is not a dict"
    out = dict(_SSC_DEFAULT)
    for key, value in ssc.items():
        name = _SSC_OLD_NAMES.get(str(key), str(key))
        if name not in out:
            return f"ssc key {key!r}"
        out[name] = value
    if not isinstance(out["k_adj"], (bool, np.bool_)) or not isinstance(
        out["G_adj"], (bool, np.bool_)
    ):
        return "ssc k_adj / G_adj are not True / False"
    if out["k_fixef"] not in ("nonnested", "full", "none"):
        return f"ssc k_fixef={out['k_fixef']!r}"
    if out["G_df"] not in ("min", "conventional"):
        return f"ssc G_df={out['G_df']!r}"
    return out


def _ssc_k(cfg: Dict[str, Any], vcov: str, p: int, df_k: int, df_k_cluster: int) -> int:
    """The parameter count ``K`` of fixest's small-sample factor (also the
    ``N - K`` of its t tests after iid / hetero), see :func:`_ssc_factor`."""
    if cfg["k_fixef"] == "none":
        return int(p)
    if cfg["k_fixef"] == "full" or vcov != "cr1":
        return int(df_k)
    return int(df_k_cluster)


def _ssc_factor(
    cfg: Dict[str, Any],
    vcov: str,
    n: int,
    p: int,
    df_k: int,
    df_k_cluster: int,
    G: int,
) -> float:
    """fixest's finite-sample factor of an iid / hetero / one-way CRV1
    variance under the switches ``cfg``.

    ``K`` is ``p`` with ``k_fixef='none'``, ``df_k`` (every absorbed
    level) with ``'full'`` and, with ``'nonnested'``, ``df_k_cluster``
    for a clustered variance (levels nested in the cluster left out) and
    ``df_k`` otherwise. ``k_adj`` gives ``(n - 1) / (n - K)`` after iid
    and CRV1 and ``n / (n - K)`` after hetero; ``G_adj`` gives ``G / (G -
    1)`` after CRV1 and does nothing after hetero (fixest 0.14, read off
    its output). With the defaults this is the factor
    ``sp.fast.feols`` / ``sp.fast.fepois`` apply.
    """
    K = _ssc_k(cfg, vcov, p, df_k, df_k_cluster)
    f = 1.0
    if cfg["k_adj"] and n > K:
        f = (n if vcov == "hc1" else n - 1.0) / (n - K)
    if cfg["G_adj"] and vcov == "cr1":
        f *= G / (G - 1.0)
    return float(f)


def _nested_fe_note(n: int, df_k: int, df_k_cluster: int) -> Optional[str]:
    """Say so when Stata's ``areg`` would print clearly larger clustered
    standard errors: it counts the fixed effects nested in the clusters."""
    if not df_k_cluster < df_k < n:
        return None
    ratio = float(np.sqrt((n - df_k_cluster) / (n - df_k)))
    if ratio < 1.01:
        return None
    return (
        "fixed effects nested in the clusters are not counted as parameters, as "
        "in R fixest and Stata's reghdfe and xtreg, fe. Stata's areg counts "
        f"them; on this sample its standard errors are {ratio:.2f} times these: "
        "ssc=sp.ssc('areg')."
    )


def _numeric(s: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)


class MissingColumns(str):
    """The reason :func:`plan` gives when columns are absent, with their names.

    pyfixest names an absent column itself. Without it, or when the native
    engine is asked for, the entry point raises ``ColumnNotFound`` from
    ``names`` rather than report pyfixest as what is missing.
    """

    names: Tuple[str, ...]

    def __new__(cls, names: List[str]) -> "MissingColumns":
        self = super().__new__(cls, "a column is missing")
        self.names = tuple(dict.fromkeys(names))
        return self


def plan(
    fml: Any,
    data: Any,
    *,
    vcov: Any,
    cluster: Optional[str],
    weights: Optional[str],
    ssc: Any,
    fixef_rm: str,
    extra: Dict[str, Any],
    poisson: bool = False,
    binomial: bool = False,
    multiway_ok: bool = False,
    iv_ok: bool = False,
    ssc_ok: bool = False,
) -> Union[Plan, str]:
    """A :class:`Plan` for this call, or the reason it goes to pyfixest.

    A dict ``ssc=`` stays native on the least-squares entry point
    (``sp.feols``: neither ``poisson`` nor ``binomial``; :func:`fit_feols`
    applies it, the IV form excepted) and with ``ssc_ok=True`` (the
    ``sp.fepois`` entry point; :func:`fit_fepois` applies it). The GLM
    entry points leave ``ssc=`` to pyfixest.
    """
    if not isinstance(data, pd.DataFrame):
        return "data is not a pandas DataFrame"
    ssc_cfg: Optional[Dict[str, Any]] = None
    if ssc is not None:
        # sp.feols (fit_feols) and sp.fepois (fit_fepois) apply fixest's
        # four switches themselves; the GLM estimators leave ssc= to pyfixest.
        if not (ssc_ok or not (poisson or binomial)):
            return "ssc= is a pyfixest object"
        normalized = _normalize_ssc(ssc)
        if isinstance(normalized, str):
            return normalized
        ssc_cfg = normalized
    hac: Optional[PanelHAC] = None
    if is_panel_hac(vcov) and cluster is None and not (poisson or binomial):
        options = dict(extra)
        hac = read_request(vcov, options.pop("vcov_kwargs", None) or {})
        extra, vcov = options, "iid"
    if extra:
        return f"pyfixest keywords {sorted(extra)}"
    if fixef_rm not in ("none", "singleton"):
        return f"fixef_rm={fixef_rm!r}"
    iv = _split_iv(fml) if iv_ok else None
    endog: List[str] = []
    instr: List[str] = []
    rhs: List[_Term]
    if iv is not None:
        if ssc_cfg is not None:
            return "ssc= with the IV form"
        lhs, exog_names, fe, endog, instr = iv
        rhs = list(exog_names)
    else:
        parts = _split_formula(fml)
        if parts is None:
            return "formula uses syntax beyond 'y ~ x1 + x2 | fe1 + fe2'"
        lhs, rhs, fe = parts
    resolved = _resolve_vcov(vcov, cluster)
    if resolved is None:
        return f"vcov={vcov!r} (cluster={cluster!r})"
    kind, cl = resolved
    if isinstance(cl, list) and not multiway_ok:
        return "two-way clustering (native for sp.feols only)"
    if ssc_cfg is not None and isinstance(cl, list):
        return "ssc= with two-way clustering"
    cl_cols = [] if cl is None else [cl] if isinstance(cl, str) else list(cl)
    base = _base_columns(rhs) + endog + instr
    used = [lhs] + [c for c in base if c != lhs] + fe
    used += [
        c for c in ([weights] if weights is not None else []) + cl_cols if c not in used
    ]
    # The panel ids of a HAC variance are read after the fit, on its rows:
    # a missing one is an error there, not a dropped row.
    hac_cols = [] if hac is None else [c for c in (hac.time, hac.unit) if c is not None]
    absent = [c for c in used + hac_cols if c not in data.columns]
    if absent:
        return MissingColumns(absent)
    if data.columns.duplicated().any():
        return "duplicated column names"
    factors = {t.factor for t in rhs if isinstance(t, ITerm)}
    numeric = [lhs] + [c for c in base if c not in factors]
    # A Boolean regressor is its 0/1 indicator under its own name, as the
    # delegate reports it; a Boolean outcome or weight is left to it.
    booleans = [
        c
        for c in numeric[1:]
        if c != lhs and c != weights and pd.api.types.is_bool_dtype(data[c])
    ]
    for c in numeric + ([weights] if weights is not None else []):
        if c not in booleans and not _numeric(data[c]):
            return f"column {c!r} is not numeric"
    # Rows fixest drops: a missing value in any used column. A missing
    # cluster id is left to pyfixest, which reports it.
    missing = np.zeros(len(data), dtype=bool)
    for c in used:
        col = data[c]
        arr = col.to_numpy()
        if arr.dtype.kind == "f":
            # One pass for the common case: every value finite.
            if np.isfinite(arr).all():
                continue
            if np.isinf(arr).any():
                return f"column {c!r} has infinite values"
        if col.hasnans:
            if c in cl_cols:
                return f"cluster column {c!r} has missing values"
            missing |= col.isna().to_numpy()
    n_missing = int(missing.sum())
    # A variable can be both the factor of i() and a fixed effect; asking for
    # it twice would return it as two columns.
    held = list(dict.fromkeys(used + hac_cols))
    work = data.loc[~missing, held] if n_missing else data
    if len(work) == 0:
        return "no complete rows"
    if weights is not None and (work[weights].to_numpy() <= 0).any():
        return "non-positive weights"
    if poisson and (work[lhs].to_numpy() < 0).any():
        return "negative Poisson outcome"
    if binomial:
        yb = work[lhs].to_numpy()
        if ((yb < 0) | (yb > 1)).any():
            return "binomial outcome outside [0, 1]"
    if booleans:
        work = work.assign(**{c: work[c].astype(np.float64) for c in booleans})
    renames: Dict[str, str] = {}
    if factors or any(isinstance(t, Product) for t in rhs):
        expanded = _expand_i_terms(rhs, work)
        if isinstance(expanded, str):
            return expanded
        rhs_names, dummies, renames = expanded
        keep_cols = set(fe) | set(cl_cols) | set(hac_cols) | {lhs, weights}
        frame = {c: work[c] for c in held if c not in factors or c in keep_cols}
        frame.update(dummies)
        work = pd.DataFrame(frame, index=work.index, copy=False)
    else:
        rhs_names = [t for t in rhs if isinstance(t, str)]
    return Plan(
        lhs=lhs,
        rhs=rhs_names,
        fe=fe,
        vcov=kind,
        cluster=cl,
        weights=weights,
        drop_singletons=(fixef_rm == "singleton"),
        data=work,
        n_missing=n_missing,
        renames=renames,
        endog=endog,
        instr=instr,
        ssc=ssc_cfg,
        hac=hac,
    )


def _refused(exc: Exception) -> bool:
    """The native fit refused a design that fixest fits by dropping columns."""
    from ..exceptions import NumericalInstability

    diag = getattr(exc, "diagnostics", None) or {}
    if isinstance(exc, NumericalInstability):
        return bool({"absorbed", "collinear"} & set(diag)) or (
            "singular" in str(exc).lower()
        )
    return False


_INTERNAL_NAME = re.compile(r"__i\d+__")


def _user_names(value: Any, renames: Dict[str, str]) -> Any:
    """``value`` with the internal dummy names replaced by the user's terms."""
    if isinstance(value, str):
        return _INTERNAL_NAME.sub(lambda m: renames.get(m.group(0), m.group(0)), value)
    if isinstance(value, dict):
        return {k: _user_names(v, renames) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_user_names(v, renames) for v in value)
    return value


def _names_user_columns(fit: _F) -> _F:
    """Report a refused design in the user's terms.

    ``i()`` and ``C()`` terms are expanded into dummy columns with internal
    names (``__i0__``, ...). The fitted coefficients are renamed on the way
    out; an error raised on the way has to be renamed too, or it tells the
    user to drop columns that are not in their data.
    """

    @functools.wraps(fit)
    def wrapped(p: "Plan", *args: Any, **kwargs: Any) -> Any:
        from ..exceptions import StatsPAIError

        try:
            return fit(p, *args, **kwargs)
        except StatsPAIError as exc:
            if p.renames:
                exc.message = _user_names(exc.message, p.renames)
                exc.recovery_hint = _user_names(exc.recovery_hint, p.renames)
                exc.diagnostics = _user_names(exc.diagnostics, p.renames)
                exc.args = (exc.message,) + tuple(exc.args[1:])
            raise

    return cast(_F, wrapped)


def _singleton_obs(codes: List[np.ndarray], cards: List[int]) -> int:
    """Rows in a level of any fixed effect that has one row."""
    if not codes:
        return 0
    single = np.zeros(len(codes[0]), dtype=bool)
    for c, g in zip(codes, cards):
        single |= np.bincount(c, minlength=g)[c] == 1
    return int(single.sum())


def _model_info(p: Plan, family: str, kernel: str, fml: str) -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "model_type": f"{family} (StatsPAI native)",
        "method": "High-Dimensional Fixed Effects" if p.fe else "OLS",
        "formula": fml,
        "vcov_type": p.vcov_label,
        "vcov_type_detail": p.vcov_detail,
        "clustervar": (
            []
            if p.cluster is None
            else [p.cluster] if isinstance(p.cluster, str) else list(p.cluster)
        ),
        "fixed_effects": " + ".join(p.fe) if p.fe else "None",
        "backend": "statspai-native",
        "implementation": "native",
        "fe_kernel": kernel,
        "weights_name": p.weights,
    }
    if p.n_missing:
        info["n_missing_dropped"] = p.n_missing
    return info


def _information_criteria(ll: float, n_params: int, n_obs: int) -> Dict[str, float]:
    """AIC and BIC as fixest reports them.

    ``n_params`` counts the slope coefficients and the fixed-effect
    coefficients net of the redundant ones (fixest's ``nparams``), whatever
    the variance estimator.
    """
    return {
        "AIC": float(-2.0 * ll + 2.0 * n_params),
        "BIC": float(-2.0 * ll + np.log(n_obs) * n_params),
    }


def _inference(
    params: pd.Series,
    V: np.ndarray,
    p: Plan,
    df_t: int,
    normal: bool,
) -> Tuple[pd.Series, pd.Series, pd.Series]:
    from .._deferred import stats

    se = pd.Series(np.sqrt(np.clip(np.diag(V), 0.0, None)), index=params.index)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = params / se
    if normal:
        pv = 2.0 * stats.norm.sf(np.abs(t.to_numpy()))
    else:
        pv = 2.0 * stats.t.sf(np.abs(t.to_numpy()), max(df_t, 1))
    return se, t, pd.Series(pv, index=params.index)


def use_normal_reference(data_info: Dict[str, Any]) -> None:
    """Refer a non-OLS fixed-effects fit to N(0, 1), as its p-values are.

    ``fixest`` reports z statistics, normal p-values and normal limits after
    ``fepois`` / ``feglm`` / ``fenegbin`` (Stata ``ppmlhdfe`` too). The fits
    recorded only residual degrees of freedom, so ``conf_int()``,
    ``sp.lincom`` and ``sp.margins`` used t while the p-values used z. The
    joint test keeps the F(q, df) of ``fixest::wald``.
    """
    data_info["df_joint_test"] = data_info.get("df_inference", data_info["df_resid"])
    data_info["inference"] = "z"


def _attach_fe(
    out: EconometricResults,
    p: Plan,
    keep: Any,
    eta: Any,
    cols: List[str],
    beta: Any,
) -> None:
    """Keep what ``fixef()`` / ``predict(newdata)`` / margins need."""
    keep = np.asarray(keep, dtype=bool)
    if len(keep) == len(p.data):
        # labels of the rows the fit used (e(sample)), in fit order
        out.data_info.setdefault("sample_index", p.data.index[keep])
    if not p.fe:
        return
    if p.basis is not None:
        cols = p.basis.names
    from ._fixef import attach

    X = (
        p.data.loc[keep, cols].to_numpy(dtype=float)
        if cols
        else np.zeros((int(keep.sum()), 0))
    )
    attach(out, p.data, keep, p.fe, np.asarray(eta, dtype=float), X, beta)


def _record_hac(
    p: Plan,
    model_info: Dict[str, Any],
    data_info: Dict[str, Any],
    T: int,
    n_negative: int,
) -> None:
    """What a Driscoll-Kraay / Newey-West variance used, on the result."""
    if p.hac is None or not T:
        return
    model_info["hac"] = {
        "kind": p.hac.kind,
        "kernel": "bartlett",
        "lag": p.hac.lag,
        "time_id": p.hac.time,
        "panel_id": p.hac.unit,
        "n_periods": T,
        "negative_eigenvalues": n_negative,
    }
    data_info["df_inference"] = T - 1


@_names_user_columns
def fit_feols(
    p: Plan, fml: str, *, lean: bool = False, coef_only: bool = False
) -> EconometricResults:
    """Fit a planned ``sp.feols`` call natively, in the delegate's layout.

    ``coef_only=True`` keeps the coefficients and leaves every inferential
    field NaN; it is what a full-rank fit with zero residual degrees of
    freedom (the fixed effects counted) can report.
    """
    from ..fast.feols import _feols_fit

    if p.endog:
        return fit_feols_iv(p, fml, lean=lean)

    res, a = _feols_fit(
        p.formula,
        p.data,
        vcov=p.vcov,
        cluster=p.cluster,
        weights=p.weights,
        drop_singletons=p.drop_singletons,
        note_weights=False,
        near_eig=p.near_eig,
    )
    names = [
        "Intercept" if c == "(Intercept)" else p.renames.get(c, c)
        for c in res.coef_names
    ]
    V = np.asarray(res.vcov_matrix, dtype=float)
    N, k = int(res.n_kept), len(names)
    w = np.asarray(a["w"], dtype=float)
    weighted = p.weights is not None
    if p.vcov == "cr1":
        G = int(a["n_clusters"])
        df_k, df_t = a["df_k_cluster"], G - 1
    else:
        G = 0
        df_k = a["df_k"]
        df_t = N - df_k
    df_resid = N - max(k, int(a["df_k"]))
    if df_resid <= 0 and not coef_only:
        from .._input_validation import ZERO_DF_COEF_ONLY_HINT
        from ..exceptions import DataInsufficient

        raise DataInsufficient(
            "sp.feols requires more observations than parameters to estimate "
            "residual variance and standard errors: "
            f"nobs={N}, parameters={int(a['df_k'])} (fixed effects included), "
            f"residual df={df_resid}.",
            recovery_hint=ZERO_DF_COEF_ONLY_HINT,
            diagnostics={
                "nobs": N,
                "n_params": int(a["df_k"]),
                "df_resid": df_resid,
            },
        )
    if p.ssc is not None:
        # The fast fit applied fixest's default factor; swap it for the
        # requested one. ssc={'k_fixef': 'full'} counts every absorbed level,
        # nested in the cluster or not: Stata ``areg ..., vce(cluster c)``.
        args = (p.vcov, N, k, int(a["df_k"]), int(a["df_k_cluster"]), G)
        V = V * (_ssc_factor(p.ssc, *args) / _ssc_factor(dict(_SSC_DEFAULT), *args))
        if p.vcov != "cr1":
            # fixest's t tests use N - K with the same K (k_fixef='none':
            # the slopes only), whether or not k_adj applies it to V
            df_t = N - _ssc_k(p.ssc, p.vcov, k, int(a["df_k"]), int(a["df_k_cluster"]))
    n_hac = n_negative_hac = 0
    if p.hac is not None and not coef_only:
        root = np.sqrt(w)
        T = a.get("basis")
        Xs = np.asarray(a["X_dem"], dtype=float)
        Xs = (recentre(Xs)[0] if T is not None else Xs) * root[:, None]
        V, n_hac, n_negative_hac = covariance(
            Xs,
            np.asarray(a["resid"], dtype=float) * root,
            np.linalg.inv(Xs.T @ Xs),
            p.data.loc[np.asarray(a["keep_mask"], dtype=bool)],
            p.hac,
            ssc=p.ssc,
            df_k=int(a["df_k"]),
        )
        V = V if T is None else T @ V @ T.T
        df_t = n_hac - 1
    beta, V = p.restore(np.asarray(res.coef_vec, dtype=float), V)
    params = pd.Series(beta, index=names)
    if coef_only:
        V = np.full((k, k), np.nan)
    se, t, pv = _inference(params, V, p, df_t, normal=False)

    # R-squared family, as pyfixest computes them (weighted sums of squares).
    u = np.asarray(a["resid"], dtype=float)
    y = np.asarray(a["y"], dtype=float)
    ssu = float(w @ (u * u))
    ssy = float(w @ (y - np.average(y, weights=w)) ** 2)
    has_intercept = 1
    diagnostics: Dict[str, Any] = {}
    nan = float("nan")
    if p.fe:
        k_fe = int(np.sum(np.asarray(res.fe_cardinality) - 1) + 1)
        df_adj = N - k - k_fe
        adj = (N - has_intercept) / df_adj if df_adj > 0 else nan
        adj_within = (N - k_fe) / df_adj if df_adj > 0 else nan
        y_dem = np.asarray(a["y_dem"], dtype=float)
        ssy_within = float(w @ (y_dem * y_dem))
        r2_within = 1.0 - ssu / ssy_within
        adj_r2_within = 1.0 - ssu / ssy_within * adj_within
    else:
        adj = (N - has_intercept) / (N - k) if N > k else nan
        r2_within = adj_r2_within = nan
    diagnostics["R-squared"] = 1.0 - ssu / ssy
    diagnostics["Adj. R-squared"] = 1.0 - ssu / ssy * adj
    diagnostics["R-squared (within)"] = r2_within
    diagnostics["Adj. R-squared (within)"] = adj_r2_within
    # Weighted: normalise by the weight total (fixest), so rescaling the
    # weights leaves RMSE unchanged. Unweighted, w is all ones and this is N.
    diagnostics["RMSE"] = float(np.sqrt(ssu / float(np.sum(w))))
    if not weighted and ssu > 0 and df_resid > 0:
        # Gaussian log-likelihood at sigma^2 = SSR / N; AIC and BIC count
        # every estimated parameter, the fixed effects included (fixest's
        # nparams). Weighted fits get none: fixest, R lm and Stata each
        # define a different weighted likelihood.
        ll = -0.5 * N * (np.log(2.0 * np.pi * ssu / N) + 1.0)
        diagnostics.update(_information_criteria(ll, int(a["df_k"]), N))
        diagnostics["Log-likelihood"] = float(ll)

    model_info = _model_info(p, "OLS", res.fe_kernel, fml)
    if p.ssc is not None:
        model_info["ssc"] = dict(p.ssc)
    elif G and p.fe and not coef_only:
        note = _nested_fe_note(N, int(a["df_k"]), int(a["df_k_cluster"]))
        if note:
            model_info["convention_notes"] = [note]
    if p.fe:
        model_info["fe_solver"] = a.get("fe_solver")
    if p.fe and not p.drop_singletons:
        model_info["fe_singleton_obs"] = _singleton_obs(a["fe_codes"], a["fe_card"])
    if G:
        model_info["n_clusters"] = G
    if coef_only:
        model_info["coef_only"] = True
        model_info["inference"] = "unavailable"
        model_info["inference_reason"] = (
            "zero residual degrees of freedom: no residual variance exists"
            if df_resid <= 0
            else "coef_only=True: no variance was estimated"
        )
        model_info["vcov_type"] = model_info["vcov_type_detail"] = "none"
    data_info: Dict[str, Any] = {
        "nobs": N,
        "df_resid": N - max(k, df_k),
        "n_params": k,
        "var_cov": V,
        "residuals": u,
        "fitted_values": y - u,
    }
    if G:
        data_info["df_inference"] = G - 1
    _record_hac(p, model_info, data_info, n_hac, n_negative_hac)
    if not lean:
        sw = np.sqrt(w)[:, None] if weighted else None
        X = np.asarray(a["X_dem"], dtype=float)
        if p.basis is not None and p.fe:
            X = p.basis.design(X)
        elif p.basis is not None:
            used = np.asarray(a["keep_mask"], dtype=bool)
            X = X.copy()
            X[:, 1:] = p.data.loc[used, p.basis.names].to_numpy(dtype=float)
        yd = np.asarray(a["y_dem"], dtype=float)
        data_info["X"] = X * sw if weighted else X
        data_info["y"] = yd * sw[:, 0] if weighted else yd
        data_info["var_names"] = names
    if isinstance(p.cluster, list):
        # Two-way: fixest sets the negative eigenvalues of V_a + V_b - V_ab
        # to zero (Cameron, Gelbach and Miller 2011).
        from ..inference.jackknife import psd_adjust

        V, n_negative = psd_adjust(V)
        model_info["multiway_negative_eigenvalues"] = n_negative
        if n_negative:
            se, t, pv = _inference(params, V, p, df_t, normal=False)
            data_info["var_cov"] = V
    out = EconometricResults(
        params=params,
        std_errors=se,
        model_info=model_info,
        data_info=data_info,
        diagnostics=diagnostics,
    )
    out.tvalues = t
    out.pvalues = pv
    _attach_fe(out, p, a["keep_mask"], y - u, list(res.coef_names), params.to_numpy())
    return out


def _psd_two_way(p: Plan, V: np.ndarray) -> Tuple[np.ndarray, int]:
    """With two-way clustering, fixest's fix: negative eigenvalues of the
    covariance set to zero. Returns the matrix and how many there were."""
    if not isinstance(p.cluster, list):
        return V, 0
    from ..inference.jackknife import psd_adjust

    return psd_adjust(V)


def _crv(
    X: np.ndarray, uw: np.ndarray, dims: List[Tuple[np.ndarray, int]]
) -> np.ndarray:
    """Cluster meat; with two dimensions ``M_a + M_b - M_ab``."""
    from ..fast.inference import _cr1_meat

    meat = np.zeros((X.shape[1], X.shape[1]))
    for (codes, g), sign in zip(dims, (1.0, 1.0, -1.0)):
        meat += sign * _cr1_meat(X, uw, codes, g)
    return meat


@_names_user_columns
def fit_feols_iv(p: Plan, fml: str, *, lean: bool = False) -> EconometricResults:
    """2SLS with absorbed effects, reported as ``sp.feols`` reports an IV fit.

    The outcome, exogenous regressors, endogenous regressors and excluded
    instruments are residualised on the fixed effects together (one call of
    the feols engine, which also fixes the estimation sample, the weights,
    the cluster codes and the absorbed degrees of freedom); 2SLS runs on the
    residualised columns, scaled by the square root of the weights. The
    variance is the delegate's: bread ``(X^' X^)^{-1}`` on the first-stage
    fitted design, scores ``w u x^``, fixest's small-sample factors. The
    first-stage F is the Wald statistic of the excluded instruments in the
    first-stage regression under the model's variance, divided by their
    number, with its F(k, df) p-value: fixest's ``ivwald1`` (pyfixest
    clusters its first stage on the first dimension only and refits it
    with singletons dropped, so its robust value can differ).
    """
    from .._deferred import stats
    from ..fast.feols import _feols_fit

    k_ex, k_en = len(p.rhs), len(p.endog)
    cols = list(p.rhs) + p.endog + p.instr
    res, a = _feols_fit(
        f"{p.lhs} ~ {' + '.join(cols)} | {' + '.join(p.fe)}",
        p.data,
        vcov=p.vcov,
        cluster=p.cluster,
        weights=p.weights,
        drop_singletons=p.drop_singletons,
        note_weights=False,
        # an instrument close to what it instruments is no defect: only exact
        # dependence is refused here, and the stages are looked at below
        near_eig=EXACT_EIG,
    )
    k_all = len(cols)
    sw = np.sqrt(np.asarray(a["w"], dtype=float))
    D = np.asarray(a["X_dem"], dtype=float) * sw[:, None]
    ys = np.asarray(a["y_dem"], dtype=float) * sw
    X_named = D[:, : k_ex + k_en]
    Z_named = np.column_stack([D[:, :k_ex], D[:, k_ex + k_en :]])
    shown = [p.renames.get(c, c) for c in cols]
    D, back = two_stages(D, k_ex, k_en, shown, "sp.feols")
    Xe, En, Zi = D[:, :k_ex], D[:, k_ex : k_ex + k_en], D[:, k_ex + k_en :]
    Z = np.column_stack([Xe, Zi])
    X = np.column_stack([Xe, En])
    n = X.shape[0]
    k = k_ex + k_en
    ZtZ_inv = np.linalg.inv(Z.T @ Z)
    Pi = ZtZ_inv @ (Z.T @ En)
    Xhat = np.column_stack([Xe, Z @ Pi])
    bread = np.linalg.inv(Xhat.T @ Xhat)
    beta = bread @ (Xhat.T @ ys)
    u_s = ys - X @ beta  # sqrt(w)-scaled residual
    fe_dof = int(a["df_k"]) - k_all
    df_k = k + fe_dof
    dims: List[Tuple[np.ndarray, int]] = list(a["cl_dims"])
    G = int(a["n_clusters"]) if p.vcov == "cr1" else 0
    n_hac = n_negative_hac = 0
    rows = None
    if p.hac is not None:
        rows = p.data.loc[np.asarray(a["keep_mask"], dtype=bool)]
        V, n_hac, n_negative_hac = covariance(
            Xhat, u_s, bread, rows, p.hac, ssc=None, df_k=df_k
        )
    elif p.vcov == "iid":
        V = bread * float(u_s @ u_s) / max(n - df_k, 1)
    elif p.vcov == "hc1":
        S = u_s[:, None] * Xhat
        V = bread @ (S.T @ S) @ bread * (n / max(n - df_k, 1))
    else:
        extra = int(a["df_k_cluster"]) - k_all
        df_k = k + extra
        V = bread @ _crv(Xhat, u_s, dims) @ bread
        V *= (G / (G - 1.0)) * ((n - 1.0) / max(n - df_k, 1))
    if back is not None:
        beta, V = back[0] @ beta, back[0] @ V @ back[0].T
    names = list(p.rhs) + p.endog
    params = pd.Series(beta, index=names)
    df_t = (G - 1) if G else (n_hac - 1) if n_hac else n - df_k
    n_negative = 0
    if isinstance(p.cluster, list):
        from ..inference.jackknife import psd_adjust

        V, n_negative = psd_adjust(V)
    se, t, pv = _inference(params, V, p, df_t, normal=False)
    # Reported as Intercept, endogenous, exogenous (R fixest's fit_ order);
    # ``data_info['iv']``, the diagnostics and the stored effects keep the
    # estimation layout [exog | endog] and its names.
    from ..regression.iv import _iv_report_order

    order = _iv_report_order(list(p.rhs), list(p.endog))
    params, se, t, pv = (s_.iloc[order] for s_ in (params, se, t, pv))
    V_shown = np.asarray(V)[np.ix_(order, order)]

    # First stage of the single endogenous regressor, under the model's
    # variance (first clustering dimension only).
    first: Optional[Tuple[float, Optional[float]]] = None
    if k_en == 1:
        v_s = En[:, 0] - Z @ Pi[:, 0]
        kz = Z.shape[1]
        if p.hac is not None and rows is not None:
            V1, _, _ = covariance(
                Z, v_s, ZtZ_inv, rows, p.hac, ssc=None, df_k=kz + fe_dof
            )
        elif p.vcov == "iid":
            V1 = ZtZ_inv * float(v_s @ v_s) / max(n - (kz + fe_dof), 1)
        elif p.vcov == "hc1":
            S1 = v_s[:, None] * Z
            V1 = ZtZ_inv @ (S1.T @ S1) @ ZtZ_inv * (n / max(n - (kz + fe_dof), 1))
        else:
            # fixest's ivwald1: the first stage under the model's own
            # clustering (both dimensions when two-way, with the same
            # eigenvalue fix).
            extra1 = int(a["df_k_cluster"]) - k_all
            V1 = ZtZ_inv @ _crv(Z, v_s, dims) @ ZtZ_inv
            V1 *= (G / (G - 1.0)) * ((n - 1.0) / max(n - (kz + extra1), 1))
            if isinstance(p.cluster, list):
                from ..inference.jackknife import psd_adjust

                if back is None:
                    V1, n_neg1 = psd_adjust(V1)
                else:
                    # the eigenvalues are those of the named regressors
                    V1o, n_neg1 = psd_adjust(back[1] @ V1 @ back[1].T)
                    if n_neg1:
                        half = np.linalg.solve(back[1], V1o)
                        V1 = np.linalg.solve(back[1], half.T).T
                if not np.isfinite(V1[k_ex:, k_ex:]).all():
                    from ..inference._psd import warn_multiway

                    warn_multiway(
                        f"feols, first stage of {p.endog[0]!r}",
                        n_neg1,
                        V1,
                        list(p.rhs) + list(p.instr),
                        also="The first-stage F is NaN for the same reason.",
                    )
        b_z = Pi[k_ex:, 0]
        V_zz = V1[k_ex:, k_ex:]
        # With fewer clusters than instruments fixest prints a number that
        # changes with the order of the instruments; the rank rule of
        # Stata's `test` does not.
        wald, k_f, _ = wald_or_drop(
            b_z, V_zz, "sp.feols: the first-stage F", names=p.instr
        )
        # An F statistic is referred to F(k_in, df), the residual degrees
        # of freedom of the first stage under the model's variance, as
        # fixest prints for ivwald1.
        df1 = n - (kz + (extra1 if p.vcov == "cr1" else fe_dof))
        first = (
            wald / k_f if k_f else float("nan"),
            float(stats.f.sf(wald / k_f, k_f, df1)) if df1 > 0 and k_f else None,
        )

    # Fit statistics on the structural residuals y - X b (fixest's r2,
    # ar2, wr2, war2 and rmse of an IV fit), same formulas as the OLS path.
    w_obs = np.asarray(a["w"], dtype=float)
    y_obs = np.asarray(a["y"], dtype=float)
    ssu = float(u_s @ u_s)
    ssy = float(w_obs @ (y_obs - np.average(y_obs, weights=w_obs)) ** 2)
    n_all = int(res.n_kept)
    k_fe_all = fe_dof if p.fe else 0
    if p.fe:
        adj = (n_all - 1) / (n_all - k - k_fe_all)
        adj_within = (n_all - k_fe_all) / (n_all - k - k_fe_all)
        ssy_within = float(ys @ ys)
        r2_within = 1.0 - ssu / ssy_within
        adj_r2_within = 1.0 - ssu / ssy_within * adj_within
    else:
        adj = (n_all - 1) / (n_all - k)
        r2_within = adj_r2_within = float("nan")
    diagnostics: Dict[str, Any] = {
        "R-squared": 1.0 - ssu / ssy,
        "Adj. R-squared": 1.0 - ssu / ssy * adj,
        "R-squared (within)": r2_within,
        "Adj. R-squared (within)": adj_r2_within,
        "RMSE": float(np.sqrt(ssu / float(np.sum(w_obs)))),
    }
    model_info = _model_info(p, "IV", res.fe_kernel, fml)
    if p.fe:
        model_info["fe_solver"] = a.get("fe_solver")
    if p.fe and not p.drop_singletons:
        model_info["fe_singleton_obs"] = _singleton_obs(a["fe_codes"], a["fe_card"])
    model_info["endogenous"] = list(p.endog)
    model_info["instruments"] = list(p.instr)
    if G:
        model_info["n_clusters"] = G
    if isinstance(p.cluster, list):
        model_info["multiway_negative_eigenvalues"] = n_negative
    N = int(res.n_kept)
    u = u_s / np.where(sw > 0, sw, 1.0)
    data_info: Dict[str, Any] = {
        "nobs": N,
        "df_resid": N - max(k, df_k),
        "n_params": k,
        "var_cov": V_shown,
        "residuals": u,
    }
    if "y" in a:
        # y - u, as the OLS path: the structural fit plus the effects
        data_info["fitted_values"] = np.asarray(a["y"], dtype=float) - u
    if G:
        data_info["df_inference"] = G - 1
    _record_hac(p, model_info, data_info, n_hac, n_negative_hac)
    if not lean:
        # The 2SLS structure on the residualised columns, under the ``iv``
        # namespace sp.ivreg uses: the WRE wild bootstrap reads it there.
        # Not under X / y: the least-squares helpers (wild_cluster_boot,
        # cr2_se) would treat the structural design as an OLS one.
        data_info["iv"] = {
            "y": ys,
            "X": X_named,
            "W": Z_named,
            "exog_names": list(p.rhs),
            "endog_names": list(p.endog),
            "var_names": names,
            "n_exog": k_ex,
            "n_endog": k_en,
            "kappa": 1.0,
            "weighted": p.weights is not None,
            # the WRE bootstrap residualises each draw on the effects again
            "fe_codes": [np.asarray(c, dtype=np.int64) for c in a["fe_codes"]],
        }
        data_info["sample_index"] = p.data.index[np.asarray(a["keep_mask"], bool)]
    out = EconometricResults(
        params=params,
        std_errors=se,
        model_info=model_info,
        data_info=data_info,
        diagnostics=diagnostics,
    )
    out.tvalues = t
    out.pvalues = pv
    _attach_fe(
        out,
        p,
        a["keep_mask"],
        np.asarray(a["y"], dtype=float) - u,
        list(p.rhs) + list(p.endog),
        beta,
    )
    if p.weights is not None:
        return out  # the delegate reports IV diagnostics for unweighted fits
    from .wrapper import _iv_diagnostics_core

    _iv_diagnostics_core(
        out,
        Y=ys,
        X=X_named,
        Z=Z_named,
        u=u_s,
        names=names,
        endo=list(range(k_ex, k)),
        # Wu-Hausman is a classical F test: its denominator counts every
        # absorbed effect, whatever the variance of the main fit (under
        # clustering df_k leaves out the effects nested in the clusters).
        k_total=k + fe_dof,
        first=first,
    )
    return out


@_names_user_columns
def fit_fepois(p: Plan, fml: str, *, tol: float, maxiter: int) -> EconometricResults:
    """Fit a planned ``sp.fepois`` call natively, in the delegate's layout."""
    from ..fast.fepois import _fepois_fit

    res, a = _fepois_fit(
        p.formula,
        p.data,
        vcov=p.vcov,
        cluster=p.cluster,
        weights=p.weights,
        drop_singletons=p.drop_singletons,
        # A relative deviance change of 1e-8 (fixest's and pyfixest's stop)
        # can leave the fixed effects, and so the standard errors, 1e-5
        # from the optimum; one more Newton step puts them within ~1e-9.
        tol=min(tol, 1e-10),
        maxiter=maxiter,
        note_weights=False,
        near_eig=p.near_eig,
    )
    names = [
        "Intercept" if c == "(Intercept)" else p.renames.get(c, c)
        for c in res.coef_names
    ]
    beta, V = p.restore(
        np.asarray(res.coef_vec, dtype=float),
        np.asarray(res.vcov_matrix, dtype=float),
    )
    params = pd.Series(beta, index=names)
    N, k = int(res.n_kept), len(names)
    if p.vcov == "cr1":
        G = int(a["n_clusters"])
        df_k = a["df_k_cluster"]
    else:
        G = 0
        df_k = a["df_k"]
    if p.ssc is not None:
        # The fast fit applied fixest's default factor; swap it for the
        # requested one (ssc={'k_adj': False} is xtpoisson, fe).
        args = (p.vcov, N, k, int(a["df_k"]), int(a["df_k_cluster"]), G)
        V = V * (_ssc_factor(p.ssc, *args) / _ssc_factor(dict(_SSC_DEFAULT), *args))
    V, n_negative = _psd_two_way(p, V)
    se, t, pv = _inference(params, V, p, N - df_k, normal=True)
    y = np.asarray(a["y"], dtype=float)
    mu = np.asarray(a["mu"], dtype=float)
    nan = float("nan")
    w_fit = np.asarray(a["w"], dtype=float)
    diagnostics: Dict[str, Any] = {
        "R-squared": nan,
        "Adj. R-squared": nan,
        "R-squared (within)": nan,
        "Adj. R-squared (within)": nan,
        # Root mean squared response residual (fixest's rmse), weighted
        # by the weights and normalised by their total.
        "RMSE": float(np.sqrt(float(w_fit @ (y - mu) ** 2) / float(np.sum(w_fit)))),
        "Deviance": float(res.deviance),
        "Log-likelihood": float(res.log_likelihood),
    }
    diagnostics.update(
        _information_criteria(float(res.log_likelihood), int(a["df_k"]), N)
    )
    # McFadden's pseudo R-squared against the constant-only Poisson model
    # on the same rows (fixest's pr2).
    from scipy.special import gammaln, xlogy

    w_obs = np.asarray(a["w"], dtype=float)
    ybar = float(np.average(y, weights=w_obs))
    if ybar > 0:
        ll_null = float(np.sum(w_obs * (xlogy(y, ybar) - ybar - gammaln(y + 1.0))))
        diagnostics["Log-likelihood (null)"] = ll_null
        if ll_null != 0:
            diagnostics["Pseudo R-squared"] = 1.0 - float(res.log_likelihood) / ll_null
    model_info = _model_info(p, "Poisson", res.fe_kernel, fml)
    if p.ssc is not None:
        model_info["ssc"] = dict(p.ssc)
    if p.fe and not p.drop_singletons:
        model_info["fe_singleton_obs"] = _singleton_obs(a["fe_codes"], a["fe_card"])
    model_info["converged"] = bool(res.converged)
    model_info["iterations"] = int(res.iterations)
    model_info["n_iter"] = int(res.iterations)
    if res.n_dropped_separation:
        model_info["n_dropped_separation"] = int(res.n_dropped_separation)
        import warnings

        warnings.warn(
            f"sp.fepois: {res.n_dropped_separation} observations removed "
            "because of separation (fixed-effect groups whose outcomes are "
            "all zero).",
            UserWarning,
            stacklevel=4,
        )
    if res.n_dropped_singletons:
        model_info["n_dropped_singletons"] = int(res.n_dropped_singletons)
    if G:
        model_info["n_clusters"] = G
    if isinstance(p.cluster, list):
        model_info["multiway_negative_eigenvalues"] = n_negative
    data_info: Dict[str, Any] = {
        "nobs": N,
        "df_resid": N - max(k, df_k),
        "n_params": k,
        "var_cov": V,
        "residuals": y - mu,
        "fitted_values": mu,
    }
    if G:
        data_info["df_inference"] = G - 1
    use_normal_reference(data_info)
    if not res.converged:
        import warnings

        from ..exceptions import ConvergenceWarning

        warnings.warn(
            f"sp.fepois: IRLS stopped after {res.iterations} iterations "
            f"without meeting iwls_tol={tol}.",
            ConvergenceWarning,
            stacklevel=4,
        )
    out = EconometricResults(
        params=params,
        std_errors=se,
        model_info=model_info,
        data_info=data_info,
        diagnostics=diagnostics,
    )
    out.tvalues = t
    out.pvalues = pv
    model_info["link"] = "log"
    _attach_fe(
        out, p, a["keep_mask"], a["eta"], list(res.coef_names), params.to_numpy()
    )
    return out


@_names_user_columns
def fit_feglm(
    p: Plan, fml: str, *, family: str, bias_correction: bool = False
) -> EconometricResults:
    """Fit a planned ``sp.feglm`` logit / probit call natively."""
    from ..fast._feglm import feglm_fit

    res, a = feglm_fit(
        p.lhs,
        p.rhs,
        p.fe,
        p.data,
        family=family,
        vcov=p.vcov,
        cluster=p.cluster,
        weights=p.weights,
        near_eig=p.near_eig,
    )
    names = [
        "Intercept" if c == "(Intercept)" else p.renames.get(c, c)
        for c in res.coef_names
    ]
    beta, V = p.restore(
        np.asarray(res.coef_vec, dtype=float),
        np.asarray(res.vcov_matrix, dtype=float),
    )
    params = pd.Series(beta, index=names)
    N, k = int(res.n_kept), len(names)
    G = int(a["n_clusters"]) if p.vcov == "cr1" else 0
    df_k = a["df_k_cluster"] if G else a["df_k"]
    V, n_negative = _psd_two_way(p, V)
    se, t, pv = _inference(params, V, p, N - df_k, normal=True)
    nan = float("nan")
    diagnostics: Dict[str, Any] = {
        "R-squared": nan,
        "Adj. R-squared": nan,
        "R-squared (within)": nan,
        "Adj. R-squared (within)": nan,
        "RMSE": nan,
        "Deviance": float(res.deviance),
        "Log-likelihood": float(res.log_likelihood),
    }
    model_info = _model_info(p, "GLM", res.fe_kernel, fml)
    model_info["family"] = family
    model_info["converged"] = bool(res.converged)
    model_info["iterations"] = int(res.iterations)
    model_info["n_iter"] = int(res.iterations)
    if res.n_dropped_separation:
        model_info["n_dropped_separation"] = int(res.n_dropped_separation)
        import warnings

        warnings.warn(
            f"sp.feglm: {res.n_dropped_separation} observations removed "
            "because their fixed-effect group has only 0 or only 1 outcomes "
            "(perfect fit), as fixest does.",
            UserWarning,
            stacklevel=4,
        )
    if G:
        model_info["n_clusters"] = G
    if isinstance(p.cluster, list):
        model_info["multiway_negative_eigenvalues"] = n_negative
    y = np.asarray(a["y"], dtype=float)
    mu = np.asarray(a["mu"], dtype=float)
    if family in ("logit", "probit"):
        # Complete separation left the fit at the optimiser's stopping
        # point (slopes in the hundreds, SEs in the tens of thousands)
        # without a word; sp.logit / sp.probit warn on the same event.
        from ..regression.logit_probit import _warn_if_separated

        _warn_if_separated(y, mu)
    data_info: Dict[str, Any] = {
        "nobs": N,
        "df_resid": N - max(k, df_k),
        "n_params": k,
        "var_cov": V,
        "residuals": y - mu,
        "fitted_values": mu,
    }
    if G:
        data_info["df_inference"] = G - 1
    use_normal_reference(data_info)
    out = EconometricResults(
        params=params,
        std_errors=se,
        model_info=model_info,
        data_info=data_info,
        diagnostics=diagnostics,
    )
    out.tvalues = t
    out.pvalues = pv
    model_info["link"] = family
    _attach_fe(
        out, p, a["keep_mask"], a["eta"], list(res.coef_names), params.to_numpy()
    )
    if bias_correction:
        from ._feglm_bc import apply

        return apply(out, p, a["keep_mask"], a["eta"], family)
    return out


def refused(exc: Exception) -> bool:
    """Whether ``exc`` is a native refusal that pyfixest can resolve."""
    return _refused(exc)


__all__ = ["Plan", "plan", "fit_feols", "fit_fepois", "fit_feglm", "refused"]
