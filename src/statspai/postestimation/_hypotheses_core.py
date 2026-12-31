"""Restrictions, equivalence tests and joint Wald tests of estimates.

Behind :func:`sp.hypotheses` and the ``hypothesis=`` / ``equivalence=``
arguments of the marginaleffects-style functions.
"""

from __future__ import annotations

import numbers
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .._deferred import stats
from ..core._joint_wald import testable_restrictions
from ..exceptions import MethodIncompatibility
from ._covariance import AttrArray
from ._hypothesis_formula import (
    Restrictions,
    formula_restrictions,
    is_formula,
    matrix_restrictions,
)

_B_INDEX = re.compile(r"(?<!\w)b(\d+)(?!\w)")


def _table_jacobian(table: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    """The Jacobian of the rows of ``table`` and the coefficient covariance.

    The Jacobian is stored for the rows the table was built with; a subset
    (``tab.iloc[[0, 2]]``, ``tab[tab.term == "x"]``) keeps the attrs of the
    whole table, so its rows are picked by index label.
    """
    jac = table.attrs.get("jacobian")
    V = table.attrs.get("vcov_coefficients")
    if jac is None or V is None:
        raise MethodIncompatibility(
            "hypotheses: this table does not carry its Jacobian; pass a "
            "table from sp.predictions / comparisons / slopes or a fit.",
            recovery_hint="Pass the table returned by sp.avg_slopes / "
            "avg_comparisons / avg_predictions (or a subset of its rows).",
        )
    J = np.asarray(jac, dtype=float)
    rows = _row_positions(table)
    if rows is not None:
        J = J[rows]
    elif J.shape[0] != len(table):
        raise MethodIncompatibility(
            f"hypotheses: the table has {len(table)} rows but its Jacobian "
            f"has {J.shape[0]}.",
            recovery_hint="Test on the table returned by the marginaleffects "
            "function.",
        )
    return J, np.asarray(V, dtype=float)


def _row_positions(table: pd.DataFrame) -> Optional[List[int]]:
    """Positions of the rows of ``table`` in the table it was cut from;
    None when it is that table."""
    labels = table.attrs.get("jacobian_index")
    if labels is None or tuple(table.index) == tuple(labels):
        return None
    pos = {lab: i for i, lab in enumerate(labels)}
    try:
        rows = [pos[lab] for lab in table.index]
    except (KeyError, TypeError):
        rows = None
    if rows is None or len(set(table.index)) != len(table.index):
        raise MethodIncompatibility(
            "hypotheses: the rows of this table are not rows of the table "
            "its Jacobian was computed for (re-indexed or combined "
            "tables lose the link).",
            recovery_hint="Test on the table returned by the "
            "marginaleffects function, or on a subset of its rows that "
            "keeps the original index.",
        )
    return rows


def _is_number(value: Any) -> bool:
    return isinstance(value, numbers.Real) and not isinstance(value, (bool, np.bool_))


def _restrictions(
    hypothesis: Any,
    beta: np.ndarray,
    names: List[str],
    table: Optional[pd.DataFrame],
) -> Restrictions:
    """``hypothesis`` as functions of the estimates ``beta``."""
    if is_formula(hypothesis):
        return formula_restrictions(hypothesis, beta, table, names)
    if isinstance(hypothesis, (np.ndarray, pd.DataFrame)) or (
        isinstance(hypothesis, (list, tuple))
        and len(hypothesis) > 0
        and all(_is_number(v) for v in hypothesis)
    ):
        parsed = matrix_restrictions(hypothesis, beta.size)
        return parsed._replace(value=parsed.gradient @ beta)
    texts = _hypothesis_list(hypothesis)
    pairs = [_parse_restriction(h, beta, names) for h in texts]
    return Restrictions(
        pd.DataFrame({"term": texts}),
        np.array([v for v, _ in pairs]),
        np.vstack([g for _, g in pairs]),
        0.0,
    )


def hypothesis_table(
    hypothesis: Any,
    beta: np.ndarray,
    jac: Optional[np.ndarray],
    V: Optional[np.ndarray],
    names: List[str],
    table: Optional[pd.DataFrame],
    df: float,
    conf_level: float,
) -> pd.DataFrame:
    """One row per hypothesis, with inference when ``jac`` is given.

    ``jac`` (rows: estimates) and ``V`` give the covariance of the
    estimates, ``jac V jac'``.
    """
    from ._me_model import inference_columns

    found = _restrictions(hypothesis, beta, names, table)
    out = found.labels.copy()
    out["estimate"] = found.value
    out.attrs.update(
        {
            "function": "hypotheses",
            "conf_level": conf_level,
            "df": df,
            "jacobian_index": tuple(out.index),
            "null": found.null,
        }
    )
    if jac is None or V is None:
        return out
    J = found.gradient @ jac
    se = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", J, V, J), 0.0))
    columns = inference_columns(found.value, se, df, conf_level, found.null)
    known = se > 0
    for name, column in columns.items():
        if name in ("statistic", "p_value"):
            column = np.where(known, column, np.nan)
        out[name] = column
    out.attrs.update(
        {
            "jacobian": AttrArray(J),
            "vcov_coefficients": AttrArray(V),
        }
    )
    return out


def equivalence_columns(
    table: pd.DataFrame, bounds: Any, fn: str = "hypotheses"
) -> pd.DataFrame:
    """Add the two one-sided tests against ``bounds = (low, high)``.

    ``statistic_noninf = (estimate - low) / se`` with its upper-tail
    probability, ``statistic_nonsup = (estimate - high) / se`` with its
    lower-tail probability, and ``p_value_equiv``, the larger of the two
    (TOST), on the reference distribution of the table.
    """
    try:
        low, high = (float(b) for b in bounds)
    except (TypeError, ValueError):
        low, high = np.nan, np.nan
    if not low <= high:
        raise MethodIncompatibility(
            f"{fn}: equivalence= needs two numbers (low, high) with low <= "
            f"high; got {bounds!r}.",
            recovery_hint="The interval of values that count as equivalent, "
            "e.g. equivalence=(-0.1, 0.1).",
        )
    if "std_error" not in table.columns:
        raise MethodIncompatibility(
            f"{fn}: equivalence= tests need standard errors, which this table "
            "does not have.",
            recovery_hint="Keep vcov=True; for a machine-learning model there "
            "are none to use.",
        )
    df = float(table.attrs.get("df", np.inf))
    dist = stats.norm if not np.isfinite(df) else stats.t(df)
    est = table["estimate"].to_numpy(dtype=float)
    se = table["std_error"].to_numpy(dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        noninf, nonsup = (est - low) / se, (est - high) / se
    out = table.copy()
    out["statistic_noninf"] = noninf
    out["statistic_nonsup"] = nonsup
    out["p_value_noninf"] = dist.sf(noninf)
    out["p_value_nonsup"] = dist.cdf(nonsup)
    out["p_value_equiv"] = np.maximum(out["p_value_noninf"], out["p_value_nonsup"])
    out.attrs.update(table.attrs)
    out.attrs["equivalence"] = (low, high)
    return out


def _hypothesis_list(hypothesis: Any) -> List[str]:
    if isinstance(hypothesis, str):
        return [hypothesis]
    try:
        texts = list(hypothesis)
    except TypeError:
        texts = None
    if not texts or not all(isinstance(h, str) for h in texts):
        raise MethodIncompatibility(
            "hypotheses: `hypothesis` must be a string or a list of strings; "
            f"got {hypothesis!r}.",
            recovery_hint='E.g. "x1 = 0" or ["x1 = 0", "x2 = 0"].',
        )
    return texts


def _parse_restriction(
    hypothesis: str, beta: np.ndarray, names: List[str]
) -> Tuple[float, np.ndarray]:
    """Value of ``lhs - rhs`` at ``beta`` and its gradient."""
    from .nlcom import _evaluate

    text = hypothesis.strip()
    if text.count("=") > 1 or "==" in text:
        raise MethodIncompatibility(
            "hypotheses: use a single '='.",
            recovery_hint="Write one restriction per string.",
        )
    if "=" in text:
        lhs, rhs = text.split("=")
        text = f"({lhs}) - ({rhs})"
    lookup: Dict[str, int] = {}
    for i in range(beta.size):
        lookup[f"b{i + 1}"] = i
    for i, n in enumerate(names):
        if n.isidentifier():
            lookup.setdefault(n, i)
    for m in _B_INDEX.finditer(text):
        if (
            f"b{m.group(1)}" in names
            and names.index(f"b{m.group(1)}") != int(m.group(1)) - 1
        ):
            # b2 is the second estimate, and also the name of another one
            raise MethodIncompatibility(
                f"hypotheses: {m.group(0)!r} in {hypothesis!r} is both the "
                f"position of an estimate and the name of coefficient "
                f"{names.index(m.group(0)) + 1}.",
                recovery_hint="Rename the regressor (e.g. b1 -> b1_), so "
                "positions b1, b2 ... are unambiguous.",
                diagnostics={"names": list(names)},
            )
        if int(m.group(1)) > beta.size or int(m.group(1)) < 1:
            raise MethodIncompatibility(
                f"hypotheses: b{m.group(1)} is out of range (1..{beta.size})."
            )
    try:
        value, grad = _evaluate(text.replace("^", "**"), beta, lookup, hypothesis)
    except MethodIncompatibility as exc:
        if "is not a valid expression" in str(exc) or (
            "it is not an arithmetic expression" in str(exc)
        ):
            raise MethodIncompatibility(
                f"hypotheses: cannot parse {hypothesis!r}."
            ) from exc
        raise
    return float(value), np.asarray(grad, dtype=float).reshape(-1)


def _joint_wald(
    result: Any,
    hypothesis: Any,
    joint: Any,
    joint_test: str,
    df: Any,
    beta: np.ndarray,
    cov: np.ndarray,
    names: List[str],
) -> pd.DataFrame:
    """One Wald test of several (possibly non-linear) restrictions."""
    test = str(joint_test).lower()
    if test not in ("f", "chisq"):
        raise MethodIncompatibility(
            f"hypotheses: joint_test must be 'f' or 'chisq'; got {joint_test!r}.",
            recovery_hint="Use joint_test='f' or joint_test='chisq'.",
        )
    if joint is True:
        if hypothesis is None:
            labels = names or [f"b{i + 1}" for i in range(beta.size)]
            texts = [f"{lab} = 0" for lab in labels]
            G = np.eye(beta.size)
            g = beta.copy()
        else:
            texts = _hypothesis_list(hypothesis)
            parsed = [_parse_restriction(h, beta, names) for h in texts]
            g = np.array([v for v, _ in parsed])
            G = np.vstack([gr for _, gr in parsed])
    else:
        if hypothesis is not None:
            raise MethodIncompatibility(
                "hypotheses: pass either joint=[names] or hypothesis with "
                "joint=True, not both.",
                recovery_hint='Use joint=["x1", "x2"] alone, or '
                'hypothesis=["x1 = 0", "x2 = 0"], joint=True.',
            )
        wanted = [joint] if isinstance(joint, str) else list(joint)
        idx = []
        for w in wanted:
            w = str(w)
            m = re.fullmatch(r"b(\d+)", w)
            if w in names:
                idx.append(names.index(w))
            elif m and 1 <= int(m.group(1)) <= beta.size:
                idx.append(int(m.group(1)) - 1)
            else:
                raise MethodIncompatibility(
                    f"hypotheses: {w!r} is not an estimate of this result.",
                    recovery_hint=f"Name one of {names or 'b1, b2, ...'}.",
                    diagnostics={"available": names},
                )
        texts = [f"{wanted[j]} = 0" for j in range(len(idx))]
        G = np.eye(beta.size)[idx]
        g = beta[idx]
    q = G.shape[0]
    M = G @ cov @ G.T
    kept = testable_restrictions(M, np.abs(G) @ np.abs(beta))
    if len(kept) < q:
        raise MethodIncompatibility(
            "hypotheses: the restrictions are linearly dependent (or one has "
            "zero variance); their Wald statistic is not defined.",
            recovery_hint="Drop the redundant restriction(s).",
            diagnostics={"n_restrictions": q, "rank": len(kept)},
        )
    W = float(g @ np.linalg.solve(M, g))
    row: Dict[str, Any] = {"hypothesis": "; ".join(texts)}
    if test == "chisq":
        row.update(statistic=W, p_value=float(stats.chi2.sf(W, q)), df1=q)
    else:
        if df is not None and df != "model":
            df2 = float(df)
        else:
            df2 = _residual_df(result, beta.size)
        F = W / q
        p = stats.f.sf(F, q, df2) if np.isfinite(df2) else stats.chi2.sf(W, q)
        row.update(statistic=F, p_value=float(p), df1=q, df2=df2)
    row["test"] = test
    return pd.DataFrame([row])


def _residual_df(result: Any, k: int) -> float:
    """Residual degrees of freedom ``n - k`` (marginaleffects' F ``df2``)."""
    if isinstance(result, pd.DataFrame):
        return float("inf")
    di = getattr(result, "data_info", None) or {}
    dr = di.get("df_resid")
    if dr is not None:
        try:
            v = float(dr)
            if np.isfinite(v) and v > 0:
                return v
        except (TypeError, ValueError):
            pass
    n = di.get("nobs", getattr(result, "nobs", None))
    try:
        return float(int(n) - k)
    except (TypeError, ValueError):
        return float("inf")
