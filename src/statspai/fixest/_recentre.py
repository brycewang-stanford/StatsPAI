"""Delegated fits with a regressor far from zero.

pyfixest solves the normal equations in the units of the data. Next to an
intercept, a Unix timestamp (mean 1.7e9, a spread of days) leaves them
without a correct digit, and the fit is wrong or refused. The native engine
recentres its design (``fast._validation.recentre``); for the calls that
pyfixest runs (HC2 / HC3, Gaussian ``feglm``, IV without fixed effects) the
column is recentred in the data and the intercept is put back afterwards.
Slopes, their covariance, residuals and tests do not depend on the origin.
"""

from __future__ import annotations

import re
from typing import Any, Dict, Iterable, Set, Tuple

import numpy as np
import pandas as pd

from ..core._projection import FAR_FROM_ZERO
from ._formula_calls import _split_top

_NAME = re.compile(r"[^\W\d]\w*")


def _bare_terms(fml: str) -> Set[str]:
    """Columns that enter the right-hand side as themselves and nowhere else.

    Empty unless the model has an intercept: no fixed effects, no ``-1``,
    one model.
    """
    parts = [part.strip() for part in _split_top(fml, "|")]
    sides = [_split_top(part, "~") for part in parts if part not in ("0", "1")]
    if fml.count("~") != len(sides) or any(len(s) != 2 for s in sides):
        return set()  # fixed effects, or the bracket syntax for instruments
    right = [sides[0][1]] + [s for pair in sides[1:] for s in pair]
    terms = [t.strip() for side in right for t in _split_top(side, "+")]
    if any("-" in t or t == "0" for t in terms):
        return set()
    bare = [t for t in terms if _NAME.fullmatch(t)]
    used = _NAME.findall(fml)
    return {t for t in bare if used.count(t) == 1}


def shift_data(
    fml: str, data: pd.DataFrame, elsewhere: Iterable[Any] = ()
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """``(data, {column: what was subtracted})``; the same frame if nothing is.

    ``elsewhere`` holds the other arguments: a column they name (a cluster,
    a weight, a time variable) keeps its values.
    """
    named = set(_NAME.findall(" ".join(map(repr, elsewhere))))
    shifts: Dict[str, float] = {}
    for c in sorted(_bare_terms(fml) - named):
        if c not in data.columns or getattr(data[c], "ndim", 1) != 1:
            continue
        if not pd.api.types.is_numeric_dtype(data[c].dtype) or data[c].dtype == bool:
            continue
        v = data[c].to_numpy(dtype=float, na_value=np.nan)
        v = v[np.isfinite(v)]
        if v.size > 1 and v.min() < v.max():
            m = float(v.mean())
            if abs(m) > FAR_FROM_ZERO * float(v.std()):
                shifts[c] = m
    if not shifts:
        return data, shifts
    moved = {c: data[c].astype(float) - m for c, m in shifts.items()}
    return data.assign(**moved), shifts


def restore(out: Any, fit: Any, shifts: Dict[str, float]) -> None:
    """Report ``out`` and ``fit`` for the columns as the caller gave them."""
    from ._pyfixest_compat import pf_get, pf_set_vcov

    if not shifts:
        return
    names = [str(c) for c in fit._coefnames]
    moved = [c for c in names if c in shifts]
    if "Intercept" not in names or not moved:
        return
    i = names.index("Intercept")
    T = np.eye(len(names))
    for c in moved:
        T[i, names.index(c)] = -shifts[c]
    fit._beta_hat = T @ np.asarray(fit._beta_hat, dtype=float).ravel()
    pf_set_vcov(fit, T @ np.asarray(pf_get(fit, "_vcov"), dtype=float) @ T.T)

    b, se = float(fit._beta_hat[i]), float(np.asarray(fit.se())[i])
    half = 0.5 * float(
        out.conf_int_upper["Intercept"] - out.conf_int_lower["Intercept"]
    )
    crit = half / float(out.std_errors["Intercept"])
    out.params["Intercept"], out.std_errors["Intercept"] = b, se
    out.tvalues["Intercept"] = b / se
    out.pvalues["Intercept"] = float(np.asarray(fit.pvalue())[i])
    out.conf_int_lower["Intercept"] = b - crit * se
    out.conf_int_upper["Intercept"] = b + crit * se
    order = [names.index(str(c)) for c in out.params.index]
    V = np.asarray(pf_get(fit, "_vcov"), dtype=float)
    out.data_info["var_cov"] = V[np.ix_(order, order)]
    X = out.data_info.get("X")
    if X is not None:
        X = np.array(X, dtype=float)
        for c in moved:  # the intercept column carries the root weights
            X[:, names.index(c)] += shifts[c] * X[:, i]
        out.data_info["X"] = X
