"""Margins by alternative after ``sp.clogit(alt=...)`` (Stata ``cmclogit``).

With ``P_ij`` the probability that case ``i`` chooses alternative ``j``
and ``eta_ij = x_ij'b``:

* the predictive margin of outcome ``j`` is the average of ``P_ij`` over
  the cases that offer ``j`` (Stata ``margins`` after ``cmclogit``);
* for an alternative-specific variable ``v``, the effect of ``v`` in
  alternative ``k`` on ``Pr(j)`` is
  ``dP_ij / dv_ik = b_v P_ij (1[j = k] - P_ik)``, averaged over cases
  (``margins, dydx(v)``: one row per outcome and alternative);
* for a case-specific variable ``w`` with coefficients ``g_m`` by
  alternative (0 for the base),
  ``dP_ij / dw = P_ij (g_j - sum_m P_im g_m)``.

Standard errors are delta method with the clogit covariance and a
five-point-stencil Jacobian in the coefficients.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Union

import numpy as np
import pandas as pd
from scipy import stats

from ..exceptions import MethodIncompatibility
from ._mprobit_margins import mprobit_margins, mprobit_state

__all__ = ["choice_margins", "choice_state"]

_STENCIL = (
    (-2.0, 1.0 / 12.0),
    (-1.0, -8.0 / 12.0),
    (1.0, 8.0 / 12.0),
    (2.0, -1.0 / 12.0),
)


def choice_state(result: Any) -> Optional[Dict[str, Any]]:
    """The stored design of a ``clogit(alt=...)`` or ``mprobit`` fit, or
    None."""
    st = getattr(result, "_choice_state", None)
    return st if isinstance(st, dict) else mprobit_state(result)


class _Choice:
    def __init__(self, st: Dict[str, Any], data: Optional[pd.DataFrame]) -> None:
        from ..regression._choice_design import _same, build_choice_columns

        frame = st["frame"] if data is None else data
        need = [st["group"], st["alt"]] + st["alt_vars"] + st["case_vars"]
        missing = [c for c in need if c not in frame.columns]
        if missing:
            raise MethodIncompatibility(
                f"margins after clogit(alt=): column(s) {missing} are not in data.",
                recovery_hint="Pass the long-format data the model was fitted on.",
            )
        frame = frame.dropna(subset=need)
        # cases with exactly one chosen alternative, when the outcome is there
        y = st["y"]
        if y in frame.columns:
            pos = frame.groupby(st["group"])[y].transform(lambda s: int((s != 0).sum()))
            frame = frame.loc[pos.to_numpy() == 1]
        if frame.empty:
            raise MethodIncompatibility(
                "margins after clogit(alt=): no case left to average over.",
                recovery_hint="Pass the estimation data.",
            )
        self.st = st
        self.frame = frame
        self.X, names = build_choice_columns(frame, st)
        self.names = names
        self.codes = pd.factorize(frame[st["group"]], sort=True)[0]
        self.n_cases = int(self.codes.max()) + 1
        alt_vals = frame[st["alt"]].to_numpy()
        self.levels = list(st["levels"])
        self.alt_idx = np.array(
            [
                next(i for i, lev in enumerate(self.levels) if _same(a, lev))
                for a in alt_vals
            ]
        )
        self.theta = np.asarray(st["theta"], dtype=float)
        self.V = np.asarray(st["vcov"], dtype=float)

    def probs(self, theta: np.ndarray) -> np.ndarray:
        eta = self.X @ theta
        top = np.full(self.n_cases, -np.inf)
        np.maximum.at(top, self.codes, eta)
        e = np.exp(eta - top[self.codes])
        den = np.bincount(self.codes, weights=e, minlength=self.n_cases)
        return np.asarray(e / den[self.codes])

    def by_alt_mean(self, v: np.ndarray) -> np.ndarray:
        """Average of a row quantity over the rows of each alternative."""
        out = np.empty(len(self.levels))
        for j in range(len(self.levels)):
            m = self.alt_idx == j
            out[j] = v[m].mean() if m.any() else np.nan
        return out

    def case_sum(self, v: np.ndarray) -> np.ndarray:
        out = np.bincount(self.codes, weights=v, minlength=self.n_cases)
        return np.asarray(out[self.codes])

    def inference(self, f: Callable[[np.ndarray], np.ndarray]) -> Any:
        th = self.theta
        est = np.asarray(f(th), dtype=float)
        J = np.zeros((est.size, th.size))
        for j in range(th.size):
            h = (
                1e-4
                * max(1.0, abs(th[j]))
                / max(1.0, float(np.max(np.abs(self.X[:, j]))))
            )
            acc = np.zeros(est.size)
            for s, c in _STENCIL:
                t = th.copy()
                t[j] += s * h
                acc += c * np.asarray(f(t), dtype=float)
            J[:, j] = acc / h
        se = np.sqrt(np.clip(np.einsum("ij,jk,ik->i", J, self.V, J), 0.0, None))
        return est, se


def _rows(
    est: np.ndarray, se: np.ndarray, meta: List[Dict[str, Any]], alpha: float, col: str
) -> pd.DataFrame:
    crit = stats.norm.ppf(1 - alpha / 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = est / se
    out = pd.DataFrame(meta)
    out[col] = est
    out["se"] = se
    out["z"] = z
    out["pvalue"] = 2 * stats.norm.sf(np.abs(z))
    out["ci_lower"] = est - crit * se
    out["ci_upper"] = est + crit * se
    return out


def choice_margins(
    result: Any,
    variables: Union[str, Sequence[str], None] = None,
    data: Optional[pd.DataFrame] = None,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Predictive margins (``variables=None``) or dy/dx by alternative.

    Returns a DataFrame. Without ``variables``: one row per outcome with
    ``margin`` (Stata ``margins`` after ``cmclogit``). With variables: for
    an alternative-specific variable one row per (``outcome``,
    ``alternative``) pair, the effect on ``Pr(outcome)`` of the variable in
    ``alternative``; for a case variable one row per ``outcome``
    (``alternative`` is None). Columns ``dy/dx``, ``se``, ``z``,
    ``pvalue``, ``ci_lower``, ``ci_upper``.
    """
    st = choice_state(result)
    if st is None:
        raise MethodIncompatibility(
            "choice margins need a sp.clogit fit with alt= (the alternative "
            "column), which records the alternative of every row.",
            recovery_hint="Refit with sp.clogit(..., alt='<alternative column>').",
        )
    if mprobit_state(result) is not None:
        names = [variables] if isinstance(variables, str) else variables
        return mprobit_margins(result, st, names, data, alpha)
    ch = _Choice(st, data)
    levels = ch.levels
    if variables is None:

        def f_pred(th: np.ndarray) -> np.ndarray:
            return ch.by_alt_mean(ch.probs(th))

        est, se = ch.inference(f_pred)
        meta = [{"outcome": lev} for lev in levels]
        return _rows(est, se, meta, alpha, "margin")

    names = [variables] if isinstance(variables, str) else list(variables)
    pieces: List[pd.DataFrame] = []
    for var in names:
        if var in st["alt_vars"]:
            col = ch.names.index(var)
            for k, lev_k in enumerate(levels):
                in_k = (ch.alt_idx == k).astype(float)

                def f_alt(
                    th: np.ndarray, _col: int = col, _ink: Any = in_k
                ) -> np.ndarray:
                    P = ch.probs(th)
                    Pk = ch.case_sum(P * _ink)
                    d = th[_col] * P * (_ink - Pk)
                    return ch.by_alt_mean(d)

                est, se = ch.inference(f_alt)
                meta = [
                    {"variable": var, "outcome": lev, "alternative": lev_k}
                    for lev in levels
                ]
                pieces.append(_rows(est, se, meta, alpha, "dy/dx"))
        elif var in st["case_vars"]:
            cols = [
                ch.names.index(f"{lev}:{var}") if f"{lev}:{var}" in ch.names else -1
                for lev in levels
            ]

            def f_case(th: np.ndarray, _cols: List[int] = cols) -> np.ndarray:
                P = ch.probs(th)
                g = np.array([th[c] if c >= 0 else 0.0 for c in _cols])[ch.alt_idx]
                gbar = ch.case_sum(P * g)
                return ch.by_alt_mean(P * (g - gbar))

            est, se = ch.inference(f_case)
            meta = [
                {"variable": var, "outcome": lev, "alternative": None} for lev in levels
            ]
            pieces.append(_rows(est, se, meta, alpha, "dy/dx"))
        else:
            raise MethodIncompatibility(
                f"margins after clogit(alt=): {var!r} is neither an "
                "alternative-specific regressor nor a case variable.",
                recovery_hint=f"Variables: {st['alt_vars'] + st['case_vars']}.",
            )
    return pd.concat(pieces, ignore_index=True)
