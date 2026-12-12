"""Margins by alternative after ``sp.mprobit`` (Stata ``cmmprobit``).

The table is the one :mod:`._choice_margins` gives after
``sp.clogit(alt=)``: with ``P_ij`` the probability that case ``i`` chooses
alternative ``j`` and ``V_ik`` the utility of alternative ``k``,

* the predictive margin of outcome ``j`` is the average of ``P_ij``;
* an alternative-specific variable with coefficient ``b`` changes
  ``Pr(j)`` through the utility of one alternative ``k``:
  ``b dP_ij / dV_ik``;
* a case variable with coefficients ``g_k`` (0 for the base) changes every
  utility: ``sum_k g_k dP_ij / dV_ik``.

The probabilities are the deterministic quadrature the fit finished with.
Their first and second derivatives in the utilities and the covariance
parameters are five-point central differences; the delta-method Jacobian in
all parameters follows by the chain rule.
"""

from __future__ import annotations

import functools
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from ..exceptions import MethodIncompatibility
from ._covariance import require_covariance

#: step of the stencils, in a utility (the errors have a standard deviation
#: near one) or a covariance parameter (a log or an element of a Cholesky
#: factor). Truncation is of order 1e-9, rounding of order 1e-12.
_STEP = 1e-2


def mprobit_state(result: Any) -> Optional[Dict[str, Any]]:
    """The design and parameters a ``sp.mprobit`` fit carries, or None."""
    pred = getattr(result, "predict", None)
    if not isinstance(pred, functools.partial):
        return None
    if getattr(pred.func, "__name__", "") != "bound_mprobit_predict" or not pred.args:
        return None
    state = dict(pred.args[0])
    state["alt_vars"], state["case_vars"] = list(state["xs"]), list(state["zs"])
    return state


class _MProbit:
    def __init__(
        self, result: Any, st: Dict[str, Any], data: Optional[pd.DataFrame]
    ) -> None:
        from ..regression._mprobit_predict import _design_on, choice_probabilities

        if data is None:
            self.design = np.asarray(st["design"], dtype=float)
        else:
            cols = [st["chid"], st["alt"]] + st["alt_vars"] + st["case_vars"]
            present = [c for c in cols if c in data.columns]
            # rows the fit dropped for a missing value; a case that loses a
            # row is then refused as incomplete, as at fit time
            dep = (getattr(result, "data_info", None) or {}).get("dependent_var")
            if dep in data.columns:
                present.append(dep)
            self.design, _ = _design_on(data.dropna(subset=present), st)
        self.st = st
        self.alts = list(st["alts"])
        self.k_beta = int(st["k_beta"])
        self.theta = np.asarray(st["theta"], dtype=float)
        self.V = require_covariance(result, np.ones((1, self.theta.size)), "margins")
        self._prob = choice_probabilities
        self._differentiate()

    def _differentiate(self) -> None:
        """Average probabilities and their derivatives at the estimate.

        ``pbar[j]``; ``G[j, k] = mean dP_j / dV_k``; ``dp[j, m]`` and
        ``dG[j, k, m]``, the derivatives of those two in parameter ``m``.

        Second derivatives come from lines: along ``e_a + e_b`` the second
        derivative is ``F_aa + 2 F_ab + F_bb``. A common shift of the
        utilities changes nothing, so the last utility is minus the others.
        """
        J, k_total = len(self.alts), self.theta.size
        d, k_cov = J - 1, k_total - self.k_beta
        base_v = self.design @ self.theta[: self.k_beta]
        q = d + k_cov

        def at(s: np.ndarray) -> np.ndarray:
            th = self.theta.copy()
            th[self.k_beta :] += s[d:]
            V = base_v.copy()
            V[:, :d] += s[:d]
            return np.asarray(self._prob(V, th, self.st))

        p0 = at(np.zeros(q))

        def line(direction: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            m2, m1, p1, p2 = (at(t * _STEP * direction) for t in (-2.0, -1.0, 1.0, 2.0))
            first = (m2 - 8.0 * m1 + 8.0 * p1 - p2) / (12.0 * _STEP)
            second = (-m2 + 16.0 * m1 - 30.0 * p0 + 16.0 * p1 - p2) / (12.0 * _STEP**2)
            return first, second

        unit = np.eye(q)
        own = [line(unit[a]) for a in range(q)]
        # case by outcome by utility, then by (utility or parameter)
        full = np.vstack([np.eye(d), -np.ones(d)])  # all J utilities from d
        H = np.zeros(p0.shape + (d, q))
        for a in range(d):
            H[:, :, a, a] = own[a][1]
            for b in range(a + 1, q):
                mixed = (line(unit[a] + unit[b])[1] - own[a][1] - own[b][1]) / 2.0
                H[:, :, a, b] = mixed
                if b < d:
                    H[:, :, b, a] = mixed
        first = np.stack([own[a][0] for a in range(d)], axis=2) @ full.T
        n = p0.shape[0]
        self.pbar = p0.mean(axis=0)
        self.G = first.mean(axis=0)
        self.dp = np.zeros((J, k_total))
        self.dG = np.zeros((J, J, k_total))
        self.dp[:, : self.k_beta] = np.einsum("ijl,ilm->jm", first, self.design) / n
        HV = np.einsum("ijab,ka,lb->ijkl", H[:, :, :, :d], full, full)
        self.dG[:, :, : self.k_beta] = (
            np.einsum("ijkl,ilm->jkm", HV, self.design, optimize=True) / n
        )
        for m in range(k_cov):
            self.dp[:, self.k_beta + m] = own[d + m][0].mean(axis=0)
            self.dG[:, :, self.k_beta + m] = H[:, :, :, d + m].mean(axis=0) @ full.T

    def effect(self, position: List[Optional[int]]) -> Tuple[np.ndarray, np.ndarray]:
        """Average change of each ``Pr(j)`` when utility ``k`` moves at the
        rate of parameter ``position[k]`` (None: it does not move)."""
        rate = np.array([0.0 if c is None else self.theta[c] for c in position])
        jac = np.einsum("jkm,k->jm", self.dG, rate)
        for k, c in enumerate(position):
            if c is not None:
                jac[:, c] += self.G[:, k]
        return self.G @ rate, self.se(jac)

    def se(self, jac: np.ndarray) -> np.ndarray:
        var = np.einsum("ij,jk,ik->i", jac, self.V, jac)
        return np.asarray(np.sqrt(np.clip(var, 0.0, None)))


def mprobit_margins(
    result: Any,
    st: Dict[str, Any],
    variables: Optional[Sequence[str]],
    data: Optional[pd.DataFrame],
    alpha: float,
) -> pd.DataFrame:
    """Predictive margins (``variables=None``) or dy/dx by alternative."""
    from ._choice_margins import _rows

    known = st["alt_vars"] + st["case_vars"]
    unknown = [v for v in variables or () if v not in known]
    if unknown:
        raise MethodIncompatibility(
            f"margins after mprobit: {unknown} are neither alternative-specific "
            "regressors nor case variables of the fit.",
            recovery_hint=f"Variables: {known}.",
            diagnostics={"unknown": unknown, "available": known},
        )
    mp = _MProbit(result, st, data)
    alts = mp.alts
    if variables is None:
        meta: List[Dict[str, Any]] = [{"outcome": a} for a in alts]
        return _rows(mp.pbar, mp.se(mp.dp), meta, alpha, "margin")
    names = list(st["names"])
    pieces: List[pd.DataFrame] = []
    for var in variables:
        if var in st["alt_vars"]:
            col = names.index(var)
            for k, alt in enumerate(alts):
                est, se = mp.effect([col if i == k else None for i in range(len(alts))])
                meta = [
                    {"variable": var, "outcome": a, "alternative": alt} for a in alts
                ]
                pieces.append(_rows(est, se, meta, alpha, "dy/dx"))
            continue
        est, se = mp.effect(
            [None if a == st["base"] else names.index(f"{a}:{var}") for a in alts]
        )
        meta = [{"variable": var, "outcome": a, "alternative": None} for a in alts]
        pieces.append(_rows(est, se, meta, alpha, "dy/dx"))
    return pd.concat(pieces, ignore_index=True)


__all__ = ["mprobit_margins", "mprobit_state"]
