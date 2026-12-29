"""Shared by the posteriors built from moment conditions (``sp.bayes_ivqr``,
``sp.betel``): the data of an instrumental-variable formula and an adaptive
Metropolis sampler for a log density without closed-form conditionals."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import linalg

from ..core._linalg import lstsq as _lstsq
from ..core._linalg import matrix_rank as _matrix_rank
from ..core.utils import create_design_matrices
from ..exceptions import DataInsufficient, MethodIncompatibility

_IV_PART = re.compile(r"\(([^()~]*(?:\([^()]*\)[^()~]*)*)~((?:[^()]|\([^()]*\))*)\)")


@dataclass
class IVData:
    """``y = W theta + u`` with instruments ``Z`` (exogenous regressors
    included)."""

    y: np.ndarray
    W: np.ndarray
    Z: np.ndarray
    names: List[str]
    znames: List[str]
    index: pd.Index
    lhs: str

    def two_stage(self) -> np.ndarray:
        P = self.Z @ _lstsq(self.Z, self.W, rcond=None)[0]
        return np.asarray(_lstsq(P, self.y, rcond=None)[0])


def iv_data(formula: str, data: pd.DataFrame, who: str, need_iv: bool) -> IVData:
    """Parse ``"y ~ x + (d1 + d2 ~ z1 + z2)"`` on the complete rows."""
    if not isinstance(data, pd.DataFrame):
        raise MethodIncompatibility(f"{who}: data must be a pandas DataFrame.")
    lhs, sep, rhs = formula.partition("~")
    part = _IV_PART.findall(rhs)
    if not sep or len(part) > 1 or (need_iv and not part):
        raise MethodIncompatibility(
            f"{who}: the formula must look like 'y ~ x + (d ~ z1 + z2)'; got "
            f"{formula!r}."
        )
    frame = data.reset_index(drop=True)
    if not part:
        y, X = create_design_matrices(formula, frame)
        idx, W, Z = X.index, X, X
        names = [str(c) for c in X.columns]
        zn = names
    else:
        endog, inst = part[0]
        exog = _IV_PART.sub("", rhs)
        exog = re.sub(r"\+\s*\+", "+", exog).strip().strip("+").strip() or "1"
        y, X = create_design_matrices(f"{lhs} ~ {exog}", frame)
        _, D = create_design_matrices(f"{lhs} ~ 0 + {endog}", frame)
        _, Z0 = create_design_matrices(f"{lhs} ~ 0 + {inst}", frame)
        idx = X.index.intersection(D.index).intersection(Z0.index)
        X, D, Z0, y = X.loc[idx], D.loc[idx], Z0.loc[idx], y.loc[idx]
        new = [c for c in Z0.columns if c not in X.columns]
        if len(new) < D.shape[1]:
            raise MethodIncompatibility(
                f"{who}: {D.shape[1]} endogenous regressors need at least as many "
                f"excluded instruments; got {len(new)}."
            )
        W = pd.concat([X, D], axis=1)
        Z = pd.concat([X, Z0[new]], axis=1)
        names, zn = [str(c) for c in W.columns], [str(c) for c in Z.columns]
    Wm, Zm = W.to_numpy(dtype=float), Z.to_numpy(dtype=float)
    yv = np.asarray(y, dtype=float).reshape(len(idx), -1)[:, 0]
    for nm, m in (("regressors", Wm), ("instruments", Zm)):
        if _matrix_rank(m) < m.shape[1]:
            raise MethodIncompatibility(
                f"{who}: the {nm} are collinear.",
                recovery_hint="Drop a redundant column.",
            )
    if len(yv) < Zm.shape[1] + 5:
        raise DataInsufficient(
            f"{who}: {len(yv)} complete rows for {Zm.shape[1]} moment conditions."
        )
    names = ["Intercept" if c == "const" else c for c in names]
    zn = ["Intercept" if c == "const" else c for c in zn]
    return IVData(yv, Wm, Zm, names, zn, data.index[idx], lhs.strip())


class AdaptiveMH:
    """Random-walk and independence (multivariate t) Metropolis moves drawn at
    random. Their centre and covariance follow the chain during the burn-in
    and stay fixed afterwards, so the kept draws come from a fixed kernel."""

    def __init__(
        self,
        log_post: Callable[[np.ndarray], float],
        centre: np.ndarray,
        cov: np.ndarray,
        dof: float = 5.0,
    ) -> None:
        self.f = log_post
        self.centre, self.cov = np.asarray(centre, float), np.asarray(cov, float)
        self.k = self.centre.size
        self.dof = dof

    def start(self, rng: np.random.Generator, jitter: bool) -> Dict[str, Any]:
        L = linalg.cholesky(self.cov, lower=True)
        t, lp = self.centre.copy(), self.f(self.centre)
        if jitter:
            for _ in range(50):
                c = self.centre + L @ rng.standard_normal(self.k) * 1.5
                v = self.f(c)
                if np.isfinite(v):
                    t, lp = c, v
                    break
        if not np.isfinite(lp):
            raise MethodIncompatibility(
                "The log posterior is not finite at the starting value."
            )
        return {"t": t, "lp": lp, "m": self.centre, "L": L, "s": 2.4 / self.k**0.5}

    def _lq(self, t: np.ndarray, st: Dict[str, Any]) -> float:
        z = linalg.solve_triangular(
            st["L"], t - st["m"], lower=True, check_finite=False
        )
        return float(-0.5 * (self.dof + self.k) * np.log1p(z @ z / (1.3 * self.dof)))

    def step(
        self, rng: np.random.Generator, st: Dict[str, Any]
    ) -> Tuple[Dict[str, Any], float]:
        t, lp, acc = st["t"], st["lp"], 0.0
        u = rng.random(2)
        z = st["L"] @ rng.standard_normal(self.k)
        c = t + st["s"] * z
        v = self.f(c)
        if np.log(u[0]) < v - lp:
            t, lp, acc = c, v, 0.5
        z = st["L"] @ rng.standard_normal(self.k)
        c = st["m"] + z * np.sqrt(1.3 * self.dof / rng.chisquare(self.dof))
        v = self.f(c)
        if np.log(u[1]) < v - lp + self._lq(t, st) - self._lq(c, st):
            t, lp, acc = c, v, acc + 0.5
        return {**st, "t": t, "lp": lp}, acc

    def adapt(self, acc: float, st: Dict[str, Any], i: int) -> Dict[str, Any]:
        hist = st.get("h", [])
        hist.append(st["t"])
        st = {**st, "h": hist}
        if (i + 1) % 100 == 0 and i >= 199:
            H = np.array(hist[len(hist) // 3 :])
            S: np.ndarray = np.cov(H, rowvar=False).reshape(self.k, self.k)
            moved = len(np.unique(H[:, 0]))
            if moved > 10 * self.k:
                S = S + 1e-8 * np.diag(np.diag(self.cov))
                try:
                    L = linalg.cholesky(S, lower=True)
                    st = {**st, "m": H.mean(axis=0), "L": L}
                except linalg.LinAlgError:
                    # a direction has not moved yet: keep the last proposal
                    pass
        return st

    def row(self, st: Dict[str, Any], rng: np.random.Generator) -> np.ndarray:
        return np.asarray(st["t"])


def drop_history(ends: List[Dict[str, Any]]) -> None:
    """Remove the burn-in path from the states kept for ``continue_from``."""
    for e in ends:
        if isinstance(e.get("state"), dict):
            e["state"] = {k: v for k, v in e["state"].items() if k != "h"}


def coefficient_prior(
    k: int, mean: Any, var: Any, df: Optional[float], who: str
) -> Tuple[np.ndarray, np.ndarray, Callable[[np.ndarray], float], str]:
    """Independent normal or Student-t priors: location, scale, log density."""
    from scipy import special

    m = np.broadcast_to(np.asarray(mean, dtype=float), (k,)).copy()
    v = np.broadcast_to(np.asarray(var, dtype=float), (k,)).copy()
    if np.any(~(v > 0)):
        raise MethodIncompatibility(f"{who}: prior_var must be positive.")
    if df is None:
        c = -0.5 * np.log(2 * np.pi * v).sum()
        return (
            m,
            np.sqrt(v),
            lambda t: float(c - 0.5 * ((t - m) ** 2 / v).sum()),
            "independent normal, as given by prior_mean and prior_var",
        )
    if not df > 0:
        raise MethodIncompatibility(f"{who}: prior_df must be positive; got {df}.")
    c = (
        k * (special.gammaln((df + 1) / 2) - special.gammaln(df / 2))
        - 0.5 * np.log(np.pi * df * v).sum()
    )
    return (
        m,
        np.sqrt(v),
        lambda t: float(c - 0.5 * (df + 1) * np.log1p((t - m) ** 2 / (df * v)).sum()),
        f"independent Student t({df:g}), location prior_mean, squared scale prior_var",
    )


__all__ = [
    "AdaptiveMH",
    "IVData",
    "coefficient_prior",
    "drop_history",
    "iv_data",
]
