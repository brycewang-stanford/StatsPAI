"""Predictive margins and marginal effects after ``sp.fmm``.

The counterpart of Stata's ``margins`` after ``fmm``. A prediction
(the mixture mean, a class mean or a class probability) is averaged over the
estimation sample, with the covariates as observed or moved by ``at``; a
marginal effect is the average of its derivative in a covariate, or of its
discrete change for a factor. Standard errors are by the delta method with
the covariates held fixed (Stata's default), the Jacobian in the parameters
by the complex step.
"""

from __future__ import annotations

import itertools
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .._deferred import stats
from ..exceptions import ColumnNotFound, MethodIncompatibility
from . import _fmm_core as core
from ._fmm_inference import _cs_jacobian, design_on, mixture_mean
from ._optim_helpers import se_from_vcov

_KINDS = ("marginal", "mu", "classpr")
_Design = Tuple[np.ndarray, np.ndarray]


def _is_factor(formula: str, name: str, col: pd.Series) -> bool:
    if not pd.api.types.is_numeric_dtype(col) or pd.api.types.is_bool_dtype(col):
        return True
    return bool(re.search(rf"\b(?:C|factor)\(\s*{re.escape(name)}\b", formula)) or bool(
        re.search(rf"\bi\.{re.escape(name)}\b", formula)
    )


@dataclass
class FMMMargins:
    """What the margins need from the fit."""

    model: core.MixtureModel
    theta: np.ndarray
    V: np.ndarray
    formula: str
    xnames: List[str]
    zcols: List[str]
    frame: pd.DataFrame
    depvar: str
    alpha: float
    design: Any = None

    # ------------------------------------------------------------------
    def _design(self, frame: pd.DataFrame) -> _Design:
        dep = self.formula.split("~", 1)[0].strip().strip("`")
        filled = frame.assign(**{dep: 1.0}) if dep.isidentifier() else frame
        X, Z, _, rows = design_on(
            self.formula, filled, self.xnames, self.zcols, self.design
        )
        if len(rows) != len(frame):
            raise MethodIncompatibility(
                "fmm.margins: the covariate values requested make rows of the "
                "design missing.",
                recovery_hint="Check the values given in at=.",
            )
        return X, Z

    def _average(
        self, theta: np.ndarray, d: _Design, what: str
    ) -> Tuple[np.ndarray, List[Tuple[Optional[int], Any]]]:
        """Weighted average of a prediction, flattened over (class,
        outcome), and what each entry is."""
        m = self.model
        X, Z = d
        wn = m.w / m.w.sum()
        K = range(1, m.K + 1)
        if what == "classpr":
            return wn @ np.exp(m.class_log_prior(theta, Z)), [(k, None) for k in K]
        mu = m.class_mean(theta, X)
        outs: Sequence[Any] = [None]
        if mu.ndim == 3:
            assert m.density is not None
            outs = m.density.outcomes
        if what == "mu":
            avg = np.tensordot(wn, mu, axes=1)
            return np.ravel(avg), [(k, o) for k in K for o in outs]
        avg = wn @ mixture_mean(np.exp(m.class_log_prior(theta, Z)), mu)
        return np.atleast_1d(avg), [(None, o) for o in outs]

    # ------------------------------------------------------------------
    def _contrasts(
        self, frame: pd.DataFrame, name: str
    ) -> List[Tuple[str, _Design, _Design, float]]:
        """``(label, design up, design down, divisor)`` per effect."""
        col = frame[name]
        if _is_factor(self.formula, name, self.frame[name]):
            levels = sorted(self.frame[name].dropna().unique())
            base = self._design(frame.assign(**{name: levels[0]}))
            return [
                (f"{name}={v}", self._design(frame.assign(**{name: v})), base, 1.0)
                for v in levels[1:]
            ]
        x = col.astype(float)
        h = 1e-5 * max(float(x.abs().max()), 1e-3)
        up = self._design(frame.assign(**{name: x + h}))
        dn = self._design(frame.assign(**{name: x - h}))
        return [(name, up, dn, 2.0 * h)]

    def _mean_design(self, d: _Design) -> _Design:
        """One average row: a factor's indicators become its shares."""
        w = self.model.w
        return tuple(  # type: ignore[return-value]
            np.tile(np.average(M, axis=0, weights=w), (len(w), 1)) for M in d
        )

    def _frames(
        self, at: Optional[Dict[str, Any]], atmeans: bool
    ) -> List[Tuple[Dict[str, Any], pd.DataFrame]]:
        frame = self.frame
        if atmeans:
            w = self.model.w
            means: Dict[str, float] = {}
            for c in frame.columns:
                if c == self.depvar:
                    continue
                if _is_factor(self.formula, str(c), frame[c]):
                    continue  # its indicators are averaged in table()
                means[str(c)] = float(np.average(frame[c].astype(float), weights=w))
            frame = frame.assign(**means)
        if not at:
            return [({}, frame)]
        unknown = [c for c in at if c not in frame.columns or c == self.depvar]
        if unknown:
            raise ColumnNotFound(
                f"fmm.margins: at= names {unknown}, not covariates of the model.",
                recovery_hint=f"Use one of "
                f"{[c for c in frame.columns if c != self.depvar]}.",
            )
        grids = [
            (
                list(v)
                if isinstance(v, (list, tuple, np.ndarray, pd.Series, range))
                else [v]
            )
            for v in at.values()
        ]
        out = []
        for combo in itertools.product(*grids):
            point = dict(zip(at.keys(), combo))
            out.append((point, frame.assign(**point)))
        return out

    # ------------------------------------------------------------------
    def table(
        self,
        dydx: Optional[Union[str, Sequence[str]]],
        at: Optional[Dict[str, Any]],
        what: str,
        cls: Optional[int],
        outcome: Any,
        atmeans: bool,
        alpha: Optional[float],
    ) -> pd.DataFrame:
        if what not in _KINDS:
            raise MethodIncompatibility(
                f"fmm.margins: predict must be one of {list(_KINDS)}; got {what!r}.",
                recovery_hint="Use 'marginal' for the mixture mean, 'mu' for the "
                "class means or 'classpr' for the class probabilities.",
            )
        if cls is not None and what == "marginal":
            what = "mu"
        if cls is not None and cls not in range(1, self.model.K + 1):
            raise MethodIncompatibility(
                f"fmm.margins: cls must be a class from 1 to {self.model.K}; "
                f"got {cls!r}.",
                recovery_hint="Pass the class number, e.g. cls=1.",
            )
        covs = [str(c) for c in self.frame.columns if c != self.depvar]
        if dydx is None:
            names: List[Optional[str]] = [None]
        elif isinstance(dydx, str):
            names = list(covs) if dydx in ("*", "all") else [dydx]
        else:
            names = list(dydx)
        lost = [v for v in names if v is not None and v not in covs]
        if lost:
            raise ColumnNotFound(
                f"fmm.margins: {lost} are not covariates of the model.",
                recovery_hint=f"Use one of {covs}, or '*'.",
            )
        crit = float(
            stats.norm.ppf(1.0 - (self.alpha if alpha is None else alpha) / 2.0)
        )
        rows: List[Dict[str, Any]] = []
        for point, frame in self._frames(at, atmeans):
            for name in names:
                if name is None:
                    jobs = [("_cons", self._design(frame), None, 1.0)]
                else:
                    jobs = list(self._contrasts(frame, name))  # type: ignore[arg-type]
                for label, up, dn, div in jobs:
                    if atmeans:
                        up = self._mean_design(up)
                        dn = None if dn is None else self._mean_design(dn)
                    rows += self._rows(label, up, dn, div, what, point, crit)
        out = pd.DataFrame(rows)
        if cls is not None:
            out = out[out["class"] == cls]
        if outcome is not None:
            out = out[out["outcome"] == outcome]
            if out.empty:
                raise MethodIncompatibility(
                    f"fmm.margins: {outcome!r} is not an outcome category.",
                    recovery_hint="Leave outcome= unset to list every category.",
                )
        drop = [c for c in ("class", "outcome") if out[c].isna().all()]
        return out.drop(columns=drop).reset_index(drop=True)

    def _rows(
        self,
        label: str,
        up: _Design,
        dn: Optional[_Design],
        div: float,
        what: str,
        point: Dict[str, Any],
        crit: float,
    ) -> List[Dict[str, Any]]:
        keys: List[Tuple[Optional[int], Any]] = []

        def f(t: np.ndarray) -> np.ndarray:
            nonlocal keys
            val, keys = self._average(t, up, what)
            if dn is not None:
                val = (val - self._average(t, dn, what)[0]) / div
            return val

        est = np.real(f(self.theta.astype(complex)))
        J = _cs_jacobian(f, self.theta)
        se = se_from_vcov(J @ self.V @ J.T)
        out = []
        for (k, o), b, s in zip(keys, est, se):
            z = float(b / s) if s > 0 else np.nan
            out.append(
                {
                    **point,
                    "term": label,
                    "class": k,
                    "outcome": o,
                    "estimate": float(b),
                    "std_error": float(s),
                    "statistic": z,
                    "p_value": (
                        float(2.0 * stats.norm.sf(abs(z))) if np.isfinite(z) else np.nan
                    ),
                    "conf_low": float(b - crit * s),
                    "conf_high": float(b + crit * s),
                }
            )
        return out
