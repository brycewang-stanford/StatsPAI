"""Margins adapter for the two-part count models.

Stata's ``predict`` statistics after ``zip`` / ``zinb`` and their
counterparts after ``sp.hurdle``, written as functions of the two equation
indices and ``ln alpha`` so that :mod:`._ldv_margins` can average and
differentiate them. With ``mu = exp(x'b)`` and ``f`` the Poisson or NB2
density of the count part:

=============  =====================================  ========================
``predict=``   ``zip_model`` / ``zinb``               ``hurdle``
=============  =====================================  ========================
``n``          ``(1 - pi) mu`` (default)              ``p mu / (1 - f(0))``
``ir``         the same: Stata's incidence rate       not available
               includes ``1 - pi``
``count``      ``mu``, the count part's mean          ``mu`` (untruncated)
``xb``         ``x'b``                                ``x'b``
``pr``         ``pi``, a structural zero              not available
``positive``   not available                          ``p = Pr(y > 0)``
``cm``         not available                          ``mu / (1 - f(0))``
``pr(k)``      ``pi 1[k = 0] + (1 - pi) f(k)``        ``1 - p`` at 0, else
                                                      ``p f(k) / (1 - f(0))``
``pr(a,b)``    ``Pr(a <= y <= b)``; ``b`` may be      the same
               ``.`` (no upper limit)
=============  =====================================  ========================

The names ``result.predict(what=)`` uses (``mean``, ``link``, ``inflate``,
``pr0``) are accepted as synonyms.
"""

from __future__ import annotations

import re
import warnings
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import special

from ..exceptions import MethodIncompatibility, StatsPAIWarning
from ._design import _simple_part, _TermDesign
from ._ldv_count import _PR_RE, _CountOption, _pmf_cdf
from ._ldv_models import _LDVModel, _Option

__all__ = ["twopart_model"]

_SYNONYMS = {
    "mean": "n",
    "link": "xb",
    "inflate": "pr",
    "pr0": "pr(0)",
}


class _ListDesign:
    """One equation's design when a term is a transformation.

    Rebuilt by ``_zi_design.design_matrix`` with the factor levels of the
    fit, and differentiated by central differences in the raw variable.
    """

    backend = "formula"

    def __init__(
        self,
        frame: pd.DataFrame,
        terms: List[str],
        columns: List[str],
        levels: Dict[str, List[Any]],
    ) -> None:
        text = " ".join(str(t) for t in terms)
        self.terms, self.columns = list(terms), list(columns)
        self.variables = [
            str(c)
            for c in frame.columns
            if re.search(rf"(?<!\w){re.escape(str(c))}(?![\w(])", text)
        ]
        self.levels = {v: lv for v, lv in levels.items() if v in self.variables}
        self.factors = {v: (list(lv), lv[0]) for v, lv in self.levels.items()}

    def is_factor(self, var: str) -> bool:
        return var in self.factors

    def build(self, frame: pd.DataFrame) -> np.ndarray:
        from ..regression._zi_design import design_matrix

        return design_matrix(frame, self.terms, self.levels, self.columns, "margins")

    def derivative(self, frame: pd.DataFrame, var: str, eps: float) -> np.ndarray:
        x = frame[var].to_numpy(dtype=float)
        h = eps * np.maximum(np.abs(x), 1.0)
        up = self.build(frame.assign(**{var: x + h}))
        dn = self.build(frame.assign(**{var: x - h}))
        return np.asarray((up - dn) / (2.0 * h)[:, None])


class _TwoPart(_LDVModel):
    default = "n"

    def __init__(
        self,
        result: Any,
        kind: str,
        lnalpha_pos: Optional[int],
        equations: List[Tuple[List[str], List[str]]],
        levels: Dict[str, List[Any]],
        **kw: Any,
    ) -> None:
        super().__init__(result, **kw)
        self.hurdle = kind.startswith("hurdle")
        self.kind = "hurdle" if self.hurdle else kind
        self.lnalpha_pos = lnalpha_pos
        self.nb1 = kind == "hurdle_nb1"
        self.equations = equations
        self.levels = levels
        self.options = (
            ("n", "count", "xb", "positive", "cm")
            if self.hurdle
            else ("n", "ir", "count", "xb", "pr")
        )

    def designs(self, frame: pd.DataFrame) -> List[Any]:
        out: List[Any] = []
        for names, (terms, columns) in zip(self.eq_terms, self.equations):
            if all(_simple_part(p) for t in names for p in t.split(":")):
                out.append(_TermDesign(names, frame))
            else:
                out.append(_ListDesign(frame, terms, columns, self.levels))
        return out

    def parse(self, predict: Optional[str]) -> _Option:
        text = self.default if predict is None else str(predict).strip().lower()
        text = _SYNONYMS.get(text, text)
        m = _PR_RE.match(text)
        if m is not None and m.group(1) == "pr":
            a = float(m.group(2))
            b_txt = m.group(3)
            b = a if b_txt is None else (np.inf if b_txt == "." else float(b_txt))
            if b < a:
                raise MethodIncompatibility(
                    f"margins: predict={predict!r} has an empty count range.",
                    recovery_hint="Write pr(a,b) with a <= b.",
                )
            return _CountOption("pr", a, b)
        if text == "pr" and not self.hurdle:
            return _Option("inflate")
        if text not in self.options:
            valid = list(self.options)
            raise MethodIncompatibility(
                f"margins: predict={predict!r} is not available after "
                f"{self.kind}; options are {valid + ['pr(k)', 'pr(a,b)']}.",
                recovery_hint="Use predict='n' (default) or predict='pr(0)'.",
                diagnostics={"predict": predict, "available": valid},
            )
        return _Option(text)

    def expression(self, opt: _Option) -> str:
        return {
            "n": "Predicted number of events",
            "ir": "Predicted incidence rate",
            "count": "Mean of the count part, exp(xb)",
            "xb": "Linear prediction of the count part",
            "inflate": "Pr(structural zero), predict(pr)",
            "positive": "Pr(y > 0), predict(positive)",
            "cm": "E(y | y > 0), predict(cm)",
            "pr": f"Pr(y), predict({opt!r})",
        }[opt.name]

    def predict(self, theta: np.ndarray, idx: List[np.ndarray], opt: _Option) -> Any:
        xb, zg = idx
        name = opt.name
        if name == "xb":
            return xb[:, None]
        mu = np.exp(xb)
        if name == "count":
            return mu[:, None]
        q = special.expit(zg)  # Pr(structural zero), or Pr(y > 0) after hurdle
        if name in ("inflate", "positive"):
            return q[:, None]
        lna: Any = None if self.lnalpha_pos is None else theta[self.lnalpha_pos]
        if self.nb1:
            lna = lna - xb  # NB1: alpha_i = delta / mu_i
        if self.hurdle:
            if lna is None:
                above = -np.expm1(-mu)
            else:
                alpha = np.exp(lna)
                above = -np.expm1(-np.log1p(alpha * mu) / alpha)
            if name == "cm":
                return (mu / above)[:, None]
            if name == "n":
                return (q * mu / above)[:, None]
        elif name in ("n", "ir"):
            return ((1.0 - q) * mu)[:, None]
        pmf, cdf = _pmf_cdf(mu, lna)
        a, b = int(opt.a), opt.b
        low = max(a, 1) if self.hurdle else a
        if b < low:
            count = np.zeros_like(mu)
        elif b == low:
            count = np.asarray(pmf(low))
        else:
            upper = 1.0 if not np.isfinite(b) else cdf(int(b))
            count = np.asarray(upper - (cdf(low - 1) if low > 0 else 0.0))
        if self.hurdle:
            P = q * count / above + (1.0 - q) * float(a == 0)
        else:
            P = (1.0 - q) * count + q * float(a == 0)
        return np.asarray(P)[:, None]


def twopart_model(result: Any) -> Optional[_LDVModel]:
    """The adapter of a ``zip_model`` / ``zinb`` / ``hurdle`` fit, or None."""
    info = getattr(result, "data_info", None)
    kind = info.get("zi_kind") if isinstance(info, dict) else None
    if kind is None or info is None:
        return None
    known = ("zip", "zinb", "hurdle_poisson", "hurdle_negbin", "hurdle_nb1")
    if kind not in known:
        raise MethodIncompatibility(
            f"margins: the count distribution of this fit ({kind!r}) has no "
            "margins adapter.",
            recovery_hint=f"Supported: {list(known)}.",
            diagnostics={"zi_kind": kind},
        )
    negbin = kind in ("zinb", "hurdle_negbin", "hurdle_nb1")
    theta = result.params.to_numpy(dtype=float)
    # a separated inflation coefficient has a placeholder variance that no
    # prediction depends on, and that would swamp the rest in rounding
    V = np.array(info.get("var_cov_estimable", info["var_cov"]), dtype=float)
    if negbin and not np.isfinite(V[-1]).all():
        # alpha at its zero boundary: the fit holds it at its estimate
        V[-1, :] = V[:, -1] = 0.0
        warnings.warn(
            StatsPAIWarning(
                f"margins: ln(alpha) of this {kind} fit is at its boundary and "
                "has no standard error; the margins' standard errors hold it at "
                "its estimate, as the fit's own standard errors do.",
                recovery_hint="Fit the Poisson version of the model.",
            ),
            stacklevel=4,
        )
    kc, kz = len(info["count_columns"]), len(info["zero_columns"])
    first_c, first_z = (kz, 0) if kind.startswith("hurdle") else (0, kc)

    def names(columns: List[str]) -> List[str]:
        return ["Intercept" if c == "const" else str(c) for c in columns]

    return _TwoPart(
        result,
        kind,
        theta.size - 1 if negbin else None,
        [
            (list(info["count_terms"]), list(info["count_columns"])),
            (list(info["zero_terms"]), list(info["zero_columns"])),
        ],
        dict(info.get("zi_levels") or {}),
        theta=theta,
        V=V,
        eq_terms=[names(info["count_columns"]), names(info["zero_columns"])],
        eq_pos=[first_c + np.arange(kc), first_z + np.arange(kz)],
        formula=None,
        nobs=info.get("nobs"),
    )
