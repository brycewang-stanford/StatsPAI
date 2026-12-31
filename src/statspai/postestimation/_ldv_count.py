"""Count-model predictions for the LDV margins engine.

Stata's ``predict`` statistics after ``poisson`` / ``nbreg`` and the
truncated ``tpoisson`` / ``tnbreg``, written as functions of ``x'b`` and
``ln alpha`` so that :mod:`._ldv_margins` can average and differentiate
them:

==============  =============================================================
``n``           expected count ``exp(x'b)`` (default; unconditional after
                the truncated models, as Stata)
``ir``          incidence rate ``exp(x'b)`` (no exposure is supported here)
``xb``          linear prediction
``pr(k)``       ``Pr(y = k)``; ``pr(a,b)`` is ``Pr(a <= y <= b)``, ``b`` may be
                ``.`` (no upper limit). Unconditional after the truncated
                models
``cm``          ``E(y | ll < y < ul)`` (truncated models)
``cpr(k)``      ``Pr(y = k | ll < y < ul)``; ``cpr(a,b)`` likewise
                (truncated models)
==============  =============================================================

:func:`count_model` returns the adapter; for ``poisson`` / ``nbreg`` it does
so only when ``predict=`` asks for one of the statistics above other than
the default, so the existing single-index margins keep handling the
default prediction.
"""

from __future__ import annotations

import re
from typing import Any, List, Optional, Tuple, cast

import numpy as np

from .._deferred import stats
from ..exceptions import MethodIncompatibility
from ._ldv_models import _LDVModel, _Option

__all__ = ["count_model"]

_PR_RE = re.compile(r"^\s*(pr|cpr)\s*\(\s*(\d+)\s*(?:,\s*(\d+|\.)\s*)?\)\s*$")


class _CountOption(_Option):
    """``pr`` / ``cpr`` with an inclusive range ``[a, b]`` of counts."""

    def __repr__(self) -> str:
        if self.name in ("pr", "cpr"):
            a = int(self.a)
            if self.b == self.a:
                return f"{self.name}({a})"
            b = "." if not np.isfinite(self.b) else str(int(self.b))
            return f"{self.name}({a},{b})"
        return self.name


def _pmf_cdf(mu: np.ndarray, lnalpha: Any) -> Tuple[Any, Any]:
    """(pmf(k), cdf(k)) callables of Poisson(mu) or NB2(mu, alpha); ``alpha``
    may differ across rows (NB1 has ``alpha_i = delta / mu_i``)."""
    if lnalpha is None:
        return (
            lambda k: stats.poisson.pmf(k, mu),
            lambda k: stats.poisson.cdf(k, mu),
        )
    a = np.exp(lnalpha)
    size = 1.0 / a
    p = 1.0 / (1.0 + a * mu)
    return (
        lambda k: stats.nbinom.pmf(k, size, p),
        lambda k: stats.nbinom.cdf(k, size, p),
    )


class _Count(_LDVModel):
    default = "n"

    def __init__(
        self,
        result: Any,
        kind: str,
        lnalpha_pos: Optional[int],
        ll: Optional[int],
        ul: Optional[int],
        **kw: Any,
    ) -> None:
        super().__init__(result, **kw)
        self.kind = kind
        self.lnalpha_pos = lnalpha_pos
        self.truncated = kind in ("tpoisson", "tnbreg")
        self.ll = ll
        self.ul = ul
        self.options = (
            ("n", "ir", "xb", "pr", "cm", "cpr")
            if self.truncated
            else ("n", "ir", "xb", "pr")
        )

    def parse(self, predict: Optional[str]) -> _Option:
        text = self.default if predict is None else str(predict).strip().lower()
        m = _PR_RE.match(text)
        if m is not None:
            name = m.group(1)
            if name not in self.options:
                raise MethodIncompatibility(
                    f"margins: predict={predict!r} (conditional probability) "
                    f"needs a truncated model; after {self.kind} use pr().",
                    recovery_hint="Use predict='pr(k)'.",
                )
            a = float(m.group(2))
            b_txt = m.group(3)
            b = a if b_txt is None else (np.inf if b_txt == "." else float(b_txt))
            if b < a:
                raise MethodIncompatibility(
                    f"margins: predict={predict!r} has an empty count range.",
                    recovery_hint="Write pr(a,b) with a <= b.",
                )
            return _CountOption(name, a, b)
        if text in ("pr", "cpr"):
            raise MethodIncompatibility(
                f"margins: predict={predict!r} needs a count, e.g. pr(0) or pr(1,3).",
                recovery_hint="Write predict='pr(0)'.",
            )
        if text not in self.options:
            raise MethodIncompatibility(
                f"margins: predict={predict!r} is not available after "
                f"{self.kind}; options are {list(self.options)} "
                "(pr / cpr take a count: pr(2), pr(1,3), pr(4,.)).",
                recovery_hint="Use predict='n' (default) or predict='pr(0)'.",
            )
        return _CountOption(text)

    def expression(self, opt: _Option) -> str:
        return {
            "n": "Predicted number of events",
            "ir": "Predicted incidence rate",
            "xb": "Linear prediction",
            "cm": "Conditional mean E(y | y in the truncation range)",
            "pr": f"Pr(y), predict({opt!r})",
            "cpr": f"Pr(y | y in the truncation range), predict({opt!r})",
        }[opt.name]

    def _inside(self, pmf: Any, cdf: Any) -> np.ndarray:
        """``Pr(ll < Y < ul)``."""
        below = cdf(self.ll) if self.ll is not None else 0.0
        upto = cdf(self.ul - 1) if self.ul is not None else 1.0
        return np.asarray(upto - below)

    def predict(self, theta: np.ndarray, idx: List[np.ndarray], opt: _Option) -> Any:
        xb = idx[0]
        if opt.name == "xb":
            return xb[:, None]
        mu = np.exp(xb)
        if opt.name in ("n", "ir"):
            return mu[:, None]
        lna = None if self.lnalpha_pos is None else float(theta[self.lnalpha_pos])
        pmf, cdf = _pmf_cdf(mu, lna)
        if opt.name == "cm":
            lo = 0 if self.ll is None else self.ll + 1
            if self.ul is not None:
                num = sum(k * pmf(k) for k in range(lo, self.ul))
            else:
                num = mu - sum(k * pmf(k) for k in range(lo))
            return (np.asarray(num) / self._inside(pmf, cdf))[:, None]
        a, b = int(opt.a), opt.b
        lower = cdf(a - 1) if a > 0 else 0.0
        upper = 1.0 if not np.isfinite(b) else cdf(int(b))
        P = np.asarray(upper - lower)
        if opt.name == "cpr":
            # restrict [a, b] to the truncation range
            lo = a if self.ll is None else max(a, self.ll + 1)
            hi = b if self.ul is None else min(b, self.ul - 1)
            if hi < lo:
                P = np.zeros_like(mu)
            else:
                lower = cdf(lo - 1) if lo > 0 else 0.0
                upper = 1.0 if not np.isfinite(hi) else cdf(int(hi))
                P = np.asarray(upper - lower)
            P = P / self._inside(pmf, cdf)
        return np.asarray(P)[:, None]


def _is_count_request(predict: Optional[str]) -> bool:
    if predict is None:
        return False
    text = str(predict).strip().lower()
    return bool(_PR_RE.match(text)) or text in ("ir", "pr", "cpr", "cm")


def count_model(result: Any, predict: Optional[str] = None) -> Optional[_LDVModel]:
    """The count adapter for ``result`` and ``predict``, or None.

    ``tpoisson`` / ``tnbreg`` results always get one. ``poisson`` /
    ``nbreg`` results get one when ``predict`` is ``pr(...)`` or ``ir``
    (their default ``n`` stays with the single-index margins), provided the
    fit has no offset, exposure, weights or absorbed fixed effects.
    """
    adapter = getattr(result, "_margins_adapter", None)
    if callable(adapter):
        # sp.count_reg, sp.qcount, sp.bivariate_count, sp.tnbreg (NB1) ...
        return cast(Optional[_LDVModel], adapter(predict))
    state = getattr(result, "_count_state", None)
    if isinstance(state, dict):
        theta = np.asarray(state["theta"], dtype=float)
        terms = list(state["terms"])
        k = len(terms)
        return _Count(
            result,
            state["model"],
            k if state["negbin"] else None,
            state.get("ll"),
            state.get("ul"),
            theta=theta,
            V=np.asarray(state["vcov"], dtype=float),
            eq_terms=[terms],
            eq_pos=[np.arange(k)],
            formula=state.get("formula"),
            nobs=state.get("nobs"),
        )
    if not _is_count_request(predict):
        return None
    mi = getattr(result, "model_info", None) or {}
    di = getattr(result, "data_info", None) or {}
    model_type = str(mi.get("model_type", ""))
    if model_type == "Poisson":
        kind, negbin = "poisson", False
    elif model_type.startswith("NegBin (NB2)"):
        kind, negbin = "nbreg", True
    else:
        return None
    for key in ("offset", "exposure", "weights"):
        if di.get(key) is not None or mi.get(key) is not None:
            raise MethodIncompatibility(
                f"margins: predict={predict!r} after {kind} with {key}= is not "
                "supported.",
                recovery_hint=f"Refit without {key}= or compute the "
                "probabilities from params by hand.",
            )
    if mi.get("fixed_effects"):
        raise MethodIncompatibility(
            f"margins: predict={predict!r} after {kind} with absorbed fixed "
            "effects is not supported.",
            recovery_hint="Enter the effects as C(var) terms instead.",
        )
    if mi.get("irr"):
        raise MethodIncompatibility(
            f"margins: predict={predict!r} after {kind}(irr=True) is not "
            "supported; refit with irr=False (the probabilities are the same).",
            recovery_hint="Refit with irr=False.",
        )
    params = result.params
    terms = [str(t) for t in params.index]
    k = len(terms)
    beta = params.to_numpy(dtype=float)
    if negbin:
        V = np.asarray(di.get("var_cov_full"), dtype=float)
        disp = mi.get("dispersion")
        if V.shape != (k + 1, k + 1) or disp is None or not disp > 0:
            raise MethodIncompatibility(
                f"margins: predict={predict!r} after nbreg needs the joint "
                "covariance of the coefficients and ln(alpha), which this "
                "fit does not carry.",
                recovery_hint="Refit with the current sp.nbreg.",
            )
        theta = np.r_[beta, np.log(float(disp))]
        lnalpha_pos: Optional[int] = k
    else:
        V = np.asarray(di.get("var_cov"), dtype=float)
        theta = beta
        lnalpha_pos = None
    return _Count(
        result,
        kind,
        lnalpha_pos,
        None,
        None,
        theta=theta,
        V=V,
        eq_terms=[terms],
        eq_pos=[np.arange(k)],
        formula=mi.get("formula"),
        nobs=di.get("nobs"),
    )
