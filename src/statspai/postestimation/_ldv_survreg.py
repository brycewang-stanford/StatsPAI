"""Margins adapter for the parametric survival models (``sp.survreg`` and
``sp.stintreg``).

Stata's ``predict`` statistics after ``streg`` / ``stintreg`` as functions of the linear
predictor and the ancillary parameters, for :mod:`._ldv_margins` to average
and differentiate.

Every accelerated-failure-time model is ``T = exp(x'b) T_0`` with the law of
``T_0`` depending on the ancillary parameters only, so its median, mean and
mean log are ``exp(x'b)`` (or ``x'b``) times (plus) one scalar:

=================  ========================================================
``median time``    ``S(t) = 1/2`` (Stata's default)
``mean time``      ``E(T)``
``median lntime``  log of the median
``mean lntime``    ``E(log T)``
``hr``             hazard ratio against a row of zeros (exponential, Weibull,
                   Gompertz)
``xb``             linear prediction, in the metric of the fit
``surv(t)``        ``Pr(T > t)`` at the time ``t`` (not in Stata's margins)
=================  ========================================================

With a frailty, ``unconditional`` averages the survivor function over it and
``alpha1`` conditions on a frailty of one, as in Stata: ``'median time
unconditional'``. The default is ``unconditional``, and ``alpha1`` after a
shared frailty.
"""

from __future__ import annotations

import re
from typing import Any, List, NamedTuple, Optional

import numpy as np
from scipy import special

from ..exceptions import MethodIncompatibility
from ._ldv_models import _LDVModel, _Option

__all__ = ["survreg_model"]

_SURV = re.compile(r"^surv\s*\(\s*([0-9.eE+-]+)\s*\)$")
_STATS = ("median time", "mean time", "median lntime", "mean lntime")
_LN2 = float(np.log(2.0))
_EULER = float(np.euler_gamma)
_AFT = ("exponential", "weibull", "lognormal", "loglogistic", "ggamma")
_HAZARD = ("exponential", "weibull", "gompertz")


class _Ancillary(NamedTuple):
    sigma: float
    kappa: float
    theta: float  #: frailty variance; 0 without frailty


class _SurvOption(_Option):
    """A statistic with its frailty convention or its time."""

    def __init__(self, name: str, marginal: bool = False, t: float = 0.0) -> None:
        super().__init__(name, t, np.inf)
        self.marginal = marginal
        self.t = t

    def __repr__(self) -> str:
        return f"surv({self.t:g})" if self.name == "surv" else self.name


def _cumulative(q: float, theta: float, kind: Optional[str]) -> float:
    """Cumulative hazard ``H`` at which the (marginal) survivor function is
    ``exp(-q)``."""
    if theta == 0.0 or kind is None:
        return q
    if kind == "gamma":
        return float(np.expm1(theta * q) / theta)
    return float(q * (1.0 + 0.5 * theta * q))


def _log_t0(H: float, family: str, anc: _Ancillary) -> float:
    """``log T_0`` at cumulative hazard ``H``: the standardised quantile."""
    s = anc.sigma
    if family in ("exponential", "weibull"):
        return float(s * np.log(H))
    if family == "lognormal":
        return float(-s * special.ndtri_exp(-H))
    if family == "loglogistic":
        return float(s * np.log(np.expm1(H)))
    surv = float(np.exp(-H))
    k = anc.kappa
    if abs(k) < 1e-6:  # the lognormal limit
        return float(-s * special.ndtri_exp(-H))
    a = k**-2
    u = special.gammainccinv(a, surv) if k > 0 else special.gammaincinv(a, surv)
    return float(s * np.log(u / a) / k)


def _infinite(what: str, why: str) -> MethodIncompatibility:
    return MethodIncompatibility(
        f"margins: the {what} of this survival model is not finite ({why}).",
        recovery_hint="Use predict='median time' or 'surv(t)'.",
    )


def _log_mean_t0(
    family: str, anc: _Ancillary, theta: float, kind: Optional[str]
) -> float:
    """``log E(T_0)``."""
    s, k = anc.sigma, anc.kappa
    if family in ("exponential", "weibull"):
        out = float(special.gammaln(1.0 + s))
        if theta == 0.0:
            return out
        # T_0 = (E / alpha)^sigma: times E(alpha^-sigma)
        a = 1.0 / theta
        if kind == "gamma":
            if s >= a:
                raise _infinite(
                    "mean time", "sigma times the frailty variance is 1 or more"
                )
            return float(
                out - s * np.log(theta) + special.gammaln(a - s) - special.gammaln(a)
            )
        return float(
            out + 0.5 * np.log(2.0 * a / np.pi) + np.log(special.kve(0.5 + s, a))
        )
    if theta > 0.0:
        raise MethodIncompatibility(
            f"margins: the unconditional mean time of a {family} model with "
            "frailty is not provided; with a gamma frailty it is infinite.",
            recovery_hint="Use 'median time', 'surv(t)' or 'mean time alpha1'.",
        )
    if family == "lognormal":
        return 0.5 * s * s
    if family == "loglogistic":
        if s >= 1.0:
            raise _infinite("mean time", "sigma is 1 or more")
        return float(np.log(np.pi * s / np.sin(np.pi * s)))
    if abs(k) < 1e-6:
        return 0.5 * s * s
    a = k**-2
    if a + s / k <= 0.0:
        raise _infinite("mean time", "kappa is negative and sigma large")
    return float(-s * np.log(a) / k + special.gammaln(a + s / k) - special.gammaln(a))


def _mean_log_t0(
    family: str, anc: _Ancillary, theta: float, kind: Optional[str]
) -> float:
    """``E(log T_0)``."""
    s, k = anc.sigma, anc.kappa
    if family in ("exponential", "weibull"):
        out = -s * _EULER
        if theta == 0.0:
            return float(out)
        a = 1.0 / theta
        if kind == "gamma":
            return float(out - s * (special.digamma(a) + np.log(theta)))
        # E(log alpha) of the inverse Gaussian (mean 1, shape a)
        return float(out + s * special.exp1(2.0 * a) * np.exp(2.0 * a))
    if theta > 0.0:
        raise MethodIncompatibility(
            f"margins: the unconditional mean log time of a {family} model "
            "with frailty is not provided.",
            recovery_hint="Use 'median lntime' or 'mean lntime alpha1'.",
        )
    if family in ("lognormal", "loglogistic"):
        return 0.0
    if abs(k) < 1e-6:
        return 0.0
    return float(s * (special.digamma(k**-2) - np.log(k**-2)) / k)


class _SurvReg(_LDVModel):
    kind = "survreg"
    default = "median time"

    def __init__(
        self,
        result: Any,
        family: str,
        metric: str,
        names: List[str],
        frailty: Optional[str],
        shared: bool,
        sample_cols: List[str],
        bounds: List[str],
        **kw: Any,
    ) -> None:
        super().__init__(result, **kw)
        self.family, self.metric = family, metric
        self.names = names
        self.frailty, self.shared = frailty, shared
        self.sample_cols, self.bounds = sample_cols, bounds
        stats = _STATS if family != "gompertz" else ("median time", "median lntime")
        self.options = stats + (("hr",) if family in _HAZARD else ()) + ("xb", "surv")

    def parse(self, predict: Optional[str]) -> _Option:
        text = self.default if predict is None else str(predict)
        text = " ".join(text.lower().split())
        marginal = self.frailty is not None and not self.shared
        for word, value in (("unconditional", True), ("alpha1", False)):
            if text.endswith(" " + word):
                if self.frailty is None:
                    raise MethodIncompatibility(
                        f"margins: predict={predict!r}: {word!r} applies after a "
                        "fit with frailty=.",
                        recovery_hint=f"Drop {word!r}.",
                    )
                text, marginal = text[: -len(word) - 1], value
        text = {"time": "median time", "lntime": "median lntime"}.get(text, text)
        m = _SURV.match(text)
        if m is not None:
            t = float(m.group(1))
            if not (np.isfinite(t) and t > 0):
                raise MethodIncompatibility(
                    f"margins: predict={predict!r} needs a positive time.",
                    recovery_hint="Write predict='surv(5)'.",
                )
            return _SurvOption("surv", marginal, t)
        if text not in self.options or text == "surv":
            raise MethodIncompatibility(
                f"margins: predict={predict!r} is not available after this "
                f"{self.family} survreg fit; options are "
                f"{[o if o != 'surv' else 'surv(t)' for o in self.options]}.",
                recovery_hint="Stata's default after streg is 'median time'.",
                diagnostics={"predict": predict, "available": list(self.options)},
            )
        return _SurvOption(text, marginal)

    def expression(self, opt: Any) -> str:
        label = {
            "median time": "Predicted median time",
            "mean time": "Predicted mean time",
            "median lntime": "Predicted median log time",
            "mean lntime": "Predicted mean log time",
            "hr": "Predicted hazard ratio, exp(x'b) without the constant",
            "xb": f"Linear prediction ({self.metric} metric)",
            "surv": f"Pr(T > {opt.t:g})",
        }[opt.name]
        if self.frailty is not None and opt.name not in ("hr", "xb"):
            label += " (unconditional)" if opt.marginal else " (frailty = 1)"
        return label

    def dependent(self) -> Optional[str]:
        return None

    def sample_mask(self, frame: Any, variables: Any) -> np.ndarray:
        mask = super().sample_mask(frame, variables)
        cols = [c for c in self.sample_cols if c in frame.columns]
        if cols:
            mask &= frame[cols].notna().all(axis=1).to_numpy()
        ends = [c for c in self.bounds if c in frame.columns]
        if len(ends) == 2:
            # interval data: one missing end is a censored row, two are none
            mask &= frame[ends].notna().any(axis=1).to_numpy()
        return mask

    def _ancillary(self, theta: np.ndarray) -> _Ancillary:
        value = dict(zip(self.names, theta))
        sigma = 1.0
        if "log(sigma)" in value:
            sigma = float(np.exp(value["log(sigma)"]))
        elif "ln_p" in value:
            sigma = float(np.exp(-value["ln_p"]))
        frailty = float(np.exp(value["log(theta)"])) if self.frailty else 0.0
        return _Ancillary(sigma, float(value.get("kappa", 0.0)), frailty)

    def predict(self, theta: np.ndarray, idx: List[np.ndarray], opt: Any) -> Any:
        xb = idx[0]
        if opt.name == "xb":
            return xb[:, None]
        anc = self._ancillary(theta)
        if opt.name == "hr":
            # Stata: exp(x'b) without the constant, in the hazard metric
            slope = xb - theta[self.names.index("_cons")]
            scale = 1.0 if self.metric == "ph" else -1.0 / anc.sigma
            return np.exp(scale * slope)[:, None]
        th = anc.theta if opt.marginal else 0.0
        if self.family == "gompertz":
            return self._gompertz(theta, xb, opt, th)[:, None]
        loc = xb if self.metric == "aft" else -anc.sigma * xb
        if opt.name == "surv":
            return self._survivor(loc, anc, opt.t, th)[:, None]
        if opt.name.startswith("median"):
            H = _cumulative(_LN2, th, self.frailty)
            log_t = loc + _log_t0(H, self.family, anc)
        elif opt.name == "mean time":
            log_t = loc + _log_mean_t0(self.family, anc, th, self.frailty)
        else:
            log_t = loc + _mean_log_t0(self.family, anc, th, self.frailty)
        return (log_t if opt.name.endswith("lntime") else np.exp(log_t))[:, None]

    def _mix(self, log_S: np.ndarray, th: float) -> np.ndarray:
        """Survivor function from the conditional ``log S``."""
        if th == 0.0:
            return np.asarray(np.exp(log_S))
        if self.frailty == "gamma":
            return np.asarray(np.exp(-np.log1p(-th * log_S) / th))
        return np.asarray(np.exp((1.0 - np.sqrt(1.0 - 2.0 * th * log_S)) / th))

    def _survivor(
        self, loc: np.ndarray, anc: _Ancillary, t: float, th: float
    ) -> np.ndarray:
        w = (np.log(t) - loc) / anc.sigma
        if self.family in ("exponential", "weibull"):
            log_S = -np.exp(w)
        elif self.family == "lognormal":
            log_S = special.log_ndtr(-w)
        elif self.family == "loglogistic":
            log_S = -np.logaddexp(0.0, w)
        elif abs(anc.kappa) < 1e-6:
            log_S = special.log_ndtr(-w)
        else:
            a = anc.kappa**-2
            u = a * np.exp(anc.kappa * w)
            upper = special.gammaincc if anc.kappa > 0 else special.gammainc
            log_S = np.log(upper(a, u))
        return self._mix(np.asarray(log_S), th)

    def _gompertz(
        self, theta: np.ndarray, xb: np.ndarray, opt: Any, th: float
    ) -> np.ndarray:
        gamma = float(dict(zip(self.names, theta))["gamma"])
        if opt.name == "surv":
            span = opt.t if gamma == 0.0 else np.expm1(gamma * opt.t) / gamma
            return self._mix(-np.exp(xb) * span, th)
        H = _cumulative(_LN2, th, self.frailty) * np.exp(-xb)
        if np.any(gamma * H <= -1.0):
            raise _infinite(
                "median time",
                "gamma is negative and more than half of some rows never fail",
            )
        t = H if gamma == 0.0 else np.log1p(gamma * H) / gamma
        return np.asarray(np.log(t) if opt.name == "median lntime" else t)


def _fit_formula(result: Any) -> Optional[str]:
    """The formula of the fit: from the result, else from its call."""
    from ..core._call_record import get_call_record
    from ._design import model_formula

    found = model_formula(result)
    record = get_call_record(result)
    if found is None and record is not None:
        for value in (*record.args[:1], record.kwargs.get("formula")):
            if isinstance(value, str) and "~" in value:
                return value
    return found


def survreg_model(result: Any) -> Optional[_LDVModel]:
    """The adapter of a ``sp.survreg`` or ``sp.stintreg`` fit, or None."""
    mi = getattr(result, "model_info", None)
    di = getattr(result, "data_info", None)
    if not isinstance(mi, dict) or not isinstance(di, dict):
        return None
    title = str(mi.get("model_type", ""))
    if title.startswith("Mixed-effects ") and title.endswith("survival regression"):
        raise MethodIncompatibility(
            "margins: not available after sp.mestreg, whose predictions depend "
            "on the random effects.",
            recovery_hint="result.predict(what='median', 'mean' or 'survival', "
            "marginal=, include_re=) gives predictions by row.",
        )
    interval = title.startswith("Interval-censored ") and "distribution" in mi
    if not (interval or title.startswith("Parametric Survival (")):
        return None
    names = [str(n) for n in result.params.index]
    if any(n.endswith(":_cons") for n in names):
        raise MethodIncompatibility(
            "margins: covariates in the ancillary parameters of a survival "
            "model are not supported.",
            recovery_hint="Compute the prediction from params with sp.nlcom.",
        )
    family = str(mi.get("distribution", "")).lower()
    from ..survival._families import canonical_dist

    family = canonical_dist(family)
    if family not in _AFT + ("gompertz",):
        raise MethodIncompatibility(
            f"margins: the survival distribution {family!r} has no margins " "adapter.",
            recovery_hint=f"Supported: {list(_AFT) + ['gompertz']}.",
        )
    theta = result.params.to_numpy(dtype=float)
    V = np.asarray(di.get("var_cov"), dtype=float)
    frailty = mi.get("frailty")
    if frailty is not None and mi.get("theta_at_boundary"):
        # the fit is the model without frailty; log(theta) is -inf
        keep = [i for i, n in enumerate(names) if n != "log(theta)"]
        names, theta, frailty = [names[i] for i in keep], theta[keep], None
        V = V[: len(keep), : len(keep)]
    tail = {"log(sigma)", "ln_p", "gamma", "kappa", "log(theta)"}
    # an ancillary label is not a regressor that happens to share its name
    k = len(names)
    while k > 1 and names[k - 1] in tail:
        k -= 1
    cols = [di.get("dependent_var"), di.get("event_var"), mi.get("start")]
    cols += [mi.get("shared"), mi.get("cluster")]
    bounds: List[str] = []
    if interval:
        match = re.match(r"^\((.+), (.+)\]$", str(di.get("dependent_var")))
        cols, bounds = [mi.get("cluster")], list(match.groups()) if match else []
    return _SurvReg(
        result,
        family,
        str(mi.get("metric", "aft")),
        names,
        frailty,
        mi.get("shared") is not None,
        [c for c in cols if isinstance(c, str)],
        bounds,
        theta=theta,
        V=V,
        eq_terms=[names[:k]],
        eq_pos=[np.arange(k)],
        formula=_fit_formula(result),
        nobs=di.get("nobs"),
    )
