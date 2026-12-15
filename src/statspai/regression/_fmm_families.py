"""Class densities of ``sp.fmm`` beyond the Gaussian, logit and Poisson.

A family gives, for every class at once, the log density of the outcome and
its derivatives in the linear predictor(s) and in the ancillary parameters,
all of it complex-step safe (:mod:`._complex_special`), so that
:class:`~statspai.regression._fmm_core.MixtureModel` gets exact scores and an
exact Hessian without family-specific second derivatives.

Parameterisations are those of Stata's ``fmm`` / ``gsem``:

=============  =======================  ====================================
family         ancillary                Stata
=============  =======================  ====================================
``nbreg``      ``lnalpha``              ``nbreg`` (NB2, variance mu+alpha mu^2)
``nbreg1``     ``lndelta``              ``nbreg, dispersion(constant)``
``gamma``      ``logs``                 ``glm, family(gamma) link(log)``,
                                        shape ``exp(-2 logs)``
``tobit``      ``var(e.y)``             ``tobit, ll() ul()``
``ologit``     ``cut1 ...``             ``ologit``
``oprobit``    ``cut1 ...``             ``oprobit``
``mlogit``     none, J - 1 equations    ``mlogit``
``probit``     none                     ``probit``
``cloglog``    none                     ``cloglog``
``weibull``    ``ln_p``                 ``streg, distribution(weibull)``
``exponential`` none                    ``streg, distribution(exponential)``
``lognormal``  ``logs``                 ``streg, distribution(lognormal)``
``loglogistic`` ``logs``                ``streg, distribution(loglogistic)``
=============  =======================  ====================================
"""

from __future__ import annotations

from typing import Any, ClassVar, Dict, List, Optional, Tuple, Union, cast

import numpy as np
import pandas as pd
from scipy import special

from ..exceptions import ColumnNotFound, DataInsufficient, MethodIncompatibility
from ._complex_special import (
    digamma,
    expit,
    gammaln,
    log1mexp,
    norm_cdf,
    norm_logcdf,
    norm_mills,
    softplus,
)
from ._nb_loglik import nb_log_pmf

_LOG_SQRT_2PI = 0.5 * float(np.log(2.0 * np.pi))

#: ``(log density n x K, d/d eta as n x K x m, [d/d aux, n x K] * a)``
Parts = Tuple[np.ndarray, np.ndarray, List[np.ndarray]]


_NO_GRAD = np.zeros((0, 0, 0))


class Family:
    """One class density. ``m`` linear predictors, ``aux`` ancillary names."""

    name: ClassVar[str] = ""
    #: position of ancillary parameters that are log standard deviations and
    #: are reported as a variance
    variance_aux: ClassVar[bool] = False

    def __init__(self) -> None:
        self.m = 1
        self.aux: List[str] = []
        self.outcomes: List[Any] = []

    # -- data -----------------------------------------------------------
    def check(self, y: np.ndarray, extra: Dict[str, np.ndarray]) -> None:
        raise NotImplementedError

    def split_variable(self, y: np.ndarray) -> np.ndarray:
        """Variable the start posteriors are split along."""
        return y

    def start_aux(self, y: np.ndarray, extra: Dict[str, np.ndarray]) -> np.ndarray:
        return np.zeros(len(self.aux))

    # -- density --------------------------------------------------------
    def parts(
        self,
        eta: np.ndarray,
        aux: np.ndarray,
        y: np.ndarray,
        extra: Dict[str, Any],
        grad: bool = True,
    ) -> Parts:
        """Log density and derivatives; a family may leave the derivatives
        out (empty arrays) when ``grad`` is False and they are dear."""
        raise NotImplementedError

    def mean(self, eta: np.ndarray, aux: np.ndarray) -> np.ndarray:
        """Class means, ``n x K`` (``n x K x J`` for a categorical outcome)."""
        raise NotImplementedError


def _bad(name: str, need: str, hint: str) -> MethodIncompatibility:
    return MethodIncompatibility(
        f"fmm: family={name!r} needs {need}.", recovery_hint=hint
    )


# ---------------------------------------------------------------------------
# counts and positive outcomes with a log link
# ---------------------------------------------------------------------------


class NegBin(Family):
    """NB2 (``kind='mean'``) or NB1 (``kind='constant'``)."""

    name = "nbreg"

    def __init__(self, kind: str) -> None:
        super().__init__()
        self.kind = kind
        self.name = "nbreg" if kind == "mean" else "nbreg1"  # type: ignore[misc]
        self.aux = ["lnalpha" if kind == "mean" else "lndelta"]

    def check(self, y: np.ndarray, extra: Dict[str, np.ndarray]) -> None:
        if np.any(y < 0) or np.any(y != np.round(y)):
            raise _bad(
                self.name,
                "a non-negative integer outcome",
                "Use family='gamma' for a positive continuous outcome.",
            )

    def split_variable(self, y: np.ndarray) -> np.ndarray:
        return cast(np.ndarray, np.log1p(y))

    def start_aux(self, y: np.ndarray, extra: Dict[str, np.ndarray]) -> np.ndarray:
        return np.array([-0.5])

    def parts(
        self,
        eta: np.ndarray,
        aux: np.ndarray,
        y: np.ndarray,
        extra: Dict[str, Any],
        grad: bool = True,
    ) -> Parts:
        yc = y[:, None]
        mu = np.exp(eta)
        disp = np.exp(aux[0])[None, :]
        r = 1.0 / disp if self.kind == "mean" else mu / disp
        r = np.broadcast_to(r, eta.shape)
        logf = nb_log_pmf(yc, mu, r)
        if not grad:
            return logf, _NO_GRAD, []
        # d log f / d r at fixed mu, and d log f / d mu at fixed r
        dr = digamma(yc + r) - digamma(r) + np.log(r / (r + mu)) + (mu - yc) / (r + mu)
        dmu = (yc - mu) * r / (mu * (r + mu))
        if self.kind == "mean":
            return logf, (dmu * mu)[:, :, None], [-dr * r]
        return logf, (dmu * mu + dr * r)[:, :, None], [-dr * r]

    def mean(self, eta: np.ndarray, aux: np.ndarray) -> np.ndarray:
        return np.asarray(np.exp(eta))


class Gamma(Family):
    """Gamma with a log link; shape ``exp(-2 logs)`` (Stata ``/logs``)."""

    name = "gamma"

    def __init__(self) -> None:
        super().__init__()
        self.aux = ["logs"]

    def check(self, y: np.ndarray, extra: Dict[str, np.ndarray]) -> None:
        if np.any(y <= 0):
            raise _bad(
                "gamma",
                "a strictly positive outcome",
                "Model the zeros separately (sp.twopm, sp.hurdle), or drop them.",
            )

    def split_variable(self, y: np.ndarray) -> np.ndarray:
        return cast(np.ndarray, np.log(y))

    def start_aux(self, y: np.ndarray, extra: Dict[str, np.ndarray]) -> np.ndarray:
        return np.array([0.5 * np.log(max(float(np.var(np.log(y))), 1e-3))])

    def parts(
        self,
        eta: np.ndarray,
        aux: np.ndarray,
        y: np.ndarray,
        extra: Dict[str, Any],
        grad: bool = True,
    ) -> Parts:
        ly = np.log(y)[:, None]
        a = np.exp(-2.0 * aux[0])[None, :]
        z = ly - eta
        ratio = np.exp(z)
        logf = a * (np.log(a) + z - ratio) - gammaln(a) - ly
        if not grad:
            return logf, _NO_GRAD, []
        da = np.log(a) + 1.0 + z - ratio - digamma(a)
        return logf, (a * (ratio - 1.0))[:, :, None], [-2.0 * a * da]

    def mean(self, eta: np.ndarray, aux: np.ndarray) -> np.ndarray:
        return np.asarray(np.exp(eta))


# ---------------------------------------------------------------------------
# censored Gaussian
# ---------------------------------------------------------------------------


class Tobit(Family):
    """Gaussian, censored from below at ``lower`` and above at ``upper``."""

    name = "tobit"
    variance_aux = True

    def __init__(self, lower: Optional[float], upper: Optional[float]) -> None:
        super().__init__()
        self.lower, self.upper = lower, upper
        self.aux = ["var"]

    def check(self, y: np.ndarray, extra: Dict[str, np.ndarray]) -> None:
        lo = self.lower is not None and bool(np.any(y <= self.lower))
        hi = self.upper is not None and bool(np.any(y >= self.upper))
        if not (lo or hi):
            raise _bad(
                "tobit",
                "some observations at a censoring limit",
                "Set lower= / upper= to the limits, or use family='gaussian'.",
            )
        free = np.ones(len(y), dtype=bool)
        if self.lower is not None:
            free &= y > self.lower
        if self.upper is not None:
            free &= y < self.upper
        if np.unique(y[free]).size < 2:
            raise DataInsufficient(
                "fmm: fewer than two distinct uncensored outcomes.",
                recovery_hint="Check lower= and upper=.",
            )

    def start_aux(self, y: np.ndarray, extra: Dict[str, np.ndarray]) -> np.ndarray:
        return np.array([0.5 * np.log(max(float(np.var(y)), 1e-8))])

    def parts(
        self,
        eta: np.ndarray,
        aux: np.ndarray,
        y: np.ndarray,
        extra: Dict[str, Any],
        grad: bool = True,
    ) -> Parts:
        s = np.exp(aux[0])[None, :]
        z = (y[:, None] - eta) / s
        logf = -_LOG_SQRT_2PI - aux[0][None, :] - 0.5 * z * z
        u = z / s
        v = z * z - 1.0
        for bound, sign in ((self.lower, 1.0), (self.upper, -1.0)):
            if bound is None:
                continue
            hit = y <= bound if sign > 0 else y >= bound
            if not np.any(hit):
                continue
            q = sign * (bound - eta[hit]) / s
            mills = norm_mills(q)
            logf[hit] = norm_logcdf(q)
            u[hit] = -sign * mills / s
            v[hit] = -mills * q
        return logf, u[:, :, None], [v]

    def mean(self, eta: np.ndarray, aux: np.ndarray) -> np.ndarray:
        return eta


# ---------------------------------------------------------------------------
# binary and categorical
# ---------------------------------------------------------------------------


class Binary(Family):
    """Probit and complementary log-log."""

    def __init__(self, name: str) -> None:
        super().__init__()
        self.name = name  # type: ignore[misc]

    def check(self, y: np.ndarray, extra: Dict[str, np.ndarray]) -> None:
        if not np.all(np.isin(y, (0.0, 1.0))):
            raise _bad(
                self.name, "a 0 / 1 outcome", "Recode the outcome to 0 / 1 first."
            )

    def parts(
        self,
        eta: np.ndarray,
        aux: np.ndarray,
        y: np.ndarray,
        extra: Dict[str, Any],
        grad: bool = True,
    ) -> Parts:
        yc = y[:, None]
        if self.name == "probit":
            q = 2.0 * yc - 1.0
            return norm_logcdf(q * eta), (q * norm_mills(q * eta))[:, :, None], []
        lam = np.exp(eta)
        one = yc == 1.0
        logf = np.where(one, log1mexp(lam), -lam)
        # d log(1 - exp(-lam)) / d eta = lam / (exp(lam) - 1)
        up = np.exp(eta - lam - log1mexp(lam))
        return logf, np.where(one, up, -lam)[:, :, None], []

    def mean(self, eta: np.ndarray, aux: np.ndarray) -> np.ndarray:
        if self.name == "probit":
            return norm_cdf(eta)
        return np.asarray(np.exp(log1mexp(np.exp(eta))))


class _Categorical(Family):
    def __init__(self, levels: np.ndarray) -> None:
        super().__init__()
        self.outcomes = list(levels)
        self.J = len(levels)

    def check(self, y: np.ndarray, extra: Dict[str, np.ndarray]) -> None:
        if self.J < 3:
            raise _bad(
                self.name,
                "an outcome with three or more categories",
                "Use family='logit' for a two-category outcome.",
            )


class Ordered(_Categorical):
    """Ordered logit / probit. ``y`` holds category positions 0..J-1."""

    def __init__(self, link: str, levels: np.ndarray) -> None:
        super().__init__(levels)
        self.name = "ologit" if link == "logit" else "oprobit"  # type: ignore[misc]
        self.link = link
        self.aux = [f"cut{j}" for j in range(1, self.J)]

    def start_aux(self, y: np.ndarray, extra: Dict[str, np.ndarray]) -> np.ndarray:
        cum = np.cumsum(np.bincount(y.astype(int), minlength=self.J))[:-1] / len(y)
        return np.asarray(
            special.logit(cum) if self.link == "logit" else special.ndtri(cum)
        )

    def _bounds(
        self, eta: np.ndarray, aux: np.ndarray, j: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        up, lo = j < self.J - 1, j > 0
        a = aux[np.minimum(j, self.J - 2)] - eta
        b = aux[np.maximum(j - 1, 0)] - eta
        return a, b, up, lo

    def _cell(self, a: Any, b: Any, up: np.ndarray, lo: np.ndarray) -> Tuple[Any, ...]:
        """``P = F(a) - F(b)`` in the tail that avoids cancellation, and the
        densities at the two ends."""
        F = expit if self.link == "logit" else norm_cdf
        if self.link == "logit":
            fa, fb = expit(a) * expit(-a), expit(b) * expit(-b)
        else:
            fa = np.exp(-0.5 * a * a - _LOG_SQRT_2PI)
            fb = np.exp(-0.5 * b * b - _LOG_SQRT_2PI)
        fa, fb = np.where(up, fa, 0.0), np.where(lo, fb, 0.0)
        upper = np.real(b) > 0
        P_low = np.where(up, F(a), 1.0) - np.where(lo, F(b), 0.0)
        P_up = np.where(lo, F(-b), 1.0) - np.where(up, F(-a), 0.0)
        return np.where(upper & lo, P_up, P_low), fa, fb

    def parts(
        self,
        eta: np.ndarray,
        aux: np.ndarray,
        y: np.ndarray,
        extra: Dict[str, Any],
        grad: bool = True,
    ) -> Parts:
        j = y.astype(int)
        a, b, up, lo = self._bounds(eta, aux, j)
        up, lo = up[:, None], lo[:, None]
        P, fa, fb = self._cell(a, b, up, lo)
        with np.errstate(all="ignore"):
            # crossed cutpoints make a probability non-positive: nan, which
            # the line search reads as an inadmissible point
            logf = np.log(np.where(np.real(P) > 0, P, np.nan))
            ga, gb = fa / P, fb / P
        dv = []
        for c in range(self.J - 1):
            dv.append(
                np.where((j == c)[:, None], ga, 0.0)
                - np.where((j == c + 1)[:, None], gb, 0.0)
            )
        return logf, (gb - ga)[:, :, None], dv

    def mean(self, eta: np.ndarray, aux: np.ndarray) -> np.ndarray:
        out = []
        for c in range(self.J):
            j = np.full(eta.shape[0], c)
            a, b, up, lo = self._bounds(eta, aux, j)
            out.append(self._cell(a, b, up[:, None], lo[:, None])[0])
        return np.stack(out, axis=2)


class Multinomial(_Categorical):
    """Multinomial logit: ``J - 1`` linear predictors per class."""

    name = "mlogit"

    def __init__(self, levels: np.ndarray, base: int) -> None:
        super().__init__(levels)
        self.base = int(base)
        self.eqs = [j for j in range(self.J) if j != self.base]
        self.m = self.J - 1

    def _logp(self, eta: np.ndarray) -> np.ndarray:
        full = np.zeros(eta.shape[:2] + (self.J,), dtype=eta.dtype)
        full[:, :, self.eqs] = eta
        top = np.max(np.real(full), axis=2, keepdims=True)
        out: np.ndarray = (
            full - top - np.log(np.sum(np.exp(full - top), axis=2, keepdims=True))
        )
        return out

    def parts(
        self,
        eta: np.ndarray,
        aux: np.ndarray,
        y: np.ndarray,
        extra: Dict[str, Any],
        grad: bool = True,
    ) -> Parts:
        j = y.astype(int)
        lp = self._logp(eta)
        hit = (j[:, None] == np.array(self.eqs)[None, :])[:, None, :]
        return lp[np.arange(len(j)), :, j], hit - np.exp(lp[:, :, self.eqs]), []

    def mean(self, eta: np.ndarray, aux: np.ndarray) -> np.ndarray:
        return np.asarray(np.exp(self._logp(eta)))


# ---------------------------------------------------------------------------
# durations
# ---------------------------------------------------------------------------


class Survival(Family):
    """Parametric survival with right censoring (``extra['event']``).

    ``metric='ph'`` (Weibull, exponential) has hazard
    ``p t^(p-1) exp(x'b)``; ``metric='aft'`` has ``log t = x'b + error``.
    The log density is that of ``t`` itself.
    """

    _AUX: ClassVar[Dict[str, List[str]]] = {
        "weibull": ["ln_p"],
        "exponential": [],
        "lognormal": ["logs"],
        "loglogistic": ["logs"],
    }

    def __init__(self, name: str, metric: str) -> None:
        super().__init__()
        self.name = name  # type: ignore[misc]
        self.metric = metric
        self.aux = list(self._AUX[name])

    def check(self, y: np.ndarray, extra: Dict[str, np.ndarray]) -> None:
        if np.any(y <= 0):
            raise _bad(
                self.name,
                "strictly positive durations",
                "Drop or fix the rows with a zero or negative duration.",
            )
        d = extra["event"]
        if not np.all(np.isin(d, (0.0, 1.0))):
            raise MethodIncompatibility(
                "fmm: the event column must be 1 (failure) or 0 (censored).",
                recovery_hint="Recode event= to 0 / 1.",
            )
        if d.sum() < 2:
            raise DataInsufficient(
                "fmm: fewer than two failures in the estimation sample.",
                recovery_hint="Check the event column.",
            )

    def split_variable(self, y: np.ndarray) -> np.ndarray:
        return cast(np.ndarray, np.log(y))

    def start_aux(self, y: np.ndarray, extra: Dict[str, np.ndarray]) -> np.ndarray:
        if not self.aux:
            return np.zeros(0)
        ls = 0.5 * float(np.log(max(float(np.var(np.log(y))), 1e-3)))
        if self.name == "weibull":  # sd(log t) = pi / (sqrt(6) p)
            return np.array([np.log(np.pi / np.sqrt(6.0)) - ls])
        if self.name == "loglogistic":
            return np.array([ls + np.log(np.sqrt(3.0) / np.pi)])
        return np.array([ls])

    def parts(
        self,
        eta: np.ndarray,
        aux: np.ndarray,
        y: np.ndarray,
        extra: Dict[str, Any],
        grad: bool = True,
    ) -> Parts:
        d = extra["event"][:, None]
        lt = np.log(y)[:, None]
        if self.name in ("weibull", "exponential"):
            a = aux[0][None, :] if self.aux else np.zeros((1, 1))
            p = np.exp(a)
            deta: Union[float, np.ndarray]
            if self.metric == "ph":
                w = eta + p * lt
                deta, dw_da = 1.0, p * lt
            else:
                w = p * (lt - eta)
                deta, dw_da = -p, w
            H = np.exp(w)
            logf = d * (a + w - lt) - H
            g = d - H
            v = [d + g * dw_da] if self.aux else []
            return logf, np.asarray(g * deta)[:, :, None], v
        s = np.exp(aux[0])[None, :]
        z = (lt - eta) / s
        if self.name == "lognormal":
            mills = norm_mills(-z)
            fail = -lt - aux[0][None, :] - _LOG_SQRT_2PI - 0.5 * z * z
            logf = np.where(d == 1, fail, norm_logcdf(-z))
            gz = np.where(d == 1, -z, -mills)
        else:
            fail = z - aux[0][None, :] - lt - 2.0 * softplus(z)
            logf = np.where(d == 1, fail, -softplus(z))
            gz = np.where(d == 1, 1.0 - 2.0 * expit(z), -expit(z))
        return logf, (-gz / s)[:, :, None], [-d - gz * z]

    def mean(self, eta: np.ndarray, aux: np.ndarray) -> np.ndarray:
        if self.name in ("weibull", "exponential"):
            ip = np.exp(-aux[0])[None, :] if self.aux else np.ones((1, 1))
            loc = -eta * ip if self.metric == "ph" else eta
            return np.asarray(np.exp(loc + gammaln(1.0 + ip)))
        s = np.exp(aux[0])[None, :]
        if self.name == "lognormal":
            return np.asarray(np.exp(eta + 0.5 * s * s))
        with np.errstate(all="ignore"):
            g = np.pi * s / np.sin(np.pi * s)
        # the log-logistic mean exists only for a shape s below one
        return np.asarray(np.exp(eta) * np.where(np.real(s) < 1.0, g, np.nan))


SURVIVAL = ("weibull", "exponential", "lognormal", "loglogistic")
CATEGORICAL = ("mlogit", "ologit", "oprobit")
FAMILY_NAMES = (
    "gaussian",
    "logit",
    "poisson",
    "nbreg",
    "gamma",
    "tobit",
    "probit",
    "cloglog",
    "mlogit",
    "ologit",
    "oprobit",
) + SURVIVAL


def make_family(
    fam: str,
    dispersion: Optional[str],
    metric: Optional[str],
    ll: Optional[float],
    ul: Optional[float],
    levels: Optional[np.ndarray],
    base_value: Any,
) -> Optional[Family]:
    """The density object of ``fam``; ``None`` for the three families that
    :mod:`._fmm_core` writes out itself."""
    if base_value is not None and fam != "mlogit":
        raise MethodIncompatibility(
            f"fmm: base_value= applies to family='mlogit', not {fam!r}.",
            recovery_hint="Drop base_value=; lcbase= sets the base class.",
        )
    if fam == "nbreg":
        return NegBin(dispersion or "mean")
    if fam == "gamma":
        return Gamma()
    if fam == "tobit":
        return Tobit(
            None if ll is None else float(ll), None if ul is None else float(ul)
        )
    if fam in ("probit", "cloglog"):
        return Binary(fam)
    if fam in SURVIVAL:
        return Survival(fam, metric or "aft")
    if fam in CATEGORICAL:
        assert levels is not None
        if fam != "mlogit":
            return Ordered("logit" if fam == "ologit" else "probit", levels)
        if base_value is None:
            base = 0
        else:
            hit = [i for i, v in enumerate(levels) if v == base_value]
            if not hit:
                raise MethodIncompatibility(
                    f"fmm: base_value={base_value!r} is not an outcome category.",
                    recovery_hint=f"Use one of {[str(v) for v in levels]}.",
                )
            base = hit[0]
        return Multinomial(levels, base)
    return None


def code_categories(
    formula: str, frame: pd.DataFrame
) -> Tuple[pd.DataFrame, np.ndarray]:
    """Replace a categorical outcome by its category positions 0..J-1."""
    name = formula.split("~", 1)[0].strip().strip("`")
    if name not in frame.columns:
        raise ColumnNotFound(
            f"fmm: a categorical outcome must be a column of data; got {name!r}.",
            recovery_hint="Create the outcome column first.",
        )
    col = frame[name]
    if isinstance(col.dtype, pd.CategoricalDtype):
        present = set(col.dropna().unique())
        levels = [v for v in col.cat.categories if v in present]
    else:
        levels = sorted(col.dropna().unique())
        if all(isinstance(v, (float, np.floating)) and v == int(v) for v in levels):
            levels = [int(v) for v in levels]
    out = frame.copy()
    out[name] = col.map({v: float(i) for i, v in enumerate(levels)}).astype(float)
    return out, np.array(levels, dtype=object)
