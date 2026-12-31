"""
Scalar prior distributions written as text: ``"cauchy(0, 2.5)"``.

:class:`Prior` is the parser, the normalised log density, the probability
of an interval and the random draws of one prior. It is shared by
``sp.bayes_regress`` (``coef_prior=``, ``cut_prior=``, ...),
``sp.bayes_nl`` and ``sp.bayes_custom``.

The two argument orders that differ between programs (the second argument
of a normal is a variance in Stata and a standard deviation in Stan; that
of a gamma a scale in Stata and a rate in Stan) must be given by keyword.
"""

from __future__ import annotations

import ast
import re
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from scipy import special

from .._deferred import stats
from ..exceptions import MethodIncompatibility

_INF = float("inf")

_FAMILIES = (
    "normal, t, cauchy, laplace, flat, uniform, gamma, invgamma, exponential, "
    "beta, lognormal, half_normal, half_cauchy, half_t, jeffreys"
)

_ALIASES = {
    "gaussian": "normal",
    "norm": "normal",
    "student_t": "t",
    "student": "t",
    "double_exponential": "laplace",
    "unif": "uniform",
    "igamma": "invgamma",
    "inv_gamma": "invgamma",
    "inverse_gamma": "invgamma",
    "expon": "exponential",
    "halfnormal": "half_normal",
    "halfcauchy": "half_cauchy",
    "halft": "half_t",
    "half_student_t": "half_t",
}

#: families that are scale mixtures of normals on the whole line
MIXTURE = ("normal", "t", "cauchy", "laplace", "flat")


def _fail(text: str) -> MethodIncompatibility:
    return MethodIncompatibility(
        f"prior {text}",
        recovery_hint="Write priors as 'normal(0, sd=10)', 'cauchy(0, 2.5)', "
        "'gamma(2, rate=0.1)'; families: " + _FAMILIES + ".",
    )


def _one_of(given: Dict[str, float], names: Sequence[str], what: str, why: str) -> str:
    have = [n for n in names if n in given]
    if len(have) != 1:
        raise _fail(
            f"{what}: give exactly one of "
            + " / ".join(f"{n}=" for n in names)
            + f" by keyword ({why})"
        )
    return have[0]


class Prior:
    """One scalar prior, normalised (except ``flat`` and ``jeffreys``)."""

    def __init__(
        self,
        family: str,
        par: Dict[str, float],
        lower: float = -_INF,
        upper: float = _INF,
        label: str = "",
        dist: Any = None,
    ) -> None:
        self.family = family
        self.par = par
        self.lower, self.upper = lower, upper
        self.label = label
        self.dist = dist
        self._log_mass: Optional[float] = None

    # -- construction ------------------------------------------------------
    @classmethod
    def parse(cls, spec: Any) -> "Prior":
        """A prior from its text, a frozen scipy distribution or itself."""
        if isinstance(spec, Prior):
            return spec
        if hasattr(spec, "logpdf") and hasattr(spec, "rvs"):
            lo, hi = (float(v) for v in spec.support())
            name = getattr(getattr(spec, "dist", None), "name", "distribution")
            return cls("scipy", {}, lo, hi, f"scipy {name}", spec)
        if not isinstance(spec, str):
            raise _fail(
                f"must be text such as 'normal(0, sd=1)'; got {type(spec).__name__}"
            )
        text = spec.strip()
        m = re.match(r"^([A-Za-z_]+)\s*(\((.*)\))?\s*$", text, flags=re.S)
        if m is None:
            raise _fail(f"{spec!r} cannot be read")
        fam = m.group(1).lower()
        fam = _ALIASES.get(fam, fam)
        pos: List[float] = []
        kw: Dict[str, float] = {}
        if m.group(3):
            try:
                call = ast.parse(f"f({m.group(3)})", mode="eval").body
                assert isinstance(call, ast.Call)
                pos = [float(_number(a)) for a in call.args]
                kw = {str(k.arg): float(_number(k.value)) for k in call.keywords}
            except (SyntaxError, ValueError, AssertionError) as exc:
                raise _fail(f"{spec!r} cannot be read ({exc})") from exc
        return cls._build(fam, pos, kw, text)

    @classmethod
    def _build(
        cls, fam: str, pos: List[float], kw: Dict[str, float], text: str
    ) -> "Prior":
        def take(names: Sequence[str], defaults: Sequence[Optional[float]]) -> list:
            if len(pos) > len(names):
                raise _fail(f"{text!r}: too many arguments for {fam}")
            vals = dict(zip(names, pos))
            for key, val in kw.items():
                if key not in names or key in vals:
                    raise _fail(
                        f"{text!r}: {fam} takes ({', '.join(names)}); got {key}="
                    )
                vals[key] = val
            out = []
            for nm, dflt in zip(names, defaults):
                if nm not in vals and dflt is None:
                    raise _fail(f"{text!r}: {fam} needs {nm}")
                out.append(vals.get(nm, dflt))
            return out

        # half_cauchy(0, 2.5): the location written out, as in Stan programs
        at = {"half_normal": 0, "half_cauchy": 0, "half_t": 1}.get(fam)
        if (
            at is not None
            and len(pos) + len(kw) == at + 2
            and pos[at : at + 1] == [0.0]
        ):
            pos = pos[:at] + pos[at + 1 :]
        lo, hi = -_INF, _INF
        if fam in ("normal", "lognormal", "half_normal"):
            if len(pos) > (0 if fam == "half_normal" else 1):
                raise _fail(
                    f"{text!r}: write the spread of a {fam} as sd= or var= (Stata "
                    "reads the second argument as a variance, Stan as a standard "
                    "deviation)"
                )
            key = _one_of(kw, ("sd", "var"), repr(text), "Stata: var, Stan: sd")
            spread = kw.pop(key)
            sd = spread if key == "sd" else float(np.sqrt(max(spread, 0.0)))
            if fam == "half_normal":
                take((), ())
                par = {"mean": 0.0, "sd": sd}
                lo = 0.0
            else:
                par = {"mean": take(("mean",), (0.0,))[0], "sd": sd}
                lo = 0.0 if fam == "lognormal" else lo
            positive = {"sd": sd}
        elif fam in ("t", "half_t"):
            if fam == "t":
                df, loc, sc = take(("df", "loc", "scale"), (None, 0.0, 1.0))
            else:
                (df, sc), loc, lo = take(("df", "scale"), (None, 1.0)), 0.0, 0.0
            par = {"df": df, "loc": loc, "scale": sc}
            positive = {"df": df, "scale": sc}
        elif fam in ("cauchy", "half_cauchy"):
            if fam == "cauchy":
                loc, sc = take(("loc", "scale"), (0.0, 1.0))
            else:
                sc, loc, lo = take(("scale",), (1.0,))[0], 0.0, 0.0
            par = {"df": 1.0, "loc": loc, "scale": sc}
            positive = {"scale": sc}
        elif fam == "laplace":
            loc, sc = take(("loc", "scale"), (0.0, 1.0))
            par, positive = {"loc": loc, "scale": sc}, {"scale": sc}
        elif fam in ("flat", "jeffreys"):
            take((), ())
            par, positive = {}, {}
            lo = 0.0 if fam == "jeffreys" else lo
        elif fam == "uniform":
            lo, hi = take(("lower", "upper"), (None, None))
            if not lo < hi:
                raise _fail(f"{text!r}: the lower limit must be below the upper one")
            par, positive = {}, {}
        elif fam == "gamma":
            if len(pos) > 1:
                raise _fail(
                    f"{text!r}: write the second argument of a gamma as rate= or "
                    "scale= (Stata reads it as a scale, Stan as a rate)"
                )
            key = _one_of(kw, ("rate", "scale"), repr(text), "Stata: scale, Stan: rate")
            val = kw.pop(key)
            shape = take(("shape",), (None,))[0]
            positive = {"shape": shape, key: val}
            par = {"shape": shape, "rate": val if key == "rate" else 1.0 / (val or 1.0)}
            lo = 0.0
        elif fam == "invgamma":
            shape, sc = take(("shape", "scale"), (None, None))
            par, lo = {"shape": shape, "scale": sc}, 0.0
            positive = dict(par)
        elif fam == "exponential":
            if pos:
                raise _fail(
                    f"{text!r}: write rate= or mean= (Stata's argument is the mean, "
                    "Stan's the rate)"
                )
            key = _one_of(
                kw, ("rate", "mean", "scale"), repr(text), "Stata: mean, Stan: rate"
            )
            val = kw.pop(key)
            take((), ())
            positive = {key: val}
            par = {"shape": 1.0, "rate": val if key == "rate" else 1.0 / (val or 1.0)}
            lo = 0.0
        elif fam == "beta":
            a, b = take(("a", "b"), (None, None))
            par, lo, hi = {"a": a, "b": b}, 0.0, 1.0
            positive = dict(par)
        else:
            raise _fail(f"family {fam!r} is not known")
        bad = [k for k, v in positive.items() if not (v > 0 and np.isfinite(v))]
        if bad:
            raise _fail(f"{text!r}: {', '.join(bad)} must be positive")
        return cls(fam, par, lo, hi, text)

    # -- properties --------------------------------------------------------
    @property
    def proper(self) -> bool:
        return self.family not in ("flat", "jeffreys") or bool(
            self.family == "flat"
            and np.isfinite(self.lower)
            and np.isfinite(self.upper)
        )

    def scipy(self) -> Any:
        """The untruncated distribution as a frozen scipy object."""
        p, f = self.par, self.family
        if f == "scipy":
            return self.dist
        if f == "normal":
            return stats.norm(p["mean"], p["sd"])
        if f == "half_normal":
            return stats.halfnorm(0.0, p["sd"])
        if f == "lognormal":
            return stats.lognorm(p["sd"], scale=np.exp(p["mean"]))
        if f == "t":
            return stats.t(p["df"], p["loc"], p["scale"])
        if f == "cauchy":
            return stats.cauchy(p["loc"], p["scale"])
        if f == "half_cauchy":
            return stats.halfcauchy(0.0, p["scale"])
        if f == "laplace":
            return stats.laplace(p["loc"], p["scale"])
        if f == "uniform":
            return stats.uniform(self.lower, self.upper - self.lower)
        if f in ("gamma", "exponential"):
            return stats.gamma(p["shape"], scale=1.0 / p["rate"])
        if f == "invgamma":
            return stats.invgamma(p["shape"], scale=p["scale"])
        if f == "beta":
            return stats.beta(p["a"], p["b"])
        return None

    def truncated(self, lower: float, upper: float) -> "Prior":
        """This prior restricted to ``(lower, upper)`` and renormalised."""
        lo, hi = max(self.lower, float(lower)), min(self.upper, float(upper))
        if not lo < hi:
            raise _fail(
                f"{self.label!r} has no mass between the bounds {lower} and {upper}"
            )
        if lo == self.lower and hi == self.upper:
            return self
        out = Prior(self.family, self.par, lo, hi, self.label, self.dist)
        return out

    def mass(self, lower: float, upper: float) -> float:
        """Prior probability of an interval (nan for an improper prior)."""
        d = self.scipy()
        if d is None or self.family == "half_t":
            if self.family != "half_t":
                return float("nan")
            d = stats.t(self.par["df"], 0.0, self.par["scale"])
            lower = max(lower, 0.0)
            return float(2.0 * (d.cdf(upper) - d.cdf(lower)))
        if lower > d.median():
            return float(d.sf(lower) - d.sf(upper))
        return float(d.cdf(upper) - d.cdf(lower))

    @property
    def log_mass(self) -> float:
        """Log of the mass kept by a truncation (0 for an improper prior)."""
        if self._log_mass is None:
            if self.family == "flat" and self.proper:
                self._log_mass = float(np.log(self.upper - self.lower))
            elif self.family in ("flat", "jeffreys"):
                self._log_mass = 0.0
            else:
                m = self.mass(self.lower, self.upper)
                if not m > 0:
                    raise _fail(
                        f"{self.label!r} has no mass between {self.lower} and "
                        f"{self.upper}"
                    )
                self._log_mass = float(np.log(min(m, 1.0)))
        return self._log_mass

    def logpdf(self, x: Any) -> Any:
        """Log density, ``-inf`` outside the support."""
        x = np.asarray(x, dtype=float)
        p, f = self.par, self.family
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            if f in ("normal", "half_normal"):
                z = (x - p["mean"]) / p["sd"]
                out = -0.5 * z * z - np.log(p["sd"]) - 0.5 * np.log(2.0 * np.pi)
                out = out + (np.log(2.0) if f == "half_normal" else 0.0)
            elif f in ("t", "half_t", "cauchy", "half_cauchy"):
                v, s = p["df"], p["scale"]
                z = (x - p["loc"]) / s
                out = (
                    special.gammaln(0.5 * (v + 1.0))
                    - special.gammaln(0.5 * v)
                    - 0.5 * np.log(v * np.pi)
                    - np.log(s)
                    - 0.5 * (v + 1.0) * np.log1p(z * z / v)
                )
                out = out + (np.log(2.0) if f.startswith("half") else 0.0)
            elif f == "laplace":
                out = -np.abs(x - p["loc"]) / p["scale"] - np.log(2.0 * p["scale"])
            elif f == "flat":
                out = np.zeros_like(x)
            elif f == "jeffreys":
                out = -np.log(x)
            elif f == "uniform":
                out = np.full_like(x, 0.0)
            elif f in ("gamma", "exponential"):
                a, r = p["shape"], p["rate"]
                out = special.xlogy(a - 1.0, x) - r * x
                out = out + a * np.log(r) - special.gammaln(a)
            elif f == "invgamma":
                a, b = p["shape"], p["scale"]
                out = -(a + 1.0) * np.log(x) - b / x
                out = out + a * np.log(b) - special.gammaln(a)
            elif f == "beta":
                out = special.xlogy(p["a"] - 1.0, x) + special.xlog1py(p["b"] - 1.0, -x)
                out = out - special.betaln(p["a"], p["b"])
            elif f == "lognormal":
                lx = np.log(x)
                z = (lx - p["mean"]) / p["sd"]
                out = -0.5 * z * z - lx - np.log(p["sd"]) - 0.5 * np.log(2.0 * np.pi)
            else:
                out = np.asarray(self.dist.logpdf(x), dtype=float)
        norm = np.log(self.upper - self.lower) if f == "uniform" else self.log_mass
        out = np.where((x > self.lower) & (x < self.upper), out - norm, -_INF)
        return out if out.ndim else float(out)

    def rvs(self, rng: np.random.Generator, size: Any = None) -> Any:
        """Draws by inversion (proper priors only)."""
        if not self.proper:
            raise _fail(f"{self.label!r} is improper and cannot be simulated")
        u = rng.random(size)
        if self.family in ("uniform", "flat"):
            return self.lower + (self.upper - self.lower) * u
        if self.family == "half_t":
            d = stats.t(self.par["df"], 0.0, self.par["scale"])
        else:
            d = self.scipy()
        lo, hi = d.cdf(self.lower), d.cdf(self.upper)
        return d.ppf(lo + (hi - lo) * u)

    def center(self) -> float:
        """A point inside the support, for starting values."""
        if not self.proper:
            if np.isfinite(self.lower):
                return self.lower + 1.0
            return self.upper - 1.0 if np.isfinite(self.upper) else 0.0
        if self.family in ("uniform", "flat"):
            return 0.5 * (self.lower + self.upper)
        if self.family == "half_t":
            d = stats.t(self.par["df"], 0.0, self.par["scale"])
        else:
            d = self.scipy()
        return float(d.ppf(0.5 * (d.cdf(self.lower) + d.cdf(self.upper))))


def _number(node: ast.AST) -> float:
    """A numeric literal, with arithmetic, ``pi``, ``sqrt`` and ``inf``."""
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.Name) and node.id in ("inf", "pi", "e"):
        return {"inf": _INF, "pi": float(np.pi), "e": float(np.e)}[node.id]
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        val = _number(node.operand)
        return -val if isinstance(node.op, ast.USub) else val
    if isinstance(node, ast.BinOp):
        a, b = _number(node.left), _number(node.right)
        if isinstance(node.op, ast.Add):
            return a + b
        if isinstance(node.op, ast.Sub):
            return a - b
        if isinstance(node.op, ast.Mult):
            return a * b
        if isinstance(node.op, ast.Div):
            return a / b
        if isinstance(node.op, ast.Pow):
            return float(a**b)
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in ("sqrt", "log", "exp")
        and len(node.args) == 1
    ):
        return float(getattr(np, node.func.id)(_number(node.args[0])))
    raise MethodIncompatibility("arguments must be numbers")
