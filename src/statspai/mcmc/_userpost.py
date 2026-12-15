"""
A user-written log posterior with named, possibly bounded and vector-valued
parameters, shared by ``sp.bayes_custom``, ``sp.bayes_quadrature``,
``sp.importance_sampling`` and ``sp.bayes_nl``.

The samplers work on the unconstrained vector ``u``: a parameter with a
lower bound is ``lower + exp(u)``, one with an upper bound ``upper -
exp(u)``, one with both ``lower + (upper - lower) * expit(u)``. The
Jacobian of the map is added to the density here, so the user states the
density on the natural scale.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import special

from ..exceptions import MethodIncompatibility
from ._priors import Prior

_INF = float("inf")


class UserPosterior:
    """``logpost`` (and priors) as a function of the unconstrained vector."""

    #: the result object has no regression design
    no_design = True
    name = "custom"

    def __init__(
        self,
        fn: str,
        logpost: Callable[..., Any],
        init: Any,
        data: Any = None,
        *,
        priors: Optional[Mapping[str, Any]] = None,
        bounds: Optional[Mapping[str, Any]] = None,
        grad: Optional[Callable[..., Any]] = None,
        param_names: Any = None,
    ) -> None:
        self.fn, self.logpost, self.data, self.user_grad = fn, logpost, data, grad
        if not callable(logpost):
            raise self._bad(
                "logpost must be a callable returning the log posterior density.",
                "Pass logpost=lambda theta, data: ...",
            )
        if grad is not None and not callable(grad):
            raise self._bad(
                "grad must be a callable returning the gradient of logpost.",
                "Pass grad=None for numerical derivatives.",
            )
        vector = isinstance(init, Mapping) and any(
            np.ndim(v) > 0 for v in init.values()
        )
        #: whether ``logpost`` receives a dict by name
        self.by_name = bool(vector or priors is not None or bounds is not None)
        if self.by_name and not isinstance(init, Mapping):
            raise self._bad(
                "priors= and bounds= name the parameters, so init= must be a dict.",
                "Pass init={'b': [0.0, 0.0], 'sigma': 1.0}.",
            )
        self.slots: List[Tuple[str, slice, Tuple[int, ...]]] = []
        self.names: List[str] = []
        parts: List[np.ndarray] = []
        if isinstance(init, Mapping):
            labels = param_names if isinstance(param_names, Mapping) else {}
            if param_names is not None and not isinstance(param_names, Mapping):
                raise self._bad(
                    "init= is a dict, which already names the parameters.",
                    "Drop param_names=, or pass a dict of labels for the elements "
                    "of the vector parameters.",
                )
            pos = 0
            for nm, val in init.items():
                arr = np.asarray(val, dtype=float)
                self.slots.append((str(nm), slice(pos, pos + arr.size), arr.shape))
                parts.append(arr.ravel())
                self.names += self._labels(str(nm), arr, labels.get(nm))
                pos += arr.size
        else:
            arr = np.atleast_1d(np.asarray(init, dtype=float)).ravel()
            parts.append(arr)
            self.names = (
                [f"theta{j + 1}" for j in range(arr.size)]
                if param_names is None
                else [str(v) for v in param_names]
            )
        theta = np.concatenate(parts) if parts else np.zeros(0)
        if theta.size == 0:
            raise self._bad("init= is empty; there is no parameter to sample.", "")
        if len(self.names) != theta.size or len(set(self.names)) != theta.size:
            raise self._bad(
                f"{theta.size} starting value(s) need as many distinct names; got "
                f"{self.names}.",
                "Give one name per starting value.",
            )
        if not np.all(np.isfinite(theta)):
            raise self._bad("init= contains a non-finite value.", "")
        self.k = theta.size
        self.theta0 = theta
        self.lower = np.full(self.k, -_INF)
        self.upper = np.full(self.k, _INF)
        self.priors: List[Tuple[str, slice, Prior]] = []
        self._set_priors(priors or {}, bounds or {})
        self.has_priors = priors is not None
        self.low = np.isfinite(self.lower) & ~np.isfinite(self.upper)
        self.up = ~np.isfinite(self.lower) & np.isfinite(self.upper)
        self.box = np.isfinite(self.lower) & np.isfinite(self.upper)
        self.free = not (self.low.any() or self.up.any() or self.box.any())
        out = ~((theta > self.lower) & (theta < self.upper))
        if out.any():
            bad = [n for n, o in zip(self.names, out) if o]
            raise self._bad(
                f"the starting values of {bad} are outside their bounds or the "
                "support of their prior.",
                "Start the chain strictly inside the bounds.",
            )
        self.u0 = self.to_u(theta)

    def _bad(self, text: str, hint: str) -> MethodIncompatibility:
        return MethodIncompatibility(f"sp.{self.fn}: {text}", recovery_hint=hint)

    def _labels(self, name: str, arr: np.ndarray, given: Any) -> List[str]:
        if given is not None:
            if len(given) != arr.size:
                raise self._bad(
                    f"param_names[{name!r}] has {len(given)} labels for {arr.size} "
                    "elements.",
                    "Give one label per element.",
                )
            return [f"{name}[{g}]" for g in given]
        if arr.ndim == 0:
            return [name]
        return [
            f"{name}[{','.join(str(i + 1) for i in idx)}]"
            for idx in np.ndindex(arr.shape)
        ]

    def _set_priors(self, priors: Mapping[str, Any], bounds: Mapping[str, Any]) -> None:
        slots = {nm: sl for nm, sl, _ in self.slots}
        unknown = [k for k in list(priors) + list(bounds) if str(k) not in slots]
        if unknown:
            raise self._bad(
                f"priors= / bounds= name unknown parameters {unknown}; the parameters "
                f"of init= are {list(slots)}.",
                "Use the names of init=.",
            )
        for nm, b in bounds.items():
            try:
                lo, hi = b
                lo = -_INF if lo is None else lo
                hi = _INF if hi is None else hi
                self.lower[slots[nm]], self.upper[slots[nm]] = lo, hi
                ok = bool(np.all(self.lower[slots[nm]] < self.upper[slots[nm]]))
            except (TypeError, ValueError):
                ok = False
            if not ok:
                raise self._bad(
                    f"bounds[{nm!r}] must be a pair (lower, upper) with lower < upper; "
                    f"got {b!r}.",
                    "Use None for an open side: bounds={'sigma': (0, None)}.",
                )
        for nm, spec in priors.items():
            sl = slots[nm]
            pr = Prior.parse(spec)
            lo, hi = self.lower[sl], self.upper[sl]
            same = bool(np.all(lo == lo[0]) and np.all(hi == hi[0]))
            if same:
                pr = pr.truncated(float(lo[0]), float(hi[0]))
                self.priors.append((nm, sl, pr))
            else:
                for j in range(sl.start, sl.stop):
                    one = pr.truncated(float(self.lower[j]), float(self.upper[j]))
                    self.priors.append((self.names[j], slice(j, j + 1), one))
            self.lower[sl] = np.maximum(lo, pr.lower)
            self.upper[sl] = np.minimum(hi, pr.upper)

    # -- properties --------------------------------------------------------
    @property
    def proper(self) -> bool:
        """Whether every parameter has a proper prior, so that the density
        has the marginal likelihood as its integral (``logpost`` being the
        log likelihood)."""
        covered = np.zeros(self.k, dtype=bool)
        for _, sl, pr in self.priors:
            if pr.proper:
                covered[sl] = True
        return bool(covered.all())

    def describe(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {nm: pr.label for nm, _, pr in self.priors}
        missing = [
            nm for nm, sl, _ in self.slots if nm not in {p[0] for p in self.priors}
        ]
        if not self.has_priors or missing:
            out["posterior"] = (
                "user-written log density (prior included)"
                if not self.has_priors
                else f"flat on {missing}, or a prior inside logpost"
            )
        return out

    def marginal_prior_logpdf(self, name: str, value: float) -> float:
        for nm, sl, pr in self.priors:
            if name in self.names[sl] and pr.proper:
                return float(pr.logpdf(value))
        raise self._bad(f"{name!r} has no stated proper prior.", "State it in priors=.")

    # -- transformations ---------------------------------------------------
    def to_u(self, theta: np.ndarray) -> np.ndarray:
        x = np.array(theta, dtype=float)
        if self.free:
            return x
        lo, hi = self.lower, self.upper
        x[..., self.low] = np.log(x[..., self.low] - lo[self.low])
        x[..., self.up] = np.log(hi[self.up] - x[..., self.up])
        b = self.box
        x[..., b] = np.log(x[..., b] - lo[b]) - np.log(hi[b] - x[..., b])
        return x

    def from_u(self, u: np.ndarray) -> np.ndarray:
        x = np.array(u, dtype=float)
        if self.free:
            return x
        lo, hi = self.lower, self.upper
        with np.errstate(over="ignore"):
            x[..., self.low] = lo[self.low] + np.exp(x[..., self.low])
            x[..., self.up] = hi[self.up] - np.exp(x[..., self.up])
        b = self.box
        x[..., b] = lo[b] + (hi[b] - lo[b]) * special.expit(x[..., b])
        return x

    def log_jac(self, u: np.ndarray) -> float:
        if self.free:
            return 0.0
        b = self.box
        v = u[b]
        return float(
            u[self.low].sum()
            + u[self.up].sum()
            + np.sum(np.log(self.upper[b] - self.lower[b]) - np.abs(v))
            - 2.0 * np.sum(np.log1p(np.exp(-np.abs(v))))
        )

    # -- densities ---------------------------------------------------------
    def unpack(self, theta: np.ndarray) -> Any:
        """What ``logpost`` receives."""
        if not self.by_name:
            return theta
        return {
            # a numpy scalar: overflow gives inf instead of an exception
            nm: (theta[sl.start] if shape == () else theta[sl].reshape(shape))
            for nm, sl, shape in self.slots
        }

    def _call(self, f: Callable[..., Any], theta: np.ndarray) -> Any:
        arg = self.unpack(theta)
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            return f(arg) if self.data is None else f(arg, self.data)

    def log_user(self, theta: np.ndarray) -> float:
        val = self._call(self.logpost, theta)
        try:
            out = float(val)
        except (TypeError, ValueError) as exc:
            raise self._bad(
                "logpost must return one number (the log posterior); got "
                f"{type(val).__name__}.",
                "Sum the pointwise log densities.",
            ) from exc
        return out if out == out else -_INF

    def log_prior(self, theta: np.ndarray) -> float:
        out = 0.0
        for _, sl, pr in self.priors:
            if pr.family == "normal" and not np.isfinite(pr.lower - pr.upper):
                # the common case without the overhead of Prior.logpdf
                z = (theta[sl] - pr.par["mean"]) / pr.par["sd"]
                if np.isneginf(pr.lower) and np.isposinf(pr.upper):
                    out += -0.5 * float(z @ z) - z.size * (
                        np.log(pr.par["sd"]) + 0.5 * np.log(2.0 * np.pi)
                    )
                    continue
            out += float(np.sum(pr.logpdf(theta[sl])))
        return float(out)

    def _separable(self, u: np.ndarray) -> np.ndarray:
        """Log prior plus log Jacobian, element by element."""
        theta = self.from_u(u)
        out = np.zeros(self.k)
        for _, sl, pr in self.priors:
            out[sl] += pr.logpdf(theta[sl])
        if not self.free:
            out[self.low] += u[self.low]
            out[self.up] += u[self.up]
            v = np.abs(u[self.box])
            out[self.box] += -v - 2.0 * np.log1p(np.exp(-v))
        return out

    def log_lik(self, theta: np.ndarray) -> float:
        return self.log_user(theta)

    def log_kernel(self, u: np.ndarray) -> float:
        theta = self.from_u(u)
        lp = self.log_prior(theta) + self.log_jac(u)
        if not np.isfinite(lp):
            return -_INF
        val = lp + self.log_user(theta)
        return float(val) if val == val else -_INF

    def grad(self, u: np.ndarray) -> np.ndarray:
        """Gradient of :meth:`log_kernel`."""
        if self.user_grad is None:
            return self._numeric_grad(u)
        theta = self.from_u(u)
        raw = self._call(self.user_grad, theta)
        if isinstance(raw, Mapping):
            try:
                g = np.concatenate(
                    [np.asarray(raw[nm], float).ravel() for nm, _, _ in self.slots]
                )
            except KeyError as exc:
                raise self._bad(
                    f"grad returned no entry for {exc}.",
                    "Return a dict with the names of init=.",
                ) from exc
        else:
            g = np.asarray(raw, dtype=float).ravel()
        if g.size != self.k:
            raise self._bad(
                f"grad returned {g.size} derivative(s) for {self.k} parameter(s).",
                "Return one derivative per parameter, in the order of init=.",
            )
        g = np.where(np.isfinite(g), g, 0.0)
        for _, sl, pr in self.priors:
            x = theta[sl]
            h = 1e-6 * np.maximum(np.abs(x), 1e-3)
            g[sl] = g[sl] + (pr.logpdf(x + h) - pr.logpdf(x - h)) / (2.0 * h)
        if self.free:
            return g
        out = np.array(g, dtype=float)
        e = np.exp(np.minimum(u, 700.0))
        out[self.low] = g[self.low] * e[self.low] + 1.0
        out[self.up] = -g[self.up] * e[self.up] + 1.0
        b = self.box
        p = special.expit(u[b])
        out[b] = g[b] * (self.upper[b] - self.lower[b]) * p * (1.0 - p) + 1.0 - 2.0 * p
        return out

    def _numeric_grad(self, u: np.ndarray) -> np.ndarray:
        h = 6e-6 * np.maximum(1.0, np.abs(u))
        with np.errstate(invalid="ignore"):
            out = (self._separable(u + h) - self._separable(u - h)) / (2.0 * h)
        out = np.where(np.isfinite(out), out, 0.0)
        for j in range(self.k):
            a, b = u.copy(), u.copy()
            a[j] += h[j]
            b[j] -= h[j]
            up = self.log_user(self.from_u(a))
            dn = self.log_user(self.from_u(b))
            # next to the edge of the support the slope is not defined; zero
            # keeps the leapfrog map deterministic, hence the chain valid
            out[j] += (up - dn) / (a[j] - b[j]) if np.isfinite(up - dn) else 0.0
        return out


def check_data(fn: str, data: Any) -> None:
    """``data`` is a DataFrame or absent."""
    if data is not None and not isinstance(data, pd.DataFrame):
        raise MethodIncompatibility(
            f"sp.{fn}: data must be a pandas DataFrame or None; got "
            f"{type(data).__name__}.",
            recovery_hint="Close over other objects in logpost.",
        )


def data_parts(data: Optional[pd.DataFrame]) -> Any:
    """``data`` for the digest of a chain, column by column."""
    if data is None:
        return None
    return {
        "columns": [str(c) for c in data.columns],
        "values": [data[c].to_numpy() for c in data.columns],
    }


def laplace(post: UserPosterior, fn: str) -> Tuple[np.ndarray, np.ndarray]:
    """Mode and Laplace covariance in ``u``, with an error that names the
    function the user called."""
    from ._core import find_mode

    def neg(v: np.ndarray) -> float:
        val = post.log_kernel(v)
        return -val if np.isfinite(val) else np.inf

    try:
        return find_mode(neg, post.u0, what="log posterior")
    except MethodIncompatibility as exc:
        raise MethodIncompatibility(
            f"sp.{fn}: the Laplace covariance at the posterior mode is not available "
            f"({exc}).",
            recovery_hint="Pass other starting values, proper priors, or the "
            "argument that replaces it (proposal_cov= or proposal=).",
        ) from exc
