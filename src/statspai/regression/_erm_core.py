"""Likelihood of the extended regression models (Stata's ERM commands).

Every equation has a latent (or observed) linear form ``y*_e = x_e'b_e +
eps_e`` and the errors of all equations are jointly normal. An equation is

* ``linear``: ``y*`` is observed;
* ``probit``: the sign of ``y*`` is observed, error variance one;
* ``oprobit``: the cell between cutpoints that holds ``y*`` is observed,
  error variance one;
* ``interval``: ``y*`` is known to lie in ``[lo, hi]`` (a point when the two
  are equal).

Endogenous covariates, sample selection and an endogenous treatment are each
one more equation; the outcome equation is missing for the rows that were
not selected. With ``C`` the equations of a row whose error is observed and
``D`` the others, its log likelihood is

    log phi(e_C; Sigma_CC) + log Pr(eps_D in box | e_C),

a normal density times a normal rectangle probability of dimension ``|D|``
(at most four, :mod:`._mvn_cdf`). Variances and correlations may differ by
treatment level (potential-outcome errors).

Derivatives. The row likelihood depends on the parameters through one linear
index per equation and a short vector of ancillary parameters (cutpoints,
log standard deviations, inverse hyperbolic tangents of the correlations).
First derivatives in these are complex-step, exact to rounding; second
derivatives are central differences of the first. The chain rule through the
designs gives scores and Hessian.
"""

from __future__ import annotations

import copy
import itertools
from dataclasses import dataclass, field, replace
from typing import Any, List, Optional, Sequence, Tuple, Union

import numpy as np

from ..core._linalg import lstsq as _lstsq
from ..core._projection import recentre
from ..exceptions import ConvergenceFailure, NumericalInstability
from ._complex_special import norm_cdf
from ._ml_engine import NewtonFit, _ascent_step
from ._mvn_cdf import INF, mvn_cdf, mvn_logcdf

_LOG_2PI = float(np.log(2.0 * np.pi))
_H = 1e-30


@dataclass
class Equation:
    """One equation of the system; arrays have one row per observation."""

    name: str
    kind: str
    X: np.ndarray
    terms: List[str]
    y: np.ndarray  # value (linear), 0/1 (probit), category 0..J-1 (oprobit)
    active: np.ndarray
    levels: List[Any] = field(default_factory=list)
    hi: Optional[np.ndarray] = None  # upper end of an interval outcome (y = lower)
    cut_group: Optional[np.ndarray] = None  # which set of cutpoints a row uses

    @property
    def n_cuts(self) -> int:
        return len(self.levels) - 1 if self.kind == "oprobit" else 0


@dataclass
class _Group:
    rows: np.ndarray
    lev: int  # error-covariance regime
    C: List[int]
    D: List[int]
    codes: Tuple[str, ...]  # 'u' upper bound only, 'l' lower only, 'b' both


class ERMModel:
    """Parameter layout and likelihood of one system.

    ``regime`` gives each row's error-covariance regime (the treatment
    level); ``var_by`` / ``corr_by`` say whether the variance of the main
    equation and its correlations differ across regimes.
    """

    def __init__(
        self,
        eqs: Sequence[Equation],
        w: np.ndarray,
        regime: Optional[np.ndarray] = None,
        var_by: bool = False,
        corr_by: bool = False,
        treatment: Tuple[Optional[str], List[Any]] = (None, []),
    ) -> None:
        #: name and levels of the treatment, for labelling
        self.treatment = treatment
        self.eqs = list(eqs)
        self.E = len(self.eqs)
        self.n = self.eqs[0].X.shape[0]
        self.w = np.asarray(w, dtype=float)
        self.regime = (
            np.zeros(self.n, dtype=int) if regime is None else regime.astype(int)
        )
        self.n_reg = int(self.regime.max()) + 1 if (var_by or corr_by) else 1
        if not (var_by or corr_by):
            self.regime = np.zeros(self.n, dtype=int)
        self.var_by, self.corr_by = var_by, corr_by
        self._layout()
        self._make_groups()

    # -- layout ---------------------------------------------------------
    def _layout(self) -> None:
        self.beta: List[slice] = []
        pos = 0
        for e in self.eqs:
            self.beta.append(slice(pos, pos + e.X.shape[1]))
            pos += e.X.shape[1]
        self.n_beta = pos
        #: ancillary parameters: ("cut", eq, group, j), ("lnsig", eq, regime),
        #: ("atrho", i, j, regime)
        self.anc: List[Tuple[Any, ...]] = []
        for k, e in enumerate(self.eqs):
            if e.kind == "oprobit":
                groups = 1 if e.cut_group is None else int(e.cut_group.max()) + 1
                self.anc += [
                    ("cut", k, g, j) for g in range(groups) for j in range(e.n_cuts)
                ]
        for k, e in enumerate(self.eqs):
            if e.kind in ("linear", "interval"):
                regs = self.n_reg if (self.var_by and k == 0) else 1
                self.anc += [("lnsig", k, r) for r in range(regs)]
        for i, j in itertools.combinations(range(self.E), 2):
            regs = self.n_reg if (self.corr_by and i == 0) else 1
            self.anc += [("atrho", i, j, r) for r in range(regs)]
        self.A = len(self.anc)
        self.size = self.n_beta + self.A
        self._where = {a: i for i, a in enumerate(self.anc)}

    def _make_groups(self) -> None:
        kinds = np.full((self.n, self.E), "-", dtype="<U1")
        for k, e in enumerate(self.eqs):
            on = e.active
            if e.kind == "linear":
                kinds[on, k] = "c"
            elif e.kind == "probit":
                kinds[on & (e.y == 1), k] = "l"
                kinds[on & (e.y == 0), k] = "u"
            elif e.kind == "oprobit":
                kinds[on, k] = "b"
                kinds[on & (e.y == 0), k] = "u"
                kinds[on & (e.y == e.n_cuts), k] = "l"
            else:
                assert e.hi is not None
                lo, hi = e.y, e.hi
                kinds[on, k] = "b"
                kinds[on & ~np.isfinite(lo), k] = "u"
                kinds[on & ~np.isfinite(hi), k] = "l"
                kinds[on & (lo == hi), k] = "c"
        keys = np.array(
            [f"{r}|" + "".join(row) for r, row in zip(self.regime, kinds)], dtype=object
        )
        self.groups: List[_Group] = []
        for key in sorted(set(keys)):
            lev, code = key.split("|")
            self.groups.append(
                _Group(
                    rows=np.flatnonzero(keys == key),
                    lev=int(lev),
                    C=[k for k, c in enumerate(code) if c == "c"],
                    D=[k for k, c in enumerate(code) if c in "ulb"],
                    codes=tuple(c for c in code if c in "ulb"),
                )
            )

    # -- covariance -----------------------------------------------------
    def sigma(self, anc: np.ndarray, lev: int) -> np.ndarray:
        """Error covariance matrix of regime ``lev``."""
        sd = np.ones(self.E, dtype=anc.dtype)
        for k, e in enumerate(self.eqs):
            if e.kind in ("linear", "interval"):
                r = lev if (self.var_by and k == 0) else 0
                sd[k] = np.exp(anc[self._where[("lnsig", k, r)]])
        R = np.eye(self.E, dtype=anc.dtype)
        for i, j in itertools.combinations(range(self.E), 2):
            r = lev if (self.corr_by and i == 0) else 0
            R[i, j] = R[j, i] = np.tanh(anc[self._where[("atrho", i, j, r)]])
        return np.asarray(R * np.outer(sd, sd))

    def bounds(self, k: int, rows: np.ndarray, anc: np.ndarray) -> Tuple[Any, Any]:
        """Lower and upper limit of ``y*`` of equation ``k`` (junk where the
        group's code says that the limit is infinite)."""
        e = self.eqs[k]
        if e.kind == "probit":
            zero = np.zeros(rows.size)
            return zero, zero
        if e.kind == "interval":
            assert e.hi is not None
            return e.y[rows], e.hi[rows]
        g = np.zeros(rows.size, dtype=int) if e.cut_group is None else e.cut_group[rows]
        first = self._where[("cut", k, 0, 0)]
        cuts = anc[first : first + (int(g.max()) + 1) * e.n_cuts]
        j = e.y[rows].astype(int)
        lo = cuts[g * e.n_cuts + np.maximum(j - 1, 0)]
        hi = cuts[g * e.n_cuts + np.minimum(j, e.n_cuts - 1)]
        return lo, hi

    # -- row likelihood --------------------------------------------------
    def row_loglik(self, eta: np.ndarray, anc: np.ndarray) -> np.ndarray:
        """Log likelihood of each row at the index values ``eta`` (``n x E``)
        and ancillary vector; ``nan`` at an inadmissible point."""
        dtype = np.result_type(eta.dtype, anc.dtype)
        out = np.zeros(self.n, dtype=dtype)
        for g in self.groups:
            S = self.sigma(anc, g.lev)
            on = g.C + g.D
            if not on:
                continue
            if np.linalg.eigvalsh(np.real(S[np.ix_(on, on)])).min() <= 0:
                out[g.rows] = np.nan
                continue
            out[g.rows] = self._group_loglik(g, S, eta[g.rows], anc)
        return out

    def _group_loglik(
        self, g: _Group, S: np.ndarray, eta: np.ndarray, anc: np.ndarray
    ) -> np.ndarray:
        C, D = g.C, g.D
        ll = np.zeros(g.rows.size, dtype=np.result_type(eta.dtype, S.dtype))
        shift: Any = 0.0
        V = S[np.ix_(D, D)]
        if C:
            r = np.column_stack([self.eqs[k].y[g.rows] - eta[:, k] for k in C])
            Scc = S[np.ix_(C, C)]
            sol = np.linalg.solve(Scc, r.T).T
            ll = (
                ll
                - 0.5 * len(C) * _LOG_2PI
                - 0.5 * np.log(np.linalg.det(Scc))
                - 0.5 * np.sum(r * sol, axis=1)
            )
            if D:
                B = np.linalg.solve(Scc, S[np.ix_(C, D)])
                shift = r @ B
                V = V - S[np.ix_(D, C)] @ B
        if not D:
            return ll
        sd = np.sqrt(np.diag(V))
        R = V / np.outer(sd, sd)
        upper, lower = [], []
        for pos, k in enumerate(D):
            lo, hi = self.bounds(k, g.rows, anc)
            m = eta[:, k] + (shift[:, pos] if C else 0.0)
            upper.append((hi - m) / sd[pos])
            lower.append((lo - m) / sd[pos])
        return np.asarray(ll + _log_rectangle(lower, upper, g.codes, R))

    # -- totals ----------------------------------------------------------
    def index(self, theta: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        eta = np.column_stack([e.X @ theta[s] for e, s in zip(self.eqs, self.beta)])
        return eta, theta[self.n_beta :]

    def loglik(self, theta: np.ndarray) -> float:
        with np.errstate(all="ignore"):
            v = float(np.sum(self.w * self.row_loglik(*self.index(theta))))
        return v if np.isfinite(v) else -np.inf

    def _gradient(self, eta: np.ndarray, anc: np.ndarray) -> np.ndarray:
        """``n x (E + A)``: derivatives in the indices and ancillaries."""
        G = np.zeros((self.n, self.E + self.A))
        ec = eta.astype(complex)
        for k in range(self.E):
            ec[:, k] += 1j * _H
            G[:, k] = np.imag(self.row_loglik(ec, anc)) / _H
            ec[:, k] -= 1j * _H
            ec[:, k] = eta[:, k]
        for a in range(self.A):
            ac = anc.astype(complex)
            ac[a] += 1j * _H
            G[:, self.E + a] = np.imag(self.row_loglik(eta, ac)) / _H
        return G

    def _curvature(
        self, eta: np.ndarray, anc: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Gradient and ``n x K x K`` second derivatives, by central
        differences of the exact gradient (relative error of order 1e-8)."""
        K = self.E + self.A
        G = self._gradient(eta, anc)
        H = np.zeros((self.n, K, K))
        scale = np.ones(self.E)
        S = self.sigma(anc, 0)
        for k, e in enumerate(self.eqs):
            if e.kind in ("linear", "interval"):
                scale[k] = float(np.sqrt(S[k, k]))
        for j in range(K):
            d = 1e-4 * (scale[j] if j < self.E else 1.0)
            for sign in (1.0, -1.0):
                if j < self.E:
                    e2 = eta.copy()
                    e2[:, j] += sign * d
                    g2 = self._gradient(e2, anc)
                else:
                    a2 = anc.copy()
                    a2[j - self.E] += sign * d
                    g2 = self._gradient(eta, a2)
                H[:, :, j] += sign * 0.5 * g2 / d
        return G, 0.5 * (H + H.transpose(0, 2, 1))

    def scores(self, theta: np.ndarray) -> np.ndarray:
        """``n x size`` per-row (unweighted) scores."""
        with np.errstate(all="ignore"):
            G = self._gradient(*self.index(theta))
        return self._chain(G)

    def _chain(self, G: np.ndarray) -> np.ndarray:
        cols = [G[:, [k]] * e.X for k, e in enumerate(self.eqs)]
        return np.hstack(cols + [G[:, self.E :]])

    def derivatives(self, theta: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Per-row scores and the Hessian of the weighted log likelihood."""
        eta, anc = self.index(theta)
        with np.errstate(all="ignore"):
            G, C = self._curvature(eta, anc)
        C = C * self.w[:, None, None]
        H = np.zeros((self.size, self.size))
        E, nb = self.E, self.n_beta
        for i in range(E):
            Xi = self.eqs[i].X
            for j in range(i, E):
                B = (Xi.T * C[:, i, j]) @ self.eqs[j].X
                H[self.beta[i], self.beta[j]] = B
                H[self.beta[j], self.beta[i]] = B.T
            B = Xi.T @ C[:, i, E:]
            H[self.beta[i], nb:] = B
            H[nb:, self.beta[i]] = B.T
        H[nb:, nb:] = C[:, E:, E:].sum(axis=0)
        return self._chain(G), H


def _log_rectangle(
    lower: List[np.ndarray],
    upper: List[np.ndarray],
    codes: Tuple[str, ...],
    R: np.ndarray,
) -> np.ndarray:
    """``log Pr`` of a normal rectangle: ``'u'`` coordinates have only an
    upper limit, ``'l'`` only a lower one (flipped in sign), ``'b'`` both."""
    flip = np.array([-1.0 if c == "l" else 1.0 for c in codes])
    Rf = R * np.outer(flip, flip)
    base = [-lo if c == "l" else up for c, lo, up in zip(codes, lower, upper)]
    both = [i for i, c in enumerate(codes) if c == "b"]
    if not both:
        return mvn_logcdf(_limit(base), Rf)
    if len(codes) == 1:
        lo, up = lower[0], upper[0]
        # the difference of the two tails that does not cancel
        tail = np.real(lo) > 0
        P: Union[np.ndarray, float] = np.where(
            tail, norm_cdf(-lo) - norm_cdf(-up), norm_cdf(up) - norm_cdf(lo)
        )
    else:
        P = 0.0
        for pick in itertools.product((0, 1), repeat=len(both)):
            a = list(base)
            for take_lower, i in zip(pick, both):
                if take_lower:
                    a[i] = lower[i]
            P = P + (-1.0) ** sum(pick) * mvn_cdf(_limit(a), Rf)
    with np.errstate(all="ignore"):
        return np.asarray(np.log(np.where(np.real(P) > 0, P, np.nan)))


def _limit(a: List[np.ndarray]) -> np.ndarray:
    m = np.column_stack(a)
    # beyond +-38 the normal distribution function is 1 or 0 in double
    # precision; the cap keeps the quadrature free of overflow
    if len(a) > 1:
        re = np.clip(np.real(m), -INF, INF)
        m = re + 1j * np.imag(m) if np.iscomplexobj(m) else re
    return np.asarray(m)


def maximise(
    model: ERMModel,
    theta0: np.ndarray,
    *,
    maxiter: int,
    tol: float,
    who: str,
    free: Optional[np.ndarray] = None,
) -> NewtonFit:
    """Newton-Raphson with step halving; ``free`` masks the parameters that
    move. Stops on Stata's ``g'(-H)^{-1}g < tol``, then polishes."""
    theta = np.asarray(theta0, dtype=float).copy()
    free = np.ones(model.size, dtype=bool) if free is None else free
    ll = model.loglik(theta)
    if not np.isfinite(ll):
        raise NumericalInstability(
            f"{who}: the log likelihood is not finite at the starting values.",
            recovery_hint="Rescale the covariates, or simplify the model.",
        )
    converged, polish, it = False, 0, 0
    S, H = model.derivatives(theta)
    for it in range(1, maxiter + 1):
        g = (model.w @ S)[free]
        step, concave = _ascent_step(H[np.ix_(free, free)], g)
        crit = float(g @ step)
        if concave and crit < tol:
            converged = True
            if crit < 1e-20 or polish >= 2:
                break
            polish += 1
        # a step of more than one unit in an inverse hyperbolic tangent or
        # log standard deviation is a sign of a poor quadratic model
        full = np.zeros(model.size)
        full[free] = step
        big = float(np.max(np.abs(full[model.n_beta :]), initial=0.0))
        t = min(1.0, 1.5 / big) if big > 1.5 else 1.0
        moved = False
        for _ in range(40):
            cand = theta + t * full
            ll_c = model.loglik(cand)
            if np.isfinite(ll_c) and ll_c >= ll - 1e-12 * max(1.0, abs(ll)):
                moved = True
                break
            t *= 0.5
        if not moved:
            break
        theta, ll = cand, ll_c
        S, H = model.derivatives(theta)
    if not converged:
        raise ConvergenceFailure(
            f"{who}: Newton-Raphson stopped after {it} iterations without "
            f"meeting the convergence criterion (g'(-H)^-1 g = {crit:.3g}).",
            recovery_hint="The correlations may be weakly identified: check the "
            "excluded instruments, or drop an equation.",
            diagnostics={
                "loglik": ll,
                "atanh_rho": [
                    float(theta[model.n_beta + i])
                    for i, a in enumerate(model.anc)
                    if a[0] == "atrho"
                ],
            },
        )
    return NewtonFit(theta, ll, S, H, it, converged)


def recentred(model: ERMModel) -> Tuple[ERMModel, Optional[np.ndarray]]:
    """The model with regressors far from zero measured from their mean.

    A regressor whose mean is a thousand standard deviations is nearly a
    multiple of the constant (or shifts all cutpoints together) and the
    iteration stalls. Returns the model to maximise and the matrix that takes
    its parameters to those of ``model``; ``None`` when nothing is far.
    """
    back = np.eye(model.size)
    eqs = []
    for k, e in enumerate(model.eqs):
        at = model.beta[k]
        if e.kind != "oprobit":
            X, shift = recentre(e.X, far=10.0)
            if shift is not None:
                back[at, at] = shift
        else:
            X, shift = e.X, None
            if e.cut_group is None and X.shape[1]:
                # the cutpoints stand in for the constant, with the other sign
                Z, shift = recentre(np.column_stack([np.ones(len(X)), X]), far=10.0)
                if shift is not None:
                    X = Z[:, 1:]
                    first = model.n_beta + model._where[("cut", k, 0, 0)]
                    back[first : first + e.n_cuts, at] = -shift[0, 1:]
        eqs.append(e if shift is None else replace(e, X=X))
    if all(new is old for new, old in zip(eqs, model.eqs)):
        return model, None
    inner = copy.copy(model)
    inner.eqs = eqs
    return inner, back


def start_values(model: ERMModel, who: str) -> np.ndarray:
    """Equation-by-equation estimates: least squares for the linear
    equations, then Newton on the likelihood with all correlations at zero."""
    theta = np.zeros(model.size)
    for k, e in enumerate(model.eqs):
        on = e.active
        if e.kind in ("linear", "interval"):
            y = e.y[on].copy()
            if e.kind == "interval":
                assert e.hi is not None
                hi = e.hi[on]
                y = np.where(np.isfinite(y), y, hi)
                hi = np.where(np.isfinite(hi), hi, y)
                y = 0.5 * (y + hi)
            X = e.X[on]
            sw = np.sqrt(model.w[on])
            b = _lstsq(X * sw[:, None], y * sw, rcond=None)[0]
            theta[model.beta[k]] = b
            s = float(np.sqrt(np.average((y - X @ b) ** 2, weights=model.w[on])))
            for a, i in model._where.items():
                if a[0] == "lnsig" and a[1] == k:
                    theta[model.n_beta + i] = np.log(max(s, 1e-8))
        elif e.kind == "oprobit":
            from scipy import special

            cum = np.cumsum(np.bincount(e.y[on].astype(int), minlength=e.n_cuts + 1))
            cuts = special.ndtri(cum[:-1] / cum[-1])
            for a, i in model._where.items():
                if a[0] == "cut" and a[1] == k:
                    theta[model.n_beta + i] = cuts[a[3]]
    free = np.ones(model.size, dtype=bool)
    for a, i in model._where.items():
        if a[0] == "atrho":
            free[model.n_beta + i] = False
    if model.E == 1 or any(e.kind != "linear" for e in model.eqs):
        return maximise(model, theta, maxiter=100, tol=1e-6, who=who, free=free).theta
    return theta
