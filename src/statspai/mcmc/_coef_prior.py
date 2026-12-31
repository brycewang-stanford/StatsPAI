"""
The prior of a coefficient vector: normal, scale mixtures, constraints.

* :class:`LinearConstraints` -- linear inequalities on a named vector;
* :class:`CoefPrior` -- a joint normal block, independent normal /
  Student-t / Cauchy / Laplace / flat entries written as scale mixtures of
  normals, and the linear constraints.
"""

from __future__ import annotations

import ast
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy import linalg, special

from .._deferred import stats
from ..core._linalg import matrix_rank as _matrix_rank
from ..exceptions import MethodIncompatibility
from ._core import log_mvnorm, normal_prior
from ._priors import MIXTURE, Prior, _number

_INF = float("inf")

# --------------------------------------------------------------------------
# Linear inequality constraints
# --------------------------------------------------------------------------


class LinearConstraints:
    """``lower < A theta < upper`` on a named vector."""

    def __init__(
        self, A: np.ndarray, lower: np.ndarray, upper: np.ndarray, labels: List[str]
    ) -> None:
        self.A, self.lower, self.upper, self.labels = A, lower, upper, labels

    @classmethod
    def parse(
        cls, spec: Any, names: Sequence[str], function: str = "bayes_regress"
    ) -> Optional["LinearConstraints"]:
        """From ``"x > 0"``, ``["x + z <= 1", "0 < w < 1"]`` or
        ``{"x": (0, None)}``."""
        if spec is None:
            return None
        items: List[Tuple[np.ndarray, float, float, str]] = []
        if isinstance(spec, Mapping):
            for nm, lim in spec.items():
                if nm not in names:
                    raise _unknown(nm, names, function)
                lo, hi = lim
                row = np.zeros(len(names))
                row[list(names).index(nm)] = 1.0
                items.append(
                    (
                        row,
                        -_INF if lo is None else float(lo),
                        _INF if hi is None else float(hi),
                        f"{nm} in ({lo}, {hi})",
                    )
                )
        else:
            texts = [spec] if isinstance(spec, str) else list(spec)
            texts = [t for s in texts for t in str(s).split(",") if t.strip()]
            for text in texts:
                items += _parse_inequality(text, names, function)
        if not items:
            return None
        A = np.vstack([it[0] for it in items])
        lo_a = np.array([it[1] for it in items])
        hi_a = np.array([it[2] for it in items])
        if np.any(np.abs(A).sum(axis=1) == 0):
            raise MethodIncompatibility(
                f"sp.{function}: a constraint has no coefficient in it.",
                recovery_hint="Write 'x > 0' with names of the formula.",
            )
        if np.any(lo_a >= hi_a):
            raise MethodIncompatibility(
                f"sp.{function}: a constraint has an empty interval.",
                recovery_hint="Check that the bounds do not exclude each other.",
            )
        out = cls(A, lo_a, hi_a, [it[3] for it in items])
        out.interior(np.zeros(len(names)), function=function)
        return out

    def holds(self, theta: np.ndarray) -> Any:
        """Whether the constraints hold (vectorised over rows)."""
        v = np.asarray(theta) @ self.A.T
        return np.all((v > self.lower) & (v < self.upper), axis=-1)

    def coordinate_bounds(self) -> Optional[Dict[int, Tuple[float, float]]]:
        """Bounds per coordinate when every constraint is on one
        coefficient, else None."""
        out: Dict[int, Tuple[float, float]] = {}
        for row, lo, hi in zip(self.A, self.lower, self.upper):
            idx = np.flatnonzero(row)
            if idx.size != 1:
                return None
            j, a = int(idx[0]), float(row[idx[0]])
            lo_j, hi_j = (lo / a, hi / a) if a > 0 else (hi / a, lo / a)
            old = out.get(j, (-_INF, _INF))
            out[j] = (max(old[0], lo_j), min(old[1], hi_j))
        return out

    def interior(
        self,
        target: np.ndarray,
        metric: Optional[np.ndarray] = None,
        function: str = "bayes_regress",
    ) -> np.ndarray:
        """A strictly feasible point near ``target``: the midpoint of the
        metric projection and the centre of the feasible set (largest
        inscribed ball, capped at radius one)."""
        from scipy import optimize

        k = self.A.shape[1]
        norms = np.linalg.norm(self.A, axis=1)
        rows, rhs = [], []
        for a, lo, hi, nr in zip(self.A, self.lower, self.upper, norms):
            if np.isfinite(hi):
                rows.append(np.append(a, nr))
                rhs.append(hi)
            if np.isfinite(lo):
                rows.append(np.append(-a, nr))
                rhs.append(-lo)
        cost = np.zeros(k + 1)
        cost[-1] = -1.0
        # stay near the target: minimise |x - target|_1 among the centres
        A_ub = np.zeros((len(rows) + 2 * k, 2 * k + 1))
        A_ub[: len(rows), : k + 1] = np.array(rows)
        b_ub = np.concatenate([np.array(rhs), target, -target])
        A_ub[len(rows) : len(rows) + k, :k] = np.eye(k)
        A_ub[len(rows) : len(rows) + k, k + 1 :] = -np.eye(k)
        A_ub[len(rows) + k :, :k] = -np.eye(k)
        A_ub[len(rows) + k :, k + 1 :] = -np.eye(k)
        size = 1.0 + float(np.abs(target).max(initial=0.0))
        c_all = np.concatenate([cost, np.full(k, 1e-6 / size)])
        bounds = [(None, None)] * k + [(0.0, 1.0)] + [(0.0, None)] * k
        res = optimize.linprog(
            c_all, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs"
        )
        if not res.success or res.x[k] <= 1e-12:
            raise MethodIncompatibility(
                f"sp.{function}: the constraints leave no interior point "
                f"({'; '.join(self.labels)}).",
                recovery_hint="Write strict inequalities that can hold together; "
                "impose an equality by dropping or combining regressors.",
            )
        center = np.asarray(res.x[:k], dtype=float)
        if bool(self.holds(target)):
            return np.asarray(target, dtype=float).copy()
        # move from the centre towards the target as far as the region allows,
        # then step back halfway
        d = target - center
        Ad, Ac = self.A @ d, self.A @ center
        with np.errstate(divide="ignore", invalid="ignore"):
            t_hi = np.where(Ad > 0, (self.upper - Ac) / Ad, _INF)
            t_lo = np.where(Ad < 0, (self.lower - Ac) / Ad, _INF)
        t = min(1.0, float(np.min(np.minimum(t_hi, t_lo))))
        return np.asarray(center + 0.5 * t * d)


def _unknown(nm: Any, names: Sequence[str], function: str) -> MethodIncompatibility:
    return MethodIncompatibility(
        f"sp.{function}: {nm!r} is not a coefficient of the model; choose from "
        f"{list(names)}.",
        recovery_hint="Use the names of result.params.",
    )


def _parse_inequality(
    text: str, names: Sequence[str], function: str
) -> List[Tuple[np.ndarray, float, float, str]]:
    """``lhs < rhs`` or ``a < expr < b`` as rows ``lo < row theta < hi``."""

    def bad(why: str) -> MethodIncompatibility:
        return MethodIncompatibility(
            f"sp.{function}: cannot read the constraint {text.strip()!r} ({why}).",
            recovery_hint="Write linear inequalities in the coefficient names, "
            "such as 'x > 0' or 'x + 2*z <= 1'.",
        )

    expr, table = text.strip(), {}
    for i, nm in sorted(enumerate(names), key=lambda t: -len(t[1])):
        token = f"_b{i}_"
        pattern = re.escape(nm)
        if re.match(r"\w", nm):
            pattern = r"(?<![\w.])" + pattern
        if re.search(r"\w$", nm):
            pattern = pattern + r"(?![\w.\[(:])"
        expr = re.sub(pattern, token, expr)
        table[token] = i
    try:
        node = ast.parse(expr, mode="eval").body
    except SyntaxError as exc:
        raise bad("not an expression") from exc
    if not isinstance(node, ast.Compare):
        raise bad("no inequality sign")
    k = len(names)

    def lin(nd: ast.AST) -> np.ndarray:  # coefficients, then the constant
        if isinstance(nd, ast.Name):
            if nd.id not in table:
                raise _unknown(nd.id, names, function)
            out = np.zeros(k + 1)
            out[table[nd.id]] = 1.0
            return out
        if isinstance(nd, ast.UnaryOp) and isinstance(nd.op, (ast.USub, ast.UAdd)):
            return -lin(nd.operand) if isinstance(nd.op, ast.USub) else lin(nd.operand)
        if isinstance(nd, ast.BinOp):
            a, b = lin(nd.left), lin(nd.right)
            if isinstance(nd.op, ast.Add):
                return np.asarray(a + b)
            if isinstance(nd.op, ast.Sub):
                return np.asarray(a - b)
            if isinstance(nd.op, ast.Mult):
                if not np.any(a[:k]):
                    return np.asarray(a[k] * b)
                if not np.any(b[:k]):
                    return np.asarray(b[k] * a)
                raise bad("a product of coefficients is not linear")
            if isinstance(nd.op, ast.Div) and not np.any(b[:k]) and b[k] != 0:
                return np.asarray(a / b[k])
            raise bad("not linear")
        try:
            out = np.zeros(k + 1)
            out[k] = _number(nd)
            return out
        except ValueError as exc:
            raise bad("only names, numbers and + - * /") from exc

    parts = [node.left] + list(node.comparators)
    rows = []
    for left, op, right in zip(parts[:-1], node.ops, parts[1:]):
        diff = lin(left) - lin(right)
        if isinstance(op, (ast.Lt, ast.LtE)):
            rows.append((diff[:k], -_INF, -diff[k], text.strip()))
        elif isinstance(op, (ast.Gt, ast.GtE)):
            rows.append((-diff[:k], -_INF, diff[k], text.strip()))
        else:
            raise bad("use <, <=, > or >=")
    return rows


# --------------------------------------------------------------------------
# The prior of a coefficient vector
# --------------------------------------------------------------------------


class CoefPrior:
    """Prior of a coefficient vector as a scale mixture of normals.

    Coefficients without an entry in ``spec`` keep the joint normal prior
    ``N(mean, cov)`` (marginalised over the others). A Student-t entry is
    ``N(loc, scale^2 w)`` with ``w ~ InvGamma(df/2, df/2)``, a Laplace one
    ``N(loc, scale^2 w)`` with ``w ~ Exponential(mean 2)``.
    """

    def __init__(
        self,
        names: Sequence[str],
        mean: Any,
        cov: Any,
        spec: Any = None,
        constraints: Any = None,
        function: str = "bayes_regress",
    ) -> None:
        self.names = [str(n) for n in names]
        self.k = len(self.names)
        self.b0, self.B0, _ = normal_prior(self.k, mean, cov, self.names)
        self.entries: Dict[int, Prior] = {}
        for nm, text in _entries(spec, self.names, function).items():
            pr = Prior.parse(text)
            if pr.family not in MIXTURE:
                raise MethodIncompatibility(
                    f"sp.{function}: the prior of a coefficient must be one of "
                    f"{', '.join(MIXTURE)}; got {pr.label!r} for {nm!r}.",
                    recovery_hint="Restrict the range with constraints=, for "
                    "instance a half-normal as 'normal(0, sd=1)' with 'x > 0'.",
                )
            self.entries[self.names.index(nm)] = pr
        self.block = np.array(
            [j for j in range(self.k) if j not in self.entries], dtype=int
        )
        self.P0 = np.zeros((self.k, self.k))
        self.r0 = np.zeros(self.k)
        if self.block.size:
            ix = np.ix_(self.block, self.block)
            sub = linalg.inv(self.B0[ix])
            sub = 0.5 * (sub + sub.T)
            self.P0[ix] = sub
            self.r0[self.block] = sub @ self.b0[self.block]
        self.free = [j for j, p in self.entries.items() if p.family in ("t", "cauchy")]
        self.lap = [j for j, p in self.entries.items() if p.family == "laplace"]
        idx = [j for j, p in self.entries.items() if p.family != "flat"]
        self.loc = np.zeros(self.k)
        self.scale = np.ones(self.k)
        self.df = np.ones(self.k)
        for j in idx:
            p = self.entries[j].par
            self.loc[j] = p.get("loc", p.get("mean", 0.0))
            self.scale[j] = p.get("scale", p.get("sd", 1.0))
            self.df[j] = p.get("df", 1.0)
        self.scaled = np.array(idx, dtype=int)
        self.con = LinearConstraints.parse(constraints, self.names, function)
        self._log_mass: Optional[float] = None

    # -- description -------------------------------------------------------
    @property
    def proper(self) -> bool:
        """Whether the prior integrates to one."""
        flat = [j for j, p in self.entries.items() if p.family == "flat"]
        if not flat:
            return True
        box = self.con.coordinate_bounds() if self.con is not None else {}
        return box is not None and all(
            np.all(np.isfinite(box.get(j, (-_INF, _INF)))) for j in flat
        )

    @property
    def smooth(self) -> bool:
        return not self.lap and self.con is None

    def describe(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        if self.entries:
            out["coef_prior"] = {
                self.names[j]: p.label for j, p in sorted(self.entries.items())
            }
        if self.con is not None:
            out["constraints"] = list(dict.fromkeys(self.con.labels))
        return out

    # -- densities ---------------------------------------------------------
    def _raw(self, beta: np.ndarray) -> float:
        val = 0.0
        if self.block.size:
            ix = np.ix_(self.block, self.block)
            val += log_mvnorm(beta[self.block], self.b0[self.block], self.B0[ix])
        for j, p in self.entries.items():
            val += float(p.logpdf(beta[j]))
        return val

    def log_density(self, beta: np.ndarray) -> float:
        """Log prior density, including the constraint normaliser."""
        if self.con is not None and not bool(self.con.holds(beta)):
            return -_INF
        return self._raw(beta) - self.log_mass()

    def marginal_logpdf(self, j: int, value: float) -> float:
        """Log density of one coefficient's prior at ``value``."""
        if self.con is not None:
            box = self.con.coordinate_bounds()
            indep = self.block.size <= 1 or not np.any(
                self.B0[np.ix_(self.block, self.block)]
                - np.diag(np.diag(self.B0)[self.block])
            )
            if box is None or not indep:
                raise MethodIncompatibility(
                    "The marginal prior density under joint constraints has no "
                    "closed form.",
                    recovery_hint="Compare the marginal likelihoods of the two models.",
                )
            lo, hi = box.get(j, (-_INF, _INF))
        else:
            lo, hi = -_INF, _INF
        pr = self.entries.get(j) or Prior(
            "normal", {"mean": self.b0[j], "sd": float(np.sqrt(self.B0[j, j]))}
        )
        return float(pr.truncated(lo, hi).logpdf(value))

    def log_mass(self) -> float:
        """Log prior probability of the constraint region.

        Exact for bounds on independent coefficients and for linear
        constraints on normal priors (the latter by scipy's multivariate
        normal integral); a fixed-seed simulation of 2^18 points otherwise.
        """
        if self.con is None:
            return 0.0
        if self._log_mass is not None:
            return self._log_mass
        flat = [j for j, p in self.entries.items() if p.family == "flat"]
        box = self.con.coordinate_bounds()
        ix = np.ix_(self.block, self.block)
        diag_block = not np.any(self.B0[ix] - np.diag(np.diag(self.B0[ix])))
        if box is not None and (diag_block or not set(box) & set(self.block)):
            total = 0.0
            for j, (lo, hi) in box.items():
                pr = self.entries.get(j) or Prior(
                    "normal", {"mean": self.b0[j], "sd": float(np.sqrt(self.B0[j, j]))}
                )
                total += pr.truncated(lo, hi).log_mass
            self._log_mass = float(total)
            return self._log_mass
        if flat:
            # a flat coefficient: the constant is arbitrary
            self._log_mass = 0.0
            return 0.0
        involved = np.flatnonzero(np.abs(self.con.A).sum(axis=0))
        gaussian = all(
            j not in self.entries or self.entries[j].family == "normal"
            for j in involved
        )
        if gaussian:
            mu, V = self.b0.copy(), self.B0.copy()
            for j, p in self.entries.items():
                V[j, :] = V[:, j] = 0.0
                V[j, j], mu[j] = self.scale[j] ** 2, self.loc[j]
            A = self.con.A
            m = A @ mu
            C = A @ V @ A.T
            lo, hi = self.con.lower, self.con.upper  # type: ignore[assignment]
            if _matrix_rank(C) == A.shape[0]:
                val = stats.multivariate_normal.cdf(
                    hi,
                    mean=m,
                    cov=C,
                    lower_limit=lo,
                    abseps=1e-9,
                    releps=1e-9,
                    maxpts=1_000_000,
                )
                self._log_mass = float(np.log(val))
                return self._log_mass
        rng = np.random.default_rng(20261214)
        sims = self.rvs(rng, 2**18)
        share = float(np.mean(self.con.holds(sims)))
        if not share > 0:
            raise MethodIncompatibility(
                "The prior gives the constraint region no mass.",
                recovery_hint="Centre the prior inside the region.",
            )
        self._log_mass = float(np.log(share))
        return self._log_mass

    def rvs(self, rng: np.random.Generator, size: int) -> np.ndarray:
        """Draws from the prior, ignoring the constraints."""
        out = np.empty((size, self.k))
        if self.block.size:
            ix = np.ix_(self.block, self.block)
            chol = linalg.cholesky(self.B0[ix], lower=True)
            z = rng.standard_normal((size, self.block.size))
            out[:, self.block] = self.b0[self.block] + z @ chol.T
        for j, p in self.entries.items():
            out[:, j] = p.rvs(rng, size)
        return out

    # -- Gibbs pieces ------------------------------------------------------
    def draw_mix(self, rng: np.random.Generator, beta: np.ndarray) -> np.ndarray:
        """Mixing variances ``w`` given the coefficients."""
        w = np.ones(self.k)
        if self.free:
            j = np.array(self.free)
            z2 = ((beta[j] - self.loc[j]) / self.scale[j]) ** 2
            v = self.df[j]
            w[j] = 0.5 * (v + z2) / rng.gamma(0.5 * (v + 1.0))
        if self.lap:
            j = np.array(self.lap)
            z = np.maximum(np.abs(beta[j] - self.loc[j]) / self.scale[j], 1e-10)
            # 1 / w | z is inverse Gaussian(1 / |z|, 1)
            w[j] = 1.0 / np.maximum(rng.wald(1.0 / z, 1.0), 1e-300)
        return w

    def normal_form(self, w: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Prior precision and precision times mean, given ``w``."""
        if not self.scaled.size:
            return self.P0, self.r0
        P, r = self.P0.copy(), self.r0.copy()
        j = self.scaled
        prec = 1.0 / (self.scale[j] ** 2 * w[j])
        P[j, j] = prec
        r[j] = prec * self.loc[j]
        return P, r

    def surrogate(self) -> Tuple[np.ndarray, np.ndarray]:
        """Precision and precision times mean of a normal prior of similar
        width, for proposals and starting values."""
        w = np.ones(self.k)
        for j in self.lap:
            w[j] = 2.0
        return self.normal_form(w)

    def draw_beta(
        self,
        rng: np.random.Generator,
        prec: np.ndarray,
        rhs: np.ndarray,
        current: np.ndarray,
        tries: int = 8,
    ) -> np.ndarray:
        """Draw from ``N(prec^-1 rhs, prec^-1)`` inside the constraints.

        Up to ``tries`` exact rejection draws, then one Gibbs sweep over
        the coordinates of the standardised vector from the current value
        (Geweke 1991). Whether the rejection step succeeds does not depend
        on the current value, so the mixture keeps the target invariant.
        """
        chol = linalg.cholesky(prec, lower=True, check_finite=False)
        mean = linalg.cho_solve((chol, True), rhs, check_finite=False)
        if self.con is None:
            z = rng.standard_normal(rhs.shape[0])
            return np.asarray(
                mean + linalg.solve_triangular(chol.T, z, check_finite=False)
            )
        zs = rng.standard_normal((tries, rhs.shape[0]))
        cand = mean + linalg.solve_triangular(chol.T, zs.T, check_finite=False).T
        ok = np.flatnonzero(self.con.holds(cand))
        if ok.size:
            return np.asarray(cand[ok[0]])
        z = chol.T @ (current - mean)
        # A L^-T
        D = linalg.solve_triangular(chol, self.con.A.T, lower=True).T
        lo, hi = self.con.lower - self.con.A @ mean, self.con.upper - self.con.A @ mean
        v = D @ z
        u = rng.random(z.size)
        for j in range(z.size):
            d = D[:, j]
            rest = v - d * z[j]
            use = np.abs(d) > 1e-14 * np.abs(D).max()
            if use.any():
                a = (lo[use] - rest[use]) / d[use]
                b = (hi[use] - rest[use]) / d[use]
                left = float(np.max(np.minimum(a, b)))
                right = float(np.min(np.maximum(a, b)))
            else:
                left, right = -_INF, _INF
            new = _truncnorm_std(u[j], left, right)
            v = rest + d * new
            z[j] = new
        out = mean + linalg.solve_triangular(chol.T, z, check_finite=False)
        # rounding can land a hair outside the region: keep the old value
        return np.asarray(out if bool(self.con.holds(out)) else current)


def _truncnorm_std(u: float, lo: float, hi: float) -> float:
    """Inverse-cdf draw from N(0, 1) on (lo, hi), stable in both tails."""
    if not lo < hi:
        return float(0.5 * (lo + hi))
    flip = lo > 0
    a, b = (-hi, -lo) if flip else (lo, hi)
    la, lb = special.log_ndtr(a), special.log_ndtr(b)
    width = lb + np.log1p(-np.exp(min(la - lb, 0.0))) if np.isfinite(la) else lb
    with np.errstate(divide="ignore"):
        z = float(special.ndtri_exp(np.logaddexp(la, np.log(u) + width)))
    z = min(max(z, a), b)
    return -z if flip else z


def _entries(spec: Any, names: Sequence[str], function: str) -> Dict[str, Any]:
    if spec is None:
        return {}
    if not isinstance(spec, Mapping):
        return {nm: spec for nm in names}
    out: Dict[str, Any] = {}
    rest = spec.get("*")
    for nm, val in spec.items():
        if nm == "*":
            continue
        if nm not in names:
            raise _unknown(nm, names, function)
        out[str(nm)] = val
    if rest is not None:
        for nm in names:
            out.setdefault(nm, rest)
    return out
