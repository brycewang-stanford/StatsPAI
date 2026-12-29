"""Random-effects components: unbalanced two-way, iterated, and ML.

Three things :mod:`._re_variants` does not do by itself.

**Unbalanced two-way components** (R ``plm(model='random',
effect='twoways')``). ``e`` are residuals ``e = y - X A'y`` and the three
quadratic forms are ``e'Qe`` (``Q`` the projection off the unit *and* the
period indicators, [@wansbeek1989estimation]), ``e'P_u e`` and ``e'P_t e``
(unit and period means). Their expectations are linear in
``(s2_e, s2_u, s2_l)`` with coefficients that are traces, and the three
equations are solved: the quadratic unbiased estimators (QUE) compared in
[@baltagi2002comparative]. ``walhus`` takes ``e`` from pooled OLS,
``amemiya`` from the two-way within slopes with the overall intercept, and
``swar`` takes the three sums of squares of the two-way within, the
between-units and the between-periods regressions. ``nerlove`` is the
variance of the estimated effects, weighted by their number of rows.

**Iteration**. From the GLS fit, the residuals ``e = y - X b_GLS`` give new
components, these a new GLS fit, until the components stop moving.
``walhus`` and ``amemiya`` differ only in the residuals they start from, so
they share the fixed point. On a balanced panel the divisors are those of
the method: for the one-way model the fixed point of ``walhus`` /
``amemiya`` is the maximum likelihood estimator [@breusch1987maximum], and
``swar``, whose divisors remove the degrees of freedom of the estimated
coefficients (the exact traces of the GLS residual operator), converges to
the restricted ML estimator. On an unbalanced panel the exact traces are
used for all three.

**imle**: the maximum of the Gaussian likelihood itself, one-way or
two-way, balanced or not.
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, Tuple

import numpy as np

from ..core._linalg import lstsq as _lstsq
from ..core._linalg import pinv as _pinv
from ..exceptions import ConvergenceWarning, DataInsufficient
from ._ec_operator import ErrorComponents, TwoWayWithin, group_sum

__all__ = [
    "twoway_unbalanced_components",
    "iterated_components",
    "ml_components",
]


class _Forms:
    """The quadratic forms ``e'Qe, e'P_u e[, e'P_t e]`` and their traces."""

    def __init__(self, parts: Dict[str, Any], twoways: bool) -> None:
        self.unit, self.period = parts["unit"], parts["period"]
        self.N, self.T = parts["N"], parts["T"]
        self.Xc = parts["Xc"]
        self.y = parts["y"]
        self.n = len(self.y)
        self.twoways = twoways
        self.Ti = np.bincount(self.unit, minlength=self.N).astype(float)
        self.Nt = np.bincount(self.period, minlength=self.T).astype(float)
        counts = np.zeros((self.N, self.T))
        np.add.at(counts, (self.unit, self.period), 1.0)
        self.counts = counts
        # tr(P_t ZZ') and tr(P_u DD')
        self.cells_u = float(np.sum(counts**2 / self.Nt))
        self.cells_t = float(np.sum(counts**2 / self.Ti[:, None]))
        if twoways:
            self.within: Any = TwoWayWithin(self.unit, self.period)
            self.df_q = self.n - self.within.rank
        else:
            self.within = lambda M: M - self.p_unit(M)
            self.df_q = self.n - self.N

    def p_unit(self, M: np.ndarray) -> np.ndarray:
        d = self.Ti if M.ndim == 1 else self.Ti[:, None]
        return np.asarray((group_sum(M, self.unit, self.N) / d)[self.unit], dtype=float)

    def p_time(self, M: np.ndarray) -> np.ndarray:
        d = self.Nt if M.ndim == 1 else self.Nt[:, None]
        return np.asarray(
            (group_sum(M, self.period, self.T) / d)[self.period], dtype=float
        )

    def s_unit(self, M: np.ndarray) -> np.ndarray:
        """``Z Z' M``."""
        return np.asarray(group_sum(M, self.unit, self.N)[self.unit], dtype=float)

    def s_time(self, M: np.ndarray) -> np.ndarray:
        return np.asarray(group_sum(M, self.period, self.T)[self.period], dtype=float)

    def system(self, A: np.ndarray) -> np.ndarray:
        """``tr(M' F M S)`` for the residual maker ``M = I - X A'``, one row
        per form ``F`` and one column per variance component."""
        X = self.Xc
        sums = [lambda M: M, self.s_unit]
        forms = [self.within, self.p_unit]
        # tr(F S)
        cells_u, cells_t = self.cells_u, self.cells_t
        base = [
            [float(self.df_q), 0.0, 0.0],
            [float(self.N), float(self.n), cells_t],
            [float(self.T), cells_u, float(self.n)],
        ]
        if self.twoways:
            sums.append(self.s_time)
            forms.append(self.p_time)
        SA = [S(A) for S in sums]
        out = np.zeros((len(forms), len(sums)))
        for i, F in enumerate(forms):
            FX = F(X)
            XFX = X.T @ FX
            for j in range(len(sums)):
                out[i, j] = (
                    base[i][j]
                    - 2.0 * float(np.sum(FX * SA[j]))
                    + float(np.sum(XFX * (A.T @ SA[j])))
                )
        return out

    def values(self, e: np.ndarray) -> np.ndarray:
        forms = [self.within, self.p_unit] + ([self.p_time] if self.twoways else [])
        return np.array([float(e @ F(e)) for F in forms])

    def que(self, A: np.ndarray) -> np.ndarray:
        e = self.y - self.Xc @ (A.T @ self.y)
        return np.linalg.solve(self.system(A), self.values(e))


def _within_fit(parts: Dict[str, Any], forms: _Forms) -> Dict[str, Any]:
    from ._re_variants import _rank

    Xs, y = parts["Xs"], parts["y"]
    Xw, yw = forms.within(Xs), forms.within(y)
    k = _rank(Xw, Xs)
    df = forms.df_q - k
    if df <= 0:
        raise DataInsufficient(
            "sp.panel(method='re'): the within regression has no residual "
            f"degrees of freedom ({forms.n} rows, {k} slopes).",
            recovery_hint="Use more periods per unit.",
            diagnostics={"n": forms.n, "k": k, "df": int(df)},
        )
    pinv = _pinv(Xw) if Xs.shape[1] else np.zeros((0, forms.n))
    b = pinv @ yw
    e = yw - Xw @ b
    # A with e = y - Xc A'y: within slopes, overall intercept
    As = pinv.T
    a0 = np.full(forms.n, 1.0 / forms.n) - As @ Xs.mean(axis=0)
    return {
        "b": b,
        "k": k,
        "ssr": float(e @ e),
        "df": int(df),
        "A": np.column_stack([a0, As]),
    }


def twoway_unbalanced_components(
    parts: Dict[str, Any], random_method: str
) -> Tuple[float, float, float]:
    """``(s2_e, s2_u, s2_l)`` of the two-way model on an unbalanced panel."""
    from ._re_variants import _rank

    forms = _Forms(parts, True)
    Xc, y = parts["Xc"], parts["y"]
    if random_method == "walhus":
        out = forms.que(Xc @ _pinv(Xc.T @ Xc))
        return float(out[0]), float(out[1]), float(out[2])
    w = _within_fit(parts, forms)
    if random_method == "amemiya":
        out = forms.que(w["A"])
        return float(out[0]), float(out[1]), float(out[2])
    if random_method == "nerlove":
        first, second = forms.within.effects(y - parts["Xs"] @ w["b"])
        alpha, lam = (first, second) if forms.T <= forms.N else (second, first)
        parts_out = [w["ssr"] / forms.n]
        for v, size in ((alpha, forms.Ti), (lam, forms.Nt)):
            m = len(v)
            centre = float(size @ v) / forms.n
            spread = float(size @ (v - centre) ** 2)
            parts_out.append(spread / forms.n * m / (m - 1))
        return parts_out[0], parts_out[1], parts_out[2]
    # swar: the within, between-unit and between-period regressions
    s2e = w["ssr"] / w["df"]
    lhs, rhs = np.zeros((2, 2)), np.zeros(2)
    for i, (P, m, rows) in enumerate(
        (
            (forms.p_unit, forms.N, (float(forms.n), forms.cells_t)),
            (forms.p_time, forms.T, (forms.cells_u, float(forms.n))),
        )
    ):
        PX, Py = P(Xc), P(y)
        G = _pinv(PX.T @ PX)
        k_b = _rank(PX, PX)
        if m - k_b <= 0:
            raise DataInsufficient(
                "sp.panel(method='re', effect='twoways', random_method="
                "'swar', unbalanced): a between regression (units or periods) has no "
                "residual degrees of freedom.",
                recovery_hint="Use random_method='walhus', 'amemiya' or " "'nerlove'.",
                diagnostics={"groups": m, "k_between": k_b},
            )
        e = Py - PX @ (G @ (PX.T @ Py))
        for j, S in enumerate((forms.s_unit, forms.s_time)):
            lhs[i, j] = rows[j] - float(np.sum(G * (PX.T @ S(PX))))
        rhs[i] = float(e @ e) - (m - k_b) * s2e
    s2u, s2l = np.linalg.solve(lhs, rhs)
    return float(s2e), float(s2u), float(s2l)


def _gls_weights(forms: _Forms, ec: ErrorComponents) -> np.ndarray:
    """``A`` with ``b_GLS = A'y``."""
    ViX = ec.solve(forms.Xc)
    return np.asarray(ViX @ _pinv(forms.Xc.T @ ViX), dtype=float)


def iterated_components(
    parts: Dict[str, Any],
    random_method: str,
    twoways: bool,
    start: Tuple[float, ...],
    tol: float = 1e-12,
    max_iter: int = 1000,
) -> Dict[str, Any]:
    """Iterate GLS and the components to the fixed point."""
    forms = _Forms(parts, twoways)
    n, N, T = forms.n, forms.N, forms.T
    balanced = n == N * T and bool(np.all(forms.counts == 1.0))
    exact = random_method == "swar" or not balanced

    def update(s: np.ndarray) -> np.ndarray:
        ec = ErrorComponents(
            forms.unit, forms.period, s[1] / s[0], s[2] / s[0] if twoways else 0.0
        )
        A = _gls_weights(forms, ec)
        e = forms.y - forms.Xc @ (A.T @ forms.y)
        if random_method == "nerlove":
            new = [float(forms.values(e)[0]) / n]
            means = [(group_sum(e, forms.unit, N) / forms.Ti, forms.Ti)]
            if twoways:
                first, second = forms.within.effects(e)
                a, lam = (first, second) if T <= N else (second, first)
                means = [(a, forms.Ti), (lam, forms.Nt)]
            for v, size in means:
                m = len(v)
                centre = float(size @ v) / n
                new.append(float(size @ (v - centre) ** 2) / n * m / (m - 1))
            return np.array(new)
        if exact:
            return np.asarray(np.linalg.solve(forms.system(A), forms.values(e)))
        q = forms.values(e)
        s2e = q[0] / forms.df_q
        if not twoways:
            return np.array([s2e, (q[1] / N - s2e) / T])
        mean2 = n * float(e.mean()) ** 2
        return np.array(
            [s2e, ((q[1] - mean2) / N - s2e) / T, ((q[2] - mean2) / T - s2e) / N]
        )

    s = np.clip(np.asarray(start, dtype=float), 0.0, None)
    raw = s
    path: List[List[float]] = [list(map(float, s))]
    converged = False
    for it in range(1, max_iter + 1):
        raw = update(s)
        new = np.clip(raw, 0.0, None)
        path.append(list(map(float, new)))
        moved = float(np.max(np.abs(new - s)))
        s = new
        if moved <= tol * max(float(s.sum()), 1e-300):
            converged = True
            break
    if not converged:
        warnings.warn(
            f"sp.panel(method='re', random_method={random_method!r}, "
            f"iterate=True): the variance components still move by {moved:.2g} "
            f"after {max_iter} iterations.",
            ConvergenceWarning,
            stacklevel=6,
        )
    return {
        "components": tuple(float(v) for v in s),
        "raw": tuple(float(v) for v in raw),
        "iterations": it,
        "converged": converged,
        "path": path,
    }


class _Profile:
    """Deviance concentrated on ``(r_u[, r_l])`` with its gradient."""

    def __init__(self, parts: Dict[str, Any], twoways: bool) -> None:
        self.f = _Forms(parts, twoways)
        self.twoways = twoways

    def at(self, r: np.ndarray) -> Dict[str, Any]:
        f = self.f
        ec = ErrorComponents(f.unit, f.period, r[0], r[1] if self.twoways else 0.0)
        ViX = ec.solve(f.Xc)
        b = _lstsq(f.Xc.T @ ViX, ViX.T @ f.y, rcond=None)[0]
        e = f.y - f.Xc @ b
        Vie = ec.solve(e)
        s2e = float(e @ Vie) / f.n
        ll = -0.5 * (f.n * (np.log(2.0 * np.pi * s2e) + 1.0) + ec.logdet)
        # d(-2 ll)/dr_j = tr(V^-1 S_j) - e'V^-1 S_j V^-1 e / s2e
        traces = ec.traces()
        grad = [
            traces[j] - float(np.sum(group_sum(Vie, codes, m) ** 2)) / s2e
            for j, (codes, m) in enumerate(
                [(f.unit, f.N), (f.period, f.T)][: 2 if self.twoways else 1]
            )
        ]
        return {"ll": ll, "s2e": s2e, "b": b, "grad": np.array(grad)}


def ml_components(
    parts: Dict[str, Any], twoways: bool, start: Tuple[float, ...]
) -> Dict[str, Any]:
    """Gaussian ML of ``(s2_e, s2_u[, s2_l])``."""
    from scipy.optimize import minimize

    prof = _Profile(parts, twoways)
    m = 2 if twoways else 1
    s0 = np.asarray(start[: m + 1], dtype=float)
    r0 = np.clip(s0[1:] / max(s0[0], 1e-300), 1e-3, None)

    # log ratios for the search (the scale of r is unknown), r = 0 tried
    # afterwards by the sign of the gradient there
    def solve(free: List[int]) -> np.ndarray:
        r = np.zeros(m)
        if not free:
            return r

        def fun(z: np.ndarray) -> Tuple[float, np.ndarray]:
            r[free] = np.exp(np.clip(z, -30.0, 30.0))
            out = prof.at(r)
            return -2.0 * out["ll"], out["grad"][free] * r[free]

        z = np.log(r0[free])
        res = minimize(fun, z, jac=True, method="BFGS", options={"gtol": 1e-9})
        z = np.asarray(res.x, dtype=float)
        for _ in range(30):  # Newton on the analytic gradient
            g = fun(z)[1]
            h = 1e-5
            H = np.column_stack(
                [
                    (fun(z + h * d)[1] - fun(z - h * d)[1]) / (2 * h)
                    for d in np.eye(len(z))
                ]
            )
            H = 0.5 * (H + H.T)
            if np.any(np.linalg.eigvalsh(H) <= 0):
                break
            step = np.linalg.solve(H, g)
            if np.max(np.abs(step)) > 2.0:
                break
            z = z - step
            if np.max(np.abs(step)) < 1e-12:
                break
        fun(z)
        r[free] = np.where(z < -20.0, 0.0, np.exp(z))
        return np.array(r)

    best, best_ll = None, -np.inf
    faces: List[List[int]] = [[0, 1], [0], [1], []] if twoways else [[0], []]
    for free in faces:
        r = solve(list(free))
        ll = prof.at(r)["ll"]
        if ll > best_ll + 1e-9 * max(1.0, abs(best_ll) if np.isfinite(best_ll) else 1):
            best, best_ll = r, ll
        elif best is not None and len(free) < int(np.sum(best > 0)):
            # a face of the parameter space that is not worse: the maximum
            # is at a zero variance
            if abs(ll - best_ll) <= 1e-9 * max(1.0, abs(best_ll)) and np.any(
                best[[j for j in range(m) if j not in free]] < 1e-6
            ):
                best, best_ll = r, ll
    assert best is not None
    out = prof.at(best)
    comps = (out["s2e"],) + tuple(float(v * out["s2e"]) for v in best)
    grad = out["grad"]
    interior = best > 0
    size = np.abs(grad * np.where(interior, best, 1.0))
    converged = bool(np.all(size[interior] < 1e-6)) and bool(
        np.all(grad[~interior] > -1e-6)
    )
    if not converged:
        warnings.warn(
            "sp.panel(method='re', random_method='imle'): the likelihood "
            f"search stopped with gradient {grad}.",
            ConvergenceWarning,
            stacklevel=6,
        )
    return {
        "components": tuple(float(v) for v in comps),
        "log_likelihood": float(out["ll"]),
        "converged": converged,
    }
