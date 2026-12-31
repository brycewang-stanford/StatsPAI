"""Nonparametric panel regression ``y_it = m(x_it) + u_i + e_it`` with
random or fixed effects."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .._deferred import norm
from .._frame_input import accepts_frames
from .._input_validation import check_columns
from .._result_serialize import ResultProtocolMixin
from ..core._linalg import pinv as _pinv
from ..exceptions import DataInsufficient, MethodIncompatibility
from ._np_locfit import LocalPolynomial
from ._np_semi_common import (
    KernelTestResult,
    Regressors,
    check_choice,
    check_count,
    complete_rows,
    name_list,
    numeric_columns,
    upper_pvalue,
    wild_weights,
)

__all__ = ["nppanel", "NPPanelResult"]

_METHODS = ("pooled", "re", "wang", "fe", "profile")
_LABEL = {
    "pooled": "pooled local polynomial",
    "re": "random effects, local weighted least squares (Lin-Carroll)",
    "wang": "random effects, iterative (Wang)",
    "fe": "fixed effects, iterative (Henderson-Carroll-Li)",
    "profile": "fixed effects, profile least squares (Su-Ullah)",
}


class _Panel:
    """Linear smoothers ``m = L y`` of one panel, observations sorted by
    unit. The inverse working covariance of a unit is proportional to
    ``I - theta_i 11'``: ``theta_i = s_u^2 / (s_e^2 + T_i s_u^2)`` with random
    effects and ``1 / T_i``, the within projection, with fixed effects."""

    def __init__(
        self, regs: Regressors, y: np.ndarray, code: np.ndarray, degree: int, how: str
    ):
        self.regs, self.y, self.code, self.how = regs, y, code, how
        self.loc = LocalPolynomial(regs.kernel, regs.x, regs.c, y, degree)
        self.n = y.size
        self.units = int(code.max()) + 1
        self.starts = np.flatnonzero(np.r_[True, np.diff(code) > 0])
        self.T: np.ndarray = np.bincount(code).astype(float)
        self.theta: np.ndarray = np.zeros(self.units)
        if how == "fe":
            self.theta = 1.0 / self.T

    def set_components(self, su2: float, se2: float) -> None:
        self.theta = su2 / (se2 + self.T * su2)

    def sums(self, M: np.ndarray) -> np.ndarray:
        """Sums of the columns of ``M`` within units."""
        return np.add.reduceat(M, self.starts, axis=-1)

    def weighted(self, M: np.ndarray) -> np.ndarray:
        """``M P`` with ``P = I - theta 11'`` by unit."""
        return np.asarray(M - (self.sums(M) * self.theta)[..., self.code])

    def rows(
        self, x0: np.ndarray, c0: np.ndarray, bw: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """``(R, slopes)`` at the points: ``(m, n)`` and ``(m, q, n)``.

        ``pooled``, ``profile``: the local fit of ``y``. ``re``: the local fit
        with ``K^{1/2} P K^{1/2}``, applied to ``y``. Otherwise the local fit
        weighted by ``K diag(P)``, applied to ``(P y - O m) / diag(P)`` with
        ``O`` the off-diagonal part of ``P``."""
        loc, q = self.loc, self.regs.q
        m, n = x0.shape[0], self.n
        R, S = np.empty((m, n)), np.empty((m, q, n))
        unit = loc._units(bw)
        for sl in loc._chunks(m):
            W = self.regs.kernel.weights(x0[sl], c0[sl], loc.x, loc.c, bw)
            Z = loc._design(x0[sl], c0[sl], bw)
            if self.how == "re":
                half = np.sqrt(np.maximum(W, 0.0))
                H = (half[:, :, None] * Z).transpose(0, 2, 1)
                PH = self.weighted(H)
                A = np.matmul(H, PH.transpose(0, 2, 1))
                B = np.matmul(loc._invert(A), PH) * half[:, None, :]
            else:
                if self.how in ("wang", "fe"):
                    W = W * (1.0 - self.theta[self.code])
                WZ = (W[:, :, None] * Z).transpose(0, 2, 1)
                B = np.matmul(loc._invert(np.matmul(WZ, Z)), WZ)
            R[sl] = B[:, 0]
            if loc.degree:
                S[sl] = B[:, 1 : 1 + q] / unit[None, :, None]
            else:
                S[sl] = np.nan
        return R, S

    def effective(self, R: np.ndarray) -> np.ndarray:
        """``R diag(P)^-1``: the weights that multiply ``P y - O m``."""
        d = 1.0 - self.theta[self.code]
        return np.asarray(R / np.where(d > 0, d, 1.0))

    def minus_off(self, E: np.ndarray) -> np.ndarray:
        """``-E O``, with ``O = -theta (11' - I)`` by unit."""
        s = (self.sums(E) * self.theta)[..., self.code]
        return np.asarray(s - E * self.theta[self.code])

    def solve(self, bw: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """``(L, shift)``: ``m = L y`` at the observations; ``shift y`` is the
        constant the fixed effects estimators add to set the level."""
        R, _ = self.rows(self.regs.x, self.regs.c, bw)
        bad = ~np.isfinite(R).all(axis=1)
        if bad.any():
            raise DataInsufficient(
                f"nppanel: the local regression is not identified at "
                f"{int(bad.sum())} observations: too few neighbours.",
                recovery_hint="Use a larger bandwidth or the gaussian kernel.",
                diagnostics={"points": int(bad.sum())},
            )
        n = self.n
        none = np.zeros(n)
        if self.how in ("pooled", "re"):
            return R, none
        if self.how == "profile":
            # alpha minimises |(I - S)(y - D a)|^2 with sum(a) = 0.
            D = (self.code[:, None] == np.arange(self.units)[None]).astype(float)
            D = D[:, 1:] - D[:, :1]
            res = np.eye(n) - R
            a = _pinv(res @ D) @ res
            return np.asarray(R - R @ D @ a), none
        E = self.effective(R)
        left = np.eye(n) - self.minus_off(E)
        right = self.weighted(E)
        if self.how == "wang":
            return np.asarray(np.linalg.solve(left, right)), none
        big = np.zeros((n + 1, n + 1))
        big[:n, :n], big[:n, n], big[n, :n] = left, -1.0, 1.0
        sol = np.linalg.solve(big, np.vstack([right, np.ones((1, n))]))
        return np.asarray(sol[:n]), np.asarray(sol[n])

    def at(
        self, x0: np.ndarray, c0: np.ndarray, bw: np.ndarray, fit: Dict[str, Any]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Smoother rows for the level and the slopes at any point."""
        R, S = self.rows(x0, c0, bw)
        if self.how in ("pooled", "re"):
            return R, S
        L = fit["L"]
        if self.how == "profile":
            # S (y - D a) = S times the pseudo outcome
            pseudo = fit["pseudo"]
            return R @ pseudo, np.matmul(S, pseudo)
        E = self.effective(R)
        level = self.weighted(E) + self.minus_off(E) @ L + fit["shift"]
        ES = self.effective(S)
        return level, self.weighted(ES) + np.matmul(self.minus_off(ES), L)

    def pseudo(self, bw: np.ndarray) -> np.ndarray:
        """``y -> y - D alpha`` of the profile estimator."""
        R, _ = self.rows(self.regs.x, self.regs.c, bw)
        n = self.n
        D = (self.code[:, None] == np.arange(self.units)[None]).astype(float)
        D = D[:, 1:] - D[:, :1]
        res = np.eye(n) - R
        return np.asarray(np.eye(n) - D @ (_pinv(res @ D) @ res))


def _within(r: np.ndarray, code: np.ndarray) -> np.ndarray:
    return np.asarray(r - (np.bincount(code, weights=r) / np.bincount(code))[code])


def _components(r: np.ndarray, code: np.ndarray) -> Tuple[float, float]:
    """``(s_u^2, s_e^2)`` from residuals by analysis of variance."""
    T = np.bincount(code).astype(float)
    n, g = r.size, T.size
    if n <= g:
        raise DataInsufficient(
            "nppanel: every unit has one observation.",
            recovery_hint="The estimators need repeated observations by unit.",
        )
    w = _within(r, code)
    se2 = float(w @ w) / (n - g)
    mean = np.bincount(code, weights=r) / T
    su2 = (float(T @ mean**2) - g * se2) / n
    return max(su2, 0.0), se2


class NPPanelResult(ResultProtocolMixin):
    """Result of ``sp.nppanel``.

    Attributes
    ----------
    fitted : Series
        ``m(x_it)`` at the observations. With fixed effects the level is
        set by ``mean(y - m) = 0``.
    se : Series
        Standard errors clustered by unit, for the given bandwidths.
    gradient, gradient_se : DataFrame
        Partial effects of the continuous regressors.
    effects : Series
        ``mean_t(y_it - m(x_it))`` by unit.
    sigma_u, sigma_e : float
        Standard deviations of the effects and of the errors.
    bandwidths : Series
        Bandwidths of the regressors.
    nobs, n_units : int
        Observations and units.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> i = np.repeat(np.arange(30), 4)
    >>> x = rng.uniform(0, 3, 120)
    >>> df = pd.DataFrame({"i": i, "x": x})
    >>> df["y"] = np.sin(x) + rng.normal(size=30)[i] + 0.2 * rng.normal(size=120)
    >>> r = sp.nppanel(df, "y", "x", id="i", method="fe", bandwidth=0.5)
    >>> isinstance(r, sp.NPPanelResult), r.n_units
    (True, 30)
    """

    _citation_keys = ("henderson2008nonparametric", "lin2000nonparametric")

    def __init__(self, **state: Any) -> None:
        self.fitted: pd.Series = state["fitted"]
        self.se: pd.Series = state["se"]
        self.gradient: pd.DataFrame = state["gradient"]
        self.gradient_se: pd.DataFrame = state["gradient_se"]
        self.effects: pd.Series = state["effects"]
        self.sigma_u: float = state["sigma_u"]
        self.sigma_e: float = state["sigma_e"]
        self.bandwidths: pd.Series = state["bandwidths"]
        self.bandwidth_rule: str = state["bandwidth_rule"]
        self.method: str = state["method"]
        self.degree: int = state["degree"]
        self.nobs: int = state["nobs"]
        self.n_units: int = state["n_units"]
        self.edf: float = state["edf"]
        self.r_squared_within: float = state["r_squared_within"]
        self.alpha: float = state["alpha"]
        self._panel: _Panel = state["panel"]
        self._bw: np.ndarray = state["bw"]
        self._fit: Dict[str, Any] = state["fit"]
        self._frame: pd.DataFrame = state["frame"]
        self._order: np.ndarray = state["order"]
        self._x: List[str] = state["x"]

    def _evaluate(self, data: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        p = self._panel
        check_columns(data, {v: v for v in self._x}, function="nppanel.predict")
        x0, c0, ok = p.regs.data.encode(data, "nppanel.predict")
        g, se = np.full(len(data), np.nan), np.full(len(data), np.nan)
        if ok.any():
            L, _ = p.at(x0[ok], c0[ok], self._bw, self._fit)
            g[ok] = L @ p.y
            se[ok] = np.sqrt((p.sums(L * self._fit["r"]) ** 2).sum(axis=1))
        return g, se

    @accepts_frames
    def predict(self, data: Optional[pd.DataFrame] = None) -> np.ndarray:
        """``m(x)`` at rows with the columns of ``x`` (effects at zero)."""
        if data is None:
            return np.asarray(self.fitted)
        return self._evaluate(data)[0]

    def curve(
        self, newdata: Optional[pd.DataFrame] = None, points: int = 50
    ) -> pd.DataFrame:
        """``m`` with pointwise confidence limits.

        Parameters
        ----------
        newdata : DataFrame, optional
            Evaluation points. Default: a grid of the first regressor
            between its 1st and 99th percentiles, the others at their
            median (continuous) or most frequent value.
        points : int, default 50
            Size of that grid.

        Returns
        -------
        DataFrame
            The regressors with ``g``, ``se``, ``ci_lower``, ``ci_upper``.
        """
        if newdata is None:
            f, regs = self._frame[self._x], self._panel.regs
            cont = set(regs.data.c_names)
            base = {
                v: float(f[v].median()) if v in cont else f[v].mode().iloc[0]
                for v in self._x
            }
            newdata = pd.DataFrame({v: [base[v]] * points for v in self._x})
            v = self._x[0]
            if v in cont:
                lo, hi = np.quantile(f[v], [0.01, 0.99])
                newdata[v] = np.linspace(lo, hi, points)
            else:
                values = np.sort(f[v].unique())
                newdata = newdata.iloc[: len(values)].assign(**{v: values})
        g, se = self._evaluate(newdata)
        q = norm.ppf(1.0 - self.alpha / 2.0)
        return newdata[self._x].assign(
            g=g, se=se, ci_lower=g - q * se, ci_upper=g + q * se
        )

    def hausman(self, n_boot: int = 199, seed: int = 0) -> KernelTestResult:
        """Test of random against fixed effects.

        The statistic is the mean squared distance between the centred
        fixed effects estimate and the centred random effects one at the
        same bandwidths; its distribution under random effects comes from
        a wild bootstrap by unit, with the sign of the effect and of the
        errors drawn separately (Henderson, Carroll and Li 2008
        [@henderson2008nonparametric], section 4).

        Parameters
        ----------
        n_boot : int, default 199
            Bootstrap replications.
        seed : int, default 0
            Seed.

        Returns
        -------
        KernelTestResult
        """
        if self.method not in ("fe", "profile"):
            raise MethodIncompatibility(
                "nppanel.hausman: the test starts from a fixed effects fit.",
                recovery_hint="Use sp.nppanel(..., method='fe').hausman().",
            )
        check_count(n_boot, "n_boot", "nppanel.hausman", 19)
        p, n = self._panel, self.nobs
        ref = _Panel(p.regs, p.y, p.code, p.loc.degree, "pooled")
        pooled = p.y - ref.solve(self._bw)[0] @ p.y
        ref = _Panel(p.regs, p.y, p.code, p.loc.degree, "wang")
        ref.set_components(*_components(pooled, p.code))
        L0 = ref.solve(self._bw)[0]
        diff = self._fit["L"] - L0
        diff = diff - diff.mean(axis=0)
        stat = float(np.mean((diff @ p.y) ** 2))
        m0 = L0 @ p.y
        r = p.y - m0
        r = r - r.mean()
        mean = (np.bincount(p.code, weights=r) / np.bincount(p.code))[p.code]
        rng = np.random.default_rng(seed)
        # signs of the unit part and of the within part
        a = wild_weights(rng, n, n_boot, "rademacher", p.code)
        b = wild_weights(rng, n, n_boot, "rademacher", None)
        T = np.bincount(p.code)[p.code].astype(float)
        within = (r - mean) * np.sqrt(T / np.maximum(T - 1.0, 1.0))
        Y = m0[:, None] + mean[:, None] * a + _demean(within[:, None] * b, p)
        draws = np.mean((diff @ Y) ** 2, axis=0)
        return KernelTestResult(
            test="Random against fixed effects, nonparametric panel",
            method="hausman",
            null_hypothesis="the effects are unrelated to the regressors",
            alternative="two-sided",
            statistic=stat,
            pvalue=upper_pvalue(stat, draws),
            pvalue_asymptotic=float("nan"),
            raw=stat,
            bandwidth=self.bandwidths,
            n_obs=n,
            n_boot=n_boot,
            critical_values=dict(
                zip(("10%", "5%", "1%"), np.quantile(draws, [0.9, 0.95, 0.99]))
            ),
            boot_statistics=draws,
            details={"units": self.n_units},
            _keys=("henderson2008nonparametric",),
        )

    def tidy(self, conf_level: Optional[float] = None) -> pd.DataFrame:
        """Mean partial effect and quartiles for each regressor.

        The table has no intervals, so ``conf_level`` changes nothing.
        """
        g = self.gradient
        return pd.DataFrame(
            {
                "term": g.columns,
                "mean": g.mean().to_numpy(),
                "q25": g.quantile(0.25).to_numpy(),
                "median": g.median().to_numpy(),
                "q75": g.quantile(0.75).to_numpy(),
            }
        )

    def summary(self) -> str:
        """Formatted report."""
        bw = ", ".join(f"{k} = {v:.5g}" for k, v in self.bandwidths.items())
        lines = [
            "Nonparametric panel regression",
            "=" * 72,
            f"  Estimator     : {_LABEL[self.method]}",
            f"  Observations  : {self.nobs} in {self.n_units} units",
            f"  Bandwidth     : {bw} ({self.bandwidth_rule})",
            f"  Trace of L    : {self.edf:.2f}",
            f"  sigma_u       : {self.sigma_u:.4f}",
            f"  sigma_e       : {self.sigma_e:.4f}",
            f"  R2 within     : {self.r_squared_within:.4f}",
            "",
            f"  {'effect of':<14}{'mean':>10}{'q25':>10}{'median':>10}{'q75':>10}",
        ]
        for row in self.tidy().itertuples(index=False):
            lines.append(
                f"  {str(row[0]):<14}" + "".join(f"{v:>10.4f}" for v in row[1:])
            )
        return "\n".join(lines)

    def __repr__(self) -> str:
        return self.summary()

    def plot(self, ax: Any = None) -> Any:
        """Plot ``curve()`` against the first regressor."""
        import matplotlib.pyplot as plt

        c, v = self.curve(), self._x[0]
        if ax is None:
            _, ax = plt.subplots()
        ax.plot(c[v], c["g"])
        ax.fill_between(c[v], c["ci_lower"], c["ci_upper"], alpha=0.2)
        ax.set_xlabel(v)
        ax.set_ylabel(f"m({', '.join(self._x)})")
        return ax


def _demean(M: np.ndarray, p: _Panel) -> np.ndarray:
    """Within-unit deviations of the columns of ``M``."""
    s = p.sums(M.T) / p.T
    return np.asarray(M - s[:, p.code].T)


def _choose(panel: _Panel, folds: np.ndarray, su: Any) -> np.ndarray:
    """Multiple of the rule of thumb with the smallest prediction error for
    units left out; deviations from the unit mean with fixed effects."""
    regs, fixed = panel.regs, panel.how in ("fe", "profile")

    def loss(c: float) -> float:
        bw = regs.rule(c)
        total = 0.0
        for f in range(int(folds.max()) + 1):
            out = folds == f
            part = _subset(panel, ~out, su)
            try:
                L, shift = part.solve(bw)
                fit = {"L": L, "shift": shift}
                if part.how == "profile":
                    fit["pseudo"] = part.pseudo(bw)
                G, _ = part.at(regs.x[out], regs.c[out], bw, fit)
            except (DataInsufficient, np.linalg.LinAlgError):
                return float("inf")
            r = panel.y[out] - G @ part.y
            if not np.all(np.isfinite(r)):
                return float("inf")
            if fixed:
                r = _within(r, np.unique(panel.code[out], return_inverse=True)[1])
            total += float(r @ r)
        return total

    grid = np.geomspace(0.4, 8.0, 10)
    values = [loss(c) for c in grid]
    k = int(np.argmin(values))
    if not np.isfinite(values[k]):
        raise DataInsufficient(
            "nppanel: cross-validation found no bandwidth at which every point "
            "has neighbours.",
            recovery_hint="Set bandwidth=, or use the gaussian kernel.",
        )
    lo, hi = np.log(grid[max(k - 1, 0)]), np.log(grid[min(k + 1, len(grid) - 1)])
    ratio = (np.sqrt(5.0) - 1.0) / 2.0
    a, b = hi - ratio * (hi - lo), lo + ratio * (hi - lo)
    fa, fb = loss(np.exp(a)), loss(np.exp(b))
    for _ in range(6):
        if fa <= fb:
            hi, b, fb = b, a, fa
            a = hi - ratio * (hi - lo)
            fa = loss(np.exp(a))
        else:
            lo, a, fa = a, b, fb
            b = lo + ratio * (hi - lo)
            fb = loss(np.exp(b))
    best = min((values[k], grid[k]), (fa, np.exp(a)), (fb, np.exp(b)))
    return regs.rule(float(best[1]))


def _subset(p: _Panel, keep: np.ndarray, components: Any) -> _Panel:
    out = _Panel.__new__(_Panel)
    out.regs, out.how, out.y = p.regs, p.how, p.y[keep]
    out.code = np.unique(p.code[keep], return_inverse=True)[1].reshape(-1)
    out.loc = LocalPolynomial(
        p.regs.kernel, p.regs.x[keep], p.regs.c[keep], out.y, p.loc.degree
    )
    out.n = out.y.size
    out.units = int(out.code.max()) + 1
    out.starts = np.flatnonzero(np.r_[True, np.diff(out.code) > 0])
    out.T = np.bincount(out.code).astype(float)
    out.theta = 1.0 / out.T if p.how == "fe" else np.zeros(out.units)
    if components is not None:
        out.set_components(*components)
    if p.how not in ("pooled", "re"):
        out.regs = _Held(p.regs, keep)  # type: ignore[assignment]
    return out


class _Held:
    """Regressors of part of the sample, sharing the kernel."""

    def __init__(self, regs: Regressors, keep: np.ndarray):
        self.kernel, self.q = regs.kernel, regs.q
        self.x, self.c = regs.x[keep], regs.c[keep]


def nppanel(
    data: pd.DataFrame,
    y: str,
    x: Union[str, Sequence[str]],
    id: str,
    method: str = "fe",
    bandwidth: Any = "cv",
    degree: int = 1,
    kernel: str = "gaussian",
    unordered: Sequence[str] = (),
    ordered: Sequence[str] = (),
    variance_components: Optional[Tuple[float, float]] = None,
    n_folds: int = 10,
    seed: int = 0,
    alpha: float = 0.05,
) -> NPPanelResult:
    """Nonparametric panel regression ``y_it = m(x_it) + u_i + e_it``.

    Parameters
    ----------
    data : DataFrame
        Panel in long form; it may be unbalanced.
    y : str
        Outcome.
    x : str or sequence of str
        Regressors, continuous or categorical.
    id : str
        Unit identifier.
    method : {"fe", "profile", "re", "wang", "pooled"}, default "fe"
        ``"fe"``: fixed effects removed by the within projection and ``m``
        from the kernel likelihood equations of Henderson, Carroll and Li
        (2008) [@henderson2008nonparametric]. ``"profile"``: fixed effects
        as parameters, concentrated out of the local regression (Su and
        Ullah 2006 [@su2006profile]). ``"re"``: local least squares with
        the random effects covariance between the kernel-weighted errors
        of a unit (Lin and Carroll 2000 [@lin2000nonparametric];
        Henderson and Ullah 2005 [@henderson2005nonparametric]).
        ``"wang"``: the estimator of Wang (2003) [@wang2003marginal],
        which uses the other observations of the unit through their
        residuals and has a smaller variance than ``"re"``. ``"pooled"``:
        no effects in the estimation, errors clustered by unit.
    bandwidth : "cv", "rot", number, sequence or dict, default "cv"
        ``"rot"``: ``1.06 sd n^(-1/(4 + q))``. ``"cv"``: the multiple of it
        that predicts units left out best (deviations from unit means for
        the fixed effects estimators). Or the bandwidths.
    degree : {0, 1, 2}, default 1
        Degree of the local polynomial.
    kernel : str, default "gaussian"
        Kernel of the continuous regressors.
    unordered, ordered : sequence of str
        Categorical regressors. With ``"cv"`` and ``"rot"`` their cells
        are kept apart.
    variance_components : tuple of float, optional
        ``(s_u^2, s_e^2)`` for ``"re"`` and ``"wang"``. Default: analysis of
        variance of the residuals of the pooled fit.
    n_folds : int, default 10
        Groups of units in the cross-validation.
    seed : int, default 0
        Seed of the assignment of units to groups.
    alpha : float, default 0.05
        Significance level of the intervals.

    Returns
    -------
    NPPanelResult

    Notes
    -----
    The iterative estimators are fixed points of a linear map. They are
    solved directly instead of by iteration, which takes memory of order
    ``n^2``.

    With fixed effects ``m`` is identified up to a constant, set here by
    ``mean(y - m) = 0``; the standard errors take the effects as given, so
    they do not include the sampling variation of their mean. A regressor
    that does not vary within units has no identified effect.

    References
    ----------
    [@henderson2008nonparametric], [@su2006profile],
    [@lin2000nonparametric], [@henderson2005nonparametric],
    [@wang2003marginal]

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(1)
    >>> i = np.repeat(np.arange(60), 4)
    >>> u = rng.normal(size=60)[i]
    >>> x = 1.5 + 0.5 * u + rng.normal(size=240)
    >>> df = pd.DataFrame({"i": i, "x": x, "y": x**2 + 3 * u + rng.normal(size=240)})
    >>> r = sp.nppanel(df, "y", "x", id="i", bandwidth=0.5)
    >>> c = r.curve(pd.DataFrame({"x": [0.5, 2.5]}))["g"]
    >>> bool(abs(c[1] - c[0] - 6.0) < 1.0)
    True
    """
    fn = "nppanel"
    check_choice(method, _METHODS, "method", fn)
    if degree not in (0, 1, 2):
        check_choice(str(degree), ("0", "1", "2"), "degree", fn)
    xs = name_list(x, "x", fn)
    if len({y, id, *xs}) < 2 + len(xs):
        raise MethodIncompatibility(
            f"{fn}: y, x and id must be different columns.",
            recovery_hint="Name each column in one role only.",
        )
    frame, rows = complete_rows(data, [y, *xs, id], fn)
    code = pd.factorize(frame[id].to_numpy(), sort=False)[0]
    order = np.argsort(code, kind="stable")
    frame, rows, code = (
        frame.iloc[order].reset_index(drop=True),
        rows[order],
        code[order],
    )
    if len(frame) > 12_000:
        raise MethodIncompatibility(
            f"{fn}: {len(frame)} observations need a matrix of that order squared.",
            recovery_hint="Use a subsample of units (at most 12,000 rows).",
        )
    yv = numeric_columns(frame, [y], fn)[:, 0]
    regs = Regressors(frame, xs, fn, unordered, ordered, kernel=kernel)
    if regs.q == 0:
        raise MethodIncompatibility(
            f"{fn}: at least one continuous regressor is needed.",
            recovery_hint="With categorical regressors only, use sp.feols with "
            "their interactions.",
        )
    panel = _Panel(regs, yv, code, degree, method)
    if method in ("fe", "profile"):
        if panel.T.max() < 2:
            _components(yv, code)  # raises
        flat = [
            v
            for j, v in enumerate(regs.data.c_names)
            if np.abs(_within(regs.x[:, j], code)).max()
            <= 1e-10 * np.abs(regs.x[:, j]).max()
        ]
        if flat:
            raise MethodIncompatibility(
                f"{fn}: {flat} does not vary within units, so its effect is not "
                "separable from the fixed effects.",
                recovery_hint="Drop it, or use method='re'.",
            )
    components = None
    if method in ("re", "wang"):
        if variance_components is not None:
            su2, se2 = (float(v) for v in variance_components)
            if not (su2 >= 0 and se2 > 0):
                raise MethodIncompatibility(
                    f"{fn}: variance_components must be (s_u^2 >= 0, s_e^2 > 0).",
                    recovery_hint="Leave it out to estimate them.",
                )
        else:
            first = _Panel(regs, yv, code, degree, "pooled")
            r0 = yv - first.solve(regs.rule())[0] @ yv
            su2, se2 = _components(r0, code)
        components = (su2, se2)
        panel.set_components(su2, se2)
    if isinstance(bandwidth, str):
        check_choice(bandwidth, ("cv", "rot"), "bandwidth", fn)
        rule = bandwidth
        if rule == "rot":
            bw = regs.rule()
        else:
            check_count(n_folds, "n_folds", fn, 2)
            k = min(int(n_folds), panel.units)
            draw = np.random.default_rng(seed).permutation(panel.units)
            bw = _choose(panel, (draw % k)[code], components)
    else:
        bw, rule = regs.given(bandwidth), "user"
    L, shift = panel.solve(bw)
    fit: Dict[str, Any] = {"L": L, "shift": shift}
    if method == "profile":
        level = (1.0 - L.sum(axis=0)) / yv.size  # mean(y - m) = 0, as "fe"
        L = fit["L"] = L + level
        fit["pseudo"] = panel.pseudo(bw) + level
    g = L @ yv
    r = yv - g
    # With fixed effects the intervals are for m given the effects, whose mean
    # is the level: only the errors within units count.
    own = r
    if method in ("fe", "profile"):
        own = _within(r, code) * np.sqrt(panel.T / np.maximum(panel.T - 1.0, 1.0))[code]
    fit["r"] = own
    _, S = panel.at(regs.x, regs.c, bw, fit)
    se = np.sqrt((panel.sums(L * own) ** 2).sum(axis=1))
    dse = np.sqrt((panel.sums(S * own) ** 2).sum(axis=2))
    su2, se2 = _components(r, code)
    w = _within(yv, code)
    e = _within(r, code)
    back = np.argsort(order)
    index = pd.Index(data.index[rows[back]])
    cont = regs.data.c_names

    def series(v: np.ndarray, name: str) -> pd.Series:
        return pd.Series(v[back], index=index, name=name)

    units = pd.unique(frame[id])
    return NPPanelResult(
        fitted=series(g, "fitted"),
        se=series(se, "se"),
        gradient=pd.DataFrame((S @ yv)[back], columns=cont, index=index),
        gradient_se=pd.DataFrame(dse[back], columns=cont, index=index),
        effects=pd.Series(np.bincount(code, weights=r) / panel.T, index=units),
        sigma_u=float(np.sqrt(su2)),
        sigma_e=float(np.sqrt(se2)),
        bandwidths=pd.Series(regs.named(bw)),
        bandwidth_rule=rule,
        method=method,
        degree=degree,
        nobs=yv.size,
        n_units=panel.units,
        edf=float(np.trace(L)),
        r_squared_within=1.0 - float(e @ e) / float(w @ w),
        alpha=alpha,
        panel=panel,
        bw=bw,
        fit=fit,
        frame=frame,
        order=order,
        x=xs,
    )
