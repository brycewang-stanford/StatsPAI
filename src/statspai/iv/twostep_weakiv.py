"""Two-step weak-instrument-robust confidence sets (Andrews 2018).

The usual practice -- report the Wald interval when the first stage looks
strong and a robust one otherwise -- has no size guarantee when the choice
comes from a first-stage F. [@andrews2018valid] replaces the F by a measure
of how far the coverage of the Wald interval can fall, computed from robust
tests themselves, with which the two-step procedure has a known bound on its
coverage.

Minimum-distance form, after the included regressors are partialled out:
``d`` and ``P`` are the coefficients of ``y`` and of the endogenous regressors
``X`` on the instruments ``Z``, with joint variance ``V``. At ``b``, with
``r = d - P b``, ``S = Var(r)`` and ``D`` the part of ``P`` uncorrelated with
``r``,

* ``AR = r' S^-1 r``, chi2(k);
* ``K = r'W D (D'W S W D)^-1 D'W r``, chi2(p), with ``W = Z'Z`` (the weight of
  2SLS) or ``W = S^-1`` (efficient weight);
* ``LC = K + a AR``, distributed as ``(1 + a) chi2(p) + a chi2(k - p)``.

``a = a(gamma)`` solves ``P((1 + a) chi2(p) + a chi2(k - p) <= q) = 1 - alpha -
gamma`` with ``q`` the chi2(p) critical value. The robust set is
``{b : LC <= c}`` with ``c`` the ``1 - alpha`` quantile of that law. The
distortion cutoff ``gamma_hat`` is the smallest ``gamma`` for which the
preliminary set ``{b : K + a(gamma) AR <= q}``, whose coverage is
``1 - alpha - gamma``, lies inside the Wald set.

The conventions were fixed against the output of Stata ``twostepweakiv``
1.0.02 (used as a black box), which simulates ``a`` and ``c``; here both come
from a one-dimensional integral.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import (
    Any,
    Callable,
    Dict,
    List,
    Literal,
    Optional,
    Sequence,
    Tuple,
    Union,
    cast,
)

import numpy as np
import pandas as pd
from scipy import integrate, optimize

from .._deferred import stats
from .._result_serialize import ResultProtocolMixin
from ..core._call_record import records_call
from ..core._linalg import lstsq as _lstsq
from ..core._linalg import pinv as _pinv
from ..exceptions import DataInsufficient, IdentificationFailure, MethodIncompatibility

__all__ = ["twostep_weakiv", "TwoStepWeakIVResult"]

_A_MAX = 1e4
Criterion = Callable[[np.ndarray, np.ndarray], np.ndarray]


def lc_cdf(a: float, x: float, p: int, q: int) -> float:
    """``P((1 + a) chi2(p) + a chi2(q) <= x)`` by quadrature."""
    if x <= 0:
        return 0.0
    if a <= 0 or q == 0:
        return float(stats.chi2.cdf(x / (1.0 + max(a, 0.0)), p))

    def f(t: float) -> float:
        # chi2(p) = t**2 removes the singularity of its density at zero
        return float(
            stats.chi2.cdf((x - (1.0 + a) * t * t) / a, q)
            * 2.0
            * t
            * stats.chi2.pdf(t * t, p)
        )

    top = np.sqrt(x / (1.0 + a))
    return float(integrate.quad(f, 0.0, top, epsabs=1e-11, epsrel=1e-11, limit=200)[0])


def lc_weight(alpha: float, gamma: float, p: int, q: int) -> float:
    """``a(gamma)``: the weight on AR at which the preliminary set has coverage
    ``1 - alpha - gamma``."""
    crit = float(stats.chi2.ppf(1 - alpha, p))
    target = 1.0 - alpha - gamma
    if lc_cdf(_A_MAX, crit, p, q) > target:
        return _A_MAX
    return float(optimize.brentq(lambda a: lc_cdf(a, crit, p, q) - target, 0.0, _A_MAX))


def lc_critical(alpha: float, a: float, p: int, q: int) -> float:
    """``1 - alpha`` quantile of ``(1 + a) chi2(p) + a chi2(q)``."""
    hi = (1.0 + a) * float(stats.chi2.ppf(1 - alpha, p + q)) + 1.0
    return float(optimize.brentq(lambda x: lc_cdf(a, x, p, q) - (1 - alpha), 1e-9, hi))


class _MinimumDistance:
    """Reduced form, its robust variance, and AR / K at a hypothesis."""

    def __init__(
        self,
        y: np.ndarray,
        X: np.ndarray,
        Z: np.ndarray,
        n_exog: int,
        vce: str,
        codes: Optional[np.ndarray],
        small: bool,
        weight: str,
    ) -> None:
        n, p, k = len(y), X.shape[1], Z.shape[1]
        self.n, self.p, self.k, self.weight = n, p, k, weight
        Y = np.column_stack([y, X])
        self.ZZ = Z.T @ Z
        Q = np.linalg.inv(self.ZZ)
        self.B = Q @ (Z.T @ Y)
        U = Y - Z @ self.B
        self.small = small
        self.V = self._variance(U, Z, Q, n - k - n_exog, vce == "iid", codes)
        # V[(j, c), (d, a)]: equation j, instrument c; equation d, instrument a
        self._blocks = self.V.reshape(1 + p, k, 1 + p, k)

    def _variance(
        self,
        U: np.ndarray,
        Z: np.ndarray,
        Q: np.ndarray,
        dof: int,
        spherical: bool,
        codes: Optional[np.ndarray],
    ) -> np.ndarray:
        n = self.n
        if spherical:
            scale = dof if self.small else n
            return np.kron(U.T @ U / scale, Q)
        scores = np.einsum("ij,il->ijl", U, Z).reshape(n, -1)
        factor = 1.0
        if codes is not None:
            G = int(codes.max()) + 1
            summed = np.zeros((G, scores.shape[1]))
            np.add.at(summed, codes, scores)
            scores = summed
            if self.small:
                factor = G / (G - 1) * (n - 1) / dof
        elif self.small:
            factor = n / dof
        bread = np.kron(np.eye(U.shape[1]), Q)
        out: np.ndarray = factor * bread @ (scores.T @ scores) @ bread
        return out

    def wald(self) -> Tuple[np.ndarray, np.ndarray]:
        """Minimum-distance point estimate and its delta-method variance."""
        d, P = self.B[:, 0], self.B[:, 1:]
        W = self.ZZ
        for _ in range(2 if self.weight == "efficient" else 1):
            H = np.linalg.inv(P.T @ W @ P)
            b = H @ P.T @ W @ d
            S = self._moments(b[None, :])[1][0]
            G = H @ P.T @ W
            W = np.linalg.inv(S)
        return b, G @ S @ G.T

    def _moments(self, b: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``r``, ``Var(r)`` and ``Cov(r, vec P)`` at each row of ``b``."""
        a = np.column_stack([np.ones(len(b)), -b])
        AV = np.einsum("mj,jcda->mcda", a, self._blocks)
        S = np.einsum("mcda,md->mca", AV, a)
        return a @ self.B.T, S, AV[:, :, 1:, :]

    def at(
        self, b: np.ndarray, target: Optional[int] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """``(AR, K)`` at each row of ``b``. With ``target`` the K statistic is
        the one-degree-of-freedom version that looks in the direction of that
        coefficient only (refined projection)."""
        b = np.atleast_2d(np.asarray(b, dtype=float))
        r, S, C = self._moments(b)
        Si_r = np.linalg.solve(S, r[:, :, None])[:, :, 0]
        ar = np.einsum("ma,ma->m", r, Si_r)
        D = self.B[:, 1:][None] - np.einsum("mcda,mc->mad", C, Si_r)
        if self.weight == "efficient":
            WD = np.linalg.solve(S, D)
        else:
            WD = np.einsum("ac,mcd->mad", self.ZZ, D)
        g = np.einsum("mad,ma->md", WD, r)
        M = np.einsum("mad,mac,mce->mde", WD, S, WD)
        if target is None:
            return ar, np.einsum("md,mde,me->m", g, _pinv(M), g)
        J = np.einsum("mad,mae->mde", WD, D)
        h = _pinv(J)[:, target, :]
        num = np.einsum("md,md->m", h, g) ** 2
        return ar, num / np.einsum("md,mde,me->m", h, M, h)


@dataclass
class TwoStepWeakIVResult(ResultProtocolMixin):
    """Wald and LC confidence sets with the distortion cutoff.

    Attributes
    ----------
    table : pd.DataFrame
        One row per endogenous regressor: the point estimate and its standard
        error, the Wald interval, the ends of the LC set (its hull when it
        has several pieces), ``gamma_hat`` and the recommended interval.
    lc_sets : dict
        Intervals of the LC set of each regressor; infinite ends when it is
        unbounded.
    gamma_hat : dict
        Distortion cutoff of each regressor: the two-step set that reports
        the Wald interval when ``gamma_hat <= g`` covers with probability at
        least ``1 - alpha - g``, for any ``g >= gamma_min``.
    weight, critical_value : float
        ``a`` and the critical value of the LC test for one coefficient.
    joint : dict or None
        AR, K and LC statistics with decisions at ``h0`` for all regressors
        together, when ``h0`` was given.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> z = rng.normal(size=(400, 3)); u = rng.normal(size=400)
    >>> x = z @ [0.3, 0.2, 0.1] + u + rng.normal(size=400)
    >>> df = pd.DataFrame({'y': 0.5 * x + u, 'x': x,
    ...                    'z1': z[:, 0], 'z2': z[:, 1], 'z3': z[:, 2]})
    >>> res = sp.twostep_weakiv(df, 'y', 'x', ['z1', 'z2', 'z3'])
    >>> isinstance(res, sp.TwoStepWeakIVResult)
    True
    >>> list(res.table.index)
    ['x']
    """

    _citation_keys = ("andrews2018valid", "andrews2016conditional")

    table: pd.DataFrame
    lc_sets: Dict[str, List[Tuple[float, float]]]
    gamma_hat: Dict[str, float]
    weight: float
    critical_value: float
    alpha: float
    gamma_min: float
    distortion: float
    joint: Optional[Dict[str, float]]
    diagnostics: Dict[str, Any] = field(default_factory=dict)

    def tidy(self, conf_level: Optional[float] = None) -> pd.DataFrame:
        """Broom-style table of the point estimates and Wald intervals.

        The robust sets have no standard-error form; they and ``gamma_hat``
        are the last columns and keep the level of the fit. ``conf_level``
        changes the Wald interval only.
        """
        level = 1.0 - self.alpha if conf_level is None else float(conf_level)
        est, se = self.table["estimate"], self.table["se"]
        half = stats.norm.ppf(0.5 + level / 2.0) * se
        out = pd.DataFrame(
            {
                "term": self.table.index,
                "estimate": est,
                "std_error": se,
                "statistic": est / se,
                "p_value": 2.0 * stats.norm.sf(np.abs(est / se)),
                "conf_low": est - half,
                "conf_high": est + half,
            }
        )
        keep = ["lc_lower", "lc_upper", "lc_pieces", "gamma_hat", "recommended"]
        out[keep] = self.table[keep]
        return out.reset_index(drop=True)

    def to_dict(self, detail: str = "standard") -> Dict[str, Any]:
        """JSON-safe content (``detail`` is accepted for the result protocol)."""

        def num(v: Any) -> Any:
            if isinstance(v, (bool, np.bool_)):
                return bool(v)
            if isinstance(v, (float, np.floating)):
                return float(v) if np.isfinite(v) else None
            return v

        return {
            "method": "two-step weak-IV-robust confidence sets",
            "alpha": self.alpha,
            "gamma_min": self.gamma_min,
            "distortion": self.distortion,
            "lc_weight": self.weight,
            "lc_critical_value": self.critical_value,
            "rows": [
                {"term": t, **{c: num(v) for c, v in row.items()}}
                for t, row in self.table.iterrows()
            ],
            "lc_sets": {
                t: [[num(lo), num(hi)] for lo, hi in s] for t, s in self.lc_sets.items()
            },
            "joint": (
                None
                if self.joint is None
                else {k: num(v) for k, v in self.joint.items()}
            ),
            **self.diagnostics,
        }

    def summary(self) -> str:
        """Text table."""
        level = f"{100 * (1 - self.alpha):g}%"
        d = self.diagnostics
        lines = [
            "Two-step weak-instrument-robust confidence sets (Andrews 2018)",
            f"  {d['estimator']} estimate, {d['vce']} variance, N = {d['n_obs']}, "
            f"{d['n_instruments']} instruments",
            "-" * 72,
        ]
        for term, row in self.table.iterrows():
            pieces = " U ".join(
                f"[{lo:.4g}, {hi:.4g}]" for lo, hi in self.lc_sets[term]
            )
            lines += [
                f"  {term}: estimate {row['estimate']:.6g} (SE {row['se']:.4g})",
                f"    Wald {level}:  "
                f"[{row['wald_lower']:.4g}, {row['wald_upper']:.4g}]",
                f"    LC {level}:    {pieces or 'empty'}",
                f"    distortion cutoff gamma_hat = {100 * row['gamma_hat']:.1f}% "
                f"-> report the {row['recommended']} set at a "
                f"{100 * self.distortion:g}% bound",
            ]
        if self.joint is not None:
            j = self.joint
            lines += [
                "-" * 72,
                f"  Joint test at h0: AR {j['ar']:.4g} (p = {j['ar_pvalue']:.4f}), "
                f"K {j['k']:.4g} (p = {j['k_pvalue']:.4f}), "
                f"LC {j['lc']:.4g} (p = {j['lc_pvalue']:.4f})",
            ]
        return "\n".join(lines)

    def __repr__(self) -> str:
        return self.summary()


def _scan(center: float, scale: float, n: int = 1201) -> np.ndarray:
    """Equally spaced points over +/- 30 scale and geometric tails."""
    tail = np.geomspace(30.0, 1e6, 121)[1:] * scale
    core = np.linspace(center - 30 * scale, center + 30 * scale, n)
    return np.concatenate([center - tail[::-1], core, center + tail])


def _level_set(
    f: Callable[[float], float], grid: np.ndarray, values: np.ndarray
) -> List[Tuple[float, float]]:
    """``{x : f(x) <= 0}`` as intervals; ends solved between grid points."""
    inside = values <= 0
    out: List[Tuple[float, float]] = []
    i, m = 0, len(grid)
    while i < m:
        if not inside[i]:
            i += 1
            continue
        j = i
        while j + 1 < m and inside[j + 1]:
            j += 1
        lo = -np.inf if i == 0 else optimize.brentq(f, grid[i - 1], grid[i])
        hi = np.inf if j == m - 1 else optimize.brentq(f, grid[j], grid[j + 1])
        out.append((float(lo), float(hi)))
        i = j + 1
    return out


class _Profile:
    """Statistics as functions of one coefficient, the others minimised out.

    The projection set contains ``x`` when some value of the other
    coefficients is not rejected, so ``LC`` is minimised over them and the
    preliminary-set weight ``(q - K) / AR`` is maximised.
    """

    def __init__(self, md: _MinimumDistance, j: int, se: np.ndarray):
        self.md, self.j = md, j
        self.others = [i for i in range(md.p) if i != j]
        self.target = None if md.p == 1 else j
        self.scale = se[self.others]
        # start design for the other coefficients, in standard errors
        line = np.sinh(np.linspace(-6.0, 6.0, 81 if md.p == 2 else 9)) / 2.0
        mesh = np.meshgrid(*([line] * len(self.others)), indexing="ij")
        self.design = (
            np.column_stack([m.ravel() for m in mesh])
            if self.others
            else np.zeros((1, 0))
        )

    def conditional(self, x: np.ndarray) -> np.ndarray:
        """2SLS values of the other coefficients given each ``x``."""
        B, W = self.md.B, self.md.ZZ
        P = B[:, 1:][:, self.others]
        d = B[:, :1] - B[:, [1 + self.j]] * x[None, :]
        out: np.ndarray = np.linalg.solve(P.T @ W @ P, P.T @ W @ d).T
        return out

    def _value(self, crit: Criterion, x: np.ndarray, rest: np.ndarray) -> np.ndarray:
        full = np.empty((len(x), self.md.p))
        full[:, self.j] = x
        full[:, self.others] = rest
        return crit(*self.md.at(full, self.target))

    def best(
        self, crit: Criterion, x: Union[Sequence[float], np.ndarray]
    ) -> np.ndarray:
        """Minimum of ``crit(AR, K)`` over the other coefficients at each x."""
        xs = np.asarray(x, dtype=float)
        if not self.others:
            return self._value(crit, xs, np.empty((len(xs), 0)))
        if len(xs) > 32:
            return np.concatenate(
                [self.best(crit, xs[i : i + 32]) for i in range(0, len(xs), 32)]
            )
        center = self.conditional(xs)
        offsets = self.design * self.scale
        value: np.ndarray = np.full(len(xs), np.inf)
        spread = 1.0
        for step in range(16):
            rest = (center[:, None, :] + offsets[None] * spread).reshape(
                -1, len(self.others)
            )
            vals = self._value(crit, np.repeat(xs, len(offsets)), rest)
            vals = vals.reshape(len(xs), -1)
            i = np.argmin(vals, axis=1)
            rows = np.arange(len(xs))
            better = vals[rows, i] < value
            value = np.where(better, vals[rows, i], value)
            picked = rest.reshape(len(xs), -1, len(self.others))[rows, i]
            center = np.where(better[:, None], picked, center)
            if step == 0:
                # a local design, as wide as the gap left around the best point
                far = np.abs(offsets[i]).max(axis=1) / self.scale.min()
                local = np.linspace(-1.0, 1.0, 9 if len(self.others) == 1 else 5)
                mesh = np.meshgrid(*([local] * len(self.others)), indexing="ij")
                unit = np.column_stack([m.ravel() for m in mesh])
                offsets = unit * self.scale
                spread = float(0.3 + 0.2 * far.max())
            else:
                spread *= 0.4
        return value


def _one_coefficient(
    prof: _Profile,
    estimate: float,
    se: float,
    wald: Tuple[float, float],
    a: float,
    crit: float,
    alpha: float,
    gamma_min: float,
    grid: Optional[np.ndarray],
) -> Tuple[List[Tuple[float, float]], float]:
    """LC set and distortion cutoff of one coefficient."""
    chi = float(stats.chi2.ppf(1 - alpha, 1))
    points = _scan(estimate, se, 1201 if prof.md.p == 1 else 241)
    if grid is not None:
        points = grid

    def lc(ar: np.ndarray, k: np.ndarray) -> np.ndarray:
        return k + a * ar - crit

    def margin(ar: np.ndarray, k: np.ndarray) -> np.ndarray:
        # minus the largest weight at which the point is in the preliminary set
        return cast(np.ndarray, -(chi - k) / np.maximum(ar, 1e-300))

    values = prof.best(lc, points)
    if grid is None:
        sets = _level_set(lambda x: float(prof.best(lc, [x])[0]), points, values)
    else:
        edges = np.flatnonzero(np.diff(np.r_[0, (values <= 0).astype(int), 0]))
        sets = [
            (float(points[s]), float(points[e - 1]))
            for s, e in zip(edges[::2], edges[1::2])
        ]
    reach = 0.0
    sides = [points[points < wald[0]], points[points > wald[1]]]
    if grid is None:
        sides = [np.r_[sides[0], wald[0]], np.r_[wald[1], sides[1]]]
    for side in sides:
        if not len(side):
            continue
        vals = prof.best(margin, side)
        i = int(np.argmin(vals))
        reach = max(reach, float(-vals[i]))
        if grid is None:
            # the best point lies between the neighbours of the best grid point
            res = optimize.minimize_scalar(
                lambda x: float(prof.best(margin, [x])[0]),
                bounds=(side[max(i - 1, 0)], side[min(i + 1, len(side) - 1)]),
                method="bounded",
                options={"xatol": 1e-8 * se},
            )
            reach = max(reach, float(-res.fun))
    gamma = 0.0
    if reach > 0:
        gamma = 1.0 - alpha - lc_cdf(reach, chi, 1, prof.md.k - 1)
    return sets, float(max(gamma, gamma_min))


@records_call("twostep_weakiv")
def twostep_weakiv(
    data: pd.DataFrame,
    y: str,
    endog: Union[str, Sequence[str]],
    instruments: Union[str, Sequence[str]],
    covariates: Optional[Union[str, Sequence[str]]] = None,
    *,
    estimator: Literal["2sls", "md2s"] = "2sls",
    vce: Literal["robust", "iid", "cluster"] = "robust",
    cluster: Optional[str] = None,
    h0: Optional[Union[float, Sequence[float]]] = None,
    alpha: float = 0.05,
    gamma_min: float = 0.05,
    distortion: float = 0.10,
    small: bool = False,
    grid: Optional[Sequence[float]] = None,
) -> TwoStepWeakIVResult:
    """Two-step identification-robust confidence sets for IV (Andrews 2018).

    Reports, for each endogenous regressor, the Wald interval, the robust
    confidence set of the linear-combination (LC) test, and the distortion
    cutoff ``gamma_hat``, which says how much coverage the Wald interval may
    lose to weak instruments. Choosing between the two sets by ``gamma_hat``
    keeps the coverage at or above ``1 - alpha - distortion``; choosing by a
    first-stage F has no such bound when errors are not homoskedastic. The
    estimator of Stata ``twostepweakiv`` (SSC).

    Parameters
    ----------
    data : pd.DataFrame
        Estimation sample; rows with a missing value in a used column are
        dropped.
    y : str
        Outcome.
    endog : str or sequence of str
        Endogenous regressor(s). With several, each gets its own set by the
        refined projection of [@andrews2018valid]: the K statistic looks in
        the direction of one coefficient and the others are projected out.
    instruments : str or sequence of str
        Excluded instruments, at least as many as endogenous regressors.
    covariates : str or sequence of str, optional
        Included exogenous regressors. A constant is always added.
    estimator : {'2sls', 'md2s'}, default '2sls'
        Point estimate behind the Wald interval, and the weight of the K
        statistic: ``'2sls'`` with the 2SLS weight, or ``'md2s'``, two-step
        minimum distance with the efficient weight.
    vce : {'robust', 'iid', 'cluster'}, default 'robust'
        Variance of the reduced form. ``'robust'`` is also the default of the
        Stata command; ``cluster=`` selects ``'cluster'``.
    cluster : str, optional
        Cluster variable.
    h0 : float or sequence of float, optional
        Values at which to report the joint AR, K and LC tests (one per
        endogenous regressor, or one number for all).
    alpha : float, default 0.05
        One minus the confidence level.
    gamma_min : float, default 0.05
        Smallest distortion considered; it sets the weight ``a`` of the LC
        test. Larger values move weight from K to AR.
    distortion : float, default 0.10
        Coverage loss tolerated in the recommendation column: the Wald
        interval is recommended when ``gamma_hat`` is not above it.
    small : bool, default False
        Small-sample factors: ``N / (N - K)`` (``'robust'``, ``'iid'``) and
        ``G / (G - 1) * (N - 1) / (N - K)`` (``'cluster'``).
    grid : sequence of float, optional
        Evaluate the sets only at these values, as Stata's grid search does.
        By default the line is scanned far beyond the Wald interval and the
        ends are solved for, so an unbounded set has infinite ends.

    Returns
    -------
    TwoStepWeakIVResult
        ``.table``, ``.lc_sets``, ``.gamma_hat``, ``.joint``, ``.summary()``.

    Raises
    ------
    IdentificationFailure
        Fewer instruments than endogenous regressors, or collinear ones.
    DataInsufficient
        Too few rows or clusters.

    Notes
    -----
    All statistics are in minimum-distance form with the unrestricted
    reduced-form variance, as in ``twostepweakiv``; they agree with that
    command to its numerical precision. The Wald interval uses the same
    variance, so its standard error differs slightly from the one of
    ``sp.ivreg``, whose residuals come from the structural equation.

    Two differences from the command. Its ``a`` and critical value come from
    10^6 simulation draws and differ from the exact ones used here in the
    third digit (``a(0.05)`` for one regressor and three instruments: 0.2248
    against 0.2257). Its ``md2s`` point estimate weights by the first-step
    variance matrix, not by the inverse (version 1.0.02); here the efficient
    weight is used, so that Wald interval is not the same.

    ``gamma_hat`` is a supremum over the points outside the Wald interval.
    Stata takes it over its grid and can only come out lower. With one
    instrument per regressor the LC set is the Anderson-Rubin set.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> z = rng.normal(size=(400, 3)); u = rng.normal(size=400)
    >>> x = z @ [0.3, 0.2, 0.1] + u + rng.normal(size=400)
    >>> df = pd.DataFrame({'y': 0.5 * x + u, 'x': x,
    ...                    'z1': z[:, 0], 'z2': z[:, 1], 'z3': z[:, 2]})
    >>> res = sp.twostep_weakiv(df, 'y', 'x', ['z1', 'z2', 'z3'])
    >>> lo, hi = res.lc_sets['x'][0]
    >>> bool(lo < 0.5 < hi)
    True
    >>> res.table.loc['x', 'recommended'] in ('Wald', 'LC')
    True

    References
    ----------
    [@andrews2018valid]; [@andrews2016conditional]
    """
    who = "twostep_weakiv"
    endog_l = [endog] if isinstance(endog, str) else list(endog)
    inst = [instruments] if isinstance(instruments, str) else list(instruments)
    covs = (
        []
        if covariates is None
        else [covariates] if isinstance(covariates, str) else list(covariates)
    )
    if estimator not in ("2sls", "md2s"):
        raise MethodIncompatibility(
            f"{who}: estimator must be '2sls' or 'md2s'; got {estimator!r}."
        )
    if cluster is not None and vce == "robust":
        vce = "cluster"
    if vce not in ("robust", "iid", "cluster") or (vce == "cluster") != (
        cluster is not None
    ):
        raise MethodIncompatibility(
            f"{who}: vce must be 'robust', 'iid' or 'cluster', the last with "
            f"cluster=; got vce={vce!r}, cluster={cluster!r}.",
            recovery_hint="Pass cluster='column' for clustered tests.",
        )
    if not 0 < alpha < 1 or not 0 < gamma_min < 1 - alpha:
        raise MethodIncompatibility(
            f"{who}: alpha must lie in (0, 1) and gamma_min in (0, 1 - alpha); "
            f"got alpha={alpha!r}, gamma_min={gamma_min!r}."
        )
    if not gamma_min <= distortion < 1 - alpha:
        raise MethodIncompatibility(
            f"{who}: distortion must be at least gamma_min ({gamma_min:g}) and "
            f"below 1 - alpha; got {distortion!r}.",
            recovery_hint="The coverage bound holds for cutoffs no smaller than "
            "gamma_min; lower gamma_min for a tighter one.",
        )
    from .._input_validation import require_columns

    used = [y, *endog_l, *inst, *covs] + ([cluster] if cluster else [])
    require_columns(data, used, function=who)
    df = data[list(dict.fromkeys(used))].dropna()
    p, k, n = len(endog_l), len(inst), len(df)
    if k < p or p == 0:
        raise IdentificationFailure(
            f"{who}: {k} instruments for {p} endogenous regressors.",
            recovery_hint="Pass at least one excluded instrument per endogenous "
            "regressor.",
        )
    if n <= k + len(covs) + 1:
        raise DataInsufficient(
            f"{who}: {n} complete rows for {k + len(covs) + 1} reduced-form "
            "coefficients."
        )
    C = np.column_stack([np.ones(n), df[covs].to_numpy(dtype=float)])
    raw = df[[y, *endog_l, *inst]].to_numpy(dtype=float)
    part = raw - C @ _lstsq(C, raw, rcond=None)[0]
    Z = part[:, 1 + p :]
    sd = np.sqrt((Z**2).mean(axis=0))
    total = np.sqrt((raw[:, 1 + p :] ** 2).mean(axis=0))
    if (sd <= 1e-10 * np.maximum(total, 1e-300)).any() or (
        np.linalg.matrix_rank(Z / np.maximum(sd, 1e-300), tol=1e-8 * np.sqrt(n)) < k
    ):
        raise IdentificationFailure(
            f"{who}: the instruments are collinear given the covariates.",
            recovery_hint="Drop the redundant instruments.",
            diagnostics={"instruments": inst},
        )
    codes = None
    if cluster is not None:
        codes = pd.factorize(df[cluster])[0]
        if int(codes.max()) + 1 <= k:
            raise DataInsufficient(
                f"{who}: {int(codes.max()) + 1} clusters for {k} instruments; the "
                "variance of the reduced form is singular.",
                recovery_hint="Use fewer instruments, or vce='robust'.",
            )
    md = _MinimumDistance(
        part[:, 0],
        part[:, 1 : 1 + p],
        Z / sd,
        C.shape[1],
        vce,
        codes,
        bool(small),
        "efficient" if estimator == "md2s" else "2sls",
    )
    b, Vb = md.wald()
    se = np.sqrt(np.diag(Vb))
    z = float(stats.norm.ppf(1 - alpha / 2))
    a = lc_weight(alpha, gamma_min, 1, k - 1) if k > 1 else 0.0
    crit = (
        lc_critical(alpha, a, 1, k - 1)
        if k > 1
        else float(stats.chi2.ppf(1 - alpha, 1))
    )
    points = None if grid is None else np.sort(np.asarray(grid, dtype=float))
    rows, sets, cutoffs = [], {}, {}
    for j, name in enumerate(endog_l):
        wald = (float(b[j] - z * se[j]), float(b[j] + z * se[j]))
        s, g = _one_coefficient(
            _Profile(md, j, se),
            float(b[j]),
            float(se[j]),
            wald,
            a,
            crit,
            alpha,
            gamma_min,
            points,
        )
        sets[name], cutoffs[name] = s, g
        lo, hi = (s[0][0], s[-1][1]) if s else (np.nan, np.nan)
        use_wald = g <= distortion
        rows.append(
            {
                "estimate": float(b[j]),
                "se": float(se[j]),
                "wald_lower": wald[0],
                "wald_upper": wald[1],
                "lc_lower": lo,
                "lc_upper": hi,
                "lc_pieces": len(s),
                "gamma_hat": g,
                "recommended": "Wald" if use_wald else "LC",
                "ci_lower": wald[0] if use_wald else lo,
                "ci_upper": wald[1] if use_wald else hi,
            }
        )
    joint = None
    if h0 is not None:
        null = np.atleast_1d(np.asarray(h0, dtype=float))
        null = np.repeat(null, p) if null.size == 1 else null
        if null.size != p:
            raise MethodIncompatibility(
                f"{who}: h0 has {null.size} values for {p} endogenous regressors."
            )
        ar, kk = (float(v[0]) for v in md.at(null))
        aj = lc_weight(alpha, gamma_min, p, k - p) if k > p else 0.0
        joint = {
            "ar": ar,
            "ar_df": k,
            "ar_pvalue": float(stats.chi2.sf(ar, k)),
            "k": kk,
            "k_df": p,
            "k_pvalue": float(stats.chi2.sf(kk, p)),
            "lc": kk + aj * ar,
            "lc_weight": aj,
            "lc_critical_value": (
                lc_critical(alpha, aj, p, k - p)
                if k > p
                else float(stats.chi2.ppf(1 - alpha, p))
            ),
            "lc_pvalue": 1.0 - lc_cdf(aj, kk + aj * ar, p, k - p),
        }
    return TwoStepWeakIVResult(
        table=pd.DataFrame(rows, index=pd.Index(endog_l, name="term")),
        lc_sets=sets,
        gamma_hat=cutoffs,
        weight=a,
        critical_value=crit,
        alpha=float(alpha),
        gamma_min=float(gamma_min),
        distortion=float(distortion),
        joint=joint,
        diagnostics={
            "estimator": estimator,
            "vce": vce,
            "n_obs": n,
            "n_instruments": k,
            "n_clusters": None if codes is None else int(codes.max()) + 1,
            "small": bool(small),
        },
    )
