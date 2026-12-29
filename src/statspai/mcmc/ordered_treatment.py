"""
Ordered treatment with selection on unobservables:
``sp.bayes_ordered_treatment``.

Two latent equations with correlated normal errors. The treatment is an
ordered probit; the outcome is an ordered probit (a probit when it has two
categories) or a normal regression in which every treatment level has its own
effect. The likelihood is evaluated exactly, as probabilities of rectangles of
the bivariate normal distribution, so no latent data are simulated.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import special

from .._frame_input import accepts_frames
from ..core._linalg import lstsq as _lstsq
from ..core._linalg import matrix_rank as _matrix_rank
from ..exceptions import DataInsufficient, MethodIncompatibility
from ..output._lineage import records_provenance
from . import _models as M
from ._chains import ChainRun
from ._core import check_mcmc_args, is_default, note_default_prior, refuse_idle
from ._run_model import run_model
from .custom import _warn_mixing
from .regress import BayesRegressResult, _ordered_codes

__all__ = ["bayes_ordered_treatment", "BayesOrderedTreatmentResult"]

_FN = "sp.bayes_ordered_treatment"
_BIG = 38.0
_NODE, _WEIGHT = np.polynomial.legendre.leggauss(40)
_ARC_NODE, _ARC_WEIGHT = np.polynomial.legendre.leggauss(20)


def log_rectangle(
    a1: np.ndarray, b1: np.ndarray, a2: np.ndarray, b2: np.ndarray, rho: float
) -> np.ndarray:
    """Log probability that a standard bivariate normal pair with correlation
    ``rho`` falls into ``(a1, b1] x (a2, b2]``."""
    from ..regression._bivariate_normal import binormal_cdf

    if abs(rho) < 0.925:
        # independence plus the integral of the density over the correlation,
        # the four corners in one pass; 20 nodes reach rounding error here
        top = np.arcsin(rho)
        theta = 0.5 * top * (1.0 + _ARC_NODE)
        sin, half = np.sin(theta), 0.5 / np.cos(theta) ** 2
        val = (special.ndtr(b1) - special.ndtr(a1)) * (
            special.ndtr(b2) - special.ndtr(a2)
        )
        scale = 0.25 * top / np.pi * _ARC_WEIGHT
        for h, k, sign in ((b1, b2, 1), (a1, b2, -1), (b1, a2, -1), (a1, a2, 1)):
            e = np.multiply.outer(h * h + k * k, -half)
            e += np.multiply.outer(2.0 * h * k, half * sin)
            val += sign * (np.exp(e) @ scale)
    else:
        val = (
            binormal_cdf(b1, b2, rho)
            - binormal_cdf(a1, b2, rho)
            - binormal_cdf(b1, a2, rho)
            + binormal_cdf(a1, a2, rho)
        )
    small = val < 1e-9
    if np.any(small):
        # the four terms cancel: integrate the conditional probability
        lo, hi = np.maximum(a1[small], -_BIG), np.minimum(b1[small], _BIG)
        c, d = a2[small], b2[small]
        root = np.sqrt(1.0 - rho * rho)
        # the mass sits near the point of the interval closest to the mode of
        # the joint density over the rectangle
        near = np.clip(rho * np.clip(0.0, c, d), lo, hi)
        lo, hi = np.maximum(lo, near - 9.0), np.minimum(hi, near + 9.0)
        u = 0.5 * (lo + hi)[:, None] + 0.5 * (hi - lo)[:, None] * _NODE
        inner = M._log_diff_ndtr(
            (c[:, None] - rho * u) / root, (d[:, None] - rho * u) / root
        )
        t = inner - 0.5 * u * u - 0.5 * np.log(2.0 * np.pi)
        fixed = special.logsumexp(t, axis=1, b=_WEIGHT) + np.log(0.5 * (hi - lo))
        out = np.empty_like(val)
        out[~small] = np.log(val[~small])
        out[small] = fixed
        return np.asarray(out)
    return np.asarray(np.log(val))


class _OrderedTreatment(M._RWModel):
    name = "ordered_treatment"
    no_design = True

    def __init__(
        self,
        y: np.ndarray,
        d: np.ndarray,
        Xy: np.ndarray,
        Xd: np.ndarray,
        labels: Dict[str, Any],
        ordered: bool,
        prior_var: float,
        cut_var: float,
        sigma2_prior: Tuple[float, float],
        tune: Optional[float],
    ) -> None:
        self.ordered = ordered
        self.S = int(d.max()) + 1
        self.J = int(y.max()) + 1 if ordered else 0
        self.d, self.yi = d, y.astype(int) if ordered else y
        self.dummies = np.eye(self.S)[:, 1:]
        full = np.column_stack([Xy, self.dummies[d]])
        self.Xy, self.Xd = Xy, Xd
        self.ky, self.kd = full.shape[1], Xd.shape[1]
        names = labels["outcome"] + labels["treatment"]
        X = np.zeros((len(d), len(names)))  # only the number of columns is used
        super().__init__(y, X, names, 0.0, prior_var, tune)
        self.full = full
        self.mean_y, self.mean_d = full.mean(axis=0), Xd.mean(axis=0)
        self.cy, self.cd = full - self.mean_y, Xd - self.mean_d
        self.V, self.Vc = float(prior_var), float(cut_var)
        self.a0, self.d0 = sigma2_prior
        self.my = self.J - 1 if ordered else 1  # cutpoints, or the intercept
        self.md = self.S - 1
        tail = (
            [f"{labels['y']}:cut{j + 1}" for j in range(self.my)]
            if ordered
            else [f"{labels['y']}:Intercept"]
        )
        tail += [f"{labels['d']}:cut{j + 1}" for j in range(self.md)]
        tail += ["rho"] + ([] if ordered else ["sigma2"])
        self.aux_names = tail
        self._u0: Optional[np.ndarray] = None

    # -- scales ------------------------------------------------------------
    # u: slopes; cutpoints of the centred index as first value and log gaps
    # (or the intercept of the centred index); atanh(rho); log sigma2
    def _split(self, th: np.ndarray) -> Tuple[np.ndarray, ...]:
        k, p = self.k, self.k + self.my + self.md
        return (
            th[..., : self.ky],
            th[..., self.ky : k],
            th[..., k : k + self.my],
            th[..., k + self.my : p],
            th[..., p:],
        )

    @staticmethod
    def _gaps(c: np.ndarray) -> np.ndarray:
        return np.concatenate([c[..., :1], np.log(np.diff(c, axis=-1))], axis=-1)

    @staticmethod
    def _cuts(g: np.ndarray) -> np.ndarray:
        return np.cumsum(
            np.concatenate([g[..., :1], np.exp(g[..., 1:])], axis=-1), axis=-1
        )

    def to_u(self, draws: np.ndarray) -> np.ndarray:
        by, bd, cy, cd, rest = self._split(np.asarray(draws, dtype=float))
        sy = (by @ self.mean_y)[..., None]
        sd = (bd @ self.mean_d)[..., None]
        tail = np.arctanh(rest[..., :1])
        if not self.ordered:
            tail = np.concatenate([tail, np.log(rest[..., 1:])], axis=-1)
        mid = self._gaps(cy - sy) if self.ordered else cy + sy
        return np.concatenate([by, bd, mid, self._gaps(cd - sd), tail], axis=-1)

    def from_u(self, u: np.ndarray) -> np.ndarray:
        by, bd, gy, gd, rest = self._split(np.asarray(u, dtype=float))
        sy = (by @ self.mean_y)[..., None]
        sd = (bd @ self.mean_d)[..., None]
        tail = np.tanh(rest[..., :1])
        if not self.ordered:
            tail = np.concatenate([tail, np.exp(rest[..., 1:])], axis=-1)
        mid = self._cuts(gy) + sy if self.ordered else gy - sy
        return np.concatenate([by, bd, mid, self._cuts(gd) + sd, tail], axis=-1)

    # -- densities ---------------------------------------------------------
    def log_prior(self, theta: np.ndarray) -> float:
        by, bd, cy, cd, rest = self._split(theta)

        def normal(v: np.ndarray, var: float) -> float:
            return float(
                -0.5 * (v @ v) / var - 0.5 * v.size * np.log(2.0 * np.pi * var)
            )

        val = normal(by, self.V) + normal(bd, self.V) - np.log(2.0)
        # independent normals given that they are in increasing order
        val += normal(cy, self.Vc) + (
            special.gammaln(self.my + 1) if self.ordered else 0.0
        )
        val += normal(cd, self.Vc) + special.gammaln(self.md + 1)
        if not self.ordered:
            a, b, s2 = 0.5 * self.a0, 0.5 * self.d0, rest[1]
            val += a * np.log(b) - special.gammaln(a) - (a + 1) * np.log(s2) - b / s2
        return float(val)

    def log_jac(self, u: np.ndarray) -> float:
        _, _, gy, gd, rest = self._split(u)
        val = float(gd[1:].sum()) - 2.0 * (
            np.logaddexp(rest[0], -rest[0]) - np.log(2.0)
        )
        val += float(gy[1:].sum()) if self.ordered else float(rest[1])
        return float(val)

    def log_kernel(self, u: np.ndarray) -> float:
        if np.max(np.abs(u)) > 700.0 or abs(u[self.k + self.my + self.md]) > 8.0:
            return float("-inf")
        val = self.log_lik_u(u).sum() + self.log_prior(self.from_u(u)) + self.log_jac(u)
        return float(val) if np.isfinite(val) else -np.inf

    def log_lik_u(self, u: np.ndarray) -> np.ndarray:
        by, bd, gy, gd, rest = self._split(u)
        rho = float(np.tanh(rest[0]))
        cd = np.concatenate([[-_BIG], self._cuts(gd), [_BIG]])
        ed = self.cd @ bd
        lo, hi = cd[self.d] - ed, cd[self.d + 1] - ed
        ey = self.cy @ by
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            if self.ordered:
                cy = np.concatenate([[-_BIG], self._cuts(gy), [_BIG]])
                a, b = cy[self.yi] - ey, cy[self.yi + 1] - ey
                return log_rectangle(
                    np.clip(lo, -_BIG, _BIG),
                    np.clip(hi, -_BIG, _BIG),
                    np.clip(a, -_BIG, _BIG),
                    np.clip(b, -_BIG, _BIG),
                    rho,
                )
            sig = float(np.exp(0.5 * rest[1]))
            e = (self.y - gy[0] - ey) / sig
            root = np.sqrt(1.0 - rho * rho)
            inner = M._log_diff_ndtr((lo - rho * e) / root, (hi - rho * e) / root)
            return np.asarray(inner - 0.5 * e * e - np.log(sig * np.sqrt(2 * np.pi)))

    def log_lik(self, theta: np.ndarray) -> float:
        return float(self.log_lik_u(self.to_u(theta)).sum())

    def start_u(self) -> np.ndarray:
        if self._u0 is not None:
            return self._u0

        def cuts(v: np.ndarray, m: int) -> np.ndarray:
            p = np.cumsum(np.bincount(v, minlength=m + 1))[:-1] / v.size
            return self._gaps(special.ndtri(p))

        def slopes(z: np.ndarray, x: np.ndarray) -> np.ndarray:
            return np.asarray(_lstsq(x, z - z.mean(), rcond=None)[0])

        def scores(v: np.ndarray, m: int) -> np.ndarray:
            p = np.bincount(v, minlength=m + 1) / v.size
            return np.asarray(special.ndtri(np.cumsum(p) - 0.5 * p)[v])

        bd = slopes(scores(self.d, self.md), self.cd)
        if self.ordered:
            by = slopes(scores(self.yi, self.my), self.cy)
            mid, tail = cuts(self.yi, self.my), [0.0]
        else:
            by = slopes(self.y, self.cy)
            e = self.y - self.y.mean() - self.cy @ by
            mid, tail = np.array([self.y.mean()]), [0.0, np.log(e @ e / e.size)]
        self._u0 = np.concatenate([by, bd, mid, cuts(self.d, self.md), tail])
        return self._u0

    # -- effects -----------------------------------------------------------
    def outcome(self, draws: np.ndarray, level: int, X: np.ndarray) -> np.ndarray:
        """Average over the rows of ``X`` of the outcome distribution with the
        treatment set to ``level``: probabilities (draws x categories), or the
        mean (draws x 1)."""
        rows = np.column_stack([X, np.tile(self.dummies[level], (len(X), 1))])
        by, _, cy, _, _ = self._split(draws)
        eta = by @ rows.T
        if not self.ordered:
            return np.asarray(cy + eta.mean(axis=1, keepdims=True))
        cdf = special.ndtr(cy[:, :, None] - eta[:, None, :]).mean(axis=2)
        full = np.column_stack([np.zeros(len(cdf)), cdf, np.ones(len(cdf))])
        return np.asarray(np.diff(full, axis=1))


class BayesOrderedTreatmentResult(BayesRegressResult):
    """Posterior of :func:`bayes_ordered_treatment`.

    A :class:`BayesRegressResult` whose ``effects()`` gives the average
    effects of the treatment levels on the outcome.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> z = rng.normal(size=200)
    >>> u = rng.normal(size=200)
    >>> d = np.digitize(z + u, [-0.5, 0.7])
    >>> y = np.digitize(0.6 * d + 0.5 * u + rng.normal(size=200), [0.0, 1.0])
    >>> df = pd.DataFrame({"y": y, "d": d, "z": z})
    >>> fit = sp.bayes_ordered_treatment("y ~ 1", "d ~ z", df, draws=500,
    ...                                  burnin=100, seed=1)
    >>> isinstance(fit, sp.BayesOrderedTreatmentResult)
    True
    >>> fit.effects().shape[0]   # two contrasts for three outcome categories
    6
    """

    _citation_keys = ("chib2000bayesian", "metropolis1953equation")

    def _labels(self) -> Dict[str, Any]:
        return dict(self._extras["labels"])

    def outcome_distribution(self, level: Any = None) -> pd.DataFrame:
        """Average distribution (or mean) of the outcome at each treatment
        level, in the sample; posterior mean and credible interval."""
        lab = self._labels()
        out = []
        for s, name in enumerate(lab["levels"]):
            if level is None or name == level:
                v = self._model.outcome(self.draws.to_numpy(), s, self._model.Xy)
                out.append(self._frame_of(v, {"treatment": name}))
        if not out:
            raise MethodIncompatibility(
                f"outcome_distribution: no treatment level {level!r}; have "
                f"{lab['levels']}."
            )
        return pd.concat(out, ignore_index=True)

    def effects(self, base: Any = None) -> pd.DataFrame:
        """Average effects of moving everybody from level ``base`` (default
        the lowest) to each other level: on the probability of every outcome
        category, or on the mean of a continuous outcome."""
        lab = self._labels()
        base = lab["levels"][0] if base is None else base
        if base not in lab["levels"]:
            raise MethodIncompatibility(
                f"effects: no treatment level {base!r}; have {lab['levels']}."
            )
        arr = self.draws.to_numpy()
        ref = self._model.outcome(arr, lab["levels"].index(base), self._model.Xy)
        out = []
        for s, name in enumerate(lab["levels"]):
            if name == base:
                continue
            v = self._model.outcome(arr, s, self._model.Xy) - ref
            out.append(self._frame_of(v, {"treatment": name, "base": base}))
        return pd.concat(out, ignore_index=True)

    def _frame_of(self, v: np.ndarray, head: Dict[str, Any]) -> pd.DataFrame:
        a = 0.5 * (1.0 - self.level)
        q = np.quantile(v, [a, 0.5, 1.0 - a], axis=0)
        cats = self._labels()["categories"]
        out = pd.DataFrame(
            {
                "outcome": cats if cats is not None else ["mean"],
                "estimate": v.mean(axis=0),
                "std_error": v.std(axis=0, ddof=1),
                "lower": q[0],
                "median": q[1],
                "upper": q[2],
                "prob_positive": (v > 0).mean(axis=0),
            }
        )
        for i, (k, val) in enumerate(head.items()):
            out.insert(i, k, val)
        return out

    def log_lik(
        self, data: Optional[pd.DataFrame] = None, index: Optional[Any] = None
    ) -> np.ndarray:
        """Pointwise log-likelihood of treatment and outcome together, one
        row per draw, for :func:`statspai.loo` and :func:`statspai.waic`."""
        if data is not None:
            raise MethodIncompatibility(
                "log_lik: only the estimation sample is available for this model.",
                recovery_hint="Call log_lik() without data.",
            )
        arr = self.draws.to_numpy()
        u = self._model.to_u(arr if index is None else arr[index])
        return np.stack([self._model.log_lik_u(v) for v in u])


def _design(formula: str, data: pd.DataFrame) -> Tuple[pd.Series, pd.DataFrame]:
    from ..core.utils import create_design_matrices

    left = formula.split("~")[0].strip()
    if formula.count("~") != 1 or left not in data.columns:
        raise MethodIncompatibility(
            f"{_FN}: cannot read the formula {formula!r}.",
            recovery_hint="Write 'y ~ x1 + x2' with the left side a column of data.",
        )
    # a numeric stand-in: the outcome may be text
    stand = data.assign(**{left: 0.0})
    right = formula.split("~")[1].strip()
    if right in ("1", ""):
        X = pd.DataFrame(index=data.index)
        return data[left], X
    _, X = create_design_matrices(formula, stand)
    return data[left], X[[c for c in X.columns if c != "Intercept"]]


@accepts_frames
@records_provenance("sp.bayes_ordered_treatment", record_defaults=("seed",))
def bayes_ordered_treatment(
    formula: str,
    treat_formula: str,
    data: pd.DataFrame,
    *,
    outcome_model: str = "ordered",
    prior_var: Optional[float] = None,
    cut_prior_var: float = 100.0,
    sigma2_prior: Tuple[float, float] = (0.01, 0.01),
    draws: int = 5000,
    burnin: int = 1000,
    thin: int = 1,
    chains: int = 1,
    seed: Optional[int] = None,
    level: float = 0.95,
    tune: Optional[float] = None,
    inits: Any = None,
    continue_from: Optional[BayesOrderedTreatmentResult] = None,
    verbose: bool = False,
    keep_burnin: bool = False,
) -> BayesOrderedTreatmentResult:
    """Effects of an ordered treatment chosen on unobservables.

    ``d* = w'g + v`` gives the treatment level through cutpoints and ``y* =
    x'b + delta_d + e`` the outcome, with ``(v, e)`` bivariate normal with
    correlation ``rho``. With ``rho = 0`` the treatment is exogenous and the
    two equations separate.

    Parameters
    ----------
    formula : str
        Outcome equation, ``"y ~ x1 + x2"``, without the treatment: an
        indicator for every level above the lowest is added. ``"y ~ 1"`` has
        no regressor.
    treat_formula : str
        Treatment equation, ``"d ~ x1 + z"``. At least one regressor should
        be excluded from the outcome equation; without one, ``rho`` is identified by
        functional
        form only and a warning says so.
    data : pd.DataFrame
        Rows with a missing value in either equation are dropped.
    outcome_model : {'ordered', 'normal'}, default 'ordered'
        ``'ordered'``: ordered probit, a probit for two categories.
        ``'normal'``: a continuous outcome with error variance ``sigma2``.
    prior_var : float, optional
        Variance of the independent N(0, prior_var) priors of the slopes and
        treatment effects. Default 100.
    cut_prior_var : float, default 100
        The cutpoints are independent N(0, cut_prior_var) restricted to
        increasing order; also the prior variance of the intercept of a
        continuous outcome.
    sigma2_prior : (alpha0, delta0), default (0.01, 0.01)
        ``sigma2 ~ InvGamma(alpha0 / 2, delta0 / 2)`` (continuous outcome).
    draws, burnin, thin, chains, seed, level, tune, inits, continue_from, \
verbose, keep_burnin
        As in :func:`statspai.bayes_regress`. Draws are nearly independent,
        so a few thousand are enough.

    Returns
    -------
    BayesOrderedTreatmentResult
        ``effects()`` for the average treatment effects. ``rho`` has a
        uniform prior on (-1, 1).

    Notes
    -----
    The likelihood is that of Stata ``eoprobit y x, entreat(d = x z,
    nointeract nocutsinteract)`` and ``eregress y x, entreat(d = x z,
    nointeract)``. Without these options Stata fits slopes, and for an
    ordered outcome cutpoints, of their own for every treatment level.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> z, u = rng.normal(size=300), rng.normal(size=300)
    >>> d = np.digitize(z + u, [-0.5, 0.7])
    >>> y = np.digitize(0.6 * d + 0.5 * u + rng.normal(size=300), [0.0, 1.0])
    >>> df = pd.DataFrame({"y": y, "d": d, "z": z})
    >>> fit = sp.bayes_ordered_treatment("y ~ 1", "d ~ z", df, draws=500,
    ...                                  burnin=100, seed=1)
    >>> bool(fit.params["rho"] > 0)
    True

    References
    ----------
    chib2000bayesian
    """
    check_mcmc_args(draws, burnin, thin, chains)
    ctl = ChainRun(
        "bayes_ordered_treatment",
        inits=inits,
        continue_from=continue_from,
        verbose=verbose,
        keep_burnin=keep_burnin,
    )
    if outcome_model not in ("ordered", "normal"):
        raise MethodIncompatibility(
            f"{_FN}: outcome_model must be 'ordered' or 'normal'; got "
            f"{outcome_model!r}.",
            recovery_hint="Use 'normal' for a continuous outcome.",
        )
    refuse_idle(
        "bayes_ordered_treatment",
        {
            "sigma2_prior": (
                outcome_model != "normal"
                and not is_default(sigma2_prior, (0.01, 0.01)),
                "outcome_model='normal'",
            )
        },
    )
    pv = 100.0 if prior_var is None else float(prior_var)
    s0 = tuple(float(v) for v in sigma2_prior)
    if not (pv > 0 and cut_prior_var > 0 and len(s0) == 2 and min(s0) > 0):
        raise MethodIncompatibility(f"{_FN}: the prior variances must be positive.")
    # numbered rows: the two designs are matched to each other by label
    data = data.reset_index(drop=True)
    y_s, Xy = _design(formula, data)
    d_s, Xd = _design(treat_formula, data)
    y_name, d_name = str(y_s.name), str(d_s.name)
    if y_name == d_name:
        raise MethodIncompatibility(
            f"{_FN}: outcome and treatment are one column.",
            recovery_hint="Name the two columns on the left of the two formulas.",
        )
    used = {c.strip() for c in formula.split("~")[1].replace("*", "+").split("+")}
    if d_name in used:
        raise MethodIncompatibility(
            f"{_FN}: {d_name!r} enters the outcome equation by itself; leave it out of "
            "formula=.",
            recovery_hint="An indicator for every treatment level is added for you.",
        )
    ok = data.index.isin(Xy.index) & data.index.isin(Xd.index)
    if len(Xy) == len(data) == len(Xd):
        ok = np.ones(len(data), dtype=bool)
    ok &= y_s.notna().to_numpy() & d_s.notna().to_numpy()
    keep = data.index[ok]
    if not ok.all():
        y_s, d_s = y_s[ok], d_s[ok]
        Xy, Xd = Xy.loc[keep], Xd.loc[keep]
    codes, levels = _ordered_codes(d_s, function="bayes_ordered_treatment")
    d = codes.astype(int)
    cats: Optional[List[Any]] = None
    if outcome_model == "ordered":
        y, cats = _ordered_codes(y_s, function="bayes_ordered_treatment")
    else:
        y = y_s.to_numpy(dtype=float)
        if np.ptp(y) == 0:
            raise DataInsufficient(
                f"{_FN}: the outcome does not vary.",
                recovery_hint="Check the outcome column.",
            )
    for what, lv in ((d_name, levels), (y_name, cats)):
        if lv is not None and not 2 <= len(lv) <= 12:
            raise DataInsufficient(
                f"{_FN}: {what!r} has {len(lv)} categories; needs 2 to 12.",
                recovery_hint="Group the values, or use outcome_model='normal' for a "
                "continuous outcome.",
            )
    xy, xd = Xy.to_numpy(dtype=float), Xd.to_numpy(dtype=float)
    full = np.column_stack([np.ones(len(d)), xy, np.eye(len(levels))[d][:, 1:]])
    if _matrix_rank(full) < full.shape[1] or _matrix_rank(
        np.column_stack([np.ones(len(d)), xd])
    ) < (xd.shape[1] + 1):
        raise MethodIncompatibility(
            f"{_FN}: the regressors of an equation are collinear.",
            recovery_hint="Drop the redundant column.",
        )
    if xd.shape[1] == 0:
        raise MethodIncompatibility(
            f"{_FN}: the treatment equation has no regressor.",
            recovery_hint="Add an instrument, 'd ~ z'.",
        )
    labels = {
        "outcome": [f"{y_name}:{c}" for c in Xy.columns]
        + [f"{y_name}:{d_name}[{v}]" for v in levels[1:]],
        "treatment": [f"{d_name}:{c}" for c in Xd.columns],
        "y": y_name,
        "d": d_name,
    }
    mdl = _OrderedTreatment(
        np.asarray(y, dtype=float),
        d,
        xy,
        xd,
        labels,
        outcome_model == "ordered",
        pv,
        float(cut_prior_var),
        (s0[0], s0[1]),
        tune,
    )
    text: Dict[str, Any] = {
        "slopes": f"N(0, {pv:g})",
        "cutpoints": f"N(0, {cut_prior_var:g}) in increasing order",
        "rho": "uniform(-1, 1)",
    }
    if outcome_model == "normal":
        text["sigma2"] = f"InvGamma({s0[0] / 2:g}, {s0[1] / 2:g})"
    excluded = [c for c in Xd.columns if c not in Xy.columns]
    res: BayesOrderedTreatmentResult = run_model(
        ctl,
        mdl,
        {
            "y": mdl.y,
            "d": d.astype(float),
            "Xy": xy,
            "Xd": xd,
            "settings": [outcome_model, str(text), str(tune)],
        },
        cls=BayesOrderedTreatmentResult,
        model="ordered_treatment",
        formula=f"{formula}; {treat_formula}",
        prior=text,
        info={"outcome_model": outcome_model, "excluded": excluded},
        draws=draws,
        burnin=burnin,
        thin=thin,
        chains=chains,
        seed=seed,
        level=level,
        default_burnin=1000,
    )
    res._extras["labels"] = {"levels": list(levels), "categories": cats}
    _warn_mixing(res, "rwm")
    if not excluded:
        import warnings

        from ..exceptions import AssumptionWarning

        note = (
            "no regressor of the treatment equation is excluded from the outcome "
            "equation; rho and the effects rest on the normality of the errors alone"
        )
        res.diagnostics_info["warnings"].append(note)
        warnings.warn(f"{_FN}: {note}.", AssumptionWarning, stacklevel=2)
    if prior_var is None:
        k = mdl.k
        note_default_prior(
            res.diagnostics_info["warnings"],
            mdl.xnames,
            res.params.to_numpy()[:k],
            res.std_errors.to_numpy()[:k],
            np.zeros(k),
            np.full(k, np.sqrt(pv)),
            advice="Set prior_var= to match the scale of these regressors, or "
            "rescale them.",
            stacklevel=3,
        )
    return res
