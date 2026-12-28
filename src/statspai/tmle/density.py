"""Conditional densities from regression learners (``sp.conditional_density``).

Two constructions turn any learner into an estimate of ``f(a | x)``:

* pooled hazards: cut ``a`` into bins, estimate the probability that ``a``
  falls in a bin given that it lies in no lower one, and multiply up
  ([@diaz2011super]; with the highly adaptive lasso as the learner this is
  the estimator of R ``haldensify``, [@hejazi2022haldensify]);
* location-scale: regress ``a`` on ``x``, scale the residuals, and smooth
  their distribution with a kernel (R ``sl3::Lrnr_density_semiparametric``).
"""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .._aliases import accepts_aliases
from .._input_validation import check_columns, weight_rule
from ..core._covariates import _expand_test_frame, expand_covariate_list
from ..exceptions import DataInsufficient, MethodIncompatibility
from . import _fluctuation as fl

__all__ = ["conditional_density", "ConditionalDensity"]

_FN = "conditional_density"


# two numbers closer than this share of the range are the same number
ROUNDING = 1e-10


class _Hazards:
    """``f(a | x)`` as a product of discrete hazards on fixed bins."""

    def __init__(
        self,
        a: np.ndarray,
        X: np.ndarray,
        w: Optional[np.ndarray],
        breaks: np.ndarray,
        learner: Any,
        smooth: bool,
        seed: int,
    ) -> None:
        self.breaks, self.smooth = breaks, smooth
        K = len(breaks) - 1
        self.K = K
        self.tiny = ROUNDING * float(breaks[-1] - breaks[0])
        cell = self._cell(a)
        # unit i is at risk in bins 0..cell[i]; the last bin has hazard one
        stay = np.minimum(cell + 1, K - 1)
        unit = np.repeat(np.arange(len(a)), stay)
        first = np.repeat(np.cumsum(stay) - stay, stay)
        bins = np.arange(len(unit)) - first
        event = (cell[unit] == bins).astype(float)
        self.mid = (breaks[:-1] + breaks[1:]) / 2
        folds = fl.draw_folds(len(a), 5, seed, function=_FN)
        self.predict = fl.fit_learner(
            learner,
            self._design(X[unit], bins),
            event,
            None if w is None else w[unit],
            "classification",
            seed,
            function=_FN,
            # the rows of one unit stay in one fold of a Super Learner
            fold_indices=None if folds is None else folds[unit],
        )

    def _cell(self, a: np.ndarray) -> np.ndarray:
        """Bin of ``a``; a value at a limit up to rounding is at the limit."""
        at = np.searchsorted(self.breaks, a + self.tiny, side="right") - 1
        return np.asarray(np.clip(at, 0, self.K - 1))

    def _design(self, X: np.ndarray, bins: np.ndarray) -> np.ndarray:
        """Bin as a number (for trees), as indicators (for a logit), and x."""
        hot = (bins[:, None] == np.arange(1, self.K - 1)).astype(float)
        return np.column_stack([self.mid[bins], hot, X])

    def masses(self, X: np.ndarray) -> np.ndarray:
        """``P(bin | x)``, one row per row of ``X``."""
        n, K = len(X), self.K
        bins = np.tile(np.arange(K - 1), n)
        h = self.predict(self._design(np.repeat(X, K - 1, axis=0), bins))
        h = np.clip(h.reshape(n, K - 1), 1e-6, 1 - 1e-6)
        alive = np.cumprod(np.column_stack([np.ones(n), 1 - h]), axis=1)
        return np.asarray(alive * np.column_stack([h, np.ones(n)]))

    def density(self, X: np.ndarray, at: Sequence[np.ndarray]) -> List[np.ndarray]:
        P = self.masses(X)
        b, rows = self.breaks, np.arange(len(X))
        slope = P / np.diff(b)
        if self.smooth:
            from scipy.interpolate import PchipInterpolator

            cdf = np.column_stack([np.zeros(len(X)), np.cumsum(P, axis=1)])
            curve = PchipInterpolator(b, cdf, axis=1).derivative().c
        out = []
        for a in at:
            j = self._cell(a)
            inside = (a >= b[0] - self.tiny) & (a <= b[-1] + self.tiny)
            if self.smooth:
                t = a - b[j]
                f = (curve[0, j, rows] * t + curve[1, j, rows]) * t + curve[2, j, rows]
                # the cubic may be flat at a limit: a tenth of the histogram
                # keeps the density positive, and the total at one
                f = 0.9 * np.maximum(f, 0.0) + 0.1 * slope[rows, j]
            else:
                f = slope[rows, j]
            out.append(np.where(inside, f, 0.0))
        return out


class _LocationScale:
    """``f((a - m(x)) / s(x)) / s(x)`` with a Gaussian kernel for ``f``."""

    def __init__(
        self,
        a: np.ndarray,
        X: np.ndarray,
        w: Optional[np.ndarray],
        learner: Any,
        scale_learner: Any,
        seed: int,
    ) -> None:
        self.mean = fl.fit_learner(learner, X, a, w, "regression", seed, function=_FN)
        e = a - self.mean(X)
        total = float(np.average(e**2, weights=w))
        if not total > 1e-20 * max(float(np.mean(a**2)), 1e-300):
            raise MethodIncompatibility(
                f"{_FN}: the mean model fits the variable without error.",
                recovery_hint="Use method='hazard', or a less flexible learner.",
            )
        self.floor = 0.05 * total
        self.var: Any = None
        if scale_learner is not None:
            self.var = fl.fit_learner(
                scale_learner, X, e**2, w, "regression", seed, function=_FN
            )
        else:
            self.sd = float(np.sqrt(total))
        r = np.sort(e / self._scale(X)) if w is None else e / self._scale(X)
        self.r = r
        self.w = np.full(len(r), 1 / len(r)) if w is None else w / w.sum()
        q = np.quantile(r, [0.25, 0.75])
        spread = min(float(np.std(r, ddof=1)), float(q[1] - q[0]) / 1.34)
        spread = spread if spread > 0 else float(np.std(r, ddof=1))
        self.h = 0.9 * spread * len(r) ** -0.2  # Silverman's rule, R bw.nrd0

    def _scale(self, X: np.ndarray) -> np.ndarray:
        if self.var is None:
            return np.full(len(X), self.sd)
        return np.asarray(np.sqrt(np.maximum(self.var(X), self.floor)))

    def density(self, X: np.ndarray, at: Sequence[np.ndarray]) -> List[np.ndarray]:
        m, s = self.mean(X), self._scale(X)
        out = []
        for a in at:
            u = (a - m) / s
            if len(u) > 4096:  # 4,096 points: interpolation error about 1e-6
                grid = np.linspace(u.min(), u.max(), 4096)
                f = np.interp(u, grid, self._kernel(grid))
            else:
                f = self._kernel(u)
            out.append(f / s)
        return out

    def _kernel(self, u: np.ndarray) -> np.ndarray:
        f = np.empty(len(u))
        for lo in range(0, len(u), 512):
            z = (u[lo : lo + 512, None] - self.r) / self.h
            f[lo : lo + 512] = np.exp(-0.5 * z * z) @ self.w
        return np.asarray(f / (self.h * np.sqrt(2 * np.pi)))


class ConditionalDensity:
    """A fitted conditional density. Returned by :func:`conditional_density`.

    Parameters
    ----------
    model : object
        The fitted construction.
    y, covariates : str, list of str
        Column names.
    info : dict
        What was fitted.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> d = pd.DataFrame({"x": rng.normal(size=800)})
    >>> d["a"] = d["x"] + rng.normal(size=800)
    >>> fit = sp.conditional_density(d, "a", ["x"], learner="linear",
    ...                              method="location_scale")
    >>> one = pd.DataFrame({"x": [0.0], "a": [0.0]})
    >>> bool(abs(fit.predict(one)[0] - 0.399) < 0.06)
    True
    """

    def __init__(
        self, model: Any, y: str, covariates: List[str], info: Dict[str, Any]
    ) -> None:
        self._model = model
        self.y, self.covariates = y, covariates
        self.info = info
        self.n_bins: Optional[int] = info.get("n_bins")
        self.cv_table: Optional[pd.DataFrame] = info.get("cv_table")

    def predict(self, newdata: pd.DataFrame, at: Any = None) -> pd.Series:
        """``f(at | x)`` for every row (``at`` defaults to the column itself)."""
        if at is None:
            check_columns(newdata, {"y": self.y}, function="ConditionalDensity.predict")
        frame = _expand_test_frame(
            newdata,
            self.info["covariates_given"],
            self.covariates,
            self.info["covariate_expansion"],
            "ConditionalDensity.predict",
        )
        X = frame[self.covariates].to_numpy(dtype=float)
        a = newdata[self.y] if at is None else at
        a = np.broadcast_to(np.asarray(a, dtype=float), (len(X),))
        if not (np.isfinite(X).all() and np.isfinite(a).all()):
            raise MethodIncompatibility(
                "ConditionalDensity.predict(): missing values.",
                recovery_hint="Drop those rows first.",
            )
        return pd.Series(self._model.density(X, [a])[0], index=newdata.index)

    def summary(self) -> str:
        """What was fitted, as text."""
        i = self.info
        lines = [
            f"Conditional density of {self.y} given {', '.join(self.covariates)}",
            f"Method: {i['method']}; n = {i['n_obs']}",
        ]
        if self.n_bins is not None:
            lines.append(f"Bins: {self.n_bins} ({i['bins']})")
        if self.cv_table is not None:
            lines += ["", self.cv_table.to_string(index=False)]
        return "\n".join(lines)

    def __repr__(self) -> str:
        given = f"{self.y!r} | {self.covariates}"
        return f"ConditionalDensity({given}, {self.info['method']!r})"


def make_breaks(
    a: np.ndarray, w: Optional[np.ndarray], k: int, kind: str
) -> np.ndarray:
    """Bin limits over the observed range, at quantiles or evenly spaced."""
    if kind == "equal_range":
        return np.linspace(a.min(), a.max(), k + 1)
    return np.asarray(np.unique(np.quantile(a, np.linspace(0, 1, k + 1))))


def fit_density(
    a: np.ndarray,
    X: np.ndarray,
    w: Optional[np.ndarray],
    *,
    method: str,
    learner: Any,
    scale_learner: Any,
    n_bins: Any,
    bins: str,
    smooth: bool,
    n_folds: int,
    seed: int,
    limits: Optional[Tuple[float, float]] = None,
) -> Tuple[Any, Dict[str, Any]]:
    """The model and a record of it; picks the number of bins by CV.

    ``limits`` widens the outer bins, to the range of the whole sample when
    the model is fitted on a part of it.
    """
    if np.unique(a).size < 10:
        raise MethodIncompatibility(
            f"{_FN}: the variable has fewer than 10 distinct values.",
            recovery_hint="For a discrete variable model its levels, e.g. "
            "sp.tmle(estimand='TSM').",
            diagnostics={"n_distinct": int(np.unique(a).size)},
        )
    if method == "location_scale":
        return _LocationScale(a, X, w, learner, scale_learner, seed), {}
    grid = (5, 10, 15, 25) if n_bins is None else np.atleast_1d(n_bins)
    sizes = sorted({int(k) for k in grid if n_bins is not None or k <= len(a) / 20})
    sizes = sizes or [5]
    table = None
    if len(sizes) > 1:
        # a Super Learner is run once; the search over bins uses the logit
        quick = "linear" if learner is None or isinstance(learner, list) else learner
        folds = fl.draw_folds(len(a), n_folds, seed, function=_FN)
        loss = []
        for k in sizes:
            f = np.empty(len(a))
            for tr, te in fl.fold_splits(folds, len(a)):
                wt = None if w is None else w[tr]
                cut = make_breaks(a[tr], wt, k, bins)
                cut[0], cut[-1] = limits or (a.min(), a.max())
                m = _Hazards(a[tr], X[tr], wt, cut, quick, smooth, seed)
                f[te] = m.density(X[te], [a[te]])[0]
            loss.append(-np.average(np.log(np.maximum(f, 1e-300)), weights=w))
        table = pd.DataFrame({"n_bins": sizes, "neg_log_lik": loss})
        sizes = [sizes[int(np.argmin(loss))]]
    cut = make_breaks(a, w, sizes[0], bins)
    if limits is not None:
        cut[0], cut[-1] = limits
    if len(cut) < 4:
        raise MethodIncompatibility(
            f"{_FN}: one value holds most of the rows, and fewer than three "
            "bins are left.",
            recovery_hint="Use bins='equal_range', or model the spike apart.",
        )
    model = _Hazards(a, X, w, cut, learner, smooth, seed)
    return model, {"n_bins": len(cut) - 1, "breaks": cut, "cv_table": table}


def check_density_options(
    function: str, method: str, bins: str, n_bins: Any, n: int
) -> None:
    for name, v, ok in (
        ("method", method, ("hazard", "location_scale")),
        ("bins", bins, ("equal_mass", "equal_range")),
    ):
        if v not in ok:
            raise MethodIncompatibility(
                f"{function}: {name} must be one of {ok}, got {v!r}.",
                recovery_hint=f"Set {name} to one of the listed values.",
            )
    if n_bins is not None:
        k = np.atleast_1d(np.asarray(n_bins))
        if k.size == 0 or (k != k.astype(int)).any() or k.min() < 3 or k.max() > n:
            raise MethodIncompatibility(
                f"{function}: n_bins must be whole numbers from 3 to the sample "
                f"size, got {n_bins!r}.",
                recovery_hint="Pass one number, or a list to choose from by "
                "cross-validation.",
            )


@accepts_aliases(seed="random_state")
@weight_rule("conditional_density", bad="refuse")
def conditional_density(
    data: pd.DataFrame,
    y: str,
    covariates: Sequence[str],
    *,
    method: Literal["hazard", "location_scale"] = "hazard",
    learner: Any = None,
    scale_learner: Any = None,
    n_bins: Union[None, int, Sequence[int]] = None,
    bins: Literal["equal_mass", "equal_range"] = "equal_mass",
    smooth: bool = True,
    n_folds: int = 5,
    weights: Optional[str] = None,
    random_state: int = 42,
) -> ConditionalDensity:
    """Conditional density ``f(y | x)`` with any regression learner.

    The generalised propensity score of a continuous treatment, as used by
    ``sp.tmle_shift``. Counterpart of R ``haldensify`` (pooled hazards) and of
    ``sl3``'s ``Lrnr_density_discretize`` with ``Lrnr_pooled_hazards`` and
    ``Lrnr_density_semiparametric``.

    Parameters
    ----------
    data : pandas.DataFrame
    y : str
        The continuous variable.
    covariates : sequence of str
    method : {'hazard', 'location_scale'}, default 'hazard'
        ``'hazard'`` cuts ``y`` into bins and models the probability of each
        bin given that no lower bin holds ``y``; the whole shape may change
        with ``x``. ``'location_scale'`` lets only the mean, and with
        ``scale_learner`` the variance, depend on ``x``.
    learner : optional
        ``'linear'`` (logit for the hazards, OLS for the mean), a scikit-learn
        estimator (``sp.HALClassifier()`` for a highly adaptive lasso), a list
        (a Super Learner over it), or ``None`` for a Super Learner over a
        linear model, boosted trees and the mean.
    scale_learner : optional
        Learner of the residual variance (``'location_scale'`` only). Default:
        a constant variance.
    n_bins : int or sequence of int, optional
        Number of bins; a sequence is searched by the cross-validated log
        likelihood (of the logit hazards when ``learner`` is a Super Learner).
        Default: 5, 10, 15 or 25, at most one bin per 20 rows.
    bins : {'equal_mass', 'equal_range'}, default 'equal_mass'
        Bin limits at quantiles, or evenly spaced.
    smooth : bool, default True
        Interpolate the conditional distribution function between bin limits
        by a monotone cubic, so that the density is continuous and still
        integrates to one. ``False`` gives a histogram (``haldensify``).
    n_folds : int, default 5
        Folds for the choice of ``n_bins``.
    weights : str, optional
        Sampling weights.
    random_state : int, default 42

    Returns
    -------
    ConditionalDensity
        ``predict(newdata, at=None)`` evaluates the density; ``n_bins`` and
        ``cv_table`` report the search.

    Notes
    -----
    Outside the observed range of ``y`` the hazard density is zero.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> d = pd.DataFrame({"x": rng.normal(size=600)})
    >>> d["a"] = 0.5 * d["x"] + rng.normal(size=600)
    >>> fit = sp.conditional_density(d, "a", ["x"], learner="linear",
    ...                              n_bins=[5, 10])
    >>> fit.n_bins in (5, 10)
    True

    References
    ----------
    Diaz Munoz, I. & van der Laan, M. J. (2011). Super Learner Based
    Conditional Density Estimation with Application to Marginal Structural
    Models. *International Journal of Biostatistics*, 7(1).
    [@diaz2011super]

    Hejazi, N. S., van der Laan, M. J. & Benkeser, D. (2022). haldensify:
    Highly adaptive lasso conditional density estimation in R. *Journal of
    Open Source Software*, 7(77), 4522. [@hejazi2022haldensify]
    """
    covariates = [covariates] if isinstance(covariates, str) else list(covariates)
    if not covariates:
        raise MethodIncompatibility(
            f"{_FN}: at least one covariate is needed.",
            recovery_hint="Use sp.kdensity for a marginal density.",
        )
    if scale_learner is not None and method != "location_scale":
        raise MethodIncompatibility(
            f"{_FN}: scale_learner belongs to method='location_scale'.",
            recovery_hint="Drop it, or change the method.",
        )
    given = covariates
    data, covariates, expansion = expand_covariate_list(data, given, function=_FN)
    check_columns(
        data,
        {"y": y, "covariates": covariates, "weights": weights},
        function=f"sp.{_FN}",
    )
    used = list(dict.fromkeys([y, *covariates] + ([weights] if weights else [])))
    df = data[used].dropna()
    if len(df) < 30:
        raise DataInsufficient(
            f"{_FN}: {len(df)} complete rows; a density needs 30 or more.",
            recovery_hint="Use more data.",
        )
    check_density_options(_FN, method, bins, n_bins, len(df))
    w = df[weights].to_numpy(dtype=float) if weights else None
    if w is not None and (w <= 0).any():
        raise MethodIncompatibility(
            f"{_FN}: weights must be positive.",
            recovery_hint="Drop rows of weight zero.",
        )
    model, extra = fit_density(
        df[y].to_numpy(dtype=float),
        df[covariates].to_numpy(dtype=float),
        w,
        method=method,
        learner=learner,
        scale_learner=scale_learner,
        n_bins=n_bins,
        bins=bins,
        smooth=smooth,
        n_folds=n_folds,
        seed=random_state,
    )
    info = {
        "method": method,
        "n_obs": len(df),
        "bins": bins,
        "smooth": smooth,
        "covariates_given": given,
        "covariate_expansion": expansion,
    }
    return ConditionalDensity(model, y, covariates, {**info, **extra})
