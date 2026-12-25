"""Conditional density, distribution function and quantiles by kernels.

``sp.npcdensity`` estimates ``f(y | x)`` as the ratio of a joint to a
marginal kernel density with continuous, unordered and ordered variables on
both sides (R ``np::npcdens``, ``npcdist`` and ``npqreg``).

References
----------
[@hall2004cross], [@li2013optimal], [@li2007nonparametric]
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .._frame_input import accepts_frames
from .._input_validation import check_columns, require_choice
from .._result_serialize import ResultProtocolMixin
from ..exceptions import MethodIncompatibility
from ._np_density_core import ConditionalCriterion, DensityKernel, density_size
from ._np_mixed import MixedData, as_name_list
from ._np_search import resolve_bandwidth, search_bandwidths
from ._npregress_result import with_interval
from .npdensity import _KINDS, check_rule, density_setup, rule_of_thumb

__all__ = ["npcdensity", "NPConditionalDensityResult"]

_MAX_CV_N = 4_000
_RULES = ("cv_ml", "cv_ls", "cv_cdf", "rot")


class NPConditionalDensityResult(ResultProtocolMixin):
    """Result of :func:`statspai.npcdensity`.

    Attributes
    ----------
    density : pandas.Series
        ``f(y_i | x_i)`` at every observation of the estimation sample.
    bandwidths : pandas.Series
        Bandwidths of the responses and of the regressors.
    criterion : float or None
        Value of the cross-validation criterion at ``bandwidths``.
    nobs : int
    model_info : dict

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> df = pd.DataFrame({"x": rng.uniform(0, 1, 200)})
    >>> df["y"] = df["x"] + rng.normal(0, 0.5, 200)
    >>> fit = sp.npcdensity(df, y="y", x="x", bandwidth="rot")
    >>> q = fit.quantile(pd.DataFrame({"x": [0.2, 0.8]}), q=0.5)
    >>> bool(q.iloc[1] > q.iloc[0])
    True
    """

    _citation_keys = ("hall2004cross",)
    method = "Conditional density, product kernels"

    def __init__(self, **state: Any) -> None:
        self.density: pd.Series = state["density"]
        self.bandwidths: pd.Series = state["bandwidths"]
        self.criterion: Optional[float] = state["criterion"]
        self.nobs: int = state["nobs"]
        self.alpha: float = state["alpha"]
        self.dependent: List[str] = state["dependent"]
        self.regressors: List[str] = state["regressors"]
        self.model_info: Dict[str, Any] = state["model_info"]
        self._ky: DensityKernel = state["ky"]
        self._kx: DensityKernel = state["kx"]
        self._mixed: MixedData = state["mixed"]
        self._bw: np.ndarray = state["bw"]

    def tidy(self, conf_level: Optional[float] = None) -> pd.DataFrame:
        """One row per variable: its side, type and bandwidth (no test
        belongs to a bandwidth, so ``conf_level`` has no effect)."""
        names = [*self.dependent, *self.regressors]
        side = ["response"] * len(self.dependent) + ["regressor"] * len(self.regressors)
        return pd.DataFrame(
            {
                "term": names,
                "side": side,
                "type": [_KINDS[k] for k in self.model_info["kinds"]],
                "estimate": self.bandwidths.to_numpy(),
            }
        )

    def summary(self) -> str:
        info = self.model_info
        lines = [
            f"{self.method}: {', '.join(self.dependent)} given "
            f"{', '.join(self.regressors)}",
            f"Kernel: {info['kernel']} (order {info['kernel_order']})"
            f"    N = {self.nobs:,}",
            f"Bandwidths ({info['bandwidth_rule']}):",
        ]
        for r in self.tidy().itertuples():
            lines.append(f"  {r.term:<16s} {r.estimate:>12.6g}  {r.type} {r.side}")
        if self.criterion is not None:
            lines.append(f"Criterion: {self.criterion:.8g}")
        return "\n".join(lines)

    def __repr__(self) -> str:
        return self.summary()

    @accepts_frames
    def predict(
        self, newdata: Optional[pd.DataFrame] = None, se: bool = False
    ) -> Union[pd.Series, pd.DataFrame]:
        """Conditional density at the rows of ``newdata``, which needs the
        responses and the regressors. ``se=True`` adds the standard error
        (fixed bandwidths, smoothing bias not included) and the interval."""
        return self._evaluate(newdata, "pdf", se)

    @accepts_frames
    def cdf(
        self, newdata: Optional[pd.DataFrame] = None, se: bool = False
    ) -> Union[pd.Series, pd.DataFrame]:
        """``P(Y <= y | x)`` at the rows of ``newdata`` (an unordered
        response: ``P(Y = y | x)``)."""
        return self._evaluate(newdata, "cdf", se)

    @accepts_frames
    def quantile(
        self,
        newdata: Optional[pd.DataFrame] = None,
        q: Union[float, Sequence[float]] = 0.5,
        se: bool = False,
    ) -> Union[pd.Series, pd.DataFrame]:
        """Conditional quantiles of a continuous response: the inverse of
        :meth:`cdf` at the regressors in ``newdata``. One column per
        quantile; with ``se=True`` and a single ``q`` the delta-method
        standard error ``se(F) / f`` and the interval."""
        fn = "sp.npcdensity"
        if len(self.dependent) != 1 or self.dependent[0] not in self._mixed.c_names:
            raise MethodIncompatibility(
                f"{fn}: quantile() needs one continuous response.",
                recovery_hint="Use probabilities() for a categorical response.",
            )
        if self.model_info["kernel_order"] > 2:
            raise MethodIncompatibility(
                f"{fn}: with a kernel of order {self.model_info['kernel_order']} the "
                "distribution function is not monotone and has no inverse.",
                recovery_hint="Use order=2.",
            )
        levels = np.atleast_1d(np.asarray(q, dtype=float))
        if levels.ndim != 1 or np.any(~((levels > 0) & (levels < 1))):
            raise MethodIncompatibility(
                f"{fn}: q must lie strictly between 0 and 1; got {q!r}.",
                recovery_hint="q=0.5 is the median.",
            )
        if se and levels.size != 1:
            raise MethodIncompatibility(
                f"{fn}: se=True is for a single quantile.",
                recovery_hint="Call quantile() once per q.",
            )
        x0, c0, ok, index = self._x_points(newdata)
        out = np.full((len(index), levels.size), np.nan)
        var = np.full(len(index), np.nan)
        rows = np.flatnonzero(ok)
        step = max(1, 2_000_000 // self._mixed.n)
        for i in range(0, rows.size, step):
            r = rows[i : i + step]
            W = self._x_weights(x0[r], c0[r])
            for k, level in enumerate(levels):
                value = self._invert(W, float(level))
                out[r, k] = value
                if se:
                    pts = x0[r].copy()
                    pts[:, 0] = value
                    G = self._y_weights(pts, c0[r], "cdf")
                    f = np.einsum("ij,ij->i", W, self._y_weights(pts, c0[r], "pdf"))
                    var[r] = np.sum((W * (G - level)) ** 2, axis=1) / f**2
        if se:
            return with_interval(
                pd.DataFrame({"quantile": out[:, 0]}, index=index),
                var,
                self.alpha,
                "quantile",
            )
        if np.ndim(q) == 0:
            return pd.Series(out[:, 0], index=index, name=f"q{levels[0]:g}")
        return pd.DataFrame(out, index=index, columns=levels)

    @accepts_frames
    def probabilities(self, newdata: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """``P(Y = category | x)`` of one categorical response at the
        regressors in ``newdata``, one column per category."""
        m = self._mixed
        if len(self.dependent) != 1 or self.dependent[0] not in m.d_names:
            raise MethodIncompatibility(
                "sp.npcdensity: probabilities() needs one categorical response.",
                recovery_hint="Use predict() or quantile().",
            )
        x0, c0, ok, index = self._x_points(newdata)
        levels = m.levels[0]
        out = np.full((len(index), len(levels)), np.nan)
        rows = np.flatnonzero(ok)
        step = max(1, 2_000_000 // m.n)
        for i in range(0, rows.size, step):
            r = rows[i : i + step]
            W = self._x_weights(x0[r], c0[r])
            for k in range(len(levels)):
                pts = c0[r].copy()
                pts[:, 0] = k
                B = self._y_weights(x0[r], pts, "pdf")
                out[r, k] = np.einsum("ij,ij->i", W, B)
        return pd.DataFrame(out, index=index, columns=levels)

    def plot(
        self,
        at: Optional[Dict[str, Any]] = None,
        ax: Any = None,
        n_grid: int = 150,
    ) -> Any:
        """Density of the response at the regressor values ``at`` (default:
        medians and most frequent categories)."""
        import matplotlib.pyplot as plt

        m, frame = self._mixed, self.model_info["frame"]
        if len(self.dependent) != 1:
            raise MethodIncompatibility(
                "sp.npcdensity: plot() draws one response.",
                recovery_hint="Evaluate predict(newdata) on the slice wanted.",
            )
        y = self.dependent[0]
        point = {
            v: frame[v].median() if v in m.c_names else frame[v].mode().iloc[0]
            for v in self.regressors
        }
        unknown = [v for v in (at or {}) if v not in point]
        if unknown:
            raise MethodIncompatibility(
                f"sp.npcdensity: plot(at=) names {unknown}, not regressors.",
                recovery_hint="Regressors: " + ", ".join(self.regressors) + ".",
            )
        point.update(at or {})
        if ax is None:
            _, ax = plt.subplots(figsize=(7, 4.5))
        title = ", ".join(
            f"{k} = {v:.4g}" if isinstance(v, (float, np.floating)) else f"{k} = {v}"
            for k, v in point.items()
        )
        if y in m.d_names:
            p = self.probabilities(pd.DataFrame({k: [v] for k, v in point.items()}))
            ax.bar([str(v) for v in p.columns], p.to_numpy()[0])
            ax.set_ylabel(f"P({y} | x)")
        else:
            pad = 3.0 * min(self._bw[0], np.std(m.xc[:, 0]))
            grid = np.linspace(m.xc[:, 0].min() - pad, m.xc[:, 0].max() + pad, n_grid)
            new = pd.DataFrame({**{k: [v] * n_grid for k, v in point.items()}, y: grid})
            ax.plot(grid, self.predict(new).to_numpy(), lw=2)
            ax.set_ylabel(f"f({y} | x)")
        ax.set_xlabel(y)
        ax.set_title(title)
        return ax

    # -- internals -------------------------------------------------------
    def _x_points(
        self, newdata: Optional[pd.DataFrame]
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, pd.Index]:
        """Points at regressors only; the response columns are placeholders."""
        m = self._mixed
        if newdata is None:
            return m.xc, m.codes, np.ones(m.n, dtype=bool), self.density.index
        check_columns(
            newdata, {v: v for v in self.regressors}, function="sp.npcdensity"
        )
        first = self.model_info["frame"].iloc[0]
        full = newdata[self.regressors].assign(**{v: first[v] for v in self.dependent})
        x0, c0, ok = m.encode(full, "sp.npcdensity")
        return x0, c0, ok, newdata.index

    def _x_weights(self, x0: np.ndarray, c0: np.ndarray) -> np.ndarray:
        """Kernel weights in the regressors, scaled to add up to one."""
        m = self._mixed
        W = self._kx.weights(x0, c0, m.xc, m.codes, self._bw)
        s = W.sum(axis=1, keepdims=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.asarray(np.where(np.abs(s) > 1e-300, W / s, np.nan))

    def _y_weights(self, x0: np.ndarray, c0: np.ndarray, what: str) -> np.ndarray:
        m = self._mixed
        return self._ky.weights(x0, c0, m.xc, m.codes, self._bw, what)

    def _invert(self, W: np.ndarray, level: float) -> np.ndarray:
        """Bisection for ``F(y | x) = level`` at every row of weights."""
        y, h = self._mixed.xc[:, 0], float(self._bw[0])
        pad = 40.0 * h if self._ky.ck.support is None else self._ky.ck.support * h
        lo = np.full(W.shape[0], y.min() - pad)
        hi = np.full(W.shape[0], y.max() + pad)
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            F = np.einsum("ij,ij->i", W, self._ky.ck.cdf((mid[:, None] - y[None]) / h))
            up = F < level
            lo, hi = np.where(up, mid, lo), np.where(up, hi, mid)
        return np.where(np.isfinite(W[:, 0]), 0.5 * (lo + hi), np.nan)

    def _evaluate(
        self, newdata: Optional[pd.DataFrame], what: str, se: bool
    ) -> Union[pd.Series, pd.DataFrame]:
        m = self._mixed
        if newdata is None:
            x0, c0, ok = m.xc, m.codes, np.ones(m.n, dtype=bool)
            index = self.density.index
        else:
            x0, c0, ok = m.encode(newdata, "sp.npcdensity")
            index = newdata.index
        mean, var = np.full(len(index), np.nan), np.full(len(index), np.nan)
        rows = np.flatnonzero(ok)
        step = max(1, 2_000_000 // m.n)
        for i in range(0, rows.size, step):
            r = rows[i : i + step]
            W = self._x_weights(x0[r], c0[r])
            B = self._y_weights(x0[r], c0[r], what)
            mean[r] = np.einsum("ij,ij->i", W, B)
            if se:
                var[r] = np.sum((W * (B - mean[r][:, None])) ** 2, axis=1)
        name = "density" if what == "pdf" else "probability"
        if not se:
            return pd.Series(mean, index=index, name=name)
        return with_interval(
            pd.DataFrame({name: mean}, index=index), var, self.alpha, name
        )


def npcdensity(
    data: pd.DataFrame,
    y: Union[str, Sequence[str]],
    x: Union[str, Sequence[str]],
    *,
    unordered: Union[None, str, Sequence[str]] = None,
    ordered: Union[None, str, Sequence[str]] = None,
    kernel: str = "gaussian",
    order: int = 2,
    unordered_kernel: str = "aitchison-aitken",
    ordered_kernel: str = "racine-li-yan",
    bandwidth: Any = "cv_ml",
    alpha: float = 0.05,
    nstart: int = 4,
) -> NPConditionalDensityResult:
    """Kernel estimate of the density of ``y`` given ``x``.

    Parameters
    ----------
    data : pandas.DataFrame
        Rows with a missing value in a variable used are dropped.
    y : str or list of str
        Response(s), continuous or categorical.
    x : str or list of str
        Regressors. Numeric columns are continuous; categorical, boolean and
        text columns are unordered (ordered if their dtype is an ordered
        categorical).
    unordered, ordered : str or list of str, optional
        Responses or regressors to treat as unordered / ordered categories
        whatever their dtype.
    kernel : str, default 'gaussian'
        Kernel of the continuous variables, see :func:`npdensity`.
    order : {2, 4, 6, 8}, default 2
    unordered_kernel : {'aitchison-aitken', 'li-racine'}
    ordered_kernel : {'racine-li-yan', 'li-racine', 'wang-van-ryzin'}
        Kernels of the categorical variables, see :func:`npdensity`.
    bandwidth : {'cv_ml', 'cv_ls', 'cv_cdf', 'rot'}, number, list or dict
        ``'cv_ml'`` (default): likelihood cross-validation. ``'cv_ls'``:
        least-squares cross-validation of the weighted integrated squared
        error of the density. ``'cv_cdf'``: cross-validation of the
        conditional distribution function, the choice for :meth:`cdf` and
        :meth:`quantile`. ``'rot'``: normal reference rule. Numbers are used
        as given, one per variable in the order ``y`` then ``x`` or by
        name.
    alpha : float, default 0.05
        Level of the pointwise intervals.
    nstart : int, default 4
        Number of starting points from which the bandwidth search is run.

    Returns
    -------
    NPConditionalDensityResult
        ``density``, ``bandwidths``, ``predict()``, ``cdf()``,
        ``quantile()``, ``probabilities()``, ``plot()``.

    Notes
    -----
    Cross-validation removes irrelevant regressors by itself: the bandwidth
    of a regressor that does not affect the distribution of ``y`` tends to
    infinity (continuous) or to its upper bound (categorical).

    Standard errors are those of a ratio of sample means at fixed
    bandwidths; the smoothing bias is not included.

    *Cost.* Each evaluation of ``'cv_ml'`` takes ``n^2`` operations, of
    ``'cv_ls'`` and ``'cv_cdf'`` ``n^3``: beyond about a thousand rows
    select the bandwidths on a random subsample of ``m`` and multiply the
    continuous ones by ``(m / n)^(1 / (4 + q))``, ``q`` the number of
    continuous variables.

    *Other software.* At the same bandwidths the estimates equal np
    ``npcdens`` and ``npcdist``, the quantiles the inverse of the latter,
    and the ``'cv_ml'`` and ``'cv_cdf'`` criteria those of ``npcdensbw`` and
    of ``npcdistbw(do.full.integral = TRUE)``. For ``'cv_ls'`` np 0.70 keeps
    observation ``i`` itself in the estimate of the integrated squared
    density at ``x_i``; the published criterion [@hall2004cross], used here,
    leaves it out, so the two select slightly different bandwidths.

    .. versionchanged:: 1.62.0
        The ``'cv_ls'`` search runs in rescaled units. It stopped on an
        absolute tolerance, so that for a variable in very large units it
        could end away from the minimum.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(3)
    >>> df = pd.DataFrame({"x": rng.uniform(-1, 1, 150)})
    >>> df["y"] = 2 * df["x"] + rng.normal(0, 0.5, 150)
    >>> fit = sp.npcdensity(df, y="y", x="x", bandwidth="cv_cdf")
    >>> med = fit.quantile(pd.DataFrame({"x": [0.0, 0.5]}))
    >>> bool(abs(med.iloc[1] - med.iloc[0] - 1.0) < 0.4)
    True

    References
    ----------
    [@hall2004cross], [@li2013optimal], [@li2007nonparametric]
    """
    require_choice(
        unordered_kernel,
        ("aitchison-aitken", "li-racine"),
        argument="unordered_kernel",
        function="npcdensity",
    )
    require_choice(
        ordered_kernel,
        ("racine-li-yan", "li-racine", "wang-van-ryzin"),
        argument="ordered_kernel",
        function="npcdensity",
    )
    fn = "sp.npcdensity"
    ys, xs = as_name_list(y, "y", fn), as_name_list(x, "x", fn)
    both = [v for v in ys if v in xs]
    if not ys or not xs or both:
        raise MethodIncompatibility(
            f"{fn}: "
            + (
                f"{both} are both response and regressor."
                if both
                else "y or x is empty."
            ),
            recovery_hint="Name at least one response and one regressor.",
        )
    names = [*ys, *xs]
    frame, mixed, prod = density_setup(
        data,
        names,
        unordered,
        ordered,
        (kernel, order, unordered_kernel, ordered_kernel),
        alpha,
        fn,
    )
    ky, kx = (
        DensityKernel(
            prod,
            [j for j, v in enumerate(mixed.c_names) if v in side],
            [j for j, v in enumerate(mixed.d_names) if v in side],
        )
        for side in (ys, xs)
    )
    criterion, info = None, None
    if not isinstance(bandwidth, str):
        bw = resolve_bandwidth(
            bandwidth, mixed.c_names, mixed.d_names, names, prod.upper, fn
        )
    else:
        rule = check_rule(bandwidth, _RULES, prod.ck.order, mixed.n, _MAX_CV_N, fn)
        if rule == "cv_cdf" and any(k == "u" for k in mixed.kinds[: len(ys)]):
            raise MethodIncompatibility(
                f"{fn}: bandwidth='cv_cdf' needs responses with an order.",
                recovery_hint="Use 'cv_ls' or 'cv_ml' for an unordered response.",
            )
        if rule == "rot":
            bw = rule_of_thumb(mixed, prod)
        else:
            bw, info = search_bandwidths(
                ConditionalCriterion(ky, kx, mixed.xc, mixed.codes, rule),
                prod,
                mixed.xc,
                f"{fn}(bandwidth={rule!r})",
                nstart,
                size=density_size(mixed.xc[:, ky.cont]) if rule == "cv_ls" else 1.0,
            )
            criterion = float(info["criterion"])
    by_name = pd.Series(bw, index=[*mixed.c_names, *mixed.d_names])
    out = NPConditionalDensityResult(
        density=pd.Series(np.nan, index=frame.index, name="density"),
        bandwidths=by_name[names],
        criterion=criterion,
        nobs=mixed.n,
        alpha=float(alpha),
        dependent=ys,
        regressors=xs,
        model_info={
            "kernel": prod.ck.name,
            "kernel_order": prod.ck.order,
            "unordered_kernel": unordered_kernel,
            "ordered_kernel": ordered_kernel,
            "kinds": mixed.kinds,
            "bandwidth_rule": bandwidth if isinstance(bandwidth, str) else "user",
            "bandwidth_search": info,
            "frame": frame,
        },
        ky=ky,
        kx=kx,
        mixed=mixed,
        bw=bw,
    )
    out.density = out.predict()
    return out
