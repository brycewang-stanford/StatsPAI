"""Result object of ``sp.npregress``."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from .._deferred import stats
from .._frame_input import accepts_frames
from .._result_serialize import ResultProtocolMixin
from ..exceptions import MethodIncompatibility
from ._np_inference import average_influence, pointwise_variance, sum_by_cluster
from ._np_locfit import LocalPolynomial
from ._np_mixed import MixedData

__all__ = ["NPRegressResult"]


class NPRegressResult(ResultProtocolMixin):
    """Result of :func:`statspai.npregress`.

    Attributes
    ----------
    params : pandas.Series
        Sample averages: ``mean`` (of the fitted values), one entry per
        continuous regressor (average derivative) and one per category
        against the base category (``'region[2 vs 1]'``, average contrast).
    std_errors : pandas.Series
        Their standard errors.
    vcov : pandas.DataFrame
        Their covariance matrix.
    fitted, residuals : pandas.Series
        Fitted values and residuals of the estimation sample.
    gradients : pandas.DataFrame
        Derivatives and contrasts of every observation, same names.
    bandwidths, gradient_bandwidths : pandas.Series
        Bandwidths of the fit and of the derivatives, in the order of ``x``.
    r_squared : float
    criterion : float or None
        Value of the cross-validation criterion at ``bandwidths``.
    nobs : int

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> df = pd.DataFrame({"x": rng.uniform(-2, 2, 200)})
    >>> df["y"] = np.sin(df["x"]) + rng.normal(0, 0.2, 200)
    >>> fit = sp.npregress(df, y="y", x="x", bandwidth=0.4)
    >>> bool(abs(fit.predict(pd.DataFrame({"x": [0.0]})).iloc[0]) < 0.1)
    True
    >>> fit.gradients.columns.tolist()
    ['x']
    """

    _citation_keys = ("li2007nonparametric",)

    def __init__(self, **state: Any) -> None:
        self.params: pd.Series = state["params"]
        self.std_errors: pd.Series = state["std_errors"]
        self.vcov: pd.DataFrame = state["vcov"]
        self.conf_int_table: pd.DataFrame = state["conf_int"]
        self.fitted: pd.Series = state["fitted"]
        self.residuals: pd.Series = state["residuals"]
        self.gradients: pd.DataFrame = state["gradients"]
        self.bandwidths: pd.Series = state["bandwidths"]
        self.gradient_bandwidths: pd.Series = state["gradient_bandwidths"]
        self.r_squared: float = state["r_squared"]
        self.criterion: Optional[float] = state["criterion"]
        self.nobs: int = state["nobs"]
        self.degree: int = state["degree"]
        self.alpha: float = state["alpha"]
        self.vce: str = state["vce"]
        self.dependent: str = state["dependent"]
        self.regressors: List[str] = state["regressors"]
        self.model_info: Dict[str, Any] = state["model_info"]
        self.method = "Kernel regression, " + {
            0: "local constant",
            1: "local linear",
        }.get(self.degree, f"local polynomial of degree {self.degree}")
        self._lp: LocalPolynomial = state["lp"]
        self._mixed: MixedData = state["mixed"]
        self._bw: np.ndarray = state["bw"]
        self._bw_grad: np.ndarray = state["bw_grad"]
        self._groups: Optional[np.ndarray] = state["groups"]
        self._boot: Optional[np.ndarray] = state["boot"]

    # -- tables ----------------------------------------------------------
    def conf_int(self, alpha: Optional[float] = None) -> pd.DataFrame:
        """Confidence intervals of :attr:`params` (bootstrap percentile
        intervals with ``vce='bootstrap'``, otherwise normal)."""
        if alpha is None or alpha == self.alpha:
            return self.conf_int_table.copy()
        return average_intervals(self.params, self.std_errors, self._boot, float(alpha))

    def tidy(self, conf_level: Optional[float] = None) -> pd.DataFrame:
        """One row per average: estimate, standard error, test, interval."""
        with np.errstate(divide="ignore", invalid="ignore"):
            z = self.params / self.std_errors
        ci = self.conf_int(None if conf_level is None else 1.0 - conf_level)
        return pd.DataFrame(
            {
                "term": self.params.index,
                "estimate": self.params.to_numpy(),
                "std_error": self.std_errors.to_numpy(),
                "statistic": z.to_numpy(),
                "p_value": 2.0 * stats.norm.sf(np.abs(z.to_numpy())),
                "conf_low": ci["lower"].to_numpy(),
                "conf_high": ci["upper"].to_numpy(),
            }
        )

    def summary(self) -> str:
        info = self.model_info
        lines = [
            f"{self.method}: {self.dependent} on {', '.join(self.regressors)}",
            f"Kernel: {info['kernel']} (order {info['kernel_order']})"
            f"    N = {self.nobs:,}    R-squared = {self.r_squared:.4f}",
            f"Bandwidths ({info['bandwidth_rule']}):",
        ]
        kinds = {"c": "continuous", "u": "unordered", "o": "ordered"}
        for v, k in zip(self.regressors, info["kinds"]):
            line = f"  {v:<16s} {self.bandwidths[v]:>12.6g}  {kinds[k]}"
            if k == "c" and self.gradient_bandwidths[v] != self.bandwidths[v]:
                line += f"  (derivative: {self.gradient_bandwidths[v]:.6g})"
            lines.append(line)
        table = self.tidy().set_index("term")
        table.index.name = None
        lines += [
            "",
            "Sample averages (mean of the fit, derivatives, contrasts):",
            table.to_string(float_format=lambda v: f"{v:.4f}"),
            f"Standard errors: {info['vce_label']}",
        ]
        return "\n".join(lines)

    def __repr__(self) -> str:
        return self.summary()

    # -- evaluation ------------------------------------------------------
    @accepts_frames
    def predict(
        self, newdata: Optional[pd.DataFrame] = None, se: bool = False
    ) -> Union[pd.Series, pd.DataFrame]:
        """Regression function at the rows of ``newdata`` (default: the
        estimation sample). With ``se=True`` a frame with ``fit``, ``se``
        and the pointwise interval. Missing where a regressor is missing or
        where no observation has positive weight."""
        x0, c0, ok, index = self._points(newdata)
        g = np.full(len(index), np.nan)
        g[ok] = self._lp.fit(x0[ok], c0[ok], self._bw)[0]
        if not se:
            return pd.Series(g, index=index, name="fit")
        v = np.full(len(index), np.nan)
        v[ok] = pointwise_variance(self._lp, x0[ok], c0[ok], self._bw, self._groups)[
            :, 0
        ]
        return with_interval(pd.DataFrame({"fit": g}, index=index), v, self.alpha)

    @accepts_frames
    def gradient(
        self, newdata: Optional[pd.DataFrame] = None, se: bool = False
    ) -> pd.DataFrame:
        """Derivatives in the continuous regressors at the rows of
        ``newdata``; with ``se=True`` also columns ``<name>_se``."""
        names = self._mixed.c_names
        x0, c0, ok, index = self._points(newdata)
        d = np.full((len(index), len(names)), np.nan)
        if names and ok.any():
            d[ok] = self._lp.fit(x0[ok], c0[ok], self._bw_grad, deriv=True)[1]
        out = pd.DataFrame(d, index=index, columns=names)
        if se:
            v = np.full((len(index), len(names)), np.nan)
            v[ok] = pointwise_variance(
                self._lp,
                x0[ok],
                c0[ok],
                self._bw_grad,
                self._groups,
                deriv=True,
            )[:, 1:]
            for j, name in enumerate(names):
                out[f"{name}_se"] = np.sqrt(v[:, j])
        return out

    def margins(self, at: Dict[str, Any]) -> pd.DataFrame:
        """Average of the regression function over the sample with some
        regressors set to given values (Stata ``margins, at()``).

        ``at`` maps a regressor to a value or to a list of values; several
        lists are crossed. Standard errors are the analytic ones."""
        grids = {k: np.atleast_1d(np.asarray(v)).tolist() for k, v in at.items()}
        unknown = [k for k in grids if k not in self.regressors]
        if unknown:
            raise MethodIncompatibility(
                f"sp.npregress: margins(at=) names {unknown}, not regressors.",
                recovery_hint="Regressors: " + ", ".join(self.regressors) + ".",
            )
        rows = []
        points = pd.MultiIndex.from_product(list(grids.values())).tolist()
        for values in points:
            fixed = dict(zip(grids, values))
            base = self.model_info["frame"].assign(**fixed)
            x0, c0, _ = self._mixed.encode(base[self.regressors], "sp.npregress")
            theta, psi, _ = average_influence(self._lp, x0, c0, self._bw)
            var = average_cov(psi, self._groups)[0, 0]
            rows.append({**fixed, "margin": float(theta[0]), "var": float(var)})
        out = pd.DataFrame(rows)
        return with_interval(
            out.drop(columns="var"), out["var"].to_numpy(), self.alpha, "margin"
        )

    def plot(self, x: Optional[str] = None, ax: Any = None, n_grid: int = 80) -> Any:
        """Regression function along one regressor, the others at their
        median (continuous) or most frequent category."""
        import matplotlib.pyplot as plt

        name = x or self.regressors[0]
        frame = self.model_info["frame"]
        if name not in self.regressors:
            raise MethodIncompatibility(
                f"sp.npregress: {name!r} is not a regressor.",
                recovery_hint="Regressors: " + ", ".join(self.regressors) + ".",
            )
        fixed = {
            v: frame[v].median() if k == "c" else frame[v].mode().iloc[0]
            for v, k in zip(self.regressors, self.model_info["kinds"])
        }
        kind = self.model_info["kinds"][self.regressors.index(name)]
        if kind == "c":
            grid = np.linspace(frame[name].min(), frame[name].max(), n_grid)
        else:
            grid = self._mixed.levels[self._mixed.d_names.index(name)]
        new = pd.DataFrame({**{k: [v] * len(grid) for k, v in fixed.items()}})
        new[name] = grid
        band = self.predict(new, se=True)
        if ax is None:
            _, ax = plt.subplots(figsize=(7, 4.5))
        if kind == "c":
            ax.plot(grid, band["fit"], lw=2)
            ax.fill_between(grid, band["ci_lower"], band["ci_upper"], alpha=0.2)
        else:
            err = np.abs(band[["ci_lower", "ci_upper"]].T - band["fit"])
            ax.errorbar([str(v) for v in grid], band["fit"], yerr=err, fmt="o")
        ax.set_xlabel(name)
        ax.set_ylabel(f"E[{self.dependent} | x]")
        return ax

    def _points(
        self, newdata: Optional[pd.DataFrame]
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, pd.Index]:
        if newdata is None:
            m = self._mixed
            return m.xc, m.codes, np.ones(m.n, dtype=bool), self.fitted.index
        x0, c0, ok = self._mixed.encode(newdata, "sp.npregress")
        return x0, c0, ok, newdata.index


def with_interval(
    frame: pd.DataFrame, var: np.ndarray, alpha: float, value: str = "fit"
) -> pd.DataFrame:
    crit = float(stats.norm.ppf(1.0 - alpha / 2.0))
    se = np.sqrt(var)
    out = frame.copy()
    out["se"] = se
    out["ci_lower"] = out[value] - crit * se
    out["ci_upper"] = out[value] + crit * se
    return out


def average_cov(psi: np.ndarray, groups: Optional[np.ndarray]) -> np.ndarray:
    """Covariance of averages from their influence values (one column each)."""
    n = psi.shape[0]
    if groups is None:
        return np.asarray(psi.T @ psi / n**2)
    t = sum_by_cluster(psi, groups)
    g = t.shape[0]
    return np.asarray(t.T @ t / n**2 * g / (g - 1.0))


def average_intervals(
    params: pd.Series, se: pd.Series, boot: Optional[np.ndarray], alpha: float
) -> pd.DataFrame:
    if not 0.0 < alpha < 1.0:
        raise MethodIncompatibility(
            f"sp.npregress: alpha must lie strictly between 0 and 1; got {alpha!r}.",
            recovery_hint="alpha=0.05 gives 95% intervals.",
        )
    if boot is not None:
        lo, hi = np.nanpercentile(
            boot, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)], axis=0
        )
    else:
        crit = float(stats.norm.ppf(1.0 - alpha / 2.0))
        lo, hi = params - crit * se, params + crit * se
    return pd.DataFrame(
        {"lower": np.asarray(lo), "upper": np.asarray(hi)}, index=params.index
    )
