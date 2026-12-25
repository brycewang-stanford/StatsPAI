"""Joint density and probability of continuous and categorical variables.

``sp.npdensity`` is the product-kernel estimator of Li and Racine: a
density in the continuous variables, a probability function in the
categorical ones, their product for a mix (R ``np::npudens``).

References
----------
[@li2007nonparametric], [@aitchison1976multivariate], [@wang1981class],
[@racine2020kernel]
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .._frame_input import accepts_frames
from .._input_validation import require_choice
from .._result_serialize import ResultProtocolMixin
from ..exceptions import DataInsufficient, MethodIncompatibility
from ._np_density_core import DensityKernel, density_size, joint_criterion
from ._np_mixed import MixedData, ProductKernel, as_name_list, need_rows
from ._np_search import reference_bandwidths, resolve_bandwidth, search_bandwidths
from ._npregress_result import with_interval

__all__ = ["npdensity", "NPDensityResult"]

_MAX_CV_N = 20_000
_KINDS = {"c": "continuous", "u": "unordered", "o": "ordered"}


class NPDensityResult(ResultProtocolMixin):
    """Result of :func:`statspai.npdensity`.

    Attributes
    ----------
    density : pandas.Series
        Estimate at every observation of the estimation sample.
    bandwidths : pandas.Series
        Bandwidths (continuous) and smoothing parameters (categorical).
    criterion : float or None
        Value of the cross-validation criterion at ``bandwidths``.
    nobs : int
    model_info : dict

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> df = pd.DataFrame({"x": rng.normal(size=300)})
    >>> fit = sp.npdensity(df, x="x")
    >>> bool(abs(fit.predict(pd.DataFrame({"x": [0.0]})).iloc[0] - 0.4) < 0.06)
    True
    >>> bool(abs(fit.cdf(pd.DataFrame({"x": [0.0]})).iloc[0] - 0.5) < 0.06)
    True
    """

    _citation_keys = ("li2007nonparametric",)
    method = "Kernel density, product kernels"

    def __init__(self, **state: Any) -> None:
        self.density: pd.Series = state["density"]
        self.bandwidths: pd.Series = state["bandwidths"]
        self.criterion: Optional[float] = state["criterion"]
        self.nobs: int = state["nobs"]
        self.alpha: float = state["alpha"]
        self.variables: List[str] = state["variables"]
        self.model_info: Dict[str, Any] = state["model_info"]
        self._dk: DensityKernel = state["dk"]
        self._mixed: MixedData = state["mixed"]
        self._bw: np.ndarray = state["bw"]

    def tidy(self, conf_level: Optional[float] = None) -> pd.DataFrame:
        """One row per variable: its type and bandwidth (no test belongs to
        a bandwidth, so ``conf_level`` has no effect)."""
        kinds = [_KINDS[k] for k in self.model_info["kinds"]]
        return pd.DataFrame(
            {
                "term": self.variables,
                "type": kinds,
                "estimate": self.bandwidths.to_numpy(),
            }
        )

    def summary(self) -> str:
        info = self.model_info
        lines = [
            f"{self.method}: {', '.join(self.variables)}",
            f"Kernel: {info['kernel']} (order {info['kernel_order']})"
            f"    N = {self.nobs:,}",
            f"Bandwidths ({info['bandwidth_rule']}):",
        ]
        for row in self.tidy().itertuples():
            lines.append(f"  {row.term:<16s} {row.estimate:>12.6g}  {row.type}")
        if self.criterion is not None:
            lines.append(f"Criterion: {self.criterion:.8g}")
        return "\n".join(lines)

    def __repr__(self) -> str:
        return self.summary()

    @accepts_frames
    def predict(
        self, newdata: Optional[pd.DataFrame] = None, se: bool = False
    ) -> Union[pd.Series, pd.DataFrame]:
        """Density (probability, for categorical variables) at the rows of
        ``newdata``. With ``se=True`` also the standard error, that of a
        sample mean of kernel values, and the pointwise interval; the
        smoothing bias is not part of it."""
        return self._evaluate(newdata, "pdf", se)

    @accepts_frames
    def cdf(
        self, newdata: Optional[pd.DataFrame] = None, se: bool = False
    ) -> Union[pd.Series, pd.DataFrame]:
        """Probability that every continuous and ordered variable is at most
        its value in the row and every unordered variable equals it."""
        return self._evaluate(newdata, "cdf", se)

    def probabilities(self) -> pd.Series:
        """Estimated probability of every cell of categorical variables."""
        if self._mixed.c_names:
            raise MethodIncompatibility(
                "sp.npdensity: probabilities() needs categorical variables only; "
                f"{self._mixed.c_names} are continuous.",
                recovery_hint="Use predict(newdata) for a density.",
            )
        cells = pd.MultiIndex.from_product(self._mixed.levels, names=self.variables)
        p = self.predict(cells.to_frame(index=False))
        index = cells if len(self.variables) > 1 else cells.get_level_values(0)
        return pd.Series(p.to_numpy(), index=index, name="probability")

    def plot(self, ax: Any = None, n_grid: int = 100) -> Any:
        """The density of one variable (line or bars) or of two continuous
        variables (contours)."""
        import matplotlib.pyplot as plt

        m = self._mixed
        if ax is None:
            _, ax = plt.subplots(figsize=(7, 4.5))
        if not m.c_names and len(self.variables) == 1:
            p = self.probabilities()
            ax.bar([str(v) for v in p.index], p.to_numpy())
            ax.set_xlabel(self.variables[0])
            ax.set_ylabel("probability")
            return ax
        if m.d_names or len(m.c_names) > 2:
            raise MethodIncompatibility(
                "sp.npdensity: plot() draws one variable or two continuous ones.",
                recovery_hint="Evaluate predict(newdata) on the slice wanted.",
            )
        grids = []
        for j in range(len(m.c_names)):
            pad = 3.0 * min(self._bw[j], np.std(m.xc[:, j]))
            lo, hi = m.xc[:, j].min() - pad, m.xc[:, j].max() + pad
            grids.append(np.linspace(lo, hi, n_grid))
        if len(grids) == 1:
            f = self.predict(pd.DataFrame({m.c_names[0]: grids[0]}))
            ax.plot(grids[0], f.to_numpy(), lw=2)
            ax.set_xlabel(m.c_names[0])
            ax.set_ylabel("density")
            return ax
        a, b = np.meshgrid(*grids)
        new = pd.DataFrame({m.c_names[0]: a.ravel(), m.c_names[1]: b.ravel()})
        ax.contour(a, b, self.predict(new).to_numpy().reshape(a.shape), levels=10)
        ax.set_xlabel(m.c_names[0])
        ax.set_ylabel(m.c_names[1])
        return ax

    def _evaluate(
        self, newdata: Optional[pd.DataFrame], what: str, se: bool
    ) -> Union[pd.Series, pd.DataFrame]:
        m = self._mixed
        if newdata is None:
            x0, c0, ok = m.xc, m.codes, np.ones(m.n, dtype=bool)
            index = self.density.index
        else:
            x0, c0, ok = m.encode(newdata, "sp.npdensity")
            index = newdata.index
        mean, var = np.full(len(index), np.nan), np.full(len(index), np.nan)
        rows = np.flatnonzero(ok)
        step = max(1, 4_000_000 // m.n)
        for i in range(0, rows.size, step):
            r = rows[i : i + step]
            K = self._dk.weights(x0[r], c0[r], m.xc, m.codes, self._bw, what)
            mean[r] = K.mean(axis=1)
            if se:
                var[r] = K.var(axis=1, ddof=1) / m.n
        name = "density" if what == "pdf" else "probability"
        if not se:
            return pd.Series(mean, index=index, name=name)
        return with_interval(
            pd.DataFrame({name: mean}, index=index), var, self.alpha, name
        )


def density_setup(
    data: pd.DataFrame,
    names: List[str],
    unordered: Union[None, str, Sequence[str]],
    ordered: Union[None, str, Sequence[str]],
    kernels: Tuple[str, int, str, str],
    alpha: float,
    fn: str,
) -> Tuple[pd.DataFrame, MixedData, ProductKernel]:
    """Checked estimation sample and product kernel of a density."""
    if not isinstance(data, pd.DataFrame):
        raise MethodIncompatibility(
            f"{fn}: data must be a pandas DataFrame.",
            recovery_hint="Pass the variables as columns of a DataFrame.",
        )
    if not (isinstance(alpha, (int, float)) and 0.0 < float(alpha) < 1.0):
        raise MethodIncompatibility(
            f"{fn}: alpha must lie strictly between 0 and 1; got {alpha!r}.",
            recovery_hint="alpha=0.05 gives 95% intervals.",
        )
    uno = as_name_list(unordered, "unordered", fn)
    ordr = as_name_list(ordered, "ordered", fn)
    kinds = MixedData.declare(data, names, uno, ordr, fn)
    frame = data[names].dropna()
    need_rows(len(frame), 5, fn)
    mixed = MixedData.from_frame(frame, names, kinds, fn)
    flat = [v for v, s in zip(mixed.c_names, np.ptp(mixed.xc, axis=0)) if not s > 0]
    flat += [v for v, c in zip(mixed.d_names, mixed.n_cat) if c < 2]
    if flat:
        raise DataInsufficient(
            f"{fn}: {flat} do not vary in the estimation sample.",
            recovery_hint="Drop constant variables.",
        )
    return frame, mixed, ProductKernel(mixed, *kernels, fn)


def check_rule(
    rule: str, allowed: Sequence[str], order: int, n: int, limit: int, fn: str
) -> str:
    """The bandwidth rule in lower case, refused where it cannot work."""
    key = rule.lower().replace("-", "_").replace(".", "_")
    if key not in allowed:
        raise MethodIncompatibility(
            f"{fn}: bandwidth={rule!r} is not available.",
            recovery_hint="Use " + ", ".join(map(repr, allowed)) + " or numbers.",
        )
    if key == "cv_ml" and order > 2:
        raise MethodIncompatibility(
            f"{fn}: likelihood cross-validation needs a positive density "
            f"estimate; a kernel of order {order} takes negative values.",
            recovery_hint="Use bandwidth='cv_ls' or order=2.",
        )
    if key != "rot" and n > limit:
        raise MethodIncompatibility(
            f"{fn}: bandwidth={rule!r} compares all pairs of observations many "
            f"times; it is limited to n <= {limit}.",
            recovery_hint="Use bandwidth='rot', or select on a random subsample "
            "and rescale by (n_sub / n)^(1 / (4 + q)), q continuous variables.",
        )
    return key


def rule_of_thumb(mixed: MixedData, kernel: ProductKernel) -> np.ndarray:
    p = kernel.ck.order
    lam = np.minimum(mixed.n ** (-2.0 / (2.0 * p + kernel.q)), kernel.upper)
    return np.concatenate([reference_bandwidths(mixed.xc, mixed.n, p), lam])


def npdensity(
    data: pd.DataFrame,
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
) -> NPDensityResult:
    """Kernel estimate of the joint density of variables of any type.

    Parameters
    ----------
    data : pandas.DataFrame
        Rows with a missing value in a variable used are dropped.
    x : str or list of str
        Variables. Numeric columns are continuous; categorical, boolean and
        text columns are unordered (ordered if their dtype is an ordered
        categorical).
    unordered, ordered : str or list of str, optional
        Variables to treat as unordered / ordered categories whatever their
        dtype.
    kernel : str, default 'gaussian'
        Kernel of the continuous variables: 'gaussian', 'epan'
        (unit-variance Epanechnikov, np's 'epanechnikov'), 'epanechnikov'
        (support [-1, 1]), 'uniform', 'triangular', 'biweight',
        'triweight', 'cosine', 'parzen'.
    order : {2, 4, 6, 8}, default 2
        Order of the kernel; above 2 the estimate can be negative.
    unordered_kernel : {'aitchison-aitken', 'li-racine'}
        ``1 - lam`` on the category and ``lam / (c - 1)`` elsewhere, or 1
        and ``lam`` scaled to add up to one (the same family in another
        parameter).
    ordered_kernel : {'racine-li-yan', 'li-racine', 'wang-van-ryzin'}
        ``lam^|d|`` scaled to add up to one over the categories present; the
        same scaled over all integers; or ``1 - lam`` and ``(1 - lam)
        lam^|d| / 2``. The last two put mass on integers outside the
        support, so estimated probabilities add up to less than one.
    bandwidth : {'cv_ml', 'cv_ls', 'rot'}, number, list or dict
        ``'cv_ml'`` (default): likelihood cross-validation. ``'cv_ls'``:
        least-squares cross-validation of the integrated squared error.
        ``'rot'``: ``1.06 min(sd, IQR/1.349) n^(-1/(2 order + q))`` (R np
        also takes the median absolute deviation into the minimum), and
        ``n^(-2/(2 order + q))`` for categorical variables. Numbers are
        used as given, one per variable in the order of ``x`` or by name.
    alpha : float, default 0.05
        Level of the pointwise intervals.
    nstart : int, default 4
        Number of starting points from which the bandwidth search is run.

    Returns
    -------
    NPDensityResult
        ``density``, ``bandwidths``, ``predict()``, ``cdf()``,
        ``probabilities()``, ``plot()``.

    Notes
    -----
    A smoothing parameter at its upper bound means that the sample does not
    reject a uniform distribution of that variable: the estimate shrinks
    cell frequencies towards it and has a smaller mean squared error than
    the frequencies.

    Likelihood cross-validation oversmooths under heavy tails, where an
    isolated observation has no neighbours at any small bandwidth; compare
    ``'cv_ls'`` then.

    *Other software.* At the same bandwidths the estimates equal np
    ``npudens`` (``ukertype`` / ``okertype`` as above; np's defaults are
    'aitchisonaitken' and 'liracine'), and the criteria equal
    ``npudensbw``'s with those defaults. The value np 0.70 reports for
    ``okertype = "racineliyan"`` is not that of the criterion at the
    bandwidth it reports and is not reproduced.

    .. versionchanged:: 1.62.0
        The ``'cv_ls'`` search runs in rescaled units. It stopped on an
        absolute tolerance, so that for a variable in very large units it
        could end away from the minimum.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(2)
    >>> df = pd.DataFrame({"w": rng.normal(size=250),
    ...                    "g": rng.choice(["a", "b", "c"], 250)})
    >>> fit = sp.npdensity(df, x=["w", "g"])
    >>> new = pd.DataFrame({"w": [0.0], "g": ["a"]})
    >>> bool(abs(fit.predict(new).iloc[0] - 0.4 / 3) < 0.05)
    True
    >>> cells = sp.npdensity(df, x="g").probabilities()
    >>> round(float(cells.sum()), 10)
    1.0

    References
    ----------
    [@li2007nonparametric], [@aitchison1976multivariate], [@wang1981class],
    [@racine2020kernel]
    """
    require_choice(
        ordered_kernel,
        ("racine-li-yan", "li-racine", "wang-van-ryzin"),
        argument="ordered_kernel",
        function="npdensity",
    )
    fn = "sp.npdensity"
    names = as_name_list(x, "x", fn)
    if not names:
        raise MethodIncompatibility(
            f"{fn}: x is empty.", recovery_hint="Name at least one variable."
        )
    frame, mixed, prod = density_setup(
        data,
        names,
        unordered,
        ordered,
        (kernel, order, unordered_kernel, ordered_kernel),
        alpha,
        fn,
    )
    dk = DensityKernel(prod)
    criterion, info = None, None
    if not isinstance(bandwidth, str):
        bw = resolve_bandwidth(
            bandwidth, mixed.c_names, mixed.d_names, names, prod.upper, fn
        )
    else:
        rule = check_rule(
            bandwidth, ("cv_ml", "cv_ls", "rot"), prod.ck.order, mixed.n, _MAX_CV_N, fn
        )
        if rule == "rot":
            bw = rule_of_thumb(mixed, prod)
        else:
            bw, info = search_bandwidths(
                joint_criterion(dk, mixed.xc, mixed.codes, rule),
                prod,
                mixed.xc,
                f"{fn}(bandwidth={rule!r})",
                nstart,
                size=density_size(mixed.xc) if rule == "cv_ls" else 1.0,
            )
            criterion = float(info["criterion"])
    f = np.empty(mixed.n)
    step = max(1, 4_000_000 // mixed.n)
    for i in range(0, mixed.n, step):
        sl = slice(i, i + step)
        f[sl] = dk.weights(
            mixed.xc[sl], mixed.codes[sl], mixed.xc, mixed.codes, bw
        ).mean(axis=1)
    by_name = pd.Series(bw, index=[*mixed.c_names, *mixed.d_names])
    return NPDensityResult(
        density=pd.Series(f, index=frame.index, name="density"),
        bandwidths=by_name[names],
        criterion=criterion,
        nobs=mixed.n,
        alpha=float(alpha),
        variables=names,
        model_info={
            "kernel": prod.ck.name,
            "kernel_order": prod.ck.order,
            "unordered_kernel": unordered_kernel,
            "ordered_kernel": ordered_kernel,
            "kinds": mixed.kinds,
            "bandwidth_rule": bandwidth if isinstance(bandwidth, str) else "user",
            "bandwidth_search": info,
        },
        dk=dk,
        mixed=mixed,
        bw=bw,
    )
