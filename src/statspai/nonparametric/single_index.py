"""Semiparametric single-index models: Ichimura's least squares and the
Klein-Spady likelihood for a binary outcome."""

from __future__ import annotations

import warnings
from typing import Any, List, Literal, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import qmc

from .._default_change import external_stacklevel
from .._frame_input import accepts_frames
from ..core._call_record import records_call
from ..core._linalg import lstsq as _lstsq
from ..core._units import binary_scale
from ..core.results import EconometricResults
from ..exceptions import (
    AssumptionWarning,
    ConvergenceWarning,
    DataInsufficient,
    IdentificationFailure,
    MethodIncompatibility,
)
from ._index_screen import screen_klein_spady
from ._np_kernels import continuous_kernel
from ._np_semi_common import (
    RefitSpec,
    check_choice,
    check_count,
    complete_rows,
    name_list,
    numeric_columns,
)

__all__ = ["single_index", "SingleIndexResult"]

_TINY = 1e-300
_CLIP = 1e-12
_PERFECT = 1e-6  # criterion at which every outcome is predicted without error
_NARROW = 0.5  # of the rule of thumb: a narrower maximum gives a warning


class _Index:
    """Leave-one-out local constant regression of ``y`` on ``X b`` with
    ``b = (1, theta)``, its criterion and gradient."""

    def __init__(self, y: np.ndarray, X: np.ndarray, kernel: str, binary: bool):
        self.y, self.X, self.binary = y, X, binary
        self.n, self.k = X.shape
        self.kern = continuous_kernel(kernel, 2, "single_index")
        self.smooth = self.kern.name == "gaussian" and self.kern.order == 2

    def _kernel(self, v: np.ndarray, h: float) -> Tuple[np.ndarray, np.ndarray]:
        """``K(u)`` and ``K'(u)`` with ``u_ij = (v_j - v_i) / h``."""
        u = (v[None, :] - v[:, None]) / h
        if self.smooth:
            K = np.exp(-0.5 * u * u)
            return K, -u * K
        return np.asarray(self.kern(u)), np.asarray(self.kern.deriv(u))

    def index(self, theta: np.ndarray) -> np.ndarray:
        return np.asarray(self.X[:, 0] + self.X[:, 1:] @ theta)

    def criterion(
        self, theta: np.ndarray, logh: float, y: Optional[np.ndarray] = None
    ) -> Tuple[float, np.ndarray]:
        """Mean squared leave-one-out error, or minus the mean
        log likelihood, and its gradient in ``(theta, log h)``."""
        y = self.y if y is None else y
        h = float(np.exp(logh))
        v = self.index(theta)
        K, dK = self._kernel(v, h)
        np.fill_diagonal(K, 0.0)
        np.fill_diagonal(dK, 0.0)
        D = K.sum(axis=1)
        far = np.flatnonzero(D <= _TINY)
        if self.binary and self.smooth and far.size:
            # More than 37 bandwidths from every other row, where the kernel
            # underflows. The likelihood is still defined: the prediction is
            # a ratio, so the row is computed relative to its nearest row.
            u = (v[None, :] - v[far, None]) / h
            q = u * u
            q[np.arange(far.size), far] = np.inf
            K[far] = np.exp(-0.5 * (q - q.min(axis=1)[:, None]))
            dK[far] = -u * K[far]
            D[far] = K[far].sum(axis=1)
        if np.any(D <= _TINY):
            return float("inf"), np.zeros(self.k)
        G = K @ y / D
        S = dK * (y[None, :] - G[:, None])  # d G_i / d v_j times h D_i
        if self.binary:
            P = np.clip(G, _CLIP, 1.0 - _CLIP)
            value = -float(np.mean(y * np.log(P) + (1.0 - y) * np.log1p(-P)))
            w = np.where((G > _CLIP) & (G < 1.0 - _CLIP), (P - y) / (P * (1 - P)), 0.0)
        else:
            value = float(np.mean((y - G) ** 2))
            w = 2.0 * (G - y)
        w = w / (D * h * self.n)
        # sum_i w_i sum_j S_ij (x_j - x_i)
        dt = (w @ S) @ self.X[:, 1:] - (w * S.sum(axis=1)) @ self.X[:, 1:]
        # d u / d log h = -u
        dh = -float(w @ ((S @ v) - v * S.sum(axis=1)))
        return value, np.concatenate([dt, [dh]])

    def fit_at(
        self, v0: np.ndarray, v: np.ndarray, h: float, y: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(G, G', weights)`` of the regression at the points ``v0``."""
        u = (v[None, :] - v0[:, None]) / h
        if self.smooth:
            K = np.exp(-0.5 * u * u)
            dK = u * K / h
        else:
            K, dK = np.asarray(self.kern(u)), -np.asarray(self.kern.deriv(u)) / h
        D = K.sum(axis=1)
        D = np.where(D <= _TINY, np.nan, D)
        G = K @ y / D
        return G, (dK @ y - G * dK.sum(axis=1)) / D, K / D[:, None]


class SingleIndexResult(EconometricResults):
    """Result of ``sp.single_index``.

    ``params``, ``std_errors``, ``vcov()``, ``conf_int()``, ``sp.test`` and
    ``sp.lincom`` refer to the free index coefficients; the base variable
    has the coefficient 1 and is not listed.

    Attributes
    ----------
    index_coefficients : Series
        All index coefficients, the 1 of the base variable included.
    index : ndarray
        ``x'b`` at the observations.
    g_prime : ndarray
        Derivative of the link function at the observations.
    average_derivatives : Series
        ``mean(G'(x'b)) b``: average partial effects, which do not depend
        on the normalisation.
    bandwidth : float
        Bandwidth of the link function, in units of the index.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> df = pd.DataFrame(rng.normal(size=(100, 2)), columns=["a", "b"])
    >>> df["y"] = np.tanh(df.a + 0.5 * df.b) + 0.2 * rng.normal(size=100)
    >>> r = sp.single_index(df, "y", ["a", "b"], n_starts=1)
    >>> isinstance(r, sp.SingleIndexResult)
    True
    >>> float(r.index_coefficients["a"])
    1.0
    """

    _citation_keys = ("ichimura1993semiparametric",)
    index_coefficients: pd.Series
    index: np.ndarray
    g_prime: np.ndarray
    average_derivatives: pd.Series
    bandwidth: float
    _refit_spec: Optional[RefitSpec]
    _engine: _Index
    _x: List[str]

    @accepts_frames
    def predict(
        self, data: Optional[pd.DataFrame] = None, what: str = "mean", **_: Any
    ) -> np.ndarray:
        """Predicted mean (probability) at ``data``.

        Parameters
        ----------
        data : DataFrame, optional
            Rows with the columns of ``x``. Default: the estimation sample.
        what : {"mean", "index", "derivative"}, default "mean"
            ``G(x'b)``, ``x'b`` or ``G'(x'b)``.

        Returns
        -------
        ndarray
            Missing where no observation lies within the bandwidth.
        """
        check_choice(
            what, ("mean", "index", "derivative"), "what", "single_index.predict"
        )
        e = self._engine
        theta = self.params.to_numpy(dtype=float)
        if data is None:
            v0 = self.index
        else:
            from .._input_validation import check_columns

            names = self._x
            check_columns(data, {v: v for v in names}, function="single_index.predict")
            X0 = data[names].to_numpy(dtype=float)
            v0 = X0[:, 0] + X0[:, 1:] @ theta
        if what == "index":
            return np.asarray(v0)
        g, d, _w = e.fit_at(v0, self.index, self.bandwidth, e.y)
        return g if what == "mean" else d

    def plot(  # type: ignore[override]
        self, ax: Any = None, points: bool = True
    ) -> Any:
        """Plot the link function against the index."""
        import matplotlib.pyplot as plt

        if ax is None:
            _, ax = plt.subplots()
        o = np.argsort(self.index)
        if points:
            ax.scatter(self.index, self._engine.y, s=10, alpha=0.4)
        ax.plot(self.index[o], self.predict()[o])
        ax.set_xlabel("index x'b")
        ax.set_ylabel("G(x'b)")
        return ax


@records_call("single_index")
def single_index(
    data: pd.DataFrame,
    y: str,
    x: Sequence[str],
    method: str = "ichimura",
    bandwidth: Union[str, float] = "cv",
    base: Optional[str] = None,
    kernel: str = "gaussian",
    vce: Optional[str] = None,
    cluster: Optional[str] = None,
    start: Optional[Sequence[float]] = None,
    n_starts: int = 4,
    alpha: float = 0.05,
    search: Literal["local", "global"] = "local",
) -> SingleIndexResult:
    """Semiparametric single-index model ``E[y | x] = G(x'b)``.

    The link function ``G`` is unknown and estimated by kernel regression
    on the index. ``"ichimura"`` minimises the leave-one-out sum of
    squares (Ichimura 1993 [@ichimura1993semiparametric]; with the
    bandwidth, Hardle, Hall and Ichimura 1993 [@hardle1993optimal]);
    ``"klein-spady"`` maximises the leave-one-out log likelihood of a
    binary outcome and reaches the semiparametric efficiency bound (Klein
    and Spady 1993 [@klein1993efficient]). R ``np::npindex``, Stata ``sls``.

    Parameters
    ----------
    data : DataFrame
        The sample.
    y : str
        Outcome; 0/1 for ``"klein-spady"``.
    x : sequence of str
        Two or more numeric regressors, no constant (location and scale are
        not identified).
    method : {"ichimura", "klein-spady"}, default "ichimura"
        Criterion.
    bandwidth : "cv" or float, default "cv"
        ``"cv"`` minimises the criterion over the coefficients and the
        bandwidth together. A number fixes the bandwidth.
    base : str, optional
        Regressor whose coefficient is set to 1: continuous, and known to
        matter. Default: the first of ``x``.
    kernel : str, default "gaussian"
        Kernel of the index; not ``"uniform"``, whose link estimate has no
        slope. With ``"triangular"`` and ``"epanechnikov"`` the criterion
        has many small local minima: the search takes about thirty times as
        long, and the standard errors are settled to about 1%. With a kernel
        of bounded support every row must have a neighbour within the
        bandwidth. ``npindex`` predicts zero for a row that has none, so its
        optimum can be a smaller bandwidth that isolates rows with an outcome
        near zero, and changes when a constant is added to the outcome.
    vce : str, optional
        ``"robust"`` (default for ``"ichimura"``), ``"nonrobust"`` (error
        variance constant; for ``"klein-spady"``, its default, the inverse
        information) or ``"cluster"``.
    cluster : str, optional
        Cluster column; implies ``vce="cluster"``.
    start : sequence of float, optional
        Starting values of the free coefficients, in the order of ``x``
        without ``base``. With ``method="klein-spady"`` one of the
        searches always starts there, and ``n_starts=1`` makes no other.
    n_starts : int, default 4
        Local searches. The candidates are the least-squares ratios, the
        signs and a fixed set of directions; the criterion often has
        several minima.
    alpha : float, default 0.05
        Significance level of the intervals.
    search : {"local", "global"}, default "local"
        Where the search for the maximum of the Klein-Spady likelihood looks.
        ``"local"`` makes the ``n_starts`` searches above. ``"global"`` adds
        searches from the best of 256 (two regressors), 1,024 (three) or
        2,048 directions, each on 14 bandwidths; with ``n_starts`` above 4 the
        screen is repeated with twice the directions, above 8 with four times
        as many, and so on. It ends at the higher maximum, which in small
        samples is often the worse estimate: see the notes. For
        ``method="klein-spady"`` with the gaussian kernel only.

    Returns
    -------
    SingleIndexResult

    Notes
    -----
    With ``r_i = G'(v_i) (x_i - E[x | v_i])`` for the free regressors, the
    robust covariance is ``A^-1 (sum u_i^2 r_i r_i') A^-1``, ``A = sum r_i
    r_i'``; this is ``vcov`` of ``npindex(method = "ichimura")``. Leaving
    out the projection on the index, or treating ``G`` as known, gives
    standard errors that are too small. For ``"klein-spady"`` the
    information is ``sum r_i r_i' / (G_i (1 - G_i))``. Standard errors take
    the bandwidth as given. In small samples they are too short with the
    cross-validated bandwidth: in a simulation with ``"ichimura"`` the 95%
    intervals covered 86% at ``n = 150`` and 91% at ``n = 400``; with
    ``1.06 s n^(-1/5)`` given as ``bandwidth`` they covered 95%. With
    ``"klein-spady"`` the problem is larger, see below.

    The likelihood of ``"klein-spady"`` has many local maxima, and the default
    search can end at one that is not the highest (in 12 of 30 simulated
    samples). ``search="global"`` looks for the highest one. With two or three
    regressors it found the highest maximum known in all of 77 simulated
    samples, 47 of them compared with 250 random starts. With four or five
    regressors it can still miss it: in 1 of 14 samples 300 to 600 random
    starts ended higher, and in 8 of 20 small samples a much larger search
    did. A larger ``n_starts`` never ends at a lower likelihood.

    The highest maximum is what defines the estimator, but in small samples
    it is often at a small bandwidth that follows the noise, and its standard
    errors are then far too short. In a simulation with normal regressors and
    logistic errors the 95% intervals after ``search="global"`` covered

    ==========  =====  ================  =====================================
    regressors  ``n``  coverage of 95%   angle to the true coefficients (RMS)
    ==========  =====  ================  =====================================
    2           150    75%               14 degrees
    2           400    78%               7
    3           150    52%               19
    3           400    71%               10
    4           200    16%               23
    5           300    15%               21
    ==========  =====  ================  =====================================

    In a second simulation with three regressors the default search covered 70%
    at ``n = 150`` and 81% at ``n = 400``, the global one 47% and 72% in the
    same samples, and the default was nearer to the true coefficients (16 against
    19 degrees, 8 against 9). This is why it is the default. In 7 samples of
    1,000 or more rows without heavy tails both ended at the same maximum.

    The bandwidth tells the bad fits from the good ones: below half the rule of
    thumb ``1.06 s n^(-1/5)`` the intervals covered 25% (global) and 37%
    (local), above it 90% and 91%. The function warns in the first case. Refitting
    those samples with the rule of thumb as ``bandwidth`` raised the coverage
    with three to five regressors to between 86% and 95%, and brought the
    coefficients nearer to the truth.

    With strong signals or many regressors for the sample, each outcome can
    even agree with that of the nearest row for a whole set of directions. The
    likelihood is then highest at a bandwidth of zero, where the link has no
    slope and no coefficient is identified. The function passes over such a
    maximum with a warning, and reports the best one that has a slope.

    Stata ``sls`` restricts the bandwidth to 0.4-1.6 times a pilot value
    and trims 1% at each end: at its bandwidth, without trimming, the
    estimates coincide.

    .. versionchanged:: 1.62.0
        The bandwidth search runs in rescaled units. It stopped on absolute
        tolerances, so that with an outcome or a regressor in very large or
        very small units it could end away from the minimum.

    .. versionchanged:: 1.67.0
        With a kernel of bounded support the search could stop far from the
        minimum. ``kernel="uniform"`` is refused.

    .. versionchanged:: 1.68.0
        ``search="global"``. Rows more than 37 bandwidths from every other
        row, common with heavy-tailed regressors, no longer rule a bandwidth
        out in ``method="klein-spady"``. A bandwidth below half the rule of
        thumb gives a warning. With ``method="klein-spady"`` a search always
        starts from ``start``; it was used only when it was among the best
        candidates.

    References
    ----------
    [@ichimura1993semiparametric], [@hardle1993optimal],
    [@klein1993efficient]

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(1)
    >>> df = pd.DataFrame(rng.normal(size=(150, 2)), columns=["a", "b"])
    >>> df["y"] = np.sin(df.a - 0.5 * df.b) + 0.2 * rng.normal(size=150)
    >>> r = sp.single_index(df, "y", ["a", "b"], n_starts=2)
    >>> bool(abs(r.params["b"] + 0.5) < 0.1)
    True
    """
    fn = "single_index"
    check_choice(method, ("ichimura", "klein-spady"), "method", fn)
    check_choice(search, ("local", "global"), "search", fn)
    n_starts = check_count(n_starts, "n_starts", fn, 1)
    binary = method == "klein-spady"
    vce = (
        "cluster"
        if cluster is not None
        else (vce or ("nonrobust" if binary else "robust"))
    )
    check_choice(vce, ("nonrobust", "robust", "cluster"), "vce", fn)
    if vce == "cluster" and cluster is None:
        raise MethodIncompatibility(
            f"{fn}: vce='cluster' needs cluster=.", recovery_hint="Name the column."
        )
    if kernel == "uniform":
        raise MethodIncompatibility(
            f"{fn}: the search and the standard errors need the slope of the link, "
            "and the estimate with the uniform kernel is a step function.",
            recovery_hint="Use kernel='gaussian' or another continuous kernel.",
        )
    if search == "global" and not (binary and kernel == "gaussian"):
        raise MethodIncompatibility(
            f"{fn}: search='global' is for method='klein-spady' with the gaussian "
            f"kernel, got method={method!r}, kernel={kernel!r}.",
            recovery_hint="Use search='local' with a larger n_starts.",
        )
    xs = name_list(x, "x", fn)
    if len(xs) < 2 or y in xs:
        raise MethodIncompatibility(
            f"{fn}: x needs two or more regressors other than y, got {xs}.",
            recovery_hint="With one regressor use sp.npregress.",
        )
    if base is not None:
        if base not in xs:
            raise MethodIncompatibility(
                f"{fn}: base={base!r} is not in x.", recovery_hint=f"Use one of {xs}."
            )
        xs = [base, *[v for v in xs if v != base]]
    frame, rows = complete_rows(data, [y, *xs, *([cluster] if cluster else [])], fn)
    yv = numeric_columns(frame, [y], fn)[:, 0]
    X = numeric_columns(frame, xs, fn)
    _check_design(X, xs, fn)
    if binary and not set(np.unique(yv)) == {0.0, 1.0}:
        raise MethodIncompatibility(
            f"{fn}: method='klein-spady' needs an outcome with the values 0 and 1.",
            recovery_hint="Use method='ichimura' for other outcomes.",
        )
    n, k = X.shape
    if n < 5 * k:
        raise DataInsufficient(
            f"{fn}: {n} observations for {k} regressors.",
            recovery_hint="Use fewer regressors.",
            diagnostics={"n": n},
        )
    # standardised regressors: the search works on coefficients of equal size
    sd = X.std(axis=0, ddof=1)
    engine = _Index(yv, (X - X.mean(axis=0)) / sd, kernel, binary)
    fixed = None
    if isinstance(bandwidth, str):
        check_choice(bandwidth, ("cv",), "bandwidth", fn)
    else:
        fixed = float(bandwidth)
        if not (np.isfinite(fixed) and fixed > 0):
            raise MethodIncompatibility(
                f"{fn}: bandwidth must be positive, got {bandwidth!r}.",
                recovery_hint="Use bandwidth='cv'.",
            )
    first = None
    if start is not None:
        first = np.asarray(start, dtype=float).reshape(-1) * sd[1:] / sd[0]
        if first.size != k - 1:
            raise MethodIncompatibility(
                f"{fn}: start needs {k - 1} values, got {first.size}.",
                recovery_hint="Leave out the base variable.",
            )
    theta, h, value, ok, passed = _search(
        engine, None if fixed is None else fixed / sd[0], first, n_starts, search
    )
    if passed is not None:
        _warn_flat(passed, value)
    if not ok:
        warnings.warn(
            f"{fn}: the search did not converge; the best point found is used.",
            ConvergenceWarning,
            stacklevel=2,
        )
    coef = theta * sd[0] / sd[1:]
    h_index = h * sd[0]
    raw = _Index(yv, X, kernel, binary)
    v = raw.index(coef)
    G, slope, W = raw.fit_at(v, v, h_index, yv)
    resid = yv - G
    code = None if cluster is None else pd.factorize(frame[cluster].to_numpy())[0]
    if passed is not None and not value > passed:
        cov = np.full((k - 1, k - 1), np.nan)
    else:
        cov = _index_covariance(X[:, 1:], slope, W, G, resid, binary, vce, code)
    names = pd.Index(xs[1:])
    full = pd.Series([1.0, *coef], index=xs)
    res = SingleIndexResult(
        params=pd.Series(coef, index=names),
        std_errors=pd.Series(np.sqrt(np.diag(cov)), index=names),
        model_info={
            "model_type": "Semiparametric single-index model",
            "method": (
                "Klein-Spady likelihood" if binary else "Ichimura least squares"
            ),
            "base": f"{xs[0]} (coefficient 1)",
            "kernel": kernel,
            "robust": vce,
            "cluster": cluster,
            "alpha": alpha,
            "converged": bool(ok),
            "inference_distribution": "normal",
        },
        data_info={
            "nobs": n,
            "df_model": k - 1,
            "dependent_var": y,
            "var_names": list(names),
            "var_cov": cov,
            "residuals": resid,
            "fitted_values": G,
            "sample_index": pd.Index(data.index[rows]),
        },
        diagnostics={
            "Bandwidth": h_index,
            "Criterion": value,
            "R-squared": float(np.corrcoef(yv, G)[0, 1] ** 2),
        },
    )
    if binary:
        res.diagnostics["Log-Likelihood (leave-one-out)"] = -value * n
        rule = _rule_of_thumb(v)
        res.diagnostics["Bandwidth / rule of thumb"] = h_index / rule
        if fixed is None and h_index < _NARROW * rule:
            _warn_narrow(h_index, rule)
        res._citation_keys = ("klein1993efficient",)  # type: ignore[misc]
    res.alpha = alpha
    res.index_coefficients = full
    res.index, res.g_prime, res.bandwidth = v, slope, h_index
    res.average_derivatives = full * float(np.mean(slope))
    res._engine, res._x = raw, xs
    res._refit_spec = (
        None
        if binary
        else RefitSpec(
            y=yv,
            fitted=G,
            refit=lambda Y: _refit(engine, theta, h, Y),
            frame=frame[xs],
            names=xs,
            rows=rows,
            label="single-index model",
        )
    )
    return res


def _rule_of_thumb(v: np.ndarray) -> float:
    """``1.06 s n^(-1/5)``, ``s`` the smaller of the standard deviation and
    the interquartile range over 1.349 (heavy tails)."""
    low, high = np.quantile(v, [0.25, 0.75])
    sd, robust = float(np.std(v, ddof=1)), float(high - low) / 1.349
    return float(1.06 * (min(sd, robust) if robust > 0 else sd) * v.size ** (-0.2))


def _warn_flat(passed: float, value: float) -> None:
    found = value > passed
    then = (
        f"the best maximum with a slope is reported instead ({value:.4g})."
        if found
        else "no other maximum was found, so the coefficients mean nothing and "
        "the standard errors are NaN."
    )
    warnings.warn(
        AssumptionWarning(
            "single_index: the likelihood is highest where the bandwidth goes to "
            "zero and each row is predicted by its nearest row (criterion "
            f"{passed:.4g}). The link is flat there and no coefficient is "
            f"identified; {then}",
            recovery_hint="Set bandwidth=, or use fewer regressors.",
            diagnostics={"passed_over": passed, "criterion": value},
        ),
        stacklevel=external_stacklevel(),
    )


def _warn_narrow(h: float, rule: float) -> None:
    warnings.warn(
        AssumptionWarning(
            f"single_index: the likelihood is highest at the bandwidth {h:.4g}, "
            f"{h / rule:.2g} times the rule of thumb 1.06 s n^(-1/5) = {rule:.4g}. "
            "A maximum this narrow often follows the noise: in simulations the "
            "95% intervals of such fits covered the truth 25% to 37% of the time, "
            "against 90% for the other fits. Do not rely on the standard errors "
            f"before comparing with a wider bandwidth: bandwidth={rule:.4g}.",
            recovery_hint=f"Refit with bandwidth={rule:.4g} and compare.",
            diagnostics={"bandwidth": h, "rule_of_thumb": rule},
        ),
        stacklevel=external_stacklevel(),
    )


def _check_design(X: np.ndarray, xs: List[str], fn: str) -> None:
    sd = X.std(axis=0)
    flat = [v for v, s, m in zip(xs, sd, np.abs(X).max(axis=0)) if not s > 1e-12 * m]
    if flat:
        raise IdentificationFailure(
            f"{fn}: {flat} does not vary.",
            recovery_hint="Leave the constant out of x; the link absorbs it.",
        )
    Z = (X - X.mean(axis=0)) / sd
    if np.linalg.cond(Z) > 1e8:
        raise IdentificationFailure(
            f"{fn}: the regressors are collinear.",
            recovery_hint="Drop the redundant regressor.",
        )
    if np.unique(X[:, 0]).size < min(10, X.shape[0] // 4):
        warnings.warn(
            f"{fn}: the base variable {xs[0]!r} takes few values; the index "
            "coefficients are identified through a continuous base variable.",
            RuntimeWarning,
            stacklevel=3,
        )


def _starts(e: _Index, first: Optional[np.ndarray]) -> List[np.ndarray]:
    """Candidate coefficients: given, least squares, zero, and directions
    spread over the half sphere."""
    m = e.k - 1
    out = [] if first is None else [first]
    b = _lstsq(e.X, e.y - e.y.mean(), rcond=None)[0]
    if abs(b[0]) > 1e-3 * np.abs(b).max():
        out.append(np.clip(b[1:] / b[0], -50.0, 50.0))
    out.append(np.zeros(m))
    for s in (1.0, -1.0):
        out.append(np.full(m, s))
    u = qmc.Halton(m, scramble=False).random(6 * m + 7)[1:]
    out.extend(np.tan((u - 0.5) * np.pi * 0.9))
    return out


def _search(
    e: _Index,
    h: Optional[float],
    first: Optional[np.ndarray],
    n_starts: int,
    search: str = "local",
) -> Tuple[np.ndarray, float, float, bool, Optional[float]]:
    """``(theta, h, criterion, converged, passed)``: ``passed`` is a lower
    criterion that was left out because the link is flat there."""
    m = e.k - 1
    # squared errors are measured in a power of two near the variance of the
    # outcome: the stopping rules are absolute below one
    level = 1.0 if e.binary else float(binary_scale(np.var(e.y)))

    def criterion(t: np.ndarray, lh: float) -> Tuple[float, np.ndarray]:
        v, g = e.criterion(t, lh)
        return v / level, g / level

    spread = float(np.sqrt(e.kern.moment))  # of the kernel; 1 if gaussian
    trials = []
    for t in _starts(e, first):
        rot = 1.06 * float(np.std(e.index(t), ddof=1)) * e.n ** (-0.2) / spread
        for start in [0.5 * rot, rot, 2.0 * rot] if h is None else [h]:
            lh = float(np.log(start))
            trials.append((criterion(t, lh)[0], t, lh))
    if not any(np.isfinite(v[0]) for v in trials):
        raise DataInsufficient(
            "single_index: the criterion is not finite at any starting point.",
            recovery_hint="Use a larger bandwidth or the gaussian kernel.",
        )
    trials.sort(key=lambda v: v[0])
    chosen: List[Tuple[float, np.ndarray, float]] = []
    for c in trials:
        if np.isfinite(c[0]) and all(not np.array_equal(c[1], d[1]) for d in chosen):
            chosen.append(c)
        if len(chosen) == n_starts:
            break
    compact = e.kern.support is not None
    if e.binary and not compact:
        given = [v for v in trials if v[1] is first and np.isfinite(v[0])][:1]
        chosen = given + [c for c in chosen if c[1] is not first]
        if given and n_starts == 1:
            chosen = given
        elif search == "global":
            # The local searches stay in the pool: with many regressors they
            # can end below the best point of the screen.
            chosen += screen_klein_spady(e, h, _starts(e, first), n_starts)
    wall = 10.0 * (max(abs(c[0]) for c in chosen) + 1.0)

    def f(p: np.ndarray) -> Tuple[float, np.ndarray]:
        lh = p[m] if h is None else np.log(h)
        if lh < -300.0:  # the simplex search has no bounds
            return wall, np.zeros(p.size)
        v, g = criterion(p[:m], float(lh))
        if not np.isfinite(v):
            return wall, np.zeros(p.size)
        return v, g if h is None else g[:m]

    if compact:
        # the fit with the smooth kernel leads to the right neighbourhood
        smooth = _Index(e.y, e.X, "gaussian", e.binary)
        t, width, _, _, _ = _search(smooth, None, first, n_starts)
        lh = float(np.log(width / spread if h is None else h))
        for _ in range(60 if h is None else 1):
            v = criterion(t, lh)[0]
            if np.isfinite(v):
                chosen.append((v, t, lh))
                break
            lh += 0.1  # some observation has no neighbour yet
    kinks = compact and abs(float(e.kern.deriv(np.array([_edge(e)]))[0])) > 1e-6
    best: Any = None
    ends = []
    for v0, t, lh in chosen:
        p0 = np.append(t, lh) if h is None else t
        r = minimize(
            f,
            p0,
            jac=True,
            method="L-BFGS-B",
            bounds=[(None, None)] * m + ([(lh - 5.0, lh + 9.0)] if h is None else []),
            options={"maxiter": 400, "ftol": 1e-15, "gtol": 1e-9},
        )
        if not r.fun < v0:  # a step into the wall, where the gradient is zero
            r.x, r.fun, r.success = p0, v0, False
        if kinks:
            r = _past_the_kinks(f, r, rounds=8, tol=1e-6)
        ends.append(r)
        if best is None or r.fun < best.fun:
            best = r
    passed = None
    if e.binary and not compact:
        ends.sort(key=lambda r: float(r.fun))
        for r in ends:
            width = float(np.exp(r.x[m])) if h is None else h
            if r.fun > _PERFECT and _informative(e, r.x[:m], width):
                if r.fun > best.fun:
                    passed, best = float(best.fun), r
                break
        else:
            passed = float(best.fun) if best.fun <= _PERFECT else None
    if compact:
        best = _past_the_kinks(f, best, rounds=24, tol=1e-10)
    grad = f(best.x)[1]
    ok = bool(best.success) or float(np.abs(grad).max()) < 1e-5 * max(
        abs(best.fun), 1e-8
    )
    lh = best.x[m] if h is None else np.log(h)
    return best.x[:m], float(np.exp(lh)), float(best.fun) * level, ok, passed


def _informative(e: _Index, theta: np.ndarray, h: float) -> bool:
    """Whether the fitted link has a slope and the information an inverse.

    As the bandwidth goes to zero each row is predicted by its nearest row.
    Where all or nearly all of these predictions are right the likelihood is
    highest there, for a whole set of directions: the link is flat at every
    row and the maximum says nothing about the coefficients.
    """
    v = e.index(theta)
    G, slope, W = e.fit_at(v, v, h, e.y)
    if not float(np.abs(slope).max()) * h > 1e-6:
        return False
    try:
        _index_covariance(e.X[:, 1:], slope, W, G, e.y - G, True, "nonrobust", None)
    except IdentificationFailure:
        return False
    return True


def _edge(e: _Index) -> float:
    """Just inside the support of the kernel."""
    return float(e.kern.support or 0.0) * (1.0 - 1e-9)


def _past_the_kinks(f: Any, stop: Any, rounds: int, tol: float) -> Any:
    """The simplex search from where a gradient search stopped.

    With a triangular or Epanechnikov kernel the slope of the criterion jumps
    wherever a pair of observations enters the support. A gradient search can
    stop at such a kink, and the lowest of several stops need not lead to the
    lowest minimum, so every start is followed to its end. The size of the
    simplex alternates: a small one stays between two kinks.
    """
    best, idle = stop, 0
    for i in range(rounds):
        size = 0.2 if i % 2 else 0.02
        steps = size * np.maximum(np.abs(best.x), 0.1)
        r = minimize(
            lambda p: f(p)[0],
            best.x,
            method="Nelder-Mead",
            options={
                "initial_simplex": np.vstack([best.x, best.x + np.diag(steps)]),
                "xatol": tol,
                "fatol": 1e-5 * tol,
                "maxiter": 2000,
            },
        )
        gain = best.fun - r.fun
        if gain > 0:
            r.success = stop.success or bool(r.success)
            best = r
        idle = 0 if gain > 1e-3 * tol * max(abs(best.fun), 1e-8) else idle + 1
        if idle == 2:
            break
    return best


def _index_covariance(
    Z: np.ndarray,
    slope: np.ndarray,
    W: np.ndarray,
    G: np.ndarray,
    u: np.ndarray,
    binary: bool,
    vce: str,
    code: Optional[np.ndarray],
) -> np.ndarray:
    R = slope[:, None] * (Z - W @ Z)
    w: np.ndarray = np.ones(u.size)
    if binary:
        P = np.clip(G, 1e-6, 1.0 - 1e-6)
        w = 1.0 / (P * (1.0 - P))
    A = (R * w[:, None]).T @ R
    d = np.sqrt(np.diag(A))
    if not np.all(d > 0) or np.linalg.cond(A / np.outer(d, d)) > 1e12:
        raise IdentificationFailure(
            "single_index: the information matrix is singular; the estimated link "
            "is flat.",
            recovery_hint="Check that the base variable matters, or set the "
            "bandwidth.",
        )
    bread = np.linalg.inv(A)
    if vce == "nonrobust":
        return np.asarray(bread if binary else float(np.mean(u * u)) * bread)
    from ..core._vcov import sandwich_vcov

    return sandwich_vcov(
        bread,
        R * (w * u)[:, None],
        clusters=code,
        correction="none" if code is None else "cgm",
    )


def _refit(e: _Index, theta: np.ndarray, h: float, Y: np.ndarray) -> np.ndarray:
    """Fitted values for other outcomes, bandwidth fixed, coefficients
    searched again from the estimate."""
    out = np.empty_like(Y)
    lh = float(np.log(h))
    for b in range(Y.shape[1]):
        y = Y[:, b]
        level = float(binary_scale(np.var(y)))

        def f(t: np.ndarray, y: np.ndarray = y) -> Tuple[float, np.ndarray]:
            v, g = e.criterion(t, lh, y)
            v, g = v / level, g / level
            return (v, g[:-1]) if np.isfinite(v) else (1e10, np.zeros(t.size))

        r = minimize(
            f, theta, jac=True, method="L-BFGS-B", options={"maxiter": 60, "ftol": 1e-9}
        )
        v = e.index(r.x)
        out[:, b] = e.fit_at(v, v, h, y)[0]
    return out
