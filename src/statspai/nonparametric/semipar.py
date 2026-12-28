"""Partially linear regression by Robinson's double residual estimator."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .._frame_input import accepts_frames
from ..core._call_record import records_call
from ..core.results import EconometricResults
from ..exceptions import DataInsufficient, IdentificationFailure, MethodIncompatibility
from ._np_semi_common import (
    RefitSpec,
    Regressors,
    Smoother,
    check_choice,
    complete_rows,
    name_list,
    need_identified,
    numeric_columns,
)

__all__ = ["semipar", "SemiparResult"]

_VCE = ("nonrobust", "robust", "hc0", "hc2", "hc3", "cluster")


class SemiparResult(EconometricResults):
    """Result of ``sp.semipar``.

    The coefficients of the linear part behave like those of
    ``sp.regress`` (``params``, ``std_errors``, ``vcov()``,
    ``conf_int()``, ``sp.test``, ``sp.lincom``). The nonparametric part is
    in ``curve()`` and ``predict()``.

    Attributes
    ----------
    g : ndarray
        Estimated nonparametric component at the observations.
    g_se : ndarray
        Its pointwise standard errors, robust to heteroskedasticity. They
        hold the linear coefficients and the bandwidth fixed and do not
        correct the smoothing bias.
    bandwidths : DataFrame
        Bandwidths of each regression on ``z``: rows are the outcome, the
        linear regressors and ``g``, columns the variables of ``z``.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> df = pd.DataFrame({"x": rng.normal(size=80), "z": rng.uniform(0, 3, 80)})
    >>> df["y"] = df.x + np.sin(df.z) + 0.2 * rng.normal(size=80)
    >>> r = sp.semipar(df, "y", "x", "z", bandwidth="rot")
    >>> isinstance(r, sp.SemiparResult)
    True
    >>> r.curve().columns.tolist()
    ['z', 'g', 'se', 'ci_lower', 'ci_upper']
    """

    _citation_keys = ("robinson1988root",)
    g: np.ndarray
    g_se: np.ndarray
    bandwidths: pd.DataFrame
    _refit_spec: RefitSpec
    _smoother: Smoother
    _bw_g: np.ndarray
    _resid: np.ndarray
    _z: List[str]
    _x: List[str]

    def curve(self, newdata: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """Nonparametric component with pointwise confidence limits.

        Parameters
        ----------
        newdata : DataFrame, optional
            Values of ``z``. Default: the observations, sorted by the first
            variable of ``z``.

        Returns
        -------
        DataFrame
            ``z``, ``g``, ``se``, ``ci_lower`` and ``ci_upper``.
        """
        from scipy.stats import norm

        regs = self._smoother.regs
        if newdata is None:
            out = self._refit_spec.frame[self._z].copy()
            g, se = self.g, self.g_se
        else:
            x0, c0, ok = regs.data.encode(newdata, "semipar")
            g = np.full(len(newdata), np.nan)
            se = np.full(len(newdata), np.nan)
            L = self._smoother.at(x0[ok], c0[ok], self._bw_g)[0]
            g[ok] = L @ self._partial
            se[ok] = np.sqrt((L * L) @ self._resid**2)
            out = newdata[self._z].copy()
        z = norm.ppf(1.0 - self.alpha / 2.0)
        out["g"], out["se"] = g, se
        out["ci_lower"], out["ci_upper"] = g - z * se, g + z * se
        if newdata is None:
            out = out.sort_values(self._z[0], kind="stable").reset_index(drop=True)
        return out

    @accepts_frames
    def predict(
        self, data: Optional[pd.DataFrame] = None, what: str = "mean", **_: Any
    ) -> np.ndarray:
        """Predicted outcome at ``data`` (default: the estimation sample).

        Parameters
        ----------
        data : DataFrame, optional
            Rows with the columns of ``x`` and ``z``.
        what : {"mean", "linear", "g"}, default "mean"
            The whole prediction, the linear part or the nonparametric one.

        Returns
        -------
        ndarray
        """
        check_choice(what, ("mean", "linear", "g"), "what", "semipar.predict")
        beta = self.params.to_numpy(dtype=float)
        if data is None:
            linear = self.data_info["_x_matrix"] @ beta
            g = self.g
        else:
            from .._input_validation import check_columns

            check_columns(data, {v: v for v in self._x}, function="semipar.predict")
            linear = data[self._x].to_numpy(dtype=float) @ beta
            g = self.curve(data)["g"].to_numpy() if what != "linear" else linear
        if what == "linear":
            return np.asarray(linear)
        return np.asarray(g if what == "g" else linear + g)

    @property
    def _partial(self) -> np.ndarray:
        return np.asarray(
            self._refit_spec.y
            - self.data_info["_x_matrix"] @ self.params.to_numpy(dtype=float)
        )

    def plot(  # type: ignore[override]
        self, ax: Any = None, points: bool = True
    ) -> Any:
        """Plot the nonparametric component of the first variable of ``z``
        with its pointwise band; ``points`` adds ``y - x'b``."""
        import matplotlib.pyplot as plt

        if ax is None:
            _, ax = plt.subplots()
        c = self.curve()
        z = self._z[0]
        if points:
            ax.scatter(
                self._refit_spec.frame[z],
                self._partial,
                s=10,
                alpha=0.4,
                label="y - xb",
            )
        ax.plot(c[z], c["g"], label="g(z)")
        ax.fill_between(c[z], c["ci_lower"], c["ci_upper"], alpha=0.2)
        ax.set_xlabel(z)
        ax.set_ylabel(f"g({z})")
        return ax


@records_call("semipar")
def semipar(
    data: pd.DataFrame,
    y: str,
    x: Union[str, Sequence[str]],
    z: Union[str, Sequence[str]],
    bandwidth: Any = "cv",
    degree: int = 1,
    kernel: str = "gaussian",
    unordered: Sequence[str] = (),
    ordered: Sequence[str] = (),
    vce: str = "nonrobust",
    cluster: Optional[str] = None,
    trim: float = 0.0,
    alpha: float = 0.05,
) -> SemiparResult:
    """Partially linear regression ``y = x'b + g(z) + e`` (Robinson 1988).

    ``y`` and every column of ``x`` are regressed on ``z`` by kernel
    regression; least squares on the residuals gives ``b``, which is
    root-n consistent and asymptotically normal although ``g`` is
    unrestricted (Robinson 1988 [@robinson1988root]). ``g`` is then the
    kernel regression of ``y - x'b`` on ``z``.

    Parameters
    ----------
    data : DataFrame
        The sample.
    y : str
        Outcome.
    x : str or sequence of str
        Regressors that enter linearly (numeric; no constant, which is part
        of ``g``). They must vary given ``z``.
    z : str or sequence of str
        Variables of the nonparametric part, continuous or categorical.
    bandwidth : "cv", "aicc", "rot", "stata", number, sequence or dict
        ``"cv"`` (default): least-squares cross-validation, separately for
        ``y`` and each column of ``x``, as R ``np::npplregbw``. ``"rot"``:
        ``1.06 sd n^(-1/(4 + q))``. ``"stata"``: the rule of thumb of
        ``lpoly`` for each regression, the choice of Stata ``semipar`` (one
        continuous ``z``). Numbers apply to every regression; a dict such
        as ``{"y": 0.3, "x1": 0.4, "x2": 0.5, "g": 0.3}`` sets them one by
        one; ``"g"``, the regression of ``y - x'b``, defaults to the one of
        ``y`` there and follows the same rule as the others elsewhere.
    degree : {0, 1, 2}, default 1
        Local constant, linear or quadratic regressions. Stata ``semipar``
        uses 1, ``npplreg`` 0.
    kernel : str, default "gaussian"
        Kernel, as in ``sp.npregress`` and ``sp.lpoly``.
    unordered, ordered : sequence of str
        Categorical variables of ``z``.
    vce : str, default "nonrobust"
        ``"nonrobust"``, ``"robust"`` (HC1), ``"hc0"``, ``"hc2"``,
        ``"hc3"`` or ``"cluster"`` covariance of the second-stage
        regression.
    cluster : str, optional
        Cluster column; implies ``vce="cluster"``.
    trim : float, default 0
        Share of the observations with the lowest estimated density of
        ``z`` left out of the least-squares step (Robinson's trimming).
    alpha : float, default 0.05
        Significance level of the intervals.

    Returns
    -------
    SemiparResult
        Coefficients and covariance of the linear part; ``g``, ``g_se``,
        ``curve()``, ``predict()`` and ``plot()`` for the rest.

    Notes
    -----
    The standard errors are those of least squares of the residuals on the
    residuals, with ``n - k`` degrees of freedom; the first-stage
    estimation has no first-order effect on them. With ``degree=1``,
    ``bandwidth="stata"`` coefficients and standard errors equal those of
    Stata ``semipar``; with ``degree=0`` or ``1`` and the same bandwidths
    the coefficients equal those of ``npplreg`` (whose standard errors
    divide by ``n - k - 1``). Test the shape of ``g``
    with ``sp.npspec_test(null="y ~ x + z", ...)`` or pass this result to it
    as the model under the null. For many controls and machine-learning
    first stages use ``sp.dml``.

    .. versionchanged:: 1.62.0
        The bandwidth search runs in rescaled units. It stopped on absolute
        tolerances, so that with an outcome or a regressor in very large or
        very small units it could end away from the minimum.

    References
    ----------
    [@robinson1988root], [@verardi2012robinson]

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(1)
    >>> df = pd.DataFrame({"z": rng.uniform(0, 3, 150)})
    >>> df["x"] = df.z**2 / 3 + rng.normal(size=150)
    >>> df["y"] = 0.5 * df.x + np.sin(2 * df.z) + 0.3 * rng.normal(size=150)
    >>> r = sp.semipar(df, "y", "x", "z")
    >>> bool(abs(r.params["x"] - 0.5) < 0.1)
    True
    """
    fn = "semipar"
    if degree not in (0, 1, 2):
        check_choice(str(degree), ("0", "1", "2"), "degree", fn)
    vce = str(vce).lower()
    check_choice(vce, _VCE, "vce", fn)
    if cluster is not None:
        vce = "cluster"
    if vce == "cluster" and cluster is None:
        raise MethodIncompatibility(
            f"{fn}: vce='cluster' needs cluster=.", recovery_hint="Name the column."
        )
    if not 0.0 <= trim < 0.5:
        raise MethodIncompatibility(
            f"{fn}: trim must lie in [0, 0.5), got {trim}.",
            recovery_hint="trim=0.01 leaves out 1% of the observations.",
        )
    xs, zs = name_list(x, "x", fn), name_list(z, "z", fn)
    twice = [v for v in zs if v in xs or v == y]
    if twice or y in xs:
        raise MethodIncompatibility(
            f"{fn}: {twice or [y]} appears twice among y, x and z.",
            recovery_hint="A variable enters either linearly or through g(z).",
        )
    frame, rows = complete_rows(
        data, [y, *xs, *zs, *([cluster] if cluster else [])], fn
    )
    yv = numeric_columns(frame, [y], fn)[:, 0]
    X = numeric_columns(frame, xs, fn)
    n, k = X.shape
    if n <= k + 2:
        raise DataInsufficient(
            f"{fn}: {n} observations for {k} linear regressors.",
            recovery_hint="Drop regressors.",
            diagnostics={"n": n},
        )
    regs = Regressors(frame, zs, fn, unordered, ordered, kernel=kernel)
    columns = {y: yv, **{v: X[:, j] for j, v in enumerate(xs)}}
    bws = _bandwidths(regs, columns, bandwidth, degree)

    def hat(bw: np.ndarray) -> np.ndarray:
        return need_identified(
            Smoother(regs, yv, degree).matrix(bw)[0], fn, "regression on z"
        )

    cache: Dict[Tuple[float, ...], np.ndarray] = {}

    def smooth(key: str) -> np.ndarray:
        b = tuple(bws[key].tolist())
        if b not in cache:
            cache[b] = hat(bws[key])
        return cache[b]

    ex = np.column_stack([X[:, j] - smooth(v) @ X[:, j] for j, v in enumerate(xs)])
    keep = np.ones(n, bool)
    if trim > 0:
        dens = regs.weights(regs.rule()).mean(axis=1)
        keep = dens >= np.quantile(dens, trim)
    XX = ex[keep].T @ ex[keep]
    scale = np.sqrt(np.diag(XX))
    size = np.linalg.norm(X - X.mean(axis=0), axis=0)
    if np.any(scale <= 1e-8 * np.where(size > 0, size, np.inf)) or (
        np.linalg.cond(XX / np.outer(scale, scale)) > 1e12
    ):
        raise IdentificationFailure(
            f"{fn}: the linear part is not identified: a column of x is constant, "
            "a function of z, or a combination of the others given z.",
            recovery_hint="Drop it from x; its effect is part of g(z).",
        )
    bread = np.linalg.inv(XX)
    B = bread @ ex[keep].T  # b = B (y - Sy y) on the rows kept

    def coefs(Y: np.ndarray) -> np.ndarray:
        return np.asarray(B @ (Y - smooth(y) @ Y)[keep])

    beta = coefs(yv)
    ey = yv - smooth(y) @ yv
    e2 = (ey - ex @ beta)[keep]
    m = int(keep.sum())
    cov = _covariance(ex[keep], e2, bread, vce, frame, cluster, keep)
    partial = yv - X @ beta
    if "g" not in bws:
        bws["g"] = (
            bws[y]
            if isinstance(bandwidth, dict)
            else _bandwidths(regs, {"g": partial}, bandwidth, degree)["g"]
        )
    Sg = hat(bws["g"])
    g = Sg @ partial
    fitted = X @ beta + g
    resid = yv - fitted
    tss = float(np.sum((yv - yv.mean()) ** 2))
    index = pd.Index(xs)
    groups = int(pd.unique(frame[cluster]).size) if cluster else None
    res = SemiparResult(
        params=pd.Series(beta, index=index),
        std_errors=pd.Series(np.sqrt(np.diag(cov)), index=index),
        model_info={
            "model_type": "Partially linear regression",
            "method": f"Robinson double residual, local degree {degree}",
            "robust": vce,
            "cluster": cluster,
            "alpha": alpha,
            "nonparametric": zs,
            "kernel": kernel,
            "has_constant": True,
        },
        data_info={
            "nobs": n,
            "df_model": k,
            "df_resid": (m - k) if groups is None else groups - 1,
            "dependent_var": y,
            "var_names": xs,
            "var_cov": cov,
            "residuals": resid,
            "fitted_values": fitted,
            "sample_index": pd.Index(data.index[rows]),
            "_x_matrix": X,
        },
        diagnostics={
            "R-squared": float(np.corrcoef(yv, fitted)[0, 1] ** 2),
            "Second-stage Root MSE": float(np.sqrt(e2 @ e2 / (m - k))),
            "Second-stage R-squared": 1.0 - float(e2 @ e2) / float(ey[keep] @ ey[keep]),
            "Trimmed observations": n - m,
        },
    )
    res.diagnostics["SSR / TSS"] = float(resid @ resid) / tss if tss > 0 else np.nan
    res.alpha = alpha
    res.g = g
    res.g_se = np.sqrt((Sg * Sg) @ resid**2)
    res.bandwidths = pd.DataFrame({key: regs.named(b) for key, b in bws.items()}).T[zs]
    res._smoother, res._bw_g, res._resid = Smoother(regs, yv, degree), bws["g"], resid
    res._x, res._z = xs, zs

    def refit(Y: np.ndarray) -> np.ndarray:
        lin = X @ coefs(Y)
        return np.asarray(lin + Sg @ (Y - lin))

    res._refit_spec = RefitSpec(
        y=yv,
        fitted=fitted,
        refit=refit,
        frame=frame[[*xs, *zs]],
        names=[*xs, *zs],
        rows=rows,
        label="partially linear model",
    )
    return res


def _covariance(
    ex: np.ndarray,
    e: np.ndarray,
    bread: np.ndarray,
    vce: str,
    frame: pd.DataFrame,
    cluster: Optional[str],
    keep: np.ndarray,
) -> np.ndarray:
    from ..core._vcov import cluster_robust_vcov, hc_vcov

    if vce == "nonrobust":
        return np.asarray(float(e @ e) / (ex.shape[0] - ex.shape[1]) * bread)
    if vce == "cluster":
        codes = pd.factorize(frame[cluster].to_numpy()[keep])[0]
        if codes.max() < 1:
            raise DataInsufficient(
                "semipar: one cluster only.",
                recovery_hint="Cluster on a variable with several values.",
            )
        return cluster_robust_vcov(ex, e, codes, XtX_inv=bread)
    kind = "hc1" if vce == "robust" else vce
    return hc_vcov(ex, e, hc_type=kind, XtX_inv=bread)


def _bandwidths(
    regs: Regressors,
    columns: Dict[str, np.ndarray],
    how: Any,
    degree: int,
) -> Dict[str, np.ndarray]:
    """Bandwidth vector of the regression of each column on z."""
    fn = regs.fn
    keys = list(columns)
    if isinstance(how, dict):
        given = dict(how)
        missing = [v for v in keys if v not in given]
        extra = [v for v in given if v not in [*keys, "g"]]
        if missing or extra:
            raise MethodIncompatibility(
                f"{fn}: the bandwidth dict lacks {missing} and has {extra} extra.",
                recovery_hint="Give one entry for the outcome and each linear "
                "regressor, and optionally 'g'.",
            )
        return {v: regs.given(b) for v, b in given.items()}
    out = {}
    for v, col in columns.items():
        if not np.ptp(col) > 0:
            raise IdentificationFailure(
                f"{fn}: {v!r} does not vary.",
                recovery_hint="Drop it; the constant is part of g(z).",
            )
        if isinstance(how, str):
            check_choice(how, ("cv", "aicc", "rot", "stata"), "bandwidth", fn)
        if isinstance(how, str) and how == "stata":
            out[v] = _lpoly_rule(regs, col, degree)
        else:
            out[v], _ = Smoother(regs, col, degree).bandwidth(how, f"{v} on z")
    return out


def _lpoly_rule(regs: Regressors, v: np.ndarray, degree: int) -> np.ndarray:
    from .lpoly import _rot_bandwidth

    if regs.q != 1 or regs.c.shape[1]:
        raise MethodIncompatibility(
            f"{regs.fn}: bandwidth='stata' needs one continuous z.",
            recovery_hint="Use 'cv' for several or categorical variables.",
        )
    name = regs.kernel.ck.name
    return np.array([_rot_bandwidth(regs.x[:, 0], v, degree, name)])
