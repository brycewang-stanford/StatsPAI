"""``sp.lprobust``: local polynomial regression with robust bias-corrected
inference over a grid of evaluation points (Stata / R ``lprobust``).

A thin layer over :func:`statspai.lprobust_at_point` and the bandwidth
selectors of :mod:`statspai.nonparametric.lprobust`: it builds the grid,
selects a bandwidth per point (or one for the grid), fits every point and,
with ``covgrid=True``, the covariance of the estimates across points.

Conventions read off Stata ``lprobust`` and R ``nprobust::lprobust``
1.0.0 output (black box): the default grid is ``neval`` equally spaced
points from the smallest to the largest ``x``; without ``bwselect`` a
single point uses ``'mse-dpi'`` and a grid ``'imse-dpi'``; the bias
bandwidth is ``b = h / rho`` with ``rho = 1``; off the diagonal the
covariance pairs the two points' estimator weights with the
nearest-neighbour variance computed on the union of their windows, and
on the diagonal it is each point's own squared standard error.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Literal, Optional, Sequence, Union

import numpy as np
import pandas as pd

from .._deferred import stats
from .._result_serialize import ResultProtocolMixin
from ..core._call_record import records_call
from ..exceptions import MethodIncompatibility
from . import _lprobust_bw as _bw
from . import _lprobust_select as _sel
from ._lprobust_ce import _clean_with_cluster
from .lprobust import (
    lpbwselect_ce_dpi,
    lpbwselect_ce_rot,
    lpbwselect_imse_dpi,
    lpbwselect_imse_rot,
    lpbwselect_mse_dpi,
    lpbwselect_mse_rot,
    lprobust_at_point,
    resolve_fit_vce,
)

__all__ = ["lprobust", "LProbustResult"]

_BWSELECT = ("mse-dpi", "mse-rot", "imse-dpi", "imse-rot", "ce-rot", "ce-dpi")

#: Selectors that give one bandwidth per evaluation point from the pilot
#: windows ``bwcheck`` and ``n_neighbors`` govern.
_POINTWISE: Dict[str, Callable[..., Dict[str, float]]] = {
    "mse-dpi": lpbwselect_mse_dpi,
    "ce-rot": lpbwselect_ce_rot,
    "ce-dpi": lpbwselect_ce_dpi,
}


class LProbustResult(ResultProtocolMixin):
    """Grid of local polynomial estimates returned by :func:`sp.lprobust`.

    Attributes
    ----------
    table : pd.DataFrame
        One row per evaluation point: ``eval``, ``h``, ``b``, ``N``,
        ``tau_us``, ``tau_bc``, ``se_us``, ``se_rb``, ``ci_l_rb``,
        ``ci_r_rb`` (the columns of Stata's ``e(Result)``).
    cov_us, cov_rb : pd.DataFrame or None
        Covariance of the conventional and of the bias-corrected estimates
        across the grid (``covgrid=True``), else ``None``.
    bwselect : str
        Bandwidth selector used, or ``'manual'``.
    p, deriv, kernel, level, n_obs
        Settings and the sample size.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> x = rng.uniform(0, 1, 400)
    >>> df = pd.DataFrame({'x': x, 'y': x + rng.normal(0, 0.1, 400)})
    >>> res = sp.lprobust(df, 'y', 'x', eval_points=[0.5], h=0.3)
    >>> list(res.table.columns[:4])
    ['eval', 'h', 'b', 'N']
    """

    def __init__(
        self,
        table: pd.DataFrame,
        cov_us: Optional[pd.DataFrame],
        cov_rb: Optional[pd.DataFrame],
        info: Dict[str, Any],
    ) -> None:
        self.table = table
        self.cov_us = cov_us
        self.cov_rb = cov_rb
        self.bwselect = info["bwselect"]
        self.p = info["p"]
        self.deriv = info["deriv"]
        self.kernel = info["kernel"]
        self.level = info["level"]
        self.n_obs = info["n_obs"]
        self.model_info = dict(info)

    def summary(self) -> str:
        head = (
            "Local polynomial regression with robust bias-corrected inference\n"
            f"n = {self.n_obs}, p = {self.p}, deriv = {self.deriv}, "
            f"kernel = {self.kernel}, bandwidths: {self.bwselect}\n"
        )
        body: str = self.table.to_string(index=False, float_format=lambda v: f"{v:.6g}")
        return head + body

    def __repr__(self) -> str:
        return self.summary()


def _per_point(value: Any, n_eval: int, name: str) -> np.ndarray:
    arr = np.atleast_1d(np.asarray(value, dtype=float))
    if arr.size == 1:
        arr = np.full(n_eval, float(arr[0]))
    if arr.size != n_eval:
        raise MethodIncompatibility(
            f"lprobust: {name} has {arr.size} values for {n_eval} evaluation "
            "points.",
            recovery_hint=f"Pass one {name}, or one per evaluation point.",
        )
    return arr


def _weights_row(
    xs: np.ndarray,
    x0: float,
    h: float,
    b: float,
    kernel: str,
    p: int,
    deriv: int,
) -> Dict[str, np.ndarray]:
    """Full-length weight vectors of the conventional and bias-corrected
    estimates at ``x0`` (zero outside the window); the same algebra as
    :func:`lprobust_at_point`."""
    from math import factorial

    q = p + 1
    u_h, u_b = (xs - x0) / h, (xs - x0) / b
    w_h = _bw.kernel_weights(u_h, kernel) / h
    w_b = _bw.kernel_weights(u_b, kernel) / b
    win = (w_h > 0) | (w_b > 0)
    op_p = _bw.wls_operator(u_h[win], w_h[win], p)
    op_q = _bw.wls_operator(u_b[win], w_b[win], q)
    lam = op_p @ u_h[win] ** (p + 1)
    op_bc = op_p - (h / b) ** (p + 1) * np.outer(lam, op_q[p + 1])
    scale = factorial(deriv) / h**deriv
    us = np.zeros(xs.size)
    bc = np.zeros(xs.size)
    us[win] = scale * op_p[deriv]
    bc[win] = scale * op_bc[deriv]
    return {"us": us, "bc": bc, "win": win}


def _select_with_vce(
    xs: np.ndarray,
    ys: np.ndarray,
    codes: Optional[np.ndarray],
    grid: np.ndarray,
    method: str,
    vce: str,
    imsegrid: int,
    n_neighbors: int,
    bwcheck: int,
    common: Dict[str, Any],
) -> np.ndarray:
    """``h`` at every point from a plug-in selector whose pilot variances
    follow ``vce`` and the clusters."""
    if method == "ce-dpi":
        kw: Dict[str, Any] = dict(
            vce=vce, cluster=codes, n_neighbors=n_neighbors, bwcheck=bwcheck
        )
        return np.array(
            [lpbwselect_ce_dpi(xs, ys, float(g), **kw, **common)["h"] for g in grid]
        )
    p, deriv = common["p"], common["deriv"]
    _sel.selector_inputs(xs, ys, common["kernel"], p, deriv, n_neighbors, method)
    _bw.check_bwcheck(xs.size, bwcheck)
    kwargs: Dict[str, Any] = dict(
        common,
        n_neighbors=int(n_neighbors),
        bwcheck=int(bwcheck),
        bwregul=1.0,
        vce=vce,
        cluster=codes,
    )
    if method == "imse-dpi":
        h = _sel.imse_dpi(xs, ys, imsegrid=int(imsegrid), **kwargs)["h"]
        return np.full(grid.size, h)
    out = [_sel.run_plug_in(xs, ys, float(g), **kwargs)["h"] for g in grid]
    factor = _sel.ce_rescale(p, deriv, xs.size) if method == "ce-rot" else 1.0
    return np.asarray(out) * factor


@records_call("lprobust")
def lprobust(
    data: pd.DataFrame,
    y: str,
    x: str,
    eval_points: Optional[Union[float, Sequence[float]]] = None,
    *,
    neval: int = 30,
    p: int = 1,
    deriv: int = 0,
    h: Optional[Union[float, Sequence[float]]] = None,
    b: Optional[Union[float, Sequence[float]]] = None,
    rho: float = 1.0,
    kernel: str = "epanechnikov",
    bwselect: Optional[
        Literal["mse-dpi", "mse-rot", "imse-dpi", "imse-rot", "ce-rot", "ce-dpi"]
    ] = None,
    bwcheck: int = 21,
    imsegrid: int = 30,
    n_neighbors: int = 3,
    level: float = 95.0,
    covgrid: bool = False,
    widen: bool = False,
    vce: Literal["nn", "hc0", "hc1", "hc2", "hc3", "cr1"] = "nn",
    cluster: Optional[str] = None,
) -> LProbustResult:
    """Local polynomial regression with robust bias-corrected confidence
    intervals over a grid of points (Stata / R ``lprobust``).

    At each evaluation point, the order-``p`` local polynomial estimate of
    ``m^(deriv)(x)``, its bias-corrected version, the conventional and the
    robust standard errors and the robust bias-corrected confidence
    interval of Calonico, Cattaneo and Farrell (2018).

    Parameters
    ----------
    data : pd.DataFrame
        Data; rows with a missing ``y`` or ``x`` are dropped.
    y, x : str
        Outcome and regressor columns.
    eval_points : float or sequence of float, optional
        Evaluation points (Stata ``eval()``). Default: ``neval`` equally
        spaced points from ``min(x)`` to ``max(x)``.
    neval : int, default 30
        Number of default evaluation points.
    p : int, default 1
        Order of the local polynomial.
    deriv : int, default 0
        Order of the derivative estimated (``0 <= deriv <= p``).
    h : float or sequence of float, optional
        Main bandwidth, one for all points or one per point. Selected by
        ``bwselect`` when omitted.
    b : float or sequence of float, optional
        Bias bandwidth. Default ``h / rho``.
    rho : float, default 1.0
        Ratio ``h / b`` used when ``b`` is not given.
    kernel : {'epanechnikov', 'triangular', 'uniform', 'gaussian'}
        Kernel. Default ``'epanechnikov'``.
    bwselect : str, optional
        One of ``'mse-dpi'``, ``'mse-rot'``, ``'imse-dpi'``, ``'imse-rot'``,
        ``'ce-rot'`` and ``'ce-dpi'``: the bandwidth selector when ``h`` is
        omitted. Default ``'mse-dpi'`` (a bandwidth per point) for one
        evaluation point and
        ``'imse-dpi'`` (one bandwidth for the grid) for several, as in
        Stata and R. ``'ce-rot'`` and ``'ce-dpi'`` aim at the coverage of
        the interval instead of the error of the estimate, the first by
        rescaling ``'mse-dpi'``, the second by minimizing the estimated
        coverage error (:func:`sp.lpbwselect_ce_dpi`).
    bwcheck : int, default 21
        Minimum number of observations in the pilot windows of ``'mse-dpi'``,
        ``'imse-dpi'``, ``'ce-rot'`` and ``'ce-dpi'``. The bandwidth of
        ``'mse-dpi'`` itself reaches this many as well; those of the other
        selectors can hold fewer unless ``widen=True``.
    imsegrid : int, default 30
        Grid size of the ``'imse-dpi'`` selector.
    n_neighbors : int, default 3
        Minimum neighbours of the nearest-neighbour variance estimator
        (Stata ``vce(nn 3)``).
    level : float, default 95
        Confidence level, in percent.
    covgrid : bool, default False
        Also return the covariance matrices of the estimates across the
        grid (``cov_us``, ``cov_rb``), e.g. to form a standard error for a
        difference of estimates at two points.
    widen : bool, default False
        ``True`` widens ``h`` and ``b`` at every point to its ``bwcheck``-th
        nearest observation, whether they were selected or supplied. R
        ``lprobust`` always does this and Stata ``lprobust`` never does, so
        the two differ where a bandwidth holds fewer than ``bwcheck``
        observations. The default is Stata's, which leaves the selected
        bandwidth as it is.
    vce : {'nn', 'hc0', 'hc1', 'hc2', 'hc3', 'cr1'}, default 'nn'
        Variance estimator, used for the standard errors and inside the
        plug-in bandwidth selectors, as in R: nearest neighbours, or the
        residuals of the local fits without correction, with the
        degrees-of-freedom factor, or divided by the square root of (or by)
        one minus the leverage. See :func:`sp.lprobust_at_point`.
    cluster : str, optional
        Cluster column; the variance is then ``'cr1'``. Rows without a
        cluster are dropped. R also has ``cr2`` and ``cr3``; these are
        refused here, with ``hc2`` and ``hc3`` next to ``cluster=``, which R
        turns into them.

    Returns
    -------
    LProbustResult
        ``.table`` (one row per point), ``.cov_us`` / ``.cov_rb``.

    Raises
    ------
    MethodIncompatibility
        For an unknown selector or kernel, bandwidths of the wrong length,
        or ``p - deriv`` even with a selector that needs it odd.
    DataInsufficient
        When a window holds too few observations.

    Notes
    -----
    The point estimates and both standard errors are those of
    :func:`sp.lprobust_at_point`, and the selectors those of
    :func:`sp.lpbwselect_mse_dpi` and its siblings, each pinned against
    Stata and R. The nearest-neighbour variance is computed by direct
    pairwise distances, so very large windows (tens of thousands of
    observations) take a while.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(1)
    >>> x = rng.uniform(0, 2, 600)
    >>> df = pd.DataFrame({'x': x, 'y': np.sin(x) + rng.normal(0, 0.2, 600)})
    >>> res = sp.lprobust(df, 'y', 'x', eval_points=[0.5, 1.0], h=0.4,
    ...                   covgrid=True)
    >>> res.table['N'].tolist() == [int(n) for n in res.table['N']]
    True
    >>> bool(np.allclose(np.diag(res.cov_rb), res.table['se_rb'] ** 2))
    True
    """
    if not isinstance(data, pd.DataFrame):
        raise MethodIncompatibility("lprobust: data must be a pandas DataFrame.")
    for col in (y, x) if cluster is None else (y, x, cluster):
        if col not in data.columns:
            raise MethodIncompatibility(f"lprobust: column {col!r} not found.")
    fit_vce = resolve_fit_vce(vce, cluster is not None)
    if covgrid and fit_vce != "nn":
        raise MethodIncompatibility(
            "lprobust: covgrid=True uses the nearest-neighbour variance.",
            recovery_hint="Leave vce and cluster unset, or covgrid=False.",
        )
    xs, ys, codes = _clean_with_cluster(
        data[x].to_numpy(dtype=float),
        data[y].to_numpy(dtype=float),
        None if cluster is None else data[cluster],
    )
    if eval_points is None:
        if int(neval) < 1:
            raise MethodIncompatibility("lprobust: neval must be at least 1.")
        grid = np.linspace(xs.min(), xs.max(), int(neval))
    else:
        grid = np.atleast_1d(np.asarray(eval_points, dtype=float))
        if grid.size == 0 or not np.all(np.isfinite(grid)):
            raise MethodIncompatibility("lprobust: eval_points must be finite numbers.")
    n_eval = grid.size
    if not (np.isfinite(rho) and rho > 0):
        raise MethodIncompatibility("lprobust: rho must be a positive number.")
    if not 0 < level < 100:
        raise MethodIncompatibility(
            "lprobust: level must lie strictly between 0 and 100."
        )

    if h is not None:
        method = "manual"
        hv = _per_point(h, n_eval, "h")
    else:
        method = bwselect or ("mse-dpi" if n_eval == 1 else "imse-dpi")
        if method not in _BWSELECT:
            raise MethodIncompatibility(
                f"lprobust: bwselect must be one of {_BWSELECT}; got {method!r}.",
                recovery_hint="Use 'mse-dpi', or pass h= directly.",
            )
        common: Dict[str, Any] = dict(kernel=kernel, p=p, deriv=deriv)
        if fit_vce != "nn" and method not in ("mse-rot", "imse-rot"):
            hv = _select_with_vce(
                xs,
                ys,
                codes,
                grid,
                method,
                fit_vce,
                imsegrid,
                n_neighbors,
                bwcheck,
                common,
            )
        elif method == "imse-dpi":
            sel = lpbwselect_imse_dpi(
                xs,
                ys,
                imsegrid=imsegrid,
                n_neighbors=n_neighbors,
                bwcheck=bwcheck,
                **common,
            )
            hv = np.full(n_eval, sel["h"])
        elif method == "imse-rot":
            hv = np.full(n_eval, lpbwselect_imse_rot(xs, ys, **common)["h"])
        else:
            hv = np.empty(n_eval)
            for i, x0 in enumerate(grid):
                if method == "mse-rot":
                    hv[i] = lpbwselect_mse_rot(xs, ys, float(x0), **common)["h"]
                else:
                    hv[i] = _POINTWISE[method](
                        xs,
                        ys,
                        float(x0),
                        n_neighbors=n_neighbors,
                        bwcheck=bwcheck,
                        **common,
                    )["h"]
    bv = hv / float(rho) if b is None else _per_point(b, n_eval, "b")
    if widen:
        _bw.check_bwcheck(xs.size, bwcheck)
        floor = [_bw.kth_distance(xs, float(x0), int(bwcheck)) for x0 in grid]
        hv, bv = np.maximum(hv, floor), np.maximum(bv, floor)

    z = float(stats.norm.ppf(0.5 + level / 200.0))
    rows = []
    for x0, hh, bb in zip(grid, hv, bv):
        fit = lprobust_at_point(
            xs,
            ys,
            float(x0),
            h=float(hh),
            b=float(bb),
            kernel=kernel,
            p=p,
            deriv=deriv,
            n_neighbors=n_neighbors,
            vce=fit_vce,
            cluster=codes,
        )
        rows.append(
            {
                "eval": float(x0),
                "h": fit.h,
                "b": fit.b,
                "N": fit.n_eff,
                "tau_us": fit.tau_us,
                "tau_bc": fit.tau_bc,
                "se_us": fit.se_us,
                "se_rb": fit.se_rb,
                "ci_l_rb": fit.tau_bc - z * fit.se_rb,
                "ci_r_rb": fit.tau_bc + z * fit.se_rb,
            }
        )
    table = pd.DataFrame(rows)

    cov_us = cov_rb = None
    if covgrid:
        cu = np.diag(table["se_us"].to_numpy() ** 2)
        cr = np.diag(table["se_rb"].to_numpy() ** 2)
        wts = [
            _weights_row(xs, float(x0), float(hh), float(bb), kernel, p, deriv)
            for x0, hh, bb in zip(grid, hv, bv)
        ]
        for i in range(n_eval):
            for j in range(i):
                both = wts[i]["win"] & wts[j]["win"]
                if not both.any():
                    continue
                union = wts[i]["win"] | wts[j]["win"]
                sig = np.zeros(xs.size)
                sig[union] = _bw.nn_variance(xs[union], ys[union], int(n_neighbors))
                cu[i, j] = cu[j, i] = float(np.sum(wts[i]["us"] * wts[j]["us"] * sig))
                cr[i, j] = cr[j, i] = float(np.sum(wts[i]["bc"] * wts[j]["bc"] * sig))
        labels = [f"{v:g}" for v in grid]
        cov_us = pd.DataFrame(cu, index=labels, columns=labels)
        cov_rb = pd.DataFrame(cr, index=labels, columns=labels)

    info = {
        "bwselect": method,
        "p": int(p),
        "deriv": int(deriv),
        "kernel": kernel,
        "level": float(level),
        "n_obs": int(xs.size),
        "rho": float(rho),
        "widen": bool(widen),
        "vce": fit_vce,
        "cluster": cluster,
    }
    if codes is not None:
        info["n_clusters"] = int(np.unique(codes).size)
    return LProbustResult(table, cov_us, cov_rb, info)
