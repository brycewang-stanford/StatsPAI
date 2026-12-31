"""Coverage-error direct plug-in for :mod:`statspai.nonparametric.lprobust`.

Clean-room implementation from the published expansion; the reference
(R ``nprobust`` 1.0.0, GPL-3, and Stata ``lpbwselect`` 1.0.0) was used as a
black box only. The specification, with the black-box evidence for what the
papers leave open, is ``docs/dev/cleanroom/lprobust.md`` (section
"Coverage-error direct plug-in").

What is minimized
-----------------
The coverage error of the robust bias-corrected interval at ``rho = h / b = 1``
(where it is the interval of the order ``q = p + 1`` fit) expands as

    q1 / (n h) + n h^(2p+5) (B1 + h B2)^2 q2 + h^(p+2) (B1 + h B2) q3,

with ``q1``, ``q2``, ``q3`` the polynomials of the Edgeworth expansion at the
95 percent normal quantile and ``B1``, ``B2`` the constants of the first two
terms of the bias left after the correction. They are replaced by sample
averages at the ``mse-dpi`` bandwidth, and the absolute value is minimized
over ``h``.

Every double sum below is written with the low-rank form of its kernel, so
the cost is linear in the number of rows of the window.

References
----------
[@calonico2018effect; @calonico2019nprobust]
"""

from __future__ import annotations

import math
import warnings
from math import factorial
from typing import Any, Callable, Dict, Literal, Optional, Tuple

import numpy as np
import pandas as pd

from .._deferred import optimize
from ..core._call_record import records_call
from ..core._linalg import lstsq as _lstsq
from ..exceptions import (
    DataInsufficient,
    MethodIncompatibility,
    NumericalInstability,
    StatsPAIWarning,
)
from . import _lprobust_bw as _bw
from . import _lprobust_select as _sel

#: Normal quantile at which the coverage error is evaluated: the bandwidth is
#: the one of the 95 percent interval, whatever level is reported later. Both
#: programs round it to six decimals (black box: the bandwidth agrees to 1e-13
#: with this value and to 3e-9 with the exact quantile).
Z95 = 1.959964

#: Absolute tolerance of the line search, the default of R's ``optimize``.
#: The objective can have a kink at its minimum (it is an absolute value),
#: where the search stops within this distance and not closer.
LINE_TOL = float(np.finfo(float).eps ** 0.25)

#: Relative change of the bandwidth from which the dependence of ``q1`` on
#: the units of the data is reported.
UNIT_WARNING = 0.1

#: Relative distance of the result to the exact minimum from which the
#: tolerance of the line search is reported. A fixed tolerance is coarse when
#: ``x`` has a small range, for R as well.
SEARCH_WARNING = 0.01

#: What a clustered fit uses for each ``vce``: the residuals of the matching
#: ``hc`` number inside the clustered sum.
_CLUSTERED = {"nn": "cr1", "hc0": "cr1", "hc1": "cr1", "hc2": "cr2", "hc3": "cr3"}


def edgeworth_terms(
    u: np.ndarray, resid: np.ndarray, *, p: int, deriv: int, kernel: str, h: float
) -> Dict[str, Any]:
    """Sample analogues of ``q1``, ``q2``, ``q3`` in the window of ``h``.

    ``u`` is the scaled distance of the window rows and ``resid`` their signed
    residuals. All averages run over the ``N`` rows of the window.

    Notation of the supplement of Calonico, Cattaneo and Farrell (2018,
    S.II.2.2), for the order-``q`` fit: ``l0`` is its equivalent kernel
    ``nu! e_nu' G^-1 r(u) K(u)`` with ``G = mean(r r' K) / h``, and
    ``l1(i, j) = h l0_i - l0_j r_j' G^-1 r_i K_i`` the first-order effect of
    row ``j`` on it through ``G``.
    """
    n, q, z = u.size, p + 1, Z95
    k = _bw.kernel_weights(u, kernel)
    scale = n * h
    op_q = scale * _bw.wls_operator(u, k, q)
    op_p = scale * _bw.wls_operator(u, k, p)
    # Rows of the orthonormal basis: r_i' G^-1 r_j = n h * t_i' t_j.
    basis = np.vander(u, q + 1, increasing=True)
    r_mat: np.ndarray = np.linalg.qr(basis * np.sqrt(k)[:, None], mode="reduced")[1]
    t = np.linalg.solve(r_mat.T, basis.T).T

    l0 = factorial(deriv) * op_q[deriv]
    e2 = resid**2
    m2 = l0**2 * e2
    s2 = float(m2.mean()) / h
    m3 = float(np.mean(l0**3 * resid**3)) / h
    centred = m2 - m2.mean()

    # The supplement prints the raw power X^(p+1) of row i inside l1 where the
    # average over rows belongs; both programs evaluate it as printed in the
    # double sums, and so does this. l1 with the average in its place is
    # ``h l0_i - l0_j r_j' G^-1 r_i K_i``, used on the diagonal.
    w = op_q[p + 1]
    g = factorial(deriv) * op_p[deriv]
    up = u ** (p + 1)
    g_up = g * up
    cross = float(g.sum() * up.sum() - g_up.sum()) / (n * (n - 1))
    shift = g_up - g_up.mean() + cross
    leverage = scale * np.einsum("ij,ij->i", t, t) * k
    l1_diag = h * l0 - l0 * leverage
    l1_diag_printed = l1_diag + w * shift - w * up * g

    def off_diagonal(a: np.ndarray, c: np.ndarray) -> float:
        """``sum_{i != j} l1(i, j) a_i c_j / (n (n - 1))``, ``l1`` as printed."""
        total = (
            h * float(l0 @ a) * float(c.sum())
            - scale * float((t.T @ (c * l0)) @ (t.T @ (a * k)))
            + float(w @ a) * float(c @ shift)
            - float((w * up) @ a) * float(c @ g)
        )
        return (total - float(np.sum(l1_diag_printed * a * c))) / (n * (n - 1))

    half = t.T @ (k * l0 * e2) / (n * h)  # mean(K l0 e^2 r) / h, rotated
    gram = (t * (l0**2)[:, None]).T @ t / (n * h)
    quad_a = scale * float((t.T @ (l0**3 * e2) / (n * h)) @ half)
    quad_b = scale**2 * float(half @ gram @ half)
    # sum_{i != j} l0_i^2 (r_i' G^-1 r_j K_j)^2 e_j^2
    spread = np.einsum("ij,jk,ik->i", t, gram * n * h, t)
    pairs = scale**2 * float(np.sum(spread * k**2 * e2))
    pairs = (pairs - float(np.sum(m2 * leverage**2))) / (n * (n - 1))

    unit_term = m3**2 / s2**2 * z * (z**2 - 3) / 4
    q1 = (
        m3**2 / s2**3 * (z**3 / 3 + 7 * z / 4)
        + unit_term
        - float(np.mean(l0 * l1_diag * e2)) / (h * s2) * z * (z**2 - 3) / 2
        - float(np.mean(m2 * leverage)) / (h * s2) * z * (z**2 - 1) / 2
        - quad_a / s2**2 * z * (z**2 - 1)
        + pairs / (h**2 * s2) * z * (z**2 - 1) / 4
        + quad_b / s2**2 * z * (z**2 - 1) / 2
        - float(np.mean(m2**2)) / (h * s2**2) * z * (z**2 - 3) / 24
        + float(np.mean(centred * m2)) / (h * s2**2) * z * (z**2 - 1) / 4
        + off_diagonal(l0 * e2, m2) / (h * s2) ** 2 * z * (z**2 - 3)
        - off_diagonal(l0 * e2, centred) / (h * s2) ** 2 * z
        - float(np.mean(centred**2)) / (h * s2**2) * z * (z**2 + 1) / 8
    )
    return {
        "q1": q1,
        "q2": -z / (2 * s2),
        "q3": m3 / s2**2 * z**3 / 3,
        "unit_term": unit_term,
        "l0": l0,
        "l_intercept": op_q[0],
    }


def global_derivative(
    x: np.ndarray, y: np.ndarray, x0: float, k: int, degree: int
) -> float:
    """``m^(k)(x0)`` from an unweighted polynomial fit over the whole sample.

    The fit runs on ``x`` centred and scaled to ``[-1, 1]``, so it does not
    depend on the origin or the units of ``x``. The programs fit raw powers of
    ``x``, which are collinear to rounding once ``x`` lies far from zero.
    """
    mid = 0.5 * (x.max() + x.min())
    half = 0.5 * float(np.ptp(x))
    design = np.vander((x - mid) / half, degree + 1, increasing=True)
    coef, *_ = _lstsq(design, y, rcond=None)
    slope = np.polynomial.polynomial.polyder(coef, k)
    value = np.polynomial.polynomial.polyval((x0 - mid) / half, slope)
    return float(value) / half**k


def coverage_objective(
    terms: Dict[str, float], b1: float, b2: float, n: int, p: int, pilot: float
) -> Tuple[Callable[[float], float], Callable[[float], float]]:
    """The absolute coverage error as a function of the search variable, for a
    boundary point (in ``h``) and for an interior one (in ``h n^(1/(p+4))``)."""
    q1, q2, q3 = terms["q1"], terms["q2"], terms["q3"]
    eta = b1 / pilot + b2

    def boundary(h: float) -> float:
        bias = b1 + h * b2
        return abs(
            q1 / (n * h)
            + n * h ** (2 * p + 5) * bias**2 * q2
            + h ** (p + 2) * bias * q3
        )

    def inner(s: float) -> float:
        return abs(q1 / s + s ** (2 * p + 7) * eta**2 * q2 + s ** (p + 3) * eta * q3)

    return boundary, inner


def ce_dpi_point(
    x: np.ndarray,
    y: np.ndarray,
    x0: float,
    *,
    p: int,
    deriv: int,
    kernel: str,
    interior: bool,
    n_neighbors: int,
    bwcheck: int,
    bwregul: float,
    vce: str,
    cluster: Optional[np.ndarray],
    published_bias: bool,
    search_tol: float,
) -> Dict[str, float]:
    """The coverage-error plug-in at one point; ``x`` must be sorted.

    Two more bandwidths for the caller to compare with ``h``:
    ``h_without_unit_term`` leaves out the one term of ``q1`` that is not free
    of the units of the data (the limit as ``x`` or ``y`` is measured in ever
    larger units), and ``h_exact`` searches with a tolerance that follows the
    bandwidth.
    """
    degree = p + 5
    distinct = np.unique(x).size
    if distinct <= degree + 1:
        raise DataInsufficient(
            f"ce-dpi fits a polynomial of degree {degree} to the whole sample, "
            f"which needs more than {degree + 1} distinct values of x; got "
            f"{distinct}.",
            recovery_hint="Lower p, or use bwselect='ce-rot' "
            "(sp.lpbwselect_ce_rot).",
            diagnostics={"distinct_x": int(distinct), "degree": degree},
        )
    mse = _bw.plug_in_point(
        x,
        y,
        x0,
        p=p,
        deriv=deriv,
        kernel=kernel,
        n_neighbors=n_neighbors,
        bwcheck=bwcheck,
        bwregul=bwregul,
        vce=vce,
        cluster=cluster,
    )
    pilot, n = float(mse["h"]), x.size
    # rho = 1: the bias-corrected estimate is the order-q fit at this h.
    mask, u, op = _bw.local_fit(x, y, x0, pilot, p + 1, kernel)
    ys = y[mask]
    resid = _bw.fit_residuals(
        u,
        _bw.kernel_weights(u, kernel),
        x[mask],
        ys,
        order=p + 1,
        operator=op,
        vce=vce,
        n_neighbors=n_neighbors,
        leverage_order=p,
    )
    level = float(np.max(np.abs(ys)))
    if float(np.sqrt(np.mean(resid**2))) <= 1e-10 * level or level == 0.0:
        raise NumericalInstability(
            f"the outcome has no residual variation around eval_point={x0!r}, "
            "so the coverage error of an interval is not defined.",
            recovery_hint="Supply the bandwidth directly.",
        )
    terms = edgeworth_terms(u, resid, p=p, deriv=deriv, kernel=kernel, h=pilot)
    row = terms.pop("l0")
    intercept = terms.pop("l_intercept")
    if not published_bias:
        row = intercept
    b1, b2 = (
        global_derivative(x, y, x0, p + 2 + j, p + 4 + j)
        / factorial(p + 2 + j)
        * float(np.mean(row * u ** (p + 2 + j)))
        / pilot
        for j in (0, 1)
    )
    span = float(np.ptp(x))
    # The interior form is minimized over s = h n^(1/(p+4)).
    per_h = n ** (1.0 / (p + 4)) if interior else 1.0

    def solve(parts: Dict[str, float], tol: float) -> float:
        boundary, inner = coverage_objective(parts, b1, b2, n, p, pilot)
        found = optimize.fminbound(inner if interior else boundary, 0.0, span, xtol=tol)
        return float(found) / per_h

    h = solve(terms, search_tol)
    exact = h
    if search_tol / per_h > 0.1 * SEARCH_WARNING * h > 0:
        exact = solve(terms, min(search_tol, 1e-6 * span))
    out = {
        "h": h,
        "h_exact": exact,
        "h_without_unit_term": solve(
            {**terms, "q1": terms["q1"] - terms["unit_term"]}, search_tol
        ),
        "h_mse": pilot,
        "b_mse": float(mse["b"]),
        "B1": b1,
        "B2": b2,
    }
    out.update({name: float(terms[name]) for name in ("q1", "q2", "q3")})
    if not math.isfinite(out["h"]) or not out["h"] > 0:
        raise NumericalInstability(
            "the coverage-error expansion is degenerate at "
            f"eval_point={x0!r}: q1={out['q1']!r}, q2={out['q2']!r}.",
            recovery_hint="Use bwselect='ce-rot' or supply the bandwidth.",
        )
    return out


def _clean_with_cluster(
    x: Any, y: Any, cluster: Any
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """:func:`clean_xy`, with cluster codes carried along. A row whose cluster
    is missing is dropped, as one whose outcome is."""
    if cluster is None:
        xs, ys = _bw.clean_xy(x, y)
        return xs, ys, None
    xa: np.ndarray = np.asarray(x, dtype=float).ravel()
    codes = pd.factorize(np.asarray(cluster).ravel())[0]
    if codes.size != xa.size:
        raise MethodIncompatibility(
            f"cluster must have one value per row of x; got {codes.size} "
            f"value(s) for {xa.size} row(s).",
            recovery_hint="Pass the cluster identifiers row by row.",
        )
    xa = np.where(codes >= 0, xa, np.nan)
    xs, ys = _bw.clean_xy(xa, y)
    keep = np.isfinite(xa) & np.isfinite(np.asarray(y, dtype=float).ravel())
    order = np.argsort(xa[keep], kind="stable")
    return xs, ys, codes[keep][order]


def _resolve_vce(vce: str, clustered: bool) -> str:
    if vce not in _bw.VCES:
        raise MethodIncompatibility(
            f"vce must be one of {_bw.VCES}; got {vce!r}.",
            recovery_hint="Use 'nn' (the default) or 'hc3'; with cluster= use "
            "'cr1', 'cr2' or 'cr3'.",
        )
    if clustered:
        return _CLUSTERED.get(vce, vce)
    if vce.startswith("cr"):
        raise MethodIncompatibility(
            f"vce={vce!r} is a clustered variance and needs cluster=.",
            recovery_hint="Pass cluster=, or use vce='hc" + vce[-1] + "'.",
        )
    return vce


@records_call("lpbwselect_ce_dpi")
def lpbwselect_ce_dpi(
    x: np.ndarray,
    y: np.ndarray,
    eval_point: float,
    *,
    kernel: Literal[
        "epanechnikov", "triangular", "uniform", "gaussian"
    ] = "epanechnikov",
    p: int = 1,
    deriv: int = 0,
    interior: bool = False,
    n_neighbors: int = 3,
    bwcheck: int = 21,
    bwregul: float = 1.0,
    vce: Literal["nn", "hc0", "hc1", "hc2", "hc3", "cr1", "cr2", "cr3"] = "nn",
    cluster: Optional[np.ndarray] = None,
    bias_weights: Literal["intercept", "derivative"] = "intercept",
    search_tol: Optional[float] = None,
) -> Dict[str, float]:
    """Coverage-error-optimal direct plug-in, as ``bwselect('ce-dpi')``.

    The bandwidth at which the robust bias-corrected 95 percent interval of
    :func:`sp.lprobust_at_point` with ``b = h`` has the smallest coverage
    error, according to the Edgeworth expansion of Calonico, Cattaneo and
    Farrell (2018, supplement S.II.2). It minimizes over ``h``

    ``| q1 / (n h) + n h^(2p+5) (B1 + h B2)^2 q2 + h^(p+2) (B1 + h B2) q3 |``

    where ``q1``, ``q2`` and ``q3`` are sample analogues of the terms of the
    expansion (variance, skewness and kurtosis of the weighted residuals and
    the noise of the variance estimate) computed in the window of the
    ``mse-dpi`` bandwidth, and ``B1``, ``B2`` are the constants of the two
    leading terms of the bias that the correction leaves. The derivatives
    ``m^(p+2)`` and ``m^(p+3)`` in them come from polynomial fits of degree
    ``p + 4`` and ``p + 5`` to the whole sample.

    Use it when the interval matters more than the point estimate. The rule
    of thumb :func:`sp.lpbwselect_ce_rot` only rescales the ``mse-dpi``
    bandwidth, and is steadier in small samples.

    Parameters
    ----------
    x, y : array-like
        Running variable and outcome; rows with a non-finite value are
        dropped.
    eval_point : float
        Evaluation point.
    kernel : {'epanechnikov', 'triangular', 'uniform', 'gaussian'}
        Kernel function. Default epanechnikov.
    p : int
        Order of the local polynomial for the point estimate. Default 1.
    deriv : int
        Derivative order; ``p - deriv`` must be odd. Default 0.
    interior : bool
        ``True`` treats the point as an interior one, where the first bias
        constant vanishes with ``h``: the two constants are combined at the
        ``mse-dpi`` bandwidth and the expansion with the faster rate is
        minimized. Default ``False``, as in R and Stata.
    n_neighbors : int
        Nearest neighbours in the variance estimates of ``vce='nn'``.
        Default 3.
    bwcheck : int
        Minimum number of observations in the windows of the ``mse-dpi``
        stages. The result itself is not widened. Default 21.
    bwregul : float
        Scale of the regularization term of the ``mse-dpi`` stages. Default 1.
    vce : {'nn', 'hc0', 'hc1', 'hc2', 'hc3', 'cr1', 'cr2', 'cr3'}
        Residuals behind the variance estimates: nearest neighbour (the
        default), or those of the local fit with the usual corrections. With
        ``cluster=``, ``'nn'``, ``'hc0'`` and ``'hc1'`` become ``'cr1'``,
        ``'hc2'`` becomes ``'cr2'`` and ``'hc3'`` becomes ``'cr3'``.
    cluster : array-like, optional
        Cluster identifiers. The scores are summed by cluster in the
        ``mse-dpi`` stages; the coverage-error step has no clustered form and
        uses the residuals alone. Rows with a missing cluster are dropped.
    bias_weights : {'intercept', 'derivative'}
        Weights in ``B1`` and ``B2``; it matters with ``deriv > 0`` only.
        ``'intercept'`` (default) uses those of the fitted value, as R and
        Stata do. ``'derivative'`` uses those of the derivative that is
        estimated, which is what the published formula says.
    search_tol : float, optional
        Tolerance of the line search, in the units of ``x`` (of
        ``h n^(1/(p+4))`` when ``interior=True``). Default ``1.2e-4``, that of
        R's ``optimize``; Stata lands on the same values. It is coarse when
        ``x`` has a small range: with ``x`` between 0 and 0.01 it moves ``h``
        by a few percent, and a warning says so from one percent on. Pass a
        smaller number, such as ``1e-6`` times the range of ``x``, for the
        exact minimum.

    Returns
    -------
    dict
        ``h``; ``b``, the bias bandwidth of :func:`sp.lpbwselect_ce_rot`,
        which R and Stata report beside it; ``h_mse``, the ``mse-dpi``
        bandwidth it starts from; and the constants ``q1``, ``q2``, ``q3``,
        ``B1`` and ``B2`` of the objective.

    Raises
    ------
    MethodIncompatibility
        For ``p - deriv`` even or invalid options.
    DataInsufficient
        When fewer than ``bwcheck`` rows, or too few distinct values of ``x``
        for the global polynomials, are available.
    NumericalInstability
        When a pilot fit is singular or the outcome has no noise.

    Notes
    -----
    One term of ``q1`` depends on the units of the data, in the published
    formula and in both programs: the squared skewness is multiplied by the
    variance, which leaves a factor in the units of ``x`` times ``y`` squared.
    Multiplying ``x`` by ``c`` therefore changes the bandwidth (after dividing
    it by ``c``) exactly as multiplying ``y`` by ``sqrt(c)`` does. The term
    vanishes when either is measured in large units. When leaving it out would
    change ``h`` by more than 10 percent a warning gives both values.

    The objective is an absolute value and can reach zero. The line search
    stops within its tolerance there, on a side that rounding decides, so two
    programs can differ by up to ``search_tol`` at such a point. R and Stata
    also fit raw powers of ``x`` to uncentred data, which costs them digits
    when ``x`` or ``y`` lies far from zero, or when ``p`` is 3 or more.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> x = rng.uniform(0, 2, 400)
    >>> y = np.sin(2 * x) + rng.normal(0, 0.3, 400)
    >>> bw = sp.lpbwselect_ce_dpi(x, y, eval_point=0.0)
    >>> fit = sp.lprobust_at_point(x, y, eval_point=0.0, h=bw["h"])
    >>> bool(abs(fit.tau_bc) < 3 * fit.se_rb)      # the true value is 0
    True

    References
    ----------
    [@calonico2018effect], [@calonico2019nprobust]
    """
    _bw.check_kernel(kernel)
    _bw.check_orders(p, deriv, odd_only="ce-dpi")
    if bias_weights not in ("intercept", "derivative"):
        raise MethodIncompatibility(
            "bias_weights must be 'intercept' or 'derivative'; got "
            f"{bias_weights!r}.",
            recovery_hint="'intercept' reproduces R and Stata.",
        )
    how = _resolve_vce(vce, cluster is not None)
    if int(n_neighbors) != n_neighbors or n_neighbors < 1:
        raise MethodIncompatibility(
            f"n_neighbors must be a positive integer; got {n_neighbors!r}.",
            recovery_hint="The reference default is 3.",
        )
    if not np.isfinite(float(eval_point)):
        raise MethodIncompatibility(
            f"eval_point must be a finite number; got {eval_point!r}.",
            recovery_hint="Pass a value of the running variable.",
        )
    tol = LINE_TOL if search_tol is None else float(search_tol)
    if not (np.isfinite(tol) and tol > 0):
        raise MethodIncompatibility(
            f"search_tol must be a positive number; got {search_tol!r}.",
            recovery_hint="Leave it out for the tolerance of R, or pass 1e-6 "
            "times the range of x.",
        )
    xs, ys, codes = _clean_with_cluster(x, y, cluster)
    _bw.check_bwcheck(xs.size, bwcheck)
    try:
        found = ce_dpi_point(
            xs,
            ys,
            float(eval_point),
            p=int(p),
            deriv=int(deriv),
            kernel=kernel,
            interior=bool(interior),
            n_neighbors=int(n_neighbors),
            bwcheck=int(bwcheck),
            bwregul=float(bwregul),
            vce=how,
            cluster=codes,
            published_bias=bias_weights == "derivative",
            search_tol=tol,
        )
    except np.linalg.LinAlgError as exc:
        raise NumericalInstability(
            f"a local polynomial fit is singular at eval_point={eval_point!r}; "
            "the window holds too few distinct values of x.",
            recovery_hint="Raise bwcheck so every pilot window holds more "
            "observations, or supply the bandwidth directly.",
        ) from exc
    h, other = found["h"], found.pop("h_without_unit_term")
    exact = found.pop("h_exact")
    if abs(h - exact) > SEARCH_WARNING * min(h, exact):
        warnings.warn(
            StatsPAIWarning(
                f"ce-dpi at {eval_point!r}: x has a range of {np.ptp(xs):.3g}, "
                f"for which the line search with tolerance {tol:.2g} is coarse. "
                f"It stops at h = {h:.4g}; the minimum is at {exact:.4g}.",
                recovery_hint="For the minimum call sp.lpbwselect_ce_dpi with "
                f"search_tol={1e-6 * float(np.ptp(xs)):.1g} and pass its h on. "
                "The default is the tolerance of R and Stata.",
                diagnostics={"h": h, "h_exact": exact, "search_tol": tol},
            ),
            stacklevel=2,
        )
    if abs(h - other) > UNIT_WARNING * min(h, other):
        warnings.warn(
            StatsPAIWarning(
                f"ce-dpi at {eval_point!r}: one term of the published formula "
                "depends on the units of y and of x. In the present units h = "
                f"{h:.4g}; with either in much larger units it would be {other:.4g} "
                "(in the present units of x).",
                recovery_hint="Report the units of y and x with the bandwidth, "
                "or use 'ce-rot' or 'mse-dpi', which do not depend on them.",
                diagnostics={"h": h, "h_without_unit_term": other},
            ),
            stacklevel=2,
        )
    b_mse = found.pop("b_mse")
    out = {"h": found.pop("h")}
    out["b"] = b_mse * _sel.ce_rescale(int(p) + 1, int(p) + 1, xs.size)
    out.update(found)
    return out
