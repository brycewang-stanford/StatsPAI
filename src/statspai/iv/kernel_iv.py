"""
Kernel IV regression with a uniform band.

Estimates the structural function ``h(D)`` in ``Y = h(D) + u`` when ``D``
is endogenous and an instrument ``Z`` is available, by kernel smoothing
only. The estimator is a control-function one, for the triangular model

    D = m(Z) + V,        E[u | Z, V] = E[u | V] = lambda(V),

under which ``E[Y | D, V] = h(D) + lambda(V)``:

1. ``V`` is the residual of a local-linear regression of ``D`` on ``Z``;
2. ``g(d, v) = E[Y | D = d, V = v]`` is estimated by a bivariate
   local-linear regression at each grid point ``d`` and each observed
   residual ``v``;
3. ``h(d_j) - h(d_{j-1})`` is the average of ``g(d_j, v) - g(d_{j-1}, v)``
   over the residuals with support at both grid points, which removes
   ``lambda`` exactly under additivity, and the level is set by
   ``E[Y] = E[h(D)]``.

The estimate is linear in ``Y`` given the first stage and the bandwidths.
The uniform band is a multiplier bootstrap of the influence of each
observation: through its residual in the additive fit, through the
estimated ``V``, and through the level. It does not cover the smoothing
bias. (Until December 2026 it left out the last two influences and was too
narrow.)

With several instruments, or with exogenous regressors ``X``, the model is
``D = m(Z, X) + V`` and ``Y = h(D) + X'b + u``, ``E[u | Z, X, V] = E[u | V]``.
``V`` then comes from a multivariate local-linear regression and ``b`` from
partialling ``E[. | D, V]`` out of ``Y`` and ``X``; the steps above are
applied to ``Y - (X - mean(X))'b``.

See also Lob et al. (2025, arXiv 2511.21603) on uniform inference for
kernel instrumental-variable regression; the estimator here is the
control-function one described above, not an RKHS two-stage estimator.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Optional, Sequence, Union

import numpy as np
import pandas as pd

from .._result_serialize import ResultProtocolMixin
from ..core._critical import level_label
from ..core._linalg import pinv as _pinv
from ..exceptions import DataInsufficient, IdentificationFailure, MethodIncompatibility


@dataclass
class KernelIVResult(ResultProtocolMixin):
    """Output of kernel IV regression.

    Returned by :func:`sp.kernel_iv`. Holds the treatment grid, the
    estimated structural function ``h_hat`` on that grid, the uniform
    confidence band (``ci_low`` / ``ci_high``), and the bandwidth.
    Call ``.summary()`` for a formatted preview.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(42)
    >>> n = 300
    >>> z = rng.normal(size=n)
    >>> u = rng.normal(size=n)
    >>> d = 0.8 * z + 0.5 * u + rng.normal(size=n)
    >>> y = np.sin(d) + u + 0.3 * rng.normal(size=n)
    >>> df = pd.DataFrame({'y': y, 'd': d, 'z': z})
    >>> res = sp.kernel_iv(df, y='y', treat='d', instrument='z',
    ...                    n_boot=50)
    >>> isinstance(res, sp.KernelIVResult)
    True
    >>> res.h_hat.shape  # structural function on a 30-point grid
    (30,)
    """

    grid: np.ndarray  # (n_grid,) treatment values
    h_hat: np.ndarray  # (n_grid,) structural function estimate
    ci_low: np.ndarray
    ci_high: np.ndarray
    bandwidth: float
    n_obs: int
    #: coefficients and standard errors of the exogenous regressors
    exog_coefficients: Optional[pd.DataFrame] = None
    #: the intervals have level ``1 - alpha``
    alpha: float = 0.05

    def summary(self) -> str:
        rows = [
            "Kernel IV Regression (uniform CI)",
            "=" * 42,
            f"  N = {self.n_obs}, bandwidth = {self.bandwidth:.4f}",
            f"  d        h(d)     {level_label(self.alpha)} UCB",
        ]
        if self.exog_coefficients is not None:
            rows[3:3] = [
                f"  {name}: {b:+.4f} (se {se:.4f})"
                for name, b, se in self.exog_coefficients.itertuples()
            ]
        for d, h, lo, hi in zip(
            self.grid[:5], self.h_hat[:5], self.ci_low[:5], self.ci_high[:5]
        ):
            rows.append(f"  {d:+.3f}  {h:+.4f}   [{lo:+.4f}, {hi:+.4f}]")
        if len(self.grid) > 5:
            rows.append(f"  ... (+{len(self.grid) - 5} more)")
        return "\n".join(rows)


def _kern(u: Any) -> Any:
    return np.exp(-0.5 * u * u)


def _local_linear(y: np.ndarray, x: np.ndarray, at: np.ndarray, h: float) -> Any:
    """Local-linear regression of ``y`` on ``x`` evaluated at ``at``."""
    out = np.empty(len(at))
    for start in range(0, len(at), 512):
        pts = at[start : start + 512]
        u = x[None, :] - pts[:, None]
        w = _kern(u / h)
        s0, s1, s2 = w.sum(1), (w * u).sum(1), (w * u * u).sum(1)
        t0, t1 = w @ y, (w * u) @ y
        den = s0 * s2 - s1 * s1
        flat = np.abs(den) < 1e-12 * np.maximum(s0 * s2, 1e-300)
        out[start : start + 512] = np.where(
            flat,
            t0 / np.maximum(s0, 1e-300),
            (s2 * t0 - s1 * t1) / np.where(flat, 1, den),
        )
    return out


def _through_first_stage(
    R: np.ndarray, x: np.ndarray, h: float, L1: Optional[np.ndarray]
) -> np.ndarray:
    """``R @ L1`` with ``L1`` the first-stage smoother, that of the
    local-linear regression on ``x`` when it is not given."""
    if L1 is not None:
        return np.asarray(R @ L1)
    out = np.zeros((len(R), len(x)))
    for start in range(0, len(x), 512):
        u = x[None, :] - x[start : start + 512][:, None]
        w = _kern(u / h)
        s0, s1, s2 = w.sum(1), (w * u).sum(1), (w * u * u).sum(1)
        den = s0 * s2 - s1 * s1
        flat = np.abs(den) < 1e-12 * np.maximum(s0 * s2, 1e-300)
        den = np.where(flat, 1.0, den)
        a = np.where(flat, 1.0 / np.maximum(s0, 1e-300), s2 / den)
        b = np.where(flat, 0.0, s1 / den)
        out += R[:, start : start + 512] @ (w * (a[:, None] - b[:, None] * u))
    return out


def _control_function_operator(
    D: np.ndarray,
    V: np.ndarray,
    grid: np.ndarray,
    h_d: float,
    h_v: float,
    ridge: float,
    rows: np.ndarray,
    trim: float = 0.02,
) -> np.ndarray:
    """The ``(n_grid, n)`` matrix ``L`` with ``h_hat = L @ Y``.

    ``rows`` indexes the residuals ``v_i`` the surface is evaluated at.
    """
    n = len(D)
    dV = V[None, :] - V[rows][:, None]  # [i, k] = V_k - v_i
    Kv = _kern(dV / h_v)
    Kv1 = Kv * dV
    Kv2 = Kv1 * dV
    eye = np.eye(3)[None]

    def surface(d: float) -> Any:
        u = D - d
        a = _kern(u / h_d)
        b = a * u
        c = b * u
        S00, S10, S20 = Kv @ a, Kv @ b, Kv @ c
        S01, S11, S02 = Kv1 @ a, Kv1 @ b, Kv2 @ a
        A = np.stack(
            [
                np.stack([S00, S10, S01], 1),
                np.stack([S10, S20, S11], 1),
                np.stack([S01, S11, S02], 1),
            ],
            1,
        )
        ok = S00 > trim * S00.max()
        coef = np.zeros((len(rows), 3))
        if ok.any():
            scale = np.trace(A[ok], axis1=1, axis2=2)[:, None, None] / 3.0
            rhs = np.zeros((int(ok.sum()), 3, 1))
            rhs[:, 0, 0] = 1.0
            coef[ok] = np.linalg.solve(A[ok] + ridge * 1e-6 * scale * eye, rhs)[:, :, 0]
        return a, b, coef, ok

    def row_vector(a: Any, b: Any, coef: Any, mask: Any) -> Any:
        m = mask / mask.sum()
        return (
            a * ((coef[:, 0] * m) @ Kv)
            + b * ((coef[:, 1] * m) @ Kv)
            + a * ((coef[:, 2] * m) @ Kv1)
        )

    L = np.zeros((len(grid), n))
    prev = surface(float(grid[0]))
    broken = False
    for j in range(1, len(grid)):
        cur = surface(float(grid[j]))
        both = prev[3] & cur[3]
        if broken or both.sum() < 5:
            L[j] = np.nan
            broken = True
        else:
            L[j] = (
                L[j - 1]
                + row_vector(cur[0], cur[1], cur[2], both)
                - row_vector(prev[0], prev[1], prev[2], both)
            )
        prev = cur

    # Level: E[Y] = E[h(D)] over the observations inside the grid.
    good = np.isfinite(L).all(1)
    if good.sum() >= 2:
        g_ok = grid[good]
        inside = (D >= g_ok[0]) & (D <= g_ok[-1])
        if inside.sum() >= 5:
            pos = np.clip(np.searchsorted(g_ok, D[inside]) - 1, 0, len(g_ok) - 2)
            frac = (D[inside] - g_ok[pos]) / (g_ok[pos + 1] - g_ok[pos])
            p_bar = np.zeros(len(g_ok))
            np.add.at(p_bar, pos, 1 - frac)
            np.add.at(p_bar, pos + 1, frac)
            p_bar /= inside.sum()
            shift = inside / inside.sum() - p_bar @ L[good]
            L[good] = L[good] + shift[None, :]
    return L


def _first_stage(D: np.ndarray, W: np.ndarray) -> np.ndarray:
    """Smoother matrix of the local-linear regression of ``D`` on the
    columns of ``W``. Bandwidths ``c sd n^(-1/(4 + q))`` with the multiple
    ``c`` chosen by leave-one-out cross-validation: a fixed one leaves too
    much noise in ``V`` when ``m`` is nearly linear. Variables with two
    values are cells."""
    from ..nonparametric._np_semi_common import Regressors, Smoother, need_identified

    C = W - W.mean(axis=0)
    size = np.linalg.norm(C, axis=0)
    if np.any(size == 0) or np.linalg.matrix_rank(C / size, tol=1e-9) < W.shape[1]:
        raise IdentificationFailure(
            "kernel_iv: the instruments and exogenous regressors are collinear "
            "or constant.",
            recovery_hint="Drop the redundant columns.",
        )
    names = [f"w{j}" for j in range(W.shape[1])]
    two = [v for v, w in zip(names, W.T) if np.unique(w).size == 2]
    regs = Regressors(pd.DataFrame(W, columns=names), names, "kernel_iv", unordered=two)
    smoother, best, out = Smoother(regs, D, 1), np.inf, None
    for c in (0.7, 1.06, 1.6, 2.4, 3.6, 5.4):
        L = smoother.matrix(regs.rule(c))[0]
        with np.errstate(divide="ignore", invalid="ignore"):
            loo = float(np.mean(((D - L @ D) / (1.0 - np.diag(L))) ** 2))
        if loo < best:
            best, out = loo, L
    return need_identified(L if out is None else out, "kernel_iv", "first stage")


def _relevel(
    L: np.ndarray, D: np.ndarray, V: np.ndarray, grid: np.ndarray, h: float
) -> np.ndarray:
    """``L`` with the level fixed by ``mean(lambda(V_i)) = 0`` over the whole
    sample. The level in :func:`_control_function_operator` takes the mean of
    ``Y`` over the observations with ``D`` inside the grid, where ``lambda(V)``
    need not average to zero."""
    ok = np.isfinite(L).all(axis=1)
    g = grid[ok]
    inside: Union[np.ndarray, List[int]] = (
        np.flatnonzero((D >= g[0]) & (D <= g[-1])) if len(g) > 1 else []
    )
    if len(inside) < 5:
        return L
    pos = np.clip(np.searchsorted(g, D[inside]) - 1, 0, len(g) - 2)
    frac = ((D[inside] - g[pos]) / (g[pos + 1] - g[pos]))[:, None]
    at_d = (1 - frac) * L[ok][pos] + frac * L[ok][pos + 1]
    u = V[inside][None, :] - V[:, None]
    w = _kern(u / h)
    s0, s1, s2 = w.sum(1), (w * u).sum(1), (w * u * u).sum(1)
    den = s0 * s2 - s1 * s1
    use = den > 1e-10 * s0 * s2
    rows = (s2[use, None] * w[use] - s1[use, None] * (w * u)[use]) / den[use, None]
    a = rows.mean(axis=0)
    shift = -a @ at_d
    shift[inside] += a
    out = L.copy()
    out[ok] += shift
    return out


def _partial_out(
    Y: np.ndarray, X: np.ndarray, DV: np.ndarray, h: np.ndarray, names: List[str]
) -> np.ndarray:
    """``B`` with ``b = B Y`` in ``Y = g(D, V) + X'b + e``, after
    partialling the bivariate local-linear fit out of ``Y`` and ``X``."""
    from ..nonparametric._np_semi_common import Regressors, Smoother, need_identified

    regs = Regressors.of_matrix(DV, ["D", "V"], "kernel_iv")
    L = Smoother(regs, Y, 1).matrix(h)[0]
    # Isolated points of (D, V) have no local fit: they are left out here.
    keep = np.isfinite(L).all(axis=1)
    if keep.sum() < max(10, 0.5 * len(Y)):
        need_identified(L, "kernel_iv", "regression on (D, V)")
    L = np.where(keep[:, None], L, 0.0)
    Xt = (X - L @ X) * keep[:, None]
    if np.linalg.matrix_rank(Xt, tol=1e-8 * np.linalg.norm(X - X.mean(axis=0))) < len(
        names
    ):
        raise IdentificationFailure(
            "kernel_iv: the exogenous regressors are collinear, constant, or a "
            "function of the treatment and the control variable.",
            recovery_hint="Drop the redundant columns of exog=.",
        )
    half = _pinv(Xt)
    return np.asarray(half - half @ L)


def kernel_iv(
    data: pd.DataFrame,
    y: str,
    treat: str,
    instrument: Union[str, Sequence[str]],
    grid: Optional[np.ndarray] = None,
    bandwidth: Optional[float] = None,
    ridge: float = 1e-3,
    alpha: float = 0.05,
    n_boot: int = 100,
    seed: int = 0,
    exog: Union[str, Sequence[str], None] = None,
) -> KernelIVResult:
    """
    Kernel IV regression of Y on D instrumented by Z.

    A control-function estimator of ``h`` in ``Y = h(D) + u`` under the
    triangular model ``D = m(Z) + V`` with ``E[u | Z, V] = E[u | V]``: the
    first-stage residual ``V`` is the control variable, ``E[Y | D, V]`` is
    fitted by bivariate local-linear regression, and ``h`` is recovered by
    differencing that surface along ``D`` over common support. See the
    module docstring for the steps.

    Parameters
    ----------
    data : pd.DataFrame
    y, treat : str
        Outcome and continuous endogenous treatment.
    instrument : str or sequence of str
        Excluded instrument(s). At least one must be continuous, or the
        control variable has no variation left at a given treatment value.
    grid : array, optional
        Grid of treatment values to evaluate h(d); defaults to the
        empirical 5–95th percentile range with 30 points. Must be
        increasing.
    bandwidth : float, optional
        Bandwidth for the treatment in the second stage. Defaults to a
        rule-of-thumb value at the two-dimensional rate,
        ``1.06 sd(D) n^(-1/6)``. The residual and the instrument use the
        same rule on their own scales.
    ridge : float, default 1e-3
        Relative ridge added to each local 3x3 system (times ``1e-6`` of
        its mean diagonal), for numerical stability only.
    alpha : float
    n_boot : int, default 100
        Multiplier-bootstrap replications for the uniform band.
    seed : int
    exog : str or sequence of str, optional
        Exogenous regressors. They enter the first stage
        nonparametrically and the outcome linearly; ``h`` is reported at
        their means and their coefficients in ``exog_coefficients``.

    Returns
    -------
    KernelIVResult

    Notes
    -----
    Until the 2026-10 fix this function did not use the instrument: it
    returned the kernel regression of ``Y`` on ``D``, the confounded
    ``E[Y | D]``. On ``Y = sin(D) + u`` with ``D = 0.8 Z + 0.5 u + e`` and
    3,000 observations, the root mean squared error of the shape over
    ``[-1.5, 1.5]`` was 0.25; it is now 0.05.

    The model is restrictive in one direction (an additive first-stage
    error that carries all the endogeneity) and free in the other (no
    ill-posed inversion, so no regularisation bias in ``h``). For the
    series estimator that needs only ``E[u | Z] = 0`` see ``sp.iv.npiv``;
    for several endogenous regressors or exogenous ones that enter
    nonparametrically see ``sp.npiv_cf``.

    The first stage smooths over all instruments and exogenous regressors
    at once, so it needs many observations with more than three or four.
    Memory is ``O(min(n, 1500) * n)``.

    The band covers the sampling error, first stage included, for the given
    bandwidths. With the default bandwidth the smoothing bias is of the same
    order as the standard error; a smaller ``bandwidth`` makes the band wider
    and more honest.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(42)
    >>> n = 300
    >>> z = rng.normal(size=n)
    >>> u = rng.normal(size=n)
    >>> d = 0.8 * z + 0.5 * u + rng.normal(size=n)
    >>> y = np.sin(d) + u + 0.3 * rng.normal(size=n)
    >>> df = pd.DataFrame({'y': y, 'd': d, 'z': z})
    >>> res = sp.kernel_iv(df, y='y', treat='d', instrument='z',
    ...                    n_boot=50)
    >>> res.n_obs
    300
    >>> res.h_hat.shape  # structural function on a 30-point grid
    (30,)
    >>> text = res.summary()  # h(d) with uniform 95% band
    """
    z_names = [instrument] if isinstance(instrument, str) else list(instrument)
    x_names = [exog] if isinstance(exog, str) else list(exog or [])
    used = [y, treat, *z_names, *x_names]
    if not z_names or len(set(used)) < len(used):
        raise MethodIncompatibility(
            "kernel_iv: y, treat, instrument and exog must be different columns "
            "and at least one instrument is needed.",
            recovery_hint="Name each column in one role only.",
        )
    df = data[used].dropna().reset_index(drop=True)
    Y = df[y].to_numpy(float)
    D = df[treat].to_numpy(float)
    Z = df[z_names[0]].to_numpy(float)
    X = df[x_names].to_numpy(float)
    n = len(df)
    if n < 30:
        raise DataInsufficient(f"kernel_iv needs at least 30 complete rows, got {n}.")

    def rule(x: np.ndarray, rate: float) -> float:
        return float(1.06 * x.std(ddof=1) * n**rate)

    if grid is None:
        grid = np.linspace(np.quantile(D, 0.05), np.quantile(D, 0.95), 30)
    grid = np.asarray(grid, dtype=float)
    if len(grid) < 2 or np.any(np.diff(grid) <= 0):
        raise MethodIncompatibility(
            "grid must hold at least two increasing treatment values."
        )
    rng = np.random.default_rng(seed)

    # Stage 1: control variable.
    L1, h_z = None, rule(Z, -1 / 5)
    if len(z_names) == 1 and not x_names:
        V = D - _local_linear(D, Z, Z, h_z)
    else:
        L1 = _first_stage(D, df[[*z_names, *x_names]].to_numpy(float))
        V = D - L1 @ D
    if V.std(ddof=1) < 1e-10 * max(D.std(ddof=1), 1e-300):
        raise IdentificationFailure(
            "kernel_iv: the treatment is an exact function of the instrument, "
            "so there is no first-stage residual to control for."
        )
    h_d = float(bandwidth) if bandwidth is not None else rule(D, -1 / 6)
    h_v = rule(V, -1 / 6)
    bandwidth = h_d

    # Stage 2: h_hat = L @ Y.
    rows = np.arange(n) if n <= 1500 else np.sort(rng.choice(n, 1500, replace=False))
    L = _control_function_operator(D, V, grid, h_d, h_v, ridge, rows)
    B = None
    if L1 is not None:
        L = _relevel(L, D, V, grid, h_v)
    if x_names:
        B = _partial_out(Y, X, np.column_stack([D, V]), np.array([h_d, h_v]), x_names)
        adjust = (X - X.mean(axis=0)) @ B
        beta = B @ Y
        L = L - L @ adjust
        Y = Y - adjust @ Y
    h_hat = L @ Y

    # Uniform band: multiplier bootstrap of the influence of each observation.
    ok = np.isfinite(h_hat)
    if ok.sum() >= 2:
        h_at_d = np.interp(D, grid[ok], h_hat[ok])
    else:
        h_at_d = np.full(n, np.nanmean(Y))
    lam = _local_linear(Y - h_at_d, V, V, h_v)
    fitted = h_at_d + lam
    resid = Y - fitted
    # V enters with the error -(mhat - m) = -L1 V of the first stage, which
    # moves Y by lambda'(V) (mhat - m). The level of h uses mean(lambda(V_i))
    # = 0 over the observations that set it, with the estimated V_i.
    step = 0.05 * h_v
    slope = _local_linear(Y - h_at_d, V, V + step, h_v)
    slope = (slope - _local_linear(Y - h_at_d, V, V - step, h_v)) / (2 * step)
    sets = np.ones(n, dtype=bool)
    if L1 is None and ok.sum() >= 2:
        sets = (D >= grid[ok][0]) & (D <= grid[ok][-1])
    share = sets / max(int(sets.sum()), 1)
    R = [np.nan_to_num(L) * slope - share * slope]
    if B is not None:
        R.append(B * slope)
    first = _through_first_stage(np.vstack(R), Z, h_z, L1) * V
    infl = L * resid + share * (lam - share @ lam) + first[: len(grid)]
    table = None
    if B is not None:
        part = B * resid + first[len(grid) :]
        table = pd.DataFrame(
            {"coef": beta, "se": np.sqrt((part**2).sum(axis=1))}, index=x_names
        )
    boot = np.full((n_boot, len(grid)), np.nan)
    for b in range(n_boot):
        boot[b] = h_hat + infl @ rng.choice([-1.0, 1.0], size=n)
    if n_boot >= 2:
        sd = np.nanstd(boot, axis=0, ddof=1)
    else:
        sd = np.full(len(grid), np.nan)
    with np.errstate(all="ignore"):
        ratio = np.abs(boot - h_hat) / np.where(sd > 0, sd, np.nan)
        sup_band = (
            np.nanquantile(np.nanmax(ratio, axis=1), 1 - alpha)
            if n_boot >= 2 and np.isfinite(ratio).any()
            else np.nan
        )
    if not np.isfinite(sup_band):
        from .._deferred import stats

        sup_band = stats.norm.ppf(1 - alpha / 2)
    ci_low = h_hat - sup_band * sd
    ci_high = h_hat + sup_band * sd

    _result = KernelIVResult(
        grid=grid,
        h_hat=h_hat,
        ci_low=ci_low,
        ci_high=ci_high,
        bandwidth=float(bandwidth),
        n_obs=n,
        exog_coefficients=table,
        alpha=float(alpha),
    )
    try:
        from ..output._lineage import attach_provenance as _attach_prov

        _attach_prov(
            _result,
            function="sp.iv.kernel_iv",
            params={
                "y": y,
                "treat": treat,
                "instrument": instrument,
                "exog": exog,
                "bandwidth": bandwidth,
                "ridge": ridge,
                "alpha": alpha,
                "n_boot": n_boot,
                "seed": seed,
            },
            data=data,
            overwrite=False,
        )
    except Exception:  # pragma: no cover
        pass
    return _result
