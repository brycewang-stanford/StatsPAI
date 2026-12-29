"""Random-effects regression with sample selection (Stata ``xtheckman``)."""

from __future__ import annotations

from typing import Any, List, Optional, Tuple

import numpy as np
import pandas as pd

from ..core._call_record import records_call
from ..core._collinear import drop_collinear
from ..core._linalg import lstsq as _lstsq
from ..exceptions import (
    ColumnNotFound,
    ConvergenceFailure,
    DataInsufficient,
    MethodIncompatibility,
    NumericalInstability,
)
from ._complex_special import norm_cdf, norm_logcdf, norm_mills
from ._design_rebuild import columns_of, rebuild
from ._erm_build import _covariance, _design, _split, _vce, _words
from ._latent_ml import (
    Block,
    Density,
    LatentModel,
    check_points,
    jacobian,
    maximise_latent,
)
from ._latent_result import LatentResult, effects_table
from ._ml_engine import information_inverse
from ._optim_helpers import se_from_vcov

_LOG_2PI = float(np.log(2.0 * np.pi))


def selection_density(y: np.ndarray, s: np.ndarray) -> Density:
    """Bivariate normal selection model given the two indices: ``y`` is
    observed where ``s = 1``. Ancillaries: log standard deviation of the
    outcome error and inverse hyperbolic tangent of the correlation."""
    on = s == 1

    def parts(
        eta: np.ndarray, aux: np.ndarray, grad: bool
    ) -> Tuple[np.ndarray, np.ndarray, List[np.ndarray]]:
        e1, e2 = eta[:, :, 0], eta[:, :, 1]
        sig, rho = np.exp(aux[0]), np.tanh(aux[1])
        c = np.sqrt(1.0 - rho * rho)
        logf = np.empty_like(e1)
        logf[~on] = norm_logcdf(-e2[~on])
        z = (y[on, None] - e1[on]) / sig
        a = (e2[on] + rho * z) / c
        logf[on] = -0.5 * _LOG_2PI - aux[0] - 0.5 * z * z + norm_logcdf(a)
        if not grad:
            return logf, np.zeros((0, 0, 2)), []
        dE = np.zeros(e1.shape + (2,))
        ds, dr = np.zeros_like(e1), np.zeros_like(e1)
        m = norm_mills(a)
        dE[~on, :, 1] = -norm_mills(-e2[~on])
        dE[on, :, 0] = (z - m * rho / c) / sig
        dE[on, :, 1] = m / c
        ds[on] = z * z - 1.0 - m * rho * z / c
        # d a / d rho = (z + rho e2) / c^3 and d rho / d atanh(rho) = c^2
        dr[on] = m * (z + rho * e2[on]) / c
        return logf, dE, [ds, dr]

    return parts


@records_call("xtheckman")
def xtheckman(
    formula: str,
    data: pd.DataFrame,
    *,
    select: str,
    id: str,
    intpoints: int = 7,
    vce: Optional[str] = None,
    cluster: Optional[str] = None,
    maxiter: int = 300,
    tol: float = 1e-8,
    alpha: float = 0.05,
) -> LatentResult:
    """
    Random-effects regression with sample selection (Stata ``xtheckman``).

    Outcome and selection have correlated errors at both levels of a panel::

        y_it = x_it' b + a_i + e_it          observed if s_it = 1
        s_it = 1(z_it' g + c_i + v_it > 0)

    with ``(a_i, c_i)`` and ``(e_it, v_it)`` bivariate normal,
    ``Var(v_it) = 1``. Selection biases a random- or fixed-effects regression
    on the selected rows unless both correlations are zero.

    Parameters
    ----------
    formula : str
        Outcome equation, ``"y ~ x1 + x2"``. ``y`` may be missing where the
        selection indicator is 0.
    data : pd.DataFrame
        One row per panel unit and period, selected or not.
    select : str
        Selection equation, ``"s ~ x1 + x2 + z"`` with ``s`` equal to 1 where
        the outcome is observed. It should have a covariate that is not in
        the outcome equation.
    id : str
        Panel unit; the random effects are constant within it.
    intpoints : int, default 7
        Points per dimension of the mean-variance adaptive Gauss-Hermite
        quadrature (Stata ``intpoints()``). Refit with more points to check
        that the estimates do not move.
    vce : {"oim", "robust", "cluster"}, optional
        Covariance of the estimates: inverse observed information (default)
        or the sandwich clustered on ``id`` (``"robust"``, as Stata) or on
        ``cluster``.
    cluster : str, optional
        Cluster identifier; units must be nested in clusters.
    maxiter : int, default 300
        Iterations.
    tol : float, default 1e-8
        Convergence criterion on ``g'(-H)^{-1}g``.
    alpha : float, default 0.05
        Level of the reported intervals.

    Returns
    -------
    LatentResult
        ``params`` holds both equations, ``/var(e.y)``, ``/corr(e.s,e.y)``,
        ``/var(y[id])``, ``/var(s[id])`` and ``/corr(s[id],y[id])``.
        ``latent`` has the predicted random effects, and ``predict()`` the
        outcome mean (``"mu"``), the selection probability (``"pselect"``)
        and the mean among the selected (``"ycond"``).

    Notes
    -----
    Estimates, standard errors and the default quadrature reproduce Stata
    18's ``xtheckman`` on data sorted by the panel identifier; on unsorted
    data Stata 18.0 stops at a lower log likelihood without a warning, while
    the order of the rows does not matter here. The covariates have to be
    uncorrelated with the random effects; add the unit means of the
    time-varying covariates to both equations to relax that.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> unit = np.repeat(np.arange(150), 4)
    >>> x, z, u, e = rng.normal(size=(4, 600))
    >>> a, c = rng.normal(size=(2, 150))[:, unit]
    >>> s = (0.5 + 0.5 * x + z + 0.7 * c + u > 0).astype(int)
    >>> y = np.where(s == 1, 1 + x + a + 0.3 * c + 0.6 * u + 0.8 * e, np.nan)
    >>> df = pd.DataFrame({"id": unit, "x": x, "z": z, "s": s, "y": y})
    >>> res = sp.xtheckman("y ~ x", df, select="s ~ x + z", id="id")
    >>> bool(abs(res.params["y:x"] - 1) < 0.2)
    True
    """
    who = "xtheckman"
    if not isinstance(data, pd.DataFrame):
        raise MethodIncompatibility(f"{who}: data must be a DataFrame.")
    dep, rhs = _split(formula, who, "formula")
    sel, zrhs = _split(select, who, "select=")
    points = check_points(intpoints, 2, who)
    vce_key = _vce(who, vce, cluster, False)
    named = [dep, sel, id] + ([cluster] if cluster else [])
    lost = [c for c in named if c not in data.columns]
    if lost:
        raise ColumnNotFound(
            f"{who}: column(s) {lost} not in data.",
            recovery_hint="Check the spelling against data.columns.",
            diagnostics={"missing": lost},
        )
    used = [c for c in _words(zrhs) if c in data.columns] + named[1:]
    ok = data[used].notna().all(axis=1).to_numpy()
    s_all = data[sel].to_numpy()
    if not np.isin(s_all[ok], (0, 1)).all():
        raise MethodIncompatibility(
            f"{who}: the selection indicator {sel!r} must be 0 / 1.",
            recovery_hint="Code it 1 where the outcome is observed.",
        )
    need = [dep] + [c for c in _words(rhs) if c in data.columns]
    full = data[need].notna().all(axis=1).to_numpy()
    frame = data.loc[ok & (full | (s_all == 0))]
    s = frame[sel].to_numpy(dtype=float)
    on = s == 1
    if on.all() or not on.any():
        raise DataInsufficient(
            f"{who}: the selection indicator does not vary.",
            recovery_hint="Use a random-effects regression without selection.",
        )
    X1, n1, info = _design(rhs, frame.loc[on], True, who)
    X1, n1, _, _ = drop_collinear(X1, n1, who)
    Z, nz, _ = _design(zrhs, frame, True, who)
    Z, nz, _, _ = drop_collinear(Z, nz, who)
    X = np.zeros((len(frame), X1.shape[1]))
    X[on] = X1
    y = np.zeros(len(frame))
    y[on] = frame.loc[on, dep].to_numpy(dtype=float)
    codes, units = pd.factorize(frame[id], sort=True)
    C = len(units)
    p, q = X.shape[1], Z.shape[1]
    if len(frame) <= p + q + 5 or C < 2:
        raise DataInsufficient(
            f"{who}: {len(frame)} rows in {C} units for {p + q + 5} parameters.",
            recovery_hint="Use fewer covariates.",
        )
    model = LatentModel(
        [
            Block(
                dep,
                np.arange(len(frame)),
                [X, Z],
                selection_density(y, s),
                ["lnsig", "atrho"],
            )
        ],
        2,
        codes,
        np.ones(C),
        points,
    )

    def reduced(t: np.ndarray) -> np.ndarray:
        lns, atr, la, lc, atu = t[p + q :]
        r = np.tanh(atu)
        sa, sc = np.exp(la), np.exp(lc)
        load = np.array([sa, 0.0 * sa, sc * r, sc * np.sqrt(1.0 - r * r)])
        return np.concatenate([t[: p + q], load, np.array([lns, atr])])

    try:
        fit = maximise_latent(
            model,
            reduced,
            _start(y, X, Z, on),
            maxiter=int(maxiter),
            tol=tol,
            who=who,
            readapt=True,
        )
    except (ConvergenceFailure, NumericalInstability) as exc:
        last = (exc.diagnostics or {}).get("theta")
        if last is None or abs(last[-1]) < 8.0:
            raise
        raise ConvergenceFailure(
            f"{who}: the correlation of the two random effects has gone to "
            f"{np.sign(last[-1]):.0f}, the edge of its range, where the model is "
            "not regular.",
            recovery_hint="The two equations may share one unit effect: fit that "
            "model with sp.gsem, one latent variable loading on both, or use "
            "sp.eregress(select=...) with cluster= if the unit effects are small.",
            diagnostics=exc.diagnostics,
        ) from exc
    bread = information_inverse(fit.hessian, who)
    groups = None
    if cluster is not None:
        first = frame[cluster].groupby(codes).agg(["first", "nunique"])
        if (first["nunique"] > 1).any():
            raise MethodIncompatibility(
                f"{who}: units are not nested in {cluster!r}.",
                recovery_hint="Every unit must belong to one cluster.",
            )
        groups = first["first"].to_numpy()
    V = _covariance(bread, fit.scores, model.w, vce_key, False, groups)
    t = fit.theta
    names = [f"{dep}:{c}" for c in n1] + [f"{sel}:{c}" for c in nz]
    names += [
        f"/var(e.{dep})",
        f"/corr(e.{sel},e.{dep})",
        f"/var({dep}[{id}])",
        f"/var({sel}[{id}])",
        f"/corr({sel}[{id}],{dep}[{id}])",
    ]

    def report(th: np.ndarray) -> np.ndarray:
        a = th[p + q :]
        tail = [np.exp(2 * a[0]), np.tanh(a[1]), np.exp(2 * a[2])]
        tail += [np.exp(2 * a[3]), np.tanh(a[4])]
        return np.concatenate([th[: p + q], np.array(tail)])

    J = jacobian(report, t)
    Vr = J @ V @ J.T
    mix = np.real(reduced(t))[model.load].reshape(2, 2)

    def post(kind: str) -> pd.DataFrame:
        # every row whose covariates are known, whether or not it was selected
        known = np.flatnonzero(frame[need[1:]].notna().all(axis=1).to_numpy())
        there = rebuild(rhs, info, frame.iloc[known].reset_index(drop=True), who)
        xb, zg = np.full(len(frame), np.nan), Z @ t[p : p + q]
        xb[known[there.index]] = columns_of(there, n1, who) @ t[:p]
        va = np.exp(2 * t[p + q + 2])
        vc = np.exp(2 * t[p + q + 3])
        cov = np.tanh(t[p + q + 4]) * np.sqrt(va * vc)
        cov += np.tanh(t[p + q + 1]) * np.exp(t[p + q])
        scale = np.sqrt(1.0 + vc)
        table = {
            "xb": {dep: xb, sel: zg},
            "mu": {dep: xb},
            "pselect": {sel: norm_cdf(zg / scale)},
            "ycond": {dep: xb + cov / scale * norm_mills(zg / scale)},
        }
        if kind not in table:
            raise MethodIncompatibility(
                f"{who}.predict: type must be one of {sorted(table)}; got {kind!r}.",
                recovery_hint="Use 'mu' for the outcome mean.",
            )
        return pd.DataFrame(table[kind], index=frame.index)

    return LatentResult(
        command=who,
        params=pd.Series(report(t), index=names),
        std_errors=pd.Series(se_from_vcov(Vr), index=names),
        vcov=pd.DataFrame(Vr, index=names, columns=names),
        loglik=fit.ll,
        n_obs=len(frame),
        n_groups=C,
        equations=[dep, sel],
        vce=vce_key,
        alpha=float(alpha),
        converged=fit.converged,
        iterations=fit.n_iter,
        n_free=t.size,
        latent=effects_table(
            model,
            fit,
            [f"{dep}[{id}]", f"{sel}[{id}]"],
            mix,
            pd.Index(units, name=id),
        ),
        model_info={
            "model_type": "Random-effects regression with sample selection",
            "formula": formula,
            "select": select,
            "id": id,
            "intpoints": points,
            "n_selected": int(on.sum()),
            "cluster": cluster,
        },
        _post=post,
    )


def _start(y: np.ndarray, X: np.ndarray, Z: np.ndarray, on: np.ndarray) -> np.ndarray:
    """Least squares and probit, half of each variance in the unit effects."""
    b = _lstsq(X[on], y[on], rcond=None)[0]
    s2 = float(np.var(y[on] - X[on] @ b))
    g = np.zeros(Z.shape[1])
    q = np.where(on, 1.0, -1.0)
    for _ in range(25):
        e = Z @ g
        lam = q * norm_mills(q * e)
        step = np.linalg.solve((Z * (lam * (lam + e))[:, None]).T @ Z, Z.T @ lam)
        g = g + step
        if np.max(np.abs(step)) < 1e-8:
            break
    half = 0.5 * np.log(max(0.5 * s2, 1e-8))
    anc: List[Any] = [half, 0.0, half, -0.5, 0.0]
    return np.concatenate([b, g * 1.15, np.array(anc)])
