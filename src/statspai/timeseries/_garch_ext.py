"""The extended estimation path of :func:`statspai.garch`.

``sp.garch`` sends a model here when it uses something the original path
does not have: moving-average terms in the mean (``ma=``), the
integrated, asymmetric power, Zakoian threshold or Engle-Ng nonlinear
variance equations (``model='igarch'``, ``'aparch'``, ``'tgarch'``,
``'ngarch'``), skewed or unscaled Student t innovations (``dist='skewt'``,
``'t_scale'``), parameters held at given values (``fixed=``), regressors of
the variance (``variance_exog=``), linear constraints
(``linear_constraints=``), a conditional likelihood
(``presample='conditional'``) or the exact EGARCH information
(``hessian='exact'``). Calls that use none of
these never reach this module, so their numbers are unchanged.

Constraints are affine, ``theta = A r + b`` with ``r`` the free
parameters: a fixed parameter is a row of zeros in ``A`` and its value in
``b``; the integrated model solves its last lagged-variance coefficient
from ``sum(alpha) + sum(beta) = 1``. The covariance of ``theta`` is ``A
V_r A'``, as Stata's ``arch ..., constraints()`` reports it.
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple, cast

import numpy as np
from scipy.optimize import minimize

from ..core._linalg import lstsq as _lstsq
from ..exceptions import MethodIncompatibility
from . import _garch_complex as _gc
from . import _garch_dists as _gd
from . import _garch_numerics as _gn
from . import _garch_pocket as _gp
from . import _garch_restrict as _gr
from . import _smooth_derivs as _sd
from ._garch_exog import (
    VARIANCE_FLOOR,
    interior_maximum,
    score_statistic,
    warn_if_degenerate,
)

#: variance equations handled by the sequential kernel, by code
from ._garch_ext_filter import (  # noqa: F401  (re-exported)
    MODEL_CODES,
    NEW_MODELS,
    RUGARCH_MODELS,
    Layout,
    _ext_loop,
    _kernel,
    filter_ext,
)


def persistence_of(
    model: str,
    alpha: np.ndarray,
    gamma: Optional[np.ndarray],
    beta: np.ndarray,
    delta: float,
    dist: str,
    extra: Tuple[float, ...],
) -> float:
    """Coefficient that carries the (power) variance forward one step in
    expectation: ``sum alpha_i E(|z| - gamma_i z)^delta + sum beta`` for
    APARCH, ``sum alpha_i (1 + theta_i^2) + sum beta`` for NGARCH."""
    g = np.zeros(alpha.size) if gamma is None else np.asarray(gamma, float)
    if model in ("aparch", "tgarch"):
        kap = [_gd.power_news_moment(float(gi), delta, dist, extra) for gi in g]
        return float(np.dot(alpha, kap) + beta.sum())
    if model == "ngarch":
        return float(np.sum(alpha * (1.0 + g * g)) + beta.sum())
    return float(alpha.sum() + beta.sum())


def forecast_ext(
    res: Any, horizon: int, omega: Optional[np.ndarray] = None
) -> np.ndarray:
    """Variance forecasts of the APARCH / TGARCH / NGARCH models: exact
    one step ahead; further out a future news term is replaced by its
    expectation, which is exact for NGARCH and gives the forecast of
    ``sigma^delta`` for APARCH (reported as ``E[sigma^delta]^(2 /
    delta)``, as rugarch does)."""
    eps = np.asarray(res.residuals, float)
    s2 = np.asarray(res.sigma2, float)
    alpha = np.asarray(res.alpha, float)
    beta = np.asarray(res.beta, float)
    q, p = alpha.size, beta.size
    extra = res._dist_extra()
    out = np.empty(horizon)
    om = np.full(horizon, res.omega) if omega is None else omega
    if res.model == "ngarch":
        th = np.asarray(res.theta, float)
        hist_e = list(eps)
        hist_s = list(s2)
        n = len(hist_e)
        for h in range(horizon):
            v = om[h]
            for i in range(q):
                k = n + h - 1 - i
                if k < n:
                    d = hist_e[k] - th[i] * np.sqrt(hist_s[k])
                    v += alpha[i] * d * d
                else:
                    v += alpha[i] * hist_s[k] * (1.0 + th[i] ** 2)
            for j in range(p):
                v += beta[j] * hist_s[n + h - 1 - j]
            hist_s.append(v)
            out[h] = v
        return out
    delta = float(res.delta) if res.delta is not None else 1.0
    gam = np.asarray(res.gamma, float)
    kap = np.array(
        [_gd.power_news_moment(float(g), delta, res.dist, extra) for g in gam]
    )
    sd = list(s2 ** (delta / 2.0))
    n = len(sd)
    for h in range(horizon):
        v = om[h]
        for i in range(q):
            k = n + h - 1 - i
            if k < n:
                v += alpha[i] * (abs(eps[k]) - gam[i] * eps[k]) ** delta
            else:
                v += alpha[i] * kap[i] * sd[k]
        for j in range(p):
            v += beta[j] * sd[n + h - 1 - j]
        sd.append(v)
        out[h] = v ** (2.0 / delta)
    return out


#: models whose variance has a kink at a zero shock
KINKED = ("egarch", "tgarch")


def scale_persistence(
    alpha: np.ndarray, gamma: Optional[np.ndarray], beta: np.ndarray, nu: float
) -> float:
    """Persistence of the squared scale with ``dist='t_scale'``: ``E eps^2
    = nu / (nu - 2)`` times the squared scale; infinite for ``nu <= 2``."""
    if nu <= 2.0:
        return float("inf")
    half = 0.0 if gamma is None else 0.5 * float(np.sum(gamma))
    return float((alpha.sum() + half) * nu / (nu - 2.0) + beta.sum())


def _affine(
    K: int,
    fixed_idx: Dict[int, float],
    derived: Optional[int],
    pers_idx: Sequence[int],
) -> Tuple[np.ndarray, np.ndarray, List[int]]:
    """``theta = A r + b``: free coordinates copied, fixed ones constant,
    the ``derived`` one equal to ``1 - sum`` of the others in ``pers_idx``
    (the integrated model)."""
    free = [i for i in range(K) if i not in fixed_idx and i != derived]
    A = np.zeros((K, len(free)))
    b = np.zeros(K)
    for col, i in enumerate(free):
        A[i, col] = 1.0
    for i, val in fixed_idx.items():
        b[i] = val
    if derived is not None:
        b[derived] = 1.0
        for i in pers_idx:
            if i == derived:
                continue
            if i in fixed_idx:
                b[derived] -= fixed_idx[i]
            else:
                A[derived, free.index(i)] = -1.0
    return A, b, free


def fit_extended(
    y: np.ndarray,
    *,
    p: int,
    q: int,
    mean: bool,
    presample: str,
    vce: str,
    n_ar: int,
    ma_lags: Sequence[int],
    dist: str,
    model: str,
    n_g: int,
    in_mean: Any,
    lag_list: Sequence[int],
    fixed: Optional[Dict[str, float]],
    X: Optional[np.ndarray] = None,
    x_names: Sequence[str] = (),
    constraints: str = "stationary",
    Z: Optional[np.ndarray] = None,
    z_names: Sequence[str] = (),
    z_form: str = "multiplicative",
    linear_constraints: Any = None,
    hessian: str = "auto",
) -> Dict[str, Any]:
    """Maximum likelihood on the extended path; returns the pieces
    :func:`statspai.timeseries.garch.garch` puts into a ``GARCHResult``.

    ``X`` / ``x_names``: regressors of the mean (``exog=``); ``Z`` /
    ``z_names`` / ``z_form``: those of the variance (``variance_exog=``).
    ``constraints='positive_variance'`` drops the sign and stationarity
    restrictions on the variance coefficients; the conditional variances
    must still be positive and finite at every date of the sample."""
    if (
        in_mean
        and presample == "rugarch"
        and (tuple(lag_list) != (0,) or n_ar or len(ma_lags))
    ):
        raise MethodIncompatibility(
            "garch: with presample='rugarch', in_mean= takes the current "
            "variance only (in_mean_lags=0) and no ar= or ma= terms, as "
            "rugarch's archm does.",
            recovery_hint="Use presample='stata' for lagged in-mean terms or "
            "an ARMA mean.",
        )
    exponential = z_form == "multiplicative" and model != "egarch"
    lay = Layout(
        mean, len(lag_list), n_ar, ma_lags, model, q, n_g, p, dist, x_names,
        z_names, exponential,
    )  # fmt: skip
    K = lay.K
    names = lay.names(lag_list)
    clash = sorted({nm for nm in names if names.count(nm) > 1})
    if clash:
        raise MethodIncompatibility(
            f"garch: the regressor name(s) {clash} clash with the names of "
            "the model's parameters.",
            recovery_hint="Rename the exog= columns.",
            diagnostics={"parameters": names},
        )
    free_variance = constraints == "positive_variance"
    floor = {"s2": 0.0}  # set with the starting values
    T = y.shape[0]

    # -- constraints
    fixed_idx: Dict[int, float] = {}
    for key, val in (fixed or {}).items():
        if key not in names:
            raise MethodIncompatibility(
                f"garch: fixed= names {key!r}, which is not a parameter of "
                "this model.",
                recovery_hint="Use the names of GARCHResult.param_names.",
                diagnostics={"parameters": names},
            )
        if not np.isfinite(float(val)):
            raise MethodIncompatibility(
                f"garch: fixed[{key!r}]={val!r} is not a finite number."
            )
        fixed_idx[names.index(key)] = float(val)
    if len(fixed_idx) >= K:
        raise MethodIncompatibility(
            "garch: fixed= holds every parameter; nothing is left to estimate.",
            recovery_hint="Leave at least one parameter out of fixed=.",
        )
    derived: Optional[int] = None
    pers_idx: List[int] = []
    if model == "igarch":
        pers_idx = list(range(lay.a_sl.start, lay.a_sl.stop)) + list(
            range(lay.b_sl.start, lay.b_sl.stop)
        )
        derived = lay.b_sl.stop - 1 if p else lay.a_sl.stop - 1
        if derived in fixed_idx:
            raise MethodIncompatibility(
                f"garch: model='igarch' solves {names[derived]} from "
                "sum(alpha) + sum(beta) = 1; it cannot also be fixed.",
                recovery_hint="Fix another coefficient, or use model='garch'.",
            )
        if len(pers_idx) - 1 <= sum(i in fixed_idx for i in pers_idx):
            raise MethodIncompatibility(
                "garch: with model='igarch' at least one ARCH or GARCH "
                "coefficient besides the solved one must be free."
            )
    A, b0, free = _affine(K, fixed_idx, derived, pers_idx)
    solved: List[int] = []
    labels: List[str] = []
    if linear_constraints is not None:
        C, d, labels = _gr.linear_rows(linear_constraints, names)
        A, b0, free, solved = _gr.impose(A, b0, free, C, d)
    n_z = len(lay.z_names)
    additive_z = bool(n_z) and not lay.z_exponential and model != "egarch"

    # -- feasibility of a full parameter vector
    omega_floor = 0.0 if lay.jv in fixed_idx else None

    def feasible(th: np.ndarray) -> bool:
        omega = th[lay.jv]
        a, g, bb = th[lay.a_sl], th[lay.g_sl], th[lay.b_sl]
        if lay.n_dist and not th[lay.j_dist] > (0.0 if dist == "t_scale" else 2.0):
            return False
        if dist == "skewt" and not th[lay.j_dist + 1] > 0.0:
            return False
        if model in ("aparch", "tgarch") and not (
            np.all(np.abs(g) < 1.0) and lay.delta_of(th) > 0.0
        ):
            return False
        if free_variance:
            # the variances themselves are checked by the likelihood
            return True
        if model == "egarch":
            return bool(abs(bb.sum()) < 1.0)
        if n_z:
            om_ok = True  # exp(), or the variances are checked one by one
        elif omega_floor is not None:
            om_ok = omega >= 0.0
        else:
            om_ok = omega > 0.0
        if not (om_ok and np.all(a >= 0) and np.all(bb >= 0)):
            return False
        if dist == "t_scale":
            # no variance to be stationary when nu <= 2
            return bool(np.all(a[:n_g] + g >= 0) and bb.sum() < 1.0)
        if model == "garch":
            return bool(a.sum() + bb.sum() < 1.0)
        if model == "gjr":
            return bool(
                np.all(a[:n_g] + g >= 0) and a.sum() + 0.5 * g.sum() + bb.sum() < 1.0
            )
        if model in ("aparch", "tgarch"):
            if not np.all(np.abs(g) < 1.0):
                return False
            return bool(lay.delta_of(th) > 0.0)
        return True  # igarch, ngarch

    held: dict = {"m": None, "signs": None}

    def full(r: np.ndarray) -> np.ndarray:
        out: np.ndarray = A @ np.asarray(r, float) + b0
        return out

    def terms(r: np.ndarray) -> np.ndarray:
        return filter_ext(
            full(r), y, lay, presample, in_mean, held["m"], X, Z, held["signs"]
        )[3]

    def objective(r: np.ndarray) -> float:
        th = full(r)
        if not feasible(th):
            return 1e15
        s2_f, _, _, ll_t = filter_ext(th, y, lay, presample, in_mean, held["m"], X, Z)
        if not np.all(np.isfinite(ll_t)):
            return 1e15
        if (free_variance or additive_z) and not np.min(s2_f) >= floor["s2"]:
            return 1e15
        return float(-ll_t.sum())

    def raw(r: np.ndarray) -> float:
        ll_t = terms(r)
        return float(-ll_t.sum()) if np.all(np.isfinite(ll_t)) else np.nan

    # -- starting values (least squares for the regressors of the mean)
    y_mean = float(y.mean()) if mean else 0.0
    b_x: np.ndarray = np.zeros(lay.n_x)
    eps0 = y - y_mean
    if lay.n_x:
        # n_x > 0 only when exog= was given, so X is an array here
        design = np.column_stack(([np.ones(T)] if mean else []) + [cast(np.ndarray, X)])
        coef = _lstsq(design, y, rcond=None)[0]
        y_mean = float(coef[0]) if mean else 0.0
        b_x = np.asarray(coef[int(mean) :], float)
        eps0 = y - design @ coef
    var0 = float(np.mean(eps0**2))
    sd0 = float(np.sqrt(var0))
    floor["s2"] = VARIANCE_FLOOR * var0 if free_variance or additive_z else 0.0
    rho0 = np.zeros(n_ar)
    if n_ar:
        lagged = np.column_stack(
            [np.concatenate([np.zeros(k), eps0[:-k]]) for k in range(1, n_ar + 1)]
        )
        rho0 = _lstsq(lagged, eps0, rcond=None)[0]

    def spread(total: float, n: int) -> List[float]:
        return [total / n] * n if n else []

    def start(
        a_tot: float, b_tot: float, d0: float, g0: float, neg: float = 0.0
    ) -> np.ndarray:
        a = spread(a_tot, q)
        # neg > 0: a negative first lagged-variance coefficient
        bb = list(b_tot * _gp.neg_lag_weights(p, neg)) if neg else spread(b_tot, p)
        head = ([y_mean] if mean else []) + list(b_x) + [0.0] * lay.n_psi
        head += list(rho0)
        head += [0.0] * lay.n_ma
        tail = {
            "normal": [], "t": [8.0], "skewt": [8.0, 1.0], "t_scale": [5.0],
        }[dist]  # fmt: skip
        if model == "egarch":
            omega = float(np.log(var0)) * (1.0 - sum(bb))
            mid = [0.0] * q + [2.0 * v for v in a]
        elif model == "gjr":
            mid = [0.2 * v for v in a] + [1.6 * v for v in a[:n_g]]
        elif model in ("aparch", "tgarch"):
            d = d0 if model == "aparch" else 1.0
            kap = _gd.power_news_moment(g0, d, "normal", ())
            scale_pow = var0 ** (d / 2.0)
            omega = scale_pow * max(1.0 - kap * sum(a) - sum(bb), 0.01)
            mid = list(a) + [g0] * q
        elif model == "ngarch":
            mid = list(a) + [g0] * q
            omega = var0 * max(1.0 - sum(a) * (1 + g0 * g0) - sum(bb), 0.01)
        else:
            mid = list(a)
        if model in ("garch", "gjr", "igarch"):
            omega = var0 * max(1.0 - sum(a) - sum(bb), 0.005)
        if model == "igarch":
            omega = 0.05 * var0
        delta_part = [d0] if model == "aparch" else []
        if dist == "t_scale":
            # squared scale 3/5 of the variance at nu = 5
            omega, mid = 0.6 * omega, [0.6 * v for v in mid]
        if lay.z_exponential:
            omega = float(np.log(omega))
        th = np.asarray(
            head + [omega] + mid + list(bb) + [0.0] * n_z + delta_part + tail, float
        )
        for i, val in fixed_idx.items():
            th[i] = val
        if model in ("garch", "gjr") and lay.jv not in fixed_idx and fixed_idx and (
            not n_z
        ):  # fmt: skip
            # omega from the persistence of the coefficients actually used
            # (fixed ARCH / GARCH values replace the grid's)
            pers = th[lay.a_sl].sum() + 0.5 * th[lay.g_sl].sum() + th[lay.b_sl].sum()
            th[lay.jv] = var0 * max(1.0 - pers, 0.005)
        return th

    grid = [(0.1, 0.8), (0.05, 0.9), (0.2, 0.6), (0.03, 0.96)]
    if model == "igarch":
        grid = [(0.1, 0.9), (0.05, 0.95), (0.2, 0.8), (0.02, 0.98)]
    if model in ("aparch", "tgarch", "ngarch"):
        shapes = [(d0, g0) for d0 in (2.0, 1.2) for g0 in (0.0, 0.3)]
    else:
        shapes = [(2.0, 0.0)]
    starts = [start(a, bb, d0, g0) for a, bb in grid for d0, g0 in shapes]
    if free_variance and p >= 2 and model in ("garch", "gjr"):
        starts += [start(a, bb, 2.0, 0.0, c) for a, bb in grid for c in (0.05, 0.1)]

    # -- bounds of theta and natural scales
    wide: Tuple[Optional[float], Optional[float]] = (None, None)
    bounds: List[Tuple[Optional[float], Optional[float]]] = [wide] * K
    scale = np.ones(K)
    if mean:
        scale[0] = sd0
    if lay.n_x:
        X_arr = cast(np.ndarray, X)  # n_x > 0 only when exog= was given
        spread_x = np.std(X_arr, axis=0)
        spread_x = np.where(spread_x > 0, spread_x, np.mean(np.abs(X_arr), axis=0))
        scale[lay.j_x : lay.j_psi] = sd0 / spread_x
    if lay.n_psi:
        tr = in_mean[0] if in_mean else 0
        scale[lay.j_psi : lay.j_ar] = {0: 1.0 / sd0, 1: 1.0, 2: sd0}[tr]
    unit = (0.0, 0.9999)
    if free_variance:
        # only the structural bounds stay (delta, |gamma| < 1 of the
        # power models, the distribution's parameters)
        if model != "egarch":
            scale[lay.jv] = var0
        for i in range(lay.g_sl.start, lay.g_sl.stop):
            if model in ("aparch", "tgarch"):
                bounds[i] = (-0.9999, 0.9999)
    elif model == "egarch":
        for i in range(lay.b_sl.start, lay.b_sl.stop):
            bounds[i] = (-0.9999, 0.9999)
    else:
        bounds[lay.jv] = (0.0 if omega_floor is not None else 1e-12 * var0, None)
        scale[lay.jv] = var0
        for i in range(lay.a_sl.start, lay.a_sl.stop):
            bounds[i] = unit if model != "igarch" else (0.0, 1.0)
        for i in range(lay.b_sl.start, lay.b_sl.stop):
            bounds[i] = unit if model != "igarch" else (0.0, 1.0)
        for i in range(lay.g_sl.start, lay.g_sl.stop):
            bounds[i] = {
                "gjr": (-0.9999, 1.9999),
                "aparch": (-0.9999, 0.9999),
                "tgarch": (-0.9999, 0.9999),
            }.get(model, wide)
    if n_z:
        sd_z = np.std(cast(np.ndarray, Z), axis=0)
        scale[lay.z_sl] = (var0 if additive_z else 1.0) / sd_z
        bounds[lay.jv] = wide
        scale[lay.jv] = var0 if additive_z else 1.0
    if lay.has_delta:
        bounds[lay.j_delta] = (0.01, 10.0)
    if lay.n_dist:
        bounds[lay.j_dist] = (2.01, 1e4) if dist != "t_scale" else (0.05, 1e4)
    if dist == "skewt":
        bounds[lay.j_dist + 1] = (0.05, 20.0)
    r_bounds = [bounds[i] for i in free]
    r_scale = scale[free]

    def grad_small(r: np.ndarray) -> bool:
        g = _gn.numeric_scores(terms, r, r_scale).sum(axis=0)
        return bool(np.all(np.isfinite(g)) and np.max(np.abs(g * r_scale)) < 1e-6)

    found: List[Tuple[float, np.ndarray]] = []

    def quasi_newton(r0: np.ndarray) -> Tuple[float, np.ndarray]:
        res = minimize(
            objective,
            r0,
            method="L-BFGS-B",
            bounds=r_bounds,
            options={"maxiter": 3000, "ftol": 1e-15, "gtol": 1e-9},
        )
        return float(res.fun), np.asarray(res.x, float)

    def climb(r_list: List[np.ndarray]) -> np.ndarray:
        # quasi-Newton from the most promising starts only
        vals = [(objective(r0), i) for i, r0 in enumerate(r_list)]
        n_top = 4 + 2 * int(free_variance and p >= 2)
        ranked = [r_list[i] for f0, i in sorted(vals) if f0 < 1e15][:n_top]
        if not ranked and free_variance:
            # no start keeps every variance positive: solve for omega and
            # the ARCH terms that do, the rest held
            lin = [i for i in range(lay.jv, lay.b_sl.start) if i in free_set]
            if model in ("garch", "gjr") and not in_mean:
                ranked = [
                    cand[free]
                    for cand in (
                        _gp.linear_block_fit(
                            full(r0), lin, s2_full, objective_full, var0, floor["s2"]
                        )
                        for r0 in r_list[:2]
                    )
                    if cand is not None
                ]
        best_r: Optional[np.ndarray] = None
        best_f = np.inf
        for r0 in ranked:
            f_k, r_k = quasi_newton(r0)
            found.append((f_k, r_k))
            if np.isfinite(f_k) and f_k < best_f - 1e-9:
                best_f, best_r = f_k, r_k
        if best_r is None:
            raise MethodIncompatibility(
                f"garch: no starting value of model={model!r} gives a finite "
                "likelihood.",
                recovery_hint="Check the series and the fixed= values.",
            )
        r = _gn.newton_polish(objective, raw, terms, best_r, r_scale)
        for _ in range(3):
            if grad_small(r):
                break
            # a simplex, then Newton again, when quasi-Newton stalls (on a
            # bound or a flat ridge)
            simplex = minimize(
                objective,
                r,
                method="Nelder-Mead",
                options={"maxiter": 500 * len(r), "xatol": 1e-10, "fatol": 1e-12},
            )
            if float(simplex.fun) < objective(r):
                r = np.asarray(simplex.x, float)
            r = _gn.newton_polish(objective, raw, terms, r, r_scale)
        if model == "aparch" or model in KINKED:  # no smooth step to take
            return r
        return _sd.polish(objective, raw, terms, r, r_scale)

    free_set = set(int(i) for i in free)

    def s2_full(th: np.ndarray) -> np.ndarray:
        return filter_ext(th, y, lay, presample, in_mean, held["m"], X, Z)[0]

    def objective_full(th: np.ndarray) -> float:
        return objective(np.asarray(th, float)[free])

    r_hat = climb([s[free] for s in starts])
    if (
        free_variance
        and p
        and model in ("garch", "gjr")
        and not in_mean
        and len(free) == K
        and derived is None
        and not n_z
    ):
        # a better maximum across the unit circle of the lagged-variance
        # polynomial (r is the full vector here: nothing is fixed)
        pocket = _gp.pocket_search(
            [r for _, r in found], [f for f, _ in found],
            list(range(lay.b_sl.start, lay.b_sl.stop)),
            list(range(lay.jv, lay.b_sl.start)), s2_full, objective,
            quasi_newton, var0, floor["s2"],
            lambda r: score_statistic(_gn.numeric_scores(terms, r, r_scale), r_scale),
        )  # fmt: skip
        if pocket is not None and pocket[0] < objective(r_hat) - 1e-9:
            r_hat = climb([pocket[1]])
    if in_mean and presample == "stata":
        for _ in range(50):
            held["m"] = None
            m_now = float(
                np.mean(
                    filter_ext(full(r_hat), y, lay, presample, in_mean, None, X, Z)[1]
                    ** 2
                )
            )
            held["m"] = m_now
            r_hat = climb([r_hat])
            m_next = float(
                np.mean(
                    filter_ext(full(r_hat), y, lay, presample, in_mean, m_now, X, Z)[1]
                    ** 2
                )
            )
            if abs(m_next - m_now) <= 1e-11 * abs(m_now):
                break
    theta = full(r_hat)
    s2, eps, u, ll_t = filter_ext(theta, y, lay, presample, in_mean, held["m"], X, Z)
    if hessian == "exact":
        held["signs"] = np.where(eps < 0.0, -1.0, 1.0)
    if free_variance:
        warn_if_degenerate(s2, floor["s2"])
    diagnostics: Dict[str, Any] = {"estimation_path": "extended"}
    if hessian != "exact" and model in KINKED and vce != "opg":

        def shocks(r: np.ndarray) -> np.ndarray:
            return filter_ext(
                full(r), y, lay, presample, in_mean, held["m"], X, Z
            )[1]  # fmt: skip

        kinked = _gn.shocks_at_kink(shocks, r_hat, r_scale)
        if kinked:
            diagnostics["shocks_at_kink"] = kinked
        if kinked and hessian == "auto":
            hessian = "exact"
            held["signs"] = np.where(eps < 0.0, -1.0, 1.0)
        else:
            _gn.warn_kinked(kinked, stacklevel=3)
    scores = _gn.numeric_scores(terms, r_hat, r_scale)
    numeric = model in KINKED and hessian == "numeric"
    exact = None
    if not numeric and _gc.supported(lay, presample, free_variance):
        rough = np.diag(_gn.numeric_hessian(raw, r_hat, r_scale))
        width = np.where(rough > 0, 1.0 / np.sqrt(np.abs(rough) + 1e-300), r_scale)
        exact = _gc.derivatives(
            theta, A, width, float(np.sum(ll_t)), y, lay, presample, in_mean,
            held["m"], X, Z, eps,
        )  # fmt: skip
    if exact is not None:
        scores, H = exact
    elif model == "aparch" or numeric:
        H = _gn.numeric_hessian(raw, r_hat, r_scale, richardson=True)
    else:
        if model == "gjr" or model in KINKED:
            held["signs"] = np.where(eps < 0.0, -1.0, 1.0)
        H = _sd.information(raw, r_hat, r_scale)

    se_vec = np.full(K, np.nan)
    V_theta: Optional[np.ndarray] = None
    if np.all(np.isfinite(H)) and np.all(np.isfinite(scores)):
        try:
            H_inv = np.linalg.inv(H)
            if vce == "oim":
                V = H_inv
            elif vce == "opg":
                V = np.linalg.inv(scores.T @ scores)
            else:
                V = H_inv @ (scores.T @ scores) @ H_inv
            V_theta = A @ V @ A.T
            V_theta = (V_theta + V_theta.T) / 2.0
            se_vec = np.sqrt(np.clip(np.diag(V_theta), 0.0, None))
        except np.linalg.LinAlgError:
            V_theta = None
    if V_theta is None:
        warnings.warn(
            "garch: the information matrix of the free parameters is "
            "singular or could not be evaluated; standard errors set to NaN.",
            RuntimeWarning,
            stacklevel=3,
        )
    for i in fixed_idx:
        se_vec[i] = np.nan
    interior = True
    if free_variance and not interior_maximum(scores, r_scale):
        se_vec[:] = np.nan
        V_theta = None
        interior = False

    # -- boundary warnings
    at_zero = [
        names[i]
        for i in list(range(lay.a_sl.start, lay.a_sl.stop))
        + list(range(lay.b_sl.start, lay.b_sl.stop))
        if model != "egarch"
        and not free_variance
        and i not in fixed_idx
        and i not in solved
        and theta[i] <= 1e-8
    ]
    if at_zero:
        warnings.warn(
            "garch: the estimate of "
            + ", ".join(at_zero)
            + " is at zero, the edge of the parameter space; its standard "
            "error and test are not valid there.",
            RuntimeWarning,
            stacklevel=3,
        )
    extra = lay.dist_params(theta)
    delta_hat = lay.delta_of(theta)
    gamma_hat = np.asarray(theta[lay.g_sl], float)
    beta_hat = np.asarray(theta[lay.b_sl], float)
    first = np.asarray(theta[lay.a_sl], float)
    pers = None
    if model != "egarch":
        pers = persistence_of(model, first, gamma_hat, beta_hat, delta_hat, dist, extra)
        if model == "gjr":
            pers = float(first.sum() + 0.5 * gamma_hat.sum() + beta_hat.sum())
        if dist == "t_scale":
            pers = scale_persistence(first, gamma_hat, beta_hat, extra[0])
    if labels:
        diagnostics["linear_constraints"] = {
            "constraints": labels,
            "solved": [names[i] for i in solved],
        }
    if hessian == "exact":
        diagnostics["hessian"] = "signs of the shocks held fixed"
    if fixed_idx:
        diagnostics["fixed"] = {names[i]: v for i, v in fixed_idx.items()}
    if derived is not None:
        diagnostics["constraint"] = "sum(alpha) + sum(beta) = 1; " + (
            f"{names[derived]} is solved from it"
        )
    if pers is not None:
        diagnostics["persistence"] = pers
        if model != "igarch" and pers >= 1.0 - 1e-6 and dist != "t_scale":
            warnings.warn(
                f"garch: the estimated persistence of model={model!r} is "
                f"{pers:.6f}: the variance process is not covariance "
                "stationary, and the long-run variance does not exist.",
                RuntimeWarning,
                stacklevel=3,
            )
            if free_variance:
                diagnostics["stationary"] = False
            else:
                diagnostics["stationarity_boundary"] = True
    if free_variance:
        diagnostics["constraints"] = "positive_variance"
        if p and model != "egarch":
            root = _gp.warn_if_explosive(beta_hat, stacklevel=4)
            if root is not None:
                diagnostics["explosive_root"] = root
        if not interior:
            diagnostics["interior"] = False
    return {
        "theta": theta,
        "names": names,
        "se": se_vec,
        "vcov": V_theta,
        "layout": lay,
        "s2": s2,
        "eps": eps,
        "u": u,
        "ll_t": ll_t,
        "scores": scores,
        "n_free": len(free),
        "diagnostics": diagnostics,
        "fixed": {names[i]: v for i, v in fixed_idx.items()},
        "T": T - (max(p, q) if presample == "conditional" else 0),
        "linear_constraints": labels,
    }
