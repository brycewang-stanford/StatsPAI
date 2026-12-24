"""Variance recursion of the extended GARCH family and its layout.

Split from ``_garch_ext.py``, which re-exports every name here: the
model codes, the recursion (``_ext_loop``, numba when available), the
parameter :class:`Layout` and :func:`filter_ext`.
"""

from __future__ import annotations

from typing import Any, List, Optional, Sequence, Tuple

import numpy as np

from . import _garch_dists as _gd
from ._garch_restrict import omega_path

MODEL_CODES = {
    "garch": 0,
    "igarch": 0,
    "gjr": 1,
    "egarch": 2,
    "aparch": 3,
    "tgarch": 3,
    "ngarch": 4,
}
#: models only this path fits
NEW_MODELS = ("igarch", "aparch", "tgarch", "ngarch")
#: models whose recursion may be started the rugarch way
RUGARCH_MODELS = ("garch", "igarch", "aparch", "tgarch", "ngarch")


def _ext_loop(
    w: np.ndarray,
    rho: np.ndarray,
    ma: np.ndarray,
    psi: np.ndarray,
    psi_lags: np.ndarray,
    transform: int,
    omega: np.ndarray,
    alpha: np.ndarray,
    gamma: np.ndarray,
    beta: np.ndarray,
    delta: float,
    code: int,
    m: float,
    pre_news: np.ndarray,
    r0: int,
    m_r: float,
    kappa: float,
    signs: np.ndarray,
) -> tuple:
    """Variances, innovations and disturbances, one date at a time.

    ``w = y - mu``; ``u_t = w_t - sum_k psi_k g(sigma2_{t - lag_k})`` (``g``
    by ``transform``: 0 identity, 1 square root, 2 logarithm; a variance
    before the sample is ``m``); ``eps_t = u_t - sum_k rho_k u_{t-k} -
    sum_j ma_j eps_{t-j}`` with ``ma`` the full lag polynomial (zeros at
    the lags not in the model) and pre-sample ``u``, ``eps`` zero.

    Variance codes: 0 GARCH, 1 GJR (``gamma`` on squared negative
    shocks), 2 EGARCH, 3 APARCH (``sigma^delta = omega + sum alpha_i
    (|eps| - gamma_i eps)^delta + sum beta_j sigma^delta``), 4 NGARCH
    (``sigma2 = omega + sum alpha_i (eps - gamma_i sigma)^2 + sum beta_j
    sigma2``). Before the sample: variances ``m``, squared shocks ``m``,
    threshold and EGARCH shock terms zero, APARCH news ``pre_news[i]``,
    NGARCH news ``m (1 + gamma_i^2)``. The first ``r0`` variances are
    ``m_r`` (the rugarch start; ``r0 = 0`` for Stata's). ``omega`` is the
    constant of each date (it moves with variance regressors). ``signs``
    (empty, or one per date) replaces the sign of ``eps`` in the threshold
    terms, in the EGARCH term ``|z| = sign(eps) z`` and in ``|eps|`` of the
    power models (used for ``delta = 1`` only, where the term is linear in
    ``eps``).
    """
    n = w.shape[0]
    q = alpha.shape[0]
    g = gamma.shape[0]
    p = beta.shape[0]
    k_ar = rho.shape[0]
    k_ma = ma.shape[0]
    # of the type of the parameters: _garch_complex runs it on complex ones
    s2 = np.empty_like(w)
    eps = np.empty_like(w)
    u = np.empty_like(w)
    log_m = np.log(m)
    m_pow = m ** (delta / 2.0)
    for t in range(n):
        if t < r0:
            v = m_r
        elif code == 2:
            v = omega[t]
            for i in range(q):
                k = t - 1 - i
                if k >= 0:
                    z = eps[k] / np.sqrt(s2[k])
                    size = abs(z) if signs.shape[0] == 0 else signs[k] * z
                    v += alpha[i] * z + gamma[i] * (size - kappa)
            for j in range(p):
                k = t - 1 - j
                v += beta[j] * (np.log(s2[k]) if k >= 0 else log_m)
            if v.real > 700.0:
                v = 700.0
            elif v.real < -700.0:
                v = -700.0
            v = np.exp(v)
        elif code == 3:
            vd = omega[t]
            for i in range(q):
                k = t - 1 - i
                if k >= 0:
                    size = abs(eps[k]) if signs.shape[0] == 0 else signs[k] * eps[k]
                    news = size - gamma[i] * eps[k]
                    # (a complex power of a negative number would add rounding
                    # error to the imaginary part, the derivative)
                    vd += alpha[i] * (news if delta == 1.0 else news**delta)
                else:
                    vd += alpha[i] * pre_news[i]
            for j in range(p):
                k = t - 1 - j
                vd += beta[j] * (s2[k] ** (delta / 2.0) if k >= 0 else m_pow)
            v = vd ** (2.0 / delta) if vd.real > 0.0 else np.nan * vd
        elif code == 4:
            v = omega[t]
            for i in range(q):
                k = t - 1 - i
                if k >= 0:
                    d = eps[k] - gamma[i] * np.sqrt(s2[k])
                    v += alpha[i] * d * d
                else:
                    v += alpha[i] * m * (1.0 + gamma[i] * gamma[i])
            for j in range(p):
                k = t - 1 - j
                v += beta[j] * (s2[k] if k >= 0 else m)
        else:
            v = omega[t]
            for i in range(q):
                k = t - 1 - i
                v += alpha[i] * (eps[k] * eps[k] if k >= 0 else m)
            if code == 1:
                for i in range(g):
                    k = t - 1 - i
                    if k >= 0:
                        side = eps[k].real if signs.shape[0] == 0 else signs[k]
                        if side < 0.0:
                            v += gamma[i] * eps[k] * eps[k]
            for j in range(p):
                k = t - 1 - j
                v += beta[j] * (s2[k] if k >= 0 else m)
        s2[t] = v
        prem = 0.0
        for k in range(psi.shape[0]):
            idx = t - psi_lags[k]
            val = s2[idx] if idx >= 0 else m
            if transform == 1:
                val = np.sqrt(val)
            elif transform == 2:
                val = np.log(val)
            prem += psi[k] * val
        u[t] = w[t] - prem
        e = u[t]
        for k in range(k_ar):
            if t - 1 - k >= 0:
                e -= rho[k] * u[t - 1 - k]
        for k in range(k_ma):
            if t - 1 - k >= 0:
                e -= ma[k] * eps[t - 1 - k]
        eps[t] = e
    return s2, eps, u


_COMPILED: dict = {}


def _kernel() -> Any:
    """:func:`_ext_loop` compiled by numba on first use."""
    if "ext" not in _COMPILED:
        try:
            from numba import njit  # type: ignore[import-untyped]

            _COMPILED["ext"] = njit(cache=True)(_ext_loop)
        except ImportError:  # pragma: no cover - numba is a core dependency
            _COMPILED["ext"] = _ext_loop
    return _COMPILED["ext"]


class Layout:
    """Positions of the blocks of the full parameter vector ``theta``:
    ``(mu?, b.., psi.., rho.., ma.., omega, first.., second.., beta..,
    g.., delta?, dist..)`` with ``b`` the coefficients of the regressors of
    the mean (``exog=``) and ``g`` those of the variance
    (``variance_exog=``)."""

    def __init__(
        self,
        mean: bool,
        n_psi: int,
        n_ar: int,
        ma_lags: Sequence[int],
        model: str,
        q: int,
        n_g: int,
        p: int,
        dist: str,
        x_names: Sequence[str] = (),
        z_names: Sequence[str] = (),
        z_exponential: bool = False,
    ) -> None:
        self.mean = mean
        self.x_names = tuple(str(v) for v in x_names)
        self.n_x = len(self.x_names)
        self.j_x = int(mean)
        self.n_psi = n_psi
        self.n_ar = n_ar
        self.ma_lags = tuple(int(v) for v in ma_lags)
        self.n_ma = len(self.ma_lags)
        self.model = model
        self.q, self.n_g, self.p = q, n_g, p
        self.dist = dist
        self.j_psi = self.j_x + self.n_x
        self.j_ar = self.j_psi + n_psi
        self.j_ma = self.j_ar + n_ar
        self.jv = self.j_ma + self.n_ma
        self.a_sl = slice(self.jv + 1, self.jv + 1 + q)
        self.g_sl = slice(self.jv + 1 + q, self.jv + 1 + q + n_g)
        self.b_sl = slice(self.jv + 1 + q + n_g, self.jv + 1 + q + n_g + p)
        # regressors of the variance, and whether the constant and they
        # enter as ``exp(ln_omega + z'g)``
        self.z_names = tuple(str(v) for v in z_names)
        self.z_sl = slice(self.b_sl.stop, self.b_sl.stop + len(self.z_names))
        self.z_exponential = bool(z_exponential) and bool(self.z_names)
        self.has_delta = model == "aparch"
        self.j_delta = self.z_sl.stop if self.has_delta else -1
        self.j_dist = self.z_sl.stop + int(self.has_delta)
        self.n_dist = _gd.N_DIST_PARAMS[dist]
        self.K = self.j_dist + self.n_dist

    def names(self, lag_list: Sequence[int]) -> List[str]:
        first = "theta" if self.model == "egarch" else "alpha"
        second = "theta" if self.model == "ngarch" else "gamma"
        return (
            (["mu"] if self.mean else [])
            + list(self.x_names)
            + ["archm" if lag == 0 else f"archm[L{lag}]" for lag in lag_list]
            + [f"ar[{k + 1}]" for k in range(self.n_ar)]
            + [f"ma[{lag}]" for lag in self.ma_lags]
            + ["ln_omega" if self.z_exponential else "omega"]
            + [f"{first}[{i + 1}]" for i in range(self.q)]
            + [f"{second}[{i + 1}]" for i in range(self.n_g)]
            + [f"beta[{j + 1}]" for j in range(self.p)]
            + [f"het:{v}" for v in self.z_names]
            + (["delta"] if self.has_delta else [])
            + {"normal": [], "t": ["nu"], "skewt": ["nu", "skew"], "t_scale": ["nu"]}[
                self.dist
            ]
        )

    def delta_of(self, theta: np.ndarray) -> float:
        if self.model == "aparch":
            return float(theta[self.j_delta])
        if self.model == "tgarch":
            return 1.0
        return 2.0

    def dist_params(self, theta: np.ndarray) -> Tuple[float, ...]:
        return tuple(float(v) for v in theta[self.j_dist : self.K])


def filter_ext(
    theta: np.ndarray,
    y: np.ndarray,
    lay: Layout,
    presample: str,
    in_mean: Any,
    m_fixed: Optional[float] = None,
    X: Optional[np.ndarray] = None,
    Z: Optional[np.ndarray] = None,
    signs: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Variances, innovations, disturbances and log-likelihood terms.

    ``X`` (T x ``lay.n_x``) holds the regressors of the mean; the
    disturbance starts from ``y - mu - X b``. ``Z`` (T x the number of
    ``lay.z_names``) holds those of the variance, ``signs`` the signs held
    fixed in the EGARCH term (for derivatives at a point).
    ``presample='conditional'``: the first ``max(p, q)`` likelihood terms
    are zero."""
    from scipy.signal import lfilter

    theta = np.asarray(theta, float)
    mu = float(theta[0]) if lay.mean else 0.0
    transform, mean_lags = in_mean if in_mean else (0, ())
    psi = np.ascontiguousarray(theta[lay.j_psi : lay.j_ar], dtype=float)
    rho = np.ascontiguousarray(theta[lay.j_ar : lay.j_ma], dtype=float)
    ma_full = np.zeros(max(lay.ma_lags) if lay.ma_lags else 0)
    for lag, coef in zip(lay.ma_lags, theta[lay.j_ma : lay.jv]):
        ma_full[lag - 1] = coef
    omega = omega_path(
        float(theta[lay.jv]), theta[lay.z_sl], Z, y.shape[0], lay.z_exponential
    )
    held = np.zeros(0) if signs is None else np.ascontiguousarray(signs, dtype=float)
    alpha = np.ascontiguousarray(theta[lay.a_sl], dtype=float)
    gamma = np.ascontiguousarray(theta[lay.g_sl], dtype=float)
    beta = np.ascontiguousarray(theta[lay.b_sl], dtype=float)
    delta = lay.delta_of(theta)
    extra = lay.dist_params(theta)
    code = MODEL_CODES[lay.model]
    if lay.n_x:
        w = np.ascontiguousarray(y - mu - X @ theta[lay.j_x : lay.j_psi], dtype=float)
    else:
        w = np.ascontiguousarray(y - mu, dtype=float)
    kappa = float(np.sqrt(2.0 / np.pi))
    r0 = max(lay.p, lay.q) if presample == "rugarch" else 0

    def run(m: float, pre_news: np.ndarray, m_r: float) -> tuple:
        out: tuple = _kernel()(
            w, rho, ma_full, psi, np.asarray(mean_lags, dtype=np.int64),
            int(transform), omega, alpha, gamma, beta, float(delta), code,
            float(m), pre_news, int(r0), float(m_r), kappa, held,
        )  # fmt: skip
        return out

    def news(m: float) -> np.ndarray:
        if code != 3:
            return np.zeros(lay.q)
        if not (np.isfinite(delta) and delta > 0 and np.all(np.abs(gamma) < 1)):
            return np.full(lay.q, np.nan)
        return np.array(
            [
                _gd.power_news_moment(float(gi), delta, lay.dist, extra)
                * m ** (delta / 2.0)
                for gi in gamma
            ]
        )

    if not in_mean:
        # the innovations do not depend on the variances: the pre-sample
        # value is known before the recursion
        poly_ar = np.concatenate([[1.0], -rho])
        poly_ma = np.concatenate([[1.0], ma_full])
        eps0 = lfilter(poly_ar, poly_ma, w) if (rho.size or ma_full.size) else w
        with np.errstate(over="ignore", invalid="ignore"):
            m = float(np.mean(eps0 * eps0))
            m_r = m
            if code == 3 and presample == "rugarch":
                m_r = float(np.mean(np.abs(eps0) ** delta)) ** (2.0 / delta)
        if not (np.isfinite(m) and m > 0):
            nan = np.full(w.shape[0], np.nan)
            return nan, nan, nan, nan
        s2, eps, u = run(m, news(m), m_r)
    elif presample == "rugarch":
        # rugarch starts an in-mean model from the residuals without the
        # premium: sigma^delta = mean(|y - mu|^delta)
        with np.errstate(over="ignore", invalid="ignore"):
            m = float(np.mean(np.abs(w) ** delta)) ** (2.0 / delta)
        if not (np.isfinite(m) and m > 0):
            nan = np.full(w.shape[0], np.nan)
            return nan, nan, nan, nan
        s2, eps, u = run(m, news(m), m)
    else:
        m = float(np.mean(w * w)) if m_fixed is None else float(m_fixed)
        s2 = eps = u = w
        for _ in range(200 if m_fixed is None else 1):
            if not (np.isfinite(m) and m > 0):
                break
            s2, eps, u = run(m, news(m), m)
            with np.errstate(over="ignore", invalid="ignore"):
                m_new = float(np.mean(eps * eps))
            done = abs(m_new - m) <= 1e-13 * abs(m)
            if m_fixed is None:
                m = m_new
            if done:
                break
    # an explosive trial point overflows; the caller rejects it
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        ll_t = _gd.loglik_terms(eps, s2, lay.dist, extra)
    if presample == "conditional":
        ll_t[: max(lay.p, lay.q)] = 0.0
    return s2, eps, u, ll_t
