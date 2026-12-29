"""Variable selection and stochastic volatility for ``sp.bvar``.

The VAR is ``Y = X B + U``. Two blocks are added to the independent-prior
Gibbs sampler of :mod:`._bvar_priors`:

* stochastic search variable selection: coefficient ``j`` is ``N(b0_j,
  s0_j^2)`` (the spike) when ``gamma_j = 0`` and ``N(b0_j, s1_j^2)`` (the
  slab) when ``gamma_j = 1``, with the semiautomatic scales ``s0 = c0 se``
  and ``s1 = c1 se``. Optionally the same mixture on the free elements of the
  Cholesky factor of the precision matrix;
* stochastic volatility: ``L u_t = e_t`` with ``L`` unit lower triangular,
  ``e_it ~ N(0, exp(h_it))`` and ``h_i`` a random walk.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd

from ..core._linalg import lstsq as _lstsq
from ..exceptions import MethodIncompatibility
from ..mcmc._core import rinvwishart, rmvnorm_prec
from ._bvar_priors import coef_variances, sigma_prior

if TYPE_CHECKING:
    from .bvar import BVARResult

# scales of the spike and the slab of the covariance elements, and the gamma
# prior of the squared diagonal of the Cholesky factor
_COV_SCALES = (0.1, 6.0)
_GAMMA = (0.01, 0.01)


def ssvs_indicators(
    rng: np.random.Generator,
    dev: np.ndarray,
    s0: np.ndarray,
    s1: np.ndarray,
    prob: np.ndarray,
) -> np.ndarray:
    """Draw ``gamma`` given the deviations of the coefficients from their
    prior means; elements with ``prob == 1`` are always in."""
    with np.errstate(divide="ignore"):
        lr = (
            np.log(prob)
            - np.log1p(-prob)
            - np.log(s1)
            + np.log(s0)
            + 0.5 * dev**2 * (1.0 / s0**2 - 1.0 / s1**2)
        )
    p = 1.0 / (1.0 + np.exp(-np.clip(lr, -700.0, 700.0)))
    out: np.ndarray = (rng.random(dev.shape) < p) | (prob >= 1.0)
    return out


def ssvs_precision(
    rng: np.random.Generator,
    SS: np.ndarray,
    n: int,
    var_eta: np.ndarray,
) -> np.ndarray:
    """Draw ``Psi`` upper triangular, ``Sigma^{-1} = Psi Psi'``.

    ``SS`` is the residual cross-product and ``var_eta[i, j]`` (``i < j``)
    the prior variance of ``psi_ij``; ``psi_jj^2`` is gamma.
    """
    K = SS.shape[0]
    a, b = _GAMMA
    Psi = np.zeros((K, K))
    for j in range(K):
        s = SS[:j, j]
        if j:
            prec = SS[:j, :j] + np.diag(1.0 / var_eta[:j, j])
            sol = np.linalg.solve(prec, s)
            rate = b + 0.5 * (SS[j, j] - s @ sol)
        else:
            rate = b + 0.5 * SS[0, 0]
        Psi[j, j] = np.sqrt(rng.gamma(a + 0.5 * n) / rate)
        if j:
            Psi[:j, j], _ = rmvnorm_prec(rng, -Psi[j, j] * s, prec)
    return Psi


def draw_coefficients(
    rng: np.random.Generator,
    X: np.ndarray,
    Y: np.ndarray,
    b0: np.ndarray,
    v: np.ndarray,
    Sinv: Optional[np.ndarray],
    L: Optional[np.ndarray],
    h: Optional[np.ndarray],
    XtX: np.ndarray,
    XtY: np.ndarray,
) -> np.ndarray:
    """``B`` given the covariances: constant (``Sinv``) or ``L, h``."""
    m, K = b0.shape
    pr = 1.0 / v.ravel(order="F")
    rhs = b0.ravel(order="F") * pr
    if Sinv is not None:
        prec = np.kron(Sinv, XtX)
        rhs = rhs + (XtY @ Sinv).ravel(order="F")
    else:
        assert L is not None and h is not None
        w = np.exp(-h)  # (T, K)
        prec = np.zeros((m * K, m * K))
        LY = Y @ L.T
        for i in range(K):
            # equation i of L u_t = e_t involves the first i + 1 equations
            Gi = (X * w[:, i : i + 1]).T @ X
            q = X.T @ (w[:, i] * LY[:, i])
            for a in range(i + 1):
                if L[i, a] == 0.0:
                    continue
                rhs[a * m : (a + 1) * m] += L[i, a] * q
                for c in range(i + 1):
                    prec[a * m : (a + 1) * m, c * m : (c + 1) * m] += (
                        L[i, a] * L[i, c] * Gi
                    )
    at = np.arange(m * K)
    prec[at, at] += pr
    beta, _ = rmvnorm_prec(rng, rhs, prec)
    return np.asarray(beta).reshape((m, K), order="F")


def volatility_prior_of(value: Any, s2: np.ndarray) -> Dict[str, Any]:
    """Hyperparameters of the random-walk log variances."""
    given = {} if value is None else dict(value)
    out = {
        "initial_mean": np.log(s2),
        "initial_var": 10.0,
        "shape": 3.0,
        "scale": 0.02,
        "covariance_var": 10.0,
    }
    unknown = [k for k in given if k not in out]
    if unknown:
        raise MethodIncompatibility(
            f"bvar: volatility_prior has no entries {unknown}.",
            recovery_hint=f"The entries are {list(out)}.",
        )
    out.update(given)
    out["initial_mean"] = np.broadcast_to(
        np.asarray(out["initial_mean"], dtype=float), s2.shape
    ).copy()
    bad = [
        k
        for k in ("initial_var", "shape", "scale", "covariance_var")
        if not (np.ndim(out[k]) == 0 and float(out[k]) > 0)
    ]
    if bad or not np.isfinite(out["initial_mean"]).all():
        raise MethodIncompatibility(
            f"bvar: volatility_prior entries {bad or ['initial_mean']} are not valid.",
            recovery_hint="initial_var, shape, scale and covariance_var must be "
            "positive numbers; initial_mean one value or one per variable.",
        )
    return out


def volatility_step(
    rng: np.random.Generator,
    E: np.ndarray,
    h: np.ndarray,
    sig2: np.ndarray,
    pri: Dict[str, Any],
    kernel: Any,
) -> Tuple[np.ndarray, float]:
    """Update ``L``, the log variances ``h`` and ``sig2`` (both in place)."""
    T, K = E.shape
    L = np.eye(K)
    rate = 0.0
    for i in range(K):
        e = E[:, i].copy()
        if i:
            w = np.exp(-h[:, i])
            G = E[:, :i]
            prec = (G * w[:, None]).T @ G
            prec[np.arange(i), np.arange(i)] += 1.0 / pri["covariance_var"]
            a, _ = rmvnorm_prec(rng, -G.T @ (w * e), prec)
            L[i, :i] = a
            e = e + G @ a
        m0, v0 = float(pri["initial_mean"][i]), float(pri["initial_var"])
        path = h[:, i].copy()
        size = int(rng.choice([8, 20, 60]))
        rate += kernel(rng, e * e, 0.0, path, 0.0, 1.0, sig2[i], m0, v0 + sig2[i], size)
        h[:, i] = path
        # the state before the sample, then the innovation variance
        pv = 1.0 / (1.0 / v0 + 1.0 / sig2[i])
        h0 = pv * (m0 / v0 + path[0] / sig2[i]) + np.sqrt(pv) * rng.standard_normal()
        ss = (path[0] - h0) ** 2 + float(np.sum(np.diff(path) ** 2))
        sig2[i] = (float(pri["scale"]) + 0.5 * ss) / rng.gamma(
            float(pri["shape"]) + 0.5 * T
        )
    return L, rate / K


def sample(
    Y: np.ndarray,
    X: np.ndarray,
    b0: np.ndarray,
    v0: np.ndarray,
    *,
    rng: np.random.Generator,
    draws: int,
    burnin: int,
    iw: Optional[Tuple[float, np.ndarray]] = None,
    ssvs: Optional[Dict[str, np.ndarray]] = None,
    cov_prob: Optional[float] = None,
    vol: Optional[Dict[str, Any]] = None,
    start: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """The Gibbs sampler.

    One of ``iw`` (inverse-Wishart ``Sigma``), ``cov_prob`` (selection in the
    Cholesky factor) and ``vol`` (stochastic volatility) sets the covariance
    block; ``ssvs`` has ``s0``, ``s1`` and ``prob`` of the coefficients.
    """
    n, K = Y.shape
    m = X.shape[1]
    XtX, XtY = X.T @ X, X.T @ Y
    v = v0.copy()
    if start is None:
        B = _lstsq(X, Y, rcond=None)[0]
        E = Y - X @ B
        Sigma = E.T @ E / n
        h = np.tile(np.log(np.diag(Sigma)), (n, 1))
        start = {"Sigma": Sigma, "h": h, "L": np.linalg.inv(_unit_chol(Sigma))}
        start["sig2"] = np.full(K, 0.01)
        start["gamma"] = np.ones((m, K), dtype=bool)
        start["cov_gamma"] = np.ones((K, K), dtype=bool)
    Sinv = np.linalg.inv(start["Sigma"])
    L, h, sig2 = start["L"].copy(), start["h"].copy(), start["sig2"].copy()
    gamma, cg = start["gamma"].copy(), start["cov_gamma"].copy()
    kernel = None
    if vol is not None:
        from ._bayes_kernels import kernels

        kernel = kernels()["logvol_blocks"]
    out_b, out_s = np.empty((draws, m, K)), np.empty((draws, K, K))
    inc, cov_inc = np.zeros((m, K)), np.zeros((K, K))
    sd1, sd2 = np.zeros((n, K)), np.zeros((n, K))
    sv2 = np.empty((draws, K))
    rates = 0.0
    up = np.triu(np.ones((K, K), dtype=bool), 1)
    Sigma = start["Sigma"]
    for it in range(burnin + draws):
        if ssvs is not None:
            v = np.where(gamma, ssvs["s1"], ssvs["s0"]) ** 2
        B = draw_coefficients(
            rng, X, Y, b0, v, None if vol else Sinv, L, h, XtX, XtY
        )  # fmt: skip
        E = Y - X @ B
        if ssvs is not None:
            gamma = ssvs_indicators(rng, B - b0, ssvs["s0"], ssvs["s1"], ssvs["prob"])
        if vol is not None:
            L, r = volatility_step(rng, E, h, sig2, vol, kernel)
            rates += r
            Li = np.linalg.inv(L)
            Sigma = (Li * np.exp(h[-1])) @ Li.T
        elif cov_prob is not None:
            s0, s1 = _COV_SCALES
            Psi = ssvs_precision(rng, E.T @ E, n, np.where(cg, s1, s0) ** 2)
            one = np.ones((K, K))
            cg = ssvs_indicators(rng, Psi, s0 * one, s1 * one, cov_prob * one)
            Sinv = Psi @ Psi.T
            Sigma = np.linalg.inv(Sinv)
        else:
            assert iw is not None
            Sigma = rinvwishart(rng, iw[0] + n, iw[1] + E.T @ E)
            Sinv = np.linalg.inv(Sigma)
        k = it - burnin
        if k >= 0:
            out_b[k], out_s[k] = B, Sigma
            inc += gamma
            cov_inc += cg & up
            if vol is not None:
                var_t = np.exp(h) @ (Li**2).T
                sd1 += np.sqrt(var_t)
                sd2 += var_t
                sv2[k] = sig2
    out: Dict[str, Any] = {"coef": out_b, "sigma": out_s}
    if ssvs is not None:
        out["inclusion"] = inc / draws
    if cov_prob is not None:
        out["cov_inclusion"] = cov_inc / draws
    if vol is not None:
        out["sd"] = sd1 / draws
        out["sd_sd"] = np.sqrt(np.clip(sd2 / draws - out["sd"] ** 2, 0.0, None))
        out["sig2"] = sv2
        out["acceptance"] = rates / (burnin + draws)
    out["state"] = {
        "Sigma": Sigma, "L": L, "h": h, "sig2": sig2, "gamma": gamma, "cov_gamma": cg,
    }  # fmt: skip
    return out


def _unit_chol(Sigma: np.ndarray) -> np.ndarray:
    c = np.linalg.cholesky(Sigma)
    out: np.ndarray = c / np.diag(c)
    return out


def fit(
    prior: str,
    Y: np.ndarray,
    X: np.ndarray,
    b0: np.ndarray,
    v_minn: np.ndarray,
    Sigma0: np.ndarray,
    *,
    coef_prior_var: Any,
    sigma_df: Optional[float],
    sigma_scale: Any,
    volatility: str,
    volatility_prior: Any,
    ssvs_scales: Any,
    ssvs_prob: float,
    ssvs_covariance: bool,
    draws: int,
    burnin: int,
    seed: Any,
    index: Any,
    var_names: list,
    lags: int,
    lambda1: float,
    lambda2: float,
) -> "BVARResult":
    """The ``BVARResult`` with selection, stochastic volatility or both."""
    from .bvar import BVARResult

    n, K = Y.shape
    m = X.shape[1]
    if int(draws) < 2 or int(burnin) < 0:
        raise MethodIncompatibility(
            "bvar (SSVS / stochastic volatility): draws must be >= 2 and burnin >= 0.",
            recovery_hint="The defaults are draws=5000 and burnin=1000.",
        )
    sv = volatility == "sv"
    if sv and (sigma_df is not None or sigma_scale is not None or ssvs_covariance):
        raise MethodIncompatibility(
            "bvar: sigma_df, sigma_scale and ssvs_covariance set the prior of a "
            "constant Sigma and do not apply to volatility='sv'.",
            recovery_hint="Use volatility_prior= instead.",
        )
    if ssvs_covariance and (sigma_df is not None or sigma_scale is not None):
        raise MethodIncompatibility(
            "bvar: ssvs_covariance=True replaces the inverse-Wishart prior, so "
            "sigma_df and sigma_scale do not apply.",
            recovery_hint="Leave sigma_df and sigma_scale out.",
        )
    sel = None
    v0 = v_minn
    if prior == "ssvs":
        if coef_prior_var is not None:
            raise MethodIncompatibility(
                "bvar: coef_prior_var does not apply to prior='ssvs'.",
                recovery_hint="Set the two standard deviations with ssvs_scales=.",
            )
        try:
            c0, c1 = (float(c) for c in ssvs_scales)
        except (TypeError, ValueError):
            c0, c1 = -1.0, -1.0
        if not 0.0 < c0 < c1 or not 0.0 < float(ssvs_prob) < 1.0:
            raise MethodIncompatibility(
                f"bvar: ssvs_scales={ssvs_scales!r}, ssvs_prob={ssvs_prob!r}; need "
                "0 < spike < slab and a probability strictly between 0 and 1.",
                recovery_hint="The usual choice is ssvs_scales=(0.1, 10).",
            )
        if n <= m:
            raise MethodIncompatibility(
                f"bvar: prior='ssvs' scales the spike and the slab by the least "
                f"squares standard errors, which need more than {m} observations "
                f"(got {n}).",
                recovery_hint="Use fewer lags, or prior='minnesota'.",
            )
        E = Y - X @ _lstsq(X, Y, rcond=None)[0]
        se = np.sqrt(
            np.outer(
                np.diag(np.linalg.inv(X.T @ X)), np.diag(E.T @ E) / (n - m)
            )  # fmt: skip
        )
        prob = np.full((m, K), float(ssvs_prob))
        prob[m - 1] = 1.0  # the constant is always in
        sel = {"s0": c0 * se, "s1": c1 * se, "prob": prob}
    elif prior == "normal-wishart":
        v0 = coef_variances(coef_prior_var, m, K, per_equation=True)
    vol = volatility_prior_of(volatility_prior, np.diag(Sigma0)) if sv else None
    iw = None
    if not sv and not ssvs_covariance:
        iw = sigma_prior(sigma_df, sigma_scale, Sigma0)
    out = sample(
        Y,
        X,
        b0,
        v0,
        rng=np.random.default_rng(seed),
        draws=int(draws),
        burnin=int(burnin),
        iw=iw,
        ssvs=sel,
        cov_prob=float(ssvs_prob) if ssvs_covariance else None,
        vol=vol,
    )
    B = out["coef"].mean(axis=0)
    res = BVARResult(
        coef=B,
        sigma=out["sigma"].mean(axis=0),
        fitted=X @ B,
        residuals=Y - X @ B,
        coef_sd=out["coef"].std(axis=0, ddof=1),
        prior=prior,
        coef_draws=out["coef"],
        sigma_draws=out["sigma"],
        var_names=var_names,
        lags=lags,
        n=n,
        lambda1=lambda1,
        lambda2=lambda2,
    )
    if sel is not None:
        res.inclusion = pd.DataFrame(
            out["inclusion"], index=res.coef_names, columns=var_names
        )
    if ssvs_covariance:
        res.covariance_inclusion = pd.DataFrame(
            np.where(np.triu(np.ones((K, K)), 1) > 0, out["cov_inclusion"], np.nan),
            index=var_names,
            columns=var_names,
        )
    if sv:
        res.volatility = pd.DataFrame(out["sd"], index=index, columns=var_names)
        res.volatility_sd = pd.DataFrame(out["sd_sd"], index=index, columns=var_names)
        res.volatility_var_draws = out["sig2"]
    res.prior_params = {  # type: ignore[attr-defined]
        "B0": b0,
        "ssvs": sel,
        "v0": None if sel is not None else v0,
        "iw": iw,
        "volatility": vol,
    }
    return res


__all__ = ["fit", "sample", "ssvs_indicators", "ssvs_precision"]
