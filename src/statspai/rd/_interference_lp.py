"""Local polynomial fits with a network-robust variance, for RD under interference.

The estimation half of the distance-based estimator of Dal Torrione, Arduini
and Forastiere (2024): a sharp local polynomial discontinuity in a signed
running variable (the distance to an effective-treatment boundary), with a
variance that adds the score products of every pair of units linked in a
dependency graph ``G``, a robust bias-corrected version, and the bandwidth
selector whose rate depends on the boundary codimension. Ported from the
authors' MIT-licensed R package ``rddinterf`` 0.1.0 (``estimation.R``,
``bandwidth.R``); the triangular kernel is the only one the method uses.

All functions take the estimation sample already restricted: ``X`` and
``Y`` finite, ``G`` the matching square block of the dependency graph (CSR).
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional

import numpy as np

from ..exceptions import MethodIncompatibility

_EPS = float(np.finfo(float).eps)


class _FitFailed(Exception):
    """A fit that rddinterf would report as ``NA`` (with its reason)."""


def _kernel(u: np.ndarray, h: float) -> np.ndarray:
    """rddinterf ``kernel1``: the triangular kernel divided by ``h``."""
    k = 1.0 - np.abs(u)
    k[k < 0] = 0.0
    return np.asarray(k / h)


def _inv(A: np.ndarray) -> np.ndarray:
    """``solve(A)`` with R's refusal of a numerically singular matrix."""
    if not np.all(np.isfinite(A)):
        raise _FitFailed("non-finite moment matrix")
    try:
        Ainv = np.linalg.inv(A)
    except np.linalg.LinAlgError as exc:
        raise _FitFailed("singular moment matrix") from exc
    rcond = 1.0 / (np.linalg.norm(A, 1) * np.linalg.norm(Ainv, 1))
    if not rcond >= _EPS:
        raise _FitFailed("system is computationally singular")
    return np.asarray(Ainv)


def _pow(u: np.ndarray, p: int) -> np.ndarray:
    return np.asarray(np.power(u[:, None], np.arange(p + 1, dtype=float)))


def _quad(M1: np.ndarray, G: Any, M2: np.ndarray, n: int) -> np.ndarray:
    """``crossprod(M1, G %*% M2) / n``."""
    return np.asarray(M1.T @ np.asarray(G @ M2) / n)


def _block(G: Any, rows: np.ndarray, cols: np.ndarray) -> Any:
    return G[rows][:, cols]


# --------------------------------------------------------------------------- #
#  Estimators
# --------------------------------------------------------------------------- #


def estimate_conv(h: float, X: np.ndarray, Y: np.ndarray, G: Any, p: int) -> Dict:
    """Conventional local polynomial discontinuity (rddinterf ``estimate_conv``)."""
    n = Y.size
    if n == 0:
        raise _FitFailed("no non-missing observations")
    Z = X >= 0
    Xp = _pow(X / h, p)
    XX = _pow(X, p)
    k = _kernel(X / h, h)
    om_r = Z * k
    om_l = (~Z) * k
    wr, wl = om_r > 0, om_l > 0
    N_r, N_l = int(wr.sum()), int(wl.sum())
    if N_r == 0 or N_l == 0:
        raise _FitFailed("no observations on one side of the cutoff within h")
    gi_r = _inv(Xp.T @ (Xp * om_r[:, None]) / n)
    gi_l = _inv(Xp.T @ (Xp * om_l[:, None]) / n)
    Hp = np.diag((1.0 / h) ** np.arange(p + 1, dtype=float))
    beta_p = Hp @ gi_r @ (Xp.T @ (om_r * Y)) / n
    beta_m = Hp @ gi_l @ (Xp.T @ (om_l * Y)) / n
    res_r = Y - XX @ beta_p
    res_l = Y - XX @ beta_m
    M_r = (om_r[:, None] * Xp * res_r[:, None])[wr]
    M_l = (om_l[:, None] * Xp * res_l[:, None])[wl]
    ir, il = np.flatnonzero(wr), np.flatnonzero(wl)
    psi_r = _quad(M_r, _block(G, ir, ir), M_r, n)
    psi_l = _quad(M_l, _block(G, il, il), M_l, n)
    psi_lr = _quad(M_r, _block(G, ir, il), M_l, n)
    V_r = (Hp @ gi_r @ psi_r @ gi_r @ Hp / n)[0, 0]
    V_l = (Hp @ gi_l @ psi_l @ gi_l @ Hp / n)[0, 0]
    C_rl = (Hp @ gi_r @ psi_lr @ gi_l @ Hp / n)[0, 0]
    return {
        "est": float(beta_p[0] - beta_m[0]),
        "var": float(V_r + V_l - 2.0 * C_rl),
        "N_r": N_r,
        "N_l": N_l,
        "mean_right": float(beta_p[0]),
        "mean_left": float(beta_m[0]),
    }


def estimate_bc(
    h: float,
    b: float,
    X: np.ndarray,
    Y: np.ndarray,
    G: Any,
    p: int,
    q: int,
    cross: str = "exact",
) -> Dict:
    """Robust bias-corrected discontinuity (rddinterf ``estimate_bc``).

    ``cross='exact'`` pairs the covariance of the right intercept with the
    left bias term with the left bias constant ``B_l`` (and the converse with
    ``B_r``), so that the variance is the quadratic form of the estimator's
    own linear weights. ``cross='rddinterf'`` reproduces rddinterf 0.1.0,
    which multiplies the two cross-side terms by the other side's constant.
    The two agree when no dependency link crosses the cutoff.
    """
    if q < p + 1:
        raise MethodIncompatibility(
            "q must be at least p + 1.",
            recovery_hint="Pass q larger than p (q = p + 1 is the usual choice).",
        )
    n = Y.size
    if n == 0:
        raise _FitFailed("no non-missing observations")
    Z = X >= 0
    Xp = _pow(X / h, p)
    Xq = _pow(X / b, q)
    XXq = _pow(X, q)
    kh = _kernel(X / h, h)
    kb = _kernel(X / b, b)
    om_hr, om_hl = Z * kh, (~Z) * kh
    om_br, om_bl = Z * kb, (~Z) * kb
    whr, whl, wbr, wbl = om_hr > 0, om_hl > 0, om_br > 0, om_bl > 0
    N_r, N_l = int(whr.sum()), int(whl.sum())
    if N_r == 0 or N_l == 0:
        raise _FitFailed("no observations on one side of the cutoff within h")
    ihr, ihl = np.flatnonzero(whr), np.flatnonzero(whl)
    ibr, ibl = np.flatnonzero(wbr), np.flatnonzero(wbl)
    Xp_hr, Xp_hl = Xp[whr], Xp[whl]
    Xq_br, Xq_bl = Xq[wbr], Xq[wbl]
    o_hr, o_hl, o_br, o_bl = om_hr[whr], om_hl[whl], om_br[wbr], om_bl[wbl]

    Hp = np.diag((1.0 / h) ** np.arange(p + 1, dtype=float))
    Hq = np.diag((1.0 / b) ** np.arange(q + 1, dtype=float))
    gi_hr = _inv(Xp_hr.T @ (Xp_hr * o_hr[:, None]) / n)
    gi_hl = _inv(Xp_hl.T @ (Xp_hl * o_hl[:, None]) / n)
    gi_br = _inv(Xq_br.T @ (Xq_br * o_br[:, None]) / n)
    gi_bl = _inv(Xq_bl.T @ (Xq_bl * o_bl[:, None]) / n)

    beta_p = Hp @ gi_hr @ (Xp_hr.T @ (o_hr * Y[whr])) / n
    beta_m = Hp @ gi_hl @ (Xp_hl.T @ (o_hl * Y[whl])) / n
    beta_pq = Hq @ gi_br @ (Xq_br.T @ (o_br * Y[wbr])) / n
    beta_mq = Hq @ gi_bl @ (Xq_bl.T @ (o_bl * Y[wbl])) / n

    th_r = Xp_hr.T @ (o_hr * (X[whr] / h) ** (p + 1)) / n
    th_l = Xp_hl.T @ (o_hl * (X[whl] / h) ** (p + 1)) / n
    B_r = float((gi_hr @ th_r)[0])
    B_l = float((gi_hl @ th_l)[0])

    res_r = Y - XXq @ beta_pq
    res_l = Y - XXq @ beta_mq
    M_hr = (o_hr[:, None] * Xp_hr) * res_r[whr][:, None]
    M_hl = (o_hl[:, None] * Xp_hl) * res_l[whl][:, None]
    M_br = (o_br[:, None] * Xq_br) * res_r[wbr][:, None]
    M_bl = (o_bl[:, None] * Xq_bl) * res_l[wbl][:, None]

    def sand(
        Ha: np.ndarray, ga: np.ndarray, psi: np.ndarray, gb: np.ndarray, Hb: np.ndarray
    ) -> np.ndarray:
        return np.asarray(Ha @ ga @ psi @ gb @ Hb / n)

    V_hr = sand(Hp, gi_hr, _quad(M_hr, _block(G, ihr, ihr), M_hr, n), gi_hr, Hp)
    V_hl = sand(Hp, gi_hl, _quad(M_hl, _block(G, ihl, ihl), M_hl, n), gi_hl, Hp)
    V_hlr = sand(Hp, gi_hr, _quad(M_hr, _block(G, ihr, ihl), M_hl, n), gi_hl, Hp)
    V_br = sand(Hq, gi_br, _quad(M_br, _block(G, ibr, ibr), M_br, n), gi_br, Hq)
    V_bl = sand(Hq, gi_bl, _quad(M_bl, _block(G, ibl, ibl), M_bl, n), gi_bl, Hq)
    V_blr = sand(Hq, gi_br, _quad(M_br, _block(G, ibr, ibl), M_bl, n), gi_bl, Hq)
    C_pq_r = sand(Hp, gi_hr, _quad(M_hr, _block(G, ihr, ibr), M_br, n), gi_br, Hq)
    C_pq_l = sand(Hp, gi_hl, _quad(M_hl, _block(G, ihl, ibl), M_bl, n), gi_bl, Hq)
    # Cov(right intercept, left bias term) and Cov(right bias term, left intercept)
    C_ar_cl = sand(Hp, gi_hr, _quad(M_hr, _block(G, ihr, ibl), M_bl, n), gi_bl, Hq)
    C_cr_al = sand(Hq, gi_br, _quad(M_br, _block(G, ibr, ihl), M_hl, n), gi_hl, Hp)

    j = p + 1
    hp1 = h ** (p + 1)
    h2 = h ** (2 * (p + 1))
    V_r = V_hr[0, 0] + h2 * V_br[j, j] * B_r**2 - 2 * hp1 * C_pq_r[0, j] * B_r
    V_l = V_hl[0, 0] + h2 * V_bl[j, j] * B_l**2 - 2 * hp1 * C_pq_l[0, j] * B_l
    if cross == "rddinterf":
        w_ar_cl, w_cr_al = B_r, B_l
    else:
        w_ar_cl, w_cr_al = B_l, B_r
    C = (
        V_hlr[0, 0]
        + h2 * V_blr[j, j] * B_r * B_l
        - hp1 * C_ar_cl[0, j] * w_ar_cl
        - hp1 * C_cr_al[j, 0] * w_cr_al
    )
    mean_r = float(beta_p[0] - hp1 * beta_pq[j] * B_r)
    mean_l = float(beta_m[0] - hp1 * beta_mq[j] * B_l)
    return {
        "est": mean_r - mean_l,
        "var": float(V_r + V_l - 2.0 * C),
        "N_r": N_r,
        "N_l": N_l,
        "mean_right": mean_r,
        "mean_left": mean_l,
        "B_r": B_r,
        "B_l": B_l,
    }


def bc_weights(h: float, b: float, X: np.ndarray, p: int, q: int) -> np.ndarray:
    """Linear weights ``w`` with ``tau_bc = w' Y`` (for the variance identity)."""
    n = X.size
    Z = X >= 0
    out = np.zeros(n)
    for side, sign in ((Z, 1.0), (~Z, -1.0)):
        kh = side * _kernel(X / h, h)
        kb = side * _kernel(X / b, b)
        Xp, Xq = _pow(X / h, p), _pow(X / b, q)
        gi_h = _inv(Xp.T @ (Xp * kh[:, None]) / n)
        gi_b = _inv(Xq.T @ (Xq * kb[:, None]) / n)
        B = float((gi_h @ (Xp.T @ (kh * (X / h) ** (p + 1)) / n))[0])
        a = (Xp * kh[:, None]) @ gi_h[0] / n
        c = (Xq * kb[:, None]) @ gi_b[p + 1] / n * (1.0 / b) ** (p + 1)
        out += sign * (a - h ** (p + 1) * B * c)
    return out


# --------------------------------------------------------------------------- #
#  Bandwidth selector
# --------------------------------------------------------------------------- #


def _var_bias(
    X: np.ndarray,
    Y: np.ndarray,
    h_v: float,
    h_B: float,
    G: Any,
    o: int,
    nu: int,
    o_B: int,
    ss: float,
    scale: float = 0.0,
) -> Dict[str, float]:
    """rddinterf ``get_var_bias``."""
    n = X.size
    if n == 0:
        raise _FitFailed("no observations on one side")
    max_o = max(o, o_B)
    Xpow = _pow(X, max_o)
    Xq = Xpow[:, : o + 1] / h_v ** np.arange(o + 1, dtype=float)
    XX = Xpow[:, : o + 1]
    w_v = _kernel(X / h_v, h_v)
    gi_v = _inv(Xq.T @ (Xq * w_v[:, None]) / n)
    Hq = np.diag((1.0 / h_v) ** np.arange(o + 1, dtype=float))
    gamma_v = Hq @ (gi_v @ (Xq.T @ (w_v * Y) / n))
    M_v = Xq * (w_v * (Y - XX @ gamma_v))[:, None]
    V_v = (Hq @ gi_v @ _quad(M_v, G, M_v, n) @ gi_v @ Hq / n)[nu, nu]

    XqB = Xpow[:, : o_B + 1] / h_B ** np.arange(o_B + 1, dtype=float)
    XXB = Xpow[:, : o_B + 1]
    w_b = _kernel(X / h_B, h_B)
    gi_b = _inv(XqB.T @ (XqB * w_b[:, None]) / n)
    HqB = np.diag((1.0 / h_B) ** np.arange(o_B + 1, dtype=float))
    gamma_b = HqB @ (gi_b @ (XqB.T @ (w_b * Y) / n))
    M_b = XqB * (w_b * (Y - XXB @ gamma_b))[:, None]
    V_b = (HqB @ gi_b @ _quad(M_b, G, M_b, n) @ gi_b @ HqB / n)[o + 1, o + 1]

    theta = Xq.T @ (w_v * (X / h_v) ** (o + 1)) / n
    B_v = float((gi_v @ theta)[nu])
    return {
        "V": float((2 * nu + ss) * h_v ** (2 * nu + ss) * V_v),
        "B": float(math.sqrt(2 * (o + 1 - nu)) * B_v * gamma_b[o + 1]),
        "R": float(scale * (2 * (o + 1 - nu)) * 3.0 * B_v**2 * V_b),
        "rate": 1.0 / (2 * o + ss + 2),
    }


def _capped(value: float, cap: float) -> float:
    if math.isnan(value):
        raise _FitFailed("bandwidth is not a number")
    return min(value, cap)


def select_bandwidths(
    X: np.ndarray, Y: np.ndarray, G: Any, p: int, q: int, sbar: float
) -> Optional[Dict[str, float]]:
    """rddinterf ``bws_robust`` (``masspoints = TRUE``); ``None`` on failure.

    Returns ``{'h': ..., 'b': ...}``, the same on both sides of the cutoff.
    """
    try:
        return _select(X, Y, G, p, q, sbar)
    except (_FitFailed, FloatingPointError, ZeroDivisionError, ValueError):
        return None


def _select(
    X: np.ndarray, Y: np.ndarray, G: Any, p: int, q: int, sbar: float
) -> Dict[str, float]:
    from ._cct_bandwidth import _r_sd

    if not np.isfinite(sbar):
        raise _FitFailed("codimension undefined")
    n = X.size
    Z = X >= 0
    if n < 2 or not Z.any() or Z.all():
        raise _FitFailed("need observations on both sides of the cutoff")
    iqr = float(
        np.quantile(X, 0.75, method="averaged_inverted_cdf")
        - np.quantile(X, 0.25, method="averaged_inverted_cdf")
    )
    scale_x = min(_r_sd(X), iqr / 1.349)
    M = np.unique(X).size
    vn = 2.576 * scale_x * M ** (-1.0 / (4 + sbar))
    if not (np.isfinite(vn) and vn > 0):
        raise _FitFailed("pilot bandwidth is not positive")
    r_l = abs(float(X[~Z].min()))
    r_r = abs(float(X[Z].max()))
    bw_max = max(r_l, r_r)
    il, ir = np.flatnonzero(~Z), np.flatnonzero(Z)
    Xl, Yl, Gl = X[il], Y[il], _block(G, il, il)
    Xr, Yr, Gr = X[ir], Y[ir], _block(G, ir, ir)

    with np.errstate(divide="ignore", invalid="ignore"):
        cl = _var_bias(Xl, Yl, vn, r_l, Gl, q + 1, q + 1, q + 2, sbar)
        cr = _var_bias(Xr, Yr, vn, r_r, Gr, q + 1, q + 1, q + 2, sbar)
        d_bw = _capped(
            ((cl["V"] + cr["V"]) / (cr["B"] - cl["B"]) ** 2) ** cl["rate"], bw_max
        )
        cl = _var_bias(Xl, Yl, vn, d_bw, Gl, q, p + 1, q + 1, sbar, 1.0)
        cr = _var_bias(Xr, Yr, vn, d_bw, Gr, q, p + 1, q + 1, sbar, 1.0)
        b_bw = _capped(
            ((cl["V"] + cr["V"]) / ((cr["B"] - cl["B"]) ** 2 + (cr["R"] + cl["R"])))
            ** cl["rate"],
            bw_max,
        )
        cl = _var_bias(Xl, Yl, vn, b_bw, Gl, p, 0, q, sbar, 1.0)
        cr = _var_bias(Xr, Yr, vn, b_bw, Gr, p, 0, q, sbar, 1.0)
        h_bw = _capped(
            ((cl["V"] + cr["V"]) / ((cr["B"] - cl["B"]) ** 2 + (cr["R"] + cl["R"])))
            ** cl["rate"],
            bw_max,
        )
    return {"h": float(h_bw), "b": float(b_bw)}
