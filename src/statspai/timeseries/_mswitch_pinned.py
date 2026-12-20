"""Standard errors of transition rows whose reference probability is zero.

Private to :mod:`statspai.timeseries.mswitch`.

On the estimation scale a row ``i`` of the transition matrix is written
against its last entry, ``q_ij = ln(p_iK / p_ij)``. When ``p_iK`` is at 0
every ``q_ij`` of the row diverges, :func:`._mswitch_core.free_mask` pins
them all, and the delta method then gives the interior probabilities of
the row a standard error of 0, although they still trade off against each
other (``p_21`` against ``p_22`` when ``p_23 = 0``).

The covariance is invariant to how the free directions are written, so
:func:`pinned_row_se` writes such a row against its *largest* entry,
``r_ij = ln(p_ij / p_im)``, holds the entries that are themselves at the
edge fixed, and recomputes the Hessian (central differences of exact
complex-step scores) in those coordinates together with every other free
parameter. Rows whose reference entry is not at the edge keep the
estimation-scale result.
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from . import _mswitch_core as core

__all__: List[str] = []


def _affected_rows(spec: core.Spec, trans: np.ndarray) -> List[int]:
    """Rows whose reference entry is pinned relative to the row's largest."""
    k = spec.k
    rows = []
    for i in range(k):
        row = np.clip(trans[i], 1e-300, None)
        m = int(np.argmax(row))
        if m == k - 1:
            continue
        if abs(np.log(row[k - 1] / row[m])) >= core._Q_EDGE:
            interior = np.abs(np.log(row / row[m])) < core._Q_EDGE
            if interior.sum() >= 2:
                rows.append(i)
    return rows


def _reparameterise(
    spec: core.Spec, theta: np.ndarray, rows: List[int]
) -> Tuple[np.ndarray, Callable[[np.ndarray], np.ndarray]]:
    """Starting point ``phi0`` and the map ``phi -> theta`` (batch, complex)."""
    k = spec.k
    nq = k * (k - 1)
    n0 = len(theta) - nq
    free = core.free_mask(spec, theta)
    in_rows = np.zeros(len(theta), dtype=bool)
    for i in rows:
        in_rows[n0 + i * (k - 1) : n0 + (i + 1) * (k - 1)] = True
    base = np.flatnonzero(free & ~in_rows)
    trans = np.clip(core.unpack(spec, theta[None, :])["P"][0].real, 1e-300, None)
    info = []
    logits: List[float] = []
    for i in rows:
        m = int(np.argmax(trans[i]))
        lr = np.log(trans[i] / trans[i, m])
        moving = [j for j in range(k) if j != m and abs(lr[j]) < core._Q_EDGE]
        fixed = [j for j in range(k) if j != m and j not in moving]
        info.append((i, m, moving, fixed))
        logits += [float(lr[j]) for j in moving]
    phi0 = np.concatenate([theta[base], np.asarray(logits, dtype=float)])

    def theta_of(phi: np.ndarray) -> np.ndarray:
        b = phi.shape[0]
        out = np.tile(theta, (b, 1)).astype(phi.dtype)
        out[:, base] = phi[:, : base.size]
        pos = base.size
        for i, m, moving, fixed in info:
            ex = np.ones((b, k), dtype=phi.dtype)
            for c, j in enumerate(moving):
                ex[:, j] = np.exp(phi[:, pos + c])
            pos += len(moving)
            live = [m] + moving
            mass = 1.0 - float(trans[i, fixed].sum())
            row = np.zeros((b, k), dtype=phi.dtype)
            row[:, live] = mass * ex[:, live] / ex[:, live].sum(axis=1, keepdims=True)
            row[:, fixed] = trans[i, fixed]
            q = -np.log(row[:, : k - 1] / row[:, k - 1 :])
            out[:, n0 + i * (k - 1) : n0 + (i + 1) * (k - 1)] = q
        return out

    return phi0, theta_of


def _scores(
    spec: core.Spec,
    data: core.Data,
    theta_of: Callable[[np.ndarray], np.ndarray],
    phi: np.ndarray,
) -> np.ndarray:
    """Per-date complex-step scores ``[B, n_phi, T]`` at each row of ``phi``."""
    phi = np.atleast_2d(phi)
    b, n_phi = phi.shape
    h = 1e-30
    pert = phi[:, None, :] + 1j * h * np.eye(n_phi)[None]
    obs = core.loglik_obs(spec, data, theta_of(pert.reshape(b * n_phi, n_phi)))
    return (obs.imag / h).reshape(b, n_phi, -1)


def pinned_row_se(
    spec: core.Spec,
    data: core.Data,
    theta: np.ndarray,
    vce: str,
    rows: Optional[List[int]] = None,
) -> Optional[Dict[int, np.ndarray]]:
    """Standard errors of the probabilities of rows with a zero reference.

    Returns ``{row: se of p_i1 .. p_iK}`` for the affected rows, ``None``
    when no row is affected, and NaN standard errors when the Hessian in
    the new coordinates is not negative definite. ``rows`` overrides the
    choice of rows (any row can be written against its largest entry; the
    tests use that to check the result against the estimation scale).
    """
    k = spec.k
    trans = core.unpack(spec, theta[None, :])["P"][0].real
    if rows is None:
        rows = _affected_rows(spec, trans)
    if not rows:
        return None
    phi0, theta_of = _reparameterise(spec, theta, rows)
    n_phi = phi0.size
    units = np.ones(n_phi)
    n_level = spec.n_mu + spec.nx + spec.k * spec.nz
    units[:n_level] = core.param_units(spec, data)[:n_level]
    step = 1e-5 * np.maximum(units, np.abs(phi0))
    pts = np.concatenate([phi0 + np.diag(step), phi0 - np.diag(step)], axis=0)
    grads = _scores(spec, data, theta_of, pts).sum(axis=2)
    hess = (grads[:n_phi] - grads[n_phi:]) / (2.0 * step[:, None])
    hess = 0.5 * (hess + hess.T)
    nan = {i: np.full(k, np.nan) for i in rows}
    if not np.isfinite(hess).all():
        return nan
    try:
        np.linalg.cholesky(-hess)
    except np.linalg.LinAlgError:
        return nan
    cov = np.linalg.inv(-hess)
    if vce == "robust":
        sc = _scores(spec, data, theta_of, phi0[None, :])[0]
        n = sc.shape[1]
        cov = cov @ (sc @ sc.T) @ cov * (n / (n - 1.0))
    h = 1e-30
    pert = phi0[None, :] + 1j * h * np.eye(n_phi)
    probs = core.unpack(spec, theta_of(pert))["P"]  # [n_phi, k, k]
    out = {}
    for i in rows:
        jac = probs[:, i, :].imag.T / h  # [k, n_phi]
        var = np.einsum("ij,jk,ik->i", jac, cov, jac)
        out[i] = np.sqrt(np.where(var >= 0.0, var, np.nan))
    return out
