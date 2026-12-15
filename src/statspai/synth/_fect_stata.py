"""The EM iterations of Stata's ``fect`` for :func:`statspai.fect`.

Stata's ``fect`` and the R package fit the same models and, iterated to
convergence, give the same estimate. At the loose tolerances in common use
they stop at different iterations. Read off the output of the Stata command
on two simulated panels (275 runs at 50 tolerances, all reproduced to single
precision), its iterations are:

* fill the treated and missing cells of the outcome with the current fit;
* covariates: least squares of ``Y - FE`` on the covariates over the
  *untreated* cells only (R: over all cells, with the filled outcome);
* factors or singular-value shrinkage of the completed panel, as in R;
* stop when ``||fit - fit_old||`` over the untreated cells, divided by
  ``||fit||`` over all cells, is below ``tol``.

R's rule takes the numerator over all cells and also requires the
interactive component to settle, which is stricter.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np

__all__ = ["stata_em"]


def stata_em(
    Y: np.ndarray,
    Y0: np.ndarray,
    X: Optional[np.ndarray],
    observed: np.ndarray,
    beta0: np.ndarray,
    force: int,
    mc: int,
    r: int,
    lam: float,
    tol: float,
    max_iter: int,
) -> Dict[str, Any]:
    """One fit; the same output keys as the loops of ``fect.py``."""
    from .fect import _ife

    obs = observed == 1
    fit = Y0.copy()
    beta = np.asarray(beta0, dtype=float).copy()
    covar = np.zeros_like(Y)
    if X is not None:
        if beta.shape[0] != X.shape[2]:
            beta = np.zeros(X.shape[2])
        covar = np.tensordot(X, beta, axes=([2], [0]))
        Xo = X[obs]
    FE = fit - covar
    inner: Dict[str, Any] = {}
    dif, niter = np.inf, 0
    while dif > tol and niter <= max_iter:
        if X is not None:
            beta = np.linalg.lstsq(Xo, (Y - FE)[obs], rcond=None)[0]
            covar = np.tensordot(X, beta, axes=([2], [0]))
        inner = _ife(np.where(obs, Y - covar, FE), force, mc, r, 0, lam)
        FE = inner["FE"]
        new = covar + FE
        dif = float(np.linalg.norm((new - fit)[obs]) / (np.linalg.norm(new) + 1e-10))
        fit = new
        niter += 1
    out: Dict[str, Any] = {
        "mu": inner["mu"],
        "fit": fit,
        "niter": niter,
        "e": np.where(obs, Y - fit, 0.0),
        "alpha": inner["alpha"],
        "xi": inner["xi"],
        "validF": int(np.abs(inner.get("FE_inter", np.zeros(1))).sum() >= 1e-10),
    }
    if X is not None:
        out["beta"] = beta
    if r > 0 and mc == 0:
        out.update({k: inner[k] for k in ("factor", "lambda", "VNT")})
    return out
