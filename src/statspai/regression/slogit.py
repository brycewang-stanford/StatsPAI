"""``sp.slogit``: the stereotype logistic model."""

from __future__ import annotations

import functools
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .._aliases import accepts_aliases
from .._deferred import stats
from ..core._call_record import records_call
from ..core._joint_wald import wald_or_nan
from ..core._projection import recentre
from ..core.results import EconometricResults
from ..exceptions import DataInsufficient, MethodIncompatibility
from ._ml_engine import (
    Derivatives,
    check_enough,
    likelihood_result,
    ml_covariance,
    newton_maximise,
    warn_not_converged,
)
from ._ml_newton import mlogit_derivatives, mlogit_newton
from .multinomial import (
    _bound_category_probabilities,
    _formula_design,
    _resolve_mlogit_base,
    outcome_categories,
)

__all__ = ["slogit"]


class _Layout:
    """``theta = [b (D x k), phi (free), alpha (J - 1)]`` and its map to the
    multinomial coefficients ``B_j = -phi_j b``."""

    def __init__(self, J: int, k: int, dim: int) -> None:
        self.J, self.k, self.dim = J, k, dim
        self.m = J - 1
        self.n_phi = (self.m - dim) * dim
        self.p = dim * k + self.n_phi + self.m

    def unpack(self, t: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        D, k = self.dim, self.k
        b = t[: D * k].reshape(D, k)
        phi = np.vstack([np.eye(D), t[D * k : D * k + self.n_phi].reshape(-1, D)])
        return b, phi, t[D * k + self.n_phi :]

    def mlogit_theta(self, t: np.ndarray) -> np.ndarray:
        """Stacked ``[constant, slopes]`` of each non-base outcome."""
        b, phi, alpha = self.unpack(t)
        return np.column_stack([alpha, -phi @ b]).ravel()

    def uncentre(self, t: np.ndarray, m: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Parameters for the regressors as given, and the Jacobian, from
        those for the regressors minus ``m``: ``alpha_j`` gains ``phi_j b m``."""
        D, k = self.dim, self.k
        b, phi, _ = self.unpack(t)
        jac = np.eye(self.p)
        first = D * k + self.n_phi
        for j in range(self.m):
            jac[first + j, : D * k] = np.outer(phi[j], m).ravel()
            if j >= D:
                cols = D * k + (j - D) * D + np.arange(D)
                jac[first + j, cols] = b @ m
        out = np.asarray(t, dtype=float).copy()
        out[first:] += phi @ b @ m
        return out, jac

    def wrap(self, derivs: Derivatives) -> Derivatives:
        D, k, m = self.dim, self.k, self.m

        def inner(t: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
            b, phi, _ = self.unpack(t)
            ll, S, H = derivs(self.mlogit_theta(t))
            A = np.zeros((m * (k + 1), self.p))
            for j in range(m):
                row = j * (k + 1)
                A[row, D * k + self.n_phi + j] = 1.0
                for d in range(D):
                    A[row + 1 : row + 1 + k, d * k : (d + 1) * k] = -phi[j, d] * np.eye(
                        k
                    )
                    if j >= D:
                        A[row + 1 : row + 1 + k, D * k + (j - D) * D + d] = -b[d]
            out = A.T @ H @ A
            # the map is bilinear in (b, phi): d2 B_jv / d b_dv d phi_jd = -1
            g = S.sum(axis=0)
            for j in range(D, m):
                gj = g[j * (k + 1) + 1 : (j + 1) * (k + 1)]
                for d in range(D):
                    c = D * k + (j - D) * D + d
                    out[d * k : (d + 1) * k, c] -= gj
                    out[c, d * k : (d + 1) * k] -= gj
            return ll, S @ A, out

        return inner

    def start(self, X: np.ndarray, theta_ml: np.ndarray) -> List[np.ndarray]:
        """Reduced-rank approximations of the multinomial logit slopes."""
        D, k, m = self.dim, self.k, self.m
        full = theta_ml.reshape(m, k + 1)
        starts = []
        sd = X[:, 1:].std(axis=0)
        sd = np.where(sd > 0, sd, 1.0)
        for w in (sd, np.ones(k)):
            U, s, Vt = np.linalg.svd(full[:, 1:] * w, full_matrices=False)
            low = (U[:, :D] * s[:D]) @ Vt[:D]
            top = low[:D]
            phi = np.linalg.lstsq(top.T, low[D:].T, rcond=1e-8)[0].T
            b = -top / w
            starts.append(np.concatenate([b.ravel(), phi.ravel(), full[:, 0]]))
        return starts


def _predict(
    betas: np.ndarray,
    categories: Tuple[Any, ...],
    names: Tuple[str, ...],
    formula: Optional[str],
    fitted: pd.DataFrame,
    data: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Probability of each outcome. A function of its own: the margins engine
    reads an :func:`sp.mlogit` fit off the name of the shared one, and the
    coefficients of this model are laid out differently."""
    return _bound_category_probabilities(
        "mlogit", betas, None, categories, names, formula, fitted, data
    )


@records_call("slogit")
@accepts_aliases(covariates="x", robust="vce")
def slogit(
    formula: Optional[str] = None,
    data: Optional[pd.DataFrame] = None,
    y: Optional[str] = None,
    x: Optional[List[str]] = None,
    dimension: int = 1,
    base: Any = None,
    base_value: Any = None,
    vce: Optional[str] = None,
    cluster: Optional[str] = None,
    maxiter: int = 200,
    tol: float = 1e-8,
    alpha: float = 0.05,
) -> EconometricResults:
    """
    Stereotype logistic regression (Anderson's model; Stata ``slogit``).

    A multinomial logit whose slopes are restricted to a low-dimensional
    form, between :func:`sp.ologit` (one slope per regressor) and
    :func:`sp.mlogit` (one per regressor and outcome). With ``D`` dimensions

    ``Pr(y = j) ~ exp(theta_j - sum_d phi_jd x'b_d)``

    with ``theta`` and ``phi`` zero for the base outcome. The scale
    parameters ``phi`` measure how far apart the outcomes are: two outcomes
    with the same ``phi`` are indistinguishable by the regressors.

    Parameters
    ----------
    formula : str, optional
        ``"y ~ x1 + x2"``; or give ``y`` and ``x``.
    data : pd.DataFrame
    y : str, optional
        Outcome with three categories or more; the order is not used.
    x : list of str, optional
        Regressors.
    dimension : int, default 1
        Number of dimensions ``D``, at most ``min(J - 1, k)`` for ``J``
        outcomes and ``k`` regressors. At the maximum the model is the
        multinomial logit.
    base : int or "most_frequent", optional
        Base outcome as a **position** among the sorted categories. Default:
        the last one, as Stata.
    base_value : scalar, optional
        Base outcome by its value (Stata ``baseoutcome()``).
    vce : {None, 'nonrobust', 'robust', 'cluster'}, optional
    cluster : str, optional
    maxiter : int, default 200
    tol : float, default 1e-8
    alpha : float, default 0.05

    Returns
    -------
    EconometricResults
        ``params``: the slopes (``x1``, or ``dim1:x1`` with more than one
        dimension), then ``/phi<d>_<j>`` and ``/theta<j>`` with ``j`` the
        position (from 1) of the outcome among the categories, as Stata
        labels them. ``model_info["phi"]`` and ``["theta"]`` hold the full
        matrices with the values fixed for identification.

    Notes
    -----
    Identification uses Stata's corner constraints: in dimension ``d`` the
    ``d``-th non-base outcome has ``phi = 1`` and the first ``D`` non-base
    outcomes have ``phi = 0`` in the other dimensions. Those fixed values are
    not in ``params``.

    The likelihood is not concave. The search starts from reduced-rank
    approximations of the multinomial logit estimates and keeps the best
    maximum. The header test is the Wald test that every slope is zero
    (``model_info["wald_chi2"]``), as in Stata; the likelihood-ratio
    statistic against the constants-only model has no chi-squared null
    distribution here, because ``phi`` is not identified under that null.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> n = 800
    >>> d = pd.DataFrame({"x": rng.normal(size=n), "w": rng.normal(size=n)})
    >>> index = 1.0 * d.x - 0.5 * d.w
    >>> u = np.outer(index, [1.0, 0.6, 0.0]) * -1 + rng.gumbel(size=(n, 3))
    >>> d["y"] = u.argmax(axis=1) + 1
    >>> fit = sp.slogit("y ~ x + w", data=d)
    >>> list(fit.params.index)
    ['x', 'w', '/phi1_2', '/theta1', '/theta2']
    >>> bool(abs(fit.params["/phi1_2"] - 0.6) < 0.3)
    True

    References
    ----------
    [@anderson1984regression]
    """
    from ..core._vcov_spec import parse_se_request

    req = parse_se_request(
        vce, cluster, function="slogit", supported=("nonrobust", "robust", "cluster")
    )
    kind, cluster = req.kind, req.cluster
    Y_raw, X, df, names, y_name = _formula_design(
        formula,
        data,
        y,
        x,
        add_constant=True,
        extra_cols=[cluster] if cluster else [],
    )
    if names[0] != "_cons":  # pragma: no cover - _formula_design puts it first
        raise MethodIncompatibility("slogit: the model needs a constant.")
    slopes = list(names[1:])
    n, k = len(X), len(slopes)
    if not k:
        raise MethodIncompatibility(
            "slogit: the model has no regressor.", recovery_hint="Add one."
        )
    categories = outcome_categories(
        df[y_name] if y_name in df.columns else pd.Series(Y_raw)
    )
    J = len(categories)
    if J < 3:
        raise DataInsufficient(
            f"slogit: the outcome takes {J} value(s); the stereotype model "
            "needs at least three outcomes.",
            recovery_hint="With two outcomes use sp.logit.",
            diagnostics={"n_categories": J},
        )
    if base is None and base_value is None:
        base_pos = J - 1
    else:
        base_pos = _resolve_mlogit_base(
            0 if base is None else base, base_value, categories, Y_raw
        )
    top = min(J - 1, k)
    if isinstance(dimension, bool) or int(dimension) != dimension:
        raise MethodIncompatibility(
            f"slogit: dimension={dimension!r} is not a whole number.",
            recovery_hint=f"Use an integer from 1 to {top}.",
        )
    dim = int(dimension)
    if not 1 <= dim <= top:
        raise MethodIncompatibility(
            f"slogit: dimension={dim} is out of range.",
            recovery_hint=f"With {J} outcomes and {k} regressors it goes from "
            f"1 to {top}.",
        )
    y_idx = pd.Index(categories).get_indexer(np.asarray(Y_raw))
    layout = _Layout(J, k, dim)
    check_enough(n, layout.p, "slogit")
    Xc, shift = recentre(X, far=10.0)
    _, derivs = mlogit_derivatives(Xc, y_idx, J, base_pos)
    ml = mlogit_newton(Xc, y_idx, J, base_pos, maxiter=200)
    model = layout.wrap(derivs)
    fits = [
        newton_maximise(model, s, maxiter=maxiter, tol=tol, who="slogit")
        for s in layout.start(Xc, ml[0])
    ]
    fit = max(fits, key=lambda f: (f.converged, f.ll))
    if not fit.converged:
        warn_not_converged("slogit", fit.n_iter)
    clusters = df[cluster].to_numpy() if cluster else None
    V = ml_covariance(fit, kind, clusters, "slogit")
    if shift is not None:
        theta, back = layout.uncentre(fit.theta, -shift[0, 1:])
        fit = fit._replace(theta=theta)
        V = back @ V @ back.T

    non_base = [j for j in range(J) if j != base_pos]
    prefix = [""] if dim == 1 else [f"dim{d + 1}:" for d in range(dim)]
    labels = [f"{p}{v}" for p in prefix for v in slopes]
    labels += [f"/phi{d + 1}_{j + 1}" for j in non_base[dim:] for d in range(dim)]
    labels += [f"/theta{j + 1}" for j in non_base]
    b, phi, theta = layout.unpack(fit.theta)
    phi_all = np.zeros((J, dim))
    phi_all[non_base] = phi
    theta_all = np.zeros(J)
    theta_all[non_base] = theta
    betas = np.zeros((J, k + 1))
    betas[non_base] = layout.mlogit_theta(fit.theta).reshape(J - 1, k + 1)
    P = _probabilities(X, betas)
    counts = np.bincount(y_idx, minlength=J).astype(float)
    q = dim * k
    wald = wald_or_nan(b.ravel(), V[:q, :q])  # blank in Stata's header too
    info: Dict[str, Any] = {
        "model_type": "Stereotype Logistic",
        "method": f"MLE ({dim} dimension{'s' if dim > 1 else ''})",
        "dimension": dim,
        "base_category": categories[base_pos],
        "base_position": int(base_pos),
        "n_categories": J,
        "categories": list(categories),
        "phi": pd.DataFrame(
            phi_all,
            index=[str(c) for c in categories],
            columns=[f"dim{d + 1}" for d in range(dim)],
        ),
        "theta": pd.Series(theta_all, index=[str(c) for c in categories]),
        "wald_chi2": wald,
        "wald_df": q,
        "wald_pvalue": float(stats.chi2.sf(wald, q)),
        "ll_mlogit": float(ml[1]),
        "converged": fit.converged,
        "n_iter": fit.n_iter,
        "iterations": fit.n_iter,
        "robust": kind if cluster is None else f"cluster({cluster})",
    }
    result = likelihood_result(
        names=labels,
        theta=fit.theta,
        vcov=V,
        model_info=info,
        data_info={
            "dependent_var": y_name,
            "n_obs": n,
            "nobs": n,
            "df_resid": n - layout.p,
            "y": y_idx,
            "llobs": np.log(np.maximum(P[np.arange(n), y_idx], 1e-300)),
            "sample_index": df.index,
        },
        ll=fit.ll,
        ll_null=float(np.sum(counts * np.log(counts / n))),
        df_lr=0,
        n_params=layout.p,
        n_bic=n,
        alpha=alpha,
        extra_diagnostics={"Wald chi2": wald, "n_obs": n},
    )
    fitted = pd.DataFrame(P, columns=list(categories), index=df.index)
    setattr(result, "predicted_probs", fitted)
    setattr(
        result,
        "predict",
        functools.partial(
            _predict,
            betas,
            tuple(categories),
            tuple(str(v) for v in names),
            formula,
            fitted,
        ),
    )
    mean_b = P @ betas[:, 1:]
    setattr(
        result,
        "marginal_effects",
        {
            c: dict(
                zip(
                    slopes,
                    (P[:, [j]] * (betas[j, 1:] - mean_b)).mean(axis=0).tolist(),
                )
            )
            for j, c in enumerate(categories)
        },
    )
    return result


def _probabilities(X: np.ndarray, betas: np.ndarray) -> np.ndarray:
    eta = X @ betas.T
    eta = eta - eta.max(axis=1, keepdims=True)
    e = np.exp(eta)
    return np.asarray(e / e.sum(axis=1, keepdims=True))
