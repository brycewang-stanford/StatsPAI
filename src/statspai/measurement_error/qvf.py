"""Generalized linear models with instruments for error-prone regressors."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np
import pandas as pd

from .._input_validation import check_columns
from ..core._call_record import records_call
from ..core._linalg import lstsq as _lstsq
from ..core._linalg import matrix_rank as _matrix_rank
from ..core.results import EconometricResults
from ..exceptions import DataInsufficient, IdentificationFailure, MethodIncompatibility
from ._stacked import Glm, bootstrap_covariance, build_result, stacked_covariance
from .eivreg import _design
from .simex import _plain_column


@records_call("qvf")
def qvf(
    formula: str,
    data: pd.DataFrame,
    *,
    endog: Union[str, Sequence[str]],
    instruments: Union[str, Sequence[str]],
    family: str = "gaussian",
    nb_alpha: float = 1.0,
    vce: str = "robust",
    cluster: Optional[str] = None,
    reps: int = 200,
    seed: Optional[int] = 0,
    alpha: float = 0.05,
) -> EconometricResults:
    """
    Generalized linear model with instrumental variables for regressors
    measured with error (Stata Journal ``qvf``).

    The error-prone regressors are replaced by their linear projection on the
    instruments and the accurate covariates, and the model is fitted by
    quasi-likelihood. An instrument is a second measurement of the same
    quantity, or any variable correlated with it and independent of both the
    measurement error and the outcome given the true regressors.

    Parameters
    ----------
    formula : str
        Outcome equation with the observed regressors, ``"y ~ w + z"``.
    data : pd.DataFrame
        Rows with a missing value in a variable used are dropped.
    endog : str or list of str
        Error-prone regressors of ``formula``; they enter as plain terms.
    instruments : str or list of str
        At least as many columns as ``endog``, not in ``formula``. The
        accurate covariates are used as instruments for themselves.
    family : str, default "gaussian"
        As in :func:`statspai.rcal`.
    nb_alpha : float, default 1.0
        Overdispersion of ``family="nbreg"``, held fixed.
    vce : {"robust", "bootstrap", "naive"}, default "robust"
        ``"robust"``: the sandwich of the stacked equations of the projection
        and of the GLM. ``"bootstrap"`` resamples rows. ``"naive"``, for
        comparison only, is the model-based covariance of a GLM that takes
        the projection as data.
    cluster : str, optional
        Cluster identifier for ``"robust"`` and ``"bootstrap"``.
    reps : int, default 200
        Bootstrap resamples.
    seed : int, optional
        Seed of the bootstrap.
    alpha : float, default 0.05
        Level of the reported intervals.

    Returns
    -------
    EconometricResults
        ``model_info`` holds ``first_stage`` (the projection coefficients)
        and ``naive_params`` (the fit that ignores the error);
        ``diagnostics`` has the partial F of the instruments.

    Notes
    -----
    For a linear model this is two-stage least squares. With a log link it is
    consistent for the slopes when the true regressor given the instruments
    is normal with constant variance; for other links it is the approximation
    of Carroll and others, good when the error is moderate. It addresses
    measurement error: for a regressor that is correlated with the structural
    error of a nonlinear model use :func:`statspai.ivpoisson` or a control
    function.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> x, z = 0.5 * rng.normal(size=(2, 4000))
    >>> df = pd.DataFrame({"z": z, "y": rng.poisson(np.exp(x + z)),
    ...                    "w1": x + 0.4 * rng.normal(size=4000),
    ...                    "w2": x + 0.4 * rng.normal(size=4000)})
    >>> res = sp.qvf("y ~ w1 + z", df, endog="w1", instruments="w2",
    ...              family="poisson")
    >>> bool(res.model_info["naive_params"]["w1"] < 0.75 < res.params["w1"])
    True

    References
    ----------
    [@hardin2003instrumental; @hardin2003variance; @carroll2006measurement]
    """
    who = "qvf"
    if not isinstance(data, pd.DataFrame):
        raise MethodIncompatibility(
            f"sp.{who}: data must be a pandas DataFrame.",
            recovery_hint="Pass the data as a DataFrame.",
        )
    if vce not in ("robust", "bootstrap", "naive"):
        raise MethodIncompatibility(
            f"sp.{who}: vce must be 'robust', 'bootstrap' or 'naive'; got {vce!r}.",
            recovery_hint="'robust' accounts for the projection step.",
        )
    if vce == "naive" and cluster is not None:
        raise MethodIncompatibility(
            f"sp.{who}: vce='naive' is the model-based covariance; it has no "
            "clustered form.",
            recovery_hint="Drop cluster=, or use vce='robust' or 'bootstrap'.",
        )
    if not 0 < alpha < 1:
        raise MethodIncompatibility(f"sp.{who}: alpha must lie in (0, 1).")
    glm = Glm(family, nb_alpha, who)
    wrong = [endog] if isinstance(endog, str) else [str(v) for v in endog]
    iv = (
        [instruments] if isinstance(instruments, str) else [str(v) for v in instruments]
    )
    check_columns(
        data,
        {"endog": wrong, "instruments": iv, "cluster": cluster},
        function=f"sp.{who}",
    )
    if not wrong or len(iv) < len(wrong):
        raise IdentificationFailure(
            f"sp.{who}: {len(iv)} instruments for {len(wrong)} error-prone "
            "regressors.",
            recovery_hint="Give at least one instrument per error-prone regressor.",
        )
    used = iv + ([cluster] if cluster is not None else [])
    keep = data[used].notna().all(axis=1).to_numpy()
    frame = data.loc[keep].reset_index(drop=True)
    d = _design(formula, frame, function=f"sp.{who}")
    X, y, names, rows = d["X"], d["y"], d["names"], d["rows"]
    n, k = X.shape
    glm.check(y)
    clash = [v for v in iv if v in names]
    if clash:
        raise MethodIncompatibility(
            f"sp.{who}: {clash} are instruments and regressors.",
            recovery_hint="Leave the accurate covariates out of instruments=; "
            "they instrument themselves.",
        )
    cols = [_plain_column(v, names, frame, X, rows) for v in wrong]
    rest = [j for j in range(k) if j not in cols]
    Z = np.column_stack([X[:, rest], frame[iv].to_numpy(dtype=float)[rows]])
    m = Z.shape[1]
    if n <= m + k:
        raise DataInsufficient(
            f"sp.{who}: {n} rows for {m + k} coefficients in the two steps.",
            recovery_hint="Use fewer regressors or instruments.",
        )
    if _matrix_rank(Z) < m:
        raise IdentificationFailure(
            f"sp.{who}: the instruments and covariates are collinear.",
            recovery_hint="Drop the redundant instrument.",
        )

    def first(at: Any) -> np.ndarray:
        return np.asarray(_lstsq(Z[at], X[at][:, cols], rcond=None)[0])

    def projected(Pi: np.ndarray, at: Any) -> np.ndarray:
        out: np.ndarray = X[at].astype(Pi.dtype)
        out[:, cols] = Z[at] @ Pi
        return out

    every = slice(None)
    Pi = first(every)
    Xhat = projected(Pi, every)
    if _matrix_rank(Xhat) < k:
        raise IdentificationFailure(
            f"sp.{who}: the projected regressors are collinear: the instruments do "
            "not move every error-prone regressor.",
            recovery_hint="Find instruments that measure each of them.",
        )
    beta = glm.fit(Xhat, y)
    groups = frame[cluster].to_numpy()[rows] if cluster is not None else None
    failed = 0
    if vce == "naive":
        V = glm.naive_cov(beta, Xhat, y)
    elif vce == "bootstrap":

        def refit(at: np.ndarray) -> np.ndarray:
            return glm.fit(projected(first(at), at), y[at])

        V, failed = bootstrap_covariance(refit, n, groups, reps, seed, who)
    else:
        P = m * len(cols)

        def phi(t: np.ndarray) -> np.ndarray:
            G = t[:P].reshape(m, len(cols))
            e = X[:, cols] - Z @ G
            first_eq = np.einsum("ij,ic->ijc", Z, e).reshape(n, -1)
            return np.hstack([first_eq, glm.score(t[P:], projected(G, every), y)])

        theta = np.concatenate([Pi.ravel(), beta])
        V = stacked_covariance(phi, theta, groups, who)[P:, P:]
    zn: List[str] = [names[j] for j in rest] + iv
    short = _lstsq(X[:, rest], X[:, cols], rcond=None)[0]
    rss1 = np.sum((X[:, cols] - Z @ Pi) ** 2, axis=0)
    rss0 = np.sum((X[:, cols] - X[:, rest] @ short) ** 2, axis=0)
    partial_f = (rss0 - rss1) / len(iv) / (rss1 / (n - m))
    info: Dict[str, Any] = {
        "model_type": f"GLM with instruments for measurement error ({glm.family})",
        "endog": wrong,
        "instruments": iv,
        "first_stage": pd.DataFrame(Pi, index=zn, columns=wrong),
        "naive_params": pd.Series(glm.fit(X, y), index=names),
        "robust": {
            "robust": "stacked estimating equations",
            "bootstrap": f"bootstrap ({reps} resamples)",
            "naive": "naive (ignores the first step)",
        }[vce],
        "cluster": cluster,
    }
    return build_result(
        beta,
        V,
        names,
        Xhat,
        y,
        d["depvar"],
        glm,
        info,
        alpha,
        {
            "first_stage_F": dict(zip(wrong, partial_f.tolist())),
            "failed_resamples": failed,
        },
    )
