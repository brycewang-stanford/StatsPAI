"""Regression calibration for regressors measured with error."""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .._input_validation import check_columns
from ..core._call_record import records_call
from ..core.results import EconometricResults
from ..exceptions import DataInsufficient, IdentificationFailure, MethodIncompatibility
from ._stacked import Glm, bootstrap_covariance, build_result, stacked_covariance
from .eivreg import _design
from .simex import _plain_column


class _Calibration:
    """Best linear prediction of the true regressors from the mean of the
    replicates and the accurate covariates, in the moment estimators of
    Carroll, Ruppert, Stefanski and Crainiceanu (2006, section 4.4.2)."""

    def __init__(
        self,
        reps: np.ndarray,  # n x J x p, a replicate is complete or absent
        Z: np.ndarray,
        error_cov: Optional[np.ndarray],
        who: str,
    ) -> None:
        self.n, _, self.p = reps.shape
        self.Z, self.q = Z, Z.shape[1]
        on = np.isfinite(reps).all(axis=2)
        self.k = on.sum(axis=1).astype(float)
        filled = np.where(on[:, :, None], reps, 0.0)
        self.Wbar = filled.sum(axis=1) / self.k[:, None]
        dev = np.where(on[:, :, None], reps - self.Wbar[:, None, :], 0.0)
        self.S = np.einsum("ija,ijb->iab", dev, dev)
        self.K = float(self.k.sum())
        self.nu = self.K - float((self.k**2).sum()) / self.K
        self.low = np.tril_indices(self.p)
        self.lowz = np.tril_indices(self.q)
        self.known = error_cov
        if error_cov is None and self.K <= self.n:
            raise IdentificationFailure(
                f"sp.{who}: no row has two measurements, so the error variance "
                "is not identified.",
                recovery_hint="Give a second measurement, or error_cov=.",
            )

    def estimate(self) -> np.ndarray:
        """The parameters ``(mu_w, mu_z, S_uu, S_xx, S_xz, S_zz)``."""
        k, n = self.k[:, None], self.n
        mw = (k * self.Wbar).sum(axis=0) / self.K
        mz = self.Z.mean(axis=0)
        Suu = self.known
        if Suu is None:
            Suu = self.S.sum(axis=0) / (self.K - n)
        D, E = self.Wbar - mw, self.Z - mz
        Sxx = ((D * k).T @ D - (n - 1.0) * Suu) / self.nu
        Sxz = (D * k).T @ E / self.nu
        Szz = E.T @ E / (n - 1.0)
        parts = [mw, mz]
        if self.known is None:
            parts.append(Suu[self.low])
        return np.concatenate(parts + [Sxx[self.low], Sxz.ravel(), Szz[self.lowz]])

    def unpack(self, t: np.ndarray) -> Tuple[np.ndarray, ...]:
        p, q, at = self.p, self.q, 0

        def take(m: int) -> np.ndarray:
            nonlocal at
            at += m
            return t[at - m : at]

        def sym(v: np.ndarray, m: int, low: Any) -> np.ndarray:
            A = np.zeros((m, m), dtype=t.dtype)
            A[low] = v
            return np.asarray(A + np.tril(A, -1).T)

        mw, mz = take(p), take(q)
        half = p * (p + 1) // 2
        Suu = self.known if self.known is not None else sym(take(half), p, self.low)
        Sxx = sym(take(half), p, self.low)
        Sxz = take(p * q).reshape(p, q)
        Szz = sym(take(q * (q + 1) // 2), q, self.lowz)
        return mw, mz, Suu, Sxx, Sxz, Szz

    def equations(self, t: np.ndarray) -> np.ndarray:
        """Estimating equations of the parameters, one row per observation."""
        mw, mz, Suu, Sxx, Sxz, Szz = self.unpack(t)
        n, k = self.n, self.k[:, None]
        D, E = self.Wbar - mw, self.Z - mz
        kD = k * D
        a, b = self.low
        c, d = self.lowz
        cols = [kD, E]
        if self.known is None:
            cols.append(self.S[:, a, b] - (k - 1.0) * Suu[a, b])
        cols.append(
            kD[:, a] * D[:, b] - (n - 1.0) / n * Suu[a, b] - self.nu / n * Sxx[a, b]
        )
        cols.append(
            np.einsum("ia,ib->iab", kD, E).reshape(n, -1) - self.nu / n * Sxz.ravel()
        )
        cols.append(E[:, c] * E[:, d] - (n - 1.0) / n * Szz[c, d])
        return np.hstack(cols)

    def predict(self, t: np.ndarray) -> np.ndarray:
        """``E(X | Wbar, Z)`` under joint normality, or its best linear
        approximation."""
        mw, mz, Suu, Sxx, Sxz, Szz = self.unpack(t)
        out = np.empty((self.n, self.p), dtype=t.dtype)
        for k in np.unique(self.k):
            at = self.k == k
            V = np.vstack([np.hstack([Sxx + Suu / k, Sxz]), np.hstack([Sxz.T, Szz])])
            C = np.linalg.solve(V, np.vstack([Sxx.T, Sxz.T]))
            out[at] = mw + np.hstack([self.Wbar[at] - mw, self.Z[at] - mz]) @ C
        return out


def _error_cov(value: Any, labels: List[str], who: str) -> Optional[np.ndarray]:
    if value is None:
        return None
    p = len(labels)
    if isinstance(value, Mapping):
        lost = [v for v in labels if v not in value]
        if lost or len(value) != p:
            raise MethodIncompatibility(
                f"sp.{who}: error_cov= must give a variance for each of {labels}.",
                recovery_hint="Pass {'x': 0.09}, or a covariance matrix.",
            )
        S = np.diag([float(value[v]) for v in labels])
    else:
        S = np.asarray(value, dtype=float)
        S = S.reshape(1, 1) if S.size == 1 else S
    if S.shape != (p, p) or not np.allclose(S, S.T) or np.linalg.eigvalsh(S)[0] < 0:
        raise MethodIncompatibility(
            f"sp.{who}: error_cov= must be a {p} x {p} covariance matrix.",
            recovery_hint="Its rows follow the order of measurements=.",
        )
    return np.asarray(S)


def _stack_replicates(
    measurements: Mapping[str, Union[str, Sequence[str]]], data: pd.DataFrame, who: str
) -> Tuple[List[str], np.ndarray]:
    labels = [str(v) for v in measurements]
    lists = [[v] if isinstance(v, str) else list(v) for v in measurements.values()]
    if not labels or any(not v for v in lists):
        raise MethodIncompatibility(
            f"sp.{who}: measurements= names no measured column.",
            recovery_hint="Pass {'x': ['x_first', 'x_second']}.",
        )
    taken = [v for v in labels if v in data.columns and [v] not in lists]
    if taken:
        raise MethodIncompatibility(
            f"sp.{who}: {taken} name the true regressors but are columns of data.",
            recovery_hint="Choose a new name for the true regressor, and use it "
            "in the formula.",
        )
    if len({len(v) for v in lists}) > 1:
        raise MethodIncompatibility(
            f"sp.{who}: the regressors have different numbers of measurement "
            "columns.",
            recovery_hint="Replicates are joint: give every regressor the same "
            "number of columns, with missing values where absent.",
        )
    check_columns(
        data,
        {f"measurements[{v}]": c for v, c in zip(labels, lists)},
        function=f"sp.{who}",
    )
    R = np.stack([data[c].to_numpy(dtype=float) for c in lists], axis=2)
    gone = ~np.isfinite(R).all(axis=2)
    R[gone] = np.nan
    return labels, R


@records_call("rcal")
def rcal(
    formula: str,
    data: pd.DataFrame,
    *,
    measurements: Mapping[str, Union[str, Sequence[str]]],
    family: str = "gaussian",
    error_cov: Any = None,
    nb_alpha: float = 1.0,
    vce: str = "robust",
    cluster: Optional[str] = None,
    reps: int = 200,
    seed: Optional[int] = 0,
    alpha: float = 0.05,
) -> EconometricResults:
    """
    Regression calibration for regressors measured with error (Stata Journal
    ``rcal``).

    The true regressor ``x`` is unobserved; ``W_ij = x_i + u_ij`` are replicate
    measurements with classical error. Each ``x_i`` is replaced by its best
    linear prediction from the mean of its replicates and the accurate
    covariates, and the generalized linear model is fitted to the prediction.

    Parameters
    ----------
    formula : str
        Outcome equation in the *true* regressors, ``"y ~ x + z"``, where
        ``x`` is a label defined in ``measurements``. Error-prone regressors
        enter as plain terms.
    data : pd.DataFrame
        Rows need the outcome, the accurate covariates and at least one
        measurement.
    measurements : dict
        ``{"x": ["x_first", "x_second"]}``: the columns that measure each
        error-prone regressor. A missing replicate is allowed. Several
        error-prone regressors have the same number of columns and their
        errors may be correlated within a replicate.
    family : str, default "gaussian"
        ``"gaussian"``, ``"logit"``, ``"probit"``, ``"cloglog"``,
        ``"poisson"``, ``"nbreg"`` (NB2 quasi-likelihood with known
        ``nb_alpha``) or ``"gamma"``; the last three have a log link.
    error_cov : float, dict or array, optional
        Error variance of *one* measurement when it is known from outside the
        sample (``rcal, suuinit()``); estimated from the replicates when
        omitted.
    nb_alpha : float, default 1.0
        Overdispersion of ``family="nbreg"``, held fixed as in ``rcal,
        family(nbinomial)``.
    vce : {"robust", "bootstrap", "naive"}, default "robust"
        ``"robust"``: the sandwich of the stacked estimating equations of the
        calibration and of the GLM, which carries the estimation error of the
        calibration. ``"bootstrap"`` resamples rows. ``"naive"``, for
        comparison only, is the model-based covariance of a GLM that takes
        the prediction as data.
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
        ``model_info`` holds ``error_cov`` (per measurement),
        ``reliability`` (of the mean of the replicates of an average row),
        ``naive_params`` (the fit on that mean) and ``calibrated``, the
        predicted regressors.

    Notes
    -----
    The moment estimators are those of Carroll, Ruppert, Stefanski and
    Crainiceanu [@carroll2006measurement, section 4.4.2]. Regression
    calibration is consistent for a linear model, and for a log link with
    ``x`` normal given the covariates up to the intercept. For a logit or
    probit it is an approximation that is accurate when the error or the
    coefficient is small; :func:`statspai.cme` (maximum likelihood) and
    :func:`statspai.simex` are the alternatives.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> x, z = 0.5 * rng.normal(size=(2, 4000))
    >>> df = pd.DataFrame({"z": z, "y": rng.poisson(np.exp(x + z)),
    ...                    "w1": x + 0.4 * rng.normal(size=4000),
    ...                    "w2": x + 0.4 * rng.normal(size=4000)})
    >>> res = sp.rcal("y ~ x + z", df, measurements={"x": ["w1", "w2"]},
    ...               family="poisson")
    >>> bool(res.model_info["naive_params"]["x"] < 0.85 < res.params["x"])
    True

    References
    ----------
    [@hardin2003regression; @carroll2006measurement]
    """
    who = "rcal"
    if not isinstance(data, pd.DataFrame):
        raise MethodIncompatibility(
            f"sp.{who}: data must be a pandas DataFrame.",
            recovery_hint="Pass the data as a DataFrame.",
        )
    if vce not in ("robust", "bootstrap", "naive"):
        raise MethodIncompatibility(
            f"sp.{who}: vce must be 'robust', 'bootstrap' or 'naive'; got {vce!r}.",
            recovery_hint="'robust' accounts for the calibration step.",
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
    labels, R = _stack_replicates(measurements, data, who)
    Suu = _error_cov(error_cov, labels, who)
    if cluster is not None:
        check_columns(data, {"cluster": cluster}, function=f"sp.{who}")
    frame = data.copy()
    keep = np.isfinite(R).any(axis=(1, 2))
    if cluster is not None:
        keep &= frame[cluster].notna().to_numpy()
    frame, R = frame.loc[keep].reset_index(drop=True), R[keep]
    with np.errstate(all="ignore"):
        means = np.nanmean(R, axis=1)
    for j, v in enumerate(labels):
        frame[v] = means[:, j]
    d = _design(formula, frame, function=f"sp.{who}")
    X, y, names, rows = d["X"], d["y"], d["names"], d["rows"]
    n, k = X.shape
    if n <= k + 2:
        raise DataInsufficient(
            f"sp.{who}: {n} rows for {k} coefficients.",
            recovery_hint="Use fewer regressors.",
        )
    glm.check(y)
    cols = [_plain_column(v, names, frame, X, rows) for v in labels]
    R = R[rows]
    flat = np.ptp(X, axis=0) == 0
    accurate = [j for j in range(k) if j not in cols and not flat[j]]

    def calibrate(at: np.ndarray) -> Tuple[_Calibration, np.ndarray, np.ndarray]:
        c = _Calibration(R[at], X[at][:, accurate], Suu, who)
        t = c.estimate()
        Sxx = c.unpack(t)[3]
        if np.linalg.eigvalsh(Sxx)[0] <= 0:
            raise IdentificationFailure(
                f"sp.{who}: the error variance is as large as the variance of the "
                "measurements; nothing is left for the true regressor.",
                recovery_hint="Check error_cov=, or the replicates.",
                diagnostics={"var_x": np.diag(Sxx).tolist()},
            )
        Xc = X[at].copy()
        Xc[:, cols] = c.predict(t)
        return c, t, Xc

    cal, kappa, Xhat = calibrate(np.arange(n))
    beta = glm.fit(Xhat, y)
    groups = frame[cluster].to_numpy()[rows] if cluster is not None else None
    failed = 0
    if vce == "naive":
        V = glm.naive_cov(beta, Xhat, y)
    elif vce == "bootstrap":

        def refit(at: np.ndarray) -> np.ndarray:
            return glm.fit(calibrate(at)[2], y[at])

        V, failed = bootstrap_covariance(refit, n, groups, reps, seed, who)
    else:
        P = kappa.size

        def phi(t: np.ndarray) -> np.ndarray:
            Xt = X.astype(t.dtype)
            Xt[:, cols] = cal.predict(t[:P])
            return np.hstack([cal.equations(t[:P]), glm.score(t[P:], Xt, y)])

        V = stacked_covariance(phi, np.concatenate([kappa, beta]), groups, who)[P:, P:]
    _, _, Su, Sxx, _, _ = cal.unpack(kappa)
    kbar = cal.K / n
    info: Dict[str, Any] = {
        "model_type": f"Regression calibration ({glm.family})",
        "measurements": {str(a): b for a, b in measurements.items()},
        "error_cov": pd.DataFrame(Su, index=labels, columns=labels),
        "reliability": pd.Series(
            np.diag(Sxx) / (np.diag(Sxx) + np.diag(Su) / kbar), index=labels
        ),
        "naive_params": pd.Series(glm.fit(X, y), index=names),
        "calibrated": pd.DataFrame(
            Xhat[:, cols], index=data.index[keep][rows], columns=labels
        ),
        "robust": {
            "robust": "stacked estimating equations",
            "bootstrap": f"bootstrap ({reps} resamples)",
            "naive": "naive (ignores the calibration)",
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
        {"mean_replicates": kbar, "failed_resamples": failed},
    )
