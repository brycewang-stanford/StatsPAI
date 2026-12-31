"""Spatial autoregressive *errors* with unequal variances: SAR, CAR and SMA.

``y = X b + u`` with ``Var(u) = sigma^2 P(lambda)^-1`` and ``T =
diag(weights)``:

* SAR: ``u = lambda W u + e``,  ``P = (I - lambda W)' T (I - lambda W)``;
* CAR: ``E[u_i | u_-i] = lambda sum_j c_ij u_j``,  ``P = T (I - lambda C)``;
* SMA: ``u = e + lambda W e``,  ``P^-1 = (I + lambda W) T^-1 (I + lambda W)'``.

The weights are inverse variances up to a constant, ``Var(e_i) = sigma^2 /
w_i``, as in a weighted least-squares fit, e.g. the population behind a rate.
"""

from __future__ import annotations

from typing import Any, Literal, Optional, Tuple, Union

import numpy as np
import pandas as pd
from scipy import optimize

from ..._deferred import stats as sp_stats
from ...core._call_record import records_call
from ...core._linalg import matrix_rank as _matrix_rank
from ...core.results import EconometricResults
from ...exceptions import DataInsufficient, MethodIncompatibility, NumericalInstability
from ..esda._base import finite_vector
from .ml import ArrayOrW, _attach_vcov, _coerce_W, _make_results, _parse_formula

__all__ = ["spautolm"]

_FAMILIES = ("SAR", "CAR", "SMA")


def _case_weights(weights: Any, data: pd.DataFrame, n: int) -> np.ndarray:
    if weights is None:
        return np.ones(n)
    if isinstance(weights, str):
        if weights not in data.columns:
            from ...exceptions import ColumnNotFound

            raise ColumnNotFound.from_missing(
                [weights], list(data.columns), context="spautolm weights"
            )
        weights = data[weights]
    t = finite_vector(weights, "weights", "spautolm", n=n)
    if np.any(t <= 0):
        raise MethodIncompatibility(
            "spautolm: weights must be positive (the error variance of unit i is "
            "sigma^2 / weights_i).",
            recovery_hint="Drop units with zero weight from the data and from W.",
        )
    return t


def _car_neighbours(Wd: np.ndarray, t: np.ndarray) -> Tuple[np.ndarray, str]:
    """The matrix ``C`` of the conditional means, with ``T C`` symmetric."""
    scale = float(np.abs(Wd).max())
    TW = t[:, None] * Wd
    if np.allclose(TW, TW.T, rtol=1e-10, atol=1e-10 * scale * float(t.max())):
        return Wd, "as given"
    if np.allclose(Wd, Wd.T, rtol=1e-10, atol=1e-10 * scale):
        root = np.sqrt(t)
        return Wd * root[None, :] / root[:, None], "w_ij * sqrt(weights_j / weights_i)"
    raise MethodIncompatibility(
        "spautolm(family='CAR'): the conditional model needs weights_i * w_ij = "
        "weights_j * w_ji, otherwise its covariance matrix is not symmetric; W "
        "is not symmetric either.",
        recovery_hint="Use binary (symmetric) weights, or a row-standardised W "
        "together with weights= equal to the row sums of the binary matrix.",
    )


class _Model:
    """Profile likelihood of one family in ``lambda``."""

    def __init__(
        self, y: np.ndarray, X: np.ndarray, Wd: np.ndarray, t: np.ndarray, family: str
    ) -> None:
        self.y, self.X, self.Wd, self.t, self.family = y, X, Wd, t, family
        self.n, self.k = X.shape
        self.omega = np.linalg.eigvals(Wd)
        real = np.real(self.omega)
        tiny = 1e-12 * max(float(np.abs(real).max()), 1e-300)
        if not (np.any(real < -tiny) and np.any(real > tiny)):
            raise MethodIncompatibility(
                "spautolm: W needs both positive and negative eigenvalues for the "
                "admissible interval of lambda to be bounded.",
                recovery_hint="Check that W has a zero diagonal and links units "
                "to each other.",
            )
        lo, hi = 1.0 / float(real.min()), 1.0 / float(real.max())
        self.bounds = (-hi, -lo) if family == "SMA" else (lo, hi)

    def precision(self, lam: float) -> np.ndarray:
        A = np.eye(self.n) - lam * self.Wd
        if self.family == "SAR":
            return np.asarray(A.T @ (self.t[:, None] * A))
        if self.family == "CAR":
            P = self.t[:, None] * A
            return np.asarray(0.5 * (P + P.T))
        B = np.linalg.solve(np.eye(self.n) + lam * self.Wd, np.eye(self.n))
        return np.asarray(B.T @ (self.t[:, None] * B))

    def logdet(self, lam: float) -> float:
        """``log|P| / 2`` without the constant ``sum(log t) / 2``."""
        sign = 1.0 if self.family == "SMA" else -1.0
        val = float(np.sum(np.log(np.abs(1.0 + sign * lam * self.omega))))
        return {"SAR": val, "CAR": 0.5 * val, "SMA": -val}[self.family]

    def profile(self, lam: float) -> Tuple[float, np.ndarray, float, np.ndarray]:
        P = self.precision(lam)
        XP = self.X.T @ P
        XPX = XP @ self.X
        beta = np.linalg.solve(XPX, XP @ self.y)
        e = self.y - self.X @ beta
        s2 = float(e @ P @ e) / self.n
        if not s2 > 0:
            return -np.inf, beta, s2, XPX
        n = self.n
        ll = (
            -0.5 * n * (np.log(2.0 * np.pi) + np.log(s2) + 1.0)
            + self.logdet(lam)
            + 0.5 * float(np.sum(np.log(self.t)))
        )
        return float(ll), beta, s2, XPX

    def maximise(self) -> float:
        lo, hi = self.bounds
        span = hi - lo

        def neg(lam: float) -> float:
            val = self.profile(lam)[0]
            return 1e20 if not np.isfinite(val) else -val

        grid = lo + span * np.linspace(0.002, 0.998, 41)
        vals = np.array([neg(g) for g in grid])
        j = int(np.argmin(vals))
        a = grid[j - 1] if j > 0 else lo + 1e-9 * span
        b = grid[j + 1] if j < grid.size - 1 else hi - 1e-9 * span
        opt = optimize.minimize_scalar(
            neg, bounds=(a, b), method="bounded", options={"xatol": 1e-11 * span}
        )
        x = float(opt.x)
        # a value search stops about sqrt(eps) short of the maximum: take the
        # root of the analytic score around it
        for width in (1e-4, 1e-2):
            left, right = max(x - width * span, a), min(x + width * span, b)
            if self.score(left) > 0.0 > self.score(right):
                return float(
                    optimize.brentq(self.score, left, right, xtol=1e-15, rtol=1e-14)
                )
        return x

    def score(self, lam: float) -> float:
        """Derivative of the profile log-likelihood. By the envelope theorem
        only the direct effect of ``lambda`` on ``log|P|`` and ``P`` counts."""
        _, beta, s2, _ = self.profile(lam)
        e = self.y - self.X @ beta
        if self.family == "SMA":
            B = np.linalg.solve(np.eye(self.n) + lam * self.Wd, np.eye(self.n))
            a = B @ e
            quad = -2.0 * float((B @ (self.Wd @ a)) @ (self.t * a))
            jac = -float(np.sum(np.real(self.omega / (1.0 + lam * self.omega))))
        else:
            We = self.Wd @ e
            jac = -float(np.sum(np.real(self.omega / (1.0 - lam * self.omega))))
            if self.family == "SAR":
                quad = -2.0 * float((self.t * We) @ (e - lam * We))
            else:
                quad = -float((self.t * e) @ We)
                jac *= 0.5
        return jac - 0.5 * quad / s2

    def _precision_slopes(self, lam: float) -> Tuple[np.ndarray, np.ndarray]:
        """First and second derivative of the precision matrix in ``lambda``."""
        TW = self.t[:, None] * self.Wd
        if self.family == "SAR":
            WTW = self.Wd.T @ TW
            return np.asarray(2.0 * lam * WTW - TW - TW.T), np.asarray(2.0 * WTW)
        if self.family == "CAR":
            return np.asarray(-0.5 * (TW + TW.T)), np.zeros_like(TW)
        B = np.linalg.solve(np.eye(self.n) + lam * self.Wd, np.eye(self.n))
        BW = B @ self.Wd
        B1 = -BW @ B
        B2 = -2.0 * BW @ B1
        TB, TB1, TB2 = (self.t[:, None] * m for m in (B, B1, B2))
        cross, bend = B.T @ TB1, B.T @ TB2
        return (
            np.asarray(cross + cross.T),
            np.asarray(bend + bend.T + 2.0 * B1.T @ TB1),
        )

    def observed_vcov(self, lam: float) -> np.ndarray:
        """Inverse of minus the Hessian of the full log-likelihood in
        ``(b, lambda, sigma^2)`` at the maximum."""
        _, beta, s2, XPX = self.profile(lam)
        e = self.y - self.X @ beta
        P1, P2 = self._precision_slopes(lam)
        k, n = self.k, self.n
        ratio = self.omega / (
            1.0 + (1.0 if self.family == "SMA" else -1.0) * lam * self.omega
        )
        bend = -float(np.sum(np.real(ratio**2)))
        bend *= {"SAR": 1.0, "CAR": 0.5, "SMA": -1.0}[self.family]
        info = np.zeros((k + 2, k + 2))
        info[:k, :k] = XPX / s2
        info[:k, k] = info[k, :k] = -(self.X.T @ (P1 @ e)) / s2
        info[k, k] = 0.5 * float(e @ P2 @ e) / s2 - bend
        info[k, k + 1] = info[k + 1, k] = -0.5 * float(e @ P1 @ e) / s2**2
        info[k + 1, k + 1] = 0.5 * n / s2**2
        # order one on the diagonal, whatever the units
        d = np.sqrt(np.abs(np.diag(info)))
        return np.asarray(np.linalg.inv(info / np.outer(d, d)) / np.outer(d, d))

    def curvature(self, lam: float) -> float:
        """Second derivative: five-point difference of the analytic score."""
        lo, hi = self.bounds
        h = 1e-2 * min(lam - lo, hi - lam)
        f = [self.score(lam + j * h) for j in (-2, -1, 1, 2)]
        return float((f[0] - 8 * f[1] + 8 * f[2] - f[3]) / (12 * h))


@records_call("spautolm")
def spautolm(
    W: ArrayOrW,
    data: pd.DataFrame,
    formula: str,
    family: Literal["SAR", "CAR", "SMA"] = "SAR",
    weights: Optional[Union[str, np.ndarray, pd.Series]] = None,
    row_normalize: bool = False,
    alpha: float = 0.05,
    adj_se: bool = False,
    information: Literal["block", "observed"] = "block",
) -> EconometricResults:
    """Regression with simultaneous, conditional or moving-average spatial errors.

    Maximum likelihood for ``y = X b + u`` where the spatial dependence sits
    in the errors, with error variances proportional to ``1 / weights``. R
    ``spatialreg::spautolm``.

    Parameters
    ----------
    W : ndarray, scipy.sparse matrix, or statspai.spatial.weights.W
        n x n spatial weights matrix, rows in the order of ``data``.
    data : pd.DataFrame
        Data with the variables named in ``formula``.
    formula : str
        Model formula ``"y ~ x1 + x2"``; a constant is added.
    family : {"SAR", "CAR", "SMA"}, default "SAR"
        Covariance of the errors: simultaneous autoregression ``u = lambda
        W u + e`` (the model of ``sp.sem``), conditional autoregression
        ``E[u_i | u_-i] = lambda sum_j w_ij u_j``, or spatial moving average
        ``u = e + lambda W e``.
    weights : str or array_like, optional
        Column of ``data`` or one positive number per unit: ``Var(e_i) =
        sigma^2 / weights_i`` (``spautolm(weights = )``). These are
        precision weights, such as the population behind a rate, not
        sampling weights.
    row_normalize : bool, default False
        Divide each row of ``W`` by its sum. By default ``W`` is used as
        given (the conditional model needs a symmetric one).
    alpha : float, default 0.05
        One minus the confidence level of the reported intervals.
    adj_se : bool, default False
        Multiply the standard errors of ``b`` by ``sqrt(n / (n - k))``
        (``summary(adj.se = TRUE)``, the standard errors of Waller and
        Gotway 2004).
    information : {"block", "observed"}, default "block"
        Which information matrix gives the covariance. ``"block"``: the
        coefficients at the estimated ``lambda``, as R ``spautolm`` reports
        them. ``"observed"``: the inverse of the full observed information in
        ``b``, ``lambda`` and ``sigma^2``, whose block for ``b`` also carries
        the uncertainty of ``lambda``; the standard errors of Stata's
        ``spregress, ml errorlag()``. The standard error of ``lambda`` is the
        same either way.

        .. versionadded:: 1.62.0

    Returns
    -------
    EconometricResults
        ``params`` are ``const``, the regressors and ``lambda``.
        ``diagnostics`` holds ``sigma2``, ``Log-Likelihood``,
        ``Log-Likelihood (lambda = 0)`` and the likelihood-ratio test of
        ``lambda = 0`` (``LR``, ``LR p-value``). ``data_info`` holds the
        decomposition ``y = trend + signal + residuals`` (``trend``,
        ``signal``, ``residuals``; ``fitted_values`` is trend plus signal).

    Raises
    ------
    MethodIncompatibility
        An unknown family, weights that are not positive, or a conditional
        model whose weights make the covariance matrix asymmetric.

    Notes
    -----
    Standard errors of ``b`` are ``sigma2 (X'P X)^-1`` at the estimates, as
    R reports; that of ``lambda`` inverts the second derivative of the
    profile log-likelihood (R's ``lambda.se`` is the same quantity from a
    forward-difference Hessian, good to 3 or 4 digits).

    A conditional autoregression requires ``weights_i w_ij = weights_j
    w_ji``. If the ``W`` given does not satisfy it but is symmetric, the
    model is fitted with ``c_ij = w_ij sqrt(weights_j / weights_i)``, for
    which the condition holds, and the result says so in
    ``model_info["car_neighbours"]``. R's ``spautolm`` multiplies from the
    other side: it uses ``(I - lambda W) T``, which is this model with ``W``
    transposed. The two agree when ``weights`` is constant, and when
    ``spautolm`` is given the transpose of a ``W`` that satisfies the
    condition. With a symmetric ``W`` and unequal weights that matrix is not
    symmetric, so R's estimates do not maximise the likelihood of any
    conditional autoregression and differ from the ones here.

    The stochastic part of the fit is ``lambda W u`` (``lambda W e`` for the
    moving average, where R also uses ``lambda W u``).

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> n = 40
    >>> nb = {i: [j for j in (i - 1, i + 1) if 0 <= j < n] for i in range(n)}
    >>> x = rng.normal(size=n)
    >>> pop = rng.uniform(1, 9, size=n)
    >>> y = 1.0 + 0.8 * x + rng.normal(size=n) / np.sqrt(pop)
    >>> df = pd.DataFrame({"y": y, "x": x, "pop": pop})
    >>> res = sp.spautolm(sp.W(nb), df, "y ~ x", family="CAR")
    >>> list(res.params.index)
    ['const', 'x', 'lambda']
    >>> wls = sp.spautolm(sp.W(nb), df, "y ~ x", weights="pop")
    >>> bool(abs(wls.params["x"] - 0.8) < 0.3)
    True

    See Also
    --------
    sem : The unweighted simultaneous model, also for large ``n``.
    aple : A closed-form estimate of ``lambda``.

    References
    ----------
    [@ord1975estimation], [@cressie1993statistics], [@waller2004applied].
    """
    fam = str(family).upper()
    if fam not in _FAMILIES:
        raise MethodIncompatibility(
            f"spautolm: family must be 'SAR', 'CAR' or 'SMA'; got {family!r}.",
            recovery_hint="Pick one of the three error models.",
        )
    if information not in ("block", "observed"):
        raise MethodIncompatibility(
            "spautolm: information must be 'block' or 'observed'; got "
            f"{information!r}."
        )
    y, X, dep_var, indep = _parse_formula(formula, data)
    n, k = X.shape
    if not (np.all(np.isfinite(y)) and np.all(np.isfinite(X))):
        raise DataInsufficient(
            "spautolm: the model variables have infinite values.",
            recovery_hint="Clean the transformation that produced them.",
        )
    t = _case_weights(weights, data, n)
    M = _coerce_W(W, n_expected=n, row_normalize=row_normalize)
    Wd = M.toarray()
    if n <= k + 1:
        raise DataInsufficient(
            f"spautolm: {n} units for {k + 2} parameters.",
            recovery_hint="Use more units or fewer regressors.",
        )
    if _matrix_rank(X) < k:
        raise NumericalInstability(
            "spautolm: the regressors are collinear.",
            recovery_hint="Drop the redundant regressors.",
        )
    how = None
    if fam == "CAR":
        Wd, how = _car_neighbours(Wd, t)
    model = _Model(y, X, Wd, t, fam)
    lam = model.maximise()
    ll, beta, s2, XPX = model.profile(lam)
    ll0 = model.profile(0.0)[0]
    curvature = model.curvature(lam)
    lo, hi = model.bounds
    se_lam = float(np.sqrt(-1.0 / curvature)) if curvature < 0 else float("nan")
    if min(lam - lo, hi - lam) < 1e-6 * (hi - lo) or not np.isfinite(se_lam):
        import warnings

        warnings.warn(
            f"spautolm: lambda = {lam:.6g} is at the edge of its admissible "
            f"interval ({lo:.6g}, {hi:.6g}); standard errors are unreliable.",
            UserWarning,
            stacklevel=2,
        )
    joint = np.zeros((k + 1, k + 1))
    if information == "observed":
        joint = model.observed_vcov(lam)[: k + 1, : k + 1]
        if joint[k, k] > 0:
            se_lam = float(np.sqrt(joint[k, k]))
    else:
        joint[:k, :k] = s2 * np.linalg.inv(XPX)
    if adj_se:
        root = np.append(np.full(k, np.sqrt(n / (n - k))), 1.0)
        joint = joint * np.outer(root, root)
    joint[k, k] = se_lam**2
    V = joint[:k, :k]
    u = y - X @ beta
    if fam == "SMA":
        e = np.linalg.solve(np.eye(n) + lam * Wd, u)
        signal = u - e
    else:
        signal = lam * (Wd @ u)
        e = u - signal
    names = ["const", *indep, "lambda"]
    lr = max(2.0 * (ll - ll0), 0.0)
    res = _make_results(
        alpha=alpha,
        model_type=f"SPAUTOLM ({fam} errors)",
        spatial_param_name="lambda",
        spatial_param_value=lam,
        var_names=names,
        params_vec=np.append(beta, lam),
        se_vec=np.append(np.sqrt(np.diag(V)), se_lam),
        sigma2=s2,
        resid=e,
        fitted=y - e,
        n=n,
        dep_var=dep_var,
        log_lik=ll,
        extra_diag={
            "Log-Likelihood (lambda = 0)": float(ll0),
            "LR": lr,
            "LR p-value": float(sp_stats.chi2.sf(lr, 1)),
        },
        _w_sparse=M,
    )
    _attach_vcov(res, joint, names)
    res.data_info["trend"] = X @ beta
    res.data_info["signal"] = signal
    res.model_info.update(
        family=fam,
        interval=(float(lo), float(hi)),
        weighted=weights is not None,
        adj_se=bool(adj_se),
        information=information,
    )
    if how is not None:
        res.model_info["car_neighbours"] = how
    return res
