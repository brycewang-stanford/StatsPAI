"""Result object of :func:`statspai.varma`."""

from __future__ import annotations

from typing import Any, ClassVar, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .._deferred import stats
from .._result_serialize import ResultProtocolMixin
from ..core._linalg import matrix_rank as _matrix_rank
from ..core._linalg import pinv as _pinv
from ..exceptions import MethodIncompatibility
from . import _varma_core as core

__all__ = ["VARMAResult"]


def _steps(value: Any, name: str, who: str, low: int = 0) -> int:
    if isinstance(value, bool) or int(value) != value or value < low:
        raise MethodIncompatibility(
            f"{who}: {name} must be an integer of at least {low}, got {value!r}.",
            recovery_hint=f"e.g. {name}=12.",
        )
    return int(value)


class VARMAResult(ResultProtocolMixin):
    """Fitted vector ARMA model (:func:`statspai.varma`).

    Attributes
    ----------
    params, std_errors : pandas.Series
        Coefficients ``'<equation>:<term>'``. Terms: ``_cons``, ``L1.x``
        (autoregressive), ``L1.e.x`` (moving average), ``SL12.x`` /
        ``SL12.e.x`` (seasonal factors), ``L0.x`` (contemporaneous weights
        of the Kronecker and scalar-component forms).
    ar, ma : dict of int to pandas.DataFrame
        Matrices of the reduced form by lag, seasonal products included;
        plus sign in both.
    const : pandas.Series
        Constant of the reduced form.
    sigma_u : pandas.DataFrame
        Innovation covariance (maximum likelihood).
    residuals : pandas.DataFrame
        Innovations; with ``method='exact'`` given all the data.
    log_likelihood, aic, bic, hqic : float
    n_obs : int
        Rows in the likelihood.
    missing : pandas.DataFrame or None
        Estimates and standard errors of the missing values. The standard
        error takes the coefficients as known.
    max_ar_root, max_ma_root : float
        Largest moduli of the companion roots.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> e = rng.normal(size=(251, 2))
    >>> y = np.zeros((251, 2))
    >>> for t in range(1, 251):
    ...     y[t] = 0.6 * y[t - 1] + e[t] + 0.4 * e[t - 1]
    >>> fit = sp.varma(pd.DataFrame(y[1:], columns=["a", "b"]), p=1, q=1)
    >>> fit.forecast(2).shape
    (2, 8)
    >>> fit.psi_weights(3).shape
    (4, 2, 2)
    """

    _citation_keys: ClassVar[Tuple[str, ...]] = ("tsay2014multivariate",)

    def __init__(self, **f: Any) -> None:
        self._spec = f["spec"]
        self._theta: np.ndarray = f["theta"]
        self._free = f["free"]
        self._red: core.Reduced = f["reduced"]
        self._sigma: np.ndarray = f["sigma"]
        self._levels: np.ndarray = f["levels"]
        self._gaps: np.ndarray = f["gaps"]
        self._index = f["index"]
        self._posterior: Optional[core.Gaussian] = f.get("posterior")
        self._start_innov: np.ndarray = f["start_innovations"]
        self._options: Dict[str, Any] = f["options"]
        names = list(self._spec.names)
        self.var_names: List[str] = names
        labels = self._spec.labels
        self.params = pd.Series(self._theta, index=labels, dtype=float)
        self.vcov = pd.DataFrame(f["vcov"], index=labels, columns=labels)
        se = np.sqrt(np.clip(np.diag(f["vcov"]), 0.0, None))
        self.std_errors = pd.Series(se, index=labels)
        self.sigma_u = pd.DataFrame(self._sigma, index=names, columns=names)
        self.sigma_vcov: Optional[np.ndarray] = f.get("sigma_vcov")
        self.residuals: pd.DataFrame = f["residuals"]
        self.log_likelihood: float = f["loglik"]
        self.n_obs: int = f["n_obs"]
        self.method: str = f["method"]
        self.trend: str = f["trend"]
        self.vce: str = f["vce"]
        self.alpha: float = f["alpha"]
        self.constraints: List[str] = f["constraints"]
        self.missing: Optional[pd.DataFrame] = f.get("missing")
        self.converged: bool = bool(f["info"]["converged"])
        self.iterations: int = int(f["info"]["iterations"])
        self.max_ar_root: float = f["roots"]["max_ar_root"]
        self.max_ma_root: float = f["roots"]["max_ma_root"]
        self.warnings_issued: List[str] = f["notes"]
        n, npar = self.n_obs, self._free.N.shape[1]
        self.n_params: int = npar
        ll = self.log_likelihood
        self.aic = (-2.0 * ll + 2.0 * npar) / n
        self.bic = (-2.0 * ll + np.log(n) * npar) / n
        self.hqic = (-2.0 * ll + 2.0 * np.log(np.log(n)) * npar) / n
        self.const = pd.Series(self._red.c, index=names)
        self.ar = self._frames(self._red.ar, self._red.ar_lags)
        self.ma = self._frames(self._red.ma, self._red.ma_lags)
        #: the matrix ``Phi0`` of a Kronecker or scalar-component form
        self.transformation: Optional[pd.DataFrame] = None
        if self._spec.form != "varma":
            self.transformation = pd.DataFrame(
                self._spec.structural(self._theta)["ar0"],
                index=[names[j] for j in self._spec.pivots],
                columns=names,
            )

    def _frames(self, mats: np.ndarray, lags: np.ndarray) -> Dict[int, pd.DataFrame]:
        v = self.var_names
        return {
            int(lag): pd.DataFrame(mats[g], index=v, columns=v)
            for g, lag in enumerate(lags)
        }

    # --------------------------------------------------------- inference
    @property
    def tvalues(self) -> pd.Series:
        """z ratios; NaN for a coefficient fixed by ``constraints=``."""
        return self.params / self.std_errors.where(self.std_errors > 0)

    @property
    def pvalues(self) -> pd.Series:
        """Two-sided standard-normal p-values."""
        z = self.tvalues.abs().to_numpy(dtype=float)
        return pd.Series(2.0 * stats.norm.sf(z), index=self.params.index)

    def tidy(self, conf_level: Optional[float] = None) -> pd.DataFrame:
        """One row per coefficient; ``conf_level`` defaults to ``1 - alpha``."""
        level = 1.0 - self.alpha if conf_level is None else float(conf_level)
        z = float(stats.norm.ppf(0.5 + level / 2.0))
        split = [name.split(":", 1) for name in self.params.index]
        return pd.DataFrame(
            {
                "equation": [s[0] for s in split],
                "term": [s[1] for s in split],
                "estimate": self.params.to_numpy(),
                "std_error": self.std_errors.to_numpy(),
                "statistic": self.tvalues.to_numpy(),
                "p_value": self.pvalues.to_numpy(),
                "conf_low": (self.params - z * self.std_errors).to_numpy(),
                "conf_high": (self.params + z * self.std_errors).to_numpy(),
            }
        )

    # ---------------------------------------------------------- dynamics
    def psi_weights(self, periods: int = 12) -> np.ndarray:
        """``Psi_0 = I, ..., Psi_periods`` of the infinite moving average
        (``MTS::PSIwgt``), shape ``(periods + 1, k, k)``."""
        return core.psi_weights(self._red, _steps(periods, "periods", "psi_weights"))

    def pi_weights(self, periods: int = 12) -> np.ndarray:
        """``Pi_1, ..., Pi_periods`` of the infinite autoregression
        (``MTS::PIwgt``), shape ``(periods, k, k)``."""
        return core.pi_weights(self._red, _steps(periods, "periods", "pi_weights", 1))

    def autocov(self, lags: int = 12) -> Dict[int, pd.DataFrame]:
        """Theoretical autocovariances ``Gamma_l = Cov(z_t, z_{t-l})`` of
        the fitted model (``MTS::VARMAcov``, without its truncation)."""
        h = _steps(lags, "lags", "autocov")
        if self.max_ar_root >= 1.0 - 1e-10:
            raise MethodIncompatibility(
                "autocov: the fitted model is not stationary.",
                recovery_hint="A process with a unit root has no " "autocovariances.",
            )
        k = len(self.var_names)
        red = self._red
        longer = core.Reduced(
            red.c,
            np.concatenate([red.ar, np.zeros((1, k, k))]),
            np.append(red.ar_lags, max(red.max_ar, h + 1)),
            red.ma,
            red.ma_lags,
        )
        V = core.presample_cov(longer, self._sigma)
        v = self.var_names
        return {
            lag: pd.DataFrame(V[:k, lag * k : (lag + 1) * k], index=v, columns=v)
            for lag in range(h + 1)
        }

    def _responses(
        self, red: core.Reduced, sigma: np.ndarray, h: int, orth: bool, cum: bool
    ) -> np.ndarray:
        out = core.psi_weights(red, h)
        if orth:
            out = out @ np.linalg.cholesky(sigma)
        return np.cumsum(out, axis=0) if cum else out

    def irf(
        self,
        periods: int = 20,
        impulse: Optional[str] = None,
        response: Optional[str] = None,
        orthogonal: bool = True,
        cumulative: bool = False,
        *,
        ci: Optional[str] = None,
        alpha: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Impulse responses, in the layout of :func:`statspai.irf`.

        Parameters
        ----------
        periods : int, default 20
        impulse, response : str, optional
        orthogonal : bool, default True
            Cholesky shocks in the order of the variables; ``False`` gives
            the psi weights.
        cumulative : bool, default False
        ci : {None, 'asymptotic'}, optional
            Add ``se``, ``lower`` and ``upper`` by the delta method, with
            the innovation covariance asymptotically independent of the
            coefficients.
        alpha : float, optional
            Default: the level of the fit.
        """
        h = _steps(periods, "periods", "irf")
        names = self.var_names
        for label, value in (("impulse", impulse), ("response", response)):
            if value is not None and value not in names:
                raise MethodIncompatibility(
                    f"irf: {label} {value!r} is not among {names}.",
                    recovery_hint="Use a series of the system.",
                )
        if ci not in (None, "asymptotic"):
            raise MethodIncompatibility(
                f"irf: ci must be None or 'asymptotic', got {ci!r}.",
                recovery_hint="Bootstrap bands are available for sp.var.",
            )
        base = self._responses(self._red, self._sigma, h, orthogonal, cumulative)

        def table(arr: np.ndarray) -> Dict[str, np.ndarray]:
            return {
                f"{a} -> {b}": arr[:, i, j].copy()
                for j, a in enumerate(names)
                for i, b in enumerate(names)
                if impulse in (None, a) and response in (None, b)
            }

        out: Dict[str, Any] = {"irf": table(base), "periods": list(range(h + 1))}
        if ci is None:
            return out
        level = self.alpha if alpha is None else float(alpha)
        se = np.sqrt(self._response_variance(h, orthogonal, cumulative))
        z = float(stats.norm.ppf(1.0 - level / 2.0))
        out.update(se=table(se), lower=table(base - z * se), upper=table(base + z * se))
        return out

    def _response_variance(self, h: int, orth: bool, cum: bool) -> np.ndarray:
        """Delta-method variances of the responses."""
        k = len(self.var_names)
        N = self._free.N
        # coefficients: covariance of the free ones
        V = _pinv(N) @ self.vcov.to_numpy() @ _pinv(N).T
        J = []
        scale = np.sqrt(np.clip(np.diag(V), 1e-300, None))
        for j in range(N.shape[1]):
            step = 1e-5 * scale[j]
            pair = [
                self._responses(
                    self._spec.reduced(self._theta + s * step * N[:, j]),
                    self._sigma, h, orth, cum,
                )
                for s in (1.0, -1.0)
            ]  # fmt: skip
            J.append(((pair[0] - pair[1]) / (2.0 * step)).ravel())
        Jc = np.array(J)
        var = np.einsum("ia,ij,ja->a", Jc, V, Jc)
        if orth:
            tri = np.tril_indices(k)
            S = self._sigma
            # n Cov(s_ij, s_kl) = s_ik s_jl + s_il s_jk
            ti, tj = tri
            Vs = (S[np.ix_(ti, ti)] * S[np.ix_(tj, tj)] + S[np.ix_(ti, tj)] * S[
                np.ix_(tj, ti)
            ]) / self.n_obs  # fmt: skip
            Js = []
            for a, b in zip(*tri):
                E = np.zeros((k, k))
                E[a, b] = E[b, a] = 1.0
                step = 1e-6 * np.sqrt(S[a, a] * S[b, b])
                pair = [
                    self._responses(self._red, S + s * step * E, h, orth, cum)
                    for s in (1.0, -1.0)
                ]
                Js.append(((pair[0] - pair[1]) / (2.0 * step)).ravel())
            Ja = np.array(Js)
            var = var + np.einsum("ia,ij,ja->a", Ja, Vs, Ja)
        return np.asarray(np.clip(var, 0.0, None).reshape(h + 1, k, k))

    def forecast(self, steps: int = 1, alpha: Optional[float] = None) -> pd.DataFrame:
        """Forecasts past the sample (``MTS::VARMApred``).

        The standard error is the root of ``sum_s Psi_s Sigma Psi_s'``. With
        ``method='exact'`` or missing values it also counts that the last
        innovations are not exactly known (the filtering error of a Kalman
        filter). The coefficients are taken as known.

        Returns
        -------
        pandas.DataFrame
            Indexed by horizon, with ``<name>``, ``<name>_se``,
            ``<name>_lower`` and ``<name>_upper``.
        """
        h = _steps(steps, "steps", "forecast", 1)
        level = self.alpha if alpha is None else float(alpha)
        red, names = self._red, self.var_names
        k, T = len(names), self._levels.shape[0]
        a = np.vstack([self._start_innov, self.residuals.to_numpy(dtype=float)])

        def extend(z: np.ndarray, e: np.ndarray, c: np.ndarray) -> np.ndarray:
            """Continue ``(N, T, k)`` histories by ``h`` rows."""
            N = z.shape[0]
            zz = np.concatenate([z, np.zeros((N, h, k))], axis=1)
            ee = np.concatenate([e, np.zeros((N, h, k))], axis=1)
            for t in range(T, T + h):
                zz[:, t] = c
                for g, lag in enumerate(red.ar_lags):
                    if t - lag >= 0:
                        zz[:, t] += zz[:, t - lag] @ red.ar[g].T
                for g, lag in enumerate(red.ma_lags):
                    if t - lag >= 0:
                        zz[:, t] += ee[:, t - lag] @ red.ma[g].T
            return np.asarray(zz[:, T:])

        point = extend(self._levels[None], a[None], red.c)[0]
        psi = core.psi_weights(red, h)
        mse = np.cumsum(psi[:h] @ self._sigma @ psi[:h].transpose(0, 2, 1), axis=0)
        post = self._posterior
        if post is not None and post.cov.size:
            lay = core.Layout(
                np.where(self._gaps, 0.0, self._levels),
                np.nonzero(self._gaps)[0],
                np.nonzero(self._gaps)[1],
                exact=self.method == "exact",
                m=self._start_innov.shape[0],
                a_start=(
                    None
                    if isinstance(self._options["startup"], str)
                    and self._options["startup"] == "recursive"
                    else self._start_innov
                ),
            )
            D, n_pre = core._designs(red, lay)
            Z = np.zeros_like(D)
            n_miss = D.shape[0] - n_pre
            Z[n_pre + np.arange(n_miss), lay.miss_t, lay.miss_j] = 1.0
            if n_pre and red.max_ar >= T:
                raise MethodIncompatibility(
                    "forecast: the sample is shorter than the AR order.",
                    recovery_hint="Use a longer series.",
                )
            L = extend(Z, D, np.zeros(k))
            mse = mse + np.einsum("aht,ab,bhs->hts", L, post.cov, L)
        z = float(stats.norm.ppf(1.0 - level / 2.0))
        se = np.sqrt(np.diagonal(mse, axis1=1, axis2=2))
        cols: Dict[str, np.ndarray] = {}
        for i, name in enumerate(names):
            cols[name] = point[:, i]
            cols[f"{name}_se"] = se[:, i]
            cols[f"{name}_lower"] = point[:, i] - z * se[:, i]
            cols[f"{name}_upper"] = point[:, i] + z * se[:, i]
        return pd.DataFrame(cols, index=pd.RangeIndex(1, h + 1, name="horizon"))

    # ------------------------------------------------------- diagnostics
    def mq(self, lags: int = 24, adj: Optional[int] = None) -> pd.DataFrame:
        """Multivariate Ljung-Box test of the residuals (:func:`statspai.mq`).

        ``adj`` is the number of degrees of freedom taken by the fit;
        default the free AR, MA and contemporaneous coefficients (constants
        do not count), as Tsay recommends."""
        from .mts_tests import mq

        if adj is None:
            rows = [i for i, c in enumerate(self._spec.coefs) if c.kind != "cons"]
            adj = int(_matrix_rank(self._free.N[rows]))
        return mq(self.residuals, lags=lags, adj=int(adj))

    def refine(self, threshold: float = 1.0) -> "VARMAResult":
        """Refit with every coefficient whose ``|z|`` is below ``threshold``
        set to zero (``MTS::refVARMA``, ``refKronfit``, ``refSCMfit``).

        One pass, as in ``MTS``; call it again on the result to continue.
        The standard errors of the refit ignore the selection."""
        from .varma import varma

        t = self.tvalues.abs()
        drop = [f"{name} = 0" for name in t.index[t < threshold]]
        if not drop:
            return self
        spec, o = self._spec, self._options
        data = pd.DataFrame(
            np.where(self._gaps, np.nan, self._levels),
            index=self._index,
            columns=self.var_names,
        )
        kwargs: Dict[str, Any] = {}
        if spec.form == "kronecker":
            kwargs["kronecker"] = spec.detail
        elif spec.form == "scm":
            kwargs.update(scm=spec.detail, scm_pivots=list(spec.pivots))
        else:
            kwargs.update(p=spec.p, q=spec.q)
            if spec.P + spec.Q:
                kwargs["seasonal"] = (spec.P, spec.Q, spec.s)
        return varma(
            data,
            trend=self.trend,
            method=self.method,
            constraints=self.constraints + drop,
            vce=self.vce,
            alpha=self.alpha,
            **kwargs,
            **o,
        )

    # ------------------------------------------------------------ report
    def summary(self) -> str:
        spec = self._spec
        order = f"({spec.p}, {spec.q})"
        if spec.P + spec.Q:
            order += f" x ({spec.P}, {spec.Q})_{spec.s}"
        title = {
            "varma": f"VARMA{order}",
            "kronecker": f"VARMA in echelon form, Kronecker indices {spec.detail}",
            "scm": f"VARMA with scalar components {spec.detail}",
        }[spec.form]
        lines = [
            title,
            "=" * 70,
            f"Likelihood: {self.method:<14s} N obs: {self.n_obs:<8d} "
            f"Coefficients: {self.n_params}",
            f"Log-lik: {self.log_likelihood:.4f}   AIC: {self.aic:.4f}   "
            f"BIC: {self.bic:.4f}   HQIC: {self.hqic:.4f}",
            f"Largest root: AR {self.max_ar_root:.4f}   MA {self.max_ma_root:.4f}",
            "=" * 70,
        ]
        table = self.tidy()
        for eq in dict.fromkeys(table["equation"]):
            lines += ["", f"Equation: {eq}", "-" * 70]
            lines.append(f"{'':<20s}{'Coef':>12s}{'SE':>12s}{'z':>9s}{'P>|z|':>9s}")
            for _, r in table[table["equation"] == eq].iterrows():
                lines.append(
                    f"{r['term']:<20s}{r['estimate']:>12.6f}{r['std_error']:>12.6f}"
                    f"{r['statistic']:>9.2f}{r['p_value']:>9.3f}"
                )
        lines += ["", "Innovation covariance", "-" * 70]
        lines.append(self.sigma_u.to_string(float_format=lambda v: f"{v:.6g}"))
        if self.constraints:
            lines += ["", f"Constraints: {len(self.constraints)}"]
        if not self.converged:
            lines += ["", "Warning: the estimation did not converge."]
        return "\n".join(lines)

    def __repr__(self) -> str:
        return (
            f"VARMAResult({self._spec.form}, p={self._spec.p}, q={self._spec.q}, "
            f"method={self.method!r}, loglik={self.log_likelihood:.4f})"
        )
