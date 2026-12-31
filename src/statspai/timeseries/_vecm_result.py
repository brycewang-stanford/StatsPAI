"""Result object of :func:`statspai.timeseries.vecm.vec`.

Split from ``vecm.py``, which re-exports :class:`VECResult`.
"""

from __future__ import annotations

from typing import Any, ClassVar, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .._deferred import stats
from .._result_serialize import ResultProtocolMixin
from ..exceptions import DataInsufficient, MethodIncompatibility

__all__ = ["VECResult"]


class VECResult(ResultProtocolMixin):
    """Fitted vector error-correction model.

    Attributes
    ----------
    alpha : pandas.DataFrame
        Adjustment coefficients, one row per equation and one column per
        cointegrating relation.
    beta : pandas.DataFrame
        Cointegrating vectors (columns ``_ce1`` ...), normalised so that the
        first ``rank`` rows are the identity. Rows ``_cons`` / ``_trend``
        hold the deterministic terms inside the relation.
    beta_se : pandas.DataFrame
        Standard errors of ``beta``; ``NaN`` for the normalised entries and
        for a constant that is identified only through the equations. With
        ``alpha_constraints`` alone ``beta`` is not identified; ``beta_se``
        and :attr:`beta_vcov` are then Stata's ``e(V_beta)``, conditional
        on the normalisation the estimate reached (a warning says so).
    coefs : dict of DataFrame
        For each equation ``D_<name>``: ``coef`` and ``se`` of the lagged
        cointegrating relation(s) (``L._ce1``), the lagged differences
        (``LD.<name>``, ``L2D.<name>`` ...) and the deterministic terms.
    sigma_ml : pandas.DataFrame
        Maximum-likelihood residual covariance.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> common = np.cumsum(rng.normal(size=300))
    >>> df = pd.DataFrame({
    ...     "y": common + rng.normal(scale=0.5, size=300),
    ...     "x": 0.5 * common + rng.normal(scale=0.5, size=300),
    ... })
    >>> fit = sp.vec(df, ["y", "x"], lags=1, rank=1)
    >>> type(fit).__name__
    'VECResult'
    >>> list(fit.beta.index)
    ['y', 'x', '_cons']
    >>> list(fit.coefs)
    ['D_y', 'D_x']
    >>> fit.lm_test(2).shape
    (2, 4)
    """

    _citation_keys: ClassVar[Tuple[str, ...]] = ("johansen1991estimation",)

    def __init__(self, **fields: Any) -> None:
        self.var_names: List[str] = fields["var_names"]
        self.rank: int = fields["rank"]
        self.lags: int = fields["lags"]
        self.trend: str = fields["trend"]
        self.n_obs: int = fields["n_obs"]
        self.alpha: pd.DataFrame = fields["alpha"]
        self.beta: pd.DataFrame = fields["beta"]
        self.beta_se: pd.DataFrame = fields["beta_se"]
        self.coefs: Dict[str, pd.DataFrame] = fields["coefs"]
        self.residuals: pd.DataFrame = fields["residuals"]
        self.sigma_ml: pd.DataFrame = fields["sigma_ml"]
        self.log_likelihood: float = fields["log_likelihood"]
        self.det_sigma: float = fields["det_sigma"]
        self.aic: float = fields["aic"]
        self.hqic: float = fields["hqic"]
        self.bic: float = fields["bic"]
        self.n_params: int = fields["n_params"]
        self.eigenvalues: np.ndarray = fields["eigenvalues"]
        self._X: np.ndarray = fields["X"]
        self._dY: np.ndarray = fields["dY"]
        self._levels: np.ndarray = fields["levels"]
        self._B: np.ndarray = fields["B"]
        #: labels of the rows of ``_levels`` in the index of the data
        self._index: Optional[pd.Index] = fields.get("index")
        self._omega: np.ndarray = fields["omega"]
        self._bread: np.ndarray = fields["bread"]
        # covariance of the free rows of beta, row-major (row, relation)
        self._beta_cov: Optional[np.ndarray] = fields.get("beta_cov")
        # restricted fits (alpha_constraints / beta_constraints)
        self._vcov_full: Optional[np.ndarray] = fields.get("vcov_full")
        self._beta_vcov_full: Optional[np.ndarray] = fields.get("beta_vcov_full")
        #: the restrictions as given, ``{'alpha': [...], 'beta': [...]}``
        self.constraints: Optional[Dict[str, List[str]]] = fields.get("constraints")
        #: LR test of the over-identifying restrictions (``statistic``,
        #: ``df``, ``pvalue``) against the unrestricted Johansen fit
        self.restriction_test: Optional[Dict[str, float]] = fields.get(
            "restriction_test"
        )
        # False when the restrictions leave beta unidentified (alpha only)
        self._beta_identified: bool = bool(fields.get("beta_identified", True))
        # (C, q) of the alpha restrictions on vec(alpha'), for lm_test()
        self._alpha_cns: Optional[Tuple[np.ndarray, np.ndarray]] = fields.get(
            "alpha_cns"
        )
        #: labels of the exogenous columns (``exog=``, then ``sd1`` ... of
        #: ``season=``) in the short-run block
        self.exog_names: List[str] = list(fields.get("exog_names") or [])
        # (number of seasons, position of the first sample row in data)
        self._season: Optional[Tuple[int, int]] = fields.get("season")
        # one minus the level of the limits of tidy(); ``alpha`` is taken
        self._level_alpha: float = float(fields.get("level_alpha", 0.05))

    # ---------------------------------------------------------- inference
    @property
    def params(self) -> pd.Series:
        """Every equation coefficient, indexed ``'D_<name>:<term>'`` in the
        order of Stata's ``e(b)`` after ``vec`` (``L._ce1`` is alpha)."""
        return pd.Series(
            {f"{eq}:{t}": float(v) for eq, tab in self.coefs.items()
             for t, v in tab["coef"].items()},
            dtype=float,
        )  # fmt: skip

    @property
    def std_errors(self) -> pd.Series:
        """Standard errors matching :attr:`params`."""
        return pd.Series(
            {f"{eq}:{t}": float(v) for eq, tab in self.coefs.items()
             for t, v in tab["se"].items()},
            dtype=float,
        )  # fmt: skip

    @property
    def vcov(self) -> pd.DataFrame:
        """Covariance of :attr:`params`, ``Omega (x) (X'X)^{-1}`` with
        ``Omega`` the residual covariance over ``T - d`` (Stata ``e(V)``
        after ``vec``); its diagonal is ``std_errors ** 2``. The
        cointegrating vectors are in :attr:`beta_vcov`."""
        names = list(self.params.index)
        if self._vcov_full is not None:
            return pd.DataFrame(self._vcov_full, index=names, columns=names)
        V = np.kron(np.asarray(self._omega, float), np.asarray(self._bread, float))
        return pd.DataFrame(V, index=names, columns=names)

    @property
    def tvalues(self) -> pd.Series:
        """``params / std_errors`` (z ratios, as Stata's ``vec``)."""
        return self.params / self.std_errors

    @property
    def pvalues(self) -> pd.Series:
        """Two-sided standard-normal p-values of :attr:`tvalues`."""
        z = self.tvalues.abs().to_numpy(dtype=float)
        return pd.Series(2.0 * stats.norm.sf(z), index=self.params.index)

    @property
    def alpha_se(self) -> pd.DataFrame:
        """Standard errors of :attr:`alpha` (the ``L._ce`` rows of
        :attr:`coefs`; Stata ``e(V_alpha)``)."""
        out = pd.DataFrame(np.nan, index=self.alpha.index, columns=self.alpha.columns)
        for eq in self.alpha.index:
            for ce in self.alpha.columns:
                out.loc[eq, ce] = float(self.coefs[eq].loc[f"L.{ce}", "se"])
        return out

    @property
    def beta_vcov(self) -> pd.DataFrame:
        """Covariance of the cointegrating vectors, laid out as Stata's
        ``e(V_beta)``: entries ``'_ce<j>:<row>'``, relation by relation.
        Rows fixed by the normalisation and a deterministic term that is
        not separately estimated have zero variance (``beta_se`` shows
        them as NaN)."""
        rows = list(self.beta.index)
        ces = list(self.beta.columns)
        r, n_rows = len(ces), len(rows)
        labels = [f"{ce}:{row}" for ce in ces for row in rows]
        if self._beta_vcov_full is not None:
            return pd.DataFrame(self._beta_vcov_full, index=labels, columns=labels)
        V = np.zeros((r * n_rows, r * n_rows))
        cov = self._beta_cov
        if cov is not None:
            n_free = cov.shape[0] // r
            # free row i (0-based among the free ones) sits at rank + i
            pos = [j * n_rows + (r + i) for i in range(n_free) for j in range(r)]
            V[np.ix_(pos, pos)] = cov
        return pd.DataFrame(V, index=labels, columns=labels)

    def normality_test(self, center: bool = False) -> pd.DataFrame:
        """Jarque-Bera, skewness and kurtosis tests of the residuals by
        equation and for the system (Stata ``vecnorm``), on the residuals
        orthogonalised by the Cholesky factor of ``u'u / T``; the layout of
        :meth:`VARResult.normality_test`.

        With an unrestricted constant (``trend='c'``, ``'rt'``, ``'ct'``)
        the residuals have mean zero. With ``'rc'`` or ``'n'`` they need
        not; Stata uses them uncentred (the default here), and
        ``center=True`` removes their means first, as R's
        ``vars::normality.test`` does after ``vec2var``.

        Notes
        -----
        The test uses the estimation residuals (Stata's ``predict,
        residuals`` after ``vec``). Stata's ``vecnorm`` instead re-fits the
        auxiliary ``var D.(y), lags(1/p-1) exog(L._ce*)`` and tests its
        residuals. With lagged differences (``lags >= 1``) that is the
        fitted model and the two agree. With none (``lags=0``, Stata ``vec,
        lags(1)``) the lag list is empty, ``var`` falls back to its default
        ``lags(1 2)`` and ``vecnorm`` tests a model with two lagged
        differences that was never estimated, on a sample two rows shorter
        that takes those lags from rows before the estimation sample: its
        statistics then change with the rows kept before the sample, these
        do not. This is the same mechanism as in :meth:`lm_test`. After
        ``alpha_constraints`` without ``beta_constraints`` Stata's
        ``vecnorm`` refuses the model (``beta`` is not identified); the
        residuals, and so this test, do not depend on the normalisation of
        ``beta``."""
        from .var_diagnostics import normality_table

        return normality_table(
            self.residuals.to_numpy(dtype=float),
            [f"D_{v}" for v in self.var_names],
            center=center,
        )

    def arch_test(self, lags: int = 5) -> pd.DataFrame:
        """Multivariate ARCH-LM test of the residuals, as
        :meth:`VARResult.arch_test` (R ``vars::arch.test`` after
        ``vec2var``)."""
        from ._var_tests import arch_lm

        return arch_lm(self.residuals.to_numpy(dtype=float), lags, "vec.arch_test")

    # ------------------------------------------------------------- tables
    def fluctuation_test(
        self,
        method: str = "ols-cusum",
        *,
        bandwidth: float = 0.15,
        alpha: float = 0.05,
    ) -> pd.DataFrame:
        """Fluctuation test of parameter constancy of each error-correction
        equation, given the cointegrating relations
        (``strucchange::efp`` and ``sctest`` on the equation of
        ``urca::cajorls``).

        Parameters
        ----------
        method : str, default 'ols-cusum'
            One of the methods of ``VARResult.fluctuation_test``.
        bandwidth : float, default 0.15
        alpha : float, default 0.05

        Returns
        -------
        pandas.DataFrame
            ``statistic``, ``pvalue`` and ``reject`` per equation;
            ``attrs['process']`` holds the processes. The relations are
            estimated at a faster rate than the other coefficients, so
            taking them as known does not change the limit. When the
            equations have no constant the residuals do not sum to zero, and
            the limit of ``'ols-cusum'`` and ``'ols-mosum'`` is a Brownian
            bridge plus ``t`` times an independent normal; the p-value then
            comes from 20,000 draws of that law. ``strucchange`` keeps the
            bridge there and centres the residuals in the variance only.
        """
        from ._var_stability import equation_stability

        eqs = [f"D_{v}" for v in self.var_names]
        return equation_stability(
            np.asarray(self._X, dtype=float),
            np.asarray(self._dY, dtype=float),
            eqs,
            [str(v) for v in self.coefs[eqs[0]].index],
            method,
            bandwidth,
            alpha,
        )

    def equation_table(self) -> pd.DataFrame:
        """Per equation: number of coefficients, root MSE (divisor ``T -
        d``), R-squared about zero, and the Wald chi-squared that every
        coefficient of the equation is zero."""
        T, d = self._X.shape
        resid = self.residuals.to_numpy()
        inverse = np.linalg.inv(self._bread)
        rows = []
        for i, name in enumerate(self.var_names):
            rss = float(resid[:, i] @ resid[:, i])
            y = self._dY[:, i]
            b = self._B[:, i]
            chi2 = float(b @ inverse @ b) / self._omega[i, i]
            rows.append(
                {
                    "equation": f"D_{name}",
                    "parms": d,
                    "rmse": float(np.sqrt(rss / (T - d))),
                    "r2": 1.0 - rss / float(y @ y),
                    "chi2": chi2,
                    "p": float(stats.chi2.sf(chi2, d)),
                }
            )
        return pd.DataFrame(rows).set_index("equation")

    def companion(self) -> np.ndarray:
        """Companion matrix of the VAR in levels the model implies."""
        k, r, m = len(self.var_names), self.rank, self.lags
        alpha = self.alpha.to_numpy()
        beta = self.beta.to_numpy()[:k, :]
        gammas = [self._B[r + j * k : r + (j + 1) * k, :].T for j in range(m)]
        A = []
        for i in range(1, m + 2):
            a = np.zeros((k, k))
            if i == 1:
                a += np.eye(k) + alpha @ beta.T
            if i <= m:
                a += gammas[i - 1]
            if i >= 2:
                a -= gammas[i - 2]
            A.append(a)
        p = m + 1
        comp = np.zeros((k * p, k * p))
        comp[:k, :] = np.hstack(A)
        if p > 1:
            comp[k:, :-k] = np.eye(k * (p - 1))
        return comp

    # ------------------------------------------------- dynamics, forecasts
    def _ma_weights(self, periods: int) -> np.ndarray:
        """Responses of the levels to a unit forecast error, ``Phi[s]``
        for ``s = 0 .. periods``, from the VAR in levels the model implies."""
        k = len(self.var_names)
        p = self.lags + 1
        top = self.companion()[:k, :]
        A = [top[:, i * k : (i + 1) * k] for i in range(p)]
        phi = np.zeros((periods + 1, k, k))
        phi[0] = np.eye(k)
        for s in range(1, periods + 1):
            for i in range(1, min(s, p) + 1):
                phi[s] += A[i - 1] @ phi[s - i]
        return phi

    def irf(
        self,
        periods: int = 20,
        impulse: Optional[str] = None,
        response: Optional[str] = None,
        orthogonal: bool = True,
        *,
        sigma_df: str = "ml",
    ) -> Dict[str, Any]:
        """Impulse responses of the levels.

        Because the system has ``K - r`` unit roots, a shock can move the
        levels for good: the responses settle at a constant that need not
        be zero, where those of a stationary VAR die out.

        Parameters
        ----------
        periods : int, default 20
            Horizon; responses are returned for periods ``0 .. periods``.
        impulse, response : str, optional
            Restrict to one shock or one responding variable.
        orthogonal : bool, default True
            Responses to one-standard-deviation orthogonalised shocks, by
            the Cholesky factor of the residual covariance in the order
            of the variables. With ``False``, responses to a unit
            forecast error in one equation.
        sigma_df : {'ml', 'unbiased'}, default 'ml'
            Divisor of that residual covariance. ``'ml'``: ``T``, the
            maximum-likelihood estimate (``sigma_ml``). ``'unbiased'``:
            ``T - d`` with ``d`` the coefficients of one equation, the
            covariance behind the coefficient standard errors; this is
            what Stata's ``irf create`` and ``fcast compute`` use after
            ``vec``, so its orthogonalised responses are those of
            ``'ml'`` times ``sqrt(T / (T - d))``.

        Returns
        -------
        dict
            ``'irf'``: ``{"<impulse> -> <response>": array}``;
            ``'periods'``: ``0 .. periods``. The layout of
            :func:`statspai.irf`.

        Notes
        -----
        No confidence bands are computed. The ordering matters for the
        orthogonalised responses exactly as in a VAR.
        """
        names = self.var_names
        for label, value in (("impulse", impulse), ("response", response)):
            if value is not None and value not in names:
                raise MethodIncompatibility(
                    f"vec.irf: {label} {value!r} is not a variable of the model.",
                    recovery_hint=f"Choose one of {names}.",
                )
        periods = int(periods)
        if periods < 0:
            raise MethodIncompatibility("vec.irf: periods must be non-negative.")
        phi = self._ma_weights(periods)
        if orthogonal:
            phi = phi @ np.linalg.cholesky(self._sigma(sigma_df, "vec.irf"))
        out = {}
        for j, shock in enumerate(names):
            if impulse is not None and shock != impulse:
                continue
            for i, resp in enumerate(names):
                if response is not None and resp != response:
                    continue
                out[f"{shock} -> {resp}"] = phi[:, i, j].copy()
        return {"irf": out, "periods": list(range(periods + 1))}

    def _sigma(self, sigma_df: str, who: str) -> np.ndarray:
        """Residual covariance with divisor ``T`` or ``T - d``."""
        if sigma_df == "ml":
            return np.asarray(self.sigma_ml.to_numpy(), dtype=float)
        if sigma_df == "unbiased":
            return np.asarray(self._omega, dtype=float)
        raise MethodIncompatibility(
            f"{who}: sigma_df must be 'ml' or 'unbiased', got {sigma_df!r}.",
            recovery_hint="'unbiased' reproduces Stata's irf / fcast after vec.",
        )

    def fevd(self, periods: int = 20) -> pd.DataFrame:
        """Forecast-error variance decomposition of the levels under the
        Cholesky ordering of the variables.

        One row per shock, response and period: the share of the
        ``period``-step forecast-error variance of ``response`` due to the
        orthogonalised innovation of ``shock`` (zero at ``period = 0``, as
        in Stata's ``irf table fevd``). The shares do not depend on the
        divisor of the residual covariance.
        """
        from .svar import fevd_shares

        names = self.var_names
        theta = self._ma_weights(int(periods)) @ np.linalg.cholesky(
            self.sigma_ml.to_numpy()
        )
        shares = fevd_shares(theta)
        rows = [
            {"shock": shock, "response": resp, "period": s,
             "fevd": float(shares[s, i, j])}
            for j, shock in enumerate(names)
            for i, resp in enumerate(names)
            for s in range(int(periods) + 1)
        ]  # fmt: skip
        return pd.DataFrame(rows)

    def forecast(
        self,
        steps: int = 1,
        alpha: float = 0.05,
        *,
        sigma_df: str = "ml",
        dynamic: Any = None,
    ) -> pd.DataFrame:
        """Dynamic forecasts of the levels ``steps`` periods past the
        sample, or from a period inside it.

        Each forecast feeds the next through the error-correction
        equations, deterministic terms (and the seasonal dummies of
        ``season=``) included; a model with ``exog=`` columns is refused.
        The standard error is the root of ``sum_i Phi_i Sigma Phi_i'``; it
        treats the coefficients as known, so it understates the
        uncertainty in short samples, and it grows without bound with the
        horizon because the levels are integrated. ``Sigma`` is the
        maximum-likelihood residual covariance (``sigma_df='ml'``, divisor
        ``T``) or, with
        ``sigma_df='unbiased'``, the one with divisor ``T - d`` that
        Stata's ``fcast compute`` uses after ``vec`` (see :meth:`irf`).

        ``dynamic`` is the index label of the first period to forecast
        inside the estimation sample (Stata ``fcast compute, dynamic()``):
        observed levels are used before it, forecasts from it on.

        Returns
        -------
        pandas.DataFrame
            Indexed by horizon ``1 .. steps`` with, for each variable, the
            columns ``<name>``, ``<name>_se``, ``<name>_lower`` and
            ``<name>_upper``.
        """
        steps = int(steps)
        if steps < 1:
            raise MethodIncompatibility(
                "vec.forecast: steps must be at least 1.", recovery_hint="Use steps=1."
            )
        n_season = len(self.exog_names) - (self._season[0] - 1 if self._season else 0)
        if n_season:
            raise MethodIncompatibility(
                "vec.forecast: the model has exogenous variables "
                f"{self.exog_names[:n_season]}, whose future values are unknown.",
                recovery_hint="Refit without exog= to forecast; seasonal "
                "dummies from season= are extended automatically.",
            )
        names = self.var_names
        k, m, T = len(names), self.lags, self.n_obs
        beta = self.beta
        beta_y = beta.loc[names].to_numpy()
        cons = beta.loc["_cons"].to_numpy() if "_cons" in beta.index else 0.0
        slope = beta.loc["_trend"].to_numpy() if "_trend" in beta.index else 0.0
        from ._var_predict import forecast_origin

        n = len(self._levels)
        origin, periods = forecast_origin(
            self._index, n, m + 1, dynamic, "VECResult.forecast"
        )
        levels = [row for row in self._levels[origin - m - 1 : origin]]
        phi = self._ma_weights(steps)
        sigma = self._sigma(sigma_df, "vec.forecast")
        mse = np.zeros((k, k))
        z = float(stats.norm.ppf(1.0 - alpha / 2.0))
        rows = []
        for h in range(1, steps + 1):
            clock = float(T + h - (n - origin))
            # the relation is dated t - 1, and so is its trend
            ce = levels[-1] @ beta_y + cons + slope * (clock - 1.0)
            parts = [np.atleast_1d(ce)]
            parts += [levels[-j] - levels[-j - 1] for j in range(1, m + 1)]
            if self._season is not None:
                from ._coint_exog import centred_seasonals

                s_count, start = self._season
                # the h-th period from the origin
                pos = start + origin - 1 + h
                parts.append(centred_seasonals(1, s_count, pos)[0])
            if self.trend in ("c", "rt", "ct"):
                parts.append(np.ones(1))
            if self.trend == "ct":
                parts.append(np.array([clock]))
            point = levels[-1] + np.concatenate(parts) @ self._B
            levels.append(point)
            mse = mse + phi[h - 1] @ sigma @ phi[h - 1].T
            se = np.sqrt(np.diag(mse))
            row: Dict[str, float] = {}
            for i, name in enumerate(names):
                row[name] = float(point[i])
                row[f"{name}_se"] = float(se[i])
                row[f"{name}_lower"] = float(point[i] - z * se[i])
                row[f"{name}_upper"] = float(point[i] + z * se[i])
            rows.append(row)
        out = pd.DataFrame(rows, index=pd.RangeIndex(1, steps + 1, name="horizon"))
        if dynamic is not None:
            out.attrs["periods"] = periods[:steps]
        return out

    def predict(self, kind: str = "xb") -> pd.DataFrame:
        """In-sample predictions (Stata ``predict`` after ``vec``).

        Parameters
        ----------
        kind : {'xb', 'residuals', 'stdp', 'ce', 'levels'}, default 'xb'
            Fitted differences, residuals, the standard error of the linear
            prediction ``sqrt(x_t' V_i x_t)`` (``V_i`` the covariance of the
            coefficients of equation ``i`` given ``beta``), the cointegrating
            relations at ``t``, or the fitted levels. One column per
            equation, per relation for ``'ce'``.
        """
        from ._var_predict import vec_predict

        return vec_predict(self, kind)

    def stability(self) -> pd.DataFrame:
        """Eigenvalues of the companion matrix (Stata ``vecstable``).

        A VECM with ``K`` series and rank ``r`` has ``K - r`` eigenvalues
        equal to one by construction (``attrs['unit_moduli']``); the model
        is stable when the others lie inside the unit circle
        (``attrs['stable']``).
        """
        eig = np.linalg.eigvals(self.companion())
        eig = eig[np.argsort(-np.abs(eig), kind="stable")]
        table = pd.DataFrame(
            {"real": eig.real, "imaginary": eig.imag, "modulus": np.abs(eig)}
        )
        imposed = len(self.var_names) - self.rank
        table.attrs["unit_moduli"] = imposed
        table.attrs["stable"] = bool(np.all(np.abs(eig[imposed:]) < 1.0 - 1e-8))
        return table

    def lm_test(self, lags: int = 2) -> pd.DataFrame:
        """LM test for residual autocorrelation at each lag order (Stata
        ``veclmar``): ``(T - d - 0.5) log(|Sigma| / |Sigma_s|)`` from the
        equations re-estimated, at the fitted cointegrating relation, with
        the residuals lagged ``s`` periods added (zeros where the lag does
        not exist); ``d`` counts the coefficients of one augmented
        equation. Chi-squared with ``K^2`` degrees of freedom.

        After ``alpha_constraints`` the augmented equations are re-estimated
        under the same restrictions (iterated SUR) and ``d`` is the mean
        number of free coefficients per equation, as ``veclmar`` does
        through ``var ..., constraints()``.

        Raises
        ------
        IdentificationFailure
            When the restrictions do not identify ``beta``
            (``alpha_constraints`` without ``beta_constraints``); Stata's
            ``veclmar`` refuses the same model.

        Notes
        -----
        With no lagged differences (``lags=0``, Stata ``vec, lags(1)``)
        Stata's ``veclmar`` does not test the fitted model: its auxiliary
        regression is ``var D.(y), exog(L._ce*)`` with an empty lag list,
        so ``var`` falls back to its default ``lags(1 2)`` and the test is
        run on a model with two lagged differences that was never
        estimated, taking those lags from rows before the estimation
        sample. This method tests the fitted model and so differs from
        ``veclmar`` in that case only; with ``lags >= 1`` the two agree."""
        if not self._beta_identified:
            from ..exceptions import IdentificationFailure

            raise IdentificationFailure(
                "VECResult.lm_test: the restrictions do not identify beta "
                "(alpha_constraints without beta_constraints), so the "
                "cointegrating relations the test conditions on are not "
                "determined; Stata's veclmar refuses this model too.",
                recovery_hint="Add beta_constraints that identify beta (r "
                "restrictions per relation), or test the unrestricted fit.",
            )
        from ._vec_constrained import lm_auxiliary

        resid = self.residuals.to_numpy()
        T, k = resid.shape
        det0 = float(np.linalg.det(resid.T @ resid / T))
        rows = []
        for s in range(1, lags + 1):
            if s >= T:
                raise DataInsufficient(
                    f"lag {s} is not available with {T} observations.",
                    recovery_hint="Lower the number of lags.",
                )
            lagged = np.zeros_like(resid)
            lagged[s:] = resid[:-s]
            aug = np.column_stack([self._X, lagged])
            u, d = lm_auxiliary(aug, self._dY, self._alpha_cns, self.rank)
            det_s = float(np.linalg.det(u.T @ u / T))
            chi2 = (T - d - 0.5) * np.log(det0 / det_s)
            rows.append((s, chi2, k * k, float(stats.chi2.sf(chi2, k * k))))
        return pd.DataFrame(rows, columns=["lag", "chi2", "df", "p"])

    def summary(self) -> str:
        lines = [
            "Vector error-correction model",
            "=" * 66,
            f"Rank: {self.rank:<6d} Lagged differences: {self.lags:<6d} "
            f"N obs: {self.n_obs}",
            f"Log-lik: {self.log_likelihood:.4f}   AIC: {self.aic:.4f}   "
            f"HQIC: {self.hqic:.4f}   SBIC: {self.bic:.4f}",
            "=" * 66,
        ]
        from .cointegration import _TREND_CASES

        case = _TREND_CASES.get(str(getattr(self, "trend", None)))
        if case is not None:
            lines.insert(4, f"Deterministic terms: {case}")
        for eq, table in self.coefs.items():
            lines += ["", f"Equation: {eq}", "-" * 66]
            lines.append(f"{'':<16s}{'Coef':>12s}{'SE':>12s}{'z':>9s}{'P>|z|':>9s}")
            for name, row in table.iterrows():
                z = row["coef"] / row["se"] if row["se"] > 0 else np.nan
                lines.append(
                    f"{name:<16s}{row['coef']:>12.6f}{row['se']:>12.6f}"
                    f"{z:>9.2f}{2 * stats.norm.sf(abs(z)):>9.3f}"
                )
        lines += ["", "Cointegrating equations (beta)", "-" * 66]
        lines.append(self.beta.to_string(float_format=lambda v: f"{v:.6f}"))
        return "\n".join(lines)
