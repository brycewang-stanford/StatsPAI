"""
Seemingly Unrelated Regression (SUR) and system estimation.

Zellner's (1962) SUR estimator for a system of equations with
correlated error terms, plus Three-Stage Least Squares (3SLS).

Equivalent to Stata's ``sureg`` / ``reg3`` and R's ``systemfit``.

References
----------
Zellner, A. (1962).
"An Efficient Method of Estimating Seemingly Unrelated Regressions
and Tests for Aggregation Bias."
*JASA*, 57(298), 348-368. [@zellner1962efficient]

Zellner, A. & Theil, H. (1962).
"Three-Stage Least Squares: Simultaneous Estimation of
Simultaneous Equations."
*Econometrica*, 30(1), 54-78. [@zellner1962three]
"""

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats

from .._result_serialize import ResultProtocolMixin
from ..core._term_names import INTERCEPT, aliased
from ..exceptions import DataInsufficient, MethodIncompatibility

#: each equation's constant before 1.48 (Stata's spelling)
_RETIRED_CONSTANT = "_cons"


class SURResult(ResultProtocolMixin):
    """Results from SUR estimation.

    Returned by :func:`sp.sureg` and :func:`sp.three_sls`. Holds
    per-equation coefficients and standard errors, the cross-equation
    covariance matrix ``sigma`` and the Breusch-Pagan test of a diagonal
    ``sigma``. Coefficients are labelled ``equation:variable``; each
    equation's constant is ``Intercept`` (``demand:Intercept``). The
    label ``demand:_cons`` (before 1.48) still answers on ``params``,
    ``std_errors``, ``tvalues`` and ``pvalues``, with a
    ``DeprecationWarning``, until 1.50 at the earliest.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> n = 200
    >>> e1 = rng.normal(size=n)
    >>> df = pd.DataFrame({
    ...     "price": rng.normal(size=n),
    ...     "income": rng.normal(size=n),
    ...     "cost": rng.normal(size=n),
    ... })
    >>> df["quantity"] = 1.0 - 0.5 * df["price"] + 0.3 * df["income"] + e1
    >>> df["qsupply"] = (0.5 + 0.4 * df["price"] + 0.2 * df["cost"]
    ...                  + 0.6 * e1 + rng.normal(size=n))
    >>> res = sp.sureg(
    ...     equations={
    ...         "demand": ("quantity", ["price", "income"]),
    ...         "supply": ("qsupply", ["price", "cost"]),
    ...     },
    ...     data=df,
    ... )
    >>> type(res).__name__
    'SURResult'
    >>> res.n_equations
    2
    >>> sorted(res.equations)
    ['demand', 'supply']
    """

    def __init__(
        self,
        equations: Dict[str, Dict[str, Any]],
        sigma: pd.DataFrame,
        params_all: np.ndarray,
        se_all: np.ndarray,
        n_obs: int,
        n_equations: int,
        method: str,
        breusch_pagan: Optional[Dict[str, Any]],
        var_cov: Optional[np.ndarray] = None,
        small: bool = False,
        dfk: bool = False,
        df_resid: Optional[int] = None,
    ) -> None:
        self.equations = equations  # dict: eq_name -> {params, se, r2, ...}
        self.sigma = sigma  # cross-equation covariance matrix
        self.params_all = params_all
        self.se_all = se_all
        self.n_obs = n_obs
        self.n_equations = n_equations
        self.method = method
        self.breusch_pagan = breusch_pagan  # test of diagonal Sigma
        self._var_cov = var_cov
        # small=True: t / F with M*n - sum(k_m) degrees of freedom (Stata
        # sureg / reg3 ``small``); otherwise z / chi2.
        self.small = bool(small)
        self.dfk = bool(dfk)
        self.df_resid = df_resid
        # the constant was ``_cons`` before 1.48: ``eq:_cons`` (and
        # ``params["_cons"]`` of one equation) still name it for a while
        self._term_owner = "sp.three_sls" if method == "3SLS" else "sp.sureg"
        self._term_aliases: Dict[str, str] = {}
        for eq_name, eq_info in self.equations.items():
            for key in ("params", "se"):
                eq_info[key] = aliased(
                    eq_info.get(key),
                    {_RETIRED_CONSTANT: INTERCEPT},
                    f"{self._term_owner} (equation {eq_name!r})",
                )
            names = eq_info.get("params")
            if isinstance(names, pd.Series) and INTERCEPT in names.index:
                self._term_aliases[f"{eq_name}:{_RETIRED_CONSTANT}"] = (
                    f"{eq_name}:{INTERCEPT}"
                )

    def _aliased(self, series: pd.Series) -> pd.Series:
        out: pd.Series = aliased(series, self._term_aliases, self._term_owner)
        return out

    @property
    def vcov(self) -> Optional[pd.DataFrame]:
        """Joint covariance of :attr:`params` over all equations (Stata's
        ``e(V)`` after ``sureg`` / ``reg3``), labelled ``equation:variable``.
        It is what ``sp.test`` / ``sp.lincom`` / ``sp.nlcom`` use for a
        restriction across equations. ``None`` when the system matrix was
        singular."""
        if self._var_cov is None:
            return None
        labels = list(self.params.index)
        return pd.DataFrame(self._var_cov, index=labels, columns=labels)

    def _stacked(self, key: str) -> pd.Series:
        """One equation entry stacked over equations, labelled ``eq:var``
        as Stata labels the system's ``e(b)``."""
        parts = []
        for eq_name, eq_info in self.equations.items():
            s = pd.Series(eq_info[key], dtype=float)
            s.index = [f"{eq_name}:{v}" for v in s.index]
            parts.append(s)
        stacked = pd.concat(parts) if parts else pd.Series(dtype=float)
        return self._aliased(stacked)

    @property
    def params(self) -> pd.Series:
        """All coefficients, labelled ``equation:variable``."""
        return self._stacked("params")

    @property
    def std_errors(self) -> pd.Series:
        """Standard errors of :attr:`params`, same labels."""
        return self._stacked("se")

    @property
    def tvalues(self) -> pd.Series:
        """z statistics (Stata's ``sureg`` / ``reg3`` report z); t
        statistics when the fit used ``small=True``."""
        se = self.std_errors
        return self._aliased(self.params / se.where(se > 0))

    def _reference(self) -> Any:
        """The reference distribution of :attr:`tvalues`: Student t with
        :attr:`df_resid` degrees of freedom under ``small=True`` (Stata's
        ``e(df_r)``), the standard normal otherwise."""
        if self.small and self.df_resid is not None and self.df_resid > 0:
            return stats.t(self.df_resid)
        return stats.norm

    @property
    def pvalues(self) -> pd.Series:
        """Two-sided p-values of :attr:`tvalues` (normal, or t with
        :attr:`df_resid` degrees of freedom under ``small=True``)."""
        z = self.tvalues
        p = pd.Series(2 * self._reference().sf(np.abs(z.to_numpy())), index=z.index)
        return self._aliased(p)

    def _interval(self, sign: float) -> pd.Series:
        level = float(getattr(self, "alpha", 0.05))
        z = float(self._reference().ppf(1 - level / 2))
        return self.params + sign * z * self.std_errors

    @property
    def conf_int_lower(self) -> pd.Series:
        """Lower normal confidence limits of :attr:`params` (level
        ``1 - alpha`` of the ``sp.sureg`` call)."""
        return self._interval(-1.0)

    @property
    def conf_int_upper(self) -> pd.Series:
        """Upper normal confidence limits of :attr:`params`."""
        return self._interval(1.0)

    @property
    def data_info(self) -> Dict[str, Any]:
        return {"nobs": self.n_obs, "n_equations": self.n_equations}

    @property
    def model_info(self) -> Dict[str, Any]:
        return {
            "model_type": f"System ({self.method})",
            "method": self.method,
            "small": self.small,
            "dfk": self.dfk,
            "df_resid": self.df_resid,
        }

    def summary(self) -> str:
        lines = [
            f"Seemingly Unrelated Regression ({self.method})",
            "=" * 65,
            f"Equations: {self.n_equations}   N obs: {self.n_obs}",
        ]
        if self.breusch_pagan is not None:
            lines.append(
                f"Breusch-Pagan χ²({self.breusch_pagan['df']})"
                f" = {self.breusch_pagan['chi2']:.3f}"
                f" (p = {self.breusch_pagan['p_value']:.4f})"
            )
        lines.append("")

        for eq_name, eq_info in self.equations.items():
            lines.append(f"Equation: {eq_name}  (R² = {eq_info.get('r2', 0):.4f})")
            lines.append(
                f"{'Variable':<20s} {'Coef':>10s} {'SE':>10s} "
                f"{'t':>8s} {'P>|t|':>8s}"
            )
            lines.append("-" * 60)
            params = eq_info["params"]
            se = eq_info["se"]
            ref = self._reference()
            for var in params.index:
                t_val = params[var] / se[var] if se[var] > 0 else np.nan
                p_val = 2 * ref.sf(abs(t_val)) if np.isfinite(t_val) else np.nan
                lines.append(
                    f"{var:<20s} {params[var]:>10.4f} {se[var]:>10.4f} "
                    f"{t_val:>8.3f} {p_val:>8.4f}"
                )
            lines.append("")

        lines.append("=" * 65)
        return "\n".join(lines)


def _resid_cov(E: np.ndarray, k_list: List[int], dfk: bool) -> np.ndarray:
    """Cross-equation residual covariance of the ``n x M`` residuals ``E``.

    ``E'E / n`` by default; with ``dfk`` element ``(i, j)`` is divided by
    ``sqrt((n - k_i)(n - k_j))`` instead (Stata ``sureg`` / ``reg3``
    ``dfk``, R systemfit's default ``methodResidCov = "geomean"``).
    """
    n = E.shape[0]
    if not dfk:
        S: np.ndarray = E.T @ E / n
        return S
    dof = n - np.asarray(k_list, dtype=float)
    if np.any(dof <= 0):
        raise DataInsufficient(
            f"dfk=True needs more observations ({n}) than regressors in "
            f"every equation (largest: {max(k_list)}).",
            recovery_hint="Use dfk=False or a larger sample.",
        )
    S_dfk: np.ndarray = (E.T @ E) / np.sqrt(np.outer(dof, dof))
    return S_dfk


def _check_bool(value: Any, name: str) -> bool:
    if not isinstance(value, (bool, np.bool_)):
        raise MethodIncompatibility(
            f"{name}= must be True or False, got {value!r}.",
            recovery_hint=f"Pass {name}=True or {name}=False.",
        )
    return bool(value)


def sureg(
    equations: Dict[str, Tuple[str, List[str]]],
    data: pd.DataFrame,
    method: str = "fgls",
    maxiter: int = 100,
    tol: float = 1e-8,
    alpha: float = 0.05,
    dfk: bool = False,
    small: bool = False,
) -> SURResult:
    """
    Seemingly Unrelated Regression (SUR).

    Estimates a system of equations with correlated errors using
    Zellner's (1962) FGLS estimator.

    Equivalent to Stata's ``sureg`` and R's ``systemfit("SUR")``.

    Parameters
    ----------
    equations : dict
        Mapping from equation name to (dep_var, list_of_regressors).
        Example: {'eq1': ('y1', ['x1', 'x2']), 'eq2': ('y2', ['x1', 'x3'])}
    data : pd.DataFrame
    method : str, default 'fgls'
        'ols' (equation-by-equation), 'fgls' (feasible GLS / SUR),
        'iterative' (iterated SUR).
    maxiter : int, default 100
    tol : float, default 1e-8
    alpha : float, default 0.05
    dfk : bool, default False
        Small-sample divisor of the residual covariance: element
        ``(i, j)`` is ``e_i'e_j / sqrt((n - k_i)(n - k_j))`` instead of
        ``e_i'e_j / n``. Stata ``sureg ..., dfk``; R systemfit's default
        (``methodResidCov = "geomean"``). It changes the FGLS weights, so
        the coefficients move as well as the standard errors.
    small : bool, default False
        Report t statistics, p-values and intervals with
        ``M * n - sum(k_m)`` degrees of freedom (``result.df_resid``),
        as Stata ``sureg ..., small``. Coefficients and standard errors
        are unchanged.

    Returns
    -------
    SURResult

    Notes
    -----
    ``breusch_pagan`` is the Breusch-Pagan LM test of a diagonal residual
    covariance, ``n * sum_{i<j} r_ij^2``, with ``r_ij`` the correlations of
    the residual covariance the system was weighted with: the
    equation-by-equation OLS residuals for ``method='fgls'`` and
    ``'ols'``, the last iterate for ``'iterative'``. This is Stata's
    ``sureg, corr`` (``e(chi2_bp)``); ``dfk`` does not change it. Before
    1.48 the correlations came from the final SUR residuals.

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np, pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> n = 200
    >>> e1 = rng.normal(size=n)
    >>> df = pd.DataFrame({
    ...     "price": rng.normal(size=n),
    ...     "income": rng.normal(size=n),
    ...     "cost": rng.normal(size=n),
    ... })
    >>> df["quantity"] = 1.0 - 0.5 * df["price"] + 0.3 * df["income"] + e1
    >>> df["qsupply"] = (0.5 + 0.4 * df["price"] + 0.2 * df["cost"]
    ...                  + 0.6 * e1 + rng.normal(size=n))
    >>> result = sp.sureg(
    ...     equations={
    ...         'demand': ('quantity', ['price', 'income']),
    ...         'supply': ('qsupply', ['price', 'cost']),
    ...     },
    ...     data=df,
    ... )
    >>> result.n_equations
    2
    >>> sorted(result.equations)
    ['demand', 'supply']
    """
    dfk = _check_bool(dfk, "dfk")
    small = _check_bool(small, "small")
    eq_names = list(equations.keys())
    M = len(eq_names)

    # Build equation-specific data
    all_vars = set()
    for eq_name, (dep, indep) in equations.items():
        all_vars.add(dep)
        all_vars.update(indep)

    df = data.dropna(subset=list(all_vars))
    n = len(df)

    Y_list = []
    X_list = []
    k_list = []
    var_names_list = []

    for eq_name in eq_names:
        dep, indep = equations[eq_name]
        y_eq = df[dep].values.astype(float)
        X_eq = np.column_stack([np.ones(n), df[indep].values.astype(float)])
        Y_list.append(y_eq)
        X_list.append(X_eq)
        k_list.append(X_eq.shape[1])
        var_names_list.append([INTERCEPT] + list(indep))

    k_total = sum(k_list)

    # Step 1: OLS for each equation
    beta_ols = []
    resid_ols = []
    for m in range(M):
        b = np.linalg.lstsq(X_list[m], Y_list[m], rcond=None)[0]
        beta_ols.append(b)
        resid_ols.append(Y_list[m] - X_list[m] @ b)

    # Estimate cross-equation covariance
    E = np.column_stack(resid_ols)  # n x M
    Sigma = _resid_cov(E, k_list, dfk)  # M x M

    var_cov: Optional[np.ndarray] = None  # equation-by-equation OLS has none
    if method == "ols":
        # Just return OLS results
        beta_all = np.concatenate(beta_ols)
        # SE from OLS
        se_list = []
        for m in range(M):
            sigma2 = np.sum(resid_ols[m] ** 2) / (n - k_list[m])
            se = np.sqrt(sigma2 * np.diag(np.linalg.inv(X_list[m].T @ X_list[m])))
            se_list.append(se)
        se_all = np.concatenate(se_list)
    else:
        # FGLS / SUR
        try:
            Sigma_inv = np.linalg.inv(Sigma)
        except np.linalg.LinAlgError:
            Sigma_inv = np.linalg.pinv(Sigma)

        for iteration in range(maxiter if method == "iterative" else 1):
            # Build block-diagonal X and stacked Y
            # GLS: β = (X' (Σ^{-1} ⊗ I) X)^{-1} X' (Σ^{-1} ⊗ I) Y
            XtSX = np.zeros((k_total, k_total))
            XtSY = np.zeros(k_total)

            row_offset = 0
            for i in range(M):
                col_offset = 0
                for j in range(M):
                    w = Sigma_inv[i, j]
                    XiXj = w * (X_list[i].T @ X_list[j])
                    XtSX[
                        row_offset : row_offset + k_list[i],
                        col_offset : col_offset + k_list[j],
                    ] = XiXj
                    col_offset += k_list[j]

                XtSY_i = np.zeros(k_list[i])
                for j in range(M):
                    XtSY_i += Sigma_inv[i, j] * (X_list[i].T @ Y_list[j])
                XtSY[row_offset : row_offset + k_list[i]] = XtSY_i
                row_offset += k_list[i]

            try:
                beta_all = np.linalg.solve(XtSX, XtSY)
            except np.linalg.LinAlgError:
                beta_all = np.concatenate(beta_ols)
                break

            # Update residuals
            offset = 0
            resid_new = []
            for m in range(M):
                b_m = beta_all[offset : offset + k_list[m]]
                resid_new.append(Y_list[m] - X_list[m] @ b_m)
                offset += k_list[m]

            if method == "iterative":
                E_new = np.column_stack(resid_new)
                Sigma_new = _resid_cov(E_new, k_list, dfk)
                if np.max(np.abs(Sigma_new - Sigma)) < tol:
                    Sigma = Sigma_new
                    Sigma_inv = np.linalg.inv(Sigma)
                    break
                Sigma = Sigma_new
                Sigma_inv = np.linalg.inv(Sigma)

        # SE from GLS
        try:
            var_cov = np.linalg.inv(XtSX)
            se_all = np.sqrt(np.abs(np.diag(var_cov)))
        except np.linalg.LinAlgError:
            var_cov = None
            se_all = np.full(k_total, np.nan)

    # Build equation-level results
    eq_results = {}
    offset = 0
    for m, eq_name in enumerate(eq_names):
        b_m = beta_all[offset : offset + k_list[m]]
        se_m = se_all[offset : offset + k_list[m]]
        resid_m = Y_list[m] - X_list[m] @ b_m
        tss = np.sum((Y_list[m] - Y_list[m].mean()) ** 2)
        rss = np.sum(resid_m**2)
        r2 = 1 - rss / tss if tss > 0 else 0

        eq_results[eq_name] = {
            "params": pd.Series(b_m, index=var_names_list[m]),
            "se": pd.Series(se_m, index=var_names_list[m]),
            "r2": r2,
            "dep_var": equations[eq_name][0],
        }
        offset += k_list[m]

    # Breusch-Pagan LM test of a diagonal Sigma: the correlations of the
    # Sigma the system was weighted with (OLS residuals for the two-step
    # estimator), as Stata's ``sureg, corr``. It used to take the final SUR
    # residuals, which is not the LM statistic (12.06 vs 25.65 on Baum's
    # klem data). Correlations do not depend on the dfk divisor.
    sd = np.sqrt(np.diag(Sigma))
    R = Sigma / np.outer(sd, sd)
    bp_stat = n * np.sum(np.triu(R, k=1) ** 2)
    bp_df = M * (M - 1) // 2
    bp_p = stats.chi2.sf(bp_stat, bp_df) if bp_df > 0 else np.nan

    _out = SURResult(
        equations=eq_results,
        sigma=pd.DataFrame(Sigma, index=eq_names, columns=eq_names),
        params_all=beta_all,
        se_all=se_all,
        n_obs=n,
        n_equations=M,
        method=method.upper(),
        breusch_pagan={"chi2": bp_stat, "df": bp_df, "p_value": bp_p},
        var_cov=var_cov,
        small=small,
        dfk=dfk,
        df_resid=M * n - k_total,
    )
    _out.alpha = alpha  # type: ignore[attr-defined]
    return _out


def three_sls(
    equations: Dict[str, Tuple[str, List[str], List[str]]],
    data: pd.DataFrame,
    instruments: Optional[List[str]] = None,
    maxiter: int = 100,
    alpha: float = 0.05,
    dfk: bool = False,
    small: bool = False,
) -> SURResult:
    """
    Three-Stage Least Squares (3SLS).

    System estimator that accounts for both endogeneity and
    cross-equation error correlation.

    Equivalent to Stata's ``reg3`` and R's ``systemfit("3SLS")``.

    Parameters
    ----------
    equations : dict
        Mapping: eq_name -> (dep_var, exog_vars, endog_vars).
    data : pd.DataFrame
    instruments : list of str
        Full set of instruments (all exogenous variables in the system).
    maxiter : int, default 100
        Not used: the estimator is the two-step 3SLS of ``reg3``.
    alpha : float, default 0.05
    dfk : bool, default False
        Divide element ``(i, j)`` of the 2SLS residual covariance by
        ``sqrt((n - k_i)(n - k_j))`` instead of ``n`` (Stata
        ``reg3 ..., dfk``; R systemfit's default
        ``methodResidCov = "geomean"``). Coefficients and standard errors
        both change.
    small : bool, default False
        t statistics, p-values and intervals with ``M * n - sum(k_m)``
        degrees of freedom (``result.df_resid``), as Stata
        ``reg3 ..., small``. Coefficients and standard errors unchanged.

    Returns
    -------
    SURResult

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np, pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> n = 200
    >>> e1 = rng.normal(size=n)
    >>> df = pd.DataFrame({
    ...     "income": rng.normal(size=n),
    ...     "cost": rng.normal(size=n),
    ...     "weather": rng.normal(size=n),
    ... })
    >>> df["price"] = 0.5 * df["income"] - 0.3 * df["cost"] + e1
    >>> df["quantity"] = 1.0 - 0.5 * df["price"] + 0.3 * df["income"] + e1
    >>> df["qsupply"] = (0.5 + 0.4 * df["price"] + 0.2 * df["cost"]
    ...                  + rng.normal(size=n))
    >>> result = sp.three_sls(
    ...     equations={
    ...         'demand': ('quantity', ['income'], ['price']),
    ...         'supply': ('qsupply', ['cost'], ['price']),
    ...     },
    ...     data=df, instruments=['income', 'cost', 'weather'],
    ... )
    >>> result.method
    '3SLS'
    >>> result.n_equations
    2
    """
    dfk = _check_bool(dfk, "dfk")
    small = _check_bool(small, "small")
    eq_names = list(equations.keys())
    M = len(eq_names)

    # Collect all variables
    all_vars = set()
    for _, (dep, exog, endog) in equations.items():
        all_vars.add(dep)
        all_vars.update(exog)
        all_vars.update(endog)
    if instruments:
        all_vars.update(instruments)

    df = data.dropna(subset=list(all_vars))
    n = len(df)

    # Build instrument matrix
    if instruments is None:
        # Use all exogenous variables as instruments
        instrument_names = list(
            set().union(*[set(exog) for _, (_, exog, _) in equations.items()])
        )
    else:
        instrument_names = list(instruments)

    Z = np.column_stack([np.ones(n), df[instrument_names].values.astype(float)])
    Pz = Z @ np.linalg.solve(Z.T @ Z, Z.T)  # projection onto instruments

    # Stage 1: 2SLS for each equation
    Y_list, X_list, k_list, var_names_list = [], [], [], []
    beta_2sls = []
    resid_2sls = []

    for eq_name in eq_names:
        dep, exog, endog = equations[eq_name]
        y_eq = df[dep].values.astype(float)
        X_eq = np.column_stack(
            [np.ones(n)]
            + [df[v].values.astype(float) for v in exog]
            + [df[v].values.astype(float) for v in endog]
        )

        # Instrument endogenous variables
        X_hat = Pz @ X_eq

        b = np.linalg.lstsq(X_hat, y_eq, rcond=None)[0]
        beta_2sls.append(b)
        resid_2sls.append(y_eq - X_eq @ b)

        Y_list.append(y_eq)
        X_list.append(X_eq)
        k_list.append(X_eq.shape[1])
        var_names_list.append([INTERCEPT] + exog + endog)

    # Stage 2: Estimate Sigma from 2SLS residuals
    E = np.column_stack(resid_2sls)
    Sigma = _resid_cov(E, k_list, dfk)
    Sigma_inv = np.linalg.inv(Sigma)

    # Stage 3: GLS with instruments
    k_total = sum(k_list)
    X_hat_list = [Pz @ X for X in X_list]

    XtSX = np.zeros((k_total, k_total))
    XtSY = np.zeros(k_total)

    row_offset = 0
    for i in range(M):
        col_offset = 0
        for j in range(M):
            w = Sigma_inv[i, j]
            XtSX[
                row_offset : row_offset + k_list[i], col_offset : col_offset + k_list[j]
            ] = w * (X_hat_list[i].T @ X_list[j])
            col_offset += k_list[j]

        XtSY_i = np.zeros(k_list[i])
        for j in range(M):
            XtSY_i += Sigma_inv[i, j] * (X_hat_list[i].T @ Y_list[j])
        XtSY[row_offset : row_offset + k_list[i]] = XtSY_i
        row_offset += k_list[i]

    try:
        beta_all = np.linalg.solve(XtSX, XtSY)
        var_cov = np.linalg.inv(XtSX)
        se_all = np.sqrt(np.abs(np.diag(var_cov)))
    except np.linalg.LinAlgError:
        beta_all = np.concatenate(beta_2sls)
        var_cov = None
        se_all = np.full(k_total, np.nan)

    # Build equation results
    eq_results = {}
    offset = 0
    for m, eq_name in enumerate(eq_names):
        b_m = beta_all[offset : offset + k_list[m]]
        se_m = se_all[offset : offset + k_list[m]]
        resid_m = Y_list[m] - X_list[m] @ b_m
        tss = np.sum((Y_list[m] - Y_list[m].mean()) ** 2)
        rss = np.sum(resid_m**2)
        r2 = 1 - rss / tss if tss > 0 else 0

        eq_results[eq_name] = {
            "params": pd.Series(b_m, index=var_names_list[m]),
            "se": pd.Series(se_m, index=var_names_list[m]),
            "r2": r2,
            "dep_var": equations[eq_name][0],
        }
        offset += k_list[m]

    _out = SURResult(
        equations=eq_results,
        sigma=pd.DataFrame(Sigma, index=eq_names, columns=eq_names),
        params_all=beta_all,
        se_all=se_all,
        n_obs=n,
        n_equations=M,
        method="3SLS",
        breusch_pagan=None,
        var_cov=var_cov,
        small=small,
        dfk=dfk,
        df_resid=M * n - k_total,
    )
    _out.alpha = alpha  # type: ignore[attr-defined]
    return _out
