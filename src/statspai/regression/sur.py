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

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.linalg import block_diag

from .._deferred import stats
from .._result_serialize import ResultProtocolMixin
from ..core._call_record import records_call
from ..core._linalg import lstsq as _lstsq
from ..core._linalg import matrix_rank as _matrix_rank
from ..core._linalg import pinv as _pinv
from ..core._reframe import Frame, centred, joint_map
from ..core._term_names import INTERCEPT, aliased, aliased_frame
from ..exceptions import (
    ConvergenceFailure,
    ConvergenceWarning,
    DataInsufficient,
    IdentificationFailure,
    MethodIncompatibility,
    StatsPAIWarning,
    warn,
)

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
    ``DeprecationWarning``, until 1.54 at the earliest. A DataFrame built
    from these series is a plain pandas object and knows the new label
    only; ``result.tidy(stata_names=True)`` gives the coefficient table
    with Stata's labels.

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
        self._term_owner = (
            "sp.three_sls" if method in ("3SLS", "2SLS", "I3SLS") else "sp.sureg"
        )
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
        out: pd.DataFrame = aliased_frame(
            pd.DataFrame(self._var_cov, index=labels, columns=labels),
            self._term_aliases,
            self._term_owner,
        )
        return out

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

    def conf_int(self, alpha: Optional[float] = None) -> pd.DataFrame:
        """Confidence limits of :attr:`params` at level ``1 - alpha``.

        ``alpha`` defaults to that of the fit. Normal, or t with
        :attr:`df_resid` degrees of freedom under ``small=True``.
        """
        a = float(getattr(self, "alpha", 0.05)) if alpha is None else float(alpha)
        if not 0 < a < 1:
            raise MethodIncompatibility(
                f"conf_int: alpha must be in (0, 1); got {alpha!r}.",
                recovery_hint="alpha=0.05 gives 95% limits.",
            )
        half = float(self._reference().ppf(1 - a / 2)) * self.std_errors
        return pd.DataFrame(
            {f"{a / 2:.3f}": self.params - half, f"{1 - a / 2:.3f}": self.params + half}
        )

    def tidy(
        self, conf_level: Optional[float] = None, stata_names: bool = False
    ) -> pd.DataFrame:
        """Coefficient table with the columns ``term, estimate, std_error,
        statistic, p_value, conf_low, conf_high``.

        Parameters
        ----------
        conf_level : float, optional
            Level of the interval; by default that of the fit.
        stata_names : bool, default False
            ``True`` writes the constants as Stata's ``sureg`` / ``reg3``
            do, ``demand:_cons`` instead of ``demand:Intercept``.
        """
        table: pd.DataFrame = super().tidy(conf_level=conf_level)
        if stata_names:
            retired = {new: old for old, new in self._term_aliases.items()}
            table["term"] = [retired.get(t, t) for t in table["term"]]
        return table

    @property
    def data_info(self) -> Dict[str, Any]:
        # z / chi2 unless small=True (Stata sureg / reg3): sp.test and
        # sp.lincom read the reference distribution from here
        info: Dict[str, Any] = {"nobs": self.n_obs, "n_equations": self.n_equations}
        if self.small:
            info["df_resid"] = self.df_resid
        else:
            info["inference"] = "z"
        if self._var_cov is not None:
            info["var_cov"] = self._var_cov
        return info

    @property
    def model_info(self) -> Dict[str, Any]:
        return {
            "model_type": f"System ({self.method})",
            "method": self.method,
            "small": self.small,
            "dfk": self.dfk,
            "df_resid": self.df_resid,
            "constraints": list(getattr(self, "constraints", []) or []),
            "omitted": list(getattr(self, "omitted", []) or []),
            **getattr(self, "iteration", {}),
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


def _sigma_settled(new: np.ndarray, old: np.ndarray, tol: float) -> bool:
    """Whether the residual covariance stopped moving, in correlation units.

    The change of element ``(i, j)`` is divided by ``sd_i sd_j``. An absolute
    rule depends on the units of the outcomes: with outcomes of order 1e-5
    the first change was already below ``tol``, and ``method='iterative'``
    returned the two-step estimate.
    """
    sd = np.sqrt(np.diag(new))
    return bool(np.all(np.abs(new - old) <= tol * np.outer(sd, sd)))


def _is_number(value: Any) -> bool:
    """A finite real number (not a truth value)."""
    return (
        isinstance(value, (int, float, np.integer, np.floating))
        and not isinstance(value, bool)
        and bool(np.isfinite(value))
    )


def _equation_scale(Y_list: List[np.ndarray], Sigma: np.ndarray) -> np.ndarray:
    """The larger of the outcome's and the residuals' standard deviation."""
    spread = np.array([float(np.std(y)) for y in Y_list])
    return np.asarray(np.maximum(spread, np.sqrt(np.diag(Sigma))))


def _check_iterate(Sigma: np.ndarray, start: np.ndarray, eq_names: List[str]) -> None:
    """Refuse an iterated 3SLS that runs away or whose equations merge.

    ``start`` is the scale of each equation: the larger of the standard
    deviations of its outcome and of its first-step residuals. In simulated
    systems with instruments from strong to very weak, iterations that settled
    ended with residuals below fifteen times it. The others went past a thousand
    times it and on to 1e100, the coefficients of one equation with them;
    ``reg3, ireg3`` prints such numbers when it reaches ``iterate()``.

    The criterion of iterated 3SLS falls without bound as the residual
    covariance becomes singular. When one equation contains every variable of
    another, the iteration can turn it into the other equation solved for its
    own outcome; ``reg3, ireg3`` and ``systemfit`` then report that equation
    twice, with digits that depend on the iteration they stop at.
    """
    sd = np.sqrt(np.diag(Sigma))
    if not np.all(sd <= 1e3 * start):
        far = eq_names[int(np.nanargmax(np.nan_to_num(sd / start, nan=np.inf)))]
        raise ConvergenceFailure(
            f"three_sls: method='iterative' diverges. The residuals of equation "
            f"{far!r} have grown to more than 1,000 times the standard "
            "deviation of its outcome, so there is no iterated estimate.",
            recovery_hint="Use method='3sls'. Iteration runs away when the "
            "instruments identify an equation weakly.",
            diagnostics={"equation": far},
        )
    corr = Sigma / np.outer(sd, sd)
    if float(np.linalg.eigvalsh(corr)[0]) > 1e-7:
        return
    off = np.abs(np.triu(corr, k=1))
    i, j = np.unravel_index(int(np.argmax(off)), off.shape)
    raise IdentificationFailure(
        "three_sls: method='iterative' drove the residual covariance to a "
        f"singular matrix (equations {eq_names[i]!r} and {eq_names[j]!r}: "
        f"correlation {corr[i, j]:.8f}). The equations have become linear "
        "combinations of one another and are not separate estimates.",
        recovery_hint="Use method='3sls', or restrict the system so that no "
        "equation contains every variable of another.",
        diagnostics={"equations": [eq_names[i], eq_names[j]]},
    )


def _warn_not_settled(maxiter: int, caller: str = "sureg") -> None:
    warn(
        ConvergenceWarning,
        f"{caller}: the residual covariance did not settle in {maxiter} "
        "iterations; the estimates are the last iterate.",
        recovery_hint="Raise maxiter=, or loosen tol=."
        + (
            " If they still move, report method='3sls'."
            if caller == "three_sls"
            else ""
        ),
        diagnostics={"maxiter": maxiter},
        stacklevel=4,
    )


def _constraint_matrix(
    constraints: Sequence[str], names: List[str], caller: str = "sureg"
) -> Tuple[np.ndarray, np.ndarray]:
    """Linear constraints ``R b = q`` over the stacked coefficients.

    Each constraint is a string over the names ``eq:var`` (or Stata's
    ``[eq]var``), parsed as ``sp.test`` parses a restriction, e.g.
    ``"[demand]price = [supply]price"``.
    """
    from ..postestimation.hypothesis import _parse_hypothesis

    for text in constraints:
        if not isinstance(text, str) or "=" not in text:
            raise MethodIncompatibility(
                f"{caller}: constraint {text!r} must be a string 'lhs = rhs'.",
                recovery_hint="E.g. '[eq1]x = [eq2]x' or 'eq1:x + eq1:z = 1'.",
            )
    R, q = _parse_hypothesis(
        list(constraints), pd.Series(np.zeros(len(names)), index=names)
    )
    R = np.atleast_2d(np.asarray(R, dtype=float))
    q = np.asarray(q, dtype=float).reshape(-1)
    if _matrix_rank(R) < R.shape[0]:
        raise MethodIncompatibility(
            f"{caller}: the constraints are linearly dependent.",
            recovery_hint="Drop the redundant constraint.",
        )
    return R, q


def _constrained_gls(
    A: np.ndarray, c: np.ndarray, R: np.ndarray, q: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Minimise ``b'A b - 2 c'b`` subject to ``R b = q``; return the
    solution and ``N (N'AN)^{-1} N'`` with ``N`` a basis of null(R) (the
    restricted covariance when ``A`` is the GLS information)."""
    b_p = _lstsq(R, q, rcond=None)[0]
    _, sv, vt = np.linalg.svd(R)
    N = vt[R.shape[0] :].T
    NAN = N.T @ A @ N
    gamma = np.linalg.solve(NAN, N.T @ (c - A @ b_p))
    V = N @ np.linalg.inv(NAN) @ N.T
    return b_p + N @ gamma, V


def _centre_system(
    X_list: Sequence[np.ndarray],
) -> Tuple[List[np.ndarray], Optional[np.ndarray]]:
    """Columns far from zero centred, equation by equation.

    A constraint across equations mixes such a column (a calendar year) with
    the constants, and the normal equations lose its digits. Returns the
    designs and ``T`` with ``b = T @ b_fitted``, None when nothing changed;
    ``R b = q`` is then ``(R @ T) b_fitted = q``.
    """
    frames = [centred(X) for X in X_list]
    at = np.cumsum([0] + [X.shape[1] for X in X_list])
    T = joint_map(int(at[-1]), list(zip(at.tolist(), frames)))
    return [f.Z for f in frames], T


def _uncentre(
    result: "SURResult", T: Optional[np.ndarray], V: Optional[np.ndarray] = None
) -> None:
    """Coefficients and covariance of ``result`` for the columns as given, in
    place. ``V`` is the covariance when the result does not carry one."""
    if T is None:
        return
    result.params_all = T @ result.params_all
    if result._var_cov is not None:
        V = result._var_cov = T @ result._var_cov @ T.T
    elif V is not None:
        V = T @ V @ T.T
    if V is not None:
        result.se_all = np.sqrt(np.abs(np.diag(V)))
    at = 0
    for eq in result.equations.values():
        span = slice(at, at + len(eq["params"]))
        eq["params"] = pd.Series(result.params_all[span], index=eq["params"].index)
        eq["se"] = pd.Series(result.se_all[span], index=eq["se"].index)
        at = span.stop


def _system_info(
    X_list: List[np.ndarray],
    Y_list: List[np.ndarray],
    W: np.ndarray,
    Z_list: Optional[List[np.ndarray]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """``A = X'(W kron I)X`` and ``c = X'(W kron I)Y`` of the stacked system
    (``Z_list`` replaces the left-hand ``X`` for 3SLS)."""
    Zs = Z_list if Z_list is not None else X_list
    k = [X.shape[1] for X in X_list]
    off = np.concatenate([[0], np.cumsum(k)])
    A = np.zeros((off[-1], off[-1]))
    c = np.zeros(off[-1])
    for i in range(len(X_list)):
        for j in range(len(X_list)):
            A[off[i] : off[i + 1], off[j] : off[j + 1]] = W[i, j] * (
                Zs[i].T @ X_list[j]
            )
            c[off[i] : off[i + 1]] += W[i, j] * (Zs[i].T @ Y_list[j])
    return A, c


def _check_bool(value: Any, name: str) -> bool:
    if not isinstance(value, (bool, np.bool_)):
        raise MethodIncompatibility(
            f"{name}= must be True or False, got {value!r}.",
            recovery_hint=f"Pass {name}=True or {name}=False.",
        )
    return bool(value)


@records_call("sureg")
def sureg(
    equations: Dict[str, Tuple[str, List[str]]],
    data: pd.DataFrame,
    method: str = "fgls",
    maxiter: int = 100,
    tol: float = 1e-8,
    alpha: float = 0.05,
    dfk: bool = False,
    small: Optional[bool] = None,
    constraints: Optional[Sequence[str]] = None,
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
    small : bool, optional
        Report t statistics, p-values and intervals with
        ``M * n - sum(k_m)`` degrees of freedom (``result.df_resid``),
        as Stata ``sureg ..., small``. Coefficients and standard errors
        are unchanged. The default is Stata's: ``False`` (normal) for
        ``'fgls'`` and ``'iterative'``, ``True`` for ``'ols'`` (``reg3 ...,
        ols``). Before 1.62 ``'ols'`` was normal too; ``small=False``
        gives that.
    constraints : list of str, optional
        Linear constraints on the coefficients, within or across
        equations, as Stata's ``constraint define`` + ``sureg ...,
        constraints()``: ``"[demand]price = [supply]price"`` (or
        ``"demand:price = supply:price"``), ``"[y3]x2 + [y3]x3 = 0.1"``;
        the constant is ``_cons``. As in Stata the first-step
        (equation-by-equation OLS) estimates that give the residual
        covariance are constrained too, and the covariance of the
        constrained estimates is that of the GLS fit on the constraint
        space. Not with ``method='ols'``.

    Returns
    -------
    SURResult
        ``result.vcov`` is the joint covariance of all coefficients
        (Stata ``e(V)``), labelled ``equation:variable``; ``sp.test`` /
        ``sp.lincom`` use it for cross-equation hypotheses such as
        ``sp.test(result, ["[y1]x1 = [y2]x1", "[y1]x1 = [y3]x1"])`` (chi2,
        or F under ``small=True``). Each constant is labelled
        ``equation:Intercept``; Stata writes ``equation:_cons``.
        ``result.tidy(stata_names=True)`` is the coefficient table with
        Stata's labels.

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
    small = method == "ols" if small is None else _check_bool(small, "small")
    if method not in ("ols", "fgls", "iterative"):
        # any other string used to run the two-step estimator
        raise MethodIncompatibility(
            f"sureg: method={method!r} is not recognised.",
            recovery_hint="Use 'ols', 'fgls' or 'iterative' (Stata's isure).",
            diagnostics={"method": method, "valid": ["ols", "fgls", "iterative"]},
        )
    eq_names = list(equations.keys())
    M = len(eq_names)

    # Build equation-specific data
    all_vars = set()
    for eq_name, (dep, indep) in equations.items():
        all_vars.add(dep)
        all_vars.update(indep)

    df = data.dropna(subset=list(all_vars))
    n = len(df)

    # A dependent regressor leaves the system singular: the coefficients
    # silently fell back to equation-by-equation OLS and every standard
    # error of every equation was NaN. Omitted with a note, as Stata does.
    from ..core._collinear import drop_collinear_names

    omitted_all: List[Dict[str, str]] = []
    kept_equations: Dict[str, Tuple[str, List[str]]] = {}
    for eq_name, (dep, indep) in equations.items():
        kept, omitted = drop_collinear_names(
            df, list(indep), f"sureg (equation {eq_name!r})", stacklevel=5
        )
        kept_equations[eq_name] = (dep, kept)
        omitted_all += [
            {**o, "variable": f"{eq_name}:{o['variable']}"} for o in omitted
        ]
    equations = kept_equations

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
    X_list, T = _centre_system(X_list)
    if constraints:
        if isinstance(constraints, str):
            constraints = [constraints]
        if method not in ("fgls", "iterative"):
            raise MethodIncompatibility(
                "sureg: constraints= apply with method='fgls' or 'iterative'.",
            )
        names = [f"{eq}:{v}" for eq, vs in zip(eq_names, var_names_list) for v in vs]
        R_c, q_c = _constraint_matrix(list(constraints), names)
        if T is not None:
            R_c = R_c @ T
        fit = _sureg_constrained(
            equations,
            eq_names,
            X_list,
            Y_list,
            k_list,
            var_names_list,
            R_c,
            q_c,
            list(constraints),
            method,
            maxiter,
            tol,
            alpha,
            dfk,
            small,
            n,
        )
        fit.omitted = omitted_all  # type: ignore[attr-defined]
        _uncentre(fit, T)
        return fit

    # Step 1: OLS for each equation
    beta_ols = []
    resid_ols = []
    for m in range(M):
        b = _lstsq(X_list[m], Y_list[m], rcond=None)[0]
        beta_ols.append(b)
        resid_ols.append(Y_list[m] - X_list[m] @ b)

    # Estimate cross-equation covariance
    E = np.column_stack(resid_ols)  # n x M
    Sigma = _resid_cov(E, k_list, dfk)  # M x M

    var_cov: Optional[np.ndarray] = None  # equation-by-equation OLS has none
    var_ols: Optional[np.ndarray] = None
    if method == "ols":
        # Just return OLS results
        beta_all = np.concatenate(beta_ols)
        # SE from OLS
        blocks = []
        for m in range(M):
            sigma2 = np.sum(resid_ols[m] ** 2) / (n - k_list[m])
            blocks.append(sigma2 * np.linalg.inv(X_list[m].T @ X_list[m]))
        var_ols = block_diag(*blocks)
        se_all = np.sqrt(np.diag(var_ols))
    else:
        # FGLS / SUR
        try:
            Sigma_inv = np.linalg.inv(Sigma)
        except np.linalg.LinAlgError:
            Sigma_inv = _pinv(Sigma)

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
                settled = _sigma_settled(Sigma_new, Sigma, tol)
                Sigma = Sigma_new
                Sigma_inv = np.linalg.inv(Sigma)
                if settled:
                    break
        else:
            if method == "iterative":
                _warn_not_settled(maxiter)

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
    _out.omitted = omitted_all  # type: ignore[attr-defined]
    _uncentre(_out, T, var_ols)
    return _out


def _equation_results(
    equations: Dict[str, Any],
    eq_names: List[str],
    X_list: List[np.ndarray],
    Y_list: List[np.ndarray],
    k_list: List[int],
    var_names_list: List[List[str]],
    beta_all: np.ndarray,
    se_all: np.ndarray,
) -> Dict[str, Dict[str, Any]]:
    eq_results = {}
    offset = 0
    for m, eq_name in enumerate(eq_names):
        b_m = beta_all[offset : offset + k_list[m]]
        se_m = se_all[offset : offset + k_list[m]]
        resid_m = Y_list[m] - X_list[m] @ b_m
        tss = np.sum((Y_list[m] - Y_list[m].mean()) ** 2)
        rss = np.sum(resid_m**2)
        eq_results[eq_name] = {
            "params": pd.Series(b_m, index=var_names_list[m]),
            "se": pd.Series(se_m, index=var_names_list[m]),
            "r2": 1 - rss / tss if tss > 0 else 0,
            "dep_var": equations[eq_name][0],
        }
        offset += k_list[m]
    return eq_results


def _sureg_constrained(
    equations: Dict[str, Any],
    eq_names: List[str],
    X_list: List[np.ndarray],
    Y_list: List[np.ndarray],
    k_list: List[int],
    var_names_list: List[List[str]],
    R: np.ndarray,
    q: np.ndarray,
    constraints: List[str],
    method: str,
    maxiter: int,
    tol: float,
    alpha: float,
    dfk: bool,
    small: bool,
    n: int,
    Z_list: Optional[List[np.ndarray]] = None,
) -> SURResult:
    """SUR under ``R b = q`` (Stata ``sureg ..., constraints()``); with
    ``Z_list``, the regressors projected on the instruments, 3SLS or 2SLS
    (``reg3 ..., constraints()``)."""
    M = len(eq_names)
    k_total = sum(k_list)
    off = np.concatenate([[0], np.cumsum(k_list)])
    three = Z_list is not None
    n_iter, settled = 0, False

    def resid(b: np.ndarray) -> np.ndarray:
        return np.column_stack(
            [Y_list[m] - X_list[m] @ b[off[m] : off[m + 1]] for m in range(M)]
        )

    # step 1: constrained OLS of the stacked system. Stata primes the error
    # covariance with I, which dfk divides elementwise by (n - k_i): the
    # first-step weights are then diag(n - k_i) (it matters only because
    # the constraints tie the equations together).
    W0 = np.diag(n - np.asarray(k_list, dtype=float)) if dfk else np.eye(M)
    A, c = _system_info(X_list, Y_list, W0, Z_list)
    b, _ = _constrained_gls(A, c, R, q)
    Sigma = _resid_cov(resid(b), k_list, dfk)
    Sigma_first = Sigma
    start = _equation_scale(Y_list, Sigma)
    for _ in range(maxiter if method == "iterative" else 1):
        if method == "2sls":  # no weight across equations
            W = np.diag(1.0 / np.diag(Sigma))
        else:
            W = np.linalg.inv(Sigma)
        A, c = _system_info(X_list, Y_list, W, Z_list)
        b, V = _constrained_gls(A, c, R, q)
        if method != "iterative":
            break
        n_iter += 1
        Sigma_new = _resid_cov(resid(b), k_list, dfk)
        settled = _sigma_settled(Sigma_new, Sigma, tol)
        Sigma = Sigma_new
        if three:
            _check_iterate(Sigma, start, eq_names)
        if settled:
            A, c = _system_info(X_list, Y_list, np.linalg.inv(Sigma), Z_list)
            b, V = _constrained_gls(A, c, R, q)
            break
    else:
        if method == "iterative":
            _warn_not_settled(maxiter, "three_sls" if three else "sureg")
    se = np.sqrt(np.clip(np.diag(V), 0.0, None))
    # Stata's e(chi2_bp): the first-step residuals for the two-step
    # estimator, the last iterate under isure
    Sigma_bp = Sigma if method == "iterative" else Sigma_first
    sd = np.sqrt(np.diag(Sigma_bp))
    Rc = Sigma_bp / np.outer(sd, sd)
    bp_stat = n * np.sum(np.triu(Rc, k=1) ** 2)
    bp_df = M * (M - 1) // 2
    out = SURResult(
        equations=_equation_results(
            equations, eq_names, X_list, Y_list, k_list, var_names_list, b, se
        ),
        sigma=pd.DataFrame(Sigma, index=eq_names, columns=eq_names),
        params_all=b,
        se_all=se,
        n_obs=n,
        n_equations=M,
        method="I3SLS" if three and method == "iterative" else method.upper(),
        breusch_pagan={
            "chi2": bp_stat,
            "df": bp_df,
            "p_value": stats.chi2.sf(bp_stat, bp_df) if bp_df > 0 else np.nan,
        },
        var_cov=V,
        small=small,
        dfk=dfk,
        df_resid=M * n - k_total,
    )
    out.alpha = alpha  # type: ignore[attr-defined]
    out.constraints = constraints  # type: ignore[attr-defined]
    if three and method == "iterative":
        out.iteration = {  # type: ignore[attr-defined]
            "n_iter": n_iter,
            "converged": settled,
        }
    return out


def three_sls(
    equations: Dict[str, Tuple[str, List[str], List[str]]],
    data: pd.DataFrame,
    instruments: Optional[List[str]] = None,
    maxiter: int = 100,
    alpha: float = 0.05,
    dfk: bool = False,
    small: bool = False,
    method: str = "3sls",
    constraints: Optional[Sequence[str]] = None,
    tol: float = 1e-8,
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
        With ``method='iterative'``, the largest number of three-stage steps;
        ``1`` is the two-step estimate (Stata ``iterate()``, R systemfit
        ``maxit``). The other methods do not iterate, and warn when it is set.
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
    method : {'3sls', '2sls', 'iterative'}, default '3sls'
        ``'3sls'`` weights the system once, with the residual covariance of
        the 2SLS estimates. ``'iterative'`` recomputes that covariance from
        the 3SLS residuals and repeats until it settles: Stata's
        ``reg3 ..., ireg3``, R ``systemfit("3SLS", maxit = )``. It is not
        full-information maximum likelihood. With weak instruments the
        iteration can run away (``ConvergenceFailure``), and if one equation
        contains every variable of another it can turn the two into the same
        equation (``IdentificationFailure``); Stata and R print such numbers.
        ``'2sls'`` is Stata's ``reg3 ..., 2sls``: equation-by-equation
        two-stage least squares reported as one system, with a block-
        diagonal covariance (each equation's ``sigma_ii (Xhat'Xhat)^-1``;
        Stata's ``e(V)`` has zero cross-equation blocks). Stata turns
        ``dfk`` and ``small`` on by default for ``2sls``; pass
        ``dfk=True, small=True`` to reproduce ``reg3, 2sls`` (then each
        equation's standard errors equal ``ivregress 2sls ..., small``).
    constraints : list of str, optional
        Linear constraints on the coefficients, within or across
        equations, as Stata's ``reg3 ..., constraints()``; written as for
        ``sp.sureg``: ``"[demand]price = [supply]price"`` or
        ``"demand:price = supply:price"``. As in Stata the first-step 2SLS
        estimates that give the residual covariance are constrained too.
    tol : float, default 1e-8
        With ``method='iterative'``: stop when no element of the residual
        covariance moves by more than ``tol``, in correlation units.

    Returns
    -------
    SURResult
        With ``method='iterative'``, ``result.model_info`` has the number of
        steps, ``n_iter``, and ``converged``.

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
    if method not in ("3sls", "2sls", "iterative"):
        raise MethodIncompatibility(
            "three_sls: method must be '3sls', '2sls' or 'iterative', got "
            f"{method!r}.",
            recovery_hint="'iterative' is Stata's reg3 ..., ireg3.",
        )
    if method == "iterative":
        # as numbers first: None, nan and text would fail in the comparison
        if not _is_number(maxiter) or maxiter < 1 or maxiter != int(maxiter):
            raise MethodIncompatibility(
                f"three_sls: maxiter must be a positive integer, got {maxiter!r}."
            )
        if not _is_number(tol) or tol < 0:
            raise MethodIncompatibility(
                "three_sls: tol must be a finite number that is not negative, "
                f"got {tol!r}."
            )
    elif maxiter != 100 or tol != 1e-8:
        warn(
            StatsPAIWarning,
            f"three_sls: maxiter= and tol= have no effect with method={method!r}, "
            "which does not iterate.",
            recovery_hint="Pass method='iterative' for iterated 3SLS "
            "(Stata reg3 ..., ireg3).",
            diagnostics={"method": method, "maxiter": maxiter, "tol": tol},
            stacklevel=3,
        )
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
            dict.fromkeys(v for _, exog, _ in equations.values() for v in exog)
        )
    else:
        instrument_names = list(dict.fromkeys(instruments))

    # A dependent column left the system singular: arbitrary coefficients
    # with NaN standard errors. Omitted with a note, as reg3 does.
    from ..core._collinear import drop_collinear_names, independent_columns

    instrument_names, _ = drop_collinear_names(
        df, instrument_names, "three_sls (instruments)", stacklevel=5
    )
    system: Dict[str, Tuple[str, List[str], List[str]]] = {}
    for eq_name, (dep, exog, endog) in equations.items():
        kept, _ = drop_collinear_names(
            df,
            [*endog, *exog],
            f"three_sls (equation {eq_name!r})",
            stacklevel=5,
        )
        system[eq_name] = (
            dep,
            [v for v in exog if v in kept],
            [v for v in endog if v in kept],
        )
    equations = system

    Z = np.column_stack([np.ones(n), df[instrument_names].values.astype(float)])
    Z = centred(Z).Z
    ZtZ = Z.T @ Z

    def project(X: np.ndarray) -> np.ndarray:  # onto the instruments
        out: np.ndarray = Z @ np.linalg.solve(ZtZ, Z.T @ X)
        return out

    # Stage 1: 2SLS for each equation
    Y_list, X_list, k_list, var_names_list = [], [], [], []
    beta_2sls = []
    resid_2sls = []
    frames: List[Frame] = []  # columns far from zero centred, see _centre_system

    for eq_name in eq_names:
        dep, exog, endog = equations[eq_name]
        y_eq = df[dep].values.astype(float)
        X_eq = np.column_stack(
            [np.ones(n)]
            + [df[v].values.astype(float) for v in exog]
            + [df[v].values.astype(float) for v in endog]
        )

        frames.append(centred(X_eq))
        X_eq = frames[-1].Z
        # Instrument endogenous variables
        X_hat = project(X_eq)
        labels = [INTERCEPT] + exog + endog
        lost = independent_columns(X_hat, labels)[1]
        if lost:
            absent = [v for v in exog if v not in instrument_names]
            raise IdentificationFailure(
                f"three_sls: equation {eq_name!r} is not identified: its "
                f"{len(labels)} coefficients need as many instruments, and the "
                f"projection of {lost[0]['variable']!r} on the instruments is "
                f"{lost[0]['reason']}.",
                recovery_hint=(
                    f"instruments= is the full list; add the exogenous "
                    f"regressors {absent} to it."
                    if absent
                    else "Add an excluded instrument, or drop a regressor."
                ),
                diagnostics={"equation": eq_name, "instruments": instrument_names},
            )

        b = _lstsq(X_hat, y_eq, rcond=None)[0]
        beta_2sls.append(b)
        resid_2sls.append(y_eq - X_eq @ b)

        Y_list.append(y_eq)
        X_list.append(X_eq)
        k_list.append(X_eq.shape[1])
        var_names_list.append([INTERCEPT] + exog + endog)

    at = np.cumsum([0] + k_list)
    T = joint_map(int(at[-1]), list(zip(at.tolist(), frames)))
    if constraints:
        if isinstance(constraints, str):
            constraints = [constraints]
        names = [f"{eq}:{v}" for eq, vs in zip(eq_names, var_names_list) for v in vs]
        R_c, q_c = _constraint_matrix(list(constraints), names, "three_sls")
        if T is not None:
            R_c = R_c @ T
        _fit = _sureg_constrained(
            equations,
            eq_names,
            X_list,
            Y_list,
            k_list,
            var_names_list,
            R_c,
            q_c,
            list(constraints),
            method,
            int(maxiter) if method == "iterative" else 1,
            tol,
            alpha,
            dfk,
            small,
            n,
            Z_list=[project(X) for X in X_list],
        )
        _uncentre(_fit, T)
        return _fit

    # Stage 2: Estimate Sigma from 2SLS residuals
    E = np.column_stack(resid_2sls)
    Sigma = _resid_cov(E, k_list, dfk)
    Sigma_inv = np.linalg.inv(Sigma)

    # Stage 3: GLS with instruments
    k_total = sum(k_list)
    X_hat_list = [project(X) for X in X_list]
    if method == "2sls":
        blocks = [
            Sigma[m, m] * np.linalg.inv(X_hat_list[m].T @ X_hat_list[m])
            for m in range(M)
        ]
        var_cov_2 = np.zeros((k_total, k_total))
        off = np.concatenate([[0], np.cumsum(k_list)])
        for m in range(M):
            var_cov_2[off[m] : off[m + 1], off[m] : off[m + 1]] = blocks[m]
        b_2 = np.concatenate(beta_2sls)
        _two = SURResult(
            equations=_equation_results(
                equations,
                eq_names,
                X_list,
                Y_list,
                k_list,
                var_names_list,
                b_2,
                np.sqrt(np.diag(var_cov_2)),
            ),
            sigma=pd.DataFrame(Sigma, index=eq_names, columns=eq_names),
            params_all=b_2,
            se_all=np.sqrt(np.diag(var_cov_2)),
            n_obs=n,
            n_equations=M,
            method="2SLS",
            breusch_pagan=None,
            var_cov=var_cov_2,
            small=small,
            dfk=dfk,
            df_resid=M * n - k_total,
        )
        _two.alpha = alpha  # type: ignore[attr-defined]
        _uncentre(_two, T)
        return _two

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

    iteration: Dict[str, Any] = {}
    if method == "iterative":
        cuts = np.cumsum(k_list)[:-1]
        n_iter = 1
        start = _equation_scale(Y_list, Sigma)
        while True:
            E = np.column_stack(
                [y - X @ b for y, X, b in zip(Y_list, X_list, np.split(beta_all, cuts))]
            )
            Sigma_new = _resid_cov(E, k_list, dfk)
            settled = _sigma_settled(Sigma_new, Sigma, tol)
            Sigma = Sigma_new
            _check_iterate(Sigma, start, eq_names)
            if settled or n_iter >= maxiter:
                break
            XtSX, XtSY = _system_info(X_list, Y_list, np.linalg.inv(Sigma), X_hat_list)
            beta_all = np.linalg.solve(XtSX, XtSY)
            var_cov = np.linalg.inv(XtSX)
            se_all = np.sqrt(np.abs(np.diag(var_cov)))
            n_iter += 1
        if not settled:
            _warn_not_settled(int(maxiter), "three_sls")
        iteration = {"n_iter": n_iter, "converged": settled}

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
        method="I3SLS" if method == "iterative" else "3SLS",
        breusch_pagan=None,
        var_cov=var_cov,
        small=small,
        dfk=dfk,
        df_resid=M * n - k_total,
    )
    _out.alpha = alpha  # type: ignore[attr-defined]
    _out.iteration = iteration  # type: ignore[attr-defined]
    _uncentre(_out, T)
    return _out
