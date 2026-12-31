"""Recentered Influence Function (RIF) regression and decomposition
(Firpo, Fortin & Lemieux, *Econometrica* 2009).

The RIF of a distributional statistic ``ν(F)`` evaluated at observation
``y_i`` is

    RIF(y_i; ν, F) = ν(F) + IF(y_i; ν, F)

where ``IF`` is the (classical) influence function.

**RIF-OLS** regresses RIF values on ``X`` to estimate the *unconditional
quantile partial effect* (UQPE) — how a small shift in ``X`` affects the
quantile of the unconditional distribution, not the conditional distribution.

**RIF-Oaxaca-Blinder** decomposes the between-group difference in ``ν`` into
explained (covariate endowment) and unexplained (coefficient) components at
any chosen distributional statistic, not just the mean.

Supported statistics: ``quantile(τ)``, ``variance``, ``gini``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar, Literal, Tuple

import numpy as np
import pandas as pd

from .._deferred import stats as sp_stats
from .._result_serialize import ResultProtocolMixin
from ..core._linalg import lstsq as _lstsq
from ._common import influence_function as _influence_function
from ._results import DecompResultMixin

StatisticKind = Literal[
    "quantile",
    "mean",
    "variance",
    "std",
    "log_var",
    "iqr",
    "gini",
    "theil_t",
    "theil_l",
    "atkinson",
]


# --------------------------------------------------------------------- #
#  Influence function construction
# --------------------------------------------------------------------- #


def _kernel_density_at(y: np.ndarray, point: float, bw: str = "silverman") -> float:
    """Kernel density estimate at a single point (kept for backward
    compatibility; prefer ``_common.influence_function`` for new code)."""
    try:
        kde = sp_stats.gaussian_kde(y, bw_method=bw)
        # ``kde(point)`` returns a length-1 array; index it before ``float()``
        # to avoid the NumPy 1.25 ndim>0→scalar DeprecationWarning (the value
        # is unchanged — it is the same single element ``float()`` would pull).
        return float(np.asarray(kde(point)).ravel()[0])
    except Exception as exc:
        from ..core._fallback import warn_fallback

        warn_fallback(
            "RIF kernel density (scipy gaussian_kde)",
            exc,
            "using a Gaussian kernel with a rule-of-thumb bandwidth",
        )
        # fallback: rule-of-thumb Gaussian kernel density
        h = 1.06 * y.std() * len(y) ** (-0.2)
        return float(
            np.mean(np.exp(-0.5 * ((y - point) / h) ** 2)) / (h * np.sqrt(2 * np.pi))
        )


def rif_values(
    y: np.ndarray,
    statistic: StatisticKind = "quantile",
    tau: float = 0.5,
    quantile_convention: Literal[
        "statspai", "dineq", "rifreg", "rifhdreg"
    ] = "rifhdreg",
) -> np.ndarray:
    """Compute the RIF of each observation.

    Delegates to :func:`statspai.decomposition._common.influence_function`,
    which is the canonical implementation shared with the FFL two-step
    decomposition. Supported statistics (expanded in this release):

        ``quantile`` (with ``tau``), ``mean``, ``variance``, ``std``,
        ``log_var``, ``iqr``, ``gini``, ``theil_t``, ``theil_l``,
        ``atkinson`` (ε = 1).

    Parameters
    ----------
    y : (n,) array
    statistic : str
    tau : float
        Quantile level (only used when ``statistic="quantile"``).
    quantile_convention : {"statspai", "dineq", "rifreg", "rifhdreg"}
        Quantile RIF convention, the same default as :func:`rifreg`.
        ``"statspai"`` is the historical empirical-CDF/Silverman path; ``"dineq"`` mirrors the R
        ``dineq::rif`` convention (Hmisc type-7 quantile, R ``bw.nrd0``
        Gaussian density, and ``I(y < q)``); ``"rifreg"`` mirrors R
        ``rifreg::rifreg`` (the same with ``I(y <= q)``); ``"rifhdreg"``
        mirrors Stata ``rifhdreg`` / ``rifvar`` (Stata's percentile, an exact
        Gaussian kernel sum with the plug-in bandwidth
        ``1.3643 (4 pi)^(-1/10) min(sd, IQR/1.349) n^(-1/5)``, ``I(y < q)``).

        .. versionchanged:: 1.64.0
           The default was ``"statspai"``.
    """
    y = np.asarray(y, dtype=float).ravel()
    return _influence_function(
        y,
        statistic,
        tau=tau,
        w=None,
        quantile_convention=quantile_convention,
    )


# --------------------------------------------------------------------- #
#  RIF-OLS
# --------------------------------------------------------------------- #


@dataclass
class RIFResult(DecompResultMixin, ResultProtocolMixin):
    method_name: ClassVar[str] = "RIF Regression"
    bib_keys: ClassVar[Tuple[str, ...]] = (
        "firpo2009unconditional",
        "riosavila2020rif",
    )

    params: pd.Series
    std_errors: pd.Series
    statistic: str
    tau: float
    nobs: int
    quantile_convention: str = "statspai"

    @property
    def df_resid(self) -> int:
        """Residual degrees of freedom of the RIF regression, ``N - K``."""
        return int(self.nobs) - len(self.params)

    @property
    def tvalues(self) -> pd.Series:
        """Coefficients over standard errors (``nan`` where the SE is zero)."""
        se = self.std_errors.where(self.std_errors > 0)
        return self.params / se

    @property
    def pvalues(self) -> pd.Series:
        """Two-sided p-values under t(N - K), as Stata ``rifhdreg`` prints."""
        t = self.tvalues.to_numpy(dtype=float)
        return pd.Series(
            2 * sp_stats.t.sf(np.abs(t), self.df_resid), index=self.params.index
        )

    def conf_int(self, alpha: float = 0.05) -> pd.DataFrame:
        """Confidence limits at level ``1 - alpha`` under t(N - K)."""
        half = float(sp_stats.t.ppf(1 - alpha / 2, self.df_resid)) * self.std_errors
        return pd.DataFrame({"lower": self.params - half, "upper": self.params + half})

    @property
    def conf_int_lower(self) -> pd.Series:
        """Lower 95% confidence limits."""
        return self.conf_int()["lower"]

    @property
    def conf_int_upper(self) -> pd.Series:
        """Upper 95% confidence limits."""
        return self.conf_int()["upper"]

    def summary(self) -> str:
        ci, pv = self.conf_int(), self.pvalues
        lines = [
            f"RIF-OLS — unconditional {self.statistic}"
            + (f" (τ={self.tau})" if self.statistic == "quantile" else ""),
            "-" * 50,
            f"n = {self.nobs}",
            "",
        ]
        for nm in self.params.index:
            b = self.params[nm]
            se = self.std_errors[nm]
            t = b / se if np.isfinite(se) and se > 0 else np.nan
            lo, hi = ci.loc[nm]
            lines.append(
                f"  {nm:<15s}  {b: .4f}  (SE {se: .4f}, t {t: .3f}, "
                f"p {pv[nm]:.4f}, 95% CI [{lo: .4f}, {hi: .4f}])"
            )
        return "\n".join(lines)

    def __repr__(self) -> str:
        return self.summary()


def rifreg(
    formula: str,
    data: pd.DataFrame,
    statistic: StatisticKind = "quantile",
    tau: float = 0.5,
    quantile_convention: Literal[
        "statspai", "dineq", "rifreg", "rifhdreg"
    ] = "rifhdreg",
) -> RIFResult:
    """RIF regression (Firpo, Fortin & Lemieux 2009).

    Parameters
    ----------
    formula : str
        ``"y ~ x1 + x2"`` style.
    data : pd.DataFrame
    statistic : {"quantile", "variance", "gini"}
    tau : float
        Quantile level (default 0.5 = median UQPE).
    quantile_convention : {"statspai", "dineq", "rifreg", "rifhdreg"}
        How the quantile, the density at the quantile and ties are treated
        (``statistic="quantile"`` and ``"iqr"`` only). The coefficients
        depend on it through the bandwidth. The default ``"rifhdreg"`` is
        the rule of Stata ``rifhdreg``; ``"rifreg"`` is that of R
        ``rifreg`` and ``"dineq"`` that of R ``dineq::rif``.
        ``"statspai"`` uses ``h = 1.06 sd n^(-1/5)`` and is no other
        program's rule. :func:`rif_values`, :func:`rif_decomposition` and
        :func:`ffl_decompose` have the same default.

        .. versionchanged:: 1.63.0
           The default was ``"statspai"``.

    Examples
    --------
    >>> import statspai as sp
    >>> df = sp.cps_wage()
    >>> r = sp.rifreg(
    ...     'log_wage ~ education + experience',
    ...     data=df, statistic='quantile', tau=0.5,
    ... )
    >>> type(r).__name__
    'RIFResult'
    >>> list(r.params.index)
    ['Intercept', 'education', 'experience']
    >>> r.statistic, r.tau
    ('quantile', 0.5)
    """
    if "~" not in formula:
        raise ValueError("formula must contain '~'")
    dep, rhs = [s.strip() for s in formula.split("~", 1)]
    indep = [v.strip() for v in rhs.split("+") if v.strip()]
    from ..core.utils import refuse_label_columns

    refuse_label_columns(data, indep, function="rifreg")
    df = data[[dep] + indep].dropna()
    y = df[dep].to_numpy(dtype=float)
    X = np.column_stack([np.ones(len(df))] + [df[v].to_numpy(float) for v in indep])
    names = ["Intercept"] + indep

    rif = rif_values(
        y,
        statistic=statistic,
        tau=tau,
        quantile_convention=quantile_convention,
    )
    XtX_inv = np.linalg.inv(X.T @ X)
    beta = XtX_inv @ (X.T @ rif)
    e = rif - X @ beta
    sigma2 = float(e @ e) / (len(rif) - len(beta))
    se = np.sqrt(np.diag(sigma2 * XtX_inv))

    return RIFResult(
        params=pd.Series(beta, index=names),
        std_errors=pd.Series(se, index=names),
        statistic=statistic,
        tau=tau,
        nobs=len(df),
        quantile_convention=quantile_convention,
    )


# --------------------------------------------------------------------- #
#  RIF-Oaxaca-Blinder decomposition
# --------------------------------------------------------------------- #


@dataclass
class RIFDecompositionResult(DecompResultMixin, ResultProtocolMixin):
    method_name: ClassVar[str] = "RIF Oaxaca-Blinder Decomposition"
    bib_keys: ClassVar[Tuple[str, ...]] = (
        "firpo2009unconditional",
        "firpo2018decomposing",
        "riosavila2020rif",
    )

    total_diff: float
    explained: float
    unexplained: float
    detailed: pd.DataFrame  # per-covariate explained shares
    statistic: str
    tau: float

    def summary(self) -> str:
        lines = [
            f"RIF Oaxaca-Blinder Decomposition — {self.statistic}"
            + (f" (τ={self.tau})" if self.statistic == "quantile" else ""),
            "-" * 55,
            f"Total diff    : {self.total_diff: .4f}",
            f"Explained     : {self.explained: .4f}",
            f"Unexplained   : {self.unexplained: .4f}",
            "",
            "Detailed (explained portion):",
            self.detailed.round(4).to_string(index=False),
        ]
        return "\n".join(lines)

    def __repr__(self) -> str:
        return self.summary()


def rif_decomposition(
    formula: str,
    data: pd.DataFrame,
    group: str,
    statistic: StatisticKind = "quantile",
    tau: float = 0.5,
    reference: int = 0,
    quantile_convention: Literal[
        "statspai", "dineq", "rifreg", "rifhdreg"
    ] = "rifhdreg",
) -> RIFDecompositionResult:
    """RIF Oaxaca-Blinder decomposition (FFL 2009, Section 5).

    Decomposes the between-group difference in a distributional
    statistic into explained (covariate endowment) and unexplained
    (coefficient) parts at the chosen statistic.

    Parameters
    ----------
    group : str
        Binary (0/1) group indicator column.
    reference : int, default 0
        Which group's coefficients to use as the reference (0 or 1).
    quantile_convention : {"statspai", "dineq", "rifreg", "rifhdreg"}
        Quantile RIF convention for ``statistic="quantile"`` and ``"iqr"``,
        as in :func:`rifreg`. The default ``"rifhdreg"`` is the rule of
        Stata ``rifhdreg``; use ``"dineq"`` for R ``dineq::rif``.

        .. versionchanged:: 1.64.0
           The default was ``"statspai"``.

    Examples
    --------
    >>> import statspai as sp
    >>> df = sp.cps_wage()
    >>> r = sp.rif_decomposition(
    ...     'log_wage ~ education + experience + tenure',
    ...     data=df, group='female', statistic='quantile', tau=0.5,
    ... )
    >>> print(r.summary())  # doctest: +SKIP
    >>> bool(abs(r.total_diff - (r.explained + r.unexplained)) < 1e-10)
    True

    >>> # Decompose the gender gap in the Gini coefficient
    >>> r = sp.rif_decomposition(
    ...     'log_wage ~ education + experience + tenure',
    ...     data=df, group='female', statistic='gini',
    ... )
    """
    if "~" not in formula:
        raise ValueError("formula must contain '~'")
    dep, rhs = [s.strip() for s in formula.split("~", 1)]
    indep = [v.strip() for v in rhs.split("+") if v.strip()]
    df = data[[dep, group] + indep].dropna()
    g = df[group].to_numpy().astype(int)
    y0 = df.loc[g == 0, dep].to_numpy(float)
    y1 = df.loc[g == 1, dep].to_numpy(float)

    rif0 = rif_values(
        y0,
        statistic=statistic,
        tau=tau,
        quantile_convention=quantile_convention,
    )
    rif1 = rif_values(
        y1,
        statistic=statistic,
        tau=tau,
        quantile_convention=quantile_convention,
    )

    X0 = np.column_stack(
        [np.ones(len(y0))] + [df.loc[g == 0, v].to_numpy(float) for v in indep]
    )
    X1 = np.column_stack(
        [np.ones(len(y1))] + [df.loc[g == 1, v].to_numpy(float) for v in indep]
    )
    names = ["Intercept"] + indep

    beta0 = _lstsq(X0, rif0, rcond=None)[0]
    beta1 = _lstsq(X1, rif1, rcond=None)[0]

    total_diff = float(rif1.mean() - rif0.mean())
    if reference == 0:
        explained = float((X1.mean(axis=0) - X0.mean(axis=0)) @ beta0)
        unexplained = total_diff - explained
        detail_vals = (X1.mean(axis=0) - X0.mean(axis=0)) * beta0
    else:
        explained = float((X1.mean(axis=0) - X0.mean(axis=0)) @ beta1)
        unexplained = total_diff - explained
        detail_vals = (X1.mean(axis=0) - X0.mean(axis=0)) * beta1

    detail = pd.DataFrame(
        {
            "variable": names,
            "explained": detail_vals,
        }
    )

    return RIFDecompositionResult(
        total_diff=total_diff,
        explained=explained,
        unexplained=unexplained,
        detailed=detail,
        statistic=statistic,
        tau=tau,
    )
