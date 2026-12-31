"""Covariate balance after inverse-probability weighting, Stata's conventions.

``sp.tebalance`` reproduces ``tebalance summarize`` and ``tebalance overid``
after ``teffects ipw``, for a binary or a multivalued treatment.

* **Standardized difference** of level ``g`` against the reference level 0:
  ``(m_g - m_0) / sqrt((v_g + v_0) / 2)``, raw or weighted.
* **Weighted variance**: the inverse-probability weights are rescaled so
  that they add up to the number of observations ``N`` over all treatment
  levels; with ``n_g`` the rescaled total of level ``g``, ``v_g = sum(w (x -
  m_g)^2) / n_g * n_g / (n_g - 1)``. Found by running Stata 18 as a black
  box: the two usual alternatives (``n_g`` the number of rows, or the raw sum
  of the weights) differ in the third to sixth digit.
* **Overidentification test** [@imai2014covariate]: the likelihood score of
  the propensity model and the balance conditions are ``2k`` moments in the
  ``k`` propensity coefficients. The statistic is the minimum of the
  continuous-updating GMM criterion with the model-based covariance of the
  moments (their covariance given the covariates, at the same coefficients),
  chi-squared with as many degrees of freedom as balance conditions.

Written from the published method and the Stata manual.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import optimize
from scipy.special import ndtr

from .._deferred import stats
from .._input_validation import check_columns
from .._result_serialize import ResultProtocolMixin
from ..core._covariates import expands_categorical_covariates as _expands_categorical
from ..exceptions import (
    ConvergenceWarning,
    DataInsufficient,
    MethodIncompatibility,
    NumericalInstability,
)
from ._binary_fit import fit_binary_index
from ._weightit_core import mlogit_fit

__all__ = ["tebalance", "TebalanceResult"]

_SQRT_2PI = np.sqrt(2.0 * np.pi)


def _level_probabilities(eta: np.ndarray, probit: bool) -> np.ndarray:
    """Treatment probabilities, level 0 first. Analytic, so complex-step safe."""
    if probit:
        p = ndtr(eta[:, 0])
        return np.column_stack([1.0 - p, p])
    e = np.exp(eta)
    total = 1.0 + e.sum(axis=1, keepdims=True)
    return np.column_stack([1.0 / total, e / total])


def _moment_pieces(
    eta: np.ndarray, D: np.ndarray, probit: bool, att: bool
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Scalar factors of the moments and of their conditional covariance.

    The moments of row ``i`` are ``s_ij x_i`` (score) and ``b_ij z_i``
    (balance), ``j = 1 .. J - 1``; the covariances given ``x_i`` are
    ``css_ijk``, ``csb_ijk`` and ``cbb_ijk`` times the outer products.
    """
    P = _level_probabilities(eta, probit)
    J1 = eta.shape[1]
    eye = np.eye(J1)
    if probit:
        p = P[:, 1]
        phi = np.exp(-0.5 * eta[:, 0] ** 2) / _SQRT_2PI
        r = phi / (p * (1.0 - p))
        s = ((D[:, 1] - p) * r)[:, None]
        css = (phi * r)[:, None, None]
        cross = phi  # covariance of the score factor with D - p
    else:
        s = D[:, 1:] - P[:, 1:]
        css = eye * P[:, 1:, None] - P[:, 1:, None] * P[:, None, 1:]
    if att:
        q = P[:, 0]
        b = ((D[:, 1] - P[:, 1]) / q)[:, None]
        cbb = (P[:, 1] / q)[:, None, None]
        csb = ((cross if probit else P[:, 1] * q) / q)[:, None, None]
    else:
        b = D[:, 1:] / P[:, 1:] - D[:, :1] / P[:, :1]
        cbb = eye / P[:, 1:, None] + (1.0 / P[:, 0])[:, None, None]
        if probit:
            csb = (cross / (P[:, 0] * P[:, 1]))[:, None, None]
        else:
            csb = np.broadcast_to(eye, (len(D), J1, J1))
    return s, b, css, csb, cbb


def _criterion(
    beta: np.ndarray,
    X: np.ndarray,
    Z: np.ndarray,
    D: np.ndarray,
    probit: bool,
    att: bool,
) -> Tuple[float, np.ndarray]:
    """Continuous-updating criterion ``N g' S^-1 g`` and its gradient."""
    n, k = X.shape
    q = Z.shape[1]
    J1 = len(beta) // k
    B = beta.reshape(J1, k).T
    eta = X @ B
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        s, b, css, csb, cbb = _moment_pieces(eta, D, probit, att)
    g = np.concatenate([(X.T @ s).T.ravel(), (Z.T @ b).T.ravel()]) / n
    S = np.empty((J1 * (k + q), J1 * (k + q)))
    off = J1 * k
    for j in range(J1):
        for m in range(J1):
            S[j * k : (j + 1) * k, m * k : (m + 1) * k] = (
                (X * css[:, j, m, None]).T @ X / n
            )
            block = (X * csb[:, j, m, None]).T @ Z / n
            S[j * k : (j + 1) * k, off + m * q : off + (m + 1) * q] = block
            S[off + m * q : off + (m + 1) * q, j * k : (j + 1) * k] = block.T
            S[off + j * q : off + (j + 1) * q, off + m * q : off + (m + 1) * q] = (
                (Z * cbb[:, j, m, None]).T @ Z / n
            )
    if not (np.all(np.isfinite(S)) and np.all(np.isfinite(g))):
        return np.inf, np.zeros_like(beta)
    v = np.linalg.lstsq(S, g, rcond=1e-13)[0]
    value = float(n * (g @ v))
    # Envelope: dJ = N (2 v' dg - v' dS v). Both terms are averages over rows
    # of a function of the row's own index, differentiated by a complex step.
    xv = X @ v[:off].reshape(J1, k).T
    zv = Z @ v[off:].reshape(J1, q).T
    grad = np.empty_like(beta)
    for j in range(J1):
        shifted = eta.astype(complex)
        shifted[:, j] += 1e-30j
        s_, b_, css_, csb_, cbb_ = _moment_pieces(shifted, D, probit, att)
        row = 2.0 * ((s_ * xv).sum(axis=1) + (b_ * zv).sum(axis=1))
        row = row - np.einsum("ij,ijk,ik->i", xv, css_, xv)
        row = row - 2.0 * np.einsum("ij,ijk,ik->i", xv, csb_, zv)
        row = row - np.einsum("ij,ijk,ik->i", zv, cbb_, zv)
        grad[j * k : (j + 1) * k] = X.T @ (row.imag / 1e-30)
    return value, grad


class TebalanceResult(ResultProtocolMixin):
    """Balance table and overidentification test of :func:`sp.tebalance`.

    Attributes
    ----------
    table : pandas.DataFrame
        One row per covariate (per level and covariate for a multivalued
        treatment): ``smd_raw``, ``smd_weighted``, ``variance_ratio_raw``,
        ``variance_ratio_weighted``, as in ``tebalance summarize``.
    baseline : pandas.DataFrame
        Raw and weighted mean and variance of every covariate in every
        treatment level (``tebalance summarize, baseline``).
    n_weighted : pandas.DataFrame
        Raw and weighted number of observations per treatment level.
    overid : dict or None
        ``chi2``, ``df`` and ``pvalue`` of the overidentification test.
    weights : pandas.Series
        Inverse-probability weights, indexed like the data.

    Examples
    --------
    >>> import numpy as np, pandas as pd, statspai as sp
    >>> rng = np.random.default_rng(1)
    >>> x = rng.normal(size=200)
    >>> d = (rng.uniform(size=200) < 1 / (1 + np.exp(-x))).astype(int)
    >>> res = sp.tebalance(pd.DataFrame({"d": d, "x": x}), "d", ["x"])
    >>> isinstance(res, sp.TebalanceResult)
    True
    >>> list(res.table.columns)[:2]
    ['smd_raw', 'smd_weighted']
    """

    _citation_keys = ("imai2014covariate",)

    def __init__(
        self,
        table: pd.DataFrame,
        baseline: pd.DataFrame,
        n_weighted: pd.DataFrame,
        overid: Optional[Dict[str, float]],
        weights: pd.Series,
        info: Dict[str, Any],
    ) -> None:
        self.table = table
        self.baseline = baseline
        self.n_weighted = n_weighted
        self.overid = overid
        self.weights = weights
        self.model_info = info

    def tidy(self) -> pd.DataFrame:  # type: ignore[override]
        """The balance table with its index as ordinary columns."""
        return self.table.reset_index()

    def summary(self) -> str:
        """Text in the layout of Stata ``tebalance``."""
        i = self.model_info
        lines = [
            f"Covariate balance after IPW ({i['ps_model']}, {i['estimand']})",
            "=" * 70,
            self.n_weighted.to_string(float_format=lambda v: f"{v:.1f}"),
            "",
            self.table.to_string(float_format=lambda v: f"{v:.6f}"),
        ]
        if self.overid is not None:
            lines += [
                "",
                "Overidentification test for covariate balance",
                "H0: covariates are balanced",
                f"chi2({self.overid['df']}) = {self.overid['chi2']:.4f}   "
                f"Prob > chi2 = {self.overid['pvalue']:.4f}",
            ]
        return "\n".join(lines)


def _overid_test(
    beta0: np.ndarray,
    X: np.ndarray,
    Z: np.ndarray,
    D: np.ndarray,
    *,
    probit: bool,
    att: bool,
) -> Dict[str, float]:
    """Minimise the criterion from the maximum-likelihood coefficients."""
    args = (X, Z, D, probit, att)
    fit = optimize.minimize(
        _criterion,
        beta0,
        args=args,
        jac=True,
        method="BFGS",
        options={"gtol": 1e-9, "maxiter": 500},
    )
    beta, value, slope = np.asarray(fit.x), float(fit.fun), np.asarray(fit.jac)
    # BFGS can stop on "precision loss" short of the minimum. Finish with
    # Newton steps whose Hessian is differenced from the exact gradient. The
    # predicted decrease, not the gradient, says how far the minimum is: the
    # covariance of the moments is nearly singular when the fitted
    # probabilities hardly vary, and the gradient then carries rounding noise.
    gain = 0.0
    for _ in range(25):
        if not np.isfinite(value):
            break
        H = np.empty((len(beta), len(beta)))
        for j in range(len(beta)):
            h = np.zeros(len(beta))
            h[j] = 1e-5 * max(1.0, abs(beta[j]))
            H[j] = (_criterion(beta + h, *args)[1] - _criterion(beta - h, *args)[1]) / (
                2 * h[j]
            )
        lam, U = np.linalg.eigh((H + H.T) / 2)
        lam = np.maximum(np.abs(lam), 1e-8 * np.max(np.abs(lam)))
        step = -U @ ((U.T @ slope) / lam)
        gain = float(-slope @ step) / 2
        if gain < 1e-11 * max(1.0, value):
            break
        for shrink in 0.5 ** np.arange(30):
            trial, new = _criterion(beta + shrink * step, *args)
            if trial <= value:
                break
        else:
            break
        beta, value, slope = beta + shrink * step, trial, new
    if not np.isfinite(value):
        raise NumericalInstability(
            "tebalance: the overidentification criterion is not finite (fitted "
            "probabilities of 0 or 1).",
            recovery_hint="Trim the sample to the region of overlap, or drop "
            "the covariate that predicts the treatment perfectly.",
        )
    if gain > 1e-6 * max(1.0, value):
        import warnings

        warnings.warn(
            "tebalance: the overidentification test stopped above the minimum of "
            f"its criterion (about {gain:.2g} to go); the statistic is an upper "
            "bound.",
            ConvergenceWarning,
            stacklevel=3,
        )
    df = Z.shape[1] * (D.shape[1] - 1)
    chi2 = max(value, 0.0)
    return {"chi2": chi2, "df": int(df), "pvalue": float(stats.chi2.sf(chi2, df))}


def _ratio(a: float, b: float) -> float:
    return float(a / b) if b > 0 else float("nan")


@_expands_categorical("covariates")
def tebalance(
    data: pd.DataFrame,
    treat: str,
    covariates: List[str],
    *,
    estimand: str = "ATE",
    ps_model: str = "logit",
    reference: Optional[Any] = None,
    balance: Optional[Sequence[str]] = None,
    overid: bool = True,
) -> TebalanceResult:
    """Covariate balance after inverse-probability weighting, as Stata reports it.

    The propensity score is fitted by maximum likelihood, the sample is
    reweighted, and the standardized differences, the variance ratios and the
    overidentification test of balance [@imai2014covariate] are computed with
    the conventions of ``tebalance summarize`` and ``tebalance overid`` after
    ``teffects ipw``. :func:`sp.ps_balance` gives the same raw differences and
    a slightly different weighted variance (the reliability-weight form R
    ``cobalt`` uses; about 1e-3 relative on small samples).

    Parameters
    ----------
    data : pandas.DataFrame
        Rows with a missing treatment or covariate are dropped.
    treat : str
        Treatment column, binary or with several levels (any type).
    covariates : list of str
        Covariates of the propensity model. Categorical columns and the
        formula terms ``'C(g)'``, ``'I(x**2)'``, ``'x:z'`` are expanded.
    estimand : {'ATE', 'ATT'}, default 'ATE'
        Target of the weights: ``1 / e_g`` for every level, or, for a binary
        treatment, ``1`` and ``e / (1 - e)``.
    ps_model : {'logit', 'probit'}, default 'logit'
        Propensity model of a binary treatment. Several levels use the
        multinomial logit.
    reference : scalar, optional
        Level the others are compared with. Default: the smallest one.
    balance : sequence of str, optional
        Covariates whose balance is tested (the constant is always
        included). Default: all. With the base covariates of a model that
        also has powers and interactions this is ``tebalance overid,
        bconly``.
    overid : bool, default True
        Compute the overidentification test. For more than two levels, where
        Stata has none, the moments are the multinomial score and the
        balance of every level against the reference.

    Returns
    -------
    TebalanceResult
        ``.table``, ``.baseline``, ``.n_weighted``, ``.overid``, ``.weights``,
        ``.summary()``, ``.tidy()``.

    Notes
    -----
    With sampling weights, Stata's ``tebalance summarize`` weights by the
    inverse probabilities of the weighted fit only (the sampling weights do
    not enter the balance statistics) and ``tebalance overid`` ignores them.
    Sampling weights are therefore not a parameter here; pass the product of
    the two weights to :func:`sp.ps_balance` to assess a weighted analysis.

    The chi-squared reference distribution is asymptotic. Under a correct
    propensity model the test was somewhat conservative in simulation
    (rejection rate 0.03 at the 5 percent level with 800 observations, for
    two and for three levels).

    References
    ----------
    [@imai2014covariate]

    Examples
    --------
    >>> import numpy as np, pandas as pd, statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> x, z = rng.normal(size=400), rng.normal(size=400)
    >>> d = (rng.uniform(size=400) < 1 / (1 + np.exp(-x - x * z))).astype(int)
    >>> df = pd.DataFrame({"d": d, "x": x, "z": z})
    >>> res = sp.tebalance(df, "d", ["x", "z"])
    >>> bool(abs(res.table.loc["x", "smd_weighted"]) < 0.05)
    True
    >>> res.overid["df"]
    3
    """
    covariates = list(covariates)
    check_columns(
        data, {"treat": treat, "covariates": covariates}, function="sp.tebalance"
    )
    if estimand not in ("ATE", "ATT"):
        raise MethodIncompatibility(
            f"tebalance: estimand must be 'ATE' or 'ATT'; got {estimand!r}."
        )
    if ps_model not in ("logit", "probit"):
        raise MethodIncompatibility(
            f"tebalance: ps_model must be 'logit' or 'probit'; got {ps_model!r}."
        )
    tested = covariates if balance is None else list(balance)
    unknown = [c for c in tested if c not in covariates]
    if unknown:
        raise MethodIncompatibility(
            f"tebalance: balance= names {unknown}, which are not covariates of "
            "the propensity model.",
            recovery_hint=f"Choose among {covariates}.",
        )
    frame = data[[treat] + covariates].dropna()
    levels = sorted(pd.unique(frame[treat]).tolist())
    if len(levels) < 2:
        raise DataInsufficient(
            f"tebalance: {treat!r} has {len(levels)} level(s) on the complete "
            "rows; balance compares at least two.",
            recovery_hint="Check the treatment column and the missing values.",
        )
    if reference is not None:
        if reference not in levels:
            raise MethodIncompatibility(
                f"tebalance: reference={reference!r} is not a level of {treat!r}.",
                recovery_hint=f"Choose among {levels}.",
            )
        levels = [reference] + [v for v in levels if v != reference]
    multi = len(levels) > 2
    if multi and (estimand == "ATT" or ps_model == "probit"):
        raise MethodIncompatibility(
            "tebalance: a treatment with more than two levels uses the "
            "multinomial logit and estimand='ATE'.",
            recovery_hint="Compare two levels at a time for estimand='ATT' or "
            "ps_model='probit'.",
            diagnostics={"n_levels": len(levels)},
        )
    if len(levels) > 20:
        raise MethodIncompatibility(
            f"tebalance: {treat!r} has {len(levels)} levels; this is a "
            "multivalued, not a continuous, treatment diagnostic.",
            recovery_hint="Use sp.gpscore or sp.bal_tab for a continuous treatment.",
        )
    codes = np.searchsorted(range(len(levels)), frame[treat].map(levels.index))
    D = (codes[:, None] == np.arange(len(levels))[None, :]).astype(float)
    Xraw = frame[covariates].to_numpy(dtype=float)
    n, J = D.shape
    counts = D.sum(axis=0)
    if counts.min() < 2:
        raise DataInsufficient(
            "tebalance: every treatment level needs at least two observations.",
            diagnostics={str(lv): int(c) for lv, c in zip(levels, counts)},
        )

    # Standardised columns: the test statistic and the fitted probabilities
    # do not depend on the parametrisation, the conditioning does.
    sd = Xraw.std(axis=0)
    centred = (Xraw - Xraw.mean(axis=0)) / np.where(sd > 0, sd, 1.0)
    if multi:
        keep = _independent(centred)
        X = np.column_stack([np.ones(n), centred[:, keep]])
        beta = mlogit_fit(X, codes, J)
        eta = X @ beta.reshape(J - 1, X.shape[1]).T
    else:
        fit = fit_binary_index(centred, D[:, 1], ps_model)
        keep = [j for j in range(len(covariates)) if j not in fit["omitted"]]
        X = np.column_stack([np.ones(n), centred[:, keep]])
        beta = fit["beta"][[0] + [j + 1 for j in keep]]
        eta = (X @ beta)[:, None]
        if fit["separated"]:
            overid = False
    P = _level_probabilities(eta, ps_model == "probit" and not multi)
    if estimand == "ATT":
        w = np.where(D[:, 1] == 1, 1.0, P[:, 1] / P[:, 0])
    else:
        w = (D / P).sum(axis=1)
    scaled = w * n / w.sum()

    means = np.empty((2, J, len(covariates)))
    variances = np.empty((2, J, len(covariates)))
    totals = np.empty((2, J))
    for g in range(J):
        rows = D[:, g] == 1
        for which, weight in ((0, np.ones(n)), (1, scaled)):
            wg = weight[rows]
            total = totals[which, g] = float(wg.sum())
            m = wg @ Xraw[rows] / total
            means[which, g] = m
            variances[which, g] = wg @ (Xraw[rows] - m) ** 2 / (total - 1.0)
    records, index = [], []
    for g in range(1, J):
        for c, name in enumerate(covariates):
            row = []
            for which in (0, 1):
                gap = means[which, g, c] - means[which, 0, c]
                pooled = (variances[which, g, c] + variances[which, 0, c]) / 2
                row.append(float(gap / np.sqrt(pooled)) if pooled > 0 else np.nan)
            for which in (0, 1):
                row.append(_ratio(variances[which, g, c], variances[which, 0, c]))
            records.append(row)
            index.append((levels[g], name) if multi else name)
    columns = [
        "smd_raw",
        "smd_weighted",
        "variance_ratio_raw",
        "variance_ratio_weighted",
    ]
    table = pd.DataFrame(records, columns=columns)
    table.index = (
        pd.MultiIndex.from_tuples(index, names=["level", "variable"])
        if multi
        else pd.Index(index, name="variable")
    )
    baseline = pd.DataFrame(
        [
            (levels[g], name, *means[:, g, c], *variances[:, g, c])
            for g in range(J)
            for c, name in enumerate(covariates)
        ],
        columns=[
            "level",
            "variable",
            "mean_raw",
            "mean_weighted",
            "variance_raw",
            "variance_weighted",
        ],
    ).set_index(["level", "variable"])
    n_weighted = pd.DataFrame(
        {"raw": totals[0], "weighted": totals[1]},
        index=pd.Index(levels, name=treat),
    )

    test = None
    if overid:
        kept = [covariates[j] for j in keep]
        cols = [0] + [kept.index(c) + 1 for c in tested if c in kept]
        test = _overid_test(
            beta,
            X,
            X[:, cols],
            D,
            probit=ps_model == "probit" and not multi,
            att=estimand == "ATT",
        )
    info = {
        "estimand": estimand,
        "ps_model": "multinomial logit" if multi else ps_model,
        "reference": levels[0],
        "levels": levels,
        "n_obs": n,
        "covariates": covariates,
        "balance_tested": tested if overid else None,
        "omitted": [c for j, c in enumerate(covariates) if j not in keep],
    }
    weights = pd.Series(w, index=frame.index, name="ipw")
    return TebalanceResult(table, baseline, n_weighted, test, weights, info)


def _independent(M: np.ndarray) -> List[int]:
    """Positions of the columns that are not combinations of earlier ones."""
    from ._binary_fit import _independent_columns

    design = np.column_stack([np.ones(len(M)), M])
    return [j for j, ok in enumerate(_independent_columns(design)[1:]) if ok]
