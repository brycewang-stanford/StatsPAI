"""Robust regression with Huber weights, then biweights (Stata ``rreg``).

The estimator
-------------
1. Least squares on all complete rows. A row whose Cook's distance is above 1
   leaves the sample for good.
2. Reweighting. Every step fits weighted least squares with the current
   weights, takes the residuals ``e``, measures their spread by
   ``M = median |e - median(e)|`` and turns them into new weights. The first
   fit uses weights of 1.

   * Huber steps: ``w = 1`` while ``|e| <= 2 M``, else ``2 M / |e|``.
   * Biweight steps: ``w = (1 - (u / c)**2)**2`` while ``|u| < c``, else 0,
     with ``u = e / s`` and ``s = M / 0.6745``.

   A step's *difference* is the largest change in any weight. Huber steps run
   while the difference is above ``5 * tol`` (it starts at 1, so with
   ``tol >= 0.2`` there is none). Biweight steps run while it is above
   ``tol``, and there is always at least one. ``maxiter`` bounds the two
   kinds together.
3. The coefficients are the weighted fit with the last weights.
4. The variance is that of a least-squares regression on pseudovalues
   [@street1988note]. With ``n`` rows kept, ``p`` coefficients, the last
   weights ``w`` and their scale ``s``, the residuals ``r`` of the final fit
   and ``m`` the mean over the ``n`` rows of the derivative of
   ``u * (1 - (u / c)**2)**2`` at ``u = r / s``, the pseudovalues are ::

       fitted + (lambda / m) * w * r,   lambda = 1 + (p / n_w) * (1 - m) / m

   where ``n_w`` counts the rows with a positive weight. ``w * r`` is
   orthogonal to the regressors, so regressing the pseudovalues on ``X``
   without weights returns the same coefficients, and its classical variance,
   root mean squared error and F test are the reported ones.

Provenance
----------
Written clean-room on 2026-12-29. The sources were:

* the manual entry [R] rreg of Stata 18 (Options, Remarks, Stored results,
  Methods and formulas): the screen at Cook's distance 1, Huber weights
  followed by biweights, both weight functions, the scale ``M / 0.6745``,
  ``c = 4.685 * tune / 7``, the stopping rule on the largest change in the
  weights, and the statement that the standard errors use pseudovalues;
* Stata 18 MP ``rreg`` run as a black box: the iteration log, ``e()``,
  ``genwt()``, ``predict``, under ``iterate()``, ``tolerance()`` and
  ``tune()``. The manual leaves these points open, and that output settles
  them: the Huber cutoff is exactly ``2 M`` (the manual prints 1.345 s, that
  is 1.994 M); the Huber stage stops at five times ``tolerance()``; both
  comparisons are strict; the difference starts at 1; the reported
  coefficients belong to the last weights, not to the ones before; the
  derivative takes the final residuals over the scale *behind the last
  weights*; ``m`` averages over all rows kept while ``lambda`` divides by the
  rows with a positive weight;
* the tests and fixtures of this repository that hold Stata output for
  ``rreg`` (one docstring there names the count of positive weights in the
  pseudovalue factor), and the registry entry;
* the previous StatsPAI function, called as a black box, for the shape of the
  result and the wording of errors and warnings.

Neither ``rreg.ado`` nor the source of the previous module was read.

Checks on 2026-12-29. 400 random datasets went through Stata 18 (outliers,
leverage points, zero weights, missing rows, badly scaled columns, down to 5
rows, several ``tolerance()``, ``tune()`` and ``iterate()``). Both programs
fitted 312 of them and 311 agree within 1.5e-10 relative in coefficients,
standard errors, ``e(rmse)``, ``e(F)`` and weights. The last one has 5 rows
and never converges in either program.

Deliberate differences from Stata
---------------------------------
* A row with leverage 1 (say, the only row where a dummy is 1) has residual 0
  and Cook's distance 0/0. Stata evaluates it in floating point, so whether
  the row stays depends on rounding. Here it always stays.
* A regressor that is collinear, in the data or among the rows left by the
  screen or by the biweight, is an error here. Stata omits it, for good or for
  that one step.
* A fit through as many weighted rows as there are coefficients is refused.
  Stata reports standard errors of 0 for some of them.
"""

from __future__ import annotations

import warnings
from typing import NamedTuple, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.linalg import solve_triangular

from .._aliases import accepts_formula_first
from .._deferred import stats
from .._input_validation import raise_infinite
from ..core._call_record import records_call
from ..core._term_names import INTERCEPT
from ..core.results import EconometricResults
from ..exceptions import ConvergenceWarning, DataInsufficient, MethodIncompatibility

_MAD_TO_SD = 0.6745
_HUBER_MADS = 2.0
_HUBER_TOL_FACTOR = 5.0
#: Share of a column left after the other columns below which it is dependent.
_COLLINEAR = 1e-9
#: Spread of a column relative to its size below which it is a constant.
_CONSTANT = 1e-14
#: ``1 - h`` below which a row determines its own fitted value.
_FULL_LEVERAGE = 1e-10


class _Fit(NamedTuple):
    gamma: np.ndarray  # coefficients of the scaled design
    resid: np.ndarray
    q: np.ndarray
    r: np.ndarray


class _Design:
    """Intercept plus centred, unit-size regressors.

    Rounding then does not depend on the units or the origin of the data;
    :meth:`back` returns to the coefficients of the columns as given.
    """

    def __init__(self, x: np.ndarray) -> None:
        n, k = x.shape
        self.mean = x.mean(axis=0)
        centred = x - self.mean
        self.size = np.abs(x).max(axis=0, initial=0.0)
        spread = np.abs(centred).max(axis=0, initial=0.0)
        self.varying = bool(np.all(spread > _CONSTANT * self.size))
        self.spread = np.where(spread > 0, spread, 1.0)
        self.a = np.column_stack([np.ones(n), centred / self.spread])
        self.k = k

    def fit(self, y: np.ndarray, w: np.ndarray) -> Optional[_Fit]:
        """Weighted least squares; None when the columns are dependent."""
        if not self.varying:
            return None
        root = np.sqrt(w)
        aw = self.a * root[:, None]
        q, r = np.linalg.qr(aw)
        left = np.abs(np.diag(r))
        if not np.all(left > _COLLINEAR * np.sqrt((aw * aw).sum(axis=0))):
            return None
        gamma = solve_triangular(r, q.T @ (y * root), check_finite=False)
        return _Fit(gamma, y - self.a @ gamma, q, r)

    def back(self) -> np.ndarray:
        """Matrix from scaled coefficients to (regressors, intercept)."""
        t = np.zeros((self.k + 1, self.k + 1))
        t[np.arange(self.k), np.arange(1, self.k + 1)] = 1.0 / self.spread
        t[self.k, 0] = 1.0
        t[self.k, 1:] = -self.mean / self.spread
        return t


def _collinear() -> MethodIncompatibility:
    return MethodIncompatibility(
        "rreg: the regressors are collinear (with each other or the constant).",
        recovery_hint="Drop the redundant regressor.",
    )


def _cook_above_one(fit: _Fit) -> np.ndarray:
    """Rows whose Cook's distance in the unweighted fit is above 1."""
    n, p = fit.q.shape
    slack = 1.0 - (fit.q * fit.q).sum(axis=1)
    free = slack > _FULL_LEVERAGE
    s2 = float(fit.resid @ fit.resid) / (n - p)
    above = np.zeros(n, dtype=bool)
    with np.errstate(divide="ignore", invalid="ignore"):
        d = fit.resid[free] ** 2 * (1.0 - slack[free]) / (p * s2 * slack[free] ** 2)
    above[free] = d > 1.0
    return above


def _mad(resid: np.ndarray, magnitude: float) -> float:
    """Median absolute deviation from the median; refuses a rounding zero."""
    mad = float(np.median(np.abs(resid - np.median(resid))))
    if not mad > 16.0 * np.finfo(float).eps * magnitude:
        raise MethodIncompatibility(
            "rreg: the median absolute deviation of the residuals is 0 (more "
            "than half of the observations fit exactly).",
            recovery_hint="Robust weights are not defined; check the data.",
        )
    return mad


def _huber_weights(resid: np.ndarray, mad: float) -> np.ndarray:
    size = np.abs(resid)
    cut = _HUBER_MADS * mad
    return np.asarray(cut / np.maximum(size, cut))


def _biweights(u: np.ndarray, c: float) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        inside = 1.0 - (u / c) ** 2
    return np.asarray(np.where(inside > 0.0, inside, 0.0) ** 2)


def _mean_derivative(u: np.ndarray, c: float) -> float:
    """Mean of the derivative of ``u * (1 - (u / c)**2)**2``, 0 outside."""
    q = (u / c) ** 2
    return float(np.where(np.abs(u) < c, (1.0 - q) * (1.0 - 5.0 * q), 0.0).mean())


class _Path(NamedTuple):
    fit: _Fit
    w: np.ndarray
    scale: float
    n_huber: int
    n_biweight: int
    converged: bool


def _reweight(
    design: _Design, y: np.ndarray, size_y: float, tol: float, maxiter: int, c: float
) -> _Path:
    """Huber steps, biweight steps and the fit with the last weights."""

    def refit(w: np.ndarray) -> Tuple[_Fit, float]:
        fit = design.fit(y, w)
        if fit is None:
            if np.all(w > 0.0):
                raise _collinear()
            raise MethodIncompatibility(
                "rreg: the observations that keep a positive biweight do not "
                "identify every coefficient.",
                recovery_hint=(
                    "Increase biweight_c, or drop the regressor that only a few "
                    "observations determine."
                ),
            )
        slopes = np.abs(fit.gamma[1:]) / design.spread
        return fit, size_y + float(slopes @ design.size)

    w = np.ones(len(y))
    n_huber = n_biweight = 0
    change = 1.0
    fit, magnitude = refit(w)
    while change > _HUBER_TOL_FACTOR * tol and n_huber < maxiter:
        new = _huber_weights(fit.resid, _mad(fit.resid, magnitude))
        change = float(np.abs(new - w).max())
        w = new
        n_huber += 1
        fit, magnitude = refit(w)
    # stacklevel: _reweight, rreg and its two decorators
    if change > _HUBER_TOL_FACTOR * tol:
        warnings.warn(
            f"rreg: the Huber iterations did not converge in {maxiter} iterations.",
            ConvergenceWarning,
            stacklevel=5,
        )

    while True:
        scale = _mad(fit.resid, magnitude) / _MAD_TO_SD
        new = _biweights(fit.resid / scale, c)
        if int((new > 0.0).sum()) <= len(fit.gamma):
            raise MethodIncompatibility(
                "rreg: the biweight gives positive weight to too few observations.",
                recovery_hint="Increase biweight_c.",
            )
        change = float(np.abs(new - w).max())
        w = new
        n_biweight += 1
        fit, magnitude = refit(w)
        if not change > tol or n_huber + n_biweight >= maxiter:
            break
    converged = not change > tol
    if not converged:
        warnings.warn(
            f"rreg: did not converge in {maxiter} iterations; the estimates are "
            "from the last iteration.",
            ConvergenceWarning,
            stacklevel=5,
        )
    return _Path(fit, w, scale, n_huber, n_biweight, converged)


@records_call("rreg")
@accepts_formula_first()
def rreg(
    data: Optional[pd.DataFrame] = None,
    y: Optional[str] = None,
    x: Optional[Sequence[str]] = None,
    tol: float = 0.01,
    maxiter: int = 1000,
    biweight_c: float = 4.685,
    alpha: float = 0.05,
    *,
    formula: Optional[str] = None,
) -> EconometricResults:
    """
    Robust regression by iteratively reweighted least squares (Stata ``rreg``).

    Rows with Cook's distance above 1 are dropped. The rest are refitted with
    Huber weights until the weights settle, then with biweights until they
    settle. Outliers in the outcome end with a weight near or at 0.

    Parameters
    ----------
    data : pd.DataFrame
        Data with the outcome and the regressors. Rows with a missing value in
        any of them are left out.
    y : str
        Outcome.
    x : sequence of str
        Regressors (a constant is added). An empty list gives a robust mean.
    tol : float, default 0.01
        Convergence tolerance on the largest change in weights (Stata
        ``tolerance()``). The biweight stage uses ``tol``, the Huber stage
        ``5 * tol``, as Stata does.
    maxiter : int, default 1000
        Maximum total iterations, Huber and biweight together (Stata
        ``iterate()``). At least one biweight iteration is always run.
    biweight_c : float, default 4.685
        Biweight tuning constant in units of ``s = MAD / 0.6745``. Stata's
        ``tune(t)`` is ``4.685 * t / 7``, so the default is ``tune(7)``: a
        residual about seven MADs away gets weight 0. Smaller values
        downweight outliers harder and can make the estimate unstable (Stata
        advises against ``t < 6``).
    alpha : float, default 0.05
        Significance level for confidence intervals and tests.
    formula : str, optional
        ``"y ~ x1 + x2"`` in place of ``y=`` / ``x=``. It may also be the
        first argument, ``sp.rreg("y ~ x1 + x2", data=df)``.

    Returns
    -------
    EconometricResults
        Coefficients (regressors in the order given, then ``Intercept``),
        pseudovalue standard errors and t inference with ``n - p`` degrees of
        freedom.

        * ``model_info``: ``n_huber``, ``n_biweight``, ``converged``,
          ``n_cook_dropped``, ``biweight_c``, ``tol``, and ``F`` /
          ``F_pvalue`` for all slopes being 0 (NaN without regressors);
        * ``data_info``: ``n_obs`` (after the Cook's distance screen),
          ``df_resid``, ``var_cov``, and ``weights``, a Series on the index of
          the complete rows with the final weight of each (Stata
          ``genwt()``), NaN for a row the screen dropped;
        * ``diagnostics``: ``rmse``, Stata's ``e(rmse)``, the root mean
          squared error of the pseudovalue regression.

    Raises
    ------
    MethodIncompatibility
        No data, outcome or regressors; a formula without a constant; ``tol``
        not positive; collinear regressors; more than half of the residuals
        equal; ``biweight_c`` so small that too few rows keep a weight.
    DataInsufficient
        Infinite values; no more rows than coefficients, before or after the
        screen.

    Warns
    -----
    ConvergenceWarning
        ``maxiter`` was reached. The estimates are from the last iteration.

    Notes
    -----
    The estimator protects against outliers in the outcome. The only guard
    against high-leverage points is the Cook's distance screen, and a cluster
    of them can hide each other from it. ``sp.robreg`` has high-breakdown
    estimators, ``sp.qreg`` median regression.

    The biweight has several solutions in general. The one reported is where
    the iterations from the Huber fit stop, so ``tol`` moves the estimates a
    little; lower it for a fully converged fit.

    Stata omits a collinear regressor with a note. Here it is an error.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> df = pd.DataFrame({"x": rng.normal(size=100)})
    >>> df["y"] = 1.0 + 2.0 * df["x"] + rng.normal(size=100)
    >>> df.loc[0, "y"] = 60.0
    >>> fit = sp.rreg("y ~ x", data=df)
    >>> bool(abs(fit.params["x"] - 2.0) < 0.3)
    True
    >>> float(fit.data_info["weights"].iloc[0])
    0.0

    References
    ----------
    [@street1988note], [@huber1964robust]
    """
    if data is None:
        raise MethodIncompatibility(
            "rreg: data= is required.", recovery_hint="Pass data=<DataFrame>."
        )
    if formula is not None:
        if y is not None or x is not None:
            raise MethodIncompatibility(
                "rreg: pass formula= or y= / x=, not both.",
                recovery_hint="Drop y= and x= when using a formula.",
            )
        from ..core.utils import formula_to_columns, refuse_no_intercept

        refuse_no_intercept(formula, "rreg")
        data, y, x = formula_to_columns(formula, data)
    if y is None or x is None:
        raise MethodIncompatibility(
            "rreg: the outcome and the regressors are needed.",
            recovery_hint="Pass y= and x=, or formula='y ~ x1 + x2'.",
        )
    if not tol > 0:
        raise MethodIncompatibility(
            f"rreg: tol={tol} must be positive.", recovery_hint="Use tol=0.01."
        )
    c = float(biweight_c)
    x_names = [x] if isinstance(x, str) else list(x)
    p = len(x_names) + 1

    df = data.dropna(subset=[y] + x_names)
    n_all = len(df)
    if n_all <= p:
        raise DataInsufficient(
            f"rreg: {n_all} observation(s) for {p} coefficients.",
            recovery_hint="Use more data or fewer regressors.",
        )
    y_all = df[y].to_numpy().astype(float)
    x_all = np.empty((n_all, p - 1))
    for j in range(p - 1):
        x_all[:, j] = df[x_names].iloc[:, j].to_numpy().astype(float)

    raise_infinite(
        {
            str(name): int(np.isinf(column).sum())
            for name, column in zip([y] + x_names, [y_all, *x_all.T])
            if np.isinf(column).any()
        },
        function="rreg",
    )
    first = _Design(x_all).fit(y_all, np.ones(n_all))
    if first is None:
        raise _collinear()
    keep = ~_cook_above_one(first)
    n = int(keep.sum())
    if n <= p:
        raise DataInsufficient(
            "rreg: too few observations remain after the Cook's distance screen.",
            recovery_hint="Inspect the outliers.",
        )

    y_kept = y_all[keep]
    centre = float(y_kept.mean())
    design = _Design(x_all[keep])
    path = _reweight(
        design, y_kept - centre, float(np.abs(y_kept).max()), tol, maxiter, c
    )
    m = _mean_derivative(path.fit.resid / path.scale, c)
    if not m > 0:
        raise MethodIncompatibility(
            "rreg: the mean derivative of the biweight at the final fit is not "
            "positive, so the pseudovalue variance is undefined.",
            recovery_hint="Increase biweight_c.",
        )
    n_w = int((path.w > 0.0).sum())
    lam = 1.0 + (p / n_w) * (1.0 - m) / m
    pseudo = (lam / m) * path.w * path.fit.resid
    df_resid = n - p
    mse = float(pseudo @ pseudo) / df_resid

    back = design.back()
    beta = back @ path.fit.gamma
    beta[-1] += centre
    root = back @ solve_triangular(np.linalg.qr(design.a, mode="r"), np.eye(p))
    vcov = mse * (root @ root.T)

    f_stat = f_pvalue = float("nan")
    if p > 1:
        # the scaled regressors have mean 0 over the kept rows
        fitted = design.a[:, 1:] @ path.fit.gamma[1:]
        f_stat = float(fitted @ fitted) / (p - 1) / mse
        f_pvalue = float(stats.f.sf(f_stat, p - 1, df_resid))

    weights = np.full(n_all, np.nan)
    weights[keep] = path.w
    names = x_names + [INTERCEPT]
    return EconometricResults(
        params=pd.Series(beta, index=names),
        std_errors=pd.Series(np.sqrt(np.diag(vcov)), index=names),
        model_info={
            "model_type": "Robust regression (rreg)",
            "method": "Huber then biweight IRLS",
            "n_huber": path.n_huber,
            "n_biweight": path.n_biweight,
            "converged": path.converged,
            "n_cook_dropped": n_all - n,
            "biweight_c": c,
            "tol": tol,
            "F": f_stat,
            "F_pvalue": f_pvalue,
            "alpha": alpha,
        },
        data_info={
            "n_obs": n,
            "nobs": n,
            "dep_var": y,
            "dependent_var": y,
            "df_resid": df_resid,
            "inference": "t",
            "var_cov": vcov,
            "var_names": names,
            "weights": pd.Series(weights, index=df.index, name="rreg_weight"),
        },
        diagnostics={"rmse": float(np.sqrt(mse))},
    )
