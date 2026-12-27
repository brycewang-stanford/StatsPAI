"""Extended regression models: ``sp.eregress``, ``sp.eprobit``,
``sp.eoprobit`` and ``sp.eintreg`` (Stata's commands of the same names).

A linear, probit, ordered probit or interval regression with any mix of
endogenous covariates (continuous, binary or ordinal), endogenous sample
selection, and an exogenous or endogenous treatment, estimated by full
maximum likelihood under joint normality of all the errors. The likelihood
is in :mod:`._erm_core`.
"""

from __future__ import annotations

from typing import Any, Optional, Sequence, Union

import pandas as pd

from .._input_validation import drops_zero_weights
from ..core._call_record import records_call
from ..exceptions import MethodIncompatibility
from ._erm_build import fit_erm
from ._erm_result import ERMResult

Formulas = Union[str, Sequence[str]]

_OPTIONS = """
    endogenous : str or list of str, optional
        One equation per endogenous covariate, e.g. ``"w ~ x1 + z"`` (Stata
        ``endogenous(w = x1 z)``). The exogenous covariates that belong in
        the equation have to be written out. The variable itself enters the
        outcome equation without being listed there.
    endogenous_kind : {"linear", "probit", "oprobit"} or list, default "linear"
        Model of each endogenous covariate: continuous, binary or ordinal.
        A binary or ordinal covariate enters the outcome equation through
        indicators of its levels.
    select : str, optional
        Selection equation, ``"s ~ x1 + z"`` with ``s`` equal to 1 where the
        outcome is observed (Stata ``select()``).
    entreat : str, optional
        Endogenous treatment assignment, ``"t ~ x1 + z"``; a probit with two
        levels, an ordered probit with more (Stata ``entreat()``).
    extreat : str, optional
        Name of an exogenous treatment (Stata ``extreat()``).
    interact : bool, default True
        Give every treatment level its own coefficients, as Stata does;
        ``False`` adds only an intercept shift (``nointeract``; for the
        cutpoints of :func:`statspai.eoprobit` see ``cuts_interact``).
    povariance, pocorrelation : bool, default False
        Let the outcome's error variance, and its correlations with the
        other errors, differ between treatment levels.
    nomain : bool, default False
        Do not add the endogenous covariates to the outcome equation
        (write the terms you want in ``formula``).
    vce : {"oim", "robust", "cluster"}, optional
        Covariance of the estimates: inverse observed information (default),
        sandwich times ``N/(N-1)``, or cluster sandwich times ``G/(G-1)``.
    cluster : str, optional
        Cluster identifier; implies ``vce="cluster"``.
    weights : str, optional
        Column of non-negative weights.
    weights_as : {"frequency", "sampling"}, optional
        How to read ``weights``; ``"sampling"`` (Stata ``[pw=]``) goes with a
        robust covariance, ``"frequency"`` is the default reading.
    maxiter : int, default 100
        Newton-Raphson iterations.
    tol : float, default 1e-8
        Convergence criterion on ``g'(-H)^{-1}g``.
    alpha : float, default 0.05
        Level of the reported intervals.
"""

_NOTES = """
    All errors are jointly normal with an unrestricted correlation matrix;
    the error variance of a probit or ordered equation is one. A single
    nonzero correlation with the outcome error is the evidence of
    endogeneity (``"/corr(e.w,e.y)"``). The likelihood of a row is a normal
    density times a normal probability with one dimension per discrete
    equation; up to four discrete equations are supported.

    Identification off the functional form alone is fragile: an endogenous
    covariate, a treatment or a selection rule should have a covariate of
    its own that is left out of the outcome equation.

    The estimates, standard errors and treatment effects follow Stata 18's
    command. [@roodman2011fitting] describes the same class of models.
"""


def _documented(func: Any) -> Any:
    func.__doc__ = func.__doc__.replace("    {OPTIONS}", _OPTIONS.strip("\n")).replace(
        "    {NOTES}", _NOTES.strip("\n")
    )
    return func


@records_call("eregress")
@drops_zero_weights("eregress", recorded=False)
@_documented
def eregress(
    formula: str,
    data: pd.DataFrame,
    *,
    endogenous: Optional[Formulas] = None,
    endogenous_kind: Union[str, Sequence[str]] = "linear",
    select: Optional[str] = None,
    entreat: Optional[str] = None,
    extreat: Optional[str] = None,
    interact: bool = True,
    povariance: bool = False,
    pocorrelation: bool = False,
    nomain: bool = False,
    vce: Optional[str] = None,
    cluster: Optional[str] = None,
    weights: Optional[str] = None,
    weights_as: Optional[str] = None,
    maxiter: int = 100,
    tol: float = 1e-8,
    alpha: float = 0.05,
) -> ERMResult:
    """
    Linear regression with endogenous covariates, sample selection and
    treatment (Stata ``eregress``).

    Parameters
    ----------
    formula : str
        Outcome equation over the exogenous covariates, ``"y ~ x1 + x2"``.
    data : pd.DataFrame
        Rows with a missing value in a variable used are dropped, except
        that the outcome may be missing where the selection indicator is 0.
    {OPTIONS}

    Returns
    -------
    ERMResult
        ``params``, ``std_errors``, ``tidy()``, ``summary()``,
        ``teffects()`` (Stata ``estat teffects``), ``margins()`` and
        ``predict()``.

    Notes
    -----
    {NOTES}

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(1)
    >>> x, z, u, v = rng.normal(size=(4, 1000))
    >>> t = (0.3 * x + z + u > 0).astype(int)
    >>> df = pd.DataFrame({"t": t, "x": x, "z": z})
    >>> df["y"] = 1 + x + 2 * t + 0.7 * u + v
    >>> res = sp.eregress("y ~ x", df, entreat="t ~ x + z")
    >>> bool(abs(res.teffects()["estimate"][0] - 2) < 0.4)
    True
    >>> bool(res.params["/corr(e.t,e.y)"] > 0.2)
    True

    References
    ----------
    [@roodman2011fitting]
    """
    return fit_erm(
        "eregress",
        "linear",
        formula,
        data,
        None,
        None,
        endogenous,
        endogenous_kind,
        select,
        entreat,
        extreat,
        interact,
        povariance,
        pocorrelation,
        nomain,
        vce,
        cluster,
        weights,
        weights_as,
        maxiter,
        tol,
        alpha,
    )


@records_call("eprobit")
@drops_zero_weights("eprobit", recorded=False)
@_documented
def eprobit(
    formula: str,
    data: pd.DataFrame,
    *,
    endogenous: Optional[Formulas] = None,
    endogenous_kind: Union[str, Sequence[str]] = "linear",
    select: Optional[str] = None,
    entreat: Optional[str] = None,
    extreat: Optional[str] = None,
    interact: bool = True,
    pocorrelation: bool = False,
    nomain: bool = False,
    vce: Optional[str] = None,
    cluster: Optional[str] = None,
    weights: Optional[str] = None,
    weights_as: Optional[str] = None,
    maxiter: int = 100,
    tol: float = 1e-8,
    alpha: float = 0.05,
) -> ERMResult:
    """
    Probit regression with endogenous covariates, sample selection and
    treatment (Stata ``eprobit``).

    Parameters
    ----------
    formula : str
        Outcome equation, ``"y ~ x1 + x2"`` with ``y`` coded 0 / 1.
    data : pd.DataFrame
        Rows with a missing value in a variable used are dropped, except
        that the outcome may be missing where the selection indicator is 0.
    {OPTIONS}

    Returns
    -------
    ERMResult
        See :func:`statspai.eregress`. Margins and treatment effects are on
        the probability scale.

    Notes
    -----
    {NOTES}

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(3)
    >>> x, z, u, v = rng.normal(size=(4, 1000))
    >>> w = 0.5 * x + z + u
    >>> y = (0.5 * x + 0.5 * w - 0.6 * u + 0.8 * v > 0).astype(int)
    >>> df = pd.DataFrame({"y": y, "w": w, "x": x, "z": z})
    >>> res = sp.eprobit("y ~ x", df, endogenous="w ~ x + z")
    >>> bool(res.params["/corr(e.w,e.y)"] < -0.4)
    True

    References
    ----------
    [@roodman2011fitting]
    """
    return fit_erm(
        "eprobit",
        "probit",
        formula,
        data,
        None,
        None,
        endogenous,
        endogenous_kind,
        select,
        entreat,
        extreat,
        interact,
        False,
        pocorrelation,
        nomain,
        vce,
        cluster,
        weights,
        weights_as,
        maxiter,
        tol,
        alpha,
    )


@records_call("eoprobit")
@drops_zero_weights("eoprobit", recorded=False)
@_documented
def eoprobit(
    formula: str,
    data: pd.DataFrame,
    *,
    endogenous: Optional[Formulas] = None,
    endogenous_kind: Union[str, Sequence[str]] = "linear",
    select: Optional[str] = None,
    entreat: Optional[str] = None,
    extreat: Optional[str] = None,
    interact: bool = True,
    pocorrelation: bool = False,
    nomain: bool = False,
    vce: Optional[str] = None,
    cluster: Optional[str] = None,
    weights: Optional[str] = None,
    weights_as: Optional[str] = None,
    maxiter: int = 100,
    tol: float = 1e-8,
    alpha: float = 0.05,
    cuts_interact: Optional[bool] = None,
) -> ERMResult:
    """
    Ordered probit regression with endogenous covariates, sample selection
    and treatment (Stata ``eoprobit``).

    Parameters
    ----------
    formula : str
        Outcome equation, ``"y ~ x1 + x2"``; the categories of ``y`` are
        ordered by value. There is no intercept: the cutpoints take its
        place, with a set per treatment level (see ``cuts_interact``).
    data : pd.DataFrame
        Rows with a missing value in a variable used are dropped, except
        that the outcome may be missing where the selection indicator is 0.
    {OPTIONS}
    cuts_interact : bool, optional
        Give every treatment level its own cutpoints. ``None``, the default,
        does what ``interact`` says, so that ``interact=False`` is Stata's
        ``nointeract nocutsinteract``. Stata treats the two separately:
        ``nointeract`` alone is ``interact=False, cuts_interact=True`` and
        ``nocutsinteract`` alone is ``cuts_interact=False``.

    Returns
    -------
    ERMResult
        See :func:`statspai.eregress`. Margins and treatment effects are
        reported for the probability of every category.

    Notes
    -----
    {NOTES}

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(5)
    >>> x, z, u, v = rng.normal(size=(4, 1000))
    >>> w = z + u
    >>> star = x + 0.5 * w + 0.6 * u + 0.8 * v
    >>> df = pd.DataFrame({"y": np.digitize(star, [-0.5, 1.0]), "w": w})
    >>> res = sp.eoprobit("y ~ x", df.assign(x=x, z=z), endogenous="w ~ z")
    >>> bool(abs(res.params["y:w"] - 0.5) < 0.15)
    True

    References
    ----------
    [@roodman2011fitting]
    """
    return fit_erm(
        "eoprobit",
        "oprobit",
        formula,
        data,
        None,
        None,
        endogenous,
        endogenous_kind,
        select,
        entreat,
        extreat,
        interact,
        False,
        pocorrelation,
        nomain,
        vce,
        cluster,
        weights,
        weights_as,
        maxiter,
        tol,
        alpha,
        cuts_interact,
    )


@records_call("eintreg")
@drops_zero_weights("eintreg", recorded=False)
@_documented
def eintreg(
    formula: str,
    data: pd.DataFrame,
    *,
    endogenous: Optional[Formulas] = None,
    endogenous_kind: Union[str, Sequence[str]] = "linear",
    select: Optional[str] = None,
    entreat: Optional[str] = None,
    extreat: Optional[str] = None,
    interact: bool = True,
    povariance: bool = False,
    pocorrelation: bool = False,
    nomain: bool = False,
    vce: Optional[str] = None,
    cluster: Optional[str] = None,
    weights: Optional[str] = None,
    weights_as: Optional[str] = None,
    maxiter: int = 100,
    tol: float = 1e-8,
    alpha: float = 0.05,
) -> ERMResult:
    """
    Interval regression with endogenous covariates, sample selection and
    treatment (Stata ``eintreg``).

    Parameters
    ----------
    formula : str
        ``"lo + hi ~ x1 + x2"`` with the columns that hold the lower and
        upper end of each interval, as in :func:`statspai.intreg`: equal
        ends are an exact value, a missing lower end is left censoring and a
        missing upper end right censoring. A row with both ends missing is
        dropped (or not selected).
    data : pd.DataFrame
        Rows with a missing value in another variable used are dropped.
    {OPTIONS}

    Returns
    -------
    ERMResult
        See :func:`statspai.eregress`. Predictions are of the uncensored
        outcome.

    Notes
    -----
    {NOTES}

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(2)
    >>> z, u, v = rng.normal(size=(3, 800))
    >>> w = z + u
    >>> y = 1 + w + 0.5 * u + v
    >>> df = pd.DataFrame({"lo": np.floor(y), "hi": np.floor(y) + 1, "w": w})
    >>> res = sp.eintreg("lo + hi ~ 1", df.assign(z=z), endogenous="w ~ z")
    >>> bool(abs(res.params["lo:w"] - 1) < 0.2)
    True

    References
    ----------
    [@roodman2011fitting]
    """
    if not isinstance(formula, str) or "~" not in formula:
        raise MethodIncompatibility(
            f"eintreg: formula must read 'lo + hi ~ x'; got {formula!r}.",
            recovery_hint="Name the two bound columns left of '~'.",
        )
    ends = [s.strip() for s in formula.split("~", 1)[0].split("+")]
    if len(ends) != 2:
        raise MethodIncompatibility(
            f"eintreg: the left-hand side of {formula!r} must name the lower "
            "and the upper bound.",
            recovery_hint="Write 'lo + hi ~ x1 + x2'.",
        )
    return fit_erm(
        "eintreg",
        "interval",
        f"{ends[0]} ~ {formula.split('~', 1)[1]}",
        data,
        ends[0],
        ends[1],
        endogenous,
        endogenous_kind,
        select,
        entreat,
        extreat,
        interact,
        povariance,
        pocorrelation,
        nomain,
        vce,
        cluster,
        weights,
        weights_as,
        maxiter,
        tol,
        alpha,
    )
