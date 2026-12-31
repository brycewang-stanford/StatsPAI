"""Nonlinear least squares.

The model is ``y = m(x, theta) + e`` with ``m`` known up to the parameter
vector. The estimate minimises the sum of squared residuals; its covariance
is that of a linear regression on the *linearised* regressors, the columns
of the Jacobian ``d m / d theta'`` at the estimate.

The regression function is given either as a formula with the parameters in
braces, ``"y ~ {a} + {b} * x^{c}"``, or as a Python function of the
parameters and the data.
"""

from __future__ import annotations

import re
import warnings
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Union, cast

import numpy as np
import pandas as pd
from scipy import optimize

from .._frame_input import accepts_frames
from .._input_validation import check_columns, weight_rule
from ..core._call_record import records_call
from ..core._vcov import sandwich_vcov
from ..core._vcov_spec import cluster_from_vce
from ..core.results import EconometricResults
from ..exceptions import (
    ConvergenceWarning,
    DataInsufficient,
    MethodIncompatibility,
    NumericalInstability,
    StatsPAIWarning,
)

__all__ = ["nls"]

_PARAM = re.compile(r"\{\s*([^\W\d]\w*)\s*(?:=\s*([^{}]+?)\s*)?\}")
_VCE = ("ols", "hc1", "hc2", "hc3", "cluster", "opg")
#: The relative offset below which the fit counts as converged: the default
#: ``tol`` of R's ``nls``.
_CONVERGED_OFFSET = 1e-5
#: Gauss-Newton steps of the finish: at most ``_POLISH_STEPS`` while the
#: relative offset is above ``_CONVERGED_OFFSET``, and ``_POLISH_FEW`` once
#: it is below.
_POLISH_STEPS = 500
_POLISH_FEW = 50


def _upcast_low_precision(data: pd.DataFrame) -> pd.DataFrame:
    """``data`` with float16 / float32 columns as float64.

    The regression function is evaluated on the caller's columns. Arithmetic
    on a float32 column stays float32, so the fitted values, the difference
    Jacobian and the sum of squares carry seven digits: the search stops
    where float32 rounding hides the slope (Cameron and Trivedi's chapter 3
    data come as float32 and gave an AGE coefficient of 3.6144 instead of
    Stata's 3.6260). Stata computes in double whatever the storage type.
    """
    low = [
        c
        for c in data.columns
        if pd.api.types.is_float_dtype(data[c].dtype)
        and np.dtype(getattr(data[c].dtype, "numpy_dtype", data[c].dtype)).itemsize < 8
    ]
    if not low:
        return data
    return data.astype({c: "float64" for c in low})


def _operand_end(text: str, i: int) -> int:
    """Index just past the operand of a power that starts at ``text[i]``: an
    optional sign, then a bracketed group, or a name / number possibly
    followed by a call's parentheses."""
    n = len(text)
    while i < n and text[i] == " ":
        i += 1
    if i < n and text[i] in "+-":
        i += 1
    while i < n and text[i] == " ":
        i += 1
    pairs = {"(": ")", "{": "}", "[": "]"}
    if i < n and text[i] in pairs:
        opening, closing, depth = text[i], pairs[text[i]], 0
        while i < n:
            depth += text[i] == opening
            depth -= text[i] == closing
            i += 1
            if depth == 0:
                break
        return i
    while i < n and (text[i].isalnum() or text[i] in "._"):
        i += 1
    if i < n and text[i] == "(":
        return _operand_end(text, i)
    return i


def _python_powers(right: str) -> str:
    """Read Python's ``**`` as the power operator ``^``.

    The expression reader treats ``a ^ b ^ c`` as ``(a ^ b) ^ c``, as Stata
    does, while Python's ``a ** b ** c`` is ``a ** (b ** c)``. A chain of
    powers written with ``**`` is therefore refused rather than silently
    read the other way round.
    """
    if "**" not in right:
        return right
    if "^" in right:
        raise MethodIncompatibility(
            "sp.nls: the formula mixes '**' and '^' for powers; the two "
            "group differently in a chain of powers.",
            recovery_hint="Write every power with one of them.",
        )
    start = 0
    while True:
        at = right.find("**", start)
        if at < 0:
            break
        end = _operand_end(right, at + 2)
        follow = right[end:].lstrip(" ")
        if follow.startswith("**") or follow.startswith("^"):
            raise MethodIncompatibility(
                "sp.nls: a chain of powers such as 'a ** b ** c' is "
                "ambiguous here (Python reads it as a ** (b ** c), the "
                "expression reader as (a ** b) ** c).",
                recovery_hint="Add parentheses: 'a ** (b ** c)'.",
            )
        start = at + 2
    return right.replace("**", "^")


def _weight_vector(weights: Any, data: pd.DataFrame) -> Optional[np.ndarray]:
    """The weights as floats aligned with the rows of ``data``."""
    if weights is None:
        return None
    if isinstance(weights, str):
        check_columns(data, {"weights": weights}, function="sp.nls")
        w: np.ndarray = pd.to_numeric(data[weights], errors="coerce").to_numpy(
            dtype=float
        )
    else:
        w = np.asarray(weights, dtype=float).ravel()
        if w.size != len(data):
            raise MethodIncompatibility(
                f"sp.nls: {w.size} weights for {len(data)} rows of data.",
                recovery_hint="Pass one weight per row, or a column name.",
            )
    if np.any(w[np.isfinite(w)] < 0) or np.any(np.isinf(w)):
        raise MethodIncompatibility(
            "sp.nls: weights must be non-negative and finite.",
            recovery_hint="Check the weight column.",
        )
    return w


def _formula_function(
    formula: str, data: pd.DataFrame, start: Dict[str, float]
) -> tuple:
    """(outcome column, parameter names, f(theta) -> fitted values) for a
    formula with ``{parameters}``; ``{name=value}`` adds a starting value."""
    from ..agent._translation._stata_expr import StataExprError, evaluate

    if "~" not in formula:
        raise MethodIncompatibility(
            "sp.nls: the formula needs an outcome, 'y ~ {a} + {b} * x'.",
            recovery_hint="Write the outcome, a tilde, then the regression "
            "function with its parameters in braces.",
        )
    left, right = (part.strip() for part in formula.split("~", 1))
    right = _python_powers(right)
    check_columns(
        data,
        {"y": left},
        function="sp.nls",
        extra_hint="Transform the outcome into a column first.",
    )
    names: List[str] = []
    for name, value in _PARAM.findall(right):
        if name not in names:
            names.append(name)
        if value and name not in start:
            try:
                start[name] = float(value)
            except ValueError:
                raise MethodIncompatibility(
                    f"sp.nls: the starting value {value!r} of {{{name}}} is "
                    "not a number.",
                    recovery_hint="Write {name=0.5}, or pass start={...}.",
                ) from None
    if not names:
        raise MethodIncompatibility(
            "sp.nls: the formula has no parameter. Parameters are written "
            "in braces: 'y ~ {a} + {b} * x'.",
            recovery_hint="For a model that is linear in its coefficients "
            "use sp.regress.",
        )
    # A parameter lives in its own namespace: {b} may share its name with a
    # column b. Inside the expression each parameter gets a private name.
    private = {n: f"_nls_parameter_{n}" for n in names}
    expression = _PARAM.sub(lambda m: private[m.group(1)], right)

    def fitted(theta: np.ndarray) -> np.ndarray:
        scalars = {private[name]: float(v) for name, v in zip(names, theta)}
        try:
            value = evaluate(expression, data, {"scalars": scalars})
        except StataExprError as exc:
            raise MethodIncompatibility(
                f"sp.nls: cannot evaluate the regression function: {exc}",
                recovery_hint="Operators + - * / ^, comparisons and the "
                "functions ln, exp, sqrt, abs, normal, cond ... are read; "
                "for anything else pass a Python function.",
            ) from exc
        return np.asarray(value, dtype=float)

    return left, names, fitted


def _default_steps(theta: np.ndarray) -> np.ndarray:
    steps: np.ndarray = np.finfo(float).eps ** (1.0 / 3.0) * np.maximum(
        np.abs(theta), 1.0
    )
    return steps


def _jacobian(
    f: Callable[[np.ndarray], np.ndarray],
    theta: np.ndarray,
    steps: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Central differences, one parameter at a time."""
    if steps is None:
        steps = _default_steps(theta)
    columns = []
    for j in range(theta.size):
        h = float(steps[j])
        up, down = theta.copy(), theta.copy()
        up[j] += h
        down[j] -= h
        columns.append((f(up) - f(down)) / (2.0 * h))
    return np.column_stack(columns)


def _forward_jacobian(
    f: Callable[[np.ndarray], np.ndarray], theta: np.ndarray, delta: float = 4e-7
) -> np.ndarray:
    """Forward differences with the step of Stata's ``nl``,
    ``delta * (|theta_j| + delta)``."""
    value = f(theta)
    columns = []
    for j in range(theta.size):
        up = theta.copy()
        up[j] += delta * (abs(theta[j]) + delta)
        columns.append((f(up) - value) / (up[j] - theta[j]))
    return np.column_stack(columns)


def _difference_steps(
    f: Callable[[np.ndarray], np.ndarray], theta: np.ndarray
) -> np.ndarray:
    """Difference steps sized by what each parameter does to the function.

    The truncation error of a central difference is governed by how much
    the step moves the *function*, not the parameter. A step of
    ``eps^(1/3) * max(|theta_j|, 1)`` is right when a unit change of
    ``theta_j`` changes the function by about its own size. In
    ``exp(... + theta_j * x_j)`` with ``x_j`` in the thousands (a squared
    age) it changes it by a factor ``exp(x_j)``: the default step then
    perturbs the linear index by 0.05 and the Jacobian column carries a
    relative error of 4e-4. That moved the reported minimum by 1e-4 and the
    robust standard errors by 3e-3 on the exponential-mean regression of
    Cameron and Trivedi's chapter 20.

    A first Jacobian at the default steps gives the sensitivities
    ``|J_ij| / (|f_i| + mean|f|)``; the step of parameter *j* is then
    ``eps^(1/3)`` over the largest of them, so no observation's function
    value moves by more than about ``eps^(1/3)`` relative. Steps are never
    larger than the default and never smaller than 1e-4 of it (a single
    extreme observation must not push the step into rounding error for all
    the others). Well-scaled problems keep the default.
    """
    base = _default_steps(theta)
    with np.errstate(all="ignore"):
        value = np.asarray(f(theta), dtype=float)
        J = _jacobian(f, theta, base)
    ok = np.isfinite(value) & np.all(np.isfinite(J), axis=1)
    if not ok.any():
        return base
    level = np.abs(value[ok]) + float(np.mean(np.abs(value[ok])))
    if not np.all(level > 0):
        return base
    sensitivity = np.max(np.abs(J[ok]) / level[:, None], axis=0)
    with np.errstate(divide="ignore"):
        wanted = np.finfo(float).eps ** (1.0 / 3.0) / sensitivity
    steps: np.ndarray = np.clip(wanted, 1e-4 * base, base)
    return steps


def _relative_offset(J: np.ndarray, resid: np.ndarray) -> tuple:
    """Relative offset and the Gauss-Newton step at a point.

    With ``J = Q R`` the residual splits into its projection on the tangent
    plane, ``Q'r``, and the part orthogonal to it. At a least-squares
    solution the first is zero; the criterion is their ratio, each per
    degree of freedom:
    ``sqrt((|Q'r|^2 / k) / ((|r|^2 - |Q'r|^2) / (n - k)))``.
    It does not depend on the scale of the outcome or of any parameter,
    which a relative change of the sum of squares does. This is the
    convergence criterion of R's ``nls``.

    Returns ``(offset, step)``; ``step`` is ``None`` when ``J`` is rank
    deficient to working precision.
    """
    n, k = J.shape
    length = np.sqrt(np.einsum("ij,ij->j", J, J))
    if not np.all(np.isfinite(J)) or not np.all(length > 0):
        return float("nan"), None
    Q, R = np.linalg.qr(J / length)
    d = np.abs(np.diag(R))
    if d.min() <= 1e-12 * d.max():
        return float("nan"), None
    qtr = Q.T @ resid
    tangent = float(qtr @ qtr)
    normal = max(float(resid @ resid) - tangent, 0.0)
    step = np.linalg.solve(R, qtr) / length
    if normal <= 0.0:
        # an exact fit: nothing to compare the tangent component with
        return (0.0 if tangent <= 0.0 else float("inf")), step
    return float(np.sqrt((tangent / k) / (normal / max(n - k, 1)))), step


def _gauss_newton_polish(
    f: Callable[[np.ndarray], np.ndarray],
    yv: np.ndarray,
    theta: np.ndarray,
    steps: Optional[np.ndarray] = None,
    target: float = 1e-10,
    max_steps: int = _POLISH_STEPS,
    few_steps: int = _POLISH_FEW,
) -> tuple:
    """Gauss-Newton steps with step halving from a Levenberg-Marquardt stop.

    MINPACK stops when the sum of squares changes by less than ``ftol``
    relative to itself. Along a flat valley of an ill-conditioned problem
    that happens while the gradient is still far from zero: for the
    exponential-mean regression of Cameron and Trivedi's chapter 20 the
    search stopped with ``|J'r|`` of order 100 and coefficients 1e-4 from
    the minimum. Here the steps continue until the relative offset falls
    below ``target`` or no step lowers the sum of squares any further (the
    floor set by rounding in the residuals).

    Along a long flat ridge Gauss-Newton creeps: the CES production function
    of Henderson and Parmeter's chapter 5 (``delta`` against its bound of 1)
    needed some 400 steps to get from a sum of squares of 589.38 to the
    minimum 588.4688. So the finish takes up to ``max_steps`` steps while
    the offset is above the convergence criterion ``_CONVERGED_OFFSET``,
    but no more than ``few_steps`` once it is below (a converged fit does
    not pay for the long finish).

    Returns ``(theta, relative offset, steps taken, J)`` with ``J`` the
    Jacobian at the returned ``theta`` (``None`` when the function is not
    defined there).
    """
    theta = np.asarray(theta, dtype=float).copy()

    def resid_at(t: np.ndarray) -> Optional[np.ndarray]:
        with np.errstate(all="ignore"):
            r = yv - f(t)
        return r if np.all(np.isfinite(r)) else None

    def jac_at(t: np.ndarray) -> np.ndarray:
        with np.errstate(all="ignore"):
            return _jacobian(f, t, steps)

    resid = resid_at(theta)
    if resid is None:
        return theta, float("nan"), 0, None
    rss = float(resid @ resid)
    J = jac_at(theta)
    offset, step = _relative_offset(J, resid)
    taken = 0
    for _ in range(max_steps):
        if step is None or not np.isfinite(offset) or offset < target:
            break
        if taken >= few_steps and offset <= _CONVERGED_OFFSET:
            break
        t = 1.0
        r_new: Optional[np.ndarray] = None
        J_new: Optional[np.ndarray] = None
        accepted = False
        for _ in range(30):
            cand = theta + t * step
            r_new = resid_at(cand)
            if r_new is not None and float(r_new @ r_new) < rss:
                accepted = True
                break
            t *= 0.5
        if not accepted:
            # Within offset^2 of the minimum the sum of squares no longer
            # resolves a step (it is flat to second order), but the offset,
            # which is first order in the distance, still does: take the
            # full step when it halves the offset and leaves the sum of
            # squares unchanged to rounding.
            cand = theta + step
            r_new = resid_at(cand)
            if r_new is None:
                break
            if float(r_new @ r_new) > rss * (1.0 + 64.0 * np.finfo(float).eps):
                break
            J_new = jac_at(cand)
            off_new, _ = _relative_offset(J_new, r_new)
            if not (np.isfinite(off_new) and off_new < 0.5 * offset):
                break
        resid = cast(np.ndarray, r_new)
        theta, rss = cand, float(resid @ resid)
        taken += 1
        J = J_new if J_new is not None else jac_at(theta)
        offset, step = _relative_offset(J, resid)
    return theta, offset, taken, J


_WHAT = ("mean", "link", "confidence", "prediction")


def _opg_vcov(J: np.ndarray, resid: np.ndarray, names: List[str]) -> np.ndarray:
    """Outer-product-of-gradients covariance of the normal likelihood.

    ``J`` and ``resid`` are the Jacobian and the residuals on the rows
    scaled by the square root of the weights. The scores are those of
    ``(theta, ln sigma)`` with ``sigma^2 = RSS / n`` concentrated in; the
    ``theta`` block of the inverse is returned.
    """
    n = resid.size
    s2 = float(resid @ resid) / n
    scores = np.column_stack([J * (resid / s2)[:, None], resid**2 / s2 - 1.0])
    # equilibrate: the outer product carries the squared units of every
    # parameter, and its inverse must not depend on them
    size = np.sqrt(np.einsum("ij,ij->j", scores, scores))
    if not np.all(size > 0) or np.linalg.cond(scores / size) > 1e10:
        raise NumericalInstability(
            "sp.nls: the outer product of the scores is singular, so "
            "vce='opg' is not defined (an exact fit, or fewer residuals that "
            "differ from zero than parameters).",
            recovery_hint="Use vce='robust'.",
            diagnostics={"parameters": names},
        )
    R = np.linalg.qr(scores / size, mode="r")
    inv = np.linalg.inv(R)
    V: np.ndarray = (inv @ inv.T) / np.outer(size, size)
    return V[:-1, :-1]


def _check_what(what: str, alpha: float, who: str) -> None:
    if what not in _WHAT:
        raise MethodIncompatibility(
            f"{who}: `what` must be one of {_WHAT}; got {what!r}.",
            diagnostics={"what": repr(what)},
        )
    if not 0.0 < float(alpha) < 1.0:
        raise MethodIncompatibility(
            f"{who}: alpha must lie strictly between 0 and 1; got {alpha!r}.",
            recovery_hint="Use alpha=0.05 for 95% intervals.",
        )


def _interval_frame(
    result: EconometricResults,
    yhat: np.ndarray,
    gradient: np.ndarray,
    what: str,
    alpha: float,
    index: Any,
) -> pd.DataFrame:
    """``yhat`` with a delta-method interval: for the mean
    (``'confidence'``) or, adding the error variance, for a new
    observation (``'prediction'``)."""
    from .._deferred import stats

    cov = np.asarray(result.data_info["var_cov"], dtype=float)
    var = np.maximum(np.einsum("ij,jk,ik->i", gradient, cov, gradient), 0.0)
    df_resid = result.data_info.get("df_resid", np.inf)
    if what == "prediction":
        if result.data_info.get("weights") is not None:
            raise MethodIncompatibility(
                "sp.nls predict: after a weighted fit the error variance of a "
                "new observation depends on its weight, which is not known.",
                recovery_hint="Use what='confidence' for the interval of the " "mean.",
            )
        dof = result.data_info["nobs"] - len(result.params)
        var = var + float(result.data_info["rss"]) / dof
    crit = (
        float(stats.t.ppf(1.0 - alpha / 2.0, df_resid))
        if np.isfinite(df_resid)
        else float(stats.norm.ppf(1.0 - alpha / 2.0))
    )
    se = np.sqrt(var)
    return pd.DataFrame(
        {"yhat": yhat, "se": se, "lower": yhat - crit * se, "upper": yhat + crit * se},
        index=index,
    )


class _NLSResults(EconometricResults):
    """A nonlinear least-squares fit. The coefficients are parameters of
    the regression function, not weights on columns, so prediction
    evaluates the function."""

    _nls_formula: Optional[str] = None
    _nls_function: Any = None

    def _nls_fitted(self, data: pd.DataFrame) -> Callable[[np.ndarray], np.ndarray]:
        names = [str(n) for n in self.params.index]
        if self._nls_formula is not None:
            return cast(
                Callable[[np.ndarray], np.ndarray],
                _formula_function(self._nls_formula, data, {})[2],
            )
        user = self._nls_function

        def fitted(theta: np.ndarray) -> np.ndarray:
            params = {n: float(v) for n, v in zip(names, theta)}
            return np.asarray(user(params, data), dtype=float)

        return fitted

    @accepts_frames
    def predict(
        self,
        data: Optional[pd.DataFrame] = None,
        what: str = "mean",
        alpha: float = 0.05,
    ) -> Union[np.ndarray, pd.DataFrame]:
        """The regression function at the estimates.

        ``data`` holds the columns the function uses (the outcome is not
        needed); without it the estimation sample is used. ``what`` is
        ``'mean'`` (``'link'`` is the same thing here), ``'confidence'``
        for a delta-method interval of the mean, or ``'prediction'`` for
        an interval of a new observation, which adds the error variance
        and assumes homoskedastic errors. Rows where the function is not
        defined come back as ``nan``.
        """
        _check_what(what, alpha, "sp.nls predict")
        theta = np.asarray(self.params, dtype=float)
        if data is None:
            yhat = np.asarray(self.data_info["fitted_values"], dtype=float)
            if what in ("mean", "link"):
                return yhat
            gradient = np.asarray(self.data_info["X"], dtype=float)
            index = self.data_info.get("sample_index")
        else:
            if not isinstance(data, pd.DataFrame):
                raise MethodIncompatibility(
                    "sp.nls predict: data must be a pandas DataFrame.",
                    diagnostics={"data_type": data.__class__.__name__},
                )
            outcome = self.data_info.get("dependent_var")
            if self._nls_formula is not None and outcome not in data.columns:
                # the formula parser checks the outcome; it is not used
                data = data.assign(**{str(outcome): np.nan})
            f = self._nls_fitted(data)
            with np.errstate(all="ignore"):
                yhat = np.asarray(f(theta), dtype=float)
                if what in ("mean", "link"):
                    return yhat
                gradient = _jacobian(f, theta)
            index = data.index
        return _interval_frame(self, yhat, gradient, what, alpha, index)


@records_call("nls")
@weight_rule("nls")
def nls(
    formula: Union[str, Callable[..., Any]],
    data: pd.DataFrame,
    start: Optional[Union[Mapping[str, float], Sequence[float], float]] = None,
    *,
    y: Optional[str] = None,
    vce: str = "ols",
    cluster: Optional[str] = None,
    tol: float = 1e-10,
    maxiter: int = 1000,
    alpha: float = 0.05,
    weights: Optional[Union[str, Sequence[float], np.ndarray, pd.Series]] = None,
    weights_as: Optional[str] = None,
    differences: str = "central",
) -> EconometricResults:
    """Nonlinear least squares.

    Parameters
    ----------
    formula : str or callable
        Either ``"y ~ expression"`` with each parameter in braces, such as
        ``"q ~ {a} + ({nu}/{rho}) * ln({d}*k^{rho} + (1-{d})*l^{rho})"``.
        The expression uses column names, numbers, ``+ - * / ^`` (``**``
        is read as ``^``; a chain of powers needs parentheses),
        comparisons (which give 0 / 1) and the functions ``ln`` / ``log``,
        ``exp``, ``sqrt``, ``abs``, ``normal``, ``cond`` and the others of
        :func:`statspai.stata`. A starting value may sit in the braces:
        ``{rho=0.4}``.

        Or a function ``f(params, data)`` that returns the fitted values,
        where ``params`` is a dict of parameter name to value; then ``y``
        names the outcome and ``start`` is required.
    data : pandas.DataFrame
        The data. Rows on which the outcome or the regression function at
        the starting values is missing are dropped (with a warning when the
        function is infinite there: an overflow, not a missing value).
        float32 columns are computed on in double precision, as Stata does.
    start : dict, sequence or number, optional
        Starting values by parameter name. Parameters without one start at
        1 for a formula. The answer can depend on them: a sum of squares
        that is not convex has local minima. With a formula a single number
        starts every parameter there (``{name=value}`` in the formula still
        wins): ``start=0`` is the default of Stata's ``nl``, and the safe
        start for an exponential mean ``exp({b0} + {b1} * x)``, which at 1
        can overflow.
    y : str, optional
        Outcome column when ``formula`` is a function.
    vce : {'ols', 'robust', 'hc2', 'hc3', 'opg'}, default 'ols'
        Covariance estimator; ``'robust'`` is HC1. ``'opg'`` inverts the
        outer product of the per-observation scores of the normal
        log-likelihood in the parameters and ``ln(sigma)``, at the
        estimates and ``sigma^2 = RSS / n``: what Stata reports after
        ``mlexp (lnnormalden(y, m(x, theta), exp({lnsigma}))), vce(opg)``
        (``nl`` itself has no such option). It assumes normal,
        homoskedastic errors, and no ``n - k`` factor is applied.
    cluster : str, optional
        Column to cluster on. Overrides ``vce``.
    tol : float, default 1e-10
        Relative tolerance on the sum of squares, the step and the gradient
        of the Levenberg-Marquardt search. The search is followed by
        Gauss-Newton steps that stop on the relative offset (the
        criterion of R's ``nls``), reported in
        ``model_info['relative_offset']``: on an ill-conditioned problem the
        sum of squares stops changing long before the gradient is zero.
    maxiter : int, default 1000
        Limit on function evaluations.
    alpha : float, default 0.05
        One minus the confidence level.
    weights : str or array-like, optional
        Analytic weights: a column name, or one non-negative number per row
        of ``data``. The estimate minimises ``sum(w * (y - m(x, theta))^2)``.
        The weights are rescaled to average one over the estimation sample,
        as Stata's ``nl [aw=]`` does, so ``Residual SS`` and ``Root MSE``
        are those of Stata; estimates and standard errors do not depend on
        the scale of the weights and equal R's ``nls(weights=)``. Rows with
        a missing or zero weight are dropped.
    weights_as : {'analytic', 'sampling'}, optional
        How to read ``weights``. ``'analytic'`` is what is done anyway;
        ``'sampling'`` (Stata ``[pw=]``) also switches the default
        ``vce='ols'`` to ``'robust'``.
    differences : {'central', 'forward'}, default 'central'
        Numerical derivatives behind the standard errors. ``'forward'`` is
        the rule of Stata's ``nl``: ``(f(b + d) - f(b)) / d`` with
        ``d = 4e-7 (|b| + 4e-7)``, and the variance is that of the
        Gauss-Newton regression of the residuals on these derivatives. For a
        smooth function the two rules agree to about 1e-6, and central
        differences are the more accurate. At a kink of the sum of squares
        they differ: ``'forward'`` gives the derivative from the right,
        ``'central'`` the average of the two one-sided ones. The estimates
        do not depend on this.

    Returns
    -------
    EconometricResults
        Parameter estimates and standard errors. ``data_info['X']`` is the
        Jacobian at the estimate (the linearised regressors), so
        :func:`statspai.test`, :func:`statspai.lincom` and
        :func:`statspai.nlcom` apply. ``model_info`` holds ``converged``,
        ``iterations`` and ``start``. ``predict(data)`` evaluates the
        regression function at the estimates on new data.

        ``converged`` is True when the search stopped on its tolerances
        *and* the relative offset at the estimate is at most 1e-5 (the
        criterion of R's ``nls``); otherwise a ``ConvergenceWarning`` is
        issued. A fit that ends on a flat ridge, where the sum of squares
        hardly changes while the gradient is far from zero, is therefore
        reported as not converged.

    Raises
    ------
    NumericalInstability
        When the Jacobian at the estimate is rank deficient (relative to
        its largest singular value): some parameter is not identified,
        as with two additive constants ``{a} + {b}``. When the sum of
        squares overflowed at the starting values the message says so
        instead: the search never saw a finite objective, and other
        starting values are the remedy, not another model.

    Notes
    -----
    Standard errors use ``n - k`` degrees of freedom, and ``n / (n - k)``
    in the HC1 factor, as Stata's ``nl`` does. R-squared is taken about the
    mean of the outcome when one parameter enters as an additive constant
    (one Jacobian column is constant) and about zero otherwise.

    Inference treats the regression function as smooth in the parameters.
    At a kink (a threshold or change-point parameter) the usual normal
    approximation is poor in small samples, and when a parameter is not
    identified under a null of interest (``{b} * x^{c}`` with ``b = 0``)
    the t and Wald statistics do not have their usual distributions
    [@hansen2022econometrics, chapter 23].

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> x = rng.uniform(1, 5, size=300)
    >>> df = pd.DataFrame({"x": x, "y": 2 + 3 * x**0.5 + rng.normal(size=300)})
    >>> fit = sp.nls("y ~ {a} + {b} * x^{c}", df, start={"c": 1}, vce="robust")
    >>> list(fit.params.index)
    ['a', 'b', 'c']
    >>> same = sp.nls(
    ...     lambda p, d: p["a"] + p["b"] * d["x"] ** p["c"],
    ...     df, start={"a": 1, "b": 1, "c": 1}, y="y", vce="robust",
    ... )
    >>> bool(np.allclose(fit.params, same.params, rtol=1e-6))
    True

    References
    ----------
    hansen2022econometrics
    """
    from ..core._agent_summary import resolve_weights_as

    w_read = resolve_weights_as(
        weights_as, has_weights=weights is not None, native="analytic", entry="sp.nls"
    )
    if w_read == "sampling" and str(vce).lower() == "ols" and cluster is None:
        vce = "robust"
    vce, cluster = cluster_from_vce(vce, cluster, function="nls", native="robust")
    vce = {"robust": "hc1"}.get(str(vce).lower(), str(vce).lower())
    if cluster is not None:
        vce = "cluster"
    if vce not in _VCE or (vce == "cluster" and cluster is None):
        raise MethodIncompatibility(
            f"sp.nls: vce={vce!r} is not 'ols', 'robust', 'hc2', 'hc3' or 'opg'.",
            recovery_hint="Use vce='robust', or cluster='<column>'.",
        )
    if differences not in ("central", "forward"):
        raise MethodIncompatibility(
            f"sp.nls: differences={differences!r} is not 'central' or 'forward'.",
            recovery_hint="'forward' is the rule of Stata's nl.",
        )
    check_columns(data, {"cluster": cluster}, function="sp.nls")

    data = _upcast_low_precision(data)
    start_values: Dict[str, float] = {}
    start_all: Optional[float] = None
    if isinstance(start, Mapping):
        start_values = {str(k): float(v) for k, v in start.items()}
    elif isinstance(start, (int, float, np.integer, np.floating)) and not isinstance(
        start, bool
    ):
        start_all = float(start)
        if not np.isfinite(start_all):
            raise MethodIncompatibility(
                f"sp.nls: start={start!r} is not a finite number.",
                recovery_hint="Pass start=0, a dict, or one value per parameter.",
            )
    if callable(formula):
        check_columns(data, {"y": y}, function="sp.nls")
        if y is None:
            raise MethodIncompatibility(
                "sp.nls: with a function, y= must name the outcome column.",
                recovery_hint="Pass y='<column>'.",
            )
        if not start_values:
            raise MethodIncompatibility(
                "sp.nls: with a function, start= must be a dict of "
                "parameter name to starting value (the parameter names are "
                "read from it).",
                recovery_hint="Pass start={'a': 1.0, 'b': 0.5}.",
            )
        outcome, names = y, list(start_values)
        user = formula

        def build(frame: pd.DataFrame) -> Callable[[np.ndarray], np.ndarray]:
            def fitted(theta: np.ndarray) -> np.ndarray:
                params = {n: float(v) for n, v in zip(names, theta)}
                return np.asarray(user(params, frame), dtype=float)

            return fitted

    else:
        text = str(formula)
        outcome, names, _ = _formula_function(text, data, start_values)
        if start_all is not None:
            start_values = {n: start_values.get(n, start_all) for n in names}
        elif start is not None and not isinstance(start, Mapping):
            values = [float(v) for v in cast(Sequence[float], start)]
            if len(values) != len(names):
                raise MethodIncompatibility(
                    f"sp.nls: {len(values)} starting values for the "
                    f"{len(names)} parameters {names}.",
                    recovery_hint="Pass one value per parameter, or a dict.",
                )
            start_values = dict(zip(names, values))

        def build(frame: pd.DataFrame) -> Callable[[np.ndarray], np.ndarray]:
            return _formula_function(text, frame, {})[2]

    unknown = [n for n in start_values if n not in names]
    if unknown:
        raise MethodIncompatibility(
            f"sp.nls: start= names {unknown}, which are not parameters " f"({names}).",
            recovery_hint="Check the spelling of the parameter names.",
        )
    theta0 = np.array([start_values.get(n, 1.0) for n in names], dtype=float)
    k = theta0.size

    # the estimation sample: outcome and regression function both defined
    y_all = pd.to_numeric(data[outcome], errors="coerce").to_numpy(dtype=float)
    with np.errstate(all="ignore"):
        first = build(data)(theta0)
    keep = np.isfinite(y_all) & np.isfinite(first)
    overflowed = int(np.sum(np.isfinite(y_all) & np.isinf(first)))
    if overflowed:
        warnings.warn(
            f"sp.nls: the regression function is infinite at the starting "
            f"values on {overflowed} rows, which are dropped from the "
            "estimation sample. That is usually an overflow (exp of a large "
            "index), not a missing value.",
            StatsPAIWarning,
            stacklevel=2,
        )
    if cluster is not None:
        keep &= data[cluster].notna().to_numpy()
    w_all = _weight_vector(weights, data)
    if w_all is not None:
        keep &= np.isfinite(w_all) & (w_all > 0)
    frame = data.loc[keep]
    yv = y_all[keep]
    n = int(keep.sum())
    if n <= k:
        raise DataInsufficient(
            f"sp.nls: {n} usable observations for {k} parameters.",
            recovery_hint="Check the starting values: the regression "
            "function must be defined at them.",
        )
    f = build(frame)
    # Weighted least squares is least squares on rows scaled by sqrt(w):
    # the search, the finish and every variance below run on those rows.
    f_raw, y_raw = f, yv
    w_used: Optional[np.ndarray] = None
    if w_all is not None:
        w_used = w_all[keep] / w_all[keep].mean()
        root_w = np.sqrt(w_used)

        def f(theta: np.ndarray) -> np.ndarray:
            scaled: np.ndarray = root_w * f_raw(theta)
            return scaled

        yv = root_w * y_raw

    def residuals(theta: np.ndarray) -> np.ndarray:
        with np.errstate(all="ignore"):
            r = yv - f(theta)
        # outside the domain of the function: a large finite penalty keeps
        # the trust region inside it
        return np.where(np.isfinite(r), r, 1e150)

    overflow_hint = (
        "Parameters without a starting value begin at 1, where an "
        "exponential mean such as exp({b0} + {b1} * x) overflows. Pass "
        "start= (start=0 starts every parameter at 0, as Stata's nl does)."
    )
    # A sum of squares that overflows at the start leaves the search without
    # a finite objective: where it stops says nothing about the model, and
    # whether it stops on a rank-deficient Jacobian depends on the platform.
    # Stata's nl refuses such starting values; so does this.
    with np.errstate(all="ignore"):
        r0 = yv - f(theta0)
        start_overflow = not np.isfinite(float(r0 @ r0))
    if start_overflow:
        raise NumericalInstability(
            "sp.nls: the sum of squared residuals overflows at the starting "
            "values, so the search has no finite objective to minimise.",
            recovery_hint=overflow_hint,
            diagnostics={"start": dict(zip(names, theta0.tolist()))},
        )

    # Difference steps sized at the starting values for the search, and
    # again at its end for the finish and the reported Jacobian.
    search_steps = _difference_steps(f, theta0)

    def search_jacobian(theta: np.ndarray) -> np.ndarray:
        return -_jacobian(f, theta, search_steps)

    fit = optimize.least_squares(
        residuals,
        theta0,
        jac=search_jacobian,
        method="lm",
        xtol=tol,
        ftol=tol,
        gtol=tol,
        max_nfev=maxiter,
    )
    theta = np.asarray(fit.x, dtype=float)
    # Finish on the relative-offset criterion: the Levenberg-Marquardt stop
    # is a relative change of the sum of squares, which says nothing about
    # the gradient on an ill-conditioned problem.
    polish_steps = 0
    rel_offset = float("nan")
    final_steps: Optional[np.ndarray] = None
    J_final: Optional[np.ndarray] = None
    with np.errstate(all="ignore"):
        defined = bool(np.all(np.isfinite(yv - f(theta))))
    # A search that ran out of evaluations is reported where it stopped.
    if defined and fit.status > 0:
        final_steps = _difference_steps(f, theta)
        theta, rel_offset, polish_steps, J_final = _gauss_newton_polish(
            f, yv, theta, final_steps
        )
    with np.errstate(all="ignore"):
        resid = yv - f(theta)
        rss = float(resid @ resid)
    if not np.all(np.isfinite(resid)):
        raise NumericalInstability(
            "sp.nls: the regression function is not defined at the estimate.",
            recovery_hint="Try other starting values.",
        )
    if not np.isfinite(rss):
        raise NumericalInstability(
            "sp.nls: the sum of squared residuals overflows at the estimate.",
            recovery_hint=overflow_hint,
            diagnostics={"start": dict(zip(names, theta0.tolist()))},
        )
    with np.errstate(all="ignore"):
        if differences == "forward":
            J = _forward_jacobian(f, theta)
        else:
            J = J_final if J_final is not None else _jacobian(f, theta, final_steps)
    converged = bool(fit.status > 0)
    if not converged:
        warnings.warn(
            "sp.nls did not converge; the estimates are where the search "
            "stopped. Try other starting values or a larger maxiter.",
            ConvergenceWarning,
            stacklevel=2,
        )
    # Relative, on unit-length columns: two additive constants give two
    # identical columns, whose J'J inverts in floating point to standard
    # errors of order 1e5 without an exception.
    if not np.all(np.isfinite(J)):
        raise NumericalInstability(
            "sp.nls: the Jacobian is not finite at the estimate: the "
            "regression function overflows or leaves its domain within a "
            "difference step of it.",
            recovery_hint=(
                "Try other starting values, or reparametrise so that "
                "the estimate is not at the edge of the parameter space."
            ),
            diagnostics={"parameters": names, "estimate": theta.tolist()},
        )
    length = np.sqrt(np.einsum("ij,ij->j", J, J))
    singular = np.linalg.svd(J / np.where(length > 0, length, 1.0), compute_uv=False)
    try:
        if not np.all(length > 0) or singular.min() <= 1e-8 * singular.max():
            raise np.linalg.LinAlgError("rank-deficient Jacobian")
        bread = np.linalg.inv(J.T @ J)
    except np.linalg.LinAlgError as exc:
        raise NumericalInstability(
            "sp.nls: the Jacobian is rank deficient at the estimate: some "
            "parameter is not identified.",
            recovery_hint="Fix one of the parameters, or change the model.",
            diagnostics={
                "parameters": names,
                "jacobian_condition": float(
                    singular.max() / max(singular.min(), 1e-300)
                ),
            },
        ) from exc
    # A rank-deficient Jacobian (offset nan) has been refused above.
    if converged and not (np.isfinite(rel_offset) and rel_offset <= _CONVERGED_OFFSET):
        converged = False
        warnings.warn(
            f"sp.nls did not converge: the relative offset at the estimate "
            f"is {rel_offset:.3g}, above {_CONVERGED_OFFSET:g} (R nls's "
            "criterion), after "
            f"{polish_steps} Gauss-Newton steps. The sum of squares has "
            "stopped changing while the gradient is not zero: a flat ridge, "
            "a parameter at the edge of its range, or an exact fit. Try "
            "other starting values or reparametrise.",
            ConvergenceWarning,
            stacklevel=2,
        )
    df_resid = n - k
    clusters = None
    resid_v = resid
    if differences == "forward":
        # Zero projection at a smooth minimum, not at a kink.
        resid_v = resid - J @ (bread @ (J.T @ resid))
    if vce == "ols":
        cov = bread * float(resid_v @ resid_v) / df_resid
    elif vce == "cluster":
        clusters = pd.factorize(frame[cluster])[0]
        cov = sandwich_vcov(
            bread, J * resid_v[:, None], clusters=clusters, correction="stata"
        )
    elif vce == "opg":
        cov = _opg_vcov(J, resid_v, names)
    else:
        if vce == "hc1":
            weight = np.full(n, n / df_resid)
        else:
            h = np.einsum("ij,jk,ik->i", J, bread, J)
            weight = 1.0 / (1.0 - h) if vce == "hc2" else 1.0 / (1.0 - h) ** 2
        cov = bread @ ((J * (resid_v**2 * weight)[:, None]).T @ J) @ bread
    se = np.sqrt(np.diag(cov))

    # back to the rows as given (identity without weights)
    w_eff = np.ones(n) if w_used is None else w_used
    J_rows = J / np.sqrt(w_eff)[:, None]
    resid_rows = resid / np.sqrt(w_eff)

    # a parameter that enters as an additive constant: centred R-squared
    scale = np.abs(J_rows).max(axis=0)
    has_const = bool(
        np.any(
            (np.ptp(J_rows, axis=0) <= 1e-8 * np.maximum(scale, 1e-300)) & (scale > 0)
        )
    )
    y_mean = float(np.sum(w_eff * y_raw) / np.sum(w_eff))
    tss = float(
        np.sum(w_eff * (y_raw - y_mean) ** 2) if has_const else np.sum(w_eff * y_raw**2)
    )
    df_total = n - 1 if has_const else n
    r2 = 1.0 - rss / tss if tss > 0 else float("nan")
    r2_adj = 1.0 - (rss / df_resid) / (tss / df_total) if tss > 0 else float("nan")

    label = {"ols": "nonrobust", "hc1": "robust"}.get(vce, vce)
    model_info: Dict[str, Any] = {
        "model_type": "Nonlinear least squares",
        "method": "Levenberg-Marquardt with a Gauss-Newton finish",
        "formula": formula if isinstance(formula, str) else None,
        "start": dict(zip(names, theta0.tolist())),
        "converged": converged,
        "iterations": int(fit.nfev),
        "polish_steps": int(polish_steps),
        "relative_offset": rel_offset,
        "differences": differences,
        "has_constant": has_const,
        "robust": label,
        "cluster": cluster,
        "alpha": alpha,
        "weights_column": weights if isinstance(weights, str) else None,
        "weights_as": w_read or ("analytic" if weights is not None else None),
    }
    if clusters is not None:
        model_info["n_clusters"] = int(clusters.max()) + 1
    data_info: Dict[str, Any] = {
        "nobs": n,
        "df_model": k - has_const,
        "df_resid": df_resid if clusters is None else int(clusters.max()),
        "dependent_var": outcome,
        "var_names": names,
        "var_cov": cov,
        "X": J_rows,
        "y": y_raw,
        "residuals": resid_rows,
        "fitted_values": y_raw - resid_rows,
        "rss": rss,
        "weights": w_used,
        "tss": tss,
        "sample_index": frame.index,
    }
    diagnostics = {
        "R-squared": r2,
        "Adj. R-squared": r2_adj,
        "Root MSE": float(np.sqrt(rss / df_resid)),
        "Residual SS": rss,
        "Residual deviance": float(n * (np.log(2 * np.pi * rss / n) + 1.0)),
    }
    index = pd.Index(names)
    result = _NLSResults(
        params=pd.Series(theta, index=index),
        std_errors=pd.Series(se, index=index),
        model_info=model_info,
        data_info=data_info,
        diagnostics=diagnostics,
    )
    if callable(formula):
        result._nls_function = formula
    else:
        result._nls_formula = str(formula)
    return result
