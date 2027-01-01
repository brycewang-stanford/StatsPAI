"""
Unified post-estimation diagnostics -- Stata's ``estat`` command suite for Python.

This is the single-entry-point diagnostic dispatcher that operates on fitted
``EconometricResults`` objects.  Every test is implemented with numpy/scipy
only (no statsmodels dependency).

Usage
-----
>>> import numpy as np
>>> import pandas as pd
>>> import statspai as sp
>>> rng = np.random.default_rng(42)
>>> df = pd.DataFrame({"x1": rng.normal(size=200), "x2": rng.normal(size=200)})
>>> df["y"] = 1.0 + 0.5 * df["x1"] - 0.3 * df["x2"] + rng.normal(size=200)
>>> result = sp.regress("y ~ x1 + x2", data=df)
>>> out = sp.estat(result, "hettest", print_results=False)   # Breusch-Pagan
>>> out["test"]
'Breusch-Pagan test for heteroskedasticity'
>>> for name in ["white",       # White's general test
...              "reset",       # Ramsey RESET
...              "bgodfrey",    # Breusch-Godfrey serial correlation
...              "dwatson",     # Durbin-Watson
...              "vif",         # Variance Inflation Factors
...              "ic",          # AIC / BIC / HQIC
...              "linktest",    # Specification link test
...              "normality",   # Jarque-Bera + Shapiro-Wilk
...              "leverage"]:   # Cook's D, DFBETAS
...     print(sp.estat(result, name, print_results=False)["test"])
White's test for heteroskedasticity
Ramsey RESET test
Breusch-Godfrey LM test (1 lag)
Durbin-Watson test
Variance Inflation Factors
Information Criteria
Specification link test
Normality of residuals
Leverage and influence diagnostics
>>> len(sp.estat(result, "all", print_results=False))  # all applicable tests
10

IV-specific tests (``"endogenous"`` for Durbin-Wu-Hausman, ``"overid"`` for
Sargan / Hansen J, ``"firststage"`` for the first-stage F) take an IV result:

>>> z = rng.normal(size=500)
>>> u = rng.normal(size=500)
>>> d = z + 0.5 * u + rng.normal(size=500)
>>> iv_df = pd.DataFrame({"y": 1 + 0.5 * d + u, "d": d, "z": z})
>>> iv_res = sp.ivreg("y ~ (d ~ z)", data=iv_df)
>>> fs = sp.estat(iv_res, "firststage", print_results=False)
>>> fs["statistic_label"], bool(fs["statistic"] > 10)
('F(1, 498)', True)

References
----------
Breusch, T.S. and Pagan, A.R. (1979). *Econometrica*, 47(5), 1287--1294.
    [@breusch1979simple]
White, H. (1980). *Econometrica*, 48(4), 817--838.
Ramsey, J.B. (1969). *JRSS-B*, 31(2), 350--371.
Breusch, T.S. (1978). "Testing for Autocorrelation in Dynamic Linear Models."
    *Australian Economic Papers*, 17(31), 334--355. [@breusch1978testing]
Godfrey, L.G. (1978). *Econometrica*, 46(6), 1293--1301.
Jarque, C.M. and Bera, A.K. (1987). *International Statistical Review*, 55, 163--172.
Cook, R.D. (1977). *Technometrics*, 19(1), 15--18. [@cook1977detection]
"""

from __future__ import annotations

import re
import textwrap
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .._deferred import stats as sp_stats
from .._input_validation import require_choice
from ..core._linalg import lstsq as _lstsq
from ..core._linalg import pinv as _pinv
from ..exceptions import MethodIncompatibility
from . import _estat_regression as _reg
from ._estat_count import estat_gof
from ._estat_did import (
    DID_AGGREGATIONS,
    DID_CELL_TABLES,
    estat_did_aggregate,
    estat_did_cells,
)
from .gqtest import _gq_from_estat

# ======================================================================
#  Line characters for pretty-printing
# ======================================================================
_HEAVY = "\u2501"  # ━
_LINE_WIDTH = 65


# ======================================================================
#  Public dispatcher
# ======================================================================


def estat(
    result: Any,
    test: str = "all",
    *,
    print_results: bool = True,
    lags: Optional[int] = None,
    powers: int = 3,
    alpha: float = 0.05,
    variables: Union[None, str, Sequence[str], np.ndarray] = None,
    version: str = "iid",
    rhs: bool = False,
    fill: str = "zero",
    threshold: Optional[float] = None,
    window: Optional[Sequence[float]] = None,
) -> Any:
    """
    Unified post-estimation diagnostics dispatcher.

    Parameters
    ----------
    result : EconometricResults
        A fitted result object with ``params``, ``data_info``, etc.
    test : str
        Name of the diagnostic test.  One of ``'hettest'``, ``'white'``,
        ``'imtest'`` (White's test with the skewness and kurtosis parts),
        ``'gqtest'`` (Goldfeld-Quandt, ordered by the regressor named in
        ``variables``; :func:`statspai.gqtest` has the other options),
        ``'reset'``, ``'ovtest'``, ``'bgodfrey'``, ``'durbinalt'`` (Durbin's
        alternative test), ``'archlm'`` (Engle's LM test for ARCH effects),
        ``'dwatson'``, ``'vif'``, ``'beta'`` (standardized coefficients, Stata
        ``regress, beta``),
        ``'ic'``, ``'linktest'``, ``'normality'``, ``'leverage'``,
        ``'endogenous'``, ``'overid'``, ``'firststage'``,
        ``'classification'`` (after ``sp.logit`` / ``sp.probit``; after a
        fit with ``weights_as='frequency'`` and whole-number weights, the
        counts are weighted as Stata's ``[fweight=]``), ``'gof'`` (after
        ``sp.poisson`` or ``sp.glm(family='poisson')`` the deviance and
        Pearson goodness-of-fit tests; after ``sp.logit`` / ``sp.probit``
        :func:`statspai.logit_gof`; after ``sp.ologit`` and the other
        ordered models :func:`statspai.ordinal_gof`), ``'all'``.
        After ``sp.var``: ``'varlmar'`` (LM test for residual
        autocorrelation, at lag orders 1 .. ``lags``),
        ``'varwle'`` (lag exclusion), ``'varstable'`` (eigenvalues),
        ``'vargranger'`` (Granger causality); after ``sp.vec``:
        ``'veclmar'``, ``'vecstable'``. Each returns ``{'test', 'table'}``.
        After ``sp.didregress``: ``'ptrends'`` and ``'granger'``.
        After ``sp.callaway_santanna`` or ``sp.jwdid`` / ``sp.etwfe``:
        ``'simple'``, ``'group'``, ``'calendar'`` and ``'event'``, the
        aggregations of Stata's ``csdid`` / ``jwdid`` ``estat``. These
        return the aggregated result (``sp.aggte`` / ``sp.etwfe_emfx``),
        not a test dictionary. After ``sp.callaway_santanna`` also
        ``'pretrend'``, the joint test that the pre-treatment ATT(g, t) are
        zero, and ``'attgt'``, the ATT(g, t) as ``{'test', 'table'}``.
    print_results : bool, default True
        If True, print a formatted table to stdout.
    lags : int, optional
        Number of lags: of the Breusch-Godfrey test, of Durbin's
        alternative test and of the ARCH LM test (default 1), or the highest lag order of
        ``'varlmar'`` (default 2).
    powers : int, default 3
        Highest power added by the RESET test (``3`` adds the square and the
        cube, as R's ``lmtest::resettest``; Stata's ``estat ovtest`` is
        ``powers=4`` or ``version='stata'``).
    alpha : float, default 0.05
        Significance level for interpretation strings.
    variables : {'rhs', 'fitted'}, list of str or ndarray, optional
        ``'hettest'``: what the error variance may depend on. Default
        ``'rhs'``, every regressor (R's ``lmtest::bptest``). ``'fitted'``
        is the default of Stata's ``estat hettest``; a list names
        regressors of the model. With ``'white'``, ``variables='fitted'``
        is the special form of White's test: the squared residuals on the
        fitted values and their squares, two restrictions whatever the
        number of regressors. ``'gqtest'``: the variable to order by.
        ``'endogenous'`` after ``sp.xtivreg(method='fe')``: the endogenous
        regressors to test, the others staying instrumented (a chi-squared
        statistic, Stata's ``dmexogxt varlist``). Other tests refuse
        ``variables``.
    version : {'iid', 'normal', 'fstat', 'stata'}, default 'iid'
        ``'iid'`` is Koenker's N R-squared, valid without normal errors;
        ``'normal'`` (``'hettest'`` only) is the original score statistic,
        the default of Stata's ``estat hettest``; ``'fstat'`` is the F
        statistic of the auxiliary regression, for ``'hettest'``,
        ``'white'``, ``'bgodfrey'``, ``'durbinalt'`` and ``'archlm'``.
        ``'stata'`` asks for what Stata 18 computes without options:
        ``'hettest'`` becomes the ``'normal'`` test on the fitted values
        (or on ``variables`` when given), ``'reset'`` uses ``powers=4``
        (with ``rhs=True`` also Stata's order: the powers enter before the
        regressors, which matters only when a regressor is itself a power of
        another one; the powers of dummies never count),
        and ``'ic'`` after ``sp.glm`` with a gamma or inverse Gaussian
        family takes the likelihood at dispersion 1. For the four other
        tests above, and for ``'ic'`` after any other fit, the default is
        already Stata's. Any other test refuses a ``version`` other than
        ``'iid'``.
    rhs : bool, default False
        ``'reset'``: add powers of the regressors instead of powers of the
        fitted values (Stata's ``estat ovtest, rhs``). ``'hettest'``: the
        same as ``variables='rhs'`` (Stata's ``estat hettest, rhs``), which
        is already the default here; it cannot be combined with another
        ``variables``. Other tests refuse ``rhs=True``.
    fill : {'zero', 'drop'}, default 'zero'
        ``'bgodfrey'`` only: the lagged residual of the first ``lags``
        observations is set to zero (the default of Stata and of R's
        ``lmtest::bgtest``) or those observations are dropped (Stata's
        ``nomiss0``).
    threshold : float, optional
        ``'classification'`` only: the probability above which an
        observation is classified as a positive. Default 0.5.
    window : (int, int), optional
        ``'event'``, ``'pretrend'`` and ``'attgt'`` after
        ``sp.callaway_santanna`` only: the first and last event time kept, as
        in ``estat event, window(-4 5)``. The overall estimate of ``'event'``
        then averages the post-treatment event times inside it, and
        ``'pretrend'`` tests the pre-treatment cells inside it.

    Returns
    -------
    dict or list of dict
        Test result(s).  Each dict has keys ``'test'``, ``'statistic'``
        (or equivalent), ``'pvalue'`` (when applicable), and
        ``'interpretation'``. The difference-in-differences aggregations
        return a ``CausalResult`` instead: the overall effect in
        ``.estimate`` / ``.se`` and one row per cohort, period or event
        time in ``.detail``.

    Notes
    -----
    ``sp.estat(result, 'group')`` after ``sp.callaway_santanna`` holds the
    cohort shares fixed, which is what ``csdid`` reports as ``GAverage``.
    ``sp.aggte(result, type='group')`` by default also carries the sampling
    error of the estimated shares, as R ``did`` does; the point estimates
    are the same and only the standard error of the overall row differs.

    The p-value of ``'pretrend'`` follows the fit: chi-squared under
    ``parity=`` (as in Stata and R), otherwise a Hotelling F, which rejects
    less often in small samples. Both are in the dictionary, as
    ``pvalue_chi2`` and ``pvalue_f``.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(42)
    >>> df = pd.DataFrame({
    ...     "x1": rng.normal(size=200),
    ...     "x2": rng.normal(size=200),
    ... })
    >>> df["y"] = (1.0 + 0.5 * df["x1"] - 0.3 * df["x2"]
    ...            + rng.normal(size=200))
    >>> res = sp.regress("y ~ x1 + x2", data=df)
    >>> out = sp.estat(res, "hettest", print_results=False)
    >>> out["statistic_label"]
    'chi2(2)'
    >>> out["pvalue"] < 0.05   # homoskedastic: do not reject H0
    False
    """
    require_choice(fill, ("zero", "drop"), argument="fill", function="estat")
    test = test.strip().lower()
    if test in DID_AGGREGATIONS:
        aggregated = estat_did_aggregate(result, test, window=window, alpha=alpha)
        if print_results:
            print(aggregated.summary())
        return aggregated
    if test in DID_CELL_TABLES:
        found = estat_did_cells(result, test, window=window, alpha=alpha)
        if print_results:
            if "table" in found:
                print(found["table"].to_string(index=False))
            else:
                _print_result(found)
        return found
    var_lags = lags
    lags = 1 if lags is None else lags

    # Alias
    if test == "ovtest":
        test = "reset"
    if test in ("arellano_bond", "ar", "abond2"):
        test = "abond"
    if test in ("difference_in_hansen", "diffhansen", "dif"):
        test = "difhansen"

    # Dynamic-panel GMM fits have their own diagnostic vocabulary; Stata
    # splits it across `estat abond` / `estat sargan` and xtabond2's
    # difference-in-Hansen block. These read what sp.xtabond already
    # computed rather than re-deriving it, so the postestimation output can
    # never disagree with the fit it describes.
    from ._estat_dynpanel import (
        estat_abond,
        estat_difference_in_hansen,
        estat_sargan,
        is_dynamic_panel_result,
    )

    # version= is read by five tests only; elsewhere it was dropped without
    # a word (sp.estat(r, 'reset', version='fstat') gave the chi2 form).
    _versioned = ("hettest", "white", "bgodfrey", "durbinalt", "archlm")
    version = str(version).lower()
    stata = version == "stata"
    if stata and test in _versioned + ("reset", "ic"):
        if test == "hettest":
            version = "normal"
            if variables is None and not rhs:
                variables = "fitted"
        else:
            version = "iid"
        if test == "reset":
            if powers not in (3, 4):
                raise MethodIncompatibility(
                    f"sp.estat reset: version='stata' is powers=4; got "
                    f"powers={powers!r}.",
                    recovery_hint="Pass powers= without version=.",
                )
            powers = 4
    if version != "iid" and test not in _versioned:
        raise MethodIncompatibility(
            f"sp.estat {test}: version={version!r} is not an option of this " "test.",
            recovery_hint="version= applies to "
            + ", ".join(repr(t) for t in _versioned)
            + " (and 'stata' to 'reset' and 'ic'); leave it out for this test.",
        )

    # variables= likewise: a subset named for another test was dropped, and
    # the joint test came back under its name.
    panel_iv = (getattr(result, "model_info", None) or {}).get("model_type") == (
        "Panel IV"
    )
    if (
        variables is not None
        and test not in ("hettest", "white", "gqtest")
        and not (test == "endogenous" and panel_iv)
    ):
        hint = (
            "variables= applies to 'hettest', 'white' and 'gqtest'; leave it "
            "out for this test."
        )
        if test == "endogenous":
            hint = (
                "The test here is joint over every endogenous regressor. To "
                "test some of them, refit with the others instrumented and "
                "add the first-stage residuals of the tested ones as "
                "regressors: their joint significance is the test."
            )
        raise MethodIncompatibility(
            f"sp.estat {test}: variables= is not an option of this test.",
            recovery_hint=hint,
        )
    if test == "white" and variables is not None and not isinstance(variables, str):
        raise MethodIncompatibility(
            "sp.estat white: variables= takes 'rhs' or 'fitted'; White's test "
            "uses every regressor.",
            recovery_hint="Use 'hettest' with a list to test chosen regressors.",
        )

    # rhs= is read by 'reset' and 'hettest' only; elsewhere it was dropped
    # without a word.
    if rhs and test not in ("reset", "hettest", "all"):
        raise MethodIncompatibility(
            f"sp.estat {test}: rhs=True is not an option of this test.",
            recovery_hint="rhs= applies to 'reset' (ovtest) and 'hettest'; "
            "leave it out for this test.",
        )
    if rhs and test == "hettest":
        if variables is not None and not (
            isinstance(variables, str) and variables == "rhs"
        ):
            raise MethodIncompatibility(
                "sp.estat hettest: rhs=True and variables= both choose what "
                "the error variance may depend on.",
                recovery_hint="Pass one of them: rhs=True is variables='rhs'.",
            )
        variables = "rhs"

    _dispatch = {
        "abond": lambda: estat_abond(result, alpha=alpha),
        "sargan": lambda: estat_sargan(result, alpha=alpha),
        "difhansen": lambda: estat_difference_in_hansen(result, alpha=alpha),
        "hettest": lambda: _reg.hettest(
            result, variables=variables, version=version, alpha=alpha
        ),
        "white": lambda: _reg.white(
            result,
            variables=variables if isinstance(variables, str) else None,
            version=version,
            alpha=alpha,
        ),
        "imtest": lambda: _reg.imtest(result, alpha=alpha),
        "gqtest": lambda: _gq_from_estat(result, variables, alpha),
        "reset": lambda: _reg.reset(
            result, powers=powers, rhs=rhs, alpha=alpha, powers_first=stata
        ),
        "bgodfrey": lambda: _reg.bgodfrey(
            result,
            lags=lags,
            fill=fill,
            version=version,
            alpha=alpha,
        ),
        "beta": lambda: _reg.beta(result),
        "durbinalt": lambda: _reg.durbinalt(
            result,
            lags=lags,
            version=version,
            alpha=alpha,
        ),
        "archlm": lambda: _reg.archlm(
            result,
            lags=lags,
            version=version,
            alpha=alpha,
        ),
        "dwatson": lambda: _estat_dwatson(result, alpha=alpha),
        "vif": lambda: _reg.vif(result, alpha=alpha),
        "ic": lambda: _reg.information_criteria(
            result, version="stata" if stata else "iid"
        ),
        "classification": lambda: _estat_classification(result, threshold=threshold),
        "gof": lambda: estat_gof(result),
        "linktest": lambda: _estat_linktest(result, alpha=alpha),
        "normality": lambda: _estat_normality(result, alpha=alpha),
        "leverage": lambda: _estat_leverage(result, alpha=alpha),
        "endogenous": lambda: _estat_endogenous(
            result, alpha=alpha, variables=variables
        ),
        "overid": lambda: _estat_overid(result, alpha=alpha),
        "firststage": lambda: _estat_firststage(result, alpha=alpha),
        "ptrends": lambda: _estat_did_test(result, "ptrends", alpha=alpha),
        "granger": lambda: _estat_did_test(result, "granger", alpha=alpha),
    }

    # A VAR has its own post-estimation suite (Stata: varlmar, varwle,
    # varstable, vargranger); each returns a table.
    _var_tests = {
        "varlmar": lambda: result.lm_test(lags=2 if var_lags is None else var_lags),
        "varwle": lambda: result.lag_exclusion(),
        "varstable": lambda: result.stability(),
        "vargranger": lambda: result.granger_table(),
        "veclmar": lambda: result.lm_test(lags=2 if var_lags is None else var_lags),
        "vecstable": lambda: result.stability(),
    }
    if test in _var_tests:
        needs = "companion" if test.startswith("vec") else "lag_exclusion"
        if not hasattr(result, needs):
            raise MethodIncompatibility(
                f"sp.estat: {test!r} applies to a model fitted by "
                + ("sp.vec." if test.startswith("vec") else "sp.var."),
                recovery_hint="Pass the result of sp.var(...) / sp.vec(...).",
            )
        table = _var_tests[test]()
        out_var: Dict[str, Any] = {"test": test, "table": table}
        if test in ("varstable", "vecstable"):
            out_var["stable"] = bool(table.attrs.get("stable"))
        if print_results:
            print(table.to_string(index=False))
        return out_var

    if test == "all" and is_dynamic_panel_result(result):
        # 'all' on an OLS/IV fit means the regression diagnostics; on a
        # dynamic-panel fit those are undefined (there are no fitted values
        # in levels), so it means the three dynamic-panel tests instead.
        outputs = [
            estat_abond(result, alpha=alpha),
            estat_sargan(result, alpha=alpha),
            estat_difference_in_hansen(result, alpha=alpha),
        ]
        if print_results:
            for item in outputs:
                _print_result(item)
        return outputs

    if test == "all":
        return _estat_all(
            result, print_results=print_results, lags=lags, powers=powers, alpha=alpha
        )

    if test not in _dispatch:
        available = ", ".join(sorted(_dispatch.keys()) + ["all"])
        raise ValueError(f"Unknown estat test '{test}'. Available: {available}")

    out = _with_df_keys(_dispatch[test]())

    if print_results:
        _print_result(out)

    return out


# ======================================================================
#  Helpers: extract arrays from result
# ======================================================================


def _get_residuals(result: Any) -> np.ndarray:
    r = result.data_info.get("residuals")
    if r is None:
        raise ValueError(
            "Residuals not stored in result.data_info['residuals']. "
            "Re-estimate with store_residuals=True or pass residuals manually."
        )
    return np.asarray(r, dtype=float)


def _get_fitted(result: Any) -> np.ndarray:
    yhat = result.data_info.get("fitted_values")
    if yhat is None:
        raise ValueError(
            "Fitted values not stored in result.data_info['fitted_values']."
        )
    return np.asarray(yhat, dtype=float)


def _get_X(result: Any) -> np.ndarray:
    X = result.data_info.get("X")
    if X is None:
        raise ValueError("Design matrix not stored in result.data_info['X'].")
    return np.asarray(X, dtype=float)


def _get_y(result: Any) -> np.ndarray:
    y = result.data_info.get("y")
    if y is None:
        raise ValueError("Response vector not stored in result.data_info['y'].")
    return np.asarray(y, dtype=float)


def _get_nobs(result: Any) -> int:
    n = result.data_info.get("nobs")
    if n is None:
        n = len(_get_residuals(result))
    return int(n)


def _ols_fit(
    X: np.ndarray,
    y: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit OLS via normal equations.  Returns (beta, residuals, yhat)."""
    beta = _lstsq(X, y, rcond=None)[0]
    yhat = X @ beta
    resid = y - yhat
    return beta, resid, yhat


def _r_squared(y: np.ndarray, resid: np.ndarray) -> float:
    tss = np.sum((y - y.mean()) ** 2)
    rss = np.sum(resid**2)
    return 1.0 - rss / tss if tss > 0 else 0.0


# ======================================================================
#  Individual test implementations
# ======================================================================

# ------------------------------------------------------------------
#  Durbin-Watson
# ------------------------------------------------------------------


def _require_unweighted_linear(result: Any, what: str) -> None:
    if not _reg.is_linear(result):
        raise MethodIncompatibility(
            f"sp.estat {what}: defined for a linear regression.",
            recovery_hint="After sp.logit use sp.logit_influence / " "sp.logit_gof.",
        )
    w, _ = _reg.weights_of(result)
    if w is not None:
        raise MethodIncompatibility(
            f"sp.estat {what}: not available after a weighted fit; the "
            "formulas are those of an unweighted regression.",
            recovery_hint="Refit without weights, or compute the statistics "
            "from the weighted hat matrix directly.",
        )


def _estat_dwatson(result: Any, *, alpha: float = 0.05) -> Dict[str, Any]:
    """Durbin-Watson statistic for first-order autocorrelation."""
    resid = _get_residuals(result)

    diff = np.diff(resid)
    dw = float(np.sum(diff**2) / np.sum(resid**2))

    # Heuristic interpretation
    if dw < 1.5:
        interp = (
            f"d = {dw:.4f} < 1.5: possible positive autocorrelation. "
            "Consider Newey-West SEs or AR models."
        )
    elif dw > 2.5:
        interp = (
            f"d = {dw:.4f} > 2.5: possible negative autocorrelation. "
            "Investigate further."
        )
    else:
        interp = (
            f"d = {dw:.4f} is near 2: no strong evidence of "
            "first-order autocorrelation."
        )

    out: Dict[str, Any] = {
        "test": "Durbin-Watson test",
        "H0": "No first-order autocorrelation",
        "H1": "First-order autocorrelation present",
        "statistic": dw,
        "statistic_label": "d",
        "range": "[0, 4]; d = 2 means no autocorrelation",
        "interpretation": interp,
    }
    # p-value against positive autocorrelation (R lmtest::dwtest; Stata's
    # estat dwatson reports none): exact below 100 observations, normal
    # approximation above. Needs the design matrix of an unweighted fit.
    info = getattr(result, "data_info", None) or {}
    X = info.get("X")
    w, _ = _reg.weights_of(result)
    if X is not None and w is None:
        from .dwtest import dw_pvalue

        X = np.asarray(X, dtype=float)
        if X.shape[0] == resid.shape[0]:
            pv = dw_pvalue(resid, X, alternative="greater")
            out["pvalue"] = pv["pvalue"]
            out["pvalue_method"] = pv["method"]
            out["alternative"] = "greater"
    return out


# ------------------------------------------------------------------
#  Link test (specification)
# ------------------------------------------------------------------


def _glm_newton(
    X: np.ndarray, y: np.ndarray, link: str, max_iter: int = 100
) -> Tuple[np.ndarray, np.ndarray]:
    """Maximum likelihood logit / probit / Poisson fit by Newton's method.

    Returns the coefficients and their variance from the observed
    information (the inverse Hessian), as Stata's ``logit`` / ``probit`` /
    ``poisson`` report them.
    """
    beta = np.zeros(X.shape[1])
    if link == "log":
        beta[0] = np.log(max(float(np.mean(y)), 1e-10))
    hess = np.eye(X.shape[1])
    for _ in range(max_iter):
        eta = X @ beta
        if link == "logit":
            p = 1.0 / (1.0 + np.exp(-eta))
            grad = X.T @ (y - p)
            hess = (X * (p * (1.0 - p))[:, None]).T @ X
        elif link == "probit":
            q = 2.0 * y - 1.0
            lam = (
                q
                * sp_stats.norm.pdf(q * eta)
                / np.clip(sp_stats.norm.cdf(q * eta), 1e-300, None)
            )
            grad = X.T @ lam
            hess = (X * (lam * (lam + eta))[:, None]).T @ X
        else:  # Poisson, log link
            mu = np.exp(eta)
            grad = X.T @ (y - mu)
            hess = (X * mu[:, None]).T @ X
        step = np.linalg.solve(hess, grad)
        beta = beta + step
        if np.max(np.abs(step)) < 1e-12 * (1.0 + np.max(np.abs(beta))):
            break
    return beta, np.linalg.inv(hess)


def _frequency_weights(result: Any) -> Optional[np.ndarray]:
    """Row weights of a fit that used Stata ``[fweight=]`` semantics.

    ``weights_as='frequency'`` with whole-number weights, row-aligned with
    the stored fitted values, whose sum is the fit's ``N``. ``None`` for
    anything else (unweighted, undeclared, sampling or fractional weights).
    """
    model = getattr(result, "model_info", None) or {}
    info = getattr(result, "data_info", None) or {}
    if str(model.get("weights_as") or "").lower() != "frequency":
        return None
    w = info.get("fit_weights")
    prob = info.get("fitted_values")
    if w is None or prob is None:
        return None
    w = np.asarray(w, dtype=float)
    if w.shape != np.shape(prob) or not np.all(np.isfinite(w)):
        return None
    if not np.array_equal(w, np.round(w)) or np.any(w < 0):
        return None
    nobs = info.get("nobs")
    if nobs is not None and int(round(float(w.sum()))) != int(nobs):
        return None
    return w


def _estat_classification(
    result: Any, *, threshold: Optional[float] = None
) -> Dict[str, Any]:
    """``estat classification``; frequency weights count each row ``w`` times.

    Stata accepts ``[fweight=]`` (each row stands for ``w`` identical
    observations, so the table equals the one on the expanded data) and
    refuses ``pweight`` / ``iweight``; the unweighted path and every refusal
    are :func:`._estat_regression.classification`.
    """
    w = _frequency_weights(result)
    if w is None:
        return _reg.classification(result, threshold=threshold)
    info = result.data_info
    model = getattr(result, "model_info", None) or {}
    if model.get("family") != "binomial":
        return _reg.classification(result, threshold=threshold)
    cut = 0.5 if threshold is None else float(threshold)
    y = np.asarray(info["y"], dtype=float) != 0
    positive = np.asarray(info["fitted_values"], dtype=float) >= cut

    def count(mask: np.ndarray) -> int:
        return int(round(float(np.sum(w[mask]))))

    tp, fp = count(positive & y), count(positive & ~y)
    fn, tn = count(~positive & y), count(~positive & ~y)

    def share(a: int, b: int) -> float:
        return a / b if b else float("nan")

    table = pd.DataFrame(
        {"D": [tp, fn, tp + fn], "~D": [fp, tn, fp + tn]},
        index=["classified +", "classified -", "Total"],
    )
    table["Total"] = table["D"] + table["~D"]
    total = tp + fp + fn + tn
    return {
        "test": "Classification table",
        "threshold": cut,
        "table": table,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "sensitivity": share(tp, tp + fn),
        "specificity": share(tn, tn + fp),
        "ppv": share(tp, tp + fp),
        "npv": share(tn, tn + fn),
        "correctly_classified": share(tp + tn, total),
        "weights": "frequency",
        "interpretation": (
            f"{100 * share(tp + tn, total):.2f}% of the {total} observations "
            f"(frequency-weighted) are classified correctly at the threshold "
            f"{cut:g}."
        ),
    }


def _estat_linktest(result: Any, *, alpha: float = 0.05) -> Dict[str, Any]:
    """
    Specification link test.

    Re-estimate the model of y on the linear prediction and its square. If
    the square is significant the model is misspecified (wrong functional
    form or omitted variables). After a linear regression the refit is a
    regression (weighted the same way; with the robust variance after
    sampling weights, as Stata's ``regress [pw=]``); after ``sp.logit`` /
    ``sp.probit`` / ``sp.poisson`` it is the same likelihood model on the
    linear index, with a z statistic, as Stata's ``linktest`` does.
    """
    y = _get_y(result)
    n = len(y)
    model = getattr(result, "model_info", None) or {}
    family = str(model.get("family") or "gaussian").lower()
    link = str(model.get("link") or "identity").lower()
    w, sampling = _reg.weights_of(result)

    if not _reg.is_linear(result):
        supported = {("binomial", "logit"), ("binomial", "probit"), ("poisson", "log")}
        if (family, link) not in supported:
            raise MethodIncompatibility(
                f"sp.estat linktest: not implemented after a {family} model "
                f"with a {link} link.",
                recovery_hint="Supported: sp.regress, sp.logit, sp.probit, "
                "sp.poisson.",
            )
        if _reg.is_weighted(result):
            raise MethodIncompatibility(
                "sp.estat linktest: not available after a weighted " f"{family} fit.",
                recovery_hint="Refit without weights to run the link test.",
            )
        xb = _get_X(result) @ np.asarray(result.params, dtype=float)
        X_link = np.column_stack([np.ones(n), xb, xb**2])
        beta_link, V = _glm_newton(X_link, y, link)
        se_hatsq = float(np.sqrt(V[2, 2]))
        t_hatsq = beta_link[2] / se_hatsq if se_hatsq > 0 else 0.0
        pval = float(2.0 * sp_stats.norm.sf(abs(t_hatsq)))
        label = "z"
    else:
        yhat = _get_fitted(result)
        X_link = np.column_stack([np.ones(n), yhat, yhat**2])
        if w is None:
            beta_link, resid_link, _ = _ols_fit(X_link, y)
            # t-test on yhat^2 coefficient (index 2)
            rss = np.sum(resid_link**2)
            mse = rss / (n - 3)
            XtX_inv = np.linalg.inv(X_link.T @ X_link)
            se_hatsq = np.sqrt(mse * XtX_inv[2, 2])
        else:
            sw = np.sqrt(w)
            beta_link = _lstsq(X_link * sw[:, None], y * sw, rcond=None)[0]
            resid_link = y - X_link @ beta_link
            XtX_inv = np.linalg.inv((X_link * w[:, None]).T @ X_link)
            if sampling:
                score = X_link * (w * resid_link)[:, None]
                V = XtX_inv @ (score.T @ score) @ XtX_inv * (n / (n - 3))
                se_hatsq = np.sqrt(V[2, 2])
            else:
                mse = float(w @ resid_link**2) / (n - 3)
                se_hatsq = np.sqrt(mse * XtX_inv[2, 2])
        t_hatsq = beta_link[2] / se_hatsq if se_hatsq > 0 else 0.0
        pval = float(2.0 * sp_stats.t.sf(abs(t_hatsq), n - 3))
        label = f"t({n - 3})"

    reject = pval < alpha
    interp = (
        f"REJECT H0 at {100 * alpha:g}%: yhat^2 is significant ({label.split('(')[0]} "
        f"= {t_hatsq:.4f}). Model may be misspecified."
        if reject
        else f"Cannot reject H0 at {100 * alpha:g}%: yhat^2 is not significant. "
        "No evidence of link misspecification."
    )

    return {
        "test": "Specification link test",
        "H0": "Model is correctly specified (yhat^2 coefficient = 0)",
        "H1": "Model is misspecified",
        "statistic": float(t_hatsq),
        "statistic_label": label,
        "coef_hatsq": float(beta_link[2]),
        "se_hatsq": float(se_hatsq),
        "pvalue": pval,
        "interpretation": interp,
    }


# ------------------------------------------------------------------
#  Normality of residuals
# ------------------------------------------------------------------


def _estat_normality(result: Any, *, alpha: float = 0.05) -> Dict[str, Any]:
    """Jarque-Bera and Shapiro-Wilk tests on residuals.

    Refused after a weighted or non-linear fit: the raw residuals of a
    weighted regression are not identically distributed under the model,
    and those of a logit are not errors.
    """
    _require_unweighted_linear(result, "normality")
    resid = _get_residuals(result)
    n = len(resid)

    # Jarque-Bera
    mu = resid.mean()
    sigma = resid.std(ddof=0)
    if sigma > 0:
        z = (resid - mu) / sigma
        skew = float(np.mean(z**3))
        kurt_excess = float(np.mean(z**4) - 3.0)
    else:
        skew = 0.0
        kurt_excess = 0.0

    jb = (n / 6.0) * (skew**2 + (kurt_excess**2) / 4.0)
    jb_pval = float(sp_stats.chi2.sf(jb, 2))

    # Shapiro-Wilk (scipy limit: n <= 5000)
    if n <= 5000:
        sw_stat, sw_pval = sp_stats.shapiro(resid)
        sw_stat = float(sw_stat)
        sw_pval = float(sw_pval)
    else:
        sw_stat = None
        sw_pval = None

    reject_jb = jb_pval < alpha
    interp_parts = []
    if reject_jb:
        interp_parts.append(
            f"Jarque-Bera REJECTS normality at {100 * alpha:g}% "
            f"(skewness = {skew:.4f}, excess kurtosis = {kurt_excess:.4f})."
        )
    else:
        interp_parts.append(f"Jarque-Bera cannot reject normality at {100 * alpha:g}%.")

    if sw_pval is not None:
        if sw_pval < alpha:
            interp_parts.append(f"Shapiro-Wilk REJECTS normality at {100 * alpha:g}%.")
        else:
            interp_parts.append(
                f"Shapiro-Wilk cannot reject normality at {100 * alpha:g}%."
            )
    else:
        interp_parts.append("Shapiro-Wilk skipped (n > 5000).")

    out: Dict[str, Any] = {
        "test": "Normality of residuals",
        "H0": "Residuals are normally distributed",
        "H1": "Residuals are not normally distributed",
        "jarque_bera": float(jb),
        "jb_pvalue": jb_pval,
        "skewness": skew,
        "excess_kurtosis": kurt_excess,
        "interpretation": " ".join(interp_parts),
    }

    if sw_stat is not None:
        out["shapiro_wilk"] = sw_stat
        out["sw_pvalue"] = sw_pval

    return out


# ------------------------------------------------------------------
#  Leverage / influence diagnostics
# ------------------------------------------------------------------


def _estat_leverage(result: Any, *, alpha: float = 0.05) -> Dict[str, Any]:
    """Cook's distance, DFBETAS, DFFITS, leverage and leave-one-out fits.

    These are the formulas of an unweighted linear regression; after a
    weighted fit the hat matrix is the weighted one, so the test is refused
    (as ``sp.influence_measures`` refuses it). After a logit use
    ``sp.logit_influence``.
    """
    _require_unweighted_linear(result, "leverage")
    resid = _get_residuals(result)
    X = _get_X(result)
    n, k = X.shape

    # Hat matrix diagonal, without forming the n x n hat matrix
    try:
        XtX_inv = np.linalg.inv(X.T @ X)
    except np.linalg.LinAlgError:
        XtX_inv = _pinv(X.T @ X)
    h = np.einsum("ij,jk,ik->i", X, XtX_inv, X)

    mse = np.sum(resid**2) / (n - k)

    # Cook's distance
    cooks_d = (resid**2 / (k * mse)) * (h / (1.0 - h) ** 2)
    threshold = 4.0 / n

    influential_idx = np.where(cooks_d > threshold)[0]

    # Leave-one-out error variance:
    #   s_(i)^2 = ((n-k) s^2 - e_i^2 / (1-h_i)) / (n-k-1)
    mse_loo = np.maximum(
        ((n - k) * mse - resid**2 / (1.0 - h)) / (n - k - 1),
        1e-16,
    )
    # Internally and externally studentized residuals (Stata: rstandard,
    # rstudent). The second is the t statistic of a dummy for observation i.
    rstandard = resid / np.sqrt(mse * (1.0 - h))
    rstudent = resid / np.sqrt(mse_loo * (1.0 - h))

    # DFBETAS (Belsley, Kuh & Welsch): the change in coefficient j when
    # observation i is dropped, in units of its leave-one-out standard error,
    #   DFBETAS_ij = [(X'X)^{-1} x_i]_j e_i / ((1-h_i) s_(i) sqrt((X'X)^{-1}_jj)).
    # correctness fix (2026-10): the sqrt((X'X)^{-1}_jj) divisor was missing,
    # so the values were on the scale of the regressor, not of the standard
    # error, and the 2/sqrt(n) rule was applied to the wrong quantity.
    dfbeta = (X @ XtX_inv) * (resid / (1.0 - h))[:, None]
    dfbetas = dfbeta / (np.sqrt(mse_loo)[:, None] * np.sqrt(np.diag(XtX_inv))[None, :])

    # DFFITS: the change in the fitted value of observation i when it is
    # dropped, in units of its leave-one-out standard error.
    dffits = rstudent * np.sqrt(h / (1.0 - h))

    # Leave-one-out prediction errors without refitting: y_i - yhat_(i) =
    # e_i / (1 - h_i). Their sum of squares is PRESS. The exact normal
    # prediction interval for y_i from the fit without it is
    #   yhat_(i) +/- t_{n-k-1} s_(i) / sqrt(1 - h_i),
    # since 1 + x_i'(X_(i)'X_(i))^{-1} x_i = 1 / (1 - h_i).
    loo_resid = resid / (1.0 - h)
    loo_half = sp_stats.t.ppf(1.0 - alpha / 2.0, n - k - 1) * np.sqrt(
        mse_loo / (1.0 - h)
    )

    # Threshold: |DFBETAS| > 2/sqrt(n)
    dfbetas_thresh = 2.0 / np.sqrt(n)
    dfbetas_flags = np.any(np.abs(dfbetas) > dfbetas_thresh, axis=1)
    dfbetas_flagged_idx = np.where(dfbetas_flags)[0]

    n_influential = len(influential_idx)
    interp_parts = []
    if n_influential > 0:
        pct = 100.0 * n_influential / n
        interp_parts.append(
            f"{n_influential} observation(s) ({pct:.1f}%) have Cook's D > "
            f"{threshold:.4f} (= 4/n)."
        )
    else:
        interp_parts.append("No observations exceed the Cook's D threshold (4/n).")
    if len(dfbetas_flagged_idx) > 0:
        interp_parts.append(
            f"{len(dfbetas_flagged_idx)} observation(s) have |DFBETAS| > "
            f"{dfbetas_thresh:.4f} (= 2/sqrt(n))."
        )

    return {
        "test": "Leverage and influence diagnostics",
        "cooks_d": cooks_d,
        "cooks_d_threshold": threshold,
        "influential_obs": influential_idx.tolist(),
        "n_influential": n_influential,
        "leverage": h,
        "rstandard": rstandard,
        "rstudent": rstudent,
        "dffits": dffits,
        "loo_residuals": loo_resid,
        "loo_interval_halfwidth": loo_half,
        "press": float(np.sum(loo_resid**2)),
        "dfbetas": dfbetas,
        "dfbetas_threshold": dfbetas_thresh,
        "dfbetas_flagged_obs": dfbetas_flagged_idx.tolist(),
        "interpretation": " ".join(interp_parts),
    }


# ------------------------------------------------------------------
#  IV-specific: endogeneity (Durbin-Wu-Hausman)
# ------------------------------------------------------------------


def _iv_stat(result: Any, *keys: str) -> Any:
    """First non-missing value among ``keys`` in model_info, then diagnostics."""
    for store in (
        getattr(result, "model_info", None),
        getattr(result, "diagnostics", None),
    ):
        if not isinstance(store, dict):
            continue
        for key in keys:
            value = store.get(key)
            if value is not None:
                return value
    return None


def _estat_endogenous(
    result: Any, *, alpha: float = 0.05, variables: Any = None
) -> Dict[str, Any]:
    """Durbin-Wu-Hausman endogeneity test (for IV results)."""
    mi = getattr(result, "model_info", None) or {}
    if mi.get("model_type") == "Panel IV":
        # sp.xtivreg: the Davidson-MacKinnon test of SSC dmexogxt, which
        # the fit computes after method='fe'
        dm = mi.get("dmexog")
        if dm is None or "statistic" not in dm:
            raise MethodIncompatibility(
                "sp.estat endogenous: after sp.xtivreg the test is the "
                "Davidson-MacKinnon test of Stata's dmexogxt, defined after "
                "method='fe' with at least one endogenous regressor (and "
                f"regress=False); this fit is method={mi.get('method')!r}"
                + (f" ({dm['error']})" if dm is not None else "")
                + ".",
                recovery_hint="Refit with sp.xtivreg(..., method='fe').",
            )
        if variables is not None:
            from ..panel._xtivreg_dmexog import dm_exogeneity_subset

            dm = dm_exogeneity_subset(dm, variables)
        df_num, df_den = dm["df"]
        reject_dm = bool(dm["pvalue"] < alpha)
        return {
            "test": dm["test"],
            "H0": dm["H0"],
            "H1": "Endogeneity matters: use the IV fixed-effects estimator",
            "tested": list(dm["tested"]),
            "statistic": float(dm["statistic"]),
            "statistic_label": (
                f"chi2({int(df_num)})"
                if df_den is None
                else f"F({int(df_num)}, {int(df_den)})"
            ),
            "df": int(df_num) if df_den is None else (int(df_num), int(df_den)),
            "pvalue": float(dm["pvalue"]),
            "interpretation": (
                f"REJECT H0 at {100 * alpha:g}%: the endogenous regressors matter; "
                "the IV fixed-effects estimator is warranted."
                if reject_dm
                else f"Cannot reject H0 at {100 * alpha:g}%: fixed-effects OLS "
                "(xtreg, fe) may be consistent."
            ),
        }
    # sp.ivreg / sp.iv record the Wu-Hausman F test in ``diagnostics``;
    # ``model_info`` keys are the older spelling.
    dwh = _iv_stat(result, "wu_hausman", "dwh_statistic", "Hausman F-stat")
    dwh_pval = _iv_stat(result, "wu_hausman_pvalue", "dwh_pvalue", "Hausman p-value")

    if dwh is None:
        return {
            "test": "Durbin-Wu-Hausman endogeneity test",
            "error": (
                "Durbin-Wu-Hausman statistic not found on this result. "
                "This test requires an IV/2SLS estimation result."
            ),
            "interpretation": "Not applicable: model was not estimated via IV.",
        }

    reject = bool(dwh_pval < alpha) if dwh_pval is not None else None
    if reject is True:
        interp = (
            f"REJECT H0 at {100 * alpha:g}%: regressors are endogenous. "
            "IV estimation is warranted."
        )
    elif reject is False:
        interp = (
            f"Cannot reject H0 at {100 * alpha:g}%: no evidence of endogeneity. "
            "OLS may be consistent and more efficient."
        )
    else:
        interp = "p-value not available."

    # After a robust or clustered fit the Wu-Hausman F is not valid; the
    # regression-based robust F is the test, as in Stata `estat endogenous`.
    robust_f = _iv_stat(result, "Robust regression F (endogeneity)")
    if robust_f is not None:
        robust_p = _iv_stat(result, "Robust regression F p-value")
        df_num = _iv_stat(result, "Robust regression F df (num)")
        df_den = _iv_stat(result, "Robust regression F df (denom)")
        df_pair = None if df_num is None or df_den is None else (df_num, df_den)
        reject = bool(robust_p < alpha) if robust_p is not None else None
        if reject is True:
            interp = (
                f"REJECT H0 at {100 * alpha:g}%: regressors are endogenous. "
                "IV estimation is warranted."
            )
        elif reject is False:
            interp = (
                f"Cannot reject H0 at {100 * alpha:g}%: no evidence of endogeneity. "
                "OLS may be consistent and more efficient."
            )
        out: Dict[str, Any] = {
            "test": "Robust regression-based endogeneity test",
            "H0": "Regressors are exogenous",
            "H1": "Regressors are endogenous",
            "statistic": float(robust_f),
            "statistic_label": (
                f"F({int(df_pair[0])}, {int(df_pair[1])})"
                if df_pair is not None
                else "F"
            ),
            "pvalue": float(robust_p) if robust_p is not None else None,
            "interpretation": interp,
            "wu_hausman_F": float(dwh),
            "wu_hausman_pvalue": float(dwh_pval) if dwh_pval is not None else None,
        }
        score = _iv_stat(result, "Robust score chi2 (endogeneity)")
        if score is not None:
            out["robust_score_chi2"] = float(score)
            score_p = _iv_stat(result, "Robust score chi2 p-value")
            out["robust_score_pvalue"] = float(score_p) if score_p is not None else None
        return out

    out = {
        "test": "Durbin-Wu-Hausman endogeneity test",
        "H0": "Regressors are exogenous",
        "H1": "Regressors are endogenous",
        "statistic": float(dwh),
        "statistic_label": "DWH",
        "pvalue": float(dwh_pval) if dwh_pval is not None else None,
        "interpretation": interp,
    }
    # Durbin's score form of the same test: with q endogenous regressors and
    # the Wu-Hausman F on (q, m) degrees of freedom, D = N q F / (m + q F),
    # chi-squared with q degrees of freedom.
    info = getattr(result, "data_info", None) or {}
    q = _iv_stat(result, "N endogenous")
    n, k = info.get("nobs"), len(getattr(result, "params", []))
    if q and n and k:
        q, m = int(q), int(n) - k - int(q)
        if m > 0:
            durbin = int(n) * q * float(dwh) / (m + q * float(dwh))
            out.update(
                df1=q,
                df2=m,
                statistic_label=f"F({q}, {m})",
                durbin=durbin,
                durbin_pvalue=float(sp_stats.chi2.sf(durbin, q)),
            )
    return out


# ------------------------------------------------------------------
#  IV-specific: over-identification (Sargan / Hansen J)
# ------------------------------------------------------------------


def _estat_did_test(result: Any, which: str, *, alpha: float = 0.05) -> Dict[str, Any]:
    """``estat ptrends`` / ``estat granger`` after ``sp.didregress``.

    The tests are fitted with the model (they need the data), so this
    reads them from the result.
    """
    info = getattr(result, "model_info", None) or {}
    stored = info.get(which)
    if not isinstance(stored, dict):
        raise MethodIncompatibility(
            f"estat {which} is a post-estimation test of sp.didregress; this "
            "result does not carry it.",
            recovery_hint="Fit the model with sp.didregress(...).",
        )
    if "unavailable" in stored:
        raise MethodIncompatibility(
            f"estat {which}: {stored['unavailable']}.",
            recovery_hint=(
                "With staggered adoption test pre-trends on an event study: "
                "sp.callaway_santanna(...) then sp.pretrends_test(...)."
            ),
            diagnostics={"treatment_times": info.get("treatment_times")},
        )
    label = (
        "Parallel-trends test (pretreatment time period)"
        if which == "ptrends"
        else "Granger causality test"
    )
    pvalue = float(stored["pvalue"])
    return {
        "test": label,
        "H0": stored["H0"],
        "statistic": float(stored["F"]),
        "statistic_label": f"F({int(stored['df'])}, {int(stored['df_denom'])})",
        "df": (int(stored["df"]), int(stored["df_denom"])),
        "df1": int(stored["df"]),
        "df2": int(stored["df_denom"]),
        "pvalue": pvalue,
        "interpretation": (
            f"REJECT H0 at {100 * alpha:g}%."
            if pvalue < alpha
            else f"Do not reject H0 at {100 * alpha:g}%."
        ),
    }


def _clustered(result: Any) -> bool:
    info = getattr(result, "model_info", None) or {}
    return info.get("cluster") is not None or info.get("n_clusters") is not None


def _estat_overid(result: Any, *, alpha: float = 0.05) -> Dict[str, Any]:
    """Sargan/Hansen J test for over-identifying restrictions."""
    # sp.ivreg reports Sargan under i.i.d. errors and Hansen's J once the
    # vcov is robust or clustered, both in ``diagnostics``.
    sargan = _iv_stat(
        result, "sargan_stat", "hansen_j", "Sargan statistic", "Hansen J statistic"
    )
    sargan_pval = _iv_stat(
        result, "sargan_pvalue", "hansen_j_pvalue", "Sargan p-value", "Hansen J p-value"
    )
    sargan_df = _iv_stat(result, "sargan_df", "overid_df", "Sargan df", "Hansen J df")

    if sargan is None:
        return {
            "test": "Sargan/Hansen J over-identification test",
            "error": (
                "Over-identification statistic not found on this result. "
                "This test requires an IV estimation with more instruments "
                "than endogenous regressors."
            ),
            "interpretation": "Not applicable or model is exactly identified.",
        }

    reject = bool(sargan_pval < alpha) if sargan_pval is not None else None
    if reject is True:
        interp = (
            f"REJECT H0 at {100 * alpha:g}%: instruments may not all be valid. "
            "Re-examine instrument exogeneity."
        )
    elif reject is False:
        interp = (
            f"Cannot reject H0 at {100 * alpha:g}%: over-identifying restrictions "
            "are satisfied. Instruments appear valid."
        )
    else:
        interp = "p-value not available."

    label = f"chi2({sargan_df})" if sargan_df else "J"

    out = {
        "test": "Sargan/Hansen J over-identification test",
        "H0": "All instruments are valid (exclusion restrictions hold)",
        "H1": "At least one instrument is invalid",
        "statistic": float(sargan),
        "statistic_label": label,
        "df": int(sargan_df) if sargan_df is not None else None,
        "df1": int(sargan_df) if sargan_df is not None else None,
        "df2": None,
        "pvalue": float(sargan_pval) if sargan_pval is not None else None,
        "interpretation": interp,
    }
    # The statistics that assume i.i.d. errors (Stata: `estat overid,
    # forcenonrobust`). After a robust fit they are shown for comparison
    # only; the headline statistic above is the one to read.
    diag = getattr(result, "diagnostics", None) or {}
    iid = {}
    for key, name in (
        ("sargan", "Sargan chi2 (i.i.d.)"),
        ("basmann", "Basmann chi2"),
        ("anderson_rubin", "Anderson-Rubin chi2"),
        ("basmann_f", "Basmann F"),
    ):
        if name in diag:
            iid[key] = float(diag[name])
            iid[f"{key}_pvalue"] = float(diag[f"{name} p-value"])
    if iid:
        out["iid_errors"] = iid
    if "sargan" in iid and iid["sargan"] != out["statistic"] and not _clustered(result):
        # After 2SLS with a heteroskedasticity-robust covariance Hansen's J
        # at the 2SLS residuals is also Wooldridge's (1995) robust score
        # statistic, the one Stata's `estat overid` prints after
        # `ivregress 2sls, vce(robust)`.
        out["score"], out["score_pvalue"] = out["statistic"], out["pvalue"]
    return out


# ------------------------------------------------------------------
#  IV-specific: first-stage F
# ------------------------------------------------------------------


def _minimum_eigenvalue(design: Dict[str, Any]) -> Optional[Tuple[float, int, int]]:
    """Cragg and Donald's minimum eigenvalue statistic, with the numbers of
    endogenous regressors and of excluded instruments.

    With the exogenous regressors partialled out of the endogenous ones
    (``Y``) and of the excluded instruments (``Z``), it is the smallest
    eigenvalue of ``S^{-1/2}' Y' P_Z Y S^{-1/2} / K``, where ``S`` is the
    residual covariance of the first stages with ``N - K1 - K`` degrees of
    freedom and ``K`` the number of excluded instruments. ``None`` when the
    fit does not carry its design or was weighted.
    """
    X, W = design.get("X"), design.get("W")
    names, endog = design.get("var_names"), design.get("endog_names")
    n_exog = design.get("n_exog")
    if X is None or W is None or not names or not endog or n_exog is None:
        return None
    if design.get("weighted"):
        return None
    X = np.asarray(X, dtype=float)
    W = np.asarray(W, dtype=float)
    columns = [list(names).index(e) for e in endog if e in names]
    n_excluded = W.shape[1] - int(n_exog)
    if len(columns) != len(endog) or n_excluded < len(endog):
        return None
    exog = np.delete(X, columns, axis=1)

    def residual(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        if b.shape[1] == 0:
            return a
        _ret: np.ndarray = a - b @ _lstsq(b, a, rcond=None)[0]
        return _ret

    Y = residual(X[:, columns], exog)
    # the excluded instruments: what W adds to the exogenous regressors
    Z = residual(W, exog)
    u, sing, _ = np.linalg.svd(Z, full_matrices=False)
    basis = u[:, sing > 1e-10 * sing.max()]
    if basis.shape[1] != n_excluded:
        return None
    fitted = basis @ (basis.T @ Y)
    dof = X.shape[0] - exog.shape[1] - n_excluded
    if dof <= 0:
        return None
    S = (Y - fitted).T @ (Y - fitted) / dof
    try:
        half = np.linalg.inv(np.linalg.cholesky(S))
    except np.linalg.LinAlgError:
        return None
    G = half @ (fitted.T @ fitted) @ half.T / n_excluded
    return float(np.linalg.eigvalsh(G).min()), len(columns), int(n_excluded)


def _estat_firststage(result: Any, *, alpha: float = 0.05) -> Dict[str, Any]:
    """First-stage F-statistic for weak instrument detection."""
    mi = result.model_info

    f_stat = mi.get("first_stage_f") or mi.get("first_stage_F")
    f_pval = mi.get("first_stage_f_pvalue")

    if f_stat is None:
        return {
            "test": "First-stage F-statistic",
            "error": (
                "First-stage F not found in model_info. "
                "This test requires an IV estimation."
            ),
            "interpretation": "Not applicable: model was not estimated via IV.",
        }

    # Stock-Yogo critical values (common thresholds)
    weak = float(f_stat) < 10.0
    if weak:
        interp = (
            f"F = {float(f_stat):.2f} < 10: instruments are weak "
            "(rule of thumb). Consider LIML, Fuller, or "
            "Anderson-Rubin confidence sets."
        )
    else:
        interp = (
            f"F = {float(f_stat):.2f} >= 10: instruments are not weak "
            "(rule of thumb)."
        )

    out: Dict[str, Any] = {
        "test": "First-stage F-statistic (weak instruments)",
        "H0": "Instruments are weak (excluded instruments have no explanatory power)",
        "statistic": float(f_stat),
        "statistic_label": "F",
        "stock_yogo_threshold": 10.0,
        "interpretation": interp,
    }
    if f_pval is not None:
        out["pvalue"] = float(f_pval)
    # the rest of Stata's first-stage summary
    stages = mi.get("first_stage")
    if isinstance(stages, list) and len(stages) == 1 and isinstance(stages[0], dict):
        stage = stages[0]
        same = stage.get("f_statistic") is not None and np.isclose(
            float(stage["f_statistic"]), float(f_stat)
        )
        if same and "pvalue" not in out and stage.get("f_pvalue") is not None:
            out["pvalue"] = float(stage["f_pvalue"])
        if same and isinstance(stage.get("f_df"), tuple):
            out["df1"], out["df2"] = (int(v) for v in stage["f_df"])
            out["df"] = (out["df1"], out["df2"])
            out["statistic_label"] = f"F({out['df1']}, {out['df2']})"
        if stage.get("partial_r_squared") is not None:
            out["partial_r2"] = float(stage["partial_r_squared"])
    # The minimum eigenvalue statistic of Cragg and Donald (with one
    # endogenous regressor, the first-stage F under homoskedasticity) and
    # the critical values of Stock and Yogo that it is compared with.
    design = (getattr(result, "data_info", None) or {}).get("iv") or {}
    found = _minimum_eigenvalue(design)
    if found is not None:
        from ._stock_yogo import stock_yogo_critical_values

        mineig, n_endog, n_excluded = found
        values = stock_yogo_critical_values(n_endog, n_excluded)
        out["minimum_eigenvalue"] = mineig
        out["n_endogenous"] = n_endog
        out["n_excluded_instruments"] = n_excluded
        if values is not None:
            out["stock_yogo"] = values
            for key, what in (
                ("size_2sls", "2SLS Wald test of nominal size 5% with true "
                 "size at most 10%"),
                ("bias_2sls", "2SLS bias at most 10% of the OLS bias"),
            ):  # fmt: skip
                bar = values.get(key, {}).get(0.10)
                if bar is not None:
                    verdict = "above" if mineig > bar else "not above"
                    out["interpretation"] += (
                        f" Minimum eigenvalue statistic {mineig:.2f} is "
                        f"{verdict} the Stock-Yogo critical value {bar:.2f} "
                        f"({what}); these values assume homoskedastic errors."
                    )
                    break

    return out


# ======================================================================
#  "all" -- run every applicable test
# ======================================================================


def _with_df_keys(out: Any) -> Any:
    """Give every test ``df``, ``df1`` and ``df2``, as ``sp.test`` reports
    them: ``df2`` is None for a chi-squared test, ``df`` the pair for an F."""
    if not isinstance(out, dict):
        return out
    df = out.get("df")
    if isinstance(df, (int, np.integer)) and "df1" not in out:
        out["df1"], out["df2"] = int(df), None
    elif "df1" in out and "df" not in out:
        one, two = out["df1"], out.get("df2")
        out["df"] = one if two is None else (one, two)
    return out


def _estat_all(
    result: Any,
    *,
    print_results: bool = True,
    lags: int = 1,
    powers: int = 3,
    alpha: float = 0.05,
) -> List[Dict[str, Any]]:
    """Run all applicable tests and return results as a list."""
    outputs: List[Dict[str, Any]] = []

    # Tests that require residuals + X (standard OLS diagnostics)
    has_resid = result.data_info.get("residuals") is not None
    has_X = result.data_info.get("X") is not None
    has_y = result.data_info.get("y") is not None
    has_fitted = result.data_info.get("fitted_values") is not None

    linear = _reg.is_linear(result)
    weights, sampling = _reg.weights_of(result) if has_resid else (None, False)
    weighted = weights is not None
    model = getattr(result, "model_info", None) or {}
    link_ok = linear or (
        not _reg.is_weighted(result)
        and (
            str(model.get("family") or "").lower(),
            str(model.get("link") or "").lower(),
        )
        in {("binomial", "logit"), ("binomial", "probit"), ("poisson", "log")}
    )

    if has_resid and has_X:
        # the specification tests of a linear regression; after weights only
        # those Stata runs after `regress [aw=]` / `[pw=]`
        if linear:
            if not sampling:
                outputs.append(_reg.hettest(result, alpha=alpha))
            if not weighted:
                outputs.append(_reg.white(result, alpha=alpha))
            outputs.append(_reg.bgodfrey(result, lags=lags, alpha=alpha))
            outputs.append(_estat_dwatson(result, alpha=alpha))
        outputs.append(_reg.vif(result, alpha=alpha))
        outputs.append(_reg.information_criteria(result))
        if linear and not weighted:
            outputs.append(_estat_normality(result, alpha=alpha))

    if has_y and has_X and has_resid and has_fitted:
        if linear and not (sampling and model.get("cluster")):
            outputs.append(_reg.reset(result, powers=powers, alpha=alpha))
        if link_ok:
            outputs.append(_estat_linktest(result, alpha=alpha))
        if linear and not weighted:
            outputs.append(_estat_leverage(result, alpha=alpha))

    # IV-specific tests. sp.ivreg labels its fits "IV-2SLS", "IV-LIML", ...,
    # which an exact match against ("iv", "2sls", ...) never recognised.
    model_type = str(result.model_info.get("model_type", "")).lower()
    tokens = set(re.split(r"[^a-z0-9]+", model_type))
    is_iv = bool(tokens & {"iv", "2sls", "gmm", "liml", "fuller", "jive"}) or (
        _iv_stat(result, "Hausman F-stat", "wu_hausman", "dwh_statistic") is not None
    )
    if is_iv:
        # after sp.xtivreg the endogeneity test exists for method='fe' only
        if model_type != "panel iv" or "statistic" in (
            result.model_info.get("dmexog") or {}
        ):
            outputs.append(_estat_endogenous(result, alpha=alpha))
        outputs.append(_estat_overid(result, alpha=alpha))
        outputs.append(_estat_firststage(result, alpha=alpha))

    if not outputs:
        outputs.append(
            {
                "test": "estat: no applicable tests",
                "interpretation": (
                    "Could not run any tests. Ensure the result object stores "
                    "residuals, fitted values, design matrix (X), and response (y) "
                    "in data_info."
                ),
            }
        )

    outputs = [_with_df_keys(item) for item in outputs]
    if print_results:
        _print_all(outputs)

    return outputs


# ======================================================================
#  Pretty-printing
# ======================================================================


def _fmt_line(width: int = _LINE_WIDTH) -> str:
    return _HEAVY * width


def _print_dynpanel_rows(out: Dict[str, Any]) -> None:
    """Render the row tables produced by the dynamic-panel estat handlers."""
    test = out["test"]
    rows = out["rows"]
    if test == "abond":
        print(f"  {'order':>6}  {'z':>10}  {'Pr > z':>10}")
        for row in rows:
            print(f"  {row['order']:>6}  {row['z']:>10.4f}  {row['pvalue']:>10.4f}")
    elif test == "sargan":
        print(f"  {'test':<10} {'chi2':>12} {'df':>5} {'Prob > chi2':>12}")
        for row in rows:
            print(
                f"  {row['name']:<10} {row['statistic']:>12.4f} "
                f"{row['df']:>5} {row['pvalue']:>12.4f}"
            )
        print(f"\n  instruments: {out['n_instruments']}   units: {out['n_units']}")
    else:
        print(
            f"  {'instrument subset':<34} {'excl. J':>10} {'df':>4} "
            f"{'C':>10} {'df':>4} {'Prob > chi2':>12}"
        )
        for row in rows:
            print(
                f"  {row['subset'][:34]:<34} {row['hansen_excluding']:>10.4f} "
                f"{row['df_excluding']:>4} {row['statistic']:>10.4f} "
                f"{row['df']:>4} {row['pvalue']:>12.4f}"
            )
    if out.get("interpretation"):
        print()
        for chunk in textwrap.wrap(out["interpretation"], _LINE_WIDTH - 6):
            print(f"  {chunk}")


def _print_result(out: Dict[str, Any]) -> None:
    """Print a single test result in Stata-style formatted output."""
    w = _LINE_WIDTH
    line = _fmt_line(w)

    print(line)
    print(f"  {out.get('label') or out.get('test', 'Test')}")
    print(line)

    # Dynamic-panel GMM tables carry a list of rows rather than a single
    # statistic; render them before the generic scalar path so they are
    # readable instead of an empty banner.
    if out.get("test") in ("abond", "sargan", "difhansen") and "rows" in out:
        _print_dynpanel_rows(out)
        print(line)
        return

    # Hypotheses
    if "H0" in out:
        print(f"  H0: {out['H0']}")
    if "H1" in out:
        print(f"  H1: {out['H1']}")
    if "H0" in out or "H1" in out:
        print()

    # Error message (for IV tests when not applicable)
    if "error" in out:
        print(f"  {out['error']}")
        print(line)
        return

    # VIF table
    if "beta_table" in out:
        table = out["beta_table"]
        print(table.to_string(index=False, float_format=lambda v: f"{v:.6f}"))
        print()

    elif "vif_table" in out:
        vif_df = out["vif_table"]
        print(vif_df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
        print(f"\n  Mean VIF = {out.get('mean_vif', 0):.2f}")
        print()

    elif "table" in out and "sensitivity" in out:
        print(out["table"].to_string())
        print()
        for key in ("sensitivity", "specificity", "ppv", "npv"):
            print(f"  {key:<22} = {100 * out[key]:>8.2f}%")
        print(
            f"  {'correctly classified':<22} = "
            f"{100 * out['correctly_classified']:>8.2f}%"
        )
        print()

    # Information criteria
    elif "AIC" in out:
        if "ll" in out:
            print(f"  {'ll':<10} = {out['ll']:>12.4f}")
        print(f"  {'AIC':<10} = {out['AIC']:>12.4f}")
        print(f"  {'BIC':<10} = {out['BIC']:>12.4f}")
        print(f"  {'HQIC':<10} = {out['HQIC']:>12.4f}")
        print(f"  {'n':<10} = {out['n']:>12d}")
        print(f"  {'k':<10} = {out['k']:>12d}")
        print()

    # Normality (two tests)
    elif "jarque_bera" in out:
        print(f"  {'Jarque-Bera':<16} = {out['jarque_bera']:>12.4f}")
        print(f"  {'  p-value':<16} = {out['jb_pvalue']:>12.4f}")
        print(f"  {'  skewness':<16} = {out['skewness']:>12.4f}")
        print(f"  {'  excess kurt.':<16} = {out['excess_kurtosis']:>12.4f}")
        if "shapiro_wilk" in out:
            print()
            print(f"  {'Shapiro-Wilk':<16} = {out['shapiro_wilk']:>12.4f}")
            print(f"  {'  p-value':<16} = {out['sw_pvalue']:>12.4f}")
        print()

    # Leverage / influence
    elif "cooks_d" in out:
        n_inf = out["n_influential"]
        thresh = out["cooks_d_threshold"]
        print(f"  Cook's D threshold (4/n) = {thresh:.4f}")
        print(f"  Observations exceeding threshold: {n_inf}")
        if n_inf > 0 and n_inf <= 20:
            print(f"  Influential obs indices: {out['influential_obs']}")
        elif n_inf > 20:
            print(f"  (Showing first 20): {out['influential_obs'][:20]}")
        print(f"\n  DFBETAS threshold (2/sqrt(n)) = {out['dfbetas_threshold']:.4f}")
        print(f"  Observations with large DFBETAS: {len(out['dfbetas_flagged_obs'])}")
        print()

    # Standard single-statistic test
    elif "statistic" in out:
        label = out.get("statistic_label", "stat")
        print(f"  {label:<10} = {out['statistic']:>12.4f}")
        if "pvalue" in out and out["pvalue"] is not None:
            print(f"  {'p-value':<10} = {out['pvalue']:>12.4f}")
        if "range" in out:
            print(f"  Range: {out['range']}")
        print()

    # Interpretation arrow
    interp = out.get("interpretation", "")
    if interp:
        # Wrap long lines
        _print_wrapped(f"  -> {interp}", width=w)

    print(line)


def _print_all(outputs: List[Dict[str, Any]]) -> None:
    """Print the comprehensive estat report."""
    w = _LINE_WIDTH
    line = _fmt_line(w)

    print()
    print(line)
    print("  COMPREHENSIVE POST-ESTIMATION DIAGNOSTICS")
    print(line)
    print()

    for out in outputs:
        _print_result(out)
        print()

    print(line)
    print("  End of diagnostics")
    print(line)


def _print_wrapped(text: str, width: int = _LINE_WIDTH) -> None:
    """Simple word-wrap for interpretation strings."""
    words = text.split()
    current_line = ""
    for word in words:
        if len(current_line) + len(word) + 1 > width:
            print(current_line)
            current_line = "    " + word  # indent continuation
        else:
            current_line = current_line + " " + word if current_line else word
    if current_line:
        print(current_line)
