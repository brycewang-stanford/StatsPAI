"""
Advanced instrumental variables estimators.

Implements LIML, Fuller's k-class, JIVE (Jackknife IV), and LASSO-IV
for settings with many/weak instruments.

Equivalent to Stata's ``ivregress liml`` and R's ``AER::ivreg()``.

References
----------
Anderson, T.W. & Rubin, H. (1949).
"Estimation of the Parameters of a Single Equation in a Complete System
of Stochastic Equations." *Annals of Math. Stats.*, 20(1), 46-63. [@anderson1949estimation]

Fuller, W.A. (1977).
"Some Properties of a Modification of the Limited Information Estimator."
*Econometrica*, 45(4), 939-953. [@fuller1977some]

Angrist, J.D., Imbens, G.W. & Krueger, A.B. (1999).
"Jackknife Instrumental Variables Estimation."
*Journal of Applied Econometrics*, 14(1), 57-67. [@angrist1999jackknife]

Belloni, A., Chen, D., Chernozhukov, V. & Hansen, C. (2012).
"Sparse Models and Methods for Optimal Instruments with an Application
to Eminent Domain." *Econometrica*, 80(6), 2369-2429. [@belloni2012sparse]

Chernozhukov, V., Hansen, C. & Spindler, M. (2016). "hdm:
High-Dimensional Metrics." *The R Journal*, 8(2), 185-199.
[@chernozhukov2016hdm] — reference R implementation (``rlassoIV``).
"""

import re
import warnings
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .._aliases import accepts_aliases
from .._input_validation import require_choice
from ..core._call_record import records_call
from ..core._linalg import lstsq as _lstsq
from ..core._linalg import pinv as _pinv
from ..core._projection import TallGram, group_sums
from ..core._term_names import INTERCEPT, attach_term_aliases
from ..core._vcov_spec import markout_clusters
from ..core.results import EconometricResults
from ..exceptions import MethodIncompatibility


def _parse_liml_formula(
    formula: str,
) -> Tuple[str, List[str], List[str], List[str]]:
    """Split an IV formula into ``(y, x_exog, x_endog, z)``.

    Two spellings are read: ``"y ~ x_exog | x_endog | z"`` and the
    parenthesised ``"y ~ x_exog + (x_endog ~ z)"``, where the bracket may
    sit anywhere among the exogenous terms. Anything else is rejected:
    a formula that is only half understood would put controls among the
    instruments without saying so.
    """

    def _terms(text: str) -> List[str]:
        return [v.strip() for v in text.split("+") if v.strip() not in ("", "1")]

    if formula.count("~") < 1:
        raise MethodIncompatibility(
            f"liml could not read the formula {formula!r}: no '~'.",
            recovery_hint='Write "y ~ x_exog + (x_endog ~ z)".',
        )
    lhs, rhs = formula.split("~", 1)
    brackets = re.findall(r"\(([^()~]+)~([^()]+)\)", rhs)
    if brackets:
        rest = re.sub(r"\(([^()~]+)~([^()]+)\)", "", rhs)
        if len(brackets) > 1 or "(" in rest or ")" in rest or "~" in rest:
            raise MethodIncompatibility(
                f"liml could not read the formula {formula!r}: expected "
                "exactly one '(x_endog ~ z)' block.",
                recovery_hint=(
                    "List every endogenous regressor and every excluded "
                    'instrument inside one bracket, e.g. "y ~ x + (d1 + d2 ~ '
                    'z1 + z2 + z3)", or pass y=, x_endog=, x_exog=, z=.'
                ),
            )
        return lhs.strip(), _terms(rest), _terms(brackets[0][0]), _terms(brackets[0][1])
    parts = rhs.split("|")
    if len(parts) != 3 or "(" in rhs or ")" in rhs or "~" in rhs:
        raise MethodIncompatibility(
            f"liml could not read the formula {formula!r}.",
            recovery_hint=(
                'Write "y ~ x_exog + (x_endog ~ z)" or "y ~ x_exog | x_endog '
                '| z", or pass y=, x_endog=, x_exog=, z=.'
            ),
        )
    return lhs.strip(), _terms(parts[0]), _terms(parts[1]), _terms(parts[2])


def _omit_collinear_iv(
    df: pd.DataFrame,
    x_endog: List[str],
    x_exog: List[str],
    z: List[str],
    who: str,
) -> Tuple[List[str], List[str], List[Dict[str, str]]]:
    """Omit perfectly collinear exogenous regressors and instruments.

    Scans the constant, then ``x_exog``, then ``z`` in the order written,
    and omits the later member of each dependent set, as Stata's
    ``ivregress`` / ``jive`` do (``note: t6 omitted because of
    collinearity``). An endogenous regressor that the exogenous columns
    reproduce is refused, since dropping it would change the question.
    """
    from ..core._collinear import drop_collinear

    n = len(df)
    cols = list(x_exog) + list(z)

    def _design(names: List[str]) -> np.ndarray:
        return np.column_stack(
            [np.ones(n)] + [df[v].to_numpy(dtype=float) for v in names]
        )

    _, kept, omitted, _ = drop_collinear(
        _design(cols), [INTERCEPT] + cols, who, stacklevel=4
    )
    kept_set = set(kept)
    x_exog = [v for v in x_exog if v in kept_set]
    z = [v for v in z if v in kept_set]
    if not z:
        raise MethodIncompatibility(
            f"{who}: every excluded instrument is collinear with the included "
            "exogenous regressors",
            recovery_hint="Pass instruments that vary independently of x_exog.",
        )
    endog_cols = x_exog + list(x_endog)
    _, _, endog_omitted, _ = drop_collinear(
        _design(endog_cols), [INTERCEPT] + endog_cols, who, stacklevel=4
    )
    if endog_omitted:
        raise MethodIncompatibility(
            f"{who}: endogenous regressor(s) "
            + ", ".join(o["variable"] for o in endog_omitted)
            + " collinear with the included exogenous regressors",
            recovery_hint="Remove the endogenous regressor or the exogenous "
            "regressors it duplicates.",
        )
    return x_exog, z, omitted


def _liml_vcov_info(
    robust: str, cluster: Optional[str], small: bool, n_clusters: Optional[int]
) -> Dict[str, Any]:
    """``model_info`` keys that name the variance ``sp.liml`` computed."""
    if robust == "cluster":
        return {"robust": "cluster", "cluster": cluster, "n_clusters": n_clusters}
    if robust == "many_weak":
        return {"robust": robust, "se_type": "many weak instruments"}
    if robust in ("robust", "hc1"):
        return {"robust": "hc1" if small else "hc0"}
    return {"robust": robust}


@records_call("liml")
@accepts_aliases(vce="robust")
@markout_clusters
def liml(
    formula: Optional[str] = None,
    data: Optional[pd.DataFrame] = None,
    y: Optional[str] = None,
    x_endog: Optional[List[str]] = None,
    x_exog: Optional[List[str]] = None,
    z: Optional[List[str]] = None,
    robust: str = "nonrobust",
    cluster: Optional[str] = None,
    fuller: Optional[float] = None,
    alpha: float = 0.05,
    small: bool = True,
) -> EconometricResults:
    """
    Limited Information Maximum Likelihood (LIML) estimator.

    More robust to weak instruments than 2SLS. Fuller's modification
    provides improved finite-sample properties.

    Equivalent to Stata's ``ivregress liml y (x_endog = z) x_exog, small``
    (``small=False`` for ``ivregress liml`` without ``small``).

    Parameters
    ----------
    formula : str, optional
        Formula: "y ~ x_exog | x_endog | z" or "y ~ x_exog + (x_endog ~ z)".
        The bracket may sit anywhere among the exogenous terms; a formula
        in neither form is rejected.
    data : pd.DataFrame
    y : str
        Outcome variable.
    x_endog : list of str
        Endogenous regressors.
    x_exog : list of str
        Exogenous regressors (included instruments).
    z : list of str
        Excluded instruments.
    robust : str, default 'nonrobust'
        ``'nonrobust'``, ``'robust'`` / ``'hc0'`` / ``'hc1'``, ``'cluster'``
        (with ``cluster=``), or ``'many_weak'``: the many-instrument
        standard errors of Hansen, Hausman and Newey (2008), Bekker's (1994)
        variance plus third- and fourth-moment terms for non-normal
        (homoskedastic) errors, valid when the number of instruments grows
        with the sample. The leverages are those of the instruments (R
        ``ivmodel``'s ``manyweakSE`` uses the regressors' and differs).
    cluster : str, optional
    fuller : float, optional
        Fuller's constant (typically 1 or 4). If None, pure LIML.
    alpha : float, default 0.05
    small : bool, default True
        Small-sample statistics, as Stata's ``ivregress liml ..., small``
        and as ``sp.iv(method="liml")``: the classical variance divides the
        residual sum of squares by ``N - K``, ``robust`` is HC1, a cluster
        variance carries ``G/(G-1) * (N-1)/(N-K)``, and inference is t with
        ``N - K`` degrees of freedom (``G - 1`` with ``cluster=``).
        ``small=False`` gives ``ivregress liml``'s default large-sample
        statistics: ``N`` divisor, HC0 for ``robust`` / ``hc1``, no cluster
        factor, and z inference. The coefficients do not change. Not
        defined with ``robust='many_weak'``.

    Returns
    -------
    EconometricResults

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(42)
    >>> n = 300
    >>> z1, z2 = rng.normal(size=n), rng.normal(size=n)   # excluded instruments
    >>> exper = rng.normal(size=n)                        # exogenous control
    >>> u = rng.normal(size=n)                            # endogeneity
    >>> educ = 0.6 * z1 + 0.5 * z2 + 0.3 * exper + u + rng.normal(size=n)
    >>> lwage = 1.0 + 0.8 * educ + 0.2 * exper + 1.5 * u + rng.normal(size=n)
    >>> df = pd.DataFrame({'lwage': lwage, 'educ': educ, 'exper': exper,
    ...                    'z1': z1, 'z2': z2})
    >>> result = sp.liml(data=df, y='lwage', x_endog=['educ'],
    ...                  x_exog=['exper'], z=['z1', 'z2'])
    >>> bool(abs(result.params['educ'] - 0.8) < 0.2)
    True

    References
    ----------
    hansen2008estimation, bekker1994alternative
    """
    if formula is not None:
        from ..core.utils import refuse_bar_block

        # "y ~ x | d | z" is liml's own spelling; next to an "(d ~ z)" bracket
        # the bar can only mean fixed effects.
        if isinstance(formula, str) and formula.count("~") > 1:
            refuse_bar_block(
                formula,
                "sp.liml",
                "Use sp.iv(formula_without_the_bar, data=df, absorb=[...], "
                "method='liml'), or write the effects as C(...) terms.",
            )
        # Parse IV formula
        y, x_exog, x_endog, z = _parse_liml_formula(formula)

    if not isinstance(small, (bool, np.bool_)):
        raise MethodIncompatibility(
            f"liml: small must be True or False, got {small!r}.",
            recovery_hint="small=False is ivregress liml without `small`.",
        )
    small = bool(small)
    if x_exog is None:
        x_exog = []
    if data is None or y is None or x_endog is None or z is None:
        raise MethodIncompatibility(
            "liml requires data, y, x_endog, and z unless all are supplied "
            "by formula",
            recovery_hint=(
                "Pass data= plus y=, x_endog=, z=, or provide a complete " "IV formula."
            ),
        )

    from ..core.utils import refuse_label_columns

    refuse_label_columns(data, list(x_endog) + list(x_exog) + list(z), function="liml")
    df = data.dropna(subset=[y] + x_endog + x_exog + z)
    n = len(df)
    x_exog, z, omitted = _omit_collinear_iv(df, x_endog, list(x_exog), list(z), "liml")

    Y = df[y].values.astype(float)
    X_endog = df[x_endog].values.astype(float).reshape(n, -1)
    X_exog = (
        np.column_stack([np.ones(n)] + [df[v].values for v in x_exog])
        if x_exog
        else np.ones((n, 1))
    )
    Z_excl = df[z].values.astype(float).reshape(n, -1)

    # All instruments: exogenous regressors + excluded instruments
    Z_all = np.column_stack([X_exog, Z_excl])

    # All regressors: exogenous + endogenous
    X_all = np.column_stack([X_exog, X_endog])
    k = X_all.shape[1]

    # Projections are applied, never formed: the n x n matrices used here
    # before made sp.liml O(n^2) in memory (10 GB at n = 20,000). On a large
    # design one certified factor of the instruments carries all of them.
    from .iv import _liml_kappa, _projector

    tall = TallGram.of(Z_all)
    if tall is None:
        proj_z = _projector(Z_all, np.linalg.inv(Z_all.T @ Z_all))

    # kappa is the smallest generalized eigenvalue of Anderson (1951). It is
    # the routine of sp.iv(method="liml"), which forms kappa - 1 directly; the
    # version that stood here took it as the difference of two cross-products
    # and lost the digits that cancel when kappa is close to one.
    kappa = _liml_kappa(Y, X_exog, X_endog, Z_excl, tall)

    if fuller is not None:
        kappa = kappa - fuller / (n - Z_all.shape[1])

    # k-class estimator: β = (X'(I - κMz)X)^{-1} X'(I - κMz)Y, with
    # (I - κMz) X = (1 - κ) X + κ Pz X.
    if tall is not None:
        PzX = np.column_stack([X_exog, tall.project(X_endog)])
    else:
        PzX = proj_z(X_all)
    AX = (1.0 - kappa) * X_all + kappa * PzX
    XtWX = X_all.T @ AX
    try:
        XtWY = AX.T @ Y
        beta = np.linalg.solve(XtWX, XtWY)
    except np.linalg.LinAlgError:
        beta = np.full(k, np.nan)

    resid = Y - X_all @ beta
    if tall is not None and np.all(np.isfinite(beta)):
        # One step of refinement: with weak instruments X'(I - kappa M)X is
        # ill conditioned and the solve alone is good to nine digits only.
        beta = beta + np.linalg.solve(XtWX, AX.T @ resid)
        resid = Y - X_all @ beta

    # Standard errors
    try:
        XtX_inv = np.linalg.inv(XtWX) if not np.any(np.isnan(beta)) else np.eye(k)
    except np.linalg.LinAlgError:
        XtX_inv = _pinv(XtWX)

    # Stata grammar: vce='robust' / True / 'cluster firm'.
    from ..core._vcov_spec import parse_se_request

    many_weak = isinstance(robust, str) and robust.strip().lower() in (
        "many_weak",
        "manyweak",
    )
    if many_weak and cluster is not None:
        raise MethodIncompatibility(
            "liml: robust='many_weak' has no clustered version.",
            recovery_hint="Drop cluster=, or use robust='cluster'.",
        )
    se_req = parse_se_request(
        "nonrobust" if many_weak else robust,
        cluster,
        function="liml",
        supported=("nonrobust", "robust", "hc0", "hc1", "cluster"),
    )
    robust, cluster = se_req.kind, se_req.cluster
    if many_weak:
        robust = "many_weak"
        if not small:
            raise MethodIncompatibility(
                "liml: small=False is ivregress's large-sample convention; "
                "robust='many_weak' has its own variance.",
                recovery_hint="Drop small=False or use another robust=.",
            )

    # Sandwich meat: the instrument-projected regressors P_Z X, for every
    # k-class estimator. This is what Stata's ``ivregress liml`` and
    # ``linearmodels.IVLIML`` compute (bit-for-bit against Stata 18 in
    # tests/reference_parity/test_vce_grammar_stata_parity.py). The k-class
    # first-order-condition form (I - kappa M_Z) X used here before differs
    # by (kappa - 1) M_Z X, which is asymptotically negligible and zero at
    # kappa = 1 (2SLS), but moved robust / cluster SEs ~0.05% away from both
    # references. Bread and meat use the small-sample convention of
    # ``ivregress ..., small``, like the classical SE below.
    scores = PzX * resid[:, None]
    if robust == "many_weak":
        from ._many_iv_se import hhn_vcov

        Qz = np.linalg.qr(Z_all)[0]
        var_cov = hhn_vcov(Y, X_all, beta, Qz, lambda M: Qz @ (Qz.T @ M))
    elif robust == "cluster":
        clusters = df[cluster].values
        unique_cl, codes = np.unique(clusters, return_inverse=True)
        n_cl = len(unique_cl)
        summed = group_sums(scores, codes, n_cl)
        # ``ivregress liml, vce(cluster)`` without ``small`` carries no
        # finite-sample factor at all (read off Stata 18).
        correction = n_cl / (n_cl - 1) * (n - 1) / (n - k) if small else 1.0
        var_cov = correction * XtX_inv @ (summed.T @ summed) @ XtX_inv
    elif robust in ("robust", "hc0", "hc1"):
        var_cov = XtX_inv @ (scores.T @ scores) @ XtX_inv
        if robust != "hc0" and small:
            # ``vce(robust) small`` = N/(N-K); sp.liml(robust=...) used to
            # return the unscaled HC0 while sp.iv(method='liml') returned HC1.
            var_cov = var_cov * (n / (n - k))
    else:
        sigma2 = np.sum(resid**2) / ((n - k) if small else n)
        var_cov = sigma2 * XtX_inv

    se = np.sqrt(np.diag(var_cov))

    # Variable names
    # Estimated on [1, x_exog, x_endog]; reported as Intercept, endogenous,
    # exogenous (R fixest's order; Stata lists the constant last).
    var_names = [INTERCEPT] + list(x_exog) + list(x_endog)
    order = [INTERCEPT] + list(x_endog) + list(x_exog)
    params = pd.Series(beta, index=var_names).reindex(order)
    std_errors = pd.Series(se, index=var_names).reindex(order)
    # the matrix behind the standard errors, in the reported order
    # (sp.lincom / sp.nlcom / sp.test read data_info['var_cov'])
    var_cov_out = (
        pd.DataFrame(var_cov, index=var_names, columns=var_names)
        .loc[order, order]
        .to_numpy(dtype=float)
    )

    # Diagnostics
    tss = np.sum((Y - Y.mean()) ** 2)
    rss = np.sum(resid**2)
    r2 = 1 - rss / tss

    model_name = "LIML" if fuller is None else f"Fuller (a={fuller})"

    # First-stage strength: the binding (weakest) excluded-instrument F across
    # endogenous regressors, so result.violations() flags weak instruments even
    # when the workflow picks LIML (the weak-IV-robust estimator). Additive —
    # does not touch the LIML point estimate or SE.
    try:
        from .iv import _first_stage_diagnostics

        _fs = _first_stage_diagnostics(
            X_exog, X_endog, Z_all, n, Z_excl.shape[1], tall=tall
        )
        _fvals = [
            fs["f_statistic"]
            for fs in _fs
            if fs.get("f_statistic") is not None and np.isfinite(fs["f_statistic"])
        ]
    except (np.linalg.LinAlgError, ValueError, KeyError):
        _fvals = []
    first_stage_f = float(min(_fvals)) if _fvals else None

    _result = EconometricResults(
        params=params,
        std_errors=std_errors,
        model_info={
            "alpha": alpha,
            "model_type": model_name,
            "method": "Limited Information Maximum Likelihood",
            "kappa": kappa,
            "fuller_constant": fuller,
            "endog_vars": x_endog,
            "instruments": z,
            "first_stage_f": first_stage_f,
            "omitted": omitted,
            "small": small,
            # what the summary prints as "Std. errors"
            **_liml_vcov_info(robust, cluster, small, locals().get("n_cl")),
        },
        data_info={
            "n_obs": n,
            "df_resid": n - k,
            "dep_var": y,
            "var_cov": var_cov_out,
            # ``ivregress liml`` without ``small`` reports z statistics; with
            # ``small`` and vce(cluster) t(G - 1), as sp.iv(method="liml")
            **({} if small else {"inference": "z"}),
            **({"df_inference": n_cl - 1} if small and robust == "cluster" else {}),
        },
        diagnostics={
            "r_squared": r2,
            "kappa": kappa,
            "n_instruments": len(z),
            "n_endogenous": len(x_endog),
        },
    )
    try:
        from ..output._lineage import attach_provenance as _attach_prov

        _attach_prov(
            _result,
            function="sp.iv.liml",
            params={
                "formula": formula,
                "y": y,
                "x_endog": list(x_endog) if x_endog else None,
                "x_exog": list(x_exog) if x_exog else None,
                "z": list(z) if z else None,
                "robust": robust,
                "cluster": cluster,
                "fuller": fuller,
                "alpha": alpha,
                "small": small,
            },
            data=data,
            overwrite=False,
        )
    except Exception:  # pragma: no cover
        pass
    return attach_term_aliases(_result, {"_cons": INTERCEPT}, "sp.liml")


_JIVE_SE_KINDS = ("nonrobust", "robust", "hc0", "cluster")


@records_call("jive")
@accepts_aliases(vce="robust")
def jive(
    data: pd.DataFrame,
    y: str,
    x_endog: List[str],
    x_exog: Optional[List[str]] = None,
    z: Optional[List[str]] = None,
    robust: str = "nonrobust",
    cluster: Optional[str] = None,
    variant: str = "jive1",
    alpha: float = 0.05,
) -> EconometricResults:
    """
    Jackknife Instrumental Variables Estimation (JIVE).

    Reduces finite-sample bias from many instruments by using
    leave-one-out fitted values as instruments.

    Parameters
    ----------
    data : pd.DataFrame
    y : str
    x_endog : list of str
    x_exog : list of str, optional
    z : list of str
    robust : str, default 'nonrobust'
        ``'nonrobust'``, ``'robust'`` or ``'hc0'`` (the same sandwich, no
        small-sample factor), or ``'cluster'`` with ``cluster=``. Any other
        kind raises.
    cluster : str, optional
    variant : str, default 'jive1'
        Angrist, Imbens & Krueger (1999) jackknife instrument, used as the
        instrument in an IV second stage (Stata ``jive``'s ``ujive1`` /
        ``ujive2``):

        - ``'jive1'``: ``(Z_i pi - h_i x_i) / (1 - h_i)`` -- the
          leave-one-out first-stage fitted value.
        - ``'jive2'``: ``(Z_i pi - h_i x_i) / (1 - 1/n)``.

        ``h_i`` is the leverage of the first-stage regression on the
        included exogenous regressors and the excluded instruments.
    alpha : float, default 0.05

    Returns
    -------
    EconometricResults

    Notes
    -----
    Point estimates and the ``robust`` (HC0) standard errors reproduce
    Stata ``jive`` (Stata Journal package st0108, SJ 6-3) ``ujive1`` /
    ``ujive2``, and so does the default standard error, the homoskedastic
    IV sandwich ``s^2 (X_J'X)^-1 X_J'X_J (X_J'X)^-1`` with
    ``s^2 = e'e / (n - k)``. ``cluster`` uses the ``G/(G-1)`` factor only;
    no reference implementation offers clustered JIVE.

    Through 1.28.0 ``variant='jive2'`` computed ``fitted / (1 - h_i)``,
    which is not a jackknife instrument (it keeps observation ``i``'s own
    contribution), and the default standard error was
    ``s^2 (X_J'X)^-1``, which omits the sandwich and understated the SE
    by half on the reference fixture.

    References
    ----------
    angrist1999jackknife

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(42)
    >>> n = 300
    >>> Z = rng.normal(size=(n, 5))                  # many instruments
    >>> u = rng.normal(size=n)
    >>> x = Z @ np.full(5, 0.4) + u + rng.normal(size=n)
    >>> y = 1.0 * x + 1.5 * u + rng.normal(size=n)
    >>> df = pd.DataFrame(Z, columns=[f'z{i}' for i in range(5)])
    >>> df['y'], df['x'] = y, x
    >>> result = sp.jive(df, y='y', x_endog=['x'],
    ...                  z=[f'z{i}' for i in range(5)])
    >>> bool(abs(result.params['x'] - 1.0) < 0.2)  # bias-reduced IV estimate
    True
    """
    from ..core._vcov_spec import parse_se_request

    # Any word used to be taken and answered with the HC0 sandwich, so
    # robust='hc3' or a misspelling returned HC0 errors without saying so.
    se_request = parse_se_request(
        robust, cluster, function="jive", supported=_JIVE_SE_KINDS
    )
    robust, cluster = se_request.kind, se_request.cluster
    if x_exog is None:
        x_exog = []
    if z is None:
        raise MethodIncompatibility(
            "jive requires z excluded instruments",
            recovery_hint="Pass z=[...] with at least one excluded instrument.",
        )

    from ..core.utils import refuse_label_columns

    refuse_label_columns(data, list(x_endog) + list(x_exog) + list(z), function="jive")
    df = data.dropna(subset=[y] + x_endog + x_exog + z)
    n = len(df)
    # A rank-deficient Z or X used to go straight into ``inv`` and returned
    # meaningless numbers without a warning (Mixtape judge_fe example).
    x_exog, z, omitted = _omit_collinear_iv(df, x_endog, list(x_exog), list(z), "jive")

    Y = df[y].values.astype(float)
    X_endog = df[x_endog].values.astype(float).reshape(n, -1)
    X_exog = (
        np.column_stack([np.ones(n)] + [df[v].values for v in x_exog])
        if x_exog
        else np.ones((n, 1))
    )
    Z_excl = df[z].values.astype(float).reshape(n, -1)
    Z_all = np.column_stack([X_exog, Z_excl])

    if variant not in ("jive1", "jive2"):
        raise MethodIncompatibility(
            f"variant must be 'jive1' or 'jive2'; got {variant!r}"
        )

    # First-stage leverages and fitted values through a thin QR, so the
    # n x n projection matrix is never formed.
    Q, _ = np.linalg.qr(Z_all)
    h_ii = np.einsum("ij,ij->i", Q, Q)

    X_endog_hat = np.zeros_like(X_endog, dtype=np.float64)
    for j in range(X_endog.shape[1]):
        x_j = X_endog[:, j]
        loo_num = Q @ (Q.T @ x_j) - h_ii * x_j
        if variant == "jive1":
            X_endog_hat[:, j] = loo_num / np.maximum(1 - h_ii, 1e-10)
        else:
            X_endog_hat[:, j] = loo_num / (1.0 - 1.0 / n)

    # IV second stage with the jackknife instruments
    X_all = np.column_stack([X_exog, X_endog])
    X_hat = np.column_stack([X_exog, X_endog_hat])

    k = X_all.shape[1]

    try:
        XhX_inv = np.linalg.inv(X_hat.T @ X_all)
        beta = XhX_inv @ (X_hat.T @ Y)
    except np.linalg.LinAlgError:
        XhX_inv = np.full((k, k), np.nan)
        beta = np.full(k, np.nan)

    resid = Y - X_all @ beta

    if cluster is not None:
        clusters = df[cluster].values
        _, codes = np.unique(clusters, return_inverse=True)
        n_cl = int(codes.max()) + 1
        sums = np.zeros((n_cl, k))
        np.add.at(sums, codes, X_hat * resid[:, None])
        meat = sums.T @ sums * (n_cl / (n_cl - 1))
    elif robust != "nonrobust":
        meat = (X_hat * (resid**2)[:, None]).T @ X_hat
    else:
        sigma2 = float(resid @ resid) / (n - k)
        meat = sigma2 * (X_hat.T @ X_hat)
    var_cov = XhX_inv @ meat @ XhX_inv.T

    se = np.sqrt(np.abs(np.diag(var_cov)))

    # Estimated on [1, x_exog, x_endog]; reported as Intercept, endogenous,
    # exogenous (R fixest's order; Stata lists the constant last).
    var_names = [INTERCEPT] + list(x_exog) + list(x_endog)
    order = [INTERCEPT] + list(x_endog) + list(x_exog)
    params = pd.Series(beta, index=var_names).reindex(order)
    std_errors = pd.Series(se, index=var_names).reindex(order)

    # First-stage strength so result.violations() flags weak instruments — JIVE
    # is chosen precisely under weak/many instruments, so the diagnostic belongs
    # on the result. Additive: does not touch the JIVE point estimate or SE.
    try:
        from .iv import _first_stage_diagnostics

        _fs = _first_stage_diagnostics(X_exog, X_endog, Z_all, n, Z_excl.shape[1])
        _fvals = [
            fs["f_statistic"]
            for fs in _fs
            if fs.get("f_statistic") is not None and np.isfinite(fs["f_statistic"])
        ]
    except (np.linalg.LinAlgError, ValueError, KeyError):
        _fvals = []
    first_stage_f = float(min(_fvals)) if _fvals else None

    _result = EconometricResults(
        params=params,
        std_errors=std_errors,
        model_info={
            "alpha": alpha,
            "model_type": f"JIVE ({variant.upper()})",
            "method": "Jackknife Instrumental Variables",
            "endog_vars": x_endog,
            "instruments": z,
            "variant": variant,
            "first_stage_f": first_stage_f,
            "omitted": omitted,
            # what the summary prints as "Std. errors": 'robust' is HC0 here
            "robust": "nonrobust" if robust == "nonrobust" else "hc0",
            **(
                {"cluster": cluster, "n_clusters": n_cl, "robust": "cluster"}
                if cluster is not None
                else {}
            ),
        },
        data_info={"n_obs": n, "df_resid": n - k, "dep_var": y},
        diagnostics={"n_instruments": len(z), "n_endogenous": len(x_endog)},
    )
    try:
        from ..output._lineage import attach_provenance as _attach_prov

        _attach_prov(
            _result,
            function="sp.iv.jive",
            params={
                "y": y,
                "x_endog": list(x_endog),
                "x_exog": list(x_exog) if x_exog else None,
                "z": list(z) if z else None,
                "robust": robust,
                "cluster": cluster,
                "variant": variant,
                "alpha": alpha,
            },
            data=data,
            overwrite=False,
        )
    except Exception:  # pragma: no cover
        pass
    return attach_term_aliases(_result, {"_cons": INTERCEPT}, "sp.jive")


@records_call("lasso_iv")
@accepts_aliases(vce="robust")
def lasso_iv(
    data: pd.DataFrame,
    y: str,
    x_endog: Optional[List[str]] = None,
    x_exog: Optional[List[str]] = None,
    z: Optional[List[str]] = None,
    robust: str = "robust",
    cluster: Optional[str] = None,
    penalty: str = "bic",
    alpha: float = 0.05,
    d: Optional[Any] = None,
) -> EconometricResults:
    """
    LASSO-selected instrumental variables (information-criterion penalty).

    Uses LASSO to select relevant instruments from a large set, then
    estimates IV/2SLS with the selected instruments. The Lasso penalty is
    chosen by BIC / AIC over a fixed grid or by cross-validation, on
    instruments partialled of the exogenous regressors.

    This is *not* the estimator of Belloni, Chen, Chernozhukov & Hansen
    (2012), which selects instruments with the rigorous plug-in penalty and
    heteroskedasticity-adapted loadings: that estimator is
    :func:`sp.rlasso_iv` (``select_X=False``), which reproduces R
    ``hdm::rlassoIV``. Through 1.28.0 this function's docstring and
    ``model_info['method']`` attributed it to BCCH (2012).

    Parameters
    ----------
    data : pd.DataFrame
    y : str
    x_endog : list of str
    x_exog : list of str, optional
    z : list of str
        Full set of candidate instruments.
    robust : str, default 'robust'
    cluster : str, optional
    penalty : str, default 'bic'
        Instrument selection criterion: 'bic', 'aic', 'cv'.
    alpha : float, default 0.05

    Returns
    -------
    EconometricResults

    Notes
    -----
    .. versionchanged:: 1.62.0
        The instruments and the endogenous regressor are standardised before the
        selection, so the selected instruments do not depend on their units.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(7)
    >>> n = 400
    >>> # 20 candidate instruments, only the first 5 are relevant
    >>> Z = rng.normal(size=(n, 20))
    >>> u = rng.normal(size=n)                            # endogeneity
    >>> educ = Z[:, :5] @ np.full(5, 0.5) + u + rng.normal(size=n)
    >>> lwage = 1.0 + 0.7 * educ + 1.2 * u + rng.normal(size=n)
    >>> df = pd.DataFrame(Z, columns=[f'z{i}' for i in range(20)])
    >>> df['lwage'], df['educ'] = lwage, educ
    >>> result = sp.lasso_iv(df, y='lwage', x_endog=['educ'],
    ...                      z=[f'z{i}' for i in range(20)])
    >>> bool(abs(result.params['educ'] - 0.7) < 0.2)
    True
    """
    require_choice(
        penalty, ("bic", "aic", "cv"), argument="penalty", function="lasso_iv"
    )
    from ..core._param_aliases import resolve_alias

    if isinstance(d, str):
        d = [d]
    x_endog = resolve_alias("x_endog", x_endog, "d", d)
    if x_endog is None:
        raise TypeError("lasso_iv() missing required argument: 'x_endog' (alias 'd')")
    if isinstance(x_endog, str):
        x_endog = [x_endog]
    if x_exog is None:
        x_exog = []
    if z is None:
        raise MethodIncompatibility(
            "lasso_iv requires z candidate instruments",
            recovery_hint="Pass z=[...] with the candidate instrument set.",
        )

    from ..core.utils import refuse_label_columns

    refuse_label_columns(
        data, list(x_endog) + list(x_exog) + list(z), function="lasso_iv"
    )
    df = data.dropna(subset=[y] + x_endog + x_exog + z)
    n = len(df)

    Z_candidates = df[z].values.astype(float)
    X_exog_mat = (
        np.column_stack([np.ones(n)] + [df[v].values for v in x_exog])
        if x_exog
        else np.ones((n, 1))
    )

    # Partial out exogenous regressors from instruments and endogenous vars
    # (least-squares residuals; the n x n annihilator is never formed).
    def _resid(M: np.ndarray) -> np.ndarray:
        coef, *_ = _lstsq(X_exog_mat, M, rcond=None)
        return M - X_exog_mat @ coef

    Z_tilde = _resid(Z_candidates)  # residualized instruments
    X_endog_tilde = _resid(df[x_endog].values.astype(float).reshape(n, -1))
    # Standardised, so that neither the penalty grid below nor which
    # instrument is shrunk hardest depends on the units of a variable.
    z_sd, d_sd = Z_tilde.std(axis=0), X_endog_tilde.std(axis=0)
    Z_tilde = Z_tilde / np.where(z_sd > 0, z_sd, 1.0)
    X_endog_tilde = X_endog_tilde / np.where(d_sd > 0, d_sd, 1.0)

    # LASSO selection for each endogenous variable
    selected_z_indices = set()

    for j in range(X_endog_tilde.shape[1]):
        x_j = X_endog_tilde[:, j]

        # Cross-validated LASSO
        from sklearn.linear_model import Lasso, LassoCV

        if penalty == "cv":
            lasso = LassoCV(cv=5, max_iter=10000, random_state=42)
            lasso.fit(Z_tilde, x_j)
        else:
            # Use BIC to select lambda
            alphas = np.logspace(-4, 1, 50)
            best_bic = np.inf
            best_alpha = alphas[0]

            for a in alphas:
                lasso_temp = Lasso(alpha=a, max_iter=10000, random_state=0)
                lasso_temp.fit(Z_tilde, x_j)
                pred = lasso_temp.predict(Z_tilde)
                rss = np.sum((x_j - pred) ** 2)
                k_sel = np.sum(np.abs(lasso_temp.coef_) > 1e-10)
                if penalty == "bic":
                    criterion = n * np.log(rss / n) + k_sel * np.log(n)
                else:
                    criterion = n * np.log(rss / n) + 2 * k_sel

                if criterion < best_bic:
                    best_bic = criterion
                    best_alpha = a

            lasso = Lasso(alpha=best_alpha, max_iter=10000, random_state=0)
            lasso.fit(Z_tilde, x_j)

        # Selected instruments
        sel_idx = np.where(np.abs(lasso.coef_) > 1e-10)[0]
        selected_z_indices.update(sel_idx.tolist())

    selected_z = [z[i] for i in sorted(selected_z_indices)]

    if len(selected_z) == 0:
        warnings.warn("LASSO selected no instruments. Using all instruments.")
        selected_z = z

    # 2SLS with selected instruments. Build a formula string to drive the
    # current ``sp.iv`` formula-only API (``y ~ (endog ~ z) + exog``).
    # Map legacy ``robust='robust'`` to the modern HC1 enum.
    from ..regression.iv import iv

    endog_str = " + ".join(x_endog)
    z_str = " + ".join(selected_z)
    exog_str = (" + " + " + ".join(x_exog)) if x_exog else ""
    formula = f"{y} ~ ({endog_str} ~ {z_str}){exog_str}"
    iv_robust = "hc1" if robust == "robust" else robust
    result = iv(formula=formula, data=df, robust=iv_robust, cluster=cluster)
    if alpha != 0.05:
        # sp.iv has no level argument; its intervals are at 95%.
        limits = result.conf_int(alpha=alpha)
        result.alpha = result.model_info["alpha"] = float(alpha)
        result.conf_int_lower = limits.iloc[:, 0].rename(None)
        result.conf_int_upper = limits.iloc[:, 1].rename(None)

    # Add LASSO-specific info
    result.model_info["model_type"] = "LASSO-IV (2SLS with selected instruments)"
    result.model_info["method"] = (
        f"Lasso instrument selection ({penalty}-chosen penalty) + 2SLS; for the "
        "BCCH (2012) plug-in-penalty estimator use sp.rlasso_iv"
    )
    result.model_info["n_candidate_instruments"] = len(z)
    result.model_info["n_selected_instruments"] = len(selected_z)
    result.model_info["selected_instruments"] = selected_z
    result.model_info["selection_criterion"] = penalty

    try:
        from ..output._lineage import attach_provenance as _attach_prov

        _attach_prov(
            result,
            function="sp.iv.lasso_iv",
            params={
                "y": y,
                "x_endog": list(x_endog),
                "x_exog": list(x_exog) if x_exog else None,
                "z_candidates": list(z),
                "selected_instruments": list(selected_z),
                "penalty": penalty,
                "robust": robust,
                "cluster": cluster,
                "alpha": alpha,
            },
            data=data,
            overwrite=False,
        )
    except Exception:  # pragma: no cover
        pass
    return result
