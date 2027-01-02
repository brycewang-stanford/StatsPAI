"""
Quantile Regression.

Estimates conditional quantiles of the outcome distribution, allowing
analysis of heterogeneous effects across the distribution (not just
the mean). More robust to outliers than OLS.

References
----------
Koenker, R. and Bassett, G. (1978).
"Regression Quantiles."
*Econometrica*, 46(1), 33-50. [@koenker1978regression]

Koenker, R. (2005).
*Quantile Regression*. Cambridge University Press.

Chernozhukov, V. and Hansen, C. (2005).
"An IV Model of Quantile Treatment Effects."
*Econometrica*, 73(1), 245-261. [@chernozhukov2005model]
"""

import warnings
from typing import Any, List, Optional, Tuple

import numpy as np
import pandas as pd

from .._aliases import accepts_formula_first
from .._deferred import linprog, stats
from .._frame_input import accepts_frames
from .._input_validation import (
    MissingPolicy,
    check_columns,
    checks_input,
    missing_named_columns,
)
from ..core._call_record import records_call
from ..core._fitted_series import StoredFitMixin
from ..core._linalg import lstsq as _lstsq
from ..core._linalg import matrix_rank as _matrix_rank
from ..core._linalg import pinv as _pinv
from ..core._reframe import reframe
from ..core._term_names import INTERCEPT, aliased, aliased_frame, attach_term_aliases
from ..core.results import CausalResult, EconometricResults
from ..exceptions import ColumnNotFound, MethodIncompatibility
from ..output._lineage import records_provenance


def _as_float_array(value: object) -> np.ndarray:
    return np.asarray(value, dtype=float)


class QuantileRegressionResult(StoredFitMixin, CausalResult):
    """``sp.qreg`` result: a ``CausalResult`` whose coefficient accessors
    cover every regressor.

    ``fitted_values()`` is the fitted conditional quantile ``x'b`` and
    ``residuals()`` is ``y - x'b`` on the estimation sample;
    ``as_series=True`` labels them by the data rows used
    (:attr:`sample_index`).

    ``estimate`` / ``se`` / ``ci`` stay the first regressor's (the headline
    of the causal-result interface), but ``params``, ``std_errors``,
    ``tvalues``, ``pvalues``, ``vcov()`` and ``conf_int()`` report the whole
    coefficient table, as Stata's ``qreg`` and ``sp.regress`` do. Through
    1.32 they held the first regressor alone (top-5 replication list), so a
    regression table of a ``qreg`` fit showed one row.
    """

    def _coef_table(self) -> pd.DataFrame:
        return self.detail.set_index("variable")

    def _labelled(self, series: pd.Series) -> pd.Series:
        # ``params["const"]`` keeps answering until the label is retired
        return aliased(
            series,
            getattr(self, "_term_aliases", None),
            getattr(self, "_term_owner", None),
            getattr(self, "_term_renamed_in", None),
        )

    @property
    def params(self) -> pd.Series:
        return self._labelled(self._coef_table()["coefficient"].rename(None))

    @property
    def std_errors(self) -> pd.Series:
        return self._labelled(self._coef_table()["se"].rename(None))

    @property
    def tvalues(self) -> pd.Series:
        return self._labelled(self._coef_table()["t"].rename(None))

    @property
    def pvalues(self) -> pd.Series:
        return self._labelled(self._coef_table()["pvalue"].rename(None))

    def vcov(self) -> pd.DataFrame:
        names = list(self._coef_table().index)
        V = self.model_info.get("vcov")
        if isinstance(V, pd.DataFrame):
            out = V.loc[names, names]
        else:
            # vce='powell' stores SEs only; its sandwich is not kept.
            se = self.std_errors.to_numpy()
            out = pd.DataFrame(np.diag(se**2), index=names, columns=names)
        # ``vcov().loc["const", "const"]`` answers as long as ``params`` does
        return aliased_frame(
            out,
            getattr(self, "_term_aliases", None),
            getattr(self, "_term_owner", None),
            getattr(self, "_term_renamed_in", None),
        )

    def conf_int(self, alpha: Optional[float] = None) -> pd.DataFrame:
        a = self.alpha if alpha is None else alpha
        crit = stats.t.ppf(1 - a / 2, self.model_info["df_inference"])
        b, se = self.params, self.std_errors
        return pd.DataFrame({0: b - crit * se, 1: b + crit * se})

    @accepts_frames
    def predict(
        self,
        data: Optional[pd.DataFrame] = None,
        what: str = "mean",
        *,
        newdata: Optional[pd.DataFrame] = None,
    ) -> np.ndarray:
        """Fitted conditional quantile ``x'b`` (Stata ``predict, xb``).

        Parameters
        ----------
        data : pd.DataFrame, optional
            New data holding the variables of the model; the design
            (``C(g)``, ``I(x**2)``, interactions) is rebuilt from them.
            None gives the estimation sample's fitted values.
        what : {'mean', 'link'}, default 'mean'
            Both are the linear index ``x'b``: the quantile model has no
            link function. Accepted for symmetry with ``sp.regress``.
        newdata : pd.DataFrame, optional
            Alias of ``data`` (the R spelling); give one of the two.

        Returns
        -------
        np.ndarray
            One prediction per row of the new data.
        """
        if what not in ("mean", "link"):
            raise MethodIncompatibility(
                f"qreg predict(): what={what!r} is not available; use 'mean' "
                "or 'link' (both the fitted quantile x'b).",
                recovery_hint="A quantile fit has no prediction interval here.",
                diagnostics={"what": repr(what)},
            )
        if newdata is not None:
            if data is not None:
                raise MethodIncompatibility(
                    "qreg predict(): pass the new data once, as data= or " "newdata=.",
                    recovery_hint="Drop one of data= / newdata=.",
                )
            data = newdata
        if data is None:
            fitted = self.fitted_values()
            if fitted is None:
                raise MethodIncompatibility(
                    "qreg predict(): this fit stores no fitted values.",
                    recovery_hint="Pass the estimation data as data=.",
                )
            return np.asarray(fitted, dtype=float)
        if not isinstance(data, pd.DataFrame):
            raise MethodIncompatibility(
                "qreg predict(): data must be a DataFrame holding the "
                f"variables of the model, got {type(data).__name__}.",
                recovery_hint="Pass a DataFrame with the model's variables.",
            )
        from ..postestimation._design import design_for

        params = self.params
        # the result itself: its call record reaches the fitted frame, so
        # factor codings memorised at fit time are reused on new rows
        X = np.asarray(design_for(self, data).build(data), dtype=float)
        return _as_float_array(X @ params.to_numpy(dtype=float))


@records_call("qreg")
@accepts_formula_first()
@checks_input("qreg", outcome=("formula", "y"))
@records_provenance("sp.qreg")
def qreg(
    data: pd.DataFrame,
    formula: Optional[str] = None,
    y: Optional[str] = None,
    x: Optional[List[str]] = None,
    quantile: float = 0.5,
    alpha: float = 0.05,
    vce: Optional[str] = None,
    cluster: Optional[str] = None,
    kernel_scale: str = "mad",
    weights: Optional[object] = None,
    *,
    missing: MissingPolicy = "drop",
) -> CausalResult:
    """
    Quantile regression at a single quantile.

    Equivalent to Stata's ``qreg y x, quantile(0.5)``.

    Parameters
    ----------
    data : pd.DataFrame
    formula : str, optional
        Formula like ``"y ~ x1 + x2"`` (patsy-style).
        ``- 1`` or ``0 +`` fits the model without a constant.
    y : str, optional
        Outcome variable (alternative to formula).
    x : list of str, optional
        Regressors (alternative to formula).
    quantile : float, default 0.5
        Quantile to estimate (0 < q < 1). 0.5 = median.
    alpha : float, default 0.05
        Also sets the Hall-Sheather bandwidth's ``z_{1-alpha/2}``, as
        Stata's ``level()`` does.
    vce : {None, 'iid', 'robust', 'nid', 'kernel', 'ker', 'cluster', 'powell', \
'statsmodels'}, optional
        Standard errors (all use the Hall-Sheather bandwidth ``h``; the
        sparsity kinds also the quantile fits at ``tau +/- h``):

        * ``None`` / ``'iid'`` -- Stata's default ``qreg`` (``vce(iid)``,
          fitted sparsity): ``tau (1-tau) s^2 (X'X)^{-1}`` with ``s`` the
          difference quotient of the mean fitted quantiles.
        * ``'robust'`` -- Stata ``vce(robust)``: the Hendricks-Koenker
          sandwich ``tau (1-tau) H X'X H``, ``H = (sum f_i x_i x_i')^{-1}``
          with ``f_i = 2h / x_i'(b(tau+h) - b(tau-h))``.
        * ``'nid'`` -- R ``quantreg::summary.rq(se="nid")``: the same
          sandwich with quantreg's conventions (``alpha = 0.05`` in the
          bandwidth, ``h`` halved until ``tau +/- h`` is inside (0, 1),
          ``sqrt(eps)`` subtracted from the fitted differences). The
          subtraction is capped at 1e-6 standard deviations of the
          residuals, so that the SE of an outcome in very small units is the
          SE in ordinary units, rescaled; quantreg has no such cap.
        * ``'powell'`` -- the Silverman-bandwidth Gaussian-kernel iid
          sandwich this function used before 1.32 (matches neither
          reference; kept to reproduce old numbers). Until 1.61 the
          estimated density had a floor of 1e-6, which understated
          the SE of an outcome with a standard deviation above about
          4e5.
        * ``'kernel'`` -- the heteroskedasticity-robust Powell (1984)
          kernel sandwich of Stata ``qreg2`` (its default): uniform kernel
          on the residuals, bandwidth ``kappa [Phi^-1(tau + h) -
          Phi^-1(tau - h)]`` with Hall-Sheather ``h``.
        * ``'cluster'`` (or ``'cluster <var>'``, ``'cluster(<var>)'``) --
          the cluster-robust covariance of Parente and Santos Silva
          (2016) [@parente2016quantile], as Stata ``qreg2, cluster()``
          computes it; the same kernel ``A`` with the scores
          ``tau - 1(u <= 0)`` summed within clusters. Official ``qreg``
          has no cluster option; ``qreg2`` is the authors' own
          implementation and the reference (full covariance matrix within
          1e-13 at four quantiles).

        * ``'ker'`` -- R ``quantreg::summary.rq(se="ker")``: Powell's
          sandwich with a Gaussian kernel, ``H = (sum f_i x_i x_i')^{-1}``,
          ``f_i = phi(u_i / c) / c`` and ``c = [Phi^-1(tau + h) -
          Phi^-1(tau - h)] min(sd(u), IQR(u) / 1.34)``.

        * ``'statsmodels'`` -- the default of statsmodels
          ``QuantReg(y, X).fit(q)`` (``vcov='robust'``, ``kernel='epa'``,
          ``bandwidth='hsheather'``): ``(X'X)^{-1} X'DX (X'X)^{-1}`` with
          ``D_i = (tau / f)^2`` for a positive residual and ``((1 - tau) /
          f)^2`` otherwise, ``f = sum K(u_i / c) / (n c)`` the
          Epanechnikov (support ``|u| <= 1``) density of the residuals at
          zero and ``c = min(sd(y), IQR(u) / 1.34) [Phi^-1(tau + h) -
          Phi^-1(tau - h)]`` (population sd of the *outcome*, linear-
          interpolation quartiles of the residuals, ``h`` at the 95%
          level), all as statsmodels computes them. Not available with
          ``weights`` (statsmodels has none). At the same coefficients
          the covariance is statsmodels' to 1e-12. statsmodels solves by
          iteratively reweighted least squares, which stops near the
          exact solution returned here (coefficients within ~1e-5 at its
          default ``p_tol``), and leaves the ``k`` observations the exact
          solution interpolates with tiny residuals of arbitrary sign;
          here they are exactly zero and count as negative, as
          statsmodels counts an exact zero. Where its iterations stop
          with some of them positive, statsmodels weights those
          observations by ``(tau / f)^2`` instead, and its SEs move by
          several percent (9% at ``tau = 0.9`` on a 400-row sample).

          .. versionadded:: 1.48

        Every choice reports t(N - k) p-values and intervals, as Stata
        ``qreg`` / ``qreg2`` and R ``quantreg::summary.rq`` do (normal
        before 1.32). Each may also be written in Stata's wrapper,
        ``vce='vce(robust)'`` or ``vce='vce(cluster f)'``.
    cluster : str, optional
        Cluster column; implies ``vce='cluster'``. Rows with a missing
        cluster id are dropped, as ``qreg2`` does.
    kernel_scale : {'mad', 'silverman'}, default 'mad'
        The ``kappa`` of the ``'kernel'`` / ``'cluster'`` bandwidth: the
        median absolute deviation of the residuals (``qreg2`` default) or
        Silverman's ``min(sd, IQR/1.34)`` (``qreg2, silverman``).

    weights : str or array-like, optional
        Sampling weights: the fit minimises ``sum w_i rho_tau(y_i -
        x_i'b)``. The covariance follows ``quantreg``: every formula above
        is applied to the rescaled data ``(w_i y_i, w_i x_i)``, which for
        the sandwich kinds is the weighted bread ``sum w_i f_i x_i x_i'``
        around the meat ``sum w_i^2 x_i x_i'``. With weights and no
        ``vce``, the default is ``'robust'`` rather than ``'iid'``: an iid
        sparsity has no meaning for a weighted sample (Stata ``qreg``
        switches to ``vce(robust)`` under ``pweight`` for the same reason).
        Weights must be positive; rows with a missing weight are dropped.
    missing : {'drop', 'raise'} or dict, default 'drop'
        Rows with a missing value in a column the call uses (outcome,
        regressors, weights, cluster). ``'drop'`` deletes them listwise and
        reports the count; ``'raise'`` refuses the data with a
        ``DataInsufficient`` that names each column and its count.
        A dict sets the rule per role, e.g. ``{'response': 'raise',
        'predictors': 'drop'}``: ``'response'`` is the outcome,
        ``'predictors'`` every other column the call uses (weights and
        cluster included), and a role left out is ``'drop'``.

    Returns
    -------
    CausalResult
        Coefficients at the specified quantile.

    Examples
    --------
    >>> import statspai as sp
    >>> df = sp.cps_wage()
    >>> # Median (0.5) regression of log wage on education and experience
    >>> result = sp.qreg(df, y='log_wage', x=['education', 'experience'],
    ...                  quantile=0.5)
    >>> # 90th percentile
    >>> result = sp.qreg(df, y='log_wage', x=['education', 'experience'],
    ...                  quantile=0.9)
    >>> bool(0 < result.estimate < 1)
    True

    Notes
    -----
    Quantile regression minimizes:

    .. math::
        \\min_\\beta \\sum_i \\rho_\\tau(Y_i - X_i'\\beta)

    where ρ_τ(u) = u(τ - 1(u < 0)) is the check function.

    Standard errors default to Stata's ``qreg`` (``vce(iid)``, fitted
    sparsity, Hall-Sheather bandwidth); see ``vce``.

    See Koenker & Bassett (1978, *Econometrica*).
    """
    if isinstance(quantile, (list, tuple, np.ndarray)):
        raise MethodIncompatibility(
            "qreg fits one quantile; quantile= was given several.",
            recovery_hint=(
                "sp.sqreg(data, y, x, quantiles=[...]) fits them together, "
                "or call sp.qreg once per quantile."
            ),
        )
    if not (0 < quantile < 1):
        raise MethodIncompatibility(f"quantile must be in (0, 1), got {quantile}")

    # Parse inputs
    if formula is not None:
        from ..core.utils import label_columns

        y_name, x_names = _parse_formula(formula)

        # transformed / interaction terms, or a text / category regressor
        # (patsy expands it into indicators; it used to be cast to float)
        if any(name not in data for name in [y_name] + x_names) or label_columns(
            data, x_names
        ):
            # transformed, categorical or interaction terms: built as columns
            from ..core.utils import formula_to_columns

            data, y_name, x_names = formula_to_columns(formula, data)
    elif y is not None and x is not None:
        y_name, x_names = y, x
        from ..core.utils import refuse_label_columns

        refuse_label_columns(data, list(x_names), function="qreg")
    else:
        raise MethodIncompatibility("Provide either formula or (y, x)")

    kind, cluster = _parse_qreg_vce(vce, cluster)
    if weights is not None and vce is None and cluster is None:
        kind = "robust"
    if kernel_scale not in ("mad", "silverman"):
        raise MethodIncompatibility(
            f"qreg: kernel_scale must be 'mad' or 'silverman'; got "
            f"{kernel_scale!r}.",
            diagnostics={"kernel_scale": kernel_scale},
        )
    cols = [y_name] + x_names + ([cluster] if cluster is not None else [])
    named = missing_named_columns(
        {"y": y_name, "x": list(x_names), "cluster": cluster}, data.columns
    )
    if named:
        raise ColumnNotFound.from_missing(
            named,
            list(data.columns),
            context="qreg",
            extra_diagnostics={"missing": list(named.values())},
        )
    df = data[list(dict.fromkeys(cols))]
    w_obs: Optional[np.ndarray] = None
    if weights is not None:
        if isinstance(weights, str):
            check_columns(
                data,
                {"weights": weights},
                function="qreg",
                extra_diagnostics={"weights": weights},
            )
            w_all = data[weights].to_numpy(dtype=float)
        else:
            w_all = np.asarray(weights, dtype=float).ravel()
            if w_all.shape[0] != len(data):
                raise MethodIncompatibility(
                    f"qreg: weights has {w_all.shape[0]} entries for "
                    f"{len(data)} rows.",
                )
        df = df.assign(**{"__qreg_w__": w_all})
    df = df.dropna()
    if len(df) == 0:
        raise MethodIncompatibility(
            "qreg: no complete rows after dropping missing values.",
            diagnostics={"columns": cols},
        )
    from ..core._collinear import drop_collinear_names
    from ..core.utils import formula_has_constant

    has_const = formula_has_constant(formula, x_names, "qreg")
    lead = [INTERCEPT] if has_const else []
    x_names, collinear_omitted = drop_collinear_names(
        df, x_names, "qreg", constant=has_const
    )
    Y = df[y_name].values.astype(float)
    X = np.column_stack(
        [np.ones(len(df)) for _ in lead] + [df[v].values.astype(float) for v in x_names]
    )
    # the unweighted design, for the stored fitted values / residuals
    Y_raw, X_raw = Y, X
    if weights is not None:
        w_obs = df["__qreg_w__"].to_numpy(dtype=float)
        if not np.all(np.isfinite(w_obs)) or np.any(w_obs <= 0):
            raise MethodIncompatibility(
                "qreg: weights must be finite and strictly positive.",
                recovery_hint="Drop the rows with a zero or negative weight.",
            )
        # quantreg's rq.wfit: the weighted check loss is the unweighted
        # one on (w y, w x), and summary.rq works on the same rescaling
        Y = Y * w_obs
        X = X * w_obs[:, None]
    n, k = X.shape
    var_names = lead + x_names
    # Regressors close to collinear (the powers of a year) are fitted as
    # uncorrelated ones: the variances below invert a cross-product.
    frame = reframe(X_raw, "find", rotate=True)
    X_user = X
    if frame.turn is not None:
        X = frame.Z if w_obs is None else frame.Z * w_obs[:, None]

    # Solve quantile regression via linear programming
    beta = _qreg_fit(Y, X, quantile)
    resid = Y - X @ beta

    n_clusters = None
    if kind == "powell":
        vcov, bandwidth = _powell_vcov(Y, X, beta, resid, quantile), None
    elif kind == "ker":
        vcov, bandwidth = _quantreg_ker_vcov(X, resid, quantile)
    elif kind == "statsmodels":
        if w_obs is not None:
            raise MethodIncompatibility(
                "qreg: vce='statsmodels' has no weighted version "
                "(statsmodels QuantReg takes no weights).",
                recovery_hint="Use vce='robust' or vce='nid' with weights.",
            )
        # the k residuals the basic solution interpolates come back from
        # the solver as ~1e-13 of either sign: they are zero, which
        # statsmodels' rule counts with the negative residuals
        exact = np.abs(resid) <= 1e-9 * max(float(np.max(np.abs(Y))), 1e-300)
        vcov, bandwidth = _statsmodels_vcov(Y, X, np.where(exact, 0.0, resid), quantile)
    elif kind in ("kernel", "cluster"):
        groups = pd.factorize(df[cluster])[0] if kind == "cluster" else np.arange(n)
        n_clusters = int(groups.max()) + 1
        if kind == "cluster" and n_clusters < 2:
            raise MethodIncompatibility(
                "qreg: cluster-robust SEs need at least two clusters.",
                diagnostics={"cluster": cluster, "n_clusters": n_clusters},
            )
        vcov, bandwidth = _pss_vcov(X, resid, quantile, groups, kernel_scale)
    else:
        vcov, bandwidth = _qreg_vcov(
            Y,
            X,
            resid,
            quantile,
            kind,
            alpha=alpha,
        )
    unique = _solution_is_unique(Y, X, beta, quantile)
    if frame.turn is not None:
        beta, vcov, X = frame.coef(beta), frame.vcov(vcov), X_user
    se = _as_float_array(np.sqrt(np.maximum(np.diag(vcov), 0.0)))

    # Many tied outcomes at the quantile make the estimated sparsity zero and
    # with it every standard error. That is a variance that could not be
    # estimated, not an exact coefficient: report it as missing, as Stata does.
    scale_x = np.sqrt(np.mean(np.asarray(X, dtype=float) ** 2, axis=0))
    degenerate = se * scale_x <= 1e-10 * max(float(np.max(np.abs(Y))), 1e-300)
    if degenerate.all():
        warnings.warn(
            f"qreg: the density of the outcome at its {quantile:g} quantile "
            "cannot be estimated (most residuals are zero: the outcome has "
            "many tied values there), so no standard errors are reported.",
            UserWarning,
            stacklevel=2,
        )
        se = np.full_like(se, np.nan)

    # Stata qreg / qreg2 and R quantreg::summary.rq all refer the statistic
    # to t(N - k); before 1.32 this used the normal distribution.
    t_stats = beta / se
    pvals = 2 * stats.t.sf(np.abs(t_stats), n - k)
    t_crit = stats.t.ppf(1 - alpha / 2, n - k)

    detail = pd.DataFrame(
        {
            "variable": var_names,
            "coefficient": beta,
            "se": se,
            "t": t_stats,
            "z": t_stats,  # pre-1.32 column name, kept for compatibility
            "pvalue": pvals,
        }
    )

    # Main estimate: first regressor (after constant); the constant itself
    # in a model without regressors (``y ~ 1``, the unconditional quantile)
    main = len(lead) if x_names else 0
    main_coef = float(beta[main])
    main_se = float(se[main])
    main_p = float(pvals[main])
    ci = (main_coef - t_crit * main_se, main_coef + t_crit * main_se)

    if unique is False:
        warnings.warn(
            "qreg: alternate solutions exist. The check loss is flat between "
            "this estimate and another one (a quantile that falls between "
            "two order statistics, typically with only dummy regressors); "
            "the coefficients reported are one vertex of the solution set, "
            "and Stata or R may report another with the same objective.",
            UserWarning,
            stacklevel=2,
        )
    model_info = {
        "omitted": collinear_omitted,
        "unique_solution": unique,
        "quantile": quantile,
        "pseudo_r2": _pseudo_r2(Y, resid, quantile, w_obs),
        "weighted": w_obs is not None,
        "n_obs": n,
        "vce": kind,
        "bandwidth": bandwidth,
        "df_inference": n - k,
    }
    if kind != "powell":
        model_info["vcov"] = pd.DataFrame(vcov, index=var_names, columns=var_names)
    if kind in ("kernel", "cluster"):
        model_info.update(
            {
                "kernel_scale": kernel_scale,
                "reference": (
                    "Stata qreg2" + (f", cluster({cluster})" if cluster else "")
                ),
            }
        )
        if kind == "cluster":
            model_info.update({"cluster": cluster, "n_clusters": n_clusters})
    if isinstance(formula, str):
        model_info["formula"] = formula

    out = QuantileRegressionResult(
        method=f"Quantile Regression (tau={quantile})",
        estimand=f"Q({quantile}) {x_names[0] if x_names else INTERCEPT}",
        estimate=main_coef,
        se=main_se,
        pvalue=main_p,
        ci=ci,
        alpha=alpha,
        n_obs=n,
        detail=detail,
        model_info=model_info,
        _citation_key="qreg",
    )
    # fitted conditional quantile x'b and y - x'b, on the rows used
    fitted = X_raw @ beta
    out._store_fit(fitted, Y_raw - fitted, df.index, "qreg")
    return attach_term_aliases(out, {"const": INTERCEPT}, "sp.qreg")


@records_call("sqreg")
def sqreg(
    data: pd.DataFrame,
    y: str,
    x: List[str],
    quantiles: Optional[List[float]] = None,
    alpha: float = 0.05,
    reps: Optional[int] = None,
    seed: Optional[int] = None,
    cluster: Optional[str] = None,
    vce: Optional[str] = None,
) -> "pd.DataFrame | EconometricResults":
    """
    Simultaneous quantile regression at multiple quantiles.

    Equivalent to Stata's ``sqreg y x, quantiles(10 25 50 75 90)``. With
    ``reps`` the covariance is Stata's: one bootstrap across all quantiles
    jointly, so coefficients can be compared across quantiles
    (``sp.test(r, "q25:x = q75:x")``, Stata ``test [q25]x = [q75]x``).

    Parameters
    ----------
    data : pd.DataFrame
    y : str
    x : list of str
    quantiles : list of float, optional
        Default: [0.1, 0.25, 0.5, 0.75, 0.9].
    alpha : float, default 0.05
    reps : int, optional
        Bootstrap replications for the joint covariance (Stata ``sqreg``
        always bootstraps, ``reps(20)`` by default). Without ``reps`` each
        quantile keeps its own analytic ``qreg`` SE and the return value is
        the table below.
    seed : int, optional
        Bootstrap seed.
    cluster : str, optional
        With ``reps``, resample clusters instead of observations; without,
        the analytic clustered SE of :func:`qreg`.
    vce : str, optional
        Analytic SE of each quantile, as in :func:`qreg`; not with ``reps``.
        Default: Stata ``qreg``'s. ``'nid'`` gives the SEs of R
        ``quantreg::summary.rq(se = "nid")``.

    Returns
    -------
    pd.DataFrame or EconometricResults
        Without ``reps``: rows are variables, columns the coefficient and SE
        at each quantile. With ``reps``: an ``EconometricResults`` whose
        coefficients are named ``q<100 tau>:<variable>`` (``q25:x``; the
        constant is ``q25:Intercept``, ``q25:_cons`` before 1.48), with the
        bootstrap covariance across quantiles in ``vcov()``.

    Examples
    --------
    >>> import statspai as sp
    >>> df = sp.cps_wage()
    >>> table = sp.sqreg(df, y='log_wage', x=['education', 'experience'])
    >>> bool('Q(0.5)' in table.columns)
    True
    """
    if quantiles is None:
        quantiles = [0.1, 0.25, 0.5, 0.75, 0.9]

    if reps is not None:
        if vce is not None:
            raise MethodIncompatibility(
                f"sqreg: vce={vce!r} asks for an analytic covariance and reps= "
                "for the bootstrap.",
                recovery_hint="Pass one of the two.",
            )
        return _sqreg_bootstrap(
            data, y, list(x), list(quantiles), alpha, int(reps), seed, cluster
        )

    results = {}
    for q in quantiles:
        r = qreg(data, y=y, x=x, quantile=q, alpha=alpha, vce=vce, cluster=cluster)
        detail = r.detail
        if not isinstance(detail, pd.DataFrame):
            raise MethodIncompatibility("qreg detail table is unavailable")
        for _, row in detail.iterrows():
            var = row["variable"]
            if var not in results:
                results[var] = {"variable": var}
            # Reported at full precision. These used to be rounded to four
            # decimals, which is not a display choice -- it is the value the
            # caller gets back. On this fixture that capped agreement with
            # quantreg::rq at 1.2e-04 on x2 and 7.8e-03 on x3, because a
            # coefficient near zero loses every significant digit to a fixed
            # number of decimal places. Rounding for display belongs in
            # `.summary()` / `.to_latex()`, which already do it.
            results[var][f"Q({q})"] = float(row["coefficient"])
            results[var][f"SE({q})"] = float(row["se"])

    return pd.DataFrame(list(results.values()))


# ======================================================================
# Internal
# ======================================================================


def _solution_is_unique(
    Y: np.ndarray, X: np.ndarray, beta: np.ndarray, tau: float
) -> Optional[bool]:
    """Whether the quantile-regression solution ``beta`` is the only one.

    A solution interpolates ``k`` observations ``h``. Moving along the edge
    that lets observation ``j`` of ``h`` leave changes the check loss at
    the rate ``1 - tau - xi_j`` in one direction and ``tau + xi_j`` in the
    other, with ``xi = X_h^{-T} sum_{i not in h} (tau - 1[r_i < 0]) x_i``.
    Both are positive for every ``j`` at a unique minimum; one that is zero
    is an edge of minimisers ("alternate solutions exist" in Stata).

    Returns ``None`` when the solution is not a clean vertex (more or fewer
    than ``k`` zero residuals), where this test does not decide.
    """
    n, k = X.shape
    resid = Y - X @ beta
    scale = max(float(np.max(np.abs(Y))), 1e-300)
    zero = np.abs(resid) <= 1e-9 * scale
    if int(zero.sum()) != k:
        return None
    Xh = X[zero]
    if _matrix_rank(Xh) < k:
        return None
    psi = tau - (resid[~zero] < 0)
    xi = np.linalg.solve(Xh.T, X[~zero].T @ psi)
    slack = np.minimum(1.0 - tau - xi, tau + xi)
    tol = 1e-8 * max(1.0, float(np.max(np.abs(xi))))
    if np.any(slack < -1e-6):  # not a minimum to working precision
        return None
    return bool(np.all(slack > tol))


def _qreg_fit(Y: np.ndarray, X: np.ndarray, tau: float) -> np.ndarray:
    """Solve quantile regression by linear programming.

    The dual LP [@koenker2005quantile] -- ``max y'a`` subject to
    ``X'a = (1 - tau) X'1``, ``0 <= a <= 1`` -- has ``k`` equality rows
    instead of ``n``; HiGHS' interior point with crossover returns its
    vertex, and ``b(tau)`` is the vector of equality multipliers. It is the
    same solution as the primal LP (to 1e-15, ties included) and 5-8x
    faster (n = 20,000, k = 11: 0.5 s vs 3.8 s), which matters because every
    ``qreg`` SE refits at ``tau +/- h``. The primal LP is the fallback.
    """
    n, k = X.shape
    if n >= _FN_MIN_N:
        beta_fn = _qreg_frisch_newton(Y, X, tau)
        if beta_fn is not None:
            return beta_fn
    try:
        dual = linprog(
            -Y,
            A_eq=X.T,
            b_eq=(1.0 - tau) * X.sum(axis=0),
            bounds=(0.0, 1.0),
            method="highs-ipm",
        )
        if dual.success and dual.eqlin is not None:
            beta = -np.asarray(dual.eqlin.marginals, dtype=float)
            if np.all(np.isfinite(beta)):
                return _as_float_array(beta)
    except Exception:  # pragma: no cover - solver-dependent; primal below
        pass

    # Reformulate as LP:
    # min tau * 1'u + (1-tau) * 1'v
    # s.t. X β + u - v = Y, u >= 0, v >= 0
    # where u = max(residual, 0) and v = max(-residual, 0)

    c = np.concatenate([np.zeros(k), tau * np.ones(n), (1 - tau) * np.ones(n)])

    # Equality: X β + I u - I v = Y. Stored sparse: the two identity blocks
    # are 2n nonzeros, not 2n^2 dense entries (n = 5,000 would otherwise
    # allocate 400 MB per solve). The LP is unchanged.
    from scipy import sparse

    eye = sparse.identity(n, format="csc")
    A_eq = sparse.hstack([sparse.csc_matrix(X), eye, -eye], format="csc")
    b_eq = Y

    # Bounds: β unbounded, u >= 0, v >= 0
    bounds = [(None, None)] * k + [(0, None)] * (2 * n)

    try:
        # HiGHS interior point with its default crossover returns the same
        # basic (vertex) solution as dual simplex, ~45x faster at
        # n = 100,000 (3 s vs 143 s). The old maxiter=5000 cap made the
        # simplex fail from n ~ 20,000 and dropped every fit to IRLS.
        result = linprog(
            c,
            A_eq=A_eq,
            b_eq=b_eq,
            bounds=bounds,
            method="highs-ipm",
        )
        if result.success:
            return _as_float_array(result.x[:k])
        _lp_note = f"linprog did not converge (status={result.status})"
    except Exception as exc:  # pragma: no cover - solver-dependent
        _lp_note = f"linprog raised {type(exc).__name__}: {exc}"

    # Fallback: iteratively reweighted least squares. The IRLS solution is
    # an approximation to the exact LP quantile fit, so switching solvers
    # must be loud (§7), not silent.
    warnings.warn(
        f"quantile regression LP solver failed ({_lp_note}); falling back "
        "to iteratively reweighted least squares. Coefficients may differ "
        "slightly from the exact linear-programming solution.",
        RuntimeWarning,
        stacklevel=2,
    )
    return _qreg_irls(Y, X, tau)


# Below this many rows HiGHS answers in milliseconds and the interior
# point has nothing to add.
_FN_MIN_N = 5000


def _qreg_frisch_newton(
    Y: np.ndarray, X: np.ndarray, tau: float, max_iter: int = 80
) -> Optional[np.ndarray]:
    """Quantile regression by an interior point, finished at the vertex.

    The same dual LP as :func:`_qreg_fit`, solved by the primal-dual
    log-barrier method with Mehrotra's predictor-corrector
    [@portnoy1997gaussian]: every iteration is one weighted cross-product
    ``X' diag(q) X``, so the cost is linear in ``n`` (HiGHS grows like
    ``n^1.6`` here: 10 s per fit at n = 200,000).

    An interior point stops near the solution, not on it. The exact
    solution interpolates ``k`` observations, so the ``k`` rows the iterate
    all but fits are solved for exactly, and the result is returned only
    if it passes the subgradient condition strictly -- which proves it is
    the unique minimiser, the vertex HiGHS returns. Otherwise (ties in the
    data, a flat objective, a rank-deficient basis) ``None`` sends the
    caller to HiGHS.
    """
    n, k = X.shape
    if not 0.0 < tau < 1.0 or n <= k:
        return None
    try:
        beta0 = _lstsq(X, Y, rcond=None)[0]
    except np.linalg.LinAlgError:
        return None
    r = Y - X @ beta0
    scale = float(np.abs(r).mean())
    if not np.isfinite(scale) or scale <= 0.0:
        return None
    # dual variables: a in (0, 1) with slack s = 1 - a; r = w - z
    x = np.full(n, 1.0 - tau)
    s = np.full(n, tau)
    floor = 1e-3 * scale
    w = np.maximum(r, 0.0) + floor
    z = np.maximum(-r, 0.0) + floor
    yd = -beta0
    b = (1.0 - tau) * X.sum(axis=0)
    c = -Y

    def _step(v: np.ndarray, dv: np.ndarray) -> float:
        neg = dv < 0
        if not neg.any():
            return 1.0
        return float(min(1.0, 0.99995 * np.min(-v[neg] / dv[neg])))

    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        for _ in range(max_iter):
            gap = float(x @ z + s @ w)
            if gap <= 1e-13 * n * scale:
                break
            mu = gap / (2 * n)
            rp = b - X.T @ x
            rd = c - X @ yd - z + w
            q = 1.0 / (z / x + w / s)
            XtQ = X.T * q
            M = XtQ @ X
            try:
                chol = np.linalg.cholesky(M)
            except np.linalg.LinAlgError:
                return None

            def _solve(xi1: np.ndarray, xi2: np.ndarray) -> Tuple[Any, ...]:
                t = xi1 / x - xi2 / s - rd
                rhs = rp - XtQ @ t
                dy = np.linalg.solve(chol.T, np.linalg.solve(chol, rhs))
                dx = q * (X @ dy + t)
                dz = (xi1 - z * dx) / x
                dw = (xi2 + w * dx) / s
                return dy, dx, dz, dw

            dy, dx, dz, dw = _solve(-x * z, -s * w)
            ap = min(_step(x, dx), _step(s, -dx))
            ad = min(_step(z, dz), _step(w, dw))
            mu_aff = float(
                (x + ap * dx) @ (z + ad * dz) + (s - ap * dx) @ (w + ad * dw)
            ) / (2 * n)
            sigma = (mu_aff / mu) ** 3
            dy, dx, dz, dw = _solve(
                sigma * mu - x * z - dx * dz, sigma * mu - s * w + dx * dw
            )
            ap = min(_step(x, dx), _step(s, -dx))
            ad = min(_step(z, dz), _step(w, dw))
            x = x + ap * dx
            s = s - ap * dx
            yd = yd + ad * dy
            z = z + ad * dz
            w = w + ad * dw
            if not (np.all(np.isfinite(yd)) and np.all(x > 0) and np.all(s > 0)):
                return None

    # the k rows the iterate interpolates, then the exact vertex
    res = np.abs(Y - X @ (-yd))
    h = np.argpartition(res, k - 1)[:k]
    Xh = X[h]
    try:
        beta = np.linalg.solve(Xh, Y[h])
    except np.linalg.LinAlgError:
        return None
    if not np.all(np.isfinite(beta)):
        return None
    r = Y - X @ beta
    out = np.ones(n, dtype=bool)
    out[h] = False
    # every other residual must have a definite sign ...
    if np.min(np.abs(r[out])) <= 1e-9 * scale:
        return None
    # ... and the subgradient must lie strictly inside its box
    psi = tau - (r[out] < 0)
    try:
        g = np.linalg.solve(Xh.T, X[out].T @ psi)
    except np.linalg.LinAlgError:
        return None
    margin = 1e-9
    if not (np.all(g > -tau + margin) and np.all(g < 1.0 - tau - margin)):
        return None
    return _as_float_array(beta)


def _qreg_irls(
    Y: np.ndarray,
    X: np.ndarray,
    tau: float,
    max_iter: int = 50,
) -> np.ndarray:
    """IRLS fallback for quantile regression."""
    n, k = X.shape
    beta = _lstsq(X, Y, rcond=None)[0]
    # the offset and the stopping rule are relative to the size of a residual
    size = float(np.abs(Y - X @ beta).mean())
    if not size > 0:
        return _as_float_array(beta)

    for _ in range(max_iter):
        resid = Y - X @ beta
        w = np.where(resid >= 0, tau, 1 - tau)
        w = w / (np.abs(resid) / size + 1e-6)
        Xw = X * w[:, None]
        try:
            beta_new = np.linalg.solve(Xw.T @ X, Xw.T @ Y)
        except np.linalg.LinAlgError:
            break
        if np.max(np.abs(X @ (beta_new - beta))) < 1e-8 * size:
            beta = beta_new
            break
        beta = beta_new

    return _as_float_array(beta)


_QREG_KINDS = (
    "iid",
    "robust",
    "nid",
    "powell",
    "kernel",
    "ker",
    "cluster",
    "statsmodels",
)


def _parse_qreg_vce(
    vce: Optional[str], cluster: Optional[str]
) -> Tuple[str, Optional[str]]:
    """Resolve ``vce`` / ``cluster`` into ``(kind, cluster column)``."""
    import re

    from ..core._vcov_spec import _VCE_WRAPPER

    raw = "" if vce is None else str(vce).strip()
    # Stata's own spelling ``vce(cluster f)`` / ``vce(robust)`` is the bare
    # one inside a wrapper, as the shared vce parser reads it.
    wrapped = _VCE_WRAPPER.match(raw)
    if wrapped is not None:
        raw = wrapped.group("body").strip()
    m = re.fullmatch(r"(?i)cluster\s*(?:\(\s*([^()\s]+)\s*\)|\s+(\S+))?", raw)
    if m:
        named = m.group(1) or m.group(2)
        if named is not None and cluster is not None and named != cluster:
            raise MethodIncompatibility(
                f"qreg: vce={vce!r} and cluster={cluster!r} name different "
                "cluster variables.",
                diagnostics={"vce": vce, "cluster": cluster},
            )
        cluster = named or cluster
        kind = "cluster"
    else:
        kind = raw.lower() or ("cluster" if cluster is not None else "iid")
    if kind not in _QREG_KINDS:
        raise MethodIncompatibility(
            f"qreg: vce must be one of {', '.join(map(repr, _QREG_KINDS))} "
            f"(or 'cluster <var>'); got {vce!r}.",
            diagnostics={"vce": vce},
        )
    if kind == "cluster" and cluster is None:
        raise MethodIncompatibility(
            "qreg: vce='cluster' needs a cluster column.",
            recovery_hint="Pass cluster='<column>' or vce='cluster <column>'.",
            diagnostics={"vce": vce},
        )
    if kind != "cluster" and cluster is not None:
        raise MethodIncompatibility(
            f"qreg: cluster={cluster!r} conflicts with vce={vce!r}.",
            recovery_hint="Drop vce= (cluster= implies vce='cluster').",
            diagnostics={"vce": vce, "cluster": cluster},
        )
    return kind, cluster


def _stata_percentile(x: np.ndarray, p: float) -> float:
    """``summarize, detail`` percentile: mean of the two straddling order
    statistics when ``n p / 100`` is an integer, else the next one up."""
    s = np.sort(x)
    pos = len(s) * p / 100.0
    whole = round(pos)
    if abs(pos - whole) < 1e-9:
        return float((s[int(whole) - 1] + s[int(whole)]) / 2)
    return float(s[int(np.floor(pos))])


def _pss_vcov(
    X: np.ndarray,
    resid: np.ndarray,
    tau: float,
    groups: np.ndarray,
    scale: str,
    epsilon: float = 1e-7,
) -> Tuple[np.ndarray, float]:
    """Powell kernel sandwich, cluster-robust when ``groups`` repeat.

    ``V = D^{-1} A D^{-1}`` with ``D = sum 1(|u_i| < c) x_i x_i' / (2c)``
    and ``A = sum_g s_g s_g'``, ``s_g = sum_{i in g} (tau - 1(u_i <= 0)) x_i``
    (Parente and Santos Silva 2016). Conventions follow their Stata
    ``qreg2``: residuals below ``epsilon`` times the median absolute
    residual are set to zero (a basic solution has k exact zeros that the
    solver returns as ~1e-13); ``c = kappa [Phi^-1(tau + h) -
    Phi^-1(tau - h)]``, ``h`` Hall-Sheather at the 95% level, ``kappa`` the
    MAD of the residuals about their median or Silverman's
    ``min(sd, IQR / 1.34)``. Returns ``(V, c)``.
    """
    n, k = X.shape
    u = np.asarray(resid, dtype=float)
    au = np.abs(u)
    u = np.where(au < _stata_percentile(au, 50) * epsilon, 0.0, u)
    h = _hall_sheather(n, tau, 0.05)
    if tau + h > 1 or tau - h < 0:
        raise MethodIncompatibility(
            f"qreg: the bandwidth h={h:.4g} puts tau +/- h outside (0, 1); "
            "too few observations for this quantile.",
            diagnostics={"tau": tau, "bandwidth": h, "n": n},
        )
    if scale == "silverman":
        kappa = min(
            float(np.std(u, ddof=1)),
            (_stata_percentile(u, 75) - _stata_percentile(u, 25)) / 1.34,
        )
    else:
        kappa = _stata_percentile(np.abs(u - _stata_percentile(u, 50)), 50)
    c = kappa * float(stats.norm.ppf(tau + h) - stats.norm.ppf(tau - h))
    inside = np.abs(u) < c
    if c <= 0 or inside.sum() < k:
        raise MethodIncompatibility(
            f"qreg: the kernel bandwidth c={c:.4g} keeps {int(inside.sum())} "
            f"residuals, fewer than the {k} parameters; the density cannot "
            "be estimated.",
            diagnostics={"bandwidth": c, "inside": int(inside.sum())},
        )
    D = (X * (inside / (2 * c))[:, None]).T @ X
    scores = X * (tau - (u <= 0))[:, None]
    sg = np.zeros((int(groups.max()) + 1, k))
    np.add.at(sg, groups, scores)
    D_inv = np.linalg.inv(D)
    V = D_inv @ (sg.T @ sg) @ D_inv
    return (V + V.T) / 2, c


def _quantreg_ker_vcov(
    X: np.ndarray, resid: np.ndarray, tau: float
) -> Tuple[np.ndarray, float]:
    """Powell's kernel sandwich as ``quantreg::summary.rq(se="ker")``.

    Gaussian kernel; bandwidth ``c = [Phi^-1(tau + h) - Phi^-1(tau - h)]
    min(sd(u), IQR(u) / 1.34)`` with Hall-Sheather ``h`` at the 95% level
    and R's default (type 7) quartiles. Returns ``(V, c)``.
    """
    n = X.shape[0]
    h = _hall_sheather(n, tau, 0.05)
    if tau + h > 1 or tau - h < 0:
        raise MethodIncompatibility(
            f"qreg: the bandwidth h={h:.4g} puts tau +/- h outside (0, 1); "
            "too few observations for this quantile.",
            diagnostics={"tau": tau, "bandwidth": h, "n": n},
        )
    q75, q25 = np.quantile(resid, [0.75, 0.25])
    c = float(stats.norm.ppf(tau + h) - stats.norm.ppf(tau - h)) * min(
        float(np.std(resid, ddof=1)), float(q75 - q25) / 1.34
    )
    f = stats.norm.pdf(resid / c) / c
    H = np.linalg.inv((X * f[:, None]).T @ X)
    V = tau * (1 - tau) * H @ (X.T @ X) @ H
    return (V + V.T) / 2, c


def _statsmodels_vcov(
    Y: np.ndarray, X: np.ndarray, resid: np.ndarray, tau: float
) -> Tuple[np.ndarray, float]:
    """The default covariance of statsmodels ``QuantReg.fit``.

    ``vcov='robust'``, ``kernel='epa'``, ``bandwidth='hsheather'``: the
    Epanechnikov estimate ``f`` of the residual density at zero with
    bandwidth ``c = min(sd(y), IQR(u) / 1.34) [Phi^-1(tau + h) -
    Phi^-1(tau - h)]`` (population sd of the outcome, linear-interpolation
    quartiles of the residuals, Hall-Sheather ``h`` at the 95% level), and
    ``V = (X'X)^{-1} X'DX (X'X)^{-1}`` with ``D_i = (tau / f)^2`` when
    ``u_i > 0``, else ``((1 - tau) / f)^2``. Returns ``(V, c)``.
    """
    n = X.shape[0]
    h = _hall_sheather(n, tau, 0.05)
    if tau - h <= 0 or tau + h >= 1:
        raise MethodIncompatibility(
            f"qreg: the bandwidth h={h:.4g} puts tau +/- h outside (0, 1); "
            "statsmodels' kernel density is not defined at this quantile "
            "and n (it returns NaN).",
            recovery_hint="Use vce='nid' (halves h) or a bootstrap.",
            diagnostics={"tau": tau, "bandwidth": h, "n": n},
        )
    u = np.asarray(resid, dtype=float)
    q75, q25 = np.percentile(u, [75, 25])
    c = min(float(np.std(Y)), float(q75 - q25) / 1.34) * float(
        stats.norm.ppf(tau + h) - stats.norm.ppf(tau - h)
    )
    z = u / c
    f = float(np.sum(np.where(np.abs(z) <= 1, 0.75 * (1 - z**2), 0.0))) / (n * c)
    if not (c > 0 and f > 0):
        raise MethodIncompatibility(
            f"qreg: the residual density at zero is not estimable "
            f"(bandwidth {c:.4g}, density {f:.4g}).",
            diagnostics={"bandwidth": c, "density": f},
        )
    d = np.where(u > 0, (tau / f) ** 2, ((1 - tau) / f) ** 2)
    xtxi = _pinv(X.T @ X)
    V = xtxi @ ((X * d[:, None]).T @ X) @ xtxi
    return (V + V.T) / 2, c


def _hall_sheather(n: int, tau: float, alpha: float) -> float:
    """Hall-Sheather (1988) bandwidth, as Stata qreg and quantreg use it."""
    x0 = stats.norm.ppf(tau)
    f0 = stats.norm.pdf(x0)
    z = stats.norm.ppf(1 - alpha / 2)
    return float(
        n ** (-1 / 3) * z ** (2 / 3) * (1.5 * f0**2 / (2 * x0**2 + 1)) ** (1 / 3)
    )


def _qreg_vcov(
    Y: np.ndarray,
    X: np.ndarray,
    resid: np.ndarray,
    tau: float,
    kind: str,
    *,
    alpha: float,
) -> Tuple[np.ndarray, float]:
    """Koenker (2005, sec. 3.4) sparsity-based covariances of ``b(tau)``.

    Returns ``(V, h)``. All kinds refit the quantile regression at
    ``tau +/- h`` (Hall-Sheather ``h``); see :func:`qreg` for which
    reference convention each ``kind`` reproduces.
    """
    n = X.shape[0]
    h = _hall_sheather(n, tau, 0.05 if kind == "nid" else alpha)
    if kind == "nid":
        while tau - h < 0 or tau + h > 1:
            h /= 2
    elif tau - h <= 0 or tau + h >= 1:
        raise MethodIncompatibility(
            f"qreg: the bandwidth h={h:.4g} puts tau +/- h outside (0, 1); "
            "the sparsity cannot be estimated at this quantile and n.",
            recovery_hint="Use vce='nid' (halves h) or a bootstrap.",
            diagnostics={"tau": tau, "bandwidth": h},
        )
    b_lo = _qreg_fit(Y, X, tau - h)
    b_hi = _qreg_fit(Y, X, tau + h)
    XtX = X.T @ X
    if kind == "iid":
        s = (float(np.mean(X @ b_hi)) - float(np.mean(X @ b_lo))) / (2 * h)
        return tau * (1 - tau) * s**2 * np.linalg.inv(XtX), h
    dyhat = X @ (b_hi - b_lo)
    # quantreg's constant, which is in the units of the outcome, with a cap
    # that matters only when those units are very large
    eps = min(float(np.sqrt(np.finfo(float).eps)), 1e-6 * float(np.std(resid)))
    if kind == "nid":
        f = np.maximum(0.0, 2 * h / (dyhat - eps))
    else:  # Stata: a non-positive fitted difference gives zero density
        f = np.where(dyhat > eps, 2 * h / dyhat, 0.0)
    H = np.linalg.inv((X * f[:, None]).T @ X)
    return tau * (1 - tau) * H @ XtX @ H, h


def _powell_vcov(
    Y: np.ndarray,
    X: np.ndarray,
    beta: np.ndarray,
    resid: np.ndarray,
    tau: float,
) -> np.ndarray:
    """Powell (1991) kernel sandwich covariance for quantile regression."""
    n, k = X.shape

    # Bandwidth (Silverman rule)
    h = 1.06 * np.std(resid) * n ** (-1 / 5)
    h = max(h, 1e-10 * float(np.max(np.abs(Y))), 1e-300)

    # Kernel density of residuals at 0
    f0 = np.mean(stats.norm.pdf(resid / h)) / h
    f0 = max(f0, 1e-6 / h)

    # Powell (1991) iid kernel sandwich for QR:
    #   V = tau(1-tau) / f0² * (X'X)^{-1}
    # Reference: Koenker (2005, eq. 3.7). This is ``vce='powell'``: its
    # Silverman-bandwidth Gaussian kernel matches neither Stata qreg's
    # default (fitted sparsity) nor quantreg's "iid" / "nid" -- 3-7% off
    # both on the Track A fixture -- which is why it is no longer the
    # default (1.32). Earlier versions of this
    # file divided by an extra factor of n, producing SE that were
    # smaller by sqrt(n) (~20x at n=500) and meaningless inference.
    XtX_inv = _pinv(X.T @ X)
    return _as_float_array(tau * (1 - tau) / (f0**2) * XtX_inv)


def _pseudo_r2(
    Y: np.ndarray,
    resid: np.ndarray,
    tau: float,
    w: Optional[np.ndarray] = None,
) -> float:
    """Koenker-Machado (1999) pseudo R² for quantile regression.

    With weights, ``Y`` and ``resid`` arrive already multiplied by ``w``;
    the null model is the weighted ``tau`` quantile of the outcome.
    """

    def rho(u: np.ndarray) -> np.ndarray:
        return _as_float_array(u * (tau - (u < 0)))

    obj_full = np.sum(rho(resid))
    if w is not None:
        y = Y / w
        order = np.argsort(y)
        cum = np.cumsum(w[order]) / np.sum(w)
        q = y[order][min(int(np.searchsorted(cum, tau)), len(y) - 1)]
        obj_null = np.sum(w * rho(y - q))
        return float(1 - obj_full / obj_null) if obj_null > 0 else 0.0
    obj_null = np.sum(rho(Y - np.quantile(Y, tau)))
    return float(1 - obj_full / obj_null) if obj_null > 0 else 0.0


def _parse_formula(formula: str) -> Tuple[str, List[str]]:
    """Parse 'y ~ x1 + x2' into (y, [x1, x2])."""
    parts = formula.split("~")
    if len(parts) != 2:
        raise ValueError(f"Invalid formula: {formula}")
    y = parts[0].strip()
    x = [v.strip() for v in parts[1].split("+") if v.strip()]
    return y, x


# Citation
CausalResult._CITATIONS["qreg"] = (
    "@article{koenker1978regression,\n"
    "  title={Regression Quantiles},\n"
    "  author={Koenker, Roger and Bassett, Gilbert},\n"
    "  journal={Econometrica},\n"
    "  volume={46},\n"
    "  number={1},\n"
    "  pages={33--50},\n"
    "  year={1978},\n"
    "  publisher={Wiley}\n"
    "}"
)


def _quantile_label(q: float) -> str:
    """Stata's equation name for a quantile: 0.25 -> 'q25', 0.125 -> 'q12.5'."""
    v = round(100 * q, 6)
    return f"q{int(v)}" if v == int(v) else f"q{v:g}"


def _sqreg_bootstrap(
    data: pd.DataFrame,
    y: str,
    x: List[str],
    quantiles: List[float],
    alpha: float,
    reps: int,
    seed: Optional[int],
    cluster: Optional[str],
) -> "EconometricResults":
    """Stata ``sqreg ..., reps()``: all quantiles bootstrapped jointly."""
    from ..inference.bootstrap import bootstrap

    cols = [y] + list(x) + ([cluster] if cluster else [])
    df = data[cols].dropna().reset_index(drop=True)
    names = [INTERCEPT] + list(x)

    def stat(d: pd.DataFrame) -> pd.Series:
        Y = d[y].to_numpy(dtype=float)
        X = np.column_stack([np.ones(len(d))] + [d[v].to_numpy(float) for v in x])
        out = {}
        for q in quantiles:
            b = _qreg_fit(Y, X, q)
            for name, val in zip(names, b):
                out[f"{_quantile_label(q)}:{name}"] = val
        return pd.Series(out)

    res = bootstrap(df, stat, n_boot=reps, cluster=cluster, alpha=alpha, seed=seed)
    res.model_info.update(
        {
            "model_type": "Simultaneous quantile regression",
            "quantiles": list(quantiles),
            "method": f"sqreg, bootstrap ({res.model_info['n_boot']} reps)"
            + (f", cluster({cluster})" if cluster else ""),
        }
    )
    # each quantile's constant was q<tau>:_cons before 1.48
    retired = {
        f"{_quantile_label(q)}:_cons": f"{_quantile_label(q)}:{INTERCEPT}"
        for q in quantiles
    }
    return attach_term_aliases(res, retired, "sp.sqreg")
