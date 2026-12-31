"""
Shift-Share (Bartik) Instrumental Variables.

The Bartik instrument for region i is:
    B_i = sum_k (s_{ik} * g_k)

where s_{ik} is region i's initial share in industry k, and g_k is
the national growth rate of industry k (excluding region i for
leave-one-out).

Supports:
- Bartik instrument construction
- 2SLS estimation with the Bartik IV
- Rotemberg weight decomposition (GPSS 2020)
- Diagnostics for share vs. shock exogeneity
"""

import warnings
from typing import Any, List, Optional

import numpy as np
import pandas as pd

from .._aliases import accepts_aliases
from .._deferred import stats
from .._input_validation import check_columns, weight_rule
from ..core._call_record import records_call
from ..core._linalg import lstsq as _lstsq
from ..core.results import CausalResult, EconometricResults
from ..exceptions import MethodIncompatibility


@records_call("bartik")
@accepts_aliases(vce="robust")
@weight_rule("bartik", by_label=("shares", "regional_shocks"))
def bartik(
    data: pd.DataFrame,
    y: str,
    endog: str,
    shares: pd.DataFrame,
    shocks: pd.Series,
    covariates: Optional[List[str]] = None,
    leave_one_out: Optional[bool] = None,
    regional_shocks: Optional[pd.DataFrame] = None,
    robust: str = "hc1",
    alpha: float = 0.05,
    weights: Optional[str] = None,
) -> EconometricResults:
    """
    Estimate using Shift-Share (Bartik) instrumental variables.

    Parameters
    ----------
    data : pd.DataFrame
        Cross-sectional data with one row per region/unit.
    y : str
        Outcome variable.
    endog : str
        Endogenous regressor (e.g., local employment growth).
    shares : pd.DataFrame or array-like
        Share matrix (n_units x n_industries). Rows = regions, cols = industries.
        Row index must align with data index. A bare 2-D array is accepted;
        its columns are named ``k0..k{K-1}``.
    shocks : pd.Series or array-like
        National shock vector (n_industries,). Index = industry names. A bare
        1-D array is matched to the share columns by position.
    covariates : list of str, optional
        Exogenous control variables.
    leave_one_out : bool, optional
        Compute leave-one-out shocks (exclude own region from national
        average), which needs ``regional_shocks`` -- without the
        per-region industry growth panel ``g_k`` excluding region ``i``
        cannot be reconstructed. ``None`` (default) uses leave-one-out
        exactly when ``regional_shocks`` is supplied; ``True`` without
        ``regional_shocks`` raises; ``False`` always uses the simple
        instrument. (Until 1.32 the default was ``True``, which on the
        basic API only ever warned and fell back.)
    regional_shocks : pd.DataFrame, optional
        Regional industry growth matrix (n_units x n_industries). Row
        ``i``, column ``k`` is the realised growth of industry ``k``
        in region ``i``. When provided with ``leave_one_out=True``,
        the instrument uses
        ``g_k^{-i} = (sum_j g_{jk} - g_{ik}) / (n - 1)`` (Borusyak-
        Hull-Jaravel 2022-style exact leave-one-out). Row index must
        align with ``shares``; columns must be a superset of
        ``shocks.index``.
    weights : str, optional
        Column of non-negative analytic weights (Stata ``[aw=]``): weighted
        2SLS, HC1 as ``ivregress ... [aw=w], vce(robust) small``, weighted
        Rotemberg weights; the weights are recorded for
        :func:`sp.shift_share_se`, which then computes the weighted AKM SE
        (``ShiftShareSE``'s ``w``).
    robust : {'hc1', 'nonrobust'}, default 'hc1'
        Standard error type: ``'hc1'`` is the 2SLS sandwich with the
        ``n / (n - k)`` factor (Stata ``ivregress 2sls, vce(robust) small``,
        R ``sandwich::vcovHC(type = "HC1")``); ``'nonrobust'`` uses
        ``sigma^2 = RSS / (n - k)`` (``ivregress 2sls, small``). Other values
        raise. For shift-share (AKM) inference pass the result to
        :func:`sp.shift_share_se`.
    alpha : float, default 0.05
        Significance level.

    Returns
    -------
    EconometricResults
        2SLS results with Bartik IV diagnostics. The Rotemberg weight
        table (columns ``industry``, ``weight`` = alpha_k, ``shock``,
        ``beta`` = the just-identified IV using industry k's share alone,
        as Stata ``bartik_weight`` reports) is in
        ``result.model_info["rotemberg_weights"]``.

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np, pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> n, K = 80, 4
    >>> # shares: DataFrame (regions x industries), shocks: Series (industries)
    >>> shares = pd.DataFrame(
    ...     rng.dirichlet(np.ones(K), size=n),
    ...     columns=[f"ind{k}" for k in range(K)],
    ... )
    >>> shocks = pd.Series(rng.normal(0.05, 0.02, K), index=shares.columns)
    >>> emp = shares.values @ shocks.values + rng.normal(0, 0.01, n)
    >>> wage = 1.0 + 2.0 * emp + rng.normal(0, 0.02, n)
    >>> df = pd.DataFrame({"wage_growth": wage, "emp_growth": emp})
    >>> result = sp.bartik(df, y='wage_growth', endog='emp_growth',
    ...                    shares=shares, shocks=shocks, leave_one_out=False)
    >>> _ = result.summary()
    """
    estimator = BartikIV(
        data=data,
        y=y,
        endog=endog,
        shares=shares,
        shocks=shocks,
        covariates=covariates,
        leave_one_out=leave_one_out,
        regional_shocks=regional_shocks,
        robust=robust,
        alpha=alpha,
        weights=weights,
    )
    _result = estimator.fit()
    try:
        from ..output._lineage import attach_provenance as _attach_prov

        _attach_prov(
            _result,
            function="sp.bartik",
            params={
                "y": y,
                "endog": endog,
                "covariates": list(covariates) if covariates else None,
                "leave_one_out": leave_one_out,
                "robust": robust,
                "alpha": alpha,
                "shares_shape": (
                    list(shares.shape) if hasattr(shares, "shape") else None
                ),
                "shocks_len": (
                    int(len(shocks)) if hasattr(shocks, "__len__") else None
                ),
            },
            data=data,
            overwrite=False,
        )
    except (AttributeError, TypeError, KeyError, ValueError):  # pragma: no cover
        # Provenance is decoration: a result object that cannot carry it is
        # still a valid estimate. Narrow rather than bare so a genuine bug
        # inside attach_provenance still surfaces.
        pass
    return _result


def _coerce_shift_share(shares: Any, shocks: Any, data: pd.DataFrame) -> Any:
    """Accept array inputs: shares (n x K) and shocks (K,) as numpy / lists.

    A bare array has no industry labels, so the columns are named
    ``k0..k{K-1}`` and the shocks are labelled to match; shares rows are
    aligned to ``data.index`` positionally (the documented contract for a
    DataFrame too).
    """
    if not isinstance(shares, pd.DataFrame):
        arr = np.asarray(shares, dtype=float)
        if arr.ndim != 2:
            raise ValueError(
                f"shares must be 2-D (units x industries), got shape {arr.shape}"
            )
        shares = pd.DataFrame(
            arr,
            index=data.index if arr.shape[0] == len(data) else None,
            columns=[f"k{j}" for j in range(arr.shape[1])],
        )
    if not isinstance(shocks, pd.Series):
        vec = np.asarray(shocks, dtype=float).ravel()
        if vec.shape[0] != shares.shape[1]:
            raise ValueError(
                f"shocks has {vec.shape[0]} entries but shares has "
                f"{shares.shape[1]} industry columns"
            )
        shocks = pd.Series(vec, index=shares.columns)
    return shares, shocks


def _align_rows(frame: pd.DataFrame, index: pd.Index, what: str) -> pd.DataFrame:
    """Rows of ``frame`` in the order of ``index``.

    The same labels in another order are aligned by label; labels that
    share nothing with ``index`` (e.g. a ``RangeIndex`` next to region
    codes) keep the positional contract; a partial overlap is refused.
    Through 1.40.2 the rows were always taken by position, so a reordered
    ``data`` silently paired each region with another region's shares.
    """
    if frame.index.equals(index):
        return frame
    same = (
        frame.index.is_unique
        and index.is_unique
        and len(frame.index) == len(index)
        and set(frame.index) == set(index)
    )
    if same:
        return frame.reindex(index)
    overlap = frame.index.intersection(index)
    if len(overlap) == 0:
        return frame
    raise MethodIncompatibility(
        f"{what} and data share {len(overlap)} of {len(index)} row labels; "
        "the rows cannot be matched.",
        recovery_hint=f"Index {what} by the same unit labels as data (or pass "
        "both with a default RangeIndex in the same order).",
        diagnostics={"overlap": int(len(overlap)), "n": int(len(index))},
    )


def _require_finite(arrays: dict, function: str) -> None:
    """Refuse NaN / inf inputs (through 1.40.2 they produced NaN estimates)."""
    from ..exceptions import DataInsufficient

    bad = [k for k, v in arrays.items() if not np.all(np.isfinite(v))]
    if bad:
        raise DataInsufficient(
            f"{function}: missing or non-finite values in {bad}.",
            recovery_hint="Drop the incomplete units from data and from the share "
            "matrix (same rows) before estimation.",
            diagnostics={"columns": bad},
        )


class BartikIV:
    """
    Bartik Shift-Share IV estimator.

    Constructs the shift-share instrument ``B_i = sum_k s_ik * g_k`` from
    a region-by-industry share matrix and an industry shock vector, then
    runs 2SLS. The convenience wrapper :func:`bartik` builds this object
    and calls :meth:`fit`; use the class directly when you want to hold
    onto the estimator instance.

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np, pandas as pd
    >>> from statspai.bartik.shift_share import BartikIV
    >>> rng = np.random.default_rng(0)
    >>> n, K = 60, 4
    >>> shares = pd.DataFrame(
    ...     rng.dirichlet(np.ones(K), size=n),
    ...     columns=[f"ind{k}" for k in range(K)],
    ... )
    >>> shocks = pd.Series(rng.normal(0.05, 0.02, K), index=shares.columns)
    >>> emp = shares.values @ shocks.values + rng.normal(0, 0.01, n)
    >>> wage = 1.5 * emp + rng.normal(0, 0.02, n)
    >>> df = pd.DataFrame({"wage_growth": wage, "emp_growth": emp})
    >>> est = BartikIV(df, y="wage_growth", endog="emp_growth",
    ...                shares=shares, shocks=shocks, leave_one_out=False)
    >>> res = est.fit()
    >>> round(float(res.params["emp_growth"]), 1)  # ~1.5
    1.5
    """

    @weight_rule("bartik", by_label=("shares", "regional_shocks"))
    def __init__(
        self,
        data: pd.DataFrame,
        y: str,
        endog: str,
        shares: pd.DataFrame,
        shocks: pd.Series,
        covariates: Optional[List[str]] = None,
        leave_one_out: Optional[bool] = None,
        regional_shocks: Optional[pd.DataFrame] = None,
        robust: str = "hc1",
        alpha: float = 0.05,
        weights: Optional[str] = None,
    ):
        self.data = data
        self.y = y
        self.endog = endog
        self.shares = shares
        self.shocks = shocks
        self.covariates = covariates or []
        self.leave_one_out = leave_one_out
        self.regional_shocks = regional_shocks
        self.robust = robust
        self.alpha = alpha
        self.weights = weights

        self._validate()

    def _validate(self) -> None:
        self.shares, self.shocks = _coerce_shift_share(
            self.shares, self.shocks, self.data
        )
        check_columns(
            self.data,
            {"y": self.y, "endog": self.endog, "covariates": list(self.covariates)},
            function="sp.bartik",
        )

        if self.shares.shape[0] != len(self.data):
            raise ValueError(
                f"shares has {self.shares.shape[0]} rows but data has "
                f"{len(self.data)} rows"
            )
        self.shares = _align_rows(self.shares, self.data.index, "shares")

        # Align industry names
        common = self.shares.columns.intersection(self.shocks.index)
        if len(common) == 0:
            raise ValueError("No common industries between shares and shocks")

        self.shares = self.shares[common]
        self.shocks = self.shocks[common]

        robust = str(self.robust).lower()
        if robust in ("hc1", "robust"):
            self.robust = "hc1"
        elif robust in ("nonrobust", "classical", "unadjusted"):
            self.robust = "nonrobust"
        else:
            raise MethodIncompatibility(
                f"robust={self.robust!r} is not supported by sp.bartik; use "
                "'hc1' (default, = Stata `ivregress ..., vce(robust) small`) "
                "or 'nonrobust' (sigma^2 = RSS/(n-k)). For shift-share "
                "(AKM) inference pass the result to sp.shift_share_se.",
                recovery_hint="Use robust='hc1' or 'nonrobust'.",
            )

        if self.regional_shocks is not None:
            if self.regional_shocks.shape[0] != len(self.data):
                raise ValueError(
                    f"regional_shocks has {self.regional_shocks.shape[0]} "
                    f"rows but data has {len(self.data)} rows"
                )
            self.regional_shocks = _align_rows(
                self.regional_shocks, self.data.index, "regional_shocks"
            )
            missing = set(common) - set(self.regional_shocks.columns)
            if missing:
                raise ValueError(
                    "regional_shocks is missing industries present in "
                    f"shares/shocks: {sorted(missing)}"
                )
            self.regional_shocks = self.regional_shocks[common]

    def _construct_instrument(self) -> np.ndarray:
        """Construct the Bartik instrument.

        - ``B_i = sum_k s_ik * g_k`` (simple Bartik), or
        - ``B_i = sum_k s_ik * g_k^{-i}`` (leave-one-out) when
          ``leave_one_out=True`` and ``regional_shocks`` is provided,
          where ``g_k^{-i} = (sum_j g_{jk} - g_{ik}) / (n - 1)`` is
          the national industry growth rate computed excluding
          region ``i`` (Borusyak-Hull-Jaravel 2022).

        Silent-no-op guard: prior to v0.9.13 ``leave_one_out=True``
        quietly fell through to simple Bartik because the LOO step
        requires per-region industry growth data that the basic API
        does not carry. We now warn loudly instead so users notice
        the fallback.
        """
        S = self.shares.to_numpy(dtype=float)  # (n, K)
        g = self.shocks.to_numpy(dtype=float)  # (K,)

        loo = self.leave_one_out
        if loo is None:
            loo = self.regional_shocks is not None
        if not loo:
            return np.asarray(S @ g, dtype=float)  # (n,)

        if self.regional_shocks is None:
            from ..exceptions import MethodIncompatibility

            raise MethodIncompatibility(
                "bartik(leave_one_out=True) needs `regional_shocks` "
                "(n_units x n_industries) to reconstruct g_k^{-i}.",
                recovery_hint=(
                    "Pass regional_shocks=, or leave_one_out=None / False "
                    "for the simple instrument B_i = sum_k s_ik g_k."
                ),
                diagnostics={"leave_one_out": True, "regional_shocks": None},
            )

        G = self.regional_shocks.to_numpy(dtype=float)  # (n, K)
        n = G.shape[0]
        if n < 2:
            raise ValueError("leave-one-out requires at least 2 regions")
        # g_k^{-i} = (col_sum_k - G[i,k]) / (n - 1)
        col_sum = G.sum(axis=0, keepdims=True)  # (1, K)
        g_loo = (col_sum - G) / (n - 1)  # (n, K)
        return np.asarray(np.einsum("ij,ij->i", S, g_loo), dtype=float)

    def _rotemberg_weights(
        self,
        B: np.ndarray,
        Y: np.ndarray,
        X_endog: np.ndarray,
        X_exog: Optional[np.ndarray],
    ) -> pd.DataFrame:
        """
        Rotemberg weights of the Bartik IV (Goldsmith-Pinkham, Sorkin and
        Swift 2020).

        ``alpha_k = g_k s_k' M_W x / sum_j g_j s_j' M_W x`` and the
        just-identified per-industry IV ``beta_k = s_k' M_W y / s_k' M_W x``,
        with ``M_W`` annihilating the intercept and covariates -- the
        quantities Stata ``bartik_weight`` returns as ``r(alpha)`` /
        ``r(beta)``. The 2SLS estimate equals ``sum_k alpha_k beta_k``.
        """
        S = self.shares.values
        n, K = S.shape

        # Annihilator for the exogenous block, applied to vectors rather than
        # formed (the n x n matrix made Rotemberg weights O(n^2) in memory).
        wv = self._weight_vector(n)
        sw = np.sqrt(wv)

        def _annihilate(v: np.ndarray) -> np.ndarray:
            out: np.ndarray
            if X_exog is not None:
                coef = _lstsq(X_exog * sw[:, None], v * sw, rcond=None)[0]
                out = v - X_exog @ coef
            else:
                out = v - np.average(v, axis=0, weights=wv)
            return out

        g = self.shocks.values.astype(float)
        Qx = _annihilate(X_endog)
        Qy = _annihilate(Y)
        zx = S.T @ (wv * Qx)  # Z_k' W M_W x
        zy = S.T @ (wv * Qy)  # Z_k' W M_W y
        # alpha_k = g_k Z_k'M_W x / sum_k g_k Z_k'M_W x (GPSS 2020; as Stata
        # bartik_weight / R bartik.weight::bw). The denominator is the Bartik
        # first-stage moment B'M_W x only when B = S g (no leave-one-out).
        denominator = float(g @ zx)
        if abs(denominator) < 1e-10:
            warnings.warn(
                "Rotemberg weights are undefined: sum_k g_k s_k' M_W x is "
                "numerically zero (no first stage); reporting NaN weights.",
                UserWarning,
                stacklevel=3,
            )
            denominator = np.nan
        weights = g * zx / denominator
        with np.errstate(divide="ignore", invalid="ignore"):
            beta_k = zy / zx  # just-identified IV using share k alone

        return (
            pd.DataFrame(
                {
                    "industry": self.shares.columns,
                    "weight": weights,
                    "shock": g,
                    "beta": beta_k,
                }
            )
            .sort_values("weight", ascending=False, key=abs)
            .reset_index(drop=True)
        )

    def _weight_vector(self, n: int) -> np.ndarray:
        """Analytic weights normalised to mean one (Stata ``[aw=]``)."""
        if self.weights is None:
            return np.ones(n)
        check_columns(self.data, {"weights": self.weights}, function="sp.bartik")
        w = pd.to_numeric(self.data[self.weights], errors="coerce").to_numpy(float)
        if not np.all(np.isfinite(w)) or (w < 0).any() or w.sum() <= 0:
            raise MethodIncompatibility(
                "weights must be finite, non-negative and not all zero.",
                recovery_hint="Drop or fix rows with missing / negative weights.",
                diagnostics={"weights": self.weights},
            )
        _ret: np.ndarray = w * (n / w.sum())
        return _ret

    def fit(self) -> EconometricResults:
        """Fit Bartik IV via 2SLS."""
        n = len(self.data)
        wv = self._weight_vector(n)
        sw = np.sqrt(wv)

        Y = self.data[self.y].values.astype(float)
        X_endog = self.data[self.endog].values.astype(float)
        B = self._construct_instrument()
        finite = {self.y: Y, self.endog: X_endog, "shares / shocks": B}
        for c in self.covariates:
            finite[c] = self.data[c].to_numpy(dtype=float)
        _require_finite(finite, "sp.bartik")

        # Exogenous regressors (constant + covariates)
        if self.covariates:
            X_exog = np.column_stack(
                [
                    np.ones(n),
                    self.data[self.covariates].values.astype(float),
                ]
            )
            exog_names = ["Intercept"] + self.covariates
        else:
            X_exog = np.ones((n, 1))
            exog_names = ["Intercept"]

        # --- First stage: endog ~ B + exog ---
        Z = np.column_stack([X_exog, B])
        gamma = _lstsq(Z * sw[:, None], X_endog * sw, rcond=None)[0]
        X_endog_hat = Z @ gamma

        # First-stage F
        resid_full = X_endog - Z @ gamma
        gamma_r = _lstsq(X_exog * sw[:, None], X_endog * sw, rcond=None)[0]
        resid_restricted = X_endog - X_exog @ gamma_r
        rss_f = resid_full @ (wv * resid_full)
        rss_r = resid_restricted @ (wv * resid_restricted)
        df_denom = n - Z.shape[1]
        f_stat = ((rss_r - rss_f) / 1) / (rss_f / df_denom) if df_denom > 0 else np.nan
        f_pvalue = stats.f.sf(f_stat, 1, df_denom) if not np.isnan(f_stat) else np.nan

        # --- Second stage: Y ~ endog_hat + exog ---
        X_2sls = np.column_stack([X_exog, X_endog_hat])
        X_actual = np.column_stack([X_exog, X_endog])
        all_names = exog_names + [self.endog]

        XhXh_inv = np.linalg.inv(X_2sls.T @ (X_2sls * wv[:, None]))
        params = XhXh_inv @ X_2sls.T @ (wv * Y)

        # Residuals from actual regressors
        fitted = X_actual @ params
        residuals = Y - fitted
        k = len(all_names)

        # Standard errors (HC1)
        if self.robust != "nonrobust":
            hc = (n / (n - k)) * (wv * residuals) ** 2
            meat = (X_2sls * hc[:, None]).T @ X_2sls
            var_cov = XhXh_inv @ meat @ XhXh_inv
        else:
            sigma2 = np.sum(wv * residuals**2) / (n - k)
            var_cov = sigma2 * XhXh_inv

        std_errors = np.sqrt(np.diag(var_cov))

        # Rotemberg weights
        rotemberg = self._rotemberg_weights(B, Y, X_endog, X_exog)

        # R-squared
        tss = np.sum(wv * (Y - np.average(Y, weights=wv)) ** 2)
        rss = np.sum(wv * residuals**2)
        r_squared = 1 - rss / tss

        # Build results
        params_s = pd.Series(params, index=all_names)
        se_s = pd.Series(std_errors, index=all_names)

        model_info = {
            "model_type": "Bartik IV (2SLS)",
            "method": "Shift-Share IV",
            "robust": self.robust,
            "alpha": self.alpha,
        }

        data_info = {
            "nobs": n,
            "df_model": k - 1,
            "df_resid": n - k,
            "dependent_var": self.y,
            "fitted_values": fitted,
            "residuals": residuals,
            # Inputs sp.shift_share_se needs for AKM inference.
            "_shift_share_inputs": {
                "y": Y,
                "endog": X_endog,
                "shift_share": B,
                "controls": X_exog,
                "weights": None if self.weights is None else wv,
            },
        }
        model_info["rotemberg_weights"] = rotemberg

        diagnostics = {
            "R-squared": r_squared,
            "First-stage F": f_stat,
            "First-stage F p-value": f_pvalue,
            "N industries": self.shares.shape[1],
        }

        # Store Rotemberg weights for programmatic access
        self._rotemberg = rotemberg
        self._first_stage_f = f_stat

        return EconometricResults(
            params=params_s,
            std_errors=se_s,
            model_info=model_info,
            data_info=data_info,
            diagnostics=diagnostics,
        )

    @property
    def rotemberg_weights(self) -> pd.DataFrame:
        """Rotemberg weight decomposition by industry."""
        if not hasattr(self, "_rotemberg"):
            raise ValueError("Must call fit() first")
        return self._rotemberg


# Citation
CausalResult._CITATIONS["bartik"] = (
    "@article{goldsmithpinkham2020bartik,\n"
    "  title={Bartik Instruments: What, When, Why, and How},\n"
    "  author={Goldsmith-Pinkham, Paul and Sorkin, Isaac and Swift, Henry},\n"
    "  journal={American Economic Review},\n"
    "  volume={110},\n"
    "  number={8},\n"
    "  pages={2586--2624},\n"
    "  year={2020},\n"
    "  doi={10.1257/aer.20181047}\n"
    "}"
)
