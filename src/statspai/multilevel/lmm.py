"""
Linear mixed-effects (hierarchical linear) models.

Model:

    y_ij = X_ij' β + Z_ij' u_j + ε_ij,
    u_j  ~ N(0, G),   ε_ij ~ N(0, σ² I),

with up to two **nested** grouping levels — passing a single group
name fits the classical two-level model, while passing a list such as
``group=["school", "class"]`` fits a three-level nested LMM by first
collapsing school×class into an effective innermost cluster (the
between-school variance is kept separate through a second random
intercept block).

Estimation is by profiled (RE)ML with analytical GLS for the fixed
effects and numerical optimisation over the covariance parameters.
The covariance structure of G is user-selectable:

    * ``identity``     — σ² I_q
    * ``diagonal``     — default in earlier StatsPAI versions
    * ``unstructured`` — full q×q PSD matrix (Stata ``cov(unstructured)``,
                         R ``lme4`` default).

``unstructured`` is now the default because diagonal G is rarely
realistic once a random slope is included — the intercept-slope
correlation is a first-class effect of interest.

Compared with the previous pared-down implementation, this file adds:

    * Full unstructured G via Cholesky parameterisation.
    * BLUP posterior variance (``ranef_se``) for caterpillar plots.
    * ``predict()`` with population and group-conditional options.
    * Nakagawa-Schielzeth marginal / conditional R² (``r_squared()``).
    * AIC / BIC, degree-of-freedom accounting.
    * Wald tests, LaTeX / Markdown / HTML export.
    * Three-level nested support through ``group=[outer, inner]``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, cast

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize

from .._frame_input import accepts_frames
from .._result_serialize import ResultProtocolMixin
from ..core._call_record import records_call
from ..core._linalg import lstsq as _lstsq
from ..core.results import EconometricResults
from ..exceptions import MethodIncompatibility
from ._core import (
    _as_str_list,
    _group_blocks,
    _GroupBlock,
    _independent_regressors,
    _initial_theta,
    _lmm_reduce,
    _lmm_reduce_blocks,
    _lmm_solve,
    _LMMReduced,
    _n_cov_params,
    _prepare_frame,
    _unpack_G,
)
from ._formula import formula_interface, records_options, require_column_call
from ._lmm_optim import lmm_bounded_finish, lmm_certified, lmm_snap_zero_variances
from ._lmm_resid import check_residual_options
from ._term_synonyms import constant_name, with_synonyms

# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------


@dataclass
class MixedResult(ResultProtocolMixin):
    """
    Container for ``sp.mixed()`` estimation results.

    The public attributes mirror Stata ``mixed`` and R ``lme4::lmer``
    output; the underscored fields carry implementation state used by
    methods like ``predict()`` and ``r_squared()``.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(42)
    >>> g = np.repeat(np.arange(30), 10)
    >>> x = rng.normal(size=300)
    >>> y = 2.0 + 0.5 * x + rng.normal(0, 1.0, 30)[g] + rng.normal(0, 0.5, 300)
    >>> df = pd.DataFrame({"y": y, "x": x, "school": g})
    >>> res = sp.mixed(df, y="y", x_fixed=["x"], group="school")
    >>> type(res).__name__
    'MixedResult'
    >>> bool("x" in res.fixed_effects.index)
    True
    >>> bool(0.0 <= res.icc <= 1.0)  # share of variance at the school level
    True
    """

    fixed_effects: pd.Series
    random_effects: pd.DataFrame  # BLUPs, one row per innermost group
    variance_components: Dict[str, float]
    blups: Dict[Any, np.ndarray]
    n_obs: int
    n_groups: int
    icc: float
    log_likelihood: float

    # internal bookkeeping --------------------------------------------------
    _se_fixed: pd.Series = field(default=None, repr=False)
    _cov_fixed: np.ndarray = field(default_factory=lambda: np.empty((0, 0)), repr=False)
    _G: np.ndarray = field(default_factory=lambda: np.empty((0, 0)), repr=False)
    _sigma2: float = field(default=np.nan, repr=False)
    _blocks: List[_GroupBlock] = field(default_factory=list, repr=False)
    _group_cols: List[str] = field(default_factory=list, repr=False)
    _fixed_names: List[str] = field(default_factory=list, repr=False)
    _random_names: List[str] = field(default_factory=list, repr=False)
    _x_fixed: List[str] = field(default_factory=list, repr=False)
    _x_random: List[str] = field(default_factory=list, repr=False)
    _y_name: str = field(default="", repr=False)
    _method: str = field(default="reml", repr=False)
    _cov_type: str = field(default="unstructured", repr=False)
    _converged: bool = field(default=True, repr=False)
    _alpha: float = field(default=0.05, repr=False)
    _n_cov_params: int = field(default=0, repr=False)
    #: Standard errors of ``variance_components`` (same keys): the delta
    #: method on the inverse observed information of the (restricted)
    #: likelihood, as Stata ``mixed`` reports them. Empty when the
    #: information is not positive definite (a variance on the boundary).
    #: Three-level fits also carry the two ICCs.
    variance_components_se: Dict[str, float] = field(default_factory=dict)
    _lr_test: Optional[Dict[str, Any]] = field(default=None, repr=False)
    _ranef_se: Optional[pd.DataFrame] = field(default=None, repr=False)
    #: random-effect terms and their joint precision (``_ranef_system``)
    _system: Any = field(default=None, repr=False)
    _nakagawa: Optional[Dict[str, float]] = field(default=None, repr=False)
    #: index labels of the estimation rows (``data`` after dropping rows
    #: with a missing model variable), in data order
    _row_labels: Optional[pd.Index] = field(default=None, repr=False)
    #: ``'oim'``, ``'robust'`` or ``'cluster'`` (see ``mixed(vce=)``)
    _vce: str = field(default="oim", repr=False)
    #: three-level fits: covariance of (log var outer, log var inner,
    #: log var residual), the inverse curvature of the profiled criterion
    _theta_cov: Optional[np.ndarray] = field(default=None, repr=False)
    _n_clusters: Optional[int] = field(default=None, repr=False)
    _cluster: Optional[str] = field(default=None, repr=False)
    #: Kenward-Roger denominator degrees of freedom per fixed effect
    #: (``dfmethod='kroger'``); ``None`` means large-sample z inference
    _df: Optional[pd.Series] = field(default=None, repr=False)
    #: with ``dfmethod='kroger'``: the unadjusted ``(X'V^{-1}X)^{-1}``
    #: (Stata ``e(V)``); ``_cov_fixed`` then holds the adjusted one
    #: (Stata ``e(V_df)``), which the reported standard errors use
    _cov_fixed_unadjusted: Optional[np.ndarray] = field(default=None, repr=False)
    #: general-engine fits: (conditional, marginal) fitted values in data order
    _fitted: Optional[Tuple[np.ndarray, np.ndarray]] = field(default=None, repr=False)
    #: general-engine fits: the random-effect / residual specification
    _spec: Optional[Dict[str, Any]] = field(default=None, repr=False)
    #: some variance component is at its boundary value zero (or, with an
    #: unstructured ``G``, ``G`` is singular); the variance components then
    #: have no standard errors, as in Stata (``.``).  Set by the two-level
    #: fit; other layouts leave it ``False``.
    on_boundary: bool = False
    #: after a formula call: the formula and its columns / factor levels
    model_info: Dict[str, Any] = field(default_factory=dict, repr=False)
    data_info: Dict[str, Any] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        self.fixed_effects = with_synonyms(self.fixed_effects)
        self._se_fixed = with_synonyms(self._se_fixed)

    # ------------------------------------------------------------------
    # Convenience accessors
    # ------------------------------------------------------------------

    @property
    def params(self) -> pd.Series:
        """Alias used by the unified StatsPAI result contract."""
        return self.fixed_effects

    @property
    def bse(self) -> pd.Series:
        """Fixed-effect standard errors (Stata style alias)."""
        return self._se_fixed

    @property
    def std_errors(self) -> pd.Series:
        return self._se_fixed

    def vcov(self) -> pd.DataFrame:
        """Covariance matrix of the fixed effects, labelled.

        The matrix behind :attr:`std_errors`: the inverse of
        ``X'V^{-1}X`` at the estimates (Stata ``mixed`` ``e(V)``, fixed-effect
        block), or the cluster-robust sandwich after ``vce='robust'`` /
        ``'cluster'``.  ``sp.lincom``, ``sp.test``, ``sp.nlcom`` and
        ``sp.hausman`` read it.
        """
        names = list(self.fixed_effects.index)
        V = np.asarray(self._cov_fixed, dtype=float)
        if V.shape != (len(names), len(names)):
            raise MethodIncompatibility(
                "this mixed fit stores no covariance matrix of its fixed effects.",
                recovery_hint="Refit with the current StatsPAI version.",
            )
        return with_synonyms(pd.DataFrame(V, index=names, columns=names))

    @property
    def tvalues(self) -> pd.Series:
        return with_synonyms(self.fixed_effects / self._se_fixed)

    @property
    def pvalues(self) -> pd.Series:
        z = self.tvalues.abs()
        if self._df is not None:
            p = 2.0 * stats.t.sf(z, self._df.to_numpy())
        else:
            p = 2.0 * stats.norm.sf(z)
        return with_synonyms(pd.Series(p, index=z.index))

    @property
    def df(self) -> Optional[pd.Series]:
        """Kenward-Roger degrees of freedom per fixed effect, or ``None``."""
        return None if self._df is None else with_synonyms(self._df.copy())

    @property
    def n_fixed(self) -> int:
        return len(self.fixed_effects)

    @property
    def n_params(self) -> int:
        """Total free parameters (fixed + variance components + sigma²).

        ``_n_cov_params`` already counts the residual variance (and, for
        three-level fits, all three variances); adding 1 here double-counted
        it, overstating AIC by 2 and BIC by log(n) relative to Stata
        ``estat ic`` / R ``AIC()``.
        """
        return self.n_fixed + self._n_cov_params

    @property
    def aic(self) -> float:
        return 2.0 * self.n_params - 2.0 * self.log_likelihood

    @property
    def bic(self) -> float:
        return float(self.n_params * np.log(self.n_obs) - 2.0 * self.log_likelihood)

    def conf_int(self, alpha: Optional[float] = None) -> pd.DataFrame:
        """Wald confidence intervals for the fixed effects."""
        alpha = self._alpha if alpha is None else alpha
        z: Any = stats.norm.ppf(1 - alpha / 2)
        if self._df is not None:
            z = pd.Series(
                stats.t.ppf(1 - alpha / 2, self._df.to_numpy()), index=self._df.index
            )
        lo = self.fixed_effects - z * self._se_fixed
        hi = self.fixed_effects + z * self._se_fixed
        return with_synonyms(pd.DataFrame({"lower": lo, "upper": hi}))

    @property
    def conf_int_lower(self) -> pd.Series:
        """Lower limits of :meth:`conf_int` (read by :meth:`tidy`)."""
        return self.conf_int()["lower"]

    @property
    def conf_int_upper(self) -> pd.Series:
        return self.conf_int()["upper"]

    def ranef(
        self, conditional_se: bool = False, se_type: str = "joint"
    ) -> "pd.DataFrame | Tuple[pd.DataFrame, pd.DataFrame]":
        """
        Return BLUPs (posterior means of the random effects).

        Parameters
        ----------
        conditional_se : bool, default False
            If ``True``, return a second DataFrame with their standard
            errors.
        se_type : {"joint", "conditional"}, default "joint"
            ``"joint"``: root of ``Var(u_hat - u)``, which includes the
            estimation error of the fixed effects (Stata ``predict,
            reses``).  ``"conditional"``: root of ``Var(u | y)`` at the
            estimates, ``G - G Z' V^{-1} Z G`` (lme4 ``ranef(condVar =
            TRUE)``).
        """
        if se_type not in ("joint", "conditional"):
            raise MethodIncompatibility(
                f"ranef(): se_type must be 'joint' or 'conditional', got {se_type!r}.",
                recovery_hint="'joint' is Stata's reses, 'conditional' lme4's condVar.",
            )
        if not conditional_se:
            return self.random_effects.copy()
        joint = se_type == "joint"
        if joint and self._ranef_se is not None:
            return self.random_effects.copy(), self._ranef_se.copy()
        system = self._random_system()
        if system is None:
            raise MethodIncompatibility(
                "ranef(): this fit has no random effects.",
                recovery_hint="Add a random intercept or slope.",
            )
        if self._cov_type == "three-level-nested":
            # one row per inner group holding outer + inner intercept
            rows = np.array([cast(np.ndarray, b.row_idx)[0] for b in self._blocks])
            none = np.zeros((rows.size, self.n_fixed))
            V = None if joint else np.zeros((self.n_fixed, self.n_fixed))
            var = system.variance(none, system.Z[rows], np.zeros(rows.size), V)
            sd = pd.DataFrame(
                np.sqrt(var), index=self.random_effects.index, columns=["_cons"]
            )
        else:
            sd = system.ranef_se(self.random_effects, joint)
        return self.random_effects.copy(), sd

    # ------------------------------------------------------------------
    # Predict
    # ------------------------------------------------------------------

    def _random_system(self) -> Any:
        """Joint precision of the random and fixed effects (built once)."""
        if self._system is None and self._blocks:
            from ._ranef_system import linear_model_system

            self._system = linear_model_system(self)
        return self._system

    @accepts_frames
    def predict(
        self,
        data: Optional[pd.DataFrame] = None,
        include_random: bool = True,
        se: bool = False,
        se_type: str = "joint",
    ) -> "pd.Series | pd.DataFrame":
        """
        Fitted / predicted values.

        Parameters
        ----------
        data : DataFrame, optional
            Rows to predict; the estimation sample when omitted.
        include_random : bool, default True
            ``True``: X b + Z u, conditional on the predicted random
            effects (Stata ``predict, fitted``; lme4 ``re.form = NULL``).
            ``False``: the population prediction X b (``re.form = NA``).
            A group that was not in the estimation sample gets u = 0, its
            best linear unbiased prediction.
        se : bool, default False
            Return a DataFrame with ``fit`` and ``se``.
        se_type : {"joint", "fixed"}, default "joint"
            Standard errors of predictions with random effects.
            ``"joint"`` counts the prediction error of u (and, for new
            groups, its variance) with the estimation error of b, as lme4
            ``predict(se.fit = TRUE)``.  ``"fixed"`` takes u as known, as R
            ``marginaleffects`` does.

        Returns
        -------
        Series or DataFrame
            ``yhat``; with ``se=True`` the columns ``fit`` and ``se``.

        Examples
        --------
        >>> import statspai as sp
        >>> df = sp.dgp_panel(n_units=20, n_periods=5, seed=0)
        >>> y, x = df.columns[2], df.columns[-1]
        >>> res = sp.mixed(df, y, [x], group=df.columns[0])
        >>> list(res.predict(df.head(3), se=True).columns)
        ['fit', 'se']
        """
        if data is None and not se:
            if self._fitted is not None:
                vals = self._fitted[0] if include_random else self._fitted[1]
                return pd.Series(np.asarray(vals), index=self._row_labels, name="yhat")
            # Use the training blocks; scatter results back to the
            # cleaned-frame row order so the returned Series lines up
            # with ``df.dropna(subset=<used columns>)``.
            out = np.empty(self.n_obs)
            for block in self._blocks:
                mu = block.X @ self.fixed_effects.values
                if include_random:
                    u = self.blups.get(block.key)
                    if u is not None:
                        mu = mu + block.Z @ u
                out[block.row_idx] = mu
            # Labelled like the estimation rows of ``data``, so that
            # ``df['yhat'] = res.predict()`` lines up even when rows were
            # dropped or the index is not 0..n-1.
            return pd.Series(out, index=self._row_labels, name="yhat")
        from ._predict import mixed_predict

        return mixed_predict(self, data, include_random, se, se_type)

    # ------------------------------------------------------------------
    # R²
    # ------------------------------------------------------------------

    def r_squared(self) -> Dict[str, float]:
        """
        Nakagawa & Schielzeth (2013) marginal and conditional R².

        Definitions, in our Gaussian LMM:

            σ²_f  = variance of the fixed-effect predictions Xβ
            σ²_r  = sum of random-effect variance contributions
                   (trace of G weighted by Z'Z/n for random slopes)
            σ²_ε  = residual variance

            R²_marginal    = σ²_f / (σ²_f + σ²_r + σ²_ε)
            R²_conditional = (σ²_f + σ²_r) / (σ²_f + σ²_r + σ²_ε)
        """
        if self._nakagawa is not None:
            return dict(self._nakagawa)

        # σ²_f
        fitted_fixed = np.concatenate(
            [block.X @ self.fixed_effects.values for block in self._blocks]
        )
        sigma2_f = float(np.var(fitted_fixed, ddof=0))

        # σ²_r : trace(G · E[Z'Z/n])  (population averaged over observations)
        if self._G is not None and len(self._blocks) > 0:
            ZtZ_sum = np.zeros_like(self._G)
            n_total = 0
            for b in self._blocks:
                ZtZ_sum += b.Z.T @ b.Z
                n_total += b.n
            mean_ZtZ = ZtZ_sum / n_total
            sigma2_r = float(np.trace(self._G @ mean_ZtZ))
        else:
            sigma2_r = 0.0

        sigma2_e = float(self._sigma2)
        denom = sigma2_f + sigma2_r + sigma2_e
        r2_marg = sigma2_f / denom if denom > 0 else np.nan
        r2_cond = (sigma2_f + sigma2_r) / denom if denom > 0 else np.nan

        out = {
            "marginal": r2_marg,
            "conditional": r2_cond,
            "var_fixed": sigma2_f,
            "var_random": sigma2_r,
            "var_residual": sigma2_e,
        }
        self._nakagawa = out
        return dict(out)

    # ------------------------------------------------------------------
    # Inference helpers
    # ------------------------------------------------------------------

    def wald_test(
        self, restrictions: "Sequence[str] | np.ndarray | pd.DataFrame"
    ) -> Dict[str, float]:
        """
        Wald joint test of linear restrictions on the fixed effects.

        ``restrictions`` can be:

        * A list of parameter names — tests those coefficients are zero.
        * A 2-D array / DataFrame R with ``R β = 0`` (rows = restrictions,
          columns ordered as ``self.fixed_effects.index``).

        After ``dfmethod='kroger'`` the result also carries the
        Kenward-Roger F test: ``F`` (scaled), ``df_num``, ``df_den``,
        ``F_scale`` and ``p_value_F``.
        """
        beta = self.fixed_effects.values
        cov = self._cov_fixed
        names = list(self.fixed_effects.index)

        if isinstance(restrictions, (list, tuple)) and all(
            isinstance(r, str) for r in restrictions
        ):
            idx = [names.index(constant_name(r, names)) for r in restrictions]
            R: np.ndarray = np.zeros((len(idx), len(beta)))
            for row, col in enumerate(idx):
                R[row, col] = 1.0
        elif isinstance(restrictions, pd.DataFrame):
            R = restrictions.reindex(columns=names).fillna(0.0).to_numpy()
        else:
            R = np.asarray(restrictions, dtype=float)

        if R.ndim == 1:
            R = R[None, :]
        Rbeta = R @ beta
        middle = R @ cov @ R.T
        try:
            chi2 = float(Rbeta @ np.linalg.solve(middle, Rbeta))
        except np.linalg.LinAlgError:
            chi2 = np.nan
        df = R.shape[0]
        p = float(stats.chi2.sf(chi2, df)) if chi2 == chi2 else np.nan
        out: Dict[str, Any] = {"chi2": chi2, "df": df, "p_value": p}
        kr = (self._spec or {}).get("kr")
        if kr is not None:
            # Kenward-Roger F test (Stata ``test`` after dfmethod(kroger)).
            from ._lmm_kr import kr_wald

            F, ndf, ddf, lam = kr_wald(R, beta, kr.Phi, kr.PhiA, kr.P, kr.W)
            out.update(
                {
                    "F": F,
                    "df_num": ndf,
                    "df_den": ddf,
                    "F_scale": lam,
                    "p_value_F": float(stats.f.sf(F, ndf, ddf)),
                }
            )
        return out

    # ------------------------------------------------------------------
    # Formatting
    # ------------------------------------------------------------------

    def summary(self) -> str:
        """Stata-style formatted summary."""
        lines: List[str] = []
        w = 76
        lines.append("=" * w)
        lines.append("Mixed-effects model".center(w))
        lines.append("=" * w)

        lines.append(f"  Method:          {self._method.upper()}")
        lines.append(f"  Cov(random):     {self._cov_type}")
        lines.append(f"  No. obs:         {self.n_obs}")
        lines.append(f"  No. groups:      {self.n_groups}")
        lines.append(f"  Log-likelihood:  {self.log_likelihood:.4f}")
        lines.append(f"  AIC / BIC:       {self.aic:.3f}  /  {self.bic:.3f}")
        lines.append(f"  ICC (intercept): {self.icc:.4f}")
        lines.append(f"  Converged:       {self._converged}")
        if self.on_boundary:
            lines.append(
                "  Note:            a variance component is on the boundary (0)"
            )
        if self._vce != "oim":
            lines.append(
                f"  Std. err.:       robust, {self._n_clusters} clusters in "
                f"{self._cluster}"
            )
        lines.append("-" * w)

        # Fixed effects table
        z_crit = stats.norm.ppf(1 - self._alpha / 2)
        kr_df = self._df is not None
        if kr_df:
            lines.append("  DF method:       Kenward-Roger (t statistics)")
        lines.append("Fixed effects:")
        hdr = (
            f"{'':>18s} {'Coef':>10s} {'Std.Err':>10s} "
            f"{'t' if kr_df else 'z':>8s} {'P>|t|' if kr_df else 'P>|z|':>8s}  "
            f"[{100 * (1 - self._alpha):g}% CI]"
        )
        lines.append(hdr)
        lines.append("-" * w)
        for var in self.fixed_effects.index:
            b = self.fixed_effects[var]
            se = self._se_fixed[var] if self._se_fixed is not None else np.nan
            z = b / se if se and se > 0 else np.nan
            p = 2 * stats.norm.sf(abs(z)) if z == z else np.nan
            if self._df is not None and z == z:
                dfv = float(self._df[var])
                p = 2 * stats.t.sf(abs(z), dfv)
                z_crit = stats.t.ppf(1 - self._alpha / 2, dfv)
            lo, hi = b - z_crit * se, b + z_crit * se
            lines.append(
                f"{var:>18s} {b:10.4f} {se:10.4f} {z:8.3f} "
                f"{p:8.4f}  [{lo:8.4f}, {hi:8.4f}]"
            )

        lines.append("-" * w)
        lines.append("Variance components:")
        vc_se = self.variance_components_se or {}
        if vc_se:
            lines.append(f"  {'':24s}  {'Estimate':>12s}  {'Std.Err':>12s}")
        for name, val in self.variance_components.items():
            if name in vc_se:
                lines.append(f"  {name:24s}  {val:12.6f}  {vc_se[name]:12.6f}")
            else:
                lines.append(f"  {name:24s}  {val:.6f}")

        # Nakagawa R² (lazy compute if blocks retained)
        if len(self._blocks) > 0:
            try:
                r2 = self.r_squared()
                lines.append("-" * w)
                lines.append(
                    f"R² (Nakagawa-Schielzeth):  marginal = {r2['marginal']:.4f}, "
                    f"conditional = {r2['conditional']:.4f}"
                )
            except Exception:
                pass

        if self._lr_test is not None:
            lines.append("-" * w)
            lr = self._lr_test
            dist = lr.get("distribution", f"chi2({lr['df']:.0f})")
            lines.append(
                f"LR test vs. linear model:  {dist} = {lr['chi2']:.4f}, "
                f"Prob >= chi2 = {lr['p']:.4f}"
            )
        lines.append("=" * w)
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Export
    # ------------------------------------------------------------------

    # Own layout without the base class's digits= / fmt= precision options;
    # passing them raises TypeError rather than being ignored.
    def to_markdown(self) -> str:  # type: ignore[override]
        r2 = (
            self.r_squared()
            if len(self._blocks) > 0
            else {"marginal": np.nan, "conditional": np.nan}
        )
        out = ["# Linear Mixed Model\n"]
        out.append(
            f"**Method:** {self._method.upper()}   "
            f"**Cov(random):** {self._cov_type}   "
            f"**N = {self.n_obs}, Groups = {self.n_groups}**\n"
        )
        out.append("## Fixed effects\n")
        out.append("| Variable | Coef. | Std. Err. | z | P>|z| |")
        out.append("|----------|------:|----------:|---:|-----:|")
        for var in self.fixed_effects.index:
            b = self.fixed_effects[var]
            se = self._se_fixed[var]
            z = b / se if se else float("nan")
            p = 2 * stats.norm.sf(abs(z)) if z == z else float("nan")
            out.append(f"| {var} | {b:.4f} | {se:.4f} | {z:.3f} | {p:.4f} |")
        out.append("\n## Variance components\n")
        out.append("| Component | Estimate |")
        out.append("|-----------|---------:|")
        for name, val in self.variance_components.items():
            out.append(f"| {name} | {val:.6f} |")
        out.append(
            f"\n**R² (marginal):** {r2['marginal']:.4f}  "
            f"**R² (conditional):** {r2['conditional']:.4f}  "
            f"**ICC:** {self.icc:.4f}  "
            f"**AIC:** {self.aic:.2f}  **BIC:** {self.bic:.2f}\n"
        )
        return "\n".join(out)

    # Own layout without the base class's digits= / fmt= precision options;
    # passing them raises TypeError rather than being ignored.
    def to_latex(  # type: ignore[override]
        self,
        *,
        caption: Optional[str] = None,
        label: Optional[str] = None,
    ) -> str:
        caption_text = caption or "Linear Mixed Model"
        lines = [
            r"\begin{table}[htbp]",
            r"\centering",
            rf"\caption{{{caption_text}}}",
            r"\begin{tabular}{lrrrr}",
            r"\toprule",
            r"Variable & Coef. & Std.\ Err. & $z$ & $P>|z|$ \\",
            r"\midrule",
        ]
        if label is not None:
            lines.insert(3, rf"\label{{{label}}}")
        for var in self.fixed_effects.index:
            b = self.fixed_effects[var]
            se = self._se_fixed[var]
            z = b / se if se else float("nan")
            p = 2 * stats.norm.sf(abs(z)) if z == z else float("nan")
            lines.append(f"{var} & {b:.4f} & {se:.4f} & {z:.3f} & {p:.4f} \\\\")
        lines.append(r"\midrule")
        lines.append(r"\multicolumn{5}{l}{\textit{Variance components}} \\")
        for name, val in self.variance_components.items():
            safe = name.replace("_", r"\_")
            lines.append(f"{safe} & \\multicolumn{{4}}{{r}}{{{val:.6f}}} \\\\")
        lines.append(r"\bottomrule")
        lines.append(
            rf"\multicolumn{{5}}{{l}}{{\footnotesize $N={self.n_obs}$, "
            rf"groups $={self.n_groups}$, "
            rf"LogL $={self.log_likelihood:.3f}$, AIC $={self.aic:.2f}$.}} \\"
        )
        lines.append(r"\end{tabular}")
        lines.append(r"\end{table}")
        return "\n".join(lines)

    def _repr_html_(self) -> str:
        r2 = (
            self.r_squared()
            if len(self._blocks) > 0
            else {"marginal": float("nan"), "conditional": float("nan")}
        )
        rows_fixed = "".join(
            f"<tr><td>{v}</td><td>{self.fixed_effects[v]:.4f}</td>"
            f"<td>{self._se_fixed[v]:.4f}</td>"
            f"<td>{self.fixed_effects[v] / self._se_fixed[v]:.3f}</td></tr>"
            for v in self.fixed_effects.index
        )
        rows_vc = "".join(
            f"<tr><td>{n}</td><td>{val:.6f}</td></tr>"
            for n, val in self.variance_components.items()
        )
        return (
            "<div style='font-family: monospace'>"
            f"<h4>Linear Mixed Model &mdash; {self._method.upper()} "
            f"(cov={self._cov_type})</h4>"
            f"<p>N = {self.n_obs}, groups = {self.n_groups}, "
            f"ICC = {self.icc:.4f}, "
            f"R² marginal = {r2['marginal']:.3f}, "
            f"R² conditional = {r2['conditional']:.3f}, "
            f"AIC = {self.aic:.2f}, BIC = {self.bic:.2f}</p>"
            "<table><thead><tr><th>Variable</th><th>Coef</th>"
            "<th>SE</th><th>z</th></tr></thead>"
            f"<tbody>{rows_fixed}</tbody></table>"
            "<table><thead><tr><th>Variance component</th>"
            "<th>Estimate</th></tr></thead>"
            f"<tbody>{rows_vc}</tbody></table>"
            "</div>"
        )

    def cite(self, format: str = "bibtex") -> str:
        return (
            "@book{mcculloch2008,\n"
            "  title   = {Generalized, Linear, and Mixed Models},\n"
            "  author  = {McCulloch, Charles E. and Searle, Shayle R. "
            "and Neuhaus, John M.},\n"
            "  edition = {2nd},\n"
            "  publisher = {Wiley},\n"
            "  year    = {2008}\n"
            "}\n"
            "@article{nakagawa2013,\n"
            "  author  = {Nakagawa, Shinichi and Schielzeth, Holger},\n"
            "  title   = {A general and simple method for obtaining R² from"
            " generalized linear mixed-effects models},\n"
            "  journal = {Methods in Ecology and Evolution},\n"
            "  volume  = {4},\n"
            "  year    = {2013},\n"
            "  pages   = {133--142}\n"
            "}\n"
        )

    def to_econometric_results(self) -> EconometricResults:
        params = self.fixed_effects
        se = (
            self._se_fixed
            if self._se_fixed is not None
            else pd.Series(np.nan, index=params.index)
        )
        model_info = {
            "model_type": "Mixed-effects LMM",
            "method": self._method,
            "cov_type": self._cov_type,
            "converged": self._converged,
            "vce": self._vce,
        }
        if self._vce != "oim":
            model_info["cluster"] = self._cluster
            model_info["n_clusters"] = self._n_clusters
        data_info = {
            "n_obs": self.n_obs,
            "n_groups": self.n_groups,
            "df_resid": self.n_obs - len(params),
            "dependent_var": self._y_name,
            "var_cov": self.vcov().to_numpy(),
            # z / chi2 inference, as the fit itself and Stata reports it
            "inference": "z",
        }
        diagnostics = {
            "log_likelihood": self.log_likelihood,
            "aic": self.aic,
            "bic": self.bic,
            "icc": self.icc,
            "variance_components": self.variance_components,
            "on_boundary": self.on_boundary,
        }
        if self._lr_test is not None:
            diagnostics["lr_test"] = self._lr_test
        return EconometricResults(
            params=params,
            std_errors=se,
            model_info=model_info,
            data_info=data_info,
            diagnostics=diagnostics,
        )

    # ------------------------------------------------------------------
    # Plot
    # ------------------------------------------------------------------

    def plot(
        self,
        kind: str = "caterpillar",
        variable: Optional[str] = None,
        **kwargs: Any,
    ) -> Any:
        """
        Quick diagnostic plots.

        ``kind='caterpillar'`` produces a forest plot of BLUPs with
        posterior-SE intervals (the lme4 standard) for a chosen random
        effect (default: intercept).  ``kind='residuals'`` plots the
        conditional residuals against fitted values.
        """
        import matplotlib.pyplot as plt  # local import: keep plotting optional

        if kind == "caterpillar":
            name = variable if variable is not None else self._random_names[0]
            if name not in self.random_effects.columns:
                raise ValueError(f"random effect {name!r} not in model")
            u = self.random_effects[name].copy().sort_values()
            se = (
                self._ranef_se[name].loc[u.index]
                if self._ranef_se is not None
                else pd.Series(np.nan, index=u.index)
            )

            fig, ax = plt.subplots(**{"figsize": (6, 0.2 * len(u) + 1), **kwargs})
            y_pos = np.arange(len(u))
            ax.errorbar(u.values, y_pos, xerr=1.96 * se.values, fmt="o", ms=3, lw=1)
            ax.axvline(0, color="black", linewidth=0.8, linestyle="--")
            ax.set_yticks(y_pos)
            ax.set_yticklabels([str(i) for i in u.index], fontsize=7)
            ax.set_xlabel(f"BLUP of {name}")
            ax.set_title(f"Caterpillar plot: random {name}")
            fig.tight_layout()
            return fig, ax

        if kind == "residuals":
            yhat = self.predict().values
            # predict() returns rows in data order; the blocks are grouped,
            # so the outcome is scattered back the same way.
            y_all = np.empty(yhat.size)
            for b in self._blocks:
                y_all[b.row_idx] = b.y
            resid = y_all - yhat
            fig, ax = plt.subplots(**{"figsize": (5, 4), **kwargs})
            ax.scatter(yhat, resid, s=10, alpha=0.6)
            ax.axhline(0, color="black", lw=0.8)
            ax.set_xlabel("Fitted values")
            ax.set_ylabel("Conditional residual")
            ax.set_title("Residuals vs fitted")
            fig.tight_layout()
            return fig, ax

        raise ValueError(f"unknown plot kind {kind!r}")


# ---------------------------------------------------------------------------
# Three-level nested random-intercept fit
# ---------------------------------------------------------------------------


@dataclass
class _ThreeLevelReduced:
    """
    Data summaries for the nested random-intercept likelihood.

    Within an outer cluster ``V = sigma2_e I + sigma2_c (+) 11' +
    sigma2_s 11'``.  Centring each inner cluster removes both random
    intercepts, leaving ``sigma2_e I`` on ``n - (number of inner
    clusters)`` contrasts (``U``).  What remains is one row per inner
    cluster, ``C_c = sqrt(n_c) * mean_c([X, e])``, with variance
    ``lambda_c = sigma2_e + n_c sigma2_c`` and a rank-one outer term
    ``sigma2_s a a'``, ``a_c = sqrt(n_c)``, handled in closed form by
    centring the rows at their ``1/lambda``-weighted outer mean.
    ``e = y - X beta0`` plays the role of ``y`` as in the two-level case.
    """

    C: np.ndarray  # (n_inner, p + 1)
    n_c: np.ndarray  # (n_inner,) inner-cluster sizes
    outer_start: np.ndarray  # (n_outer,) first inner cluster of each outer one
    outer_of: np.ndarray  # (n_inner,) outer index of each inner cluster
    U: np.ndarray  # (k, p + 1)
    beta0: np.ndarray
    n_total: int
    p: int


def _three_level_reduce(
    y: np.ndarray,
    X: np.ndarray,
    inner_code: np.ndarray,
    outer_of: np.ndarray,
    beta0: np.ndarray,
) -> _ThreeLevelReduced:
    """``inner_code`` labels rows 0..n_inner-1, ordered outer cluster first."""
    n, p = X.shape
    D = np.column_stack([X, y - X @ beta0])
    order = np.argsort(inner_code, kind="stable")
    D = D[order]
    n_c = np.bincount(inner_code)
    starts = np.concatenate([[0], np.cumsum(n_c)[:-1]])
    means = np.add.reduceat(D, starts, axis=0) / n_c[:, None]
    D_perp = D - np.repeat(means, n_c, axis=0)
    outer_start = np.flatnonzero(np.diff(outer_of, prepend=-1))
    return _ThreeLevelReduced(
        C=np.sqrt(n_c)[:, None] * means,
        n_c=n_c.astype(float),
        outer_start=outer_start,
        outer_of=outer_of,
        U=np.asarray(np.linalg.qr(D_perp, mode="r")),
        beta0=np.asarray(beta0, dtype=float),
        n_total=int(n),
        p=int(p),
    )


def _three_level_solve(
    red: _ThreeLevelReduced, sigma2_s: float, sigma2_c: float, sigma2_e: float
) -> Dict[str, Any]:
    """GLS pieces of the nested model at one set of variances."""
    p = red.p
    a = np.sqrt(red.n_c)
    w = 1.0 / (sigma2_e + red.n_c * sigma2_c)
    h = np.add.reduceat(w * red.n_c, red.outer_start)
    M = np.add.reduceat((w * a)[:, None] * red.C, red.outer_start, axis=0)
    M /= h[:, None]
    shrink = h / (1.0 + sigma2_s * h)
    # (Lambda + sigma2_s a a')^{-1} as a sum of two non-negative forms.
    T = np.vstack(
        [
            np.sqrt(w)[:, None] * (red.C - a[:, None] * M[red.outer_of]),
            np.sqrt(shrink)[:, None] * M,
            red.U / np.sqrt(sigma2_e),
        ]
    )
    F = T.T @ T
    XtVinvX = F[:p, :p]
    delta = np.linalg.solve(XtVinvX, F[:p, p])
    r = T[:, p] - T[:, :p] @ delta
    logdet_V = float(
        (red.n_total - len(red.n_c)) * np.log(sigma2_e)
        - np.sum(np.log(w))
        + np.sum(np.log1p(sigma2_s * h))
    )
    return {
        "XtVinvX": XtVinvX,
        "delta": delta,
        "quad": float(r @ r),
        "logdet_V": logdet_V,
        "a": a,
        "w": w,
        "h": h,
        "M": M,
        "shrink": shrink,
    }


def _three_level_nll(
    theta: np.ndarray,
    red: _ThreeLevelReduced,
    p_fixed: int,
    n_total: int,
    reml: bool,
) -> float:
    """
    Negative (RE)ML for a 3-level nested random-intercept model.

    theta layout = [log σ²_outer, log σ²_inner, log σ²_resid].
    """
    sigma2_s = float(np.exp(theta[0]))
    sigma2_c = float(np.exp(theta[1]))
    sigma2_e = float(np.exp(theta[2]))

    try:
        with np.errstate(all="ignore"):
            sol = _three_level_solve(red, sigma2_s, sigma2_c, sigma2_e)
    except np.linalg.LinAlgError:
        return 1e12

    nll = 0.5 * (sol["logdet_V"] + sol["quad"] + n_total * np.log(2 * np.pi))
    if reml:
        sign, logdet_xtvinvx = np.linalg.slogdet(sol["XtVinvX"])
        if sign <= 0:
            return 1e12
        nll += 0.5 * logdet_xtvinvx
        nll -= 0.5 * p_fixed * np.log(2 * np.pi)
    # A variance that under- or overflows leaves V singular or infinite.
    return float(nll) if np.isfinite(nll) else 1e12


def _fit_three_level_intercept(
    df: pd.DataFrame,
    *,
    y: str,
    x_fixed: Sequence[str],
    outer_col: str,
    inner_col: str,
    method: str,
    maxiter: int,
    tol: float,
    alpha: float,
) -> MixedResult:
    """Fit a school > class > student nested random-intercept LMM."""
    import warnings as _warnings

    fixed_names = ["_cons"] + list(x_fixed)
    random_names = ["_cons"]
    p_fixed = len(fixed_names)
    reml = method == "reml"

    # Rows grouped by outer cluster (first appearance, original row order);
    # inner clusters are numbered outer cluster first, sorted within it.
    y_raw = df[y].to_numpy(dtype=float)
    X_raw = df[["__intercept__"] + list(x_fixed)].to_numpy(dtype=float)
    outer_grouped = df.groupby(outer_col, sort=False)
    outer_code = outer_grouped.ngroup().to_numpy()
    n_outer = int(outer_grouped.ngroups)
    inner_raw = df[inner_col].to_numpy()
    try:
        inner_levels, inner_rank = np.unique(inner_raw, return_inverse=True)
    except TypeError:  # labels that do not sort against one another
        inner_rank, inner_levels = pd.factorize(inner_raw)
    pair = outer_code.astype(np.int64) * max(len(inner_levels), 1) + inner_rank
    pair_levels, inner_code = np.unique(pair, return_inverse=True)
    outer_of = (pair_levels // max(len(inner_levels), 1)).astype(np.intp)
    inner_label = inner_levels[pair_levels % max(len(inner_levels), 1)]
    n_inner_per_outer = np.bincount(outer_of, minlength=n_outer)
    singleton_outers = int(np.sum(n_inner_per_outer < 2))
    # An outer category with no rows (categorical key) has no inner cluster.
    outer_seen, outer_dense = np.unique(outer_of, return_inverse=True)

    order = np.argsort(outer_code, kind="stable")
    X_all = X_raw[order]
    y_all = y_raw[order]

    if singleton_outers > 0:
        _warnings.warn(
            f"three-level fit: {singleton_outers}/{n_outer} "
            f"outer groups ({outer_col!r}) contain only one inner group "
            f"({inner_col!r}); the within-outer / between-inner variance "
            "is not identified for those outer groups and may bias the "
            "estimates.",
            RuntimeWarning,
            stacklevel=2,
        )

    n_obs = len(df)
    # Starting values from OLS
    ols_beta, *_ = _lstsq(X_all, y_all, rcond=None)
    resid = y_all - X_all @ ols_beta
    s2_ols = float(np.var(resid, ddof=p_fixed))
    theta0 = np.array(
        [np.log(0.1 * s2_ols), np.log(0.1 * s2_ols), np.log(0.8 * s2_ols)]
    )

    red = _three_level_reduce(y_raw, X_raw, inner_code, outer_dense, ols_beta)

    res = minimize(
        _three_level_nll,
        theta0,
        args=(red, p_fixed, n_obs, reml),
        method="L-BFGS-B",
        options={"maxiter": maxiter, "ftol": tol, "gtol": tol},
    )

    def _crit3(th: np.ndarray) -> float:
        return _three_level_nll(th, red, p_fixed, n_obs, reml)

    # Finish with Newton steps, as the two-level path does: the quasi-Newton
    # search stops on its relative-change rule, which on a small outer
    # variance left the log likelihood 3e-8 below Stata's (kenya data).
    from .glmm import _newton_polish, _numerical_oim_cov

    x_pol, _ok = _newton_polish(_crit3, res.x, max_steps=25)
    f_pol = float(_crit3(x_pol))
    if f_pol < float(res.fun):
        res.x, res.fun = x_pol, f_pol
    # A variance whose maximum is at zero: the search on log variances only
    # approaches it, the criterion being flat there. Set it to zero, finish
    # the search over the other variances (the Newton steps above stall on
    # the flat direction), and keep the result when it is no worse.
    theta3 = np.asarray(res.x, dtype=float)
    boundary3 = False
    for k in range(2):
        if theta3[k] - theta3[2] < 2.0 * np.log(1e-2):  # sd below 1% of sd_e
            snapped = theta3.copy()
            snapped[k] = -np.inf
            free = np.isfinite(snapped)

            def _crit_free(
                th: np.ndarray, base: Any = snapped, at: Any = free
            ) -> float:
                full = base.copy()
                full[at] = th
                return _crit3(full)

            f_snap = float(_crit3(snapped))
            finished, _ = _newton_polish(_crit_free, snapped[free], max_steps=25)
            f_fin = float(_crit_free(finished))
            if f_fin < f_snap:
                snapped[free], f_snap = finished, f_fin
            if f_snap <= float(res.fun) + 1e-9 * max(abs(float(res.fun)), 1.0):
                theta3, boundary3 = snapped, True
                res.fun = f_snap
    res.x = theta3
    # Covariance of the log variances: inverse curvature of the profiled
    # criterion, as for two-level fits (Stata ``mixed`` e(V) block). None on
    # the boundary, where the information matrix is singular.
    theta_cov3 = None if boundary3 else _numerical_oim_cov(_crit3, theta3)
    sigma2_s = float(np.exp(res.x[0]))
    sigma2_c = float(np.exp(res.x[1]))
    sigma2_e = float(np.exp(res.x[2]))

    # Recompute GLS β and Cov(β) at the MLE, plus BLUPs.
    sol = _three_level_solve(red, sigma2_s, sigma2_c, sigma2_e)
    beta_hat = red.beta0 + sol["delta"]
    cov_beta = np.linalg.inv(sol["XtVinvX"])

    # BLUPs --------------------------------------------------------------
    # For random-intercept-only 3-level LMM the BLUPs are:
    #   û_school = σ²_s · 1' V_s⁻¹ r_s
    #   û_class  = σ²_c · 1' V_s⁻¹ r_s  (restricted to class indicator)
    # and 1_c' V_s⁻¹ r_s follows from the same centred / shrunk split of
    # the inner-cluster rows that the likelihood uses.
    a_c, w_c = sol["a"], sol["w"]
    v_c = red.C[:, p_fixed] - red.C[:, :p_fixed] @ sol["delta"]
    m_s = sol["M"][:, p_fixed] - sol["M"][:, :p_fixed] @ sol["delta"]
    outer_sum = m_s * sol["shrink"]
    inner_sum = a_c * w_c * (v_c - a_c * m_s[outer_dense]) + (
        red.n_c * w_c * (m_s / (1.0 + sigma2_s * sol["h"]))[outer_dense]
    )
    school_u = np.zeros(n_outer)
    school_u[outer_seen] = sigma2_s * outer_sum
    class_u = sigma2_c * inner_sum

    # BLUPs are keyed by the (outer, inner) pair: class ids commonly repeat
    # across schools (class 1, 2, ... in every school), and a key on the
    # inner label alone merged those classes and added the first school's
    # BLUP to all of them. The total innermost intercept (school + class)
    # is what predict() adds.
    outer_raw = df[outer_col].to_numpy()
    first_row = np.unique(outer_code, return_index=True)[1]
    outer_label_of = dict(
        zip(np.unique(outer_code).tolist(), outer_raw[first_row].tolist())
    )
    pair_keys: List[Any] = [
        (outer_label_of[int(o)], lab)
        for o, lab in zip(outer_of.tolist(), inner_label.tolist())
    ]
    total_u = class_u + school_u[outer_of]

    blup_dict = {key: np.array([u]) for key, u in zip(pair_keys, total_u)}
    random_effects_df = pd.DataFrame(
        {"_cons": total_u},
        index=pd.MultiIndex.from_tuples(pair_keys, names=[outer_col, inner_col]),
    )

    # Variance components ------------------------------------------------
    vc = {
        f"var(_cons|{outer_col})": sigma2_s,
        f"var(_cons|{inner_col})": sigma2_c,
        "var(Residual)": sigma2_e,
    }

    # Log-likelihood. R lme4::logLik and Stata mixed e(ll) report the fitted
    # criterion: REML for REML fits, ML for ML fits.
    nll = float(res.fun)
    ll_report = -nll

    total_var = sigma2_s + sigma2_c + sigma2_e
    icc_outer = sigma2_s / total_var if total_var > 0 else np.nan
    icc_inner = (sigma2_s + sigma2_c) / total_var if total_var > 0 else np.nan
    # Store the inner ICC (proportion of variance at or above the class
    # level) in the variance_components dict for transparency.
    vc[f"icc({outer_col})"] = icc_outer
    vc[f"icc({outer_col}+{inner_col})"] = icc_inner

    # Standard errors by the delta method on the log variances (the ICC
    # entries too); empty when the information is not positive definite.
    vc_se3: Dict[str, float] = {}
    if theta_cov3 is not None:
        s2 = np.array([sigma2_s, sigma2_c, sigma2_e])
        jac = np.zeros((5, 3))
        jac[[0, 1, 2], [0, 1, 2]] = s2  # d var / d log var
        for row, k in ((3, 1), (4, 2)):
            rho = s2[:k].sum() / total_var
            jac[row] = s2 * ((np.arange(3) < k) - rho) / total_var
        se3 = np.sqrt(np.clip(np.einsum("ij,jk,ik->i", jac, theta_cov3, jac), 0, None))
        vc_se3 = dict(zip(vc, (float(v) for v in se3)))

    # Package the fit as a MixedResult with _blocks tailored for predict/R².
    # The ``_G`` slot is normally a q×q random-effect covariance; in the
    # three-level path we store a marker NaN matrix so downstream code
    # doesn't mistake it for a genuine single-level G.
    # One block per inner cluster, keyed like the BLUPs, so that
    # predict(data=None) adds the conditional (school + class) intercept.
    blocks_proxy: List[_GroupBlock] = []
    pair_order = np.argsort(inner_code, kind="stable")
    pair_bounds = np.concatenate([[0], np.cumsum(np.bincount(inner_code))])
    for c, key in enumerate(pair_keys):
        rows = pair_order[pair_bounds[c] : pair_bounds[c + 1]]
        blocks_proxy.append(
            _GroupBlock(
                key=key,
                y=y_raw[rows],
                X=np.asfortranarray(X_raw[rows]),
                Z=np.ones((rows.size, 1)),
                n=int(rows.size),
                row_idx=rows,
            )
        )

    return MixedResult(
        fixed_effects=pd.Series(beta_hat, index=fixed_names),
        random_effects=random_effects_df,
        variance_components=vc,
        blups=blup_dict,
        n_obs=n_obs,
        n_groups=len(pair_keys),
        icc=icc_outer,
        log_likelihood=ll_report,
        _se_fixed=pd.Series(np.sqrt(np.diag(cov_beta)), index=fixed_names),
        _cov_fixed=cov_beta,
        # The three-level path has no single q×q random-effect matrix;
        # expose the *total* between-cluster variance (σ²_s + σ²_c) so
        # Nakagawa-Schielzeth R² still has something to work with, while
        # flagging the synthetic nature through ``_cov_type``.
        _G=np.array([[sigma2_s + sigma2_c]]),
        _sigma2=sigma2_e,
        _blocks=blocks_proxy,
        _group_cols=[outer_col, inner_col],
        _fixed_names=fixed_names,
        _random_names=random_names,
        _x_fixed=list(x_fixed),
        _x_random=[],
        _y_name=y,
        _method=method,
        _cov_type="three-level-nested",
        _converged=boundary3 or bool(res.success) or lmm_certified(_crit3, res.x),
        on_boundary=boundary3,
        variance_components_se=vc_se3,
        _theta_cov=theta_cov3,
        _alpha=alpha,
        _n_cov_params=3,
        _lr_test=None,
        _ranef_se=None,
        _row_labels=df.index,
    )


# ---------------------------------------------------------------------------
# Core negative log-likelihood
# ---------------------------------------------------------------------------


def _profiled_nll(
    theta: np.ndarray,
    blocks: "Sequence[_GroupBlock] | _LMMReduced",
    p_fixed: int,
    q_random: int,
    n_total: int,
    reml: bool,
    cov_type: str,
) -> float:
    """
    Negative (RE)ML log-likelihood profiled over β.

    ``blocks`` is either the per-group blocks or their reduced form
    (:func:`_lmm_reduce_blocks`).  Callers that evaluate the criterion
    repeatedly should reduce once and pass the result: each evaluation is
    then a batched q×q factorisation per group instead of an n_j×n_j one.
    """
    red = blocks if isinstance(blocks, _LMMReduced) else _lmm_reduce_blocks(blocks)
    n_cov_pars = _n_cov_params(q_random, cov_type)
    G = _unpack_G(theta[:n_cov_pars], q_random, cov_type)
    sigma2 = float(np.exp(theta[n_cov_pars]))
    return _nll_at(G, sigma2, red, p_fixed, n_total, reml)


def _nll_at(
    G: np.ndarray,
    sigma2: float,
    red: _LMMReduced,
    p_fixed: int,
    n_total: int,
    reml: bool,
) -> float:
    """The profiled criterion at a given ``(G, sigma2)``; ``G`` may be singular."""
    # GLS β̂(θ), log|V| and the residual quadratic form in one pass.
    try:
        with np.errstate(all="ignore"):
            sol = _lmm_solve(red, G, sigma2)
    except np.linalg.LinAlgError:
        return 1e12

    nll = 0.5 * (sol.logdet_V + sol.quad + n_total * np.log(2 * np.pi))

    if reml:
        sign, logdet_xtvinvx = np.linalg.slogdet(sol.XtVinvX)
        if sign <= 0:
            return 1e12
        nll += 0.5 * logdet_xtvinvx
        nll -= 0.5 * p_fixed * np.log(2 * np.pi)

    # A variance that under- or overflows leaves V singular or infinite.
    return float(nll) if np.isfinite(nll) else 1e12


# ---------------------------------------------------------------------------
# Maximum on the boundary of the covariance parameter space
# ---------------------------------------------------------------------------


def _raw_cholesky(phi: np.ndarray, q: int) -> np.ndarray:
    """Lower-triangular ``L`` from its row-wise entries, diagonal *not* logged."""
    L = np.zeros((q, q))
    L[np.tril_indices(q)] = phi
    return L


def _singular_G_polish(
    x_log: np.ndarray,
    f_cur: float,
    polish_ok: bool,
    nll_at: Any,
    q: int,
) -> "Optional[Tuple[np.ndarray, float, float, bool, Optional[np.ndarray]]]":
    """Finish an unstructured-``G`` fit whose maximum has a singular ``G``.

    ``x_log`` is the optimum in the working parameterisation (Cholesky
    factor with a logged diagonal, then ``log sigma2``).  There a singular
    ``G`` sits at minus infinity, so a fit heading for one is stopped short
    by the optimiser's tolerance.  With the diagonal entered directly,
    ``G = L L'`` is positive semi-definite for every real ``L`` and a zero
    diagonal entry is an interior point at which the criterion is smooth
    (it is even in that entry), so Newton steps converge to it.

    Only attempted when the Newton finish did not certify the optimum or a
    conditional standard deviation ``L_ii`` is below 1% of the marginal one
    (a correlation beyond 0.99995 for two random effects); ordinary fits
    return ``None`` at the cost of a ``q x q`` product.

    Returns ``(G, sigma2, nll, on_boundary, x_log_new)`` when the criterion
    was lowered, else ``None``.  ``x_log_new`` is the solution in the
    working parameterisation when it is interior, ``None`` on the boundary.
    """
    from .glmm import _newton_polish

    n_cov = q * (q + 1) // 2
    tril = np.tril_indices(q)
    diag_pos = np.flatnonzero(tril[0] == tril[1])
    phi0 = np.array(x_log[:n_cov], dtype=float)
    phi0[diag_pos] = np.exp(phi0[diag_pos])
    log_s2 = float(x_log[n_cov])

    L0 = _raw_cholesky(phi0, q)
    sd = np.sqrt(np.einsum("ij,ij->i", L0, L0))
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(sd > 0, np.abs(np.diag(L0)) / sd, 0.0)
    # The first diagonal entry is a marginal standard deviation: a random
    # intercept variance going to zero is reached exponentially fast in the
    # log parameterisation and needs no help.
    near = ratio[1:] < 1e-2
    if polish_ok and not near.any():
        return None

    def crit(par: np.ndarray) -> float:
        L = _raw_cholesky(par[:n_cov], q)
        return float(nll_at(L @ L.T, float(np.exp(par[n_cov]))))

    starts = []
    snap = np.concatenate([[False], ratio[1:] < 5e-2])
    if snap.any():
        phi_s = phi0.copy()
        phi_s[diag_pos[snap]] = 0.0
        starts.append(np.concatenate([phi_s, [log_s2]]))
    starts.append(np.concatenate([phi0, [log_s2]]))

    best: Optional[np.ndarray] = None
    best_f = float(f_cur)
    for start in starts:
        par, ok = _newton_polish(crit, start, max_steps=25)
        f_par = crit(par)
        if ok and np.isfinite(f_par) and f_par < best_f:
            best, best_f = par, f_par
            break
    if best is None:
        return None

    L = _raw_cholesky(best[:n_cov], q)
    sd = np.sqrt(np.einsum("ij,ij->i", L, L))
    d = np.abs(np.diag(L))
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(sd > 0, d / sd, 0.0)
    tiny = ratio < 1e-4
    on_boundary = bool(tiny.any())
    if on_boundary:
        # Newton leaves a boundary entry at rounding distance from zero;
        # the criterion is flat to second order there, so set it exactly.
        L_snap = L.copy()
        L_snap[np.flatnonzero(tiny), np.flatnonzero(tiny)] = 0.0
        f_snap = float(nll_at(L_snap @ L_snap.T, float(np.exp(best[n_cov]))))
        if np.isfinite(f_snap) and f_snap <= best_f + 1e-12 * max(abs(best_f), 1.0):
            L, best_f = L_snap, min(best_f, f_snap)
        return L @ L.T, float(np.exp(best[n_cov])), best_f, True, None

    # Interior after all: hand the point back in the working coordinates
    # (flipping the sign of a column of L leaves G unchanged).
    signs = np.where(np.diag(L) < 0, -1.0, 1.0)
    L = L * signs[None, :]
    x_new = np.concatenate([L[tril], [best[n_cov]]])
    x_new[diag_pos] = np.log(x_new[diag_pos])
    return L @ L.T, float(np.exp(best[n_cov])), best_f, False, x_new


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


@records_call("mixed")
@formula_interface
@records_options(
    "crossed",
    "noconstant",
    "residuals",
    "residuals_by",
    "residual_covariates",
    "dfmethod",
)
def mixed(
    data: pd.DataFrame,
    y: str,
    x_fixed: Optional[Sequence[str]] = None,
    group: "str | Sequence[str] | None" = None,
    x_random: "Sequence[str] | Dict[str, Sequence[str]] | None" = None,
    cov_type: "str | Dict[str, str]" = "unstructured",
    method: Literal["reml", "ml"] = "reml",
    maxiter: int = 1000,
    tol: float = 1e-9,
    alpha: float = 0.05,
    vce: Literal["oim", "robust", "cluster"] = "oim",
    cluster: Optional[str] = None,
    crossed: bool = False,
    noconstant: "bool | Sequence[str]" = False,
    residuals: Literal[
        "independent",
        "exchangeable",
        "ar1",
        "ar",
        "ma",
        "banded",
        "toeplitz",
        "exponential",
        "unstructured",
    ] = "independent",
    residuals_time: Optional[str] = None,
    residuals_by: Optional[str] = None,
    dfmethod: Optional[Literal["kroger", "kroger_firstorder"]] = None,
    residuals_order: Optional[int] = None,
    residual_covariates: Optional[Sequence[str]] = None,
) -> MixedResult:
    """
    Fit a linear mixed-effects model.

    Parameters
    ----------
    data
        Long-format panel / grouped data.
    y
        Dependent variable column, or an lme4 formula that replaces
        ``x_fixed``, ``group``, ``x_random``, ``cov_type``, ``crossed`` and
        ``noconstant``: ``sp.mixed(df, "y ~ x + C(f) + (1 + x | g)")``, also
        ``sp.mixed("y ~ ...", data=df)``.  The fixed part takes factors,
        interactions and transformations; the random part ``(x | g)``
        (correlated), ``(x || g)`` (independent), ``(0 + x | g)``,
        ``(1 | a/b)`` and ``(1 | a:b)`` with numeric columns as slopes.
        Several grouping factors are fitted as nested levels when their
        labels nest in the data, else as crossed.
    x_fixed
        Fixed-effect regressors (intercept is added automatically).
    group
        Grouping variable.  Pass a list like ``["school", "class"]`` to
        estimate a three-level nested model — the innermost level is
        used as the cluster for the random slopes/intercept; the outer
        levels enter as additional random-intercept blocks.
    x_random
        Random-slope variables.  ``None`` ⇒ random intercept only.
    cov_type
        Parameterisation of the random-effect covariance matrix *G*:
        ``'unstructured'`` (default), ``'diagonal'``, or ``'identity'``.
    method
        ``'reml'`` (default) or ``'ml'``.
    maxiter, tol, alpha
        Optimiser controls and inference significance level.  The defaults
        use a tight likelihood tolerance so REML variance components and ICC
        agree with R ``lme4`` / Stata ``mixed`` on parity fixtures.
    vce
        ``'oim'`` (default): inverse observed information, Stata
        ``vce(oim)``.  ``'robust'``: cluster-robust sandwich clustered on
        ``group``, Stata ``vce(robust)``.  ``'cluster'``: clustered on the
        column ``cluster``, Stata ``vce(cluster clustvar)``.  The robust
        forms need ``method='ml'`` (the REML criterion is not a sum over
        clusters; Stata refuses it too); they apply to the fixed effects
        and to ``variance_components_se``.  With several nested levels the
        default cluster is the highest one, and residual structures are
        allowed.  Crossed factors have no highest level, so they need
        ``cluster=``.
    cluster
        Cluster column for ``vce='cluster'`` (passing it with the default
        ``vce`` selects ``'cluster'``).  Every group must lie within one
        cluster.
    crossed
        ``False`` (default): the columns in ``group`` are nested, outermost
        first, and any number of levels may be given.  ``True``: each
        column is a separate crossed factor with its own random effects
        (Stata ``|| _all: R.a || b:``, lme4 ``(1|a) + (1|b)``).  A random
        interaction is a further column holding the combined key.
    noconstant
        Drop the random intercept: ``True`` at the innermost level (Stata
        ``|| id:, noconstant``), or a list of level names.  With
        ``noconstant=True`` and no slopes, the innermost level only defines
        the blocks of the residual covariance (a marginal model).
    residuals
        Level-1 residual covariance within the innermost groups (Stata
        ``residuals()``): ``'independent'`` (default); ``'exchangeable'``;
        ``'ar1'`` (correlation ``rho ** |t - s|``); ``'ar'`` and ``'ma'``
        of order ``residuals_order``; ``'toeplitz'`` (one covariance per
        lag up to ``residuals_order``, all observed lags by default);
        ``'exponential'`` (``rho ** |t - s|`` for real-valued times, rho
        in (0, 1)); ``'banded'`` (one variance per time value and free
        covariances within the first ``residuals_order`` off-diagonals, all
        by default); ``'unstructured'`` (every pair of times free).  All
        but the first two need ``residuals_time``; ``'ar1'``, ``'ar'``,
        ``'ma'`` and ``'toeplitz'`` need integer times.  The variance
        reported is that of the error, not of the innovation.  MA
        coefficients are reported in their invertible form; Stata can
        stop at another root with the same likelihood and the same
        correlations.
    residuals_time
        Time column of the residual structure (Stata ``t()``).
    residuals_by
        Column whose levels get separate residual parameters (Stata
        ``by()``); with ``residuals='independent'`` this is level-1
        heteroskedasticity, R ``nlme`` ``weights=varIdent(form=~1|by)``.
    dfmethod
        ``None`` (default): z statistics.  ``'kroger'``: Kenward-Roger
        small-sample inference, Stata ``dfmethod(kroger)``, R ``pbkrtest``;
        needs ``method='reml'``.  The standard errors become the
        adjusted ones (Stata ``e(V_df)``), ``res.df`` holds the degrees of
        freedom and p-values / intervals use the t distribution.
        ``'kroger_firstorder'`` drops the second-derivative term of the
        adjusted covariance, as Stata does: the same numbers except with
        the correlation-type residual structures (``'ar1'``, ``'ar'``,
        ``'ma'``, ``'exponential'``), whose covariance is not linear in
        its parameters.  The degrees of freedom are unaffected.
    residuals_order
        Order of ``'ar'`` / ``'ma'`` (default 1), number of free lags of
        ``'toeplitz'`` or free bands of ``'banded'``.
    residual_covariates
        Covariates of the error standard deviation:
        ``ln sd(e_it) = g0 + z_it'g``, estimated jointly with the rest and
        reported as ``lnsigma(_cons)`` and ``lnsigma(<column>)``.  R
        ``nlme`` ``weights = varExp(form = ~z)`` (``varComb`` for several).
        Combines with random effects and the scalar-variance residual
        structures, whose correlations then describe ``e_it / sd(e_it)``.

    Notes
    -----
    ``x_random`` and ``cov_type`` may also be dicts keyed by grouping
    level, e.g. ``group=["school", "id"], x_random={"school": ["t"],
    "id": ["t"]}``; a plain list applies to the innermost level.  Models
    beyond the two-level and three-level random-intercept layouts
    (crossed factors, slopes with several levels, residual structures,
    ``dfmethod``) are fitted by a general penalised-least-squares engine;
    the variance components are then named ``var(<term>|<level>)``.

    Returns
    -------
    MixedResult

    Examples
    --------
    Random-intercept model on simulated grouped data:

    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(42)
    >>> g = np.repeat(np.arange(30), 10)
    >>> x = rng.normal(size=300)
    >>> y = 2.0 + 0.5 * x + rng.normal(0, 1.0, 30)[g] + rng.normal(0, 0.5, 300)
    >>> df = pd.DataFrame({"y": y, "x": x, "school": g})
    >>> res = sp.mixed(df, y="y", x_fixed=["x"], group="school")
    >>> print(round(float(res.fixed_effects["x"]), 2))  # truth 0.5
    0.51
    >>> print(round(res.icc, 2))  # share of variance at the school level
    0.8

    Add a random slope for ``x``:

    >>> res2 = sp.mixed(df, y="y", x_fixed=["x"], group="school",
    ...                 x_random=["x"])
    >>> type(res2).__name__
    'MixedResult'

    The same model from a formula, with a factor in the fixed part:

    >>> df["f"] = np.tile(["a", "b"], 150)
    >>> res4 = sp.mixed(df, "y ~ x + C(f) + (1 + x | school)")
    >>> list(res4.params.index)
    ['_cons', 'C(f)[T.b]', 'x']

    Let the error variance depend on ``x`` (the truth is constant):

    >>> res3 = sp.mixed(df, y="y", x_fixed=["x"], group="school",
    ...                 method="ml", residual_covariates=["x"])
    >>> abs(res3.variance_components["lnsigma(x)"]) < 0.1
    True

    References
    ----------
    kenward1997small
    """
    require_column_call("mixed", x_fixed, group)
    x_fixed, group = cast(Sequence[str], x_fixed), cast("str | Sequence[str]", group)
    if method not in ("reml", "ml"):
        raise ValueError("method must be 'reml' or 'ml'")
    if cluster is not None and vce == "oim":
        vce = "cluster"
    if vce not in ("oim", "robust", "cluster"):
        raise ValueError(f"vce must be 'oim', 'robust' or 'cluster', got {vce!r}")
    if vce == "cluster" and cluster is None:
        raise ValueError("vce='cluster' needs the cluster= column")
    if vce != "oim" and method != "ml":
        raise MethodIncompatibility(
            f"sp.mixed: vce={vce!r} needs method='ml'; the REML criterion is "
            "not a sum of cluster contributions (Stata: 'REML not supported "
            "with robust variance estimation').",
            recovery_hint="Pass method='ml' with vce='robust' / 'cluster'.",
        )
    if not isinstance(cov_type, dict) and cov_type not in (
        "unstructured",
        "diagonal",
        "identity",
    ):
        raise ValueError(
            "cov_type must be 'unstructured', 'diagonal' or 'identity', "
            f"got {cov_type!r}"
        )

    group_cols = _as_str_list(group)
    kind, residuals_order = check_residual_options(residuals, residuals_order)
    resid_cov = _as_str_list(residual_covariates)
    if dfmethod not in (None, "kroger", "kroger_firstorder"):
        raise MethodIncompatibility(
            "sp.mixed: dfmethod must be None, 'kroger' or 'kroger_firstorder', "
            f"got {dfmethod!r}",
            recovery_hint="Use dfmethod='kroger' (Kenward-Roger) or leave it None.",
        )
    if dfmethod is not None and method != "reml":
        raise MethodIncompatibility(
            f"sp.mixed: dfmethod={dfmethod!r} needs method='reml' (Stata and R "
            "pbkrtest define Kenward-Roger for REML fits only).",
            recovery_hint="Pass method='reml'.",
        )
    general = (
        crossed
        or noconstant is not False
        or kind != "independent"
        or residuals_by is not None
        or bool(resid_cov)
        or dfmethod is not None
        or len(group_cols) > 2
        or isinstance(x_random, dict)
        or isinstance(cov_type, dict)
        or (len(group_cols) == 2 and (bool(x_random) or vce != "oim"))
    )
    if general:
        if dfmethod is not None and resid_cov:
            raise MethodIncompatibility(
                "sp.mixed: dfmethod='kroger' is not available with "
                "residual_covariates=.",
                recovery_hint="Use dfmethod=None (large-sample z inference).",
            )
        if crossed and len(group_cols) < 2:
            raise MethodIncompatibility(
                "sp.mixed: crossed=True needs two or more group columns"
            )
        from ..core.utils import refuse_label_columns as _refuse
        from ._lmm_spec import fit_mixed_general

        if isinstance(x_random, dict):
            slope_cols = sorted({c for v in x_random.values() for c in v})
        else:
            slope_cols = list(x_random or [])
        _refuse(data, list(x_fixed) + slope_cols + resid_cov, function="mixed")
        extra_g = [c for c in (residuals_time, residuals_by, cluster) if c is not None]
        dfg = _prepare_frame(
            data, y, list(x_fixed) + resid_cov, group_cols + extra_g, slope_cols
        )
        return cast(
            MixedResult,
            fit_mixed_general(
                dfg,
                y,
                _independent_regressors(dfg, x_fixed, "mixed"),
                group_cols,
                x_random,
                cov_type,
                noconstant,
                crossed,
                kind,
                residuals_time,
                residuals_by,
                method,
                maxiter,
                alpha,
                dfmethod,
                residuals_order,
                resid_cov,
                vce,
                cluster,
            ),
        )
    if len(group_cols) > 2:
        raise ValueError(
            "mixed() supports up to two nested grouping levels; deeper hierarchies "
            "must be flattened into a single cluster key first."
        )
    x_fixed = list(x_fixed)
    x_random_cols: List[str] = list(x_random) if x_random is not None else []
    from ..core.utils import refuse_label_columns

    refuse_label_columns(data, x_fixed + x_random_cols, function="mixed")
    extra = [cluster] if cluster is not None and cluster not in group_cols else []
    df = _prepare_frame(data, y, x_fixed, group_cols + extra, x_random_cols)
    x_fixed = _independent_regressors(df, x_fixed, "mixed")

    # Dispatch to the dedicated three-level nested routine when the user
    # passes ``group=[outer, inner]``.  Random slopes are not currently
    # supported through this path — for slopes at the innermost level
    # collapse the nested key yourself and pass a single group.
    if len(group_cols) == 2:
        if x_random_cols:
            raise NotImplementedError(
                "three-level models currently support random intercepts only; "
                "collapse the inner cluster into a unique key and pass "
                "group=<that key> if you need innermost-level random slopes."
            )
        return _fit_three_level_intercept(
            df,
            y=y,
            x_fixed=x_fixed,
            outer_col=group_cols[0],
            inner_col=group_cols[1],
            method=method,
            maxiter=maxiter,
            tol=tol,
            alpha=alpha,
        )

    if not isinstance(cov_type, str):  # dicts are routed to the general engine
        raise MethodIncompatibility(
            "sp.mixed: a per-level cov_type dict needs the general engine (internal)."
        )
    group_fit_col = group_cols[0]

    blocks, fixed_names, random_names = _group_blocks(
        df, y, x_fixed, x_random_cols, group_fit_col
    )

    p_fixed = 1 + len(x_fixed)
    q_random = 1 + len(x_random_cols)
    n_obs = len(df)
    n_groups = len(blocks)
    n_cov_pars = _n_cov_params(q_random, cov_type)

    # Starting values: pooled OLS residuals inform sigma².
    X_all = np.vstack([b.X for b in blocks])
    y_all = np.concatenate([b.y for b in blocks])
    ols_beta, *_ = _lstsq(X_all, y_all, rcond=None)
    s2_ols = float(np.var(y_all - X_all @ ols_beta, ddof=max(1, p_fixed)))

    theta_cov0 = _initial_theta(q_random, cov_type, s2_init=0.1 * s2_ols)
    theta0 = np.concatenate([theta_cov0, [np.log(max(0.9 * s2_ols, 1e-6))]])

    reml = method == "reml"

    # The criterion depends on the data only through per-group
    # cross-products; form them once.
    red = _lmm_reduce(
        y_all,
        X_all,
        np.vstack([b.Z for b in blocks]),
        np.array([b.n for b in blocks], dtype=np.intp),
        ols_beta,
    )

    res = minimize(
        _profiled_nll,
        theta0,
        args=(red, p_fixed, q_random, n_obs, reml, cov_type),
        method="L-BFGS-B",
        options={"maxiter": maxiter, "ftol": tol, "gtol": tol},
    )
    converged = bool(res.success)

    # L-BFGS-B stops on a *relative* change of the criterion, which on a
    # (RE)ML deviance of order 10^3 leaves the variance components ~1e-6
    # from the optimum (the ICC of a balanced one-way layout missed the
    # closed-form ANOVA/REML value by 1.0e-6).  Finish with Newton steps on
    # the numerical gradient / Hessian, as the GLMM path does.
    from .glmm import _newton_polish

    def _crit(th: np.ndarray) -> float:
        return _profiled_nll(th, red, p_fixed, q_random, n_obs, reml, cov_type)

    x_pol, polish_ok = _newton_polish(_crit, res.x)
    f_pol = float(_crit(x_pol))
    if f_pol <= float(res.fun):
        res.x, res.fun = x_pol, f_pol
    if polish_ok:
        converged = True

    # Extract solution ------------------------------------------------------
    G_hat = _unpack_G(res.x[:n_cov_pars], q_random, cov_type)
    sigma2_hat = float(np.exp(res.x[n_cov_pars]))

    # A maximum with a singular G (a random slope perfectly correlated with
    # the intercept) cannot be represented with a log Cholesky diagonal:
    # the quasi-Newton search creeps along the ridge towards it and stops
    # on its relative-change rule, and the Newton finish above declines to
    # step because the Hessian is not positive definite there.  Finish
    # those fits in a parameterisation that contains the boundary.
    def _nll_G(G: np.ndarray, s2: float) -> float:
        return _nll_at(G, s2, red, p_fixed, n_obs, reml)

    def _boundary_finish(polished: bool) -> bool:
        nonlocal G_hat, sigma2_hat, converged
        if not (cov_type == "unstructured" and q_random >= 2):
            return False
        bdry = _singular_G_polish(
            np.asarray(res.x, dtype=float), float(res.fun), polished, _nll_G, q_random
        )
        if bdry is None:
            return False
        G_hat, sigma2_hat, f_bdry, at_bdry, x_log = bdry
        res.fun = f_bdry
        converged = True
        if x_log is not None:
            res.x = x_log
        return bool(at_bdry)

    on_boundary = _boundary_finish(polish_ok)

    # A Newton finish that stops for want of progress on a noisy Hessian
    # reports success; certify the stopping point by its Newton decrement
    # and, failing that, restart from it with a central-difference gradient
    # in a parameterisation that contains the boundary (``_lmm_optim``).
    # Certified fits skip this, so their numbers are unchanged.
    if not on_boundary and not lmm_certified(_crit, res.x):
        fin = lmm_bounded_finish(_nll_G, res.x, q_random, cov_type, maxiter)
        if fin is not None:
            G_hat, sigma2_hat, res.fun = fin.G, fin.sigma2, fin.fun
            on_boundary = fin.on_boundary
            if fin.x_log is not None:
                res.x = fin.x_log
                x_pol, polish_ok = _newton_polish(_crit, res.x)
                f_pol = float(_crit(x_pol))
                if f_pol <= float(res.fun):
                    res.x, res.fun = x_pol, f_pol
                    G_hat = _unpack_G(res.x[:n_cov_pars], q_random, cov_type)
                    sigma2_hat = float(np.exp(res.x[n_cov_pars]))
                on_boundary = _boundary_finish(polish_ok)
        converged = on_boundary or lmm_certified(_crit, res.x)
        if not converged:
            import warnings as _warnings

            from ..exceptions import ConvergenceWarning

            _warnings.warn(
                "sp.mixed: the optimiser stopped where the gradient of the "
                "profiled likelihood is not negligible (Newton decrement "
                "above 1e-9 |ll|); estimates may be short of the maximum. "
                "Try rescaling y or the regressors, or a simpler cov_type.",
                ConvergenceWarning,
                stacklevel=2,
            )

    # A variance whose maximum is zero is approached only asymptotically in
    # the log parameterisation: the search stops at ~1e-9 (Stata ``mixed``
    # at 2.8e-8 on the same fit, ``xtreg, mle`` at exactly 0).  Put such
    # variances on the boundary when the criterion says the maximum is there.
    snap = lmm_snap_zero_variances(_nll_G, G_hat, sigma2_hat, float(res.fun))
    if snap is not None:
        G_hat, sigma2_hat, res.fun = snap
        on_boundary = True
        converged = True

    # GLS β and Cov(β) at the MLE
    sol = _lmm_solve(red, G_hat, sigma2_hat)
    XtVinvX = sol.XtVinvX
    beta_hat = red.beta0 + sol.delta
    cov_beta = np.linalg.inv(XtVinvX)
    se_beta = np.sqrt(np.diag(cov_beta))

    fixed_effects = pd.Series(beta_hat, index=fixed_names)
    se_fixed = pd.Series(se_beta, index=fixed_names)

    # BLUPs and posterior SEs -----------------------------------------------
    # In the rotated coordinates Z_j' V_j^{-1} = R_j' W_j^{-1} Q_j', so with
    # B_j = L_j^{-1} R_j and T_j = L_j^{-1} Q_j' [X_j, e_j]:
    #   Z'V^{-1}r = B' (T_e - T_X delta),  Z'V^{-1}Z = B'B,  Z'V^{-1}X = B'T_X.
    B = np.linalg.solve(sol.L, red.R)
    Bt = np.swapaxes(B, 1, 2)
    T_X = sol.T[:, :, :p_fixed]
    resid_rot = sol.T[:, :, p_fixed] - T_X @ sol.delta
    u_all = (Bt @ resid_rot[:, :, None])[:, :, 0] @ G_hat.T
    # Conditional variance:
    #   Var(u|y) = G - G Z' V^{-1} Z G + G Z' V^{-1} X Cov(β) X' V^{-1} Z G
    ZtVinvX = Bt @ T_X
    cond_var = (
        G_hat
        - G_hat @ (Bt @ B) @ G_hat
        + G_hat @ (ZtVinvX @ cov_beta @ np.swapaxes(ZtVinvX, 1, 2)) @ G_hat
    )
    # Numerical PSD cleanup.
    cond_var = 0.5 * (cond_var + np.swapaxes(cond_var, 1, 2))
    diag_q = np.arange(q_random)
    ranef_sd = np.sqrt(np.clip(cond_var[:, diag_q, diag_q], 0.0, None))

    keys: List[Any] = [b.key for b in blocks]
    blup_dict: Dict[Any, np.ndarray] = {
        key: u_all[j].copy() for j, key in enumerate(keys)
    }
    # Row dicts keyed by name, as before, so a repeated random-effect name
    # collapses the same way.
    blup_rows = [dict(zip(random_names, u)) for u in u_all]
    ranef_se_rows = [dict(zip(random_names, sd)) for sd in ranef_sd]

    random_effects_df = pd.DataFrame(blup_rows, index=keys)
    random_effects_df.index.name = group_fit_col
    ranef_se_df = pd.DataFrame(ranef_se_rows, index=keys)
    ranef_se_df.index.name = group_fit_col

    # Variance components ----------------------------------------------------
    vc: Dict[str, float] = {}
    for i, name in enumerate(random_names):
        vc[f"var({name})"] = float(G_hat[i, i])
    if cov_type == "unstructured" and q_random >= 2:
        for i in range(q_random):
            for j in range(i):
                denom = np.sqrt(G_hat[i, i] * G_hat[j, j])
                corr = G_hat[i, j] / denom if denom > 0 else np.nan
                vc[f"cov({random_names[j]},{random_names[i]})"] = float(G_hat[i, j])
                vc[f"corr({random_names[j]},{random_names[i]})"] = float(corr)
    vc["var(Residual)"] = sigma2_hat
    # Standard errors: the profiled criterion has the same curvature in the
    # covariance parameters as the full likelihood (the Schur complement of
    # the fixed-effect block), so its inverse Hessian is their covariance.
    from ._core import variance_component_se
    from .glmm import _numerical_oim_cov

    # On the boundary the information matrix is singular: no standard
    # errors for the variance components (Stata prints "." there too).
    theta_oim = (
        None
        if on_boundary
        else _numerical_oim_cov(_crit, np.asarray(res.x, dtype=float))
    )
    vc_se_arr = (
        None
        if on_boundary
        else variance_component_se(
            res.x,
            theta_oim,
            q_random,
            cov_type,
            lambda tail: [float(np.exp(tail[0]))],
        )
    )
    vc_se: Dict[str, float] = (
        {} if vc_se_arr is None else dict(zip(vc, (float(v) for v in vc_se_arr)))
    )

    # Cluster-robust sandwich (Stata ``mixed, vce(robust)``) ------------------
    n_clusters: Optional[int] = None
    if vce != "oim":
        from ._lmm_robust import lmm_sandwich

        codes = (
            _cluster_codes(df, blocks, cast(str, cluster)) if vce == "cluster" else None
        )
        V_beta, V_theta, n_clusters = lmm_sandwich(
            blocks,
            beta_hat,
            G_hat,
            sigma2_hat,
            None if on_boundary else np.asarray(res.x, dtype=float),
            cov_type,
            codes,
            theta_cov=theta_oim,
        )
        if n_clusters < 2:
            raise MethodIncompatibility(
                f"sp.mixed: vce={vce!r} needs at least two clusters, got "
                f"{n_clusters}.",
                recovery_hint="Use vce='oim' or a coarser cluster variable.",
            )
        se_fixed = pd.Series(np.sqrt(np.diag(V_beta)), index=fixed_names)
        cov_beta = V_beta
        rob_se = variance_component_se(
            res.x, V_theta, q_random, cov_type, lambda tail: [float(np.exp(tail[0]))]
        )
        vc_se = {} if rob_se is None else dict(zip(vc, (float(v) for v in rob_se)))

    # (Three-level nesting is handled by a dedicated routine; see
    # ``_fit_three_level_intercept`` earlier in the dispatcher.)

    # Log-likelihood --------------------------------------------------------
    # R lme4::logLik and Stata mixed e(ll) report the fitted criterion:
    # REML for REML fits, ML for ML fits.
    nll_opt = float(res.fun)
    ll_report = -nll_opt

    # ICC -----------------------------------------------------------------
    sigma2_u0 = float(G_hat[0, 0])
    icc = (
        sigma2_u0 / (sigma2_u0 + sigma2_hat) if (sigma2_u0 + sigma2_hat) > 0 else np.nan
    )

    # LR test vs. the linear model, as Stata mixed reports it ----------------
    # Both criteria on the fit's own basis: ML against the OLS likelihood,
    # REML against the OLS restricted likelihood. One variance parameter
    # sits on the boundary under the null, so the reference is the 50:50
    # mixture chibar2(01); with more, Stata refers chi2(k) and calls the
    # test conservative. (Until 1.40.2 the REML version compared the ML
    # likelihood at the REML estimates, and the p-value was chi2(1) for
    # one parameter: twice Stata's.)
    resid_ols = y_all - X_all @ ols_beta
    rss_ols = float(np.sum(resid_ols**2))
    if reml:
        dof_ols = n_obs - p_fixed
        _, logdet_xtx = np.linalg.slogdet(X_all.T @ X_all)
        ll_ols = -0.5 * (
            dof_ols * np.log(2 * np.pi * rss_ols / dof_ols) + dof_ols + logdet_xtx
        )
    else:
        ll_ols = -0.5 * n_obs * (np.log(2 * np.pi * rss_ols / n_obs) + 1)
    chi2 = max(2.0 * (ll_report - ll_ols), 0.0)
    if on_boundary and not np.any(G_hat):
        # every variance is zero: the fit is the linear model itself, and
        # the difference above is rounding (Stata: chibar2 = 0, p = 1)
        chi2 = 0.0
    chibar = n_cov_pars == 1
    if chi2 <= 0:
        p_lr = 1.0
    elif chibar:
        p_lr = float(0.5 * stats.chi2.sf(chi2, 1))
    else:
        p_lr = float(stats.chi2.sf(chi2, n_cov_pars))
    lr_test: Optional[Dict[str, Any]] = {
        "chi2": chi2,
        "df": float(n_cov_pars),
        "p": p_lr,
        "distribution": "chibar2(01)" if chibar else f"chi2({n_cov_pars})",
        "basis": "reml" if reml else "ml",
    }
    if vce != "oim":
        # A pseudolikelihood: Stata prints no LR test vs. the linear model
        # after vce(robust) and lrtest refuses such fits.
        lr_test = None

    return MixedResult(
        fixed_effects=fixed_effects,
        random_effects=random_effects_df,
        variance_components=vc,
        blups=blup_dict,
        n_obs=n_obs,
        n_groups=n_groups,
        icc=icc,
        log_likelihood=ll_report,
        _se_fixed=se_fixed,
        _cov_fixed=cov_beta,
        _G=G_hat,
        _sigma2=sigma2_hat,
        _blocks=blocks,
        _group_cols=[group_fit_col],
        _fixed_names=fixed_names,
        _random_names=random_names,
        _x_fixed=x_fixed,
        _x_random=x_random_cols,
        _y_name=y,
        _method=method,
        _cov_type=cov_type,
        _converged=converged,
        _alpha=alpha,
        _n_cov_params=n_cov_pars + 1,  # + residual variance
        variance_components_se=vc_se,
        _lr_test=lr_test,
        _ranef_se=ranef_se_df,
        _row_labels=df.index,
        _vce=vce,
        _n_clusters=n_clusters,
        _cluster=(
            cluster
            if vce == "cluster"
            else (group_fit_col if vce == "robust" else None)
        ),
        on_boundary=bool(on_boundary),
    )


def _cluster_codes(
    df: pd.DataFrame, blocks: Sequence[_GroupBlock], cluster: str
) -> np.ndarray:
    """Integer cluster code of each group; every group in one cluster."""
    values = df[cluster].to_numpy()
    codes_all, _ = pd.factorize(values)
    out: np.ndarray = np.empty(len(blocks), dtype=np.intp)
    for j, b in enumerate(blocks):
        c = np.unique(codes_all[b.row_idx])
        if c.size != 1:
            raise MethodIncompatibility(
                f"sp.mixed: group {b.key!r} spans {c.size} values of the "
                f"cluster column {cluster!r}; the groups must be nested within "
                "the clusters (Stata: 'highest-level groups are not nested "
                "within clusters').",
                recovery_hint="Cluster on the group variable or a coarser one.",
            )
        out[j] = c[0]
    # Contiguous codes over the clusters that contain a group.
    _, out = np.unique(out, return_inverse=True)
    return np.asarray(out, dtype=np.intp)


__all__ = ["mixed", "MixedResult"]
