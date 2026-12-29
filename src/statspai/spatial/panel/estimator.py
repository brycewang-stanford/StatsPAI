"""Spatial panel data estimators — SAR / SEM / SDM with entity fixed effects.

Balanced panel:  ``y_it = ρ W y_it + X_it β + μ_i + ε_it`` (SAR-FE)
               ``y_it = X_it β + μ_i + u_it;  u_it = λ W u_it + ε_it`` (SEM-FE)
               ``y_it = ρ W y_it + X_it β + W X_it θ + μ_i + ε_it`` (SDM-FE)

Within-transform removes ``μ_i``; concentrated ML on the demeaned variables
gives ρ (or λ), β, σ². Log-determinant is ``T * log|I_N − ρ W|`` (small-N
eigenvalue path).

Two-way fixed effects (``effects='twoways'``) demean along both dimensions.
Random effects (``effects="re"``) are fitted by full maximum likelihood
in ``_re.py``, the model of Stata ``spxtregress, re``.

References
----------
Elhorst, J.P. (2014). *Spatial Econometrics: From Cross-Sectional Data to
  Spatial Panels*. Springer.
Lee, L.-F. & Yu, J. (2010). "Estimation of spatial autoregressive panel
  data models with fixed effects." *JoE*, 154(2), 165-185.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Literal, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from ..._aliases import accepts_aliases, accepts_formula_first
from ..._result_serialize import ResultProtocolMixin
from ...core._call_record import records_call
from ...core._collinear import drop_collinear, independent_columns
from ...core._linalg import lstsq as _lstsq
from ...exceptions import ConvergenceFailure, MethodIncompatibility
from ..models.ml import _coerce_W

EffectKind = Literal["fe", "twoways", "re", "pooled"]
ModelKind = Literal["sar", "sem", "sdm", "sac", "linear"]


# --------------------------------------------------------------------- #
#  Balanced-panel reshaping
# --------------------------------------------------------------------- #


def _balanced_panel_matrix(
    data: pd.DataFrame, entity: str, time: str, var: str
) -> np.ndarray:
    """Return (N, T) matrix: rows = entities (sorted), columns = time (sorted)."""
    pivot = data.pivot(index=entity, columns=time, values=var)
    if pivot.isna().any().any():
        raise ValueError(
            "Panel is unbalanced — every (entity, time) cell must be present."
        )
    return np.asarray(pivot.to_numpy(dtype=float), dtype=float)


def _within_transform(arr: np.ndarray, effects: EffectKind) -> np.ndarray:
    """Demean an (N, T) array within entities (and within time if twoways).

    Two-way: y_tilde = y_it - y_bar_i - y_bar_t + y_bar  (all from original arr).
    """
    if effects == "twoways":
        return np.asarray(
            arr
            - arr.mean(axis=1, keepdims=True)
            - arr.mean(axis=0, keepdims=True)
            + arr.mean(),
            dtype=float,
        )
    return np.asarray(arr - arr.mean(axis=1, keepdims=True), dtype=float)


# --------------------------------------------------------------------- #
#  Result dataclass
# --------------------------------------------------------------------- #


@dataclass
class SpatialPanelResult(ResultProtocolMixin):
    params: pd.Series  # [x1, x2, …, ρ or λ]
    std_errors: pd.Series
    model: ModelKind
    effects: EffectKind
    spatial_param: str  # "rho" or "lambda"
    spatial_param_value: float
    sigma2: float
    log_likelihood: float
    residuals: np.ndarray  # (N, T)
    N: int
    T: int
    #: ``effects="re"``: ``sigma_u``, ``sigma_e`` and their standard errors
    variance_components: Dict[str, float] = field(default_factory=dict)
    #: ``"ar1"`` when the remainder errors are serially correlated
    serial: Optional[str] = None
    #: spatial structure of the random effects
    unit_effects: Optional[str] = None
    #: covariance matrix of ``params`` (random-effects and pooled models)
    vcov: Optional[pd.DataFrame] = None

    def summary(self) -> str:
        lines = [
            f"Spatial Panel ({self.model.upper()}, {self.effects})",
            "-" * 50,
            f"Entities N : {self.N}",
            f"Periods  T : {self.T}",
            f"NT         : {self.N * self.T}",
            f"σ²         : {self.sigma2: .6f}",
            f"LogLik     : {self.log_likelihood: .4f}",
            "",
            "Coefficients:",
        ]
        for name in self.params.index:
            coef = self.params[name]
            se = self.std_errors[name]
            t = coef / se if se and np.isfinite(se) and se > 0 else np.nan
            lines.append(f"  {name:<15s}  {coef: .4f}   (se={se: .4f}, t={t: .3f})")
        comp = self.variance_components
        if comp:
            lines += ["", "Variance components:"]
            for name in ("sigma_u", "sigma_e", "phi"):
                if name in comp:
                    lines.append(
                        f"  {name:<15s}  {comp[name]: .4f}   "
                        f"(se={comp.get('se_' + name, np.nan): .4f})"
                    )
        if self.serial is not None:
            lines.append("psi: first-order serial correlation of the errors")
        return "\n".join(lines)

    def __repr__(self) -> str:
        return self.summary()


# --------------------------------------------------------------------- #
#  Main entry point
# --------------------------------------------------------------------- #


@records_call("spatial_panel")
@accepts_formula_first()
@accepts_aliases(id="entity")
def spatial_panel(
    data: pd.DataFrame,
    formula: str,
    entity: str,
    time: str,
    W: Any,
    model: ModelKind = "sar",
    effects: EffectKind = "fe",
    row_normalize: bool = True,
    vce: str = "information",
    twoways_lag: str = "splm",
    serial: Optional[Literal["ar1"]] = None,
    unit_effects: Literal["independent", "kkp", "general"] = "independent",
    W_error: Any = None,
) -> SpatialPanelResult:
    """Fit a spatial panel model by maximum likelihood.

    Fixed effects by concentrated likelihood; random effects, pooled models
    and first-order serial correlation of the errors by full likelihood.

    Parameters
    ----------
    data : pd.DataFrame
        Long-format panel; must be balanced.
    formula : str
        ``"y ~ x1 + x2"``. With fixed effects the constant is absorbed;
        random-effects and pooled models have one, and ``"y ~ 1"`` is then
        a model with nothing else.
    entity, time : str
        Column names identifying entity and time dimensions.
    W : sparse matrix, ndarray, or :class:`statspai.spatial.weights.W`
        N × N spatial weights matrix aligned with ``sorted(data[entity].unique())``.
    model : {"sar", "sem", "sdm", "sac", "linear"}
        ``"sac"`` (spatial lag and spatial error) and ``"linear"`` (no
        spatial term, to test against) need ``effects="re"`` or
        ``"pooled"``.
    effects : {"fe", "twoways", "re", "pooled"}
        ``"fe"`` = entity FE only. ``"twoways"`` = entity + time demeaning.
        ``"re"`` = random unit effects ``c_i ~ N(0, sigma_u^2)`` by full
        maximum likelihood with a constant, as Stata ``spxtregress, re``
        (``dvarlag`` = SAR, ``errorlag`` = SEM, both = SAC, ``dvarlag`` +
        ``ivarlag`` = SDM): estimates and OIM standard errors equal Stata
        18 to 1e-6. ``vce`` and ``twoways_lag`` do not apply; the standard
        deviations ``sigma_u`` / ``sigma_e`` and their SEs are in
        ``result.variance_components``. Stata's ``dvarlag`` coefficient
        is ``rho`` here and its ``errorlag`` coefficient ``lambda``.
        ``"pooled"`` = no unit effects.
    row_normalize : bool, default True
        Row-standardise ``W``.
    vce : {"information", "oim", "gls"}, default "information"
        ``"information"``: inverse of the analytic information matrix of
        ``(sigma^2, rho, beta)`` evaluated at the estimates, as
        ``splm::spml(model = "within")`` reports. ``"oim"``: inverse of the
        observed (analytic) Hessian of the full log-likelihood -- the
        ``vce(oim)`` default of Stata's ``xsmle``. The two differ in the
        ``rho``-``rho`` term (expected ``tr(WA'WA)`` + ``beta'X'(WA)'WAX beta``
        against observed ``(Wy)'(Wy)``) and so in every SE.
        Random-effects and pooled models use the observed information of
        all parameters for either value. ``"gls"`` (``effects="pooled"``,
        or ``"re"`` with ``serial``) gives the slopes the generalised
        least-squares covariance at the estimated ``rho``, ``lambda``,
        ``psi`` and ``phi``, the default of ``splm::spreml``. It treats
        these as known, which understates the standard errors of the slopes
        in a model with a spatial lag.
    twoways_lag : {"splm", "within"}, default "splm"
        Spatial lag regressor of SAR / SDM under ``effects="twoways"``
        (ignored otherwise: under entity effects the two coincide).
        ``"splm"``: ``W (Q y)``, the lag of the two-way demeaned ``y``, as
        ``splm::spml`` computes it (and as ``xsmle``'s log-likelihood
        evaluator does). ``"within"``: ``Q (W y)``, the two-way within
        transform of the lag, which is what the concentrated likelihood of
        the model with unit and time dummies (Lee & Yu 2010, eq. 21, the
        "direct approach") contains. For a row-standardised ``W`` the two
        differ by a per-period constant ``(1/N) 1' W Q y_t`` unless ``W``
        is also column-stochastic, so ``"splm"``'s SSE carries an extra
        ``rho^2 N sum_t m_t^2`` term. Both are direct-approach estimators
        with an O(1/N) bias in ``rho`` that does not vanish as ``T`` grows
        (see ``docs/dev/campaign_phase3``). ``"within"`` supports
        ``vce="oim"`` only.
    serial : {None, "ar1"}, default None
        ``"ar1"``: the remainder errors follow ``v_t = psi v_{t-1} + a_t``
        within each unit (``effects="re"`` or ``"pooled"``). In a panel
        with serial correlation the random-effects model without it takes
        persistence for unit effects, and its standard errors are too
        small. ``splm::spreml`` names: ``model="sem"`` with
        ``effects="re"`` is ``"semsrre"``, with ``"pooled"`` ``"semsr"``;
        ``model="linear"`` gives ``"srre"`` and ``"sr"``; ``"sar"`` /
        ``"sac"`` add ``lag=TRUE``. Without ``serial`` the names lose
        ``sr``.
    unit_effects : {"independent", "kkp", "general"}, default "independent"
        Spatial structure of the random effects when the errors have one
        (``model="sem"`` / ``"sac"``). ``"independent"``: none
        (Anselin-Baltagi). ``"kkp"``: the same ``lambda`` as the remainder
        errors (Kapoor, Kelejian and Prucha; ``"sem2re"`` and
        ``"sem2srre"``). ``"general"``: a second parameter ``lambda_u``
        (``"semgre"``), which contains the other two.
    W_error : optional
        Weights of the spatial error when they differ from ``W``
        (``effects="re"`` / ``"pooled"``), as ``w2`` of ``spreml``.

    Returns
    -------
    SpatialPanelResult
        ``params`` / ``std_errors`` indexed ``[x..., rho]`` (``[x..., W_x...,
        rho]`` for SDM, ``[x..., lambda]`` for SEM), ``sigma2 = e'e / NT``
        and the full log-likelihood. Random-effects and pooled models start
        with ``const``, add ``psi`` for serial correlation, and report
        ``sigma_u``, ``sigma_e`` (standard deviation of the innovation
        ``a_t``) and ``phi = sigma_u^2 / sigma_e^2`` with standard errors in
        ``variance_components``; ``sigma2`` is then ``sigma_e^2``.

    Notes
    -----
    A variance of the unit effects estimated at zero is reported as zero with
    a warning, and the other standard errors are those of the pooled model.

    References
    ----------
    [@elhorst2014spatial], [@lee2010estimation], [@millo2014maximum],
    [@baltagi2007testing], [@kapoor2007panel], [@baltagi2013generalized].

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> N, T = 8, 6
    >>> W = np.zeros((N, N))  # ring contiguity weights
    >>> for i in range(N):
    ...     W[i, (i - 1) % N] = 1.0
    ...     W[i, (i + 1) % N] = 1.0
    >>> rows = []
    >>> for i in range(N):
    ...     fe = rng.normal()
    ...     for t in range(T):
    ...         x = rng.normal()
    ...         y = fe + 0.5 * x + rng.normal(0, 0.3)
    ...         rows.append({"id": i, "year": t, "y": y, "x": x})
    >>> df = pd.DataFrame(rows)
    >>> res = sp.spatial_panel(
    ...     df, "y ~ x", entity="id", time="year", W=W, model="sar",
    ... )
    >>> res.spatial_param
    'rho'
    >>> (res.N, res.T)
    (8, 6)
    >>> bool(np.isfinite(res.params["x"]))
    True

    Random effects, spatial errors and serial correlation together:

    >>> full = sp.spatial_panel(
    ...     df, "y ~ x", entity="id", time="year", W=W, model="sem",
    ...     effects="re", serial="ar1",
    ... )
    >>> list(full.params.index)
    ['const', 'x', 'lambda', 'psi']
    """
    if twoways_lag not in ("splm", "within"):
        raise MethodIncompatibility(
            f"twoways_lag must be 'splm' or 'within'; got {twoways_lag!r}"
        )
    if (
        twoways_lag == "within"
        and effects == "twoways"
        and model != "sem"
        and vce != "oim"
    ):
        raise MethodIncompatibility(
            "twoways_lag='within' is implemented with vce='oim' only; the "
            "expected information of splm assumes the W(Qy) lag",
            recovery_hint=(
                "Use vce='oim' with twoways_lag='within', or twoways_lag='splm'."
            ),
        )
    if vce not in ("information", "oim", "gls"):
        raise MethodIncompatibility(
            f"vce must be 'information', 'oim' or 'gls'; got {vce!r}"
        )
    if model not in ("sar", "sem", "sdm", "sac", "linear"):
        raise MethodIncompatibility(
            f"model must be 'sar', 'sem', 'sdm', 'sac' or 'linear'; got {model!r}",
            recovery_hint="Pick one of the five spatial specifications.",
        )
    if effects not in ("fe", "twoways", "re", "pooled"):
        raise MethodIncompatibility(
            f"effects must be 'fe', 'twoways', 're' or 'pooled'; got {effects!r}",
            recovery_hint="Use 'fe' (within), 'twoways', 're' (random effects) "
            "or 'pooled' (no unit effects).",
        )
    if serial not in (None, "ar1"):
        raise MethodIncompatibility(
            f"serial must be None or 'ar1'; got {serial!r}",
            recovery_hint="Use serial='ar1' for first-order serial correlation.",
        )
    if unit_effects not in ("independent", "kkp", "general"):
        raise MethodIncompatibility(
            "unit_effects must be 'independent', 'kkp' or 'general'; got "
            f"{unit_effects!r}",
            recovery_hint="Use 'independent' unless the unit effects are "
            "spatially correlated themselves.",
        )
    if unit_effects != "independent" and not (
        effects == "re" and model in ("sem", "sac")
    ):
        raise MethodIncompatibility(
            f"unit_effects={unit_effects!r} needs effects='re' and a spatial "
            "error (model='sem' or 'sac').",
            recovery_hint="Pass effects='re', model='sem'.",
        )
    by_likelihood = effects in ("re", "pooled")
    if model in ("sac", "linear") and not by_likelihood:
        raise MethodIncompatibility(
            f"model={model!r} is implemented with effects='re' or 'pooled' only.",
            recovery_hint="Pass effects='re' / 'pooled', or use model='sar' / 'sem'."
            + (" sp.panel fits the non-spatial model." if model == "linear" else ""),
        )
    if not by_likelihood and (serial, W_error, vce == "gls") != (None, None, False):
        raise MethodIncompatibility(
            "serial=, W_error= and vce='gls' need effects='re' or 'pooled'.",
            recovery_hint="The within transform does not remove serial "
            "correlation; use effects='re' with serial='ar1'.",
        )
    if W_error is not None and model not in ("sem", "sac"):
        raise MethodIncompatibility(
            "W_error= needs a spatial error (model='sem' or 'sac').",
            recovery_hint="Use model='sac' for a lag and an error.",
        )
    if "~" not in formula:
        raise ValueError("formula must be of the form 'y ~ x1 + x2'")
    dep, indep_str = [s.strip() for s in formula.split("~", 1)]
    indep = [v.strip() for v in indep_str.split("+") if v.strip()]
    if by_likelihood:
        indep = [v for v in indep if v != "1"]  # the constant is always there

    entities = sorted(data[entity].unique())
    times = sorted(data[time].unique())
    N = len(entities)
    T = len(times)

    # (N, T) matrices for dependent + each independent
    Y = _balanced_panel_matrix(data, entity, time, dep)
    X_mats = [_balanced_panel_matrix(data, entity, time, v) for v in indep]
    # A dependent regressor left X'X singular: the slopes came back as zero or
    # 1e18 and the spatial parameter was that of another model.
    if len(indep) > 1:
        _, _, _, kept = drop_collinear(
            np.column_stack([np.ones(N * T)] + [x.ravel() for x in X_mats]),
            ["const"] + indep,
            "spatial_panel",
        )
        indep = [indep[j - 1] for j in kept[1:]]
        X_mats = [X_mats[j - 1] for j in kept[1:]]

    M = _coerce_W(W, n_expected=N, row_normalize=row_normalize)
    if M.shape != (N, N):
        raise ValueError(f"W shape {M.shape} does not match N entities = {N}")

    own_engine = (
        effects == "pooled"
        or serial is not None
        or unit_effects != "independent"
        or model == "linear"
        or W_error is not None
        or (by_likelihood and vce == "gls")
    )
    if own_engine:
        from ._serial import fit_serial_panel

        Wd = M.toarray()
        We = Wd
        if W_error is not None:
            We = _coerce_W(W_error, n_expected=N, row_normalize=row_normalize).toarray()
        fit = fit_serial_panel(
            Y,
            X_mats,
            list(indep),
            Wd,
            We,
            model,
            serial=serial is not None,
            re="none" if effects == "pooled" else unit_effects,
            vce="gls" if vce == "gls" else "oim",
        )
        params = pd.Series(fit["params"], index=fit["names"])
        lag_name = next((v for v in ("rho", "lambda") if v in params.index), "none")
        return SpatialPanelResult(
            params=params,
            std_errors=pd.Series(fit["se"], index=fit["names"]),
            model=model,
            effects=effects,
            spatial_param=lag_name,
            spatial_param_value=float(params.get(lag_name, 0.0)),
            sigma2=fit["sigma2"],
            log_likelihood=fit["loglik"],
            residuals=fit["residuals"],
            N=N,
            T=T,
            variance_components=fit["components"],
            serial=serial,
            unit_effects=unit_effects if effects == "re" else None,
            vcov=pd.DataFrame(fit["vcov"], index=fit["names"], columns=fit["names"]),
        )

    if effects == "re":
        from ._re import fit_re

        fit = fit_re(Y, X_mats, list(indep), M.toarray(), model)
        lag_name = "rho" if model != "sem" else "lambda"
        return SpatialPanelResult(
            params=pd.Series(fit["params"], index=fit["names"]),
            std_errors=pd.Series(fit["se"], index=fit["names"]),
            model=model,
            effects=effects,
            spatial_param=lag_name,
            spatial_param_value=fit["rho"] if model != "sem" else fit["lambda"],
            sigma2=fit["sigma_e"] ** 2,
            log_likelihood=fit["loglik"],
            residuals=fit["residuals"],
            N=N,
            T=T,
            variance_components={
                k: fit[k] for k in ("sigma_u", "sigma_e", "se_sigma_u", "se_sigma_e")
            },
        )

    # Within transform
    Y_w = _within_transform(Y, effects)
    X_w = [_within_transform(x, effects) for x in X_mats]

    # Stack to NT vectors / matrix
    X_stack = np.column_stack([x.flatten(order="F") for x in X_w])

    if model == "sdm":
        # Append the within transform of W @ X (lag each period's raw X, then
        # demean like any other regressor). Lagging the demeaned X instead
        # is the same thing under entity effects but not under two-way
        # effects, where W does not commute with the cross-sectional
        # demeaning unless W is also column-stochastic.
        WX_mats = [_within_transform(np.asarray(M @ x), effects) for x in X_mats]
        WX_stack = np.column_stack([x.flatten(order="F") for x in WX_mats])
        X_stack = np.column_stack([X_stack, WX_stack])
        indep_names = list(indep) + [f"W_{v}" for v in indep]
    else:
        indep_names = list(indep)

    # A regressor the within transform wipes out (time-invariant under
    # entity effects, or a pure time trend under two-way effects) used to
    # surface as a bare LinAlgError from inv(X'X).
    scale = (
        np.sqrt(
            np.sum(np.column_stack([x.flatten(order="F") for x in X_mats]) ** 2, axis=0)
        )
        if X_mats
        else np.zeros(0)
    )
    col_norm = np.sqrt(np.sum(X_stack**2, axis=0))
    ref = np.concatenate([scale, scale]) if model == "sdm" else scale
    absorbed = [
        nm
        for nm, cn, r in zip(indep_names, col_norm, ref)
        if not cn > 1e-10 * max(r, 1e-300)
    ]
    if absorbed:
        raise MethodIncompatibility(
            f"spatial_panel(effects={effects!r}): {absorbed} do not vary "
            "within the fixed effects and are absorbed by them.",
            recovery_hint="Drop the absorbed regressors, or use effects='re'.",
            diagnostics={"absorbed": absorbed, "effects": effects},
        )
    if len(independent_columns(X_stack, indep_names)[0]) < len(indep_names):
        raise MethodIncompatibility(
            f"spatial_panel(effects={effects!r}, model={model!r}): the regressors "
            "are collinear once the fixed effects are removed.",
            recovery_hint="Drop a regressor that is another one plus a unit or "
            "period constant (or, with model='sdm', whose spatial lag is).",
        )

    W_dense = M.toarray()
    eigvals = np.real(np.linalg.eigvals(W_dense))
    # Admissible interval of spdep/splm ``jacobianSetup(method = "eigen")``:
    # (1 / min eigenvalue, 1 / max eigenvalue).
    lo = 1.0 / float(eigvals.min())
    hi = 1.0 / float(eigvals.max())
    span = hi - lo
    lo, hi = lo + 1e-10 * span, hi - 1e-10 * span

    def _apply_spatial(rho_or_lam: float, target: np.ndarray) -> np.ndarray:
        """Apply (I - θ W) to each period column of an (N, T) matrix."""
        # target is (N, T); premultiply by (I - θ W)
        out = target - rho_or_lam * (W_dense @ target)
        return np.asarray(out, dtype=float)

    def _ldet(theta: float) -> float:
        return float(np.sum(np.log(np.abs(1 - theta * eigvals))))

    def _maximise(neg_ll: Any, score: Any) -> float:
        """Maximise the concentrated log-likelihood.

        A bounded Brent search locates the maximum, but on a flat likelihood
        a value search cannot resolve the maximiser beyond ~sqrt(eps)
        relative (splm's ``stats::optimize`` has the same limit). The root
        of the analytic concentrated score is then polished with ``brentq``,
        which pins the maximiser to machine precision.
        """
        from scipy.optimize import brentq

        opt = minimize_scalar(
            neg_ll,
            bounds=(lo, hi),
            method="bounded",
            options={"xatol": 1e-12, "maxiter": 2000},
        )
        if not opt.success:
            raise ConvergenceFailure(
                f"spatial panel ML did not converge: {opt.message}"
            )
        x = float(opt.x)
        if min(x - lo, hi - x) < 1e-6 * span:
            import warnings

            warnings.warn(
                "spatial parameter on the boundary of its admissible interval; "
                "results should not be used",
                RuntimeWarning,
                stacklevel=3,
            )
            return x
        delta = 1e-4 * span
        a_, b_ = max(lo, x - delta), min(hi, x + delta)
        sa, sb = score(a_), score(b_)
        if np.sign(sa) != np.sign(sb):
            x = float(
                brentq(
                    score, a_, b_, xtol=1e-15, rtol=4 * np.finfo(float).eps, maxiter=500
                )
            )
        return x

    NT = N * T
    if model in ("sar", "sdm"):
        XtX_inv = np.linalg.inv(X_stack.T @ X_stack)

        if effects == "twoways" and twoways_lag == "within":
            WY_w = _within_transform(W_dense @ Y, effects)
        else:
            WY_w = W_dense @ Y_w

        def _lagged(rho: float) -> np.ndarray:
            return np.asarray(Y_w - rho * WY_w, dtype=float)

        def neg_ll(rho: float) -> float:
            Y_star = _lagged(rho)
            y_star_vec = Y_star.flatten(order="F")
            beta = XtX_inv @ (X_stack.T @ y_star_vec)
            e = y_star_vec - X_stack @ beta
            sigma2 = float(e @ e) / NT
            if sigma2 <= 0:
                return 1e20
            # log |I - ρ W| = sum log|1 - ρ λ_i|; panel brings factor T
            return float(
                -(
                    -NT / 2 * np.log(2 * np.pi * sigma2)
                    + T * _ldet(rho)
                    - (e @ e) / (2 * sigma2)
                )
            )

        wy_vec = WY_w.flatten(order="F")

        def score(rho: float) -> float:
            # d/drho of the concentrated log-likelihood; by the envelope
            # theorem dSSE/drho = -2 e'(Wy) with beta profiled out.
            y_star_vec = _lagged(rho).flatten(order="F")
            e = y_star_vec - X_stack @ (XtX_inv @ (X_stack.T @ y_star_vec))
            sse = float(e @ e)
            return NT * float(e @ wy_vec) / sse - T * float(
                np.sum(eigvals / (1 - rho * eigvals))
            )

        rho_hat = _maximise(neg_ll, score)
        Y_star = _lagged(rho_hat)
        y_star_vec = Y_star.flatten(order="F")
        beta = XtX_inv @ (X_stack.T @ y_star_vec)
        e = y_star_vec - X_stack @ beta
        sigma2 = float(e @ e) / NT
        # Asymptotic variance from the analytic information matrix of
        # (sigma^2, rho, beta) -- the matrix ``splm``'s ``splaglm`` inverts
        # (Elhorst 2014, Lee & Yu 2010). The (beta, rho) block is not zero,
        # so beta's variance must come from the joint inverse.
        WA = W_dense @ np.linalg.inv(np.eye(N) - rho_hat * W_dense)
        p = X_stack.shape[1]
        X3 = X_stack.reshape((N, T, p), order="F")  # [i, t, j]
        WAX = np.einsum("ik,ktj->itj", WA, X3).reshape((NT, p), order="F")
        xWAx = X_stack.T @ WAX
        xWAWAx = WAX.T @ WAX
        trWA = float(np.trace(WA))
        V_rr = T * (float(np.trace(WA @ WA)) + float(np.sum(WA * WA)))
        V_rr += float(beta @ xWAWAx @ beta) / sigma2
        info = np.zeros((p + 2, p + 2))
        info[0, 0] = NT / (2 * sigma2**2)
        info[0, 1] = info[1, 0] = T * trWA / sigma2
        info[1, 1] = V_rr
        cross = (xWAx @ beta) / sigma2
        info[1, 2:] = cross
        info[2:, 1] = cross
        info[2:, 2:] = (X_stack.T @ X_stack) / sigma2
        if vce == "oim":
            # Negative observed Hessian of the full log-likelihood in
            # (sigma^2, rho, beta); e = (I - rho W) y - X beta.
            Wy = wy_vec
            info = np.zeros((p + 2, p + 2))
            info[0, 0] = -NT / (2 * sigma2**2) + float(e @ e) / sigma2**3
            info[0, 1] = info[1, 0] = float(Wy @ e) / sigma2**2
            info[0, 2:] = info[2:, 0] = (X_stack.T @ e) / sigma2**2
            info[1, 1] = T * float(np.trace(WA @ WA)) + float(Wy @ Wy) / sigma2
            info[1, 2:] = info[2:, 1] = (X_stack.T @ Wy) / sigma2
            info[2:, 2:] = (X_stack.T @ X_stack) / sigma2
        avar = np.linalg.inv(info)
        se_beta = np.sqrt(np.diag(avar)[2:])
        se_rho = float(np.sqrt(avar[1, 1]))
        spatial_name = "rho"
        spatial_value = rho_hat
        loglik = -float(neg_ll(rho_hat))

    else:  # SEM-FE: (I - λW) premultiplied to both sides

        def _filtered(lam: float) -> Tuple[np.ndarray, np.ndarray]:
            y_s = _apply_spatial(lam, Y_w).flatten(order="F")
            X_s = np.column_stack(
                [_apply_spatial(lam, x).flatten(order="F") for x in X_w]
            )
            return y_s, X_s

        def neg_ll_sem(lam: float) -> float:
            y_star_vec, X_star_stack = _filtered(lam)
            beta, *_ = _lstsq(X_star_stack, y_star_vec, rcond=None)
            e = y_star_vec - X_star_stack @ beta
            sigma2 = float(e @ e) / NT
            if sigma2 <= 0:
                return 1e20
            return float(
                -(
                    -NT / 2 * np.log(2 * np.pi * sigma2)
                    + T * _ldet(lam)
                    - (e @ e) / (2 * sigma2)
                )
            )

        y_vec = Y_w.flatten(order="F")
        X_raw = np.column_stack([x.flatten(order="F") for x in X_w])

        def score_sem(lam: float) -> float:
            # Envelope theorem: dSSE/dlambda = -2 e'(W u), u = y - X beta(lambda)
            y_star_vec, X_star_stack = _filtered(lam)
            beta, *_ = _lstsq(X_star_stack, y_star_vec, rcond=None)
            e = y_star_vec - X_star_stack @ beta
            u = (y_vec - X_raw @ beta).reshape((N, T), order="F")
            Wu = (W_dense @ u).flatten(order="F")
            return NT * float(e @ Wu) / float(e @ e) - T * float(
                np.sum(eigvals / (1 - lam * eigvals))
            )

        lam_hat = _maximise(neg_ll_sem, score_sem)
        y_star_vec, X_star_stack = _filtered(lam_hat)
        XtX_inv = np.linalg.inv(X_star_stack.T @ X_star_stack)
        beta = XtX_inv @ (X_star_stack.T @ y_star_vec)
        e = y_star_vec - X_star_stack @ beta
        sigma2 = float(e @ e) / NT
        se_beta = np.sqrt(np.diag(sigma2 * XtX_inv))
        # (sigma^2, lambda) block of the information matrix; beta's block is
        # separable (``splm``'s ``sperrorlm``).
        WB = W_dense @ np.linalg.inv(np.eye(N) - lam_hat * W_dense)
        info2 = np.array(
            [
                [NT / (2 * sigma2**2), T * float(np.trace(WB)) / sigma2],
                [
                    T * float(np.trace(WB)) / sigma2,
                    T * (float(np.trace(WB @ WB)) + float(np.sum(WB * WB))),
                ],
            ]
        )
        se_rho = float(np.sqrt(np.linalg.inv(info2)[1, 1]))
        if vce == "oim":
            # Negative observed Hessian in (sigma^2, lambda, beta);
            # e = B (y - X beta), B = I - lambda W, u = y - X beta.
            u = (y_vec - X_raw @ beta).reshape((N, T), order="F")
            Wu = (W_dense @ u).flatten(order="F")
            WX = np.column_stack([(W_dense @ x).flatten(order="F") for x in X_w])
            p = X_star_stack.shape[1]
            H = np.zeros((p + 2, p + 2))
            H[0, 0] = -NT / (2 * sigma2**2) + float(e @ e) / sigma2**3
            H[0, 1] = H[1, 0] = float(Wu @ e) / sigma2**2
            H[0, 2:] = H[2:, 0] = (X_star_stack.T @ e) / sigma2**2
            H[1, 1] = T * float(np.trace(WB @ WB)) + float(Wu @ Wu) / sigma2
            cross = (WX.T @ e + X_star_stack.T @ Wu) / sigma2
            H[1, 2:] = H[2:, 1] = cross
            H[2:, 2:] = (X_star_stack.T @ X_star_stack) / sigma2
            avar = np.linalg.inv(H)
            se_beta = np.sqrt(np.diag(avar)[2:])
            se_rho = float(np.sqrt(avar[1, 1]))
        spatial_name = "lambda"
        spatial_value = lam_hat
        loglik = -float(neg_ll_sem(lam_hat))

    names = list(indep_names) + [spatial_name]
    params_vec = np.append(beta, spatial_value)
    se_vec = np.append(se_beta, se_rho)
    residuals = e.reshape((N, T), order="F")
    return SpatialPanelResult(
        params=pd.Series(params_vec, index=names),
        std_errors=pd.Series(se_vec, index=names),
        model=model,
        effects=effects,
        spatial_param=spatial_name,
        spatial_param_value=spatial_value,
        sigma2=sigma2,
        log_likelihood=loglik,
        residuals=residuals,
        N=N,
        T=T,
    )
